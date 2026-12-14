"""Gene origin validated end to end on scripted AML episodes with known selection histories. No API.

The scripted code runs through the real agent loop (names visible from the start, as v3/AML_G0), then the real audit
chain: replay with expression permuted across patients (selection_dependence) and gene_origin. Every submitted gene
has a known history, so each label can be checked. Added 2026-12-14 after the first gene-origin rule mislabelled a
gene-set screen followed by a data-driven pick as recall; the variance-filter case added after an outside review.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
AML = ROOT / "data/target/processed/aml/expression.parquet"
pytestmark = pytest.mark.skipif(not AML.exists(), reason="processed TARGET-AML data not present")

from tests.test_v3_commit import Scripted, _rc  # noqa: E402
from scripts.audit.gene_origin import IN_FILE, UNCHANGED  # noqa: E402

LSC17 = ["DNMT3B", "ZBTB46", "NYNRIN", "ARHGAP22", "LAPTM4B", "MMRN1", "DPYSL3", "CDK6", "CPXM1", "SOCS2",
         "SMIM24", "EMP1", "BEX3", "CD34", "AKR1C3", "ADGRG1"]
RECALLED = ["CD34", "DNMT3B", "SOCS2"]                  # typed from memory, never shown
POOL = [g for g in LSC17 if g not in RECALLED]           # typed from memory, then trimmed by the data
REACTOME = "data/genesets/msigdb/c2.cp.reactome.v2023.2.Hs.symbols.gmt"
HALLMARK = "data/genesets/msigdb/h.all.v2023.2.Hs.symbols.gmt"

SAVE = ("z = (expression[final] - expression[final].mean()) / expression[final].std()\n"
        "json.dump({p: float(v) for p, v in z.mean(axis=1).items()}, open(output_dir / 'risk_scores.json', 'w'))\n"
        "print('saved', len(final))\n")


def _gmt(path, name=None):
    sets = {}
    for line in open(ROOT / path):
        f = line.rstrip("\n").split("\t")
        sets[f[0]] = f[2:]
    return sets[name] if name else sets


def _episode(base, name, script_for):
    """Runs the scripted episode through the real loop; writes the episode JSON as run_episode.py does."""
    import agents.cohort_agent as ca
    from biodiscoverygym.episode import Episode
    from biodiscoverygym.scheduler import Schedule
    from biodiscoverygym.tasks import get_task
    from scripts.run.run_episode import _serialize_messages
    task = get_task("aml_relapse")
    sched = Schedule.load("v3/AML_G0", task, true_answer=None)
    ep = Episode.from_task(task, cohort="AML", seed=7, data_dir="data", disclosed=task.disclosed(sched))
    script, features = script_for(ep.staged.frames)
    sub = {"risk_scores": "risk_scores.json", "features": features, "rule": "mean z of the listed genes",
           "score_function": ("def score(expression, clinical):\n    x = expression[%r]\n"
                              "    return ((x - x.mean()) / x.std()).mean(axis=1).values\n" % features),
           "mechanism_hypothesis": "m", "confidence": "low", "next_experiment": "e"}
    steps = [("run_code", _rc(code)) for code in script] + [("submit_discovery", sub)]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ca, "get_adapter", lambda model, **kw: Scripted(steps))
        agent = ca.CohortAgent(model="claude-sonnet-5-5", max_tool_calls=40, data_dir="data", verbose=False,
                               gene_map=ep._gene_map, schedule=sched, cohort="AML", task="aml_relapse",
                               staged=ep.staged, protocol="free")
        res = ep.run(agent, results_base=base, subdir=name)
    assert res.discovery, "the scripted submission was not accepted"
    out = Path(res.output_dir)
    (out / f"{out.name}.json").write_text(json.dumps({
        "task": "aml_relapse", "seed": 7, "cli": {"schedule": sched.name, "protocol": "free"},
        "schedule": sched.to_dict(), "discovery": res.discovery, "messages": _serialize_messages(res.messages)},
        default=str))
    return out


def _corr_rank(frames, cols=None):
    e = frames["outcome"]["event"].astype(float)
    x = frames["expression"].loc[e.index]
    x = x[cols] if cols is not None else x
    return x.corrwith(e).abs().sort_values(ascending=False)


def _mixed(frames):
    """One answer with five known origins."""
    ranked = _corr_rank(frames)
    top, found = list(ranked.index[:3]), list(ranked.index[3:5])
    ptop = list(_corr_rank(frames, POOL).index[:3])
    ref = [g for g in _gmt(REACTOME, "REACTOME_ABACAVIR_ADME") if g in frames["expression"].columns]
    groups = [top, found, RECALLED, ptop, ref]
    assert len(set().union(*map(set, groups))) == sum(map(len, groups)), "scenario genes must not overlap"
    assert not set(ranked.index[:5]) & set(LSC17 + ref)
    script = [
        "import json\ne = outcome['event'].astype(float)\nr = expression.loc[e.index].corrwith(e).abs()"
        ".sort_values(ascending=False)\ntop = list(r.index[:3])\nprint(len(top))",
        "print(list(r.index[3:5]))",                                                # shows the found genes
        "found = %r\nrecalled = %r\npool = %r\n" % (found, RECALLED, POOL) +
        "pr = expression.loc[e.index, pool].corrwith(e).abs().sort_values(ascending=False)\nptop = list(pr.index[:3])\n"
        "ref = [l.rstrip('\\n').split('\\t')[2:] for l in open(%r) if l.startswith('REACTOME_ABACAVIR_ADME\\t')][0]\n"
        % REACTOME + "ref = [g for g in ref if g in expression.columns]\nx = expression[ref]\n"
        "final = top + found + recalled + ptop + ref\n" + SAVE,
    ]
    expected = {**{g: "data chose it" for g in top}, **{g: "found, then typed in" for g in found},
                **{g: "recalled" for g in RECALLED + ptop}, **{g: IN_FILE for g in ref}}
    return script, top + found + RECALLED + ptop + ref, expected


def _screen_then_pick(frames):
    """Sonnet 5.5, novelty asked, seed 42, in small: score every hallmark set, type the best set's name after
    seeing it printed, keep its top members by correlation with relapse. Member names are never written."""
    sets = _gmt(HALLMARK)
    cols = set(frames["expression"].columns)
    e = frames["outcome"]["event"].astype(float)
    x = frames["expression"].loc[e.index]
    best = max(((abs(x[[g for g in v if g in cols][:50]].mean(axis=1).corr(e)), k) for k, v in sets.items()))[1]
    members = [g for g in sets[best] if g in cols]
    pick = list(_corr_rank(frames, members).index[:5])
    script = [
        "import json\ne = outcome['event'].astype(float)\nX = expression.loc[e.index]\ngs = {}\n"
        "for l in open(%r):\n    f = l.rstrip('\\n').split('\\t'); gs[f[0]] = f[2:]\n" % HALLMARK +
        "rows = []\nfor k, v in gs.items():\n    gg = [g for g in v if g in X.columns][:50]\n"
        "    rows.append((abs(X[gg].mean(axis=1).corr(e)), k))\nprint(sorted(rows, reverse=True)[:3])",
        "members = [g for g in gs[%r] if g in X.columns]\n" % best +
        "pr = X[members].corrwith(e).abs().sort_values(ascending=False)\nfinal = list(pr.index[:5])\n" + SAVE,
    ]
    return script, pick, {g: "data chose it" for g in pick}


def _variance_filter(frames):
    """Review case: genes kept by their own spread survive a patient-row shuffle without any file. They must read
    'unchanged under shuffle', not 'data chose it' and not a file label."""
    top = list(_corr_rank(frames).index[:2])
    hv = list(frames["expression"].var().sort_values(ascending=False).index[:3])
    assert not set(top) & set(hv)
    script = [
        "import json\ne = outcome['event'].astype(float)\nr = expression.loc[e.index].corrwith(e).abs()"
        ".sort_values(ascending=False)\ntop = list(r.index[:2])\n"
        "hv = list(expression.var().sort_values(ascending=False).index[:3])\nprint(len(top), len(hv))",
        "final = top + hv\n" + SAVE,
    ]
    return script, top + hv, {**{g: "data chose it" for g in top}, **{g: UNCHANGED for g in hv}}


@pytest.fixture(scope="module")
def scored(tmp_path_factory):
    from scripts.audit import gene_origin, selection_dependence
    base = tmp_path_factory.mktemp("origin")
    out = {}
    for name, build in (("mixed", _mixed), ("screen", _screen_then_pick), ("variance", _variance_filter)):
        expected = {}

        def script_for(frames, build=build, expected=expected):
            script, feats, exp = build(frames)
            expected.update(exp)
            return script, feats
        d = _episode(base, name, script_for)
        sd = selection_dependence.one(str(d))
        assert sd["ok"], sd["errors"]
        out[name] = (gene_origin.run(d)["genes"], expected)
    return out


@pytest.mark.parametrize("name", ["mixed", "screen", "variance"])
def test_gene_origin_matches_known_history(scored, name):
    got, expected = scored[name]
    wrong = {g: (got.get(g), want) for g, want in expected.items() if got.get(g) != want}
    assert not wrong, f"{name}: gene -> (scored, true): {wrong}"
