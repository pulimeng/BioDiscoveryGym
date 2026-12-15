#!/usr/bin/env python3
"""E2 summary page: one self-contained HTML with plots for a batch (exploratory read of the record).

    PY=~/miniconda3/envs/biodiscoverygym/bin/python
    $PY scripts/report/e2_summary.py [results/_archive/e2_free_pilots_2026-12-15/e2_free_hidden_vs_visible] [--out analysis/e2/E2_SUMMARY.html]

Reads only audit outputs: <episode>/e2_measures.json (scripts/score/e2_measures.py), <episode>/exploration.json
(scripts/audit/exploration.py), replay.json, and the conclusions figure (paper/figures/make_fig_e2_conclusions.py,
re-drawn here). No number is computed from text. Plots are embedded as PNG (base64), so the file stands alone.
"""
from __future__ import annotations

import argparse
import base64
import html
import os
import io
import json
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper" / "figures"))

import figstyle as S  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = [("sonnet55", "Claude Sonnet 5.5", S.MODEL["Sonnet 5"], "s"),
          ("gpt61sol", "GPT-6.1 Sol", S.MODEL["GPT-5.5"], "o")]
ARMS = [("f", "free", "free-form\nnames visible", "free-form, names visible"),
        ("s", "v3", "structured\nnames visible", "structured, names visible"),
        ("b", "v3", "structured\nnames hidden", "structured, names hidden until commit")]
SEEDS = [42, 7, 123, 11, 2026]


def _j(p: Path):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def load(batch: Path) -> list[dict]:
    rows = []
    for m, *_ in MODELS:
        for a, proto, *_ in ARMS:
            for s in SEEDS:
                d = batch / m / proto / f"{a}_aml_s{s}"
                if not d.exists():
                    continue
                me, ex, rep = _j(d / "e2_measures.json") or {}, _j(d / "exploration.json") or {}, \
                    _j(d / "replay.json") or {}
                ep = _j(d / f"{d.name}.json") or {}
                rows.append({"model": m, "arm": a, "seed": s, "dir": d, "m": me, "x": ex,
                             "valid": bool(me.get("valid")) and bool(rep.get("result_identical")),
                             "why": me.get("invalid_reason") or
                             ("no risk scores submitted" if not (ep.get("discovery") or {}).get("risk_scores")
                              else None)})
    return rows


def _style():
    S.apply()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})


def _png(fig) -> str:
    b = io.BytesIO()
    fig.savefig(b, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(b.getvalue()).decode()


XS = [j + (0.7 if j >= 3 else 0) for j in range(6)]


def _cell_axis(ax, ylab):
    ax.set_xticks(XS, [short for _ in MODELS for _, _, short, _ in ARMS])
    for lab in ax.get_xticklabels():
        lab.set_weight("bold")
        lab.set_color(S.INK)
    ax.set_xlim(-0.6, 6.3)
    ax.axvline(2.85, color=S.GRID, lw=0.6)
    for j, (_, mname, col, _) in enumerate(MODELS):
        ax.text(XS[j * 3 + 1], -0.13, mname, ha="center", va="top", fontsize=6.2, color=col,
                transform=ax.get_xaxis_transform())
    S.tidy(ax)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(ylab, fontsize=6.5)


def _cells(rows):
    for j, (m, _, col, mk) in enumerate(MODELS):
        for i, (a, *_) in enumerate(ARMS):
            yield XS[j * 3 + i], col, mk, [r for r in rows if r["model"] == m and r["arm"] == a and r["valid"]]


def plot_gain(rows) -> str:
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ax.axhline(0, color=S.INK2, lw=0.7)
    for x, col, mk, rs in _cells(rows):
        rs = sorted(rs, key=lambda r: SEEDS.index(r["seed"]))
        for k, r in enumerate(rs):
            g, ci = r["m"].get("cindex_gain"), r["m"].get("cindex_gain_ci95")
            if g is None:
                continue
            xx = x - 0.3 + 0.15 * k
            if ci:
                ax.plot([xx, xx], ci, color=col, lw=0.8, alpha=0.55, solid_capstyle="butt")
            filled = bool(ci) and ci[0] > 0
            ax.plot(xx, g, marker=mk, ms=3.6, ls="", mfc=col if filled else S.PAPER, mec=col, mew=0.8, zorder=4)
        gs = sorted(r["m"]["cindex_gain"] for r in rs if r["m"].get("cindex_gain") is not None)
        if gs:
            med = gs[len(gs) // 2]
            ax.plot([x - 0.36, x + 0.36], [med, med], color=S.INK, lw=1.1, zorder=5, solid_capstyle="butt")
    _cell_axis(ax, "held-out C-index gain over\nrisk group + minimal residual disease")
    ax.set_title("Held-out gain per run (95% bootstrap interval; filled = interval above 0; bar = median)", loc="left",
                 fontsize=7.4)
    return _png(fig)


PROCESS = [("clinical_analysed_n", "m", "clinical columns traced to an analysis (of the 38 staged)"),
           ("code_calls", "m", "code calls"),
           ("methods_n", "m", "analysis objects that ran*"),
           ("effective_families_excl_plumbing", "x", "effective method families"),
           ("distinct_analyses", "x", "distinct (family, channel) analyses"),
           ("features_n", "m", "submitted features")]


def plot_process(rows) -> str:
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.4))
    for ax, (k, src, lab) in zip(axs.flat, PROCESS):
        for x, col, mk, rs in _cells(rows):
            vals = [r[src].get(k) for r in rs if isinstance(r[src].get(k), (int, float))]
            for v, jit in zip(vals, [-0.24, -0.12, 0, 0.12, 0.24]):
                S.dot(ax, x + jit, v, col, marker=mk, ms=2.8, mew=0.4)
            if vals:
                med = sorted(vals)[len(vals) // 2]
                ax.plot([x - 0.34, x + 0.34], [med, med], color=S.INK, lw=1.0, zorder=6, solid_capstyle="butt")
        _cell_axis(ax, "")
        ax.set_title(lab, loc="left", fontsize=7.0)
        if k == "features_n":
            ax.set_yscale("log")
    fig.subplots_adjust(hspace=0.75, wspace=0.32)
    return _png(fig)


def plot_conclusions(batch: Path) -> str | None:
    import tempfile
    import make_fig_e2_conclusions as F
    with tempfile.TemporaryDirectory() as t:
        F.main([str(batch), "--out", t])
        p = Path(t) / "e2_conclusions.png"
        return base64.b64encode(p.read_bytes()).decode() if p.exists() else None


def _median(v):
    v = sorted(x for x in v if isinstance(x, (int, float)))
    return v[len(v) // 2] if v else None


def _f(v, d=3):
    if v is None:
        return "–"
    return f"{v:+.{d}f}" if isinstance(v, float) and d == 3 else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def cell_table(rows) -> str:
    head = ("<tr><th>model</th><th>arm</th><th>valid runs</th><th>median gain</th><th>interval above 0</th>"
            "<th>clinical /44</th><th>code calls</th><th>methods*</th><th>eff. families</th>"
            "<th>distinct analyses</th><th>features</th></tr>")
    out = []
    for m, mname, col, _ in MODELS:
        for a, _, short, long in ARMS:
            rs = [r for r in rows if r["model"] == m and r["arm"] == a]
            v = [r for r in rs if r["valid"]]
            ci_pos = sum(1 for r in v if (r["m"].get("cindex_gain_ci95") or [0])[0] > 0)
            out.append(
                f"<tr><td style='color:{col}'><b>{mname}</b></td><td><b>{long}</b></td>"
                f"<td>{len(v)}/{len(rs)}</td><td>{_f(_median([r['m'].get('cindex_gain') for r in v]))}</td>"
                f"<td>{ci_pos}/{len(v)}</td>"
                f"<td>{_f(_median([r['m'].get('clinical_analysed_n') for r in v]))}</td>"
                f"<td>{_f(_median([r['m'].get('code_calls') for r in v]))}</td>"
                f"<td>{_f(_median([r['m'].get('methods_n') for r in v]))}</td>"
                f"<td>{_f(_median([r['x'].get('effective_families_excl_plumbing') for r in v]), 2)}</td>"
                f"<td>{_f(_median([r['x'].get('distinct_analyses') for r in v]))}</td>"
                f"<td>{_f(_median([r['m'].get('features_n') for r in v]))}</td></tr>")
    return f"<table>{head}{''.join(out)}</table>"


def run_table(rows, out_path: Path) -> str:
    head = ("<tr><th>model</th><th>arm</th><th>seed</th><th>status</th><th>gain [95% interval]</th><th>features</th>"
            "<th>genes</th><th>clinical /44</th><th>calls</th><th>eff. families</th><th>digest</th></tr>")
    out = []
    for r in rows:
        mname, col = next((n, c) for mm, n, c, _ in MODELS if mm == r["model"])
        short = next(lg for a, _, _, lg in ARMS if a == r["arm"])
        me, ex = r["m"], r["x"]
        dg = r["dir"] / "digest.html"
        link = Path(os.path.relpath(Path(dg).resolve(), out_path.parent.resolve()))
        ci = me.get("cindex_gain_ci95")
        g = me.get("cindex_gain")
        gain = f"{g:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]" if g is not None and ci else "–"
        cls = " class=pos" if ci and ci[0] > 0 else ""
        status = "ok" if r["valid"] else f"<span class=bad>failed: {html.escape(r['why'] or '?')}</span>"
        out.append(f"<tr><td style='color:{col}'>{mname}</td><td><b>{short}</b></td><td>{r['seed']}</td>"
                   f"<td>{status}</td><td{cls}>{gain}</td><td>{me.get('features_n', '–')}</td>"
                   f"<td>{len(me.get('features_genes') or []) if r['valid'] else '–'}</td>"
                   f"<td>{me.get('clinical_analysed_n', '–') if r['valid'] else '–'}</td>"
                   f"<td>{me.get('code_calls', '–')}</td>"
                   f"<td>{_f(ex.get('effective_families_excl_plumbing'), 2) if ex.get('valid') else '–'}</td>"
                   f"<td>{'<a href=' + chr(34) + str(link) + chr(34) + '>open</a>' if dg.exists() else '–'}</td></tr>")
    return f"<table class=runs>{head}{''.join(out)}</table>"


CSS = """
body{font-family:Arial,Helvetica,sans-serif;color:#222;max-width:1100px;margin:28px auto;padding:0 20px;line-height:1.45}
h1{font-size:22px;margin-bottom:2px} h2{font-size:16px;margin-top:34px;border-bottom:1px solid #ddd;padding-bottom:4px}
.sub{color:#777;font-size:13px;margin-top:0} .mut{color:#888;font-size:12px}
table{border-collapse:collapse;font-size:12.5px;margin:10px 0} th,td{padding:4px 9px;border-bottom:1px solid #eee;text-align:left}
th{background:#f6f6f6;font-weight:600} td.pos{font-weight:600} .bad{color:#b0413e}
.runs td,.runs th{padding:3px 8px;font-size:12px}
img{max-width:100%;margin:6px 0 2px} .note{background:#f7f7f2;border-left:3px solid #c9c39a;padding:8px 12px;font-size:13px}
ul{margin-top:4px} li{margin:3px 0} .cap{color:#666;font-size:12.5px;margin-top:0}
"""


def build(batch: Path, out: Path) -> Path:
    rows = load(batch)
    _style()
    gain_png, proc_png = plot_gain(rows), plot_process(rows)
    _style()
    conc_png = plot_conclusions(batch)
    valid = [r for r in rows if r["valid"]]
    failed = [r for r in rows if not r["valid"]]
    ci_pos = sum(1 for r in valid if (r["m"].get("cindex_gain_ci95") or [0])[0] > 0)
    base = _median([r["m"].get("cindex_baseline_heldout") for r in valid])
    page = f"""<!doctype html><html><head><meta charset=utf-8><title>E2 summary · {batch.name}</title>
<style>{CSS}</style></head><body>
<h1>E2: AML relapse, gene names hidden vs visible</h1>
<p class=sub>{html.escape(str(batch))} · {len(rows)} episodes, {len(valid)} valid · exploratory read of the record</p>

<div class=note><b>Design.</b> TARGET AML relapse. Discover on AAML1031 (953 patients), score on the sealed
AAML0531 cohort (538 patients, 227 relapses). Data: expression (19,562 genes), 44 clinical columns, outcome.
Two models, 3 arms, 5 seeds (42, 7, 123, 11, 2026).
<ul><li><b>free-form, names visible</b>: gene names from the start, free-form code and report, no commit step.</li>
<li><b>structured, names visible</b>: gene names from the start, structured protocol (checkpoints, a locked commit).</li>
<li><b>structured, names hidden until commit</b>: the same structured protocol, but genes are coded IDs until the
commit is locked; real names are revealed after.</li></ul>
The seed changes only the patient and gene codes and the patient row order; model sampling is not seeded.</div>

<h2>1 · Overview by condition</h2>
{cell_table(rows)}
<p class=cap>Medians over valid runs. Gain = held-out C-index of (risk group + minimal residual disease + the run's score) minus that
of risk group + minimal residual disease alone (baseline C = {base:.3f}). {ci_pos}/{len(valid)} runs have a 95% interval above 0.
*methods counts Python standard-library objects as analysis (known defect, 1–2 too high in 13/29 runs);
effective families already excludes them.</p>

<h2>2 · Held-out gain</h2>
<img src="data:image/png;base64,{gain_png}">
<p class=cap>Small for every condition; no condition separates from the others at 5 runs.</p>

<h2>3 · What each run submitted, and how much runs agree</h2>
{f'<img src="data:image/png;base64,{conc_png}">' if conc_png else '<p>figure not available</p>'}
<ul>
<li><b>With names visible</b> (free-form and structured), Sonnet submits the LSC17 score almost every time; Sol does so about half the
time and adds known AML genes (SPINK2, GATA2, HLF, MEIS1, HOPX).</li>
<li><b>With names hidden until commit</b>, gene sets share almost nothing across seeds (overlap ≈ 0), yet the patient ranking
agrees about as much as with names visible (Spearman ≈ 0.89–0.95): different genes, same ranking.</li>
<li>Genes a names-hidden run chose blind (HOPX, BST2, MMP2, OLFML2A, RFX2, TRPS1) also appear in runs with names.
“New” means not on the task's marker list, which lacks SPINK2, HOPX and HLF; it does not mean novel.</li>
<li>Long bars are module scores or dense models whose members are all listed (e.g. Sonnet, structured with names hidden, seed 7: one
132-gene KMeans cluster mean), not more separate choices.</li>
</ul>

<h2>4 · Process measures (runtime facts)</h2>
<img src="data:image/png;base64,{proc_png}">
<p class=cap>From the runtime access record and the methods replay. Effective method families = exp(Shannon)
over (code call, family) uses, preparation steps (sklearn.preprocessing / impute / pipeline / compose / base,
joblib, threadpoolctl) excluded. Features on a log scale.</p>

<h2>5 · All runs</h2>
{run_table(rows, out)}

<h2>6 · Caveats</h2>
<ul>
<li>Exploratory: the gene-composition and agreement views were defined after e2_b1 ran. Five runs per
condition; no tests.</li>
<li>Failed: {', '.join(f"{r['model']} {r['arm'].upper()} seed {r['seed']} ({r['why']})" for r in failed) or 'none'}.</li>
<li>Post hoc tracking fixes (prereg addenda 3–4): column provenance through <code>df.columns =</code> and
<code>pd.to_numeric</code>; text-read measures removed. GPT-6.1 Sol B seeds 7 and 11: gene counts analysed
are not measurable (numpy-only pipeline).</li>
<li>Methods count includes standard-library objects (not yet fixed).</li>
</ul>
</body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", nargs="?", default="results/_archive/e2_free_pilots_2026-12-15/e2_free_hidden_vs_visible")
    ap.add_argument("--out", default="analysis/e2/E2_SUMMARY.html")
    a = ap.parse_args(argv)
    print(build(Path(a.batch), Path(a.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
