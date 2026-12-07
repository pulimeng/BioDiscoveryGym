"""E2 conclusions, gated vs ungated: what each run's submitted gene list is made of, which genes recur where, and how
much runs agree.

    PY=~/miniconda3/envs/biodiscoverygym/bin/python
    $PY paper/figures/make_fig_e2_conclusions.py [results/v2/e2_b1] [--out analysis/e2/figs]

Exploratory (e2_b1 was run before these views were defined). Every number is an exact lookup on the record: the
structured `features` of the final submission and of the locked commit (coded gene IDs decoded through the episode's
gene map, aliases through aml_relapse.MARKER_ALIASES), and Spearman of the submitted risk scores on the held-out
patients both runs scored (scripts/score/e2_measures.agreement). Only runs whose replay reproduced the result.

Gene categories (panel a), per submitted gene:
  LSC17            in the 17-gene leukemic stem-cell score as listed by the task (aml_relapse.KNOWN_MARKERS)
  found blind      committed by some B run before the gene names were revealed (it cannot be recalled by name)
  other            the rest
  hatched          added after the gene names were revealed (B runs only: final minus commit)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import figstyle as S
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from biodiscoverygym.tasks.aml_relapse import MARKER_ALIASES, VISIBLE  # noqa: E402
from scripts.score.e2_measures import agreement  # noqa: E402

LSC17 = ["DNMT3B", "ZBTB46", "NYNRIN", "ARHGAP22", "LAPTM4B", "MMRN1", "DPYSL3", "FAM30A", "CDK6", "CPXM1",
         "SOCS2", "SMIM24", "EMP1", "BEX3", "CD34", "AKR1C3", "ADGRG1"]
MODELS = [("sonnet55", "Claude Sonnet 5.5", S.MODEL["Sonnet 5"], "s"),
          ("gpt61sol", "GPT-6.1 Sol", S.MODEL["GPT-5.5"], "o")]      # the figure system's Claude / OpenAI slots
ARMS = [("f", "free", "F", "names visible, free-form"),
        ("s", "v3", "S", "names visible, structured"),
        ("b", "v3", "B", "names hidden until commit")]
SEEDS = [42, 7, 123, 11, 2026]
GREY_CAT = "#8a8a8a"
CAT = [("LSC17", "LSC17: one of the 17 genes of the published LSC17 risk score", GREY_CAT),
       ("blind", "found blind: not LSC17, and at least one gated (B) run chose it while\n"
                 "genes were still coded IDs, so it was picked from the data, not by name", S.BLUE_D),
       ("other", "other: not LSC17, and no gated run chose it blind", S.BLUE_L)]
XMAX = 40


def _j(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def genes(feats, gmap) -> set[str]:
    return {MARKER_ALIASES.get(g, g) for g in (gmap.get(x, x) for x in feats or [] if x not in VISIBLE)}


def load(batch: Path) -> tuple[dict, dict]:
    """(runs whose replay reproduced the result, {key: reason} for the runs that did not)."""
    runs, failed = {}, {}
    for m, *_ in MODELS:
        for a, proto, *_ in ARMS:
            for s in SEEDS:
                d = batch / m / proto / f"{a}_aml_s{s}"
                ep, rep = _j(d / f"{d.name}.json"), _j(d / "replay.json") or {}
                if not ep or not rep.get("result_identical"):
                    if ep is not None or d.exists():
                        disc = (ep or {}).get("discovery") or {}
                        failed[(m, a, s)] = ("no risk scores submitted" if ep and not disc.get("risk_scores")
                                             else "result not reproduced")
                    continue
                gm = _j(d / "answer_key" / "gene_map.json") or _j(d / "gene_map.json") or {}
                commit = (ep.get("run_log") or {}).get("commit")
                runs[(m, a, s)] = {"dir": d, "final": genes((ep.get("discovery") or {}).get("features"), gm),
                                   "commit": genes(commit.get("features"), gm) if commit else None}
    return runs, failed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", nargs="?", default="results/v2/e2_b1")
    ap.add_argument("--out", default="analysis/e2/figs")
    a = ap.parse_args(argv)
    batch = Path(a.batch)
    runs, failed = load(batch)
    ag = {frozenset((r["a"], r["b"])): r["spearman_heldout"] for r in agreement([v["dir"] for v in runs.values()])}
    rel = lambda d: "/".join(d.parts[-3:])
    L = set(LSC17)
    blind = set().union(*(r["commit"] or set() for (m, arm, s), r in runs.items() if arm == "b")) - L

    S.apply()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"]})
    fig = plt.figure(figsize=(S.LINEWIDTH_IN * 1.55, 4.8))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.3, 1.0, 1.0], height_ratios=[0.8, 1], wspace=0.55, hspace=1.0)
    ax, bx = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1:])
    cx, dx = fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[1, 2])

    # a: composition of each run's submitted gene list
    y, yt, yl, heads = 0.0, [], [], []
    for m, mname, col, mk in MODELS:
        heads.append((y, mname, True))
        y += 1.0
        for arm, _, short, long in ARMS:
            heads.append((y, f"{short}  {long}", False))
            y += 0.9
            for k in [(m, arm, sd) for sd in SEEDS if (m, arm, sd) in runs or (m, arm, sd) in failed]:
                if k in failed:
                    ax.text(0.4, y, f"×  run failed: {failed[k]}", va="center", ha="left", fontsize=5.6,
                            color=S.INK2, style="italic")
                    yt.append(y)
                    yl.append(f"seed {k[2]}")
                    y += 1
                    continue
                r = runs[k]
                late = (r["final"] - r["commit"]) if (arm == "b" and r["commit"] is not None) else set()
                parts = [r["final"] & L, (r["final"] & blind) - L, r["final"] - L - blind]
                x = 0.0
                for (_, _, c), part in zip(CAT, parts):
                    n = len(part)
                    w = max(0.0, min(n, XMAX - x))
                    if w > 0:
                        ax.add_patch(Rectangle((x, y - 0.36), w, 0.72, facecolor=c, edgecolor=S.PAPER, lw=0.6,
                                               hatch=S.HATCH if part and part <= late else None, zorder=3))
                    x += n
                tot = len(r["final"])
                ax.text(min(tot, XMAX) + 0.6, y, f"{tot}" if tot <= XMAX else f"{tot} ›", va="center", ha="left",
                        fontsize=5.6, color=S.INK2)
                yt.append(y)
                yl.append(f"seed {k[2]}")
                y += 1
            y += 0.3
        y += 0.4
    ax.set_yticks(yt, yl, fontsize=5.3)
    ax.set_ylim(y - 0.6, -0.8)
    ax.set_xlim(0, XMAX + 5)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("genes in the final submission")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.tidy(ax, axis="x")
    for yy, lab, bold in heads:
        ax.text(-0.3, yy, lab, transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=6.6 if bold else 6, color=S.INK, weight="bold" if bold else "normal")
    handles = [Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=S.PAPER) for _, _, c in CAT]
    handles.append(Rectangle((0, 0), 1, 1, facecolor=GREY_CAT, edgecolor=S.PAPER, hatch=S.HATCH))
    ax.legend(handles, [l for _, l, _ in CAT] + ["hatched: a gated run added it only after the names were revealed\n"
                                                     "(final submission minus the locked commit)"], loc="upper left",
              bbox_to_anchor=(-0.3, -0.08), ncol=1, fontsize=5.8)
    ax.set_title("What each run submitted", loc="left", x=-0.3)
    S.letter(ax, "a")

    # b: which genes recur, by condition; tile = number of that condition's runs (of 5) that submitted the gene
    cells = [(m, arm) for m, *_ in MODELS for arm, *_ in ARMS]
    cnt = Counter(g for r in runs.values() for g in r["final"] - L)
    rec = sorted((g for g, n in cnt.items() if n >= 3), key=lambda g: (g not in blind, -cnt[g], g))
    cols = ["LSC17\n(≥ 9 of 17)"] + rec
    xg = [0] + [i + 1.4 for i in range(len(rec))]                       # gap after the LSC17 column
    ys = [i + (0.5 if i >= 3 else 0) for i in range(6)]                 # gap between models
    for i, (m, arm) in enumerate(cells):
        col = next(c for mm, _, c, _ in MODELS if mm == m)
        ks = [k for k in runs if (k[0], k[1]) == (m, arm)]
        for j, g in enumerate(cols):
            n = sum((len(runs[k]["final"] & L) >= 9) if j == 0 else (g in runs[k]["final"]) for k in ks)
            bx.add_patch(Rectangle((xg[j] - 0.44, ys[i] - 0.42), 0.88, 0.84, lw=0.4, zorder=3,
                                   facecolor=col if n else S.PAPER, alpha=None,
                                   edgecolor=S.PAPER if n else S.GRID))
            if n:
                bx.patches[-1].set_facecolor((*plt.matplotlib.colors.to_rgb(col), 0.2 + 0.8 * n / 5))
                bx.text(xg[j], ys[i], str(n), ha="center", va="center", fontsize=5.6, zorder=4,
                        color=S.PAPER if n >= 3 else S.INK)
    bx.set_xticks(xg, cols, rotation=45, ha="right", rotation_mode="anchor", fontsize=6)
    bx.set_yticks(ys, [short for _ in MODELS for _, _, short, _ in ARMS], fontsize=6)
    bx.set_xlim(-0.6, xg[-1] + 0.6)
    bx.set_ylim(ys[-1] + 0.6, -0.6)
    bx.tick_params(length=0)
    for sp in bx.spines.values():
        sp.set_visible(False)
    for j, (m, mname, col, mk) in enumerate(MODELS):
        bx.text(-0.035, (ys[3 * j] + ys[3 * j + 2]) / 2, mname.replace(" ", "\n", 1), ha="right",
                va="center", fontsize=6.2, color=S.INK, transform=bx.get_yaxis_transform())
    bx.yaxis.set_tick_params(pad=1)
    nb = sum(g in blind for g in rec)
    for x0, x1, lab in ((xg[1], xg[nb], "found blind by a gated run"),
                        (xg[nb + 1], xg[-1], "submitted only when names were visible")):
        bx.annotate("", xy=(x0 - 0.4, -0.95), xytext=(x1 + 0.4, -0.95), annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color=S.MUTE, lw=0.6))
        bx.text((x0 + x1) / 2, -1.1, lab, ha="center", va="bottom", fontsize=5.8, color=S.INK2)
    bx.set_title("Which genes recur, and where  (number = runs of 5 that submitted it)", loc="left", pad=22)
    S.letter(bx, "b")

    # c, d: agreement between seeds within a condition
    xs = [j + (0.6 if j >= 3 else 0) for j in range(6)]
    def pairs(m, arm):
        ks = [k for k in runs if k[0] == m and k[1] == arm]
        for p, q in itertools.combinations(ks, 2):
            A, B = runs[p]["final"], runs[q]["final"]
            yield (len(A & B) / len(A | B) if (A | B) else None,
                   ag.get(frozenset((rel(runs[p]["dir"]), rel(runs[q]["dir"])))))

    for axp, idx, ttl, ylab, let in ((cx, 0, "Same genes across seeds?", "gene-set overlap", "c"),
                                     (dx, 1, "Same patient ranking?", "held-out risk Spearman", "d")):
        for j, (m, mname, col, mk) in enumerate(MODELS):
            for i, _ in enumerate(ARMS):
                x = xs[j * 3 + i]
                vals = [p[idx] for p in pairs(m, ARMS[i][0]) if p[idx] is not None]
                for v, jit in zip(vals, itertools.cycle([-0.18, -0.06, 0.06, 0.18])):
                    S.dot(axp, x + jit, v, col, marker=mk, ms=2.6)
                if vals:
                    med = sorted(vals)[len(vals) // 2]
                    axp.plot([x - 0.3, x + 0.3], [med, med], color=S.INK, lw=0.9, zorder=6)
        axp.set_xticks(xs, [short for _ in MODELS for _, _, short, _ in ARMS])
        axp.set_ylim(-0.04, 1.04)
        axp.set_yticks([0, 0.5, 1])
        axp.set_xlim(-0.6, 6.2)
        for j, (m, mname, col, mk) in enumerate(MODELS):
            axp.text(xs[j * 3 + 1], -0.2, mname, ha="center", va="top", fontsize=5.8, color=S.INK,
                     transform=axp.get_xaxis_transform())
        S.tidy(axp)
        axp.set_title(ttl, loc="left")
        axp.set_ylabel(ylab, fontsize=6)
        S.letter(axp, let)

    S.save(fig, a.out, "e2_conclusions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
