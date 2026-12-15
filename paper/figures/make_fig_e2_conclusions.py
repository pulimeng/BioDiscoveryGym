"""E2 conclusions, gated vs ungated: what each run's submitted gene list is made of, which genes recur where, and how
much runs agree.

    PY=~/miniconda3/envs/biodiscoverygym/bin/python
    $PY paper/figures/make_fig_e2_conclusions.py [results/_archive/e2_free_pilots_2026-12-15/e2_free_hidden_vs_visible] [--out analysis/e2/figs]

Exploratory (e2_b1 was run before these views were defined). Every number is an exact lookup on the record: the
structured `features` of the final submission and of the locked commit (coded gene IDs decoded through the episode's
gene map, aliases through aml_relapse.MARKER_ALIASES), and Spearman of the submitted risk scores on the held-out
patients both runs scored (scripts/score/e2_measures.agreement). Runs whose replay did not reproduce the result are
shown as failed and left out of b-d.

Gene categories (panel a), per submitted gene:
  LSC17            in the 17-gene leukemic stem-cell score as listed by the task (aml_relapse.KNOWN_MARKERS)
  found blind      not LSC17, and committed by some B run before the gene names were revealed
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
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from biodiscoverygym.tasks.aml_relapse import MARKER_ALIASES, VISIBLE  # noqa: E402
from scripts.score.e2_measures import agreement  # noqa: E402

LSC17 = ["DNMT3B", "ZBTB46", "NYNRIN", "ARHGAP22", "LAPTM4B", "MMRN1", "DPYSL3", "FAM30A", "CDK6", "CPXM1",
         "SOCS2", "SMIM24", "EMP1", "BEX3", "CD34", "AKR1C3", "ADGRG1"]
MODELS = [("sonnet55", "Claude Sonnet 5.5", S.MODEL["Sonnet 5"], "s"),
          ("gpt61sol", "GPT-6.1 Sol", S.MODEL["GPT-5.5"], "o")]      # the figure system's Claude / OpenAI slots
ARMS = [("f", "free", "free-form\nnames visible", "free-form, names visible"),
        ("s", "v3", "structured\nnames visible", "structured, names visible"),
        ("b", "v3", "structured\nnames hidden", "structured, names hidden until commit")]
SEEDS = [42, 7, 123, 11, 2026]
CAT = [("LSC17", GREY := "#9a9a9a", "in the published 17-gene LSC17 score"),
       ("found blind", S.BLUE_D, "a names-hidden run chose it from coded IDs"),
       ("other", S.BLUE_L, "neither of the above")]
EMPTY = "#f1f1f1"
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
                    if d.exists():
                        disc = (ep or {}).get("discovery") or {}
                        failed[(m, a, s)] = ("no risk scores submitted" if ep and not disc.get("risk_scores")
                                             else "result not reproduced")
                    continue
                gm = _j(d / "answer_key" / "gene_map.json") or _j(d / "gene_map.json") or {}
                commit = (ep.get("run_log") or {}).get("commit")
                runs[(m, a, s)] = {"dir": d, "final": genes((ep.get("discovery") or {}).get("features"), gm),
                                   "commit": genes(commit.get("features"), gm) if commit else None}
    return runs, failed


def _strip(ax):
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)


def panel_a(ax, kx, runs, failed, L, blind):
    y, yt, yl = 0.0, [], []
    for m, mname, col, mk in MODELS:
        ax.add_patch(Rectangle((-0.205, y - 0.33), 0.022, 0.66, transform=ax.get_yaxis_transform(),
                               facecolor=col, edgecolor="none", clip_on=False))
        ax.text(-0.17, y, mname, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.2,
                weight="bold", color=S.INK)
        y += 1.05
        for arm, _, short, long in ARMS:
            ax.text(-0.205, y, long, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.4,
                    weight="bold", color=S.INK)
            y += 0.95
            for sd in SEEDS:
                k = (m, arm, sd)
                if k not in runs and k not in failed:
                    continue
                yt.append(y)
                yl.append(str(sd))
                if k in failed:
                    ax.text(0.5, y, f"failed: {failed[k]}", va="center", ha="left", fontsize=5.6,
                            color=S.MUTE, style="italic")
                    y += 1
                    continue
                r = runs[k]
                late = (r["final"] - r["commit"]) if (arm == "b" and r["commit"] is not None) else set()
                parts = [r["final"] & L, (r["final"] & blind) - L, r["final"] - L - blind]
                x = 0.0
                for (_, c, _), part in zip(CAT, parts):
                    w = max(0.0, min(len(part), XMAX - x))
                    if w > 0:
                        ax.add_patch(Rectangle((x, y - 0.34), w, 0.68, facecolor=c, edgecolor=S.PAPER, lw=0.7,
                                               hatch=S.HATCH if part <= late else None, zorder=3))
                    x += len(part)
                tot = len(r["final"])
                if tot > XMAX:                                    # break mark on a clipped bar
                    for dx in (-1.6, -0.9):
                        ax.plot([XMAX + dx - 0.25, XMAX + dx + 0.25], [y + 0.45, y - 0.45], color=S.PAPER,
                                lw=1.6, zorder=4, solid_capstyle="butt")
                ax.text(min(tot, XMAX) + 0.7, y, str(tot) if tot else "0 genes", va="center", ha="left",
                        fontsize=5.8, color=S.INK if tot > XMAX else S.INK2,
                        weight="bold" if tot > XMAX else "normal")
                y += 1
            y += 0.35
        y += 0.45
    ax.set_yticks(yt, yl, fontsize=5.4, color=S.MUTE)
    ax.set_ylim(y - 0.7, -0.8)
    ax.set_xlim(0, XMAX + 4)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("genes in the final submission (bars cut at 40)", fontsize=6.2)
    ax.spines["left"].set_visible(False)
    S.tidy(ax, axis="x")
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_title("What each run submitted", loc="left", x=-0.205, pad=8, fontsize=7.6)
    S.letter(ax, "a")

    # key: swatch, bold term, definition
    kx.set_axis_off()
    kx.set_xlim(0, 1)
    kx.set_ylim(4.2, -0.2)
    rows = [(c, None, t, d) for t, c, d in CAT] + [(GREY, S.HATCH, "hatched", "added by a names-hidden run after the reveal")]
    for i, (c, h, t, d) in enumerate(rows):
        kx.add_patch(Rectangle((0.0, i + 0.12), 0.045, 0.62, facecolor=c, edgecolor=S.PAPER, hatch=h, lw=0.7))
        kx.text(0.07, i + 0.43, t, ha="left", va="center", fontsize=6.0, weight="bold", color=S.INK)
        kx.text(0.335, i + 0.43, d, ha="left", va="center", fontsize=5.8, color=S.INK2)


def panel_b(bx, runs, L, blind):
    cells = [(m, arm) for m, *_ in MODELS for arm, *_ in ARMS]
    cnt = Counter(g for r in runs.values() for g in r["final"] - L)
    rec = sorted((g for g, n in cnt.items() if n >= 3), key=lambda g: (g not in blind, -cnt[g], g))
    nb = sum(g in blind for g in rec)
    cols = ["LSC17 ≥9"] + rec
    xg = [0.0] + [i + 1.35 + (0.35 if i >= nb else 0) for i in range(len(rec))]
    ys = [i + (0.45 if i >= 3 else 0) for i in range(6)]
    for i, (m, arm) in enumerate(cells):
        rgb = to_rgb(next(c for mm, _, c, _ in MODELS if mm == m))
        ks = [k for k in runs if (k[0], k[1]) == (m, arm)]
        for j, g in enumerate(cols):
            n = sum((len(runs[k]["final"] & L) >= 9) if j == 0 else (g in runs[k]["final"]) for k in ks)
            fc = (*rgb, 0.18 + 0.82 * n / 5) if n else EMPTY
            bx.add_patch(FancyBboxPatch((xg[j] - 0.4, ys[i] - 0.38), 0.8, 0.76, facecolor=fc, edgecolor="none",
                                        boxstyle="round,pad=0,rounding_size=0.12", zorder=3))
            if n:
                bx.text(xg[j], ys[i], str(n), ha="center", va="center", fontsize=6.0, zorder=4,
                        color=S.PAPER if n >= 3 else S.INK, weight="bold" if n >= 3 else "normal")
    bx.set_xticks(xg, cols, rotation=45, ha="right", rotation_mode="anchor", fontsize=6.2)
    for lab in bx.get_xticklabels()[1:]:
        lab.set_style("italic")
    bx.set_yticks(ys, [short for _ in MODELS for _, _, short, _ in ARMS], fontsize=5.9, linespacing=1.05)
    bx.tick_params(axis="y", pad=7)
    for lab in bx.get_yticklabels():
        lab.set_weight("bold")
        lab.set_color(S.INK)
    bx.set_xlim(-0.55, xg[-1] + 0.55)
    bx.set_ylim(ys[-1] + 0.55, -1.25)
    _strip(bx)
    for j, (m, mname, col, mk) in enumerate(MODELS):
        y0, y1 = ys[3 * j] - 0.36, ys[3 * j + 2] + 0.36
        bx.add_patch(Rectangle((-0.022, y0), 0.008, y1 - y0, transform=bx.get_yaxis_transform(), facecolor=col,
                               edgecolor="none", clip_on=False))
        bx.text(xg[-1] + 0.62, (y0 + y1) / 2, mname, ha="left", va="center", fontsize=6.4, color=col,
                rotation=270, weight="bold")
    for x0, x1, lab in ((xg[1], xg[nb], "found blind by a names-hidden run"),
                        (xg[nb + 1], xg[-1], "only with names visible")):
        bx.plot([x0 - 0.4, x1 + 0.4], [-0.72, -0.72], color=S.MUTE, lw=0.6, solid_capstyle="butt", clip_on=False)
        bx.text((x0 + x1) / 2, -0.85, lab, ha="center", va="bottom", fontsize=6.0, color=S.INK2)
    bx.set_title("Which genes recur, and where", loc="left", x=-0.16, pad=4, fontsize=7.6)
    bx.text(1.0, -0.36, "number in tile = runs (of 5) that submitted it  ·  LSC17 ≥9 = at least 9 of its 17 genes",
            transform=bx.transAxes, ha="right", va="top", fontsize=5.8, color=S.MUTE)
    S.letter(bx, "b")


def panel_agree(axp, vals_of, ttl, ylab, let, ylim=(-0.04, 1.04)):
    xs = [j + (0.7 if j >= 3 else 0) for j in range(6)]
    for j, (m, mname, col, mk) in enumerate(MODELS):
        for i, (arm, *_) in enumerate(ARMS):
            x = xs[j * 3 + i]
            vals = vals_of(m, arm)
            for v, jit in zip(vals, itertools.cycle([-0.2, -0.07, 0.07, 0.2])):
                S.dot(axp, x + jit, v, col, marker=mk, ms=2.8, mew=0.4)
            if vals:
                med = sorted(vals)[len(vals) // 2]
                axp.plot([x - 0.32, x + 0.32], [med, med], color=S.INK, lw=1.0, zorder=6,
                         solid_capstyle="butt")
    axp.axvline(2.85, color=S.GRID, lw=0.6)
    axp.set_xticks(xs, ["1", "2", "3"] * len(MODELS), fontsize=6.0)      # arm key under panels c and d
    axp.set_ylim(*ylim)
    axp.set_yticks([0, 0.5, 1])
    axp.set_xlim(-0.6, 6.3)
    for j, (m, mname, col, mk) in enumerate(MODELS):
        axp.text(xs[j * 3 + 1], -0.13, mname, ha="center", va="top", fontsize=6.0, color=col,
                 transform=axp.get_xaxis_transform())
    S.tidy(axp)
    axp.tick_params(axis="x", length=0)
    axp.set_title(ttl, loc="left", fontsize=7.6)
    axp.set_ylabel(ylab, fontsize=6.2)
    S.letter(axp, let)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", nargs="?", default="results/_archive/e2_free_pilots_2026-12-15/e2_free_hidden_vs_visible")
    ap.add_argument("--out", default="analysis/e2/figs")
    a = ap.parse_args(argv)
    runs, failed = load(Path(a.batch))
    ag = {frozenset((r["a"], r["b"])): r["spearman_heldout"] for r in agreement([v["dir"] for v in runs.values()])}
    rel = lambda d: "/".join(d.parts[-3:])
    L = set(LSC17)
    blind = set().union(*(r["commit"] or set() for (m, arm, s), r in runs.items() if arm == "b")) - L

    S.apply()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "hatch.color": S.PAPER, "hatch.linewidth": 0.6})
    fig = plt.figure(figsize=(7.4, 5.6))
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.28)
    left = outer[0].subgridspec(2, 1, height_ratios=[1, 0.1], hspace=0.16)
    right = outer[1].subgridspec(2, 2, height_ratios=[1, 1.05], hspace=0.62, wspace=0.42)
    ax, kx = fig.add_subplot(left[0]), fig.add_subplot(left[1])
    bx = fig.add_subplot(right[0, :])
    cx, dx = fig.add_subplot(right[1, 0]), fig.add_subplot(right[1, 1])

    panel_a(ax, kx, runs, failed, L, blind)
    panel_b(bx, runs, L, blind)

    def pairs(m, arm):
        ks = [k for k in runs if k[0] == m and k[1] == arm]
        return list(itertools.combinations(ks, 2))

    def jac(m, arm):
        out = []
        for p, q in pairs(m, arm):
            A, B = runs[p]["final"], runs[q]["final"]
            if A | B:
                out.append(len(A & B) / len(A | B))
        return out

    def rho(m, arm):
        v = (ag.get(frozenset((rel(runs[p]["dir"]), rel(runs[q]["dir"])))) for p, q in pairs(m, arm))
        return [x for x in v if x is not None]

    panel_agree(cx, jac, "Same genes across seeds?", "gene-set overlap (Jaccard)", "c")
    panel_agree(dx, rho, "Same patient ranking across seeds?", "held-out risk-score Spearman", "d")
    key = "   ".join(f"{i}  {lg}" for i, (_, _, _, lg) in enumerate(ARMS, 1))
    fig.text(cx.get_position().x0 - 0.05, cx.get_position().y0 - 0.075,
             "arms, within each model:   " + key, ha="left", va="top", fontsize=5.6, color=S.INK2)
    S.save(fig, a.out, "e2_conclusions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
