"""E2 genes-only batch (score = genes plus risk group and MRD): one figure, outcome (top row) and procedure (bottom row).

    python paper/figures/make_fig_e2_genes_only.py [--readout analysis/e2/core_readout.json] [--out analysis/e2/figs]

Reads only audit outputs: the core readout (scripts/report/e2_core_readout.py) for gains and gene origin, and each
episode's digest.json for the gain of the committed list (before names were shown) vs the submitted list.
Descriptive, 3 runs per arm; "higher than" = count over all run pairs, no statistics.
"""
import argparse, json
from pathlib import Path

import figstyle as S
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
BATCH = ROOT / "results/v2/e2_genes_only"
MODELS = [("sonnet55", "Claude Sonnet 5.5"), ("gpt62sol", "GPT-6.2 Sol")]
ARMS = [("v", "names visible", S.GREY, "o"), ("n", "novelty asked", S.AMBER, "^"),
        ("k", "names hidden until commit", S.BLUE_D, "s")]
WRAP = {"names visible": "names\nvisible", "novelty asked": "novelty\nasked",
        "names hidden until commit": "names hidden\nuntil commit"}
SEEDS = (7, 42, 123)
ORIGIN = [("data_chose", "data chose it", S.BLUE_D, None),
          ("found_typed", "data ranking, picked by hand", S.BLUE_L, None),
          ("recalled", "recalled from memory", S.RED, None),
          ("rest", "not traced", S.PAPER, S.HATCH)]


def spines(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def higher(a, b):
    return sum(x > y for x in a for y in b), len(a) * len(b)


def gains(rows, m):
    return {a: [r["gain"] for r in rows if r["model"] == m and r["arm"] == a and r["gain"] is not None]
            for a, *_ in ARMS}


def outcome_panel(ax, rows, m, mname, L, ylabel):
    g = gains(rows, m)
    ax.axhline(0, color=S.MUTE, lw=0.6, zorder=1)
    for i, (a, lab, col, mk) in enumerate(ARMS):
        ys = sorted(g[a])
        for j, y in enumerate(ys):
            S.dot(ax, i + (j - 1) * 0.1, y, col, mk, ms=5.5)
        mid = ys[len(ys) // 2]
        ax.plot([i - 0.28, i + 0.28], [mid, mid], color=S.INK, lw=1.0, zorder=4, solid_capstyle="butt")
    ax.set_xticks(range(3)); ax.set_xticklabels([WRAP[a[1]] for a in ARMS])
    ax.set_xlim(-0.6, 2.6); ax.set_ylim(-0.045, 0.027)
    S.tidy(ax); spines(ax)
    S.title(ax, f"{L} {mname}")
    if ylabel:
        ax.set_ylabel("held-out C-index gain\nover risk group + MRD")
    else:
        ax.tick_params(axis="y", labelleft=False)


def pair_panel(ax, rows):
    """How often the first arm of each pair is higher, over all 9 run pairs; one marker per model."""
    pairs = [("k", "n"), ("k", "v"), ("n", "v")]
    name = {a: lab for a, lab, *_ in ARMS}
    ax.axvline(4.5, color=S.MUTE, lw=0.6, ls=(0, (2, 2)), zorder=1)
    for i, (a, b) in enumerate(pairs):
        ax.text(-0.3, i - 0.3, f"{name[a]} vs {name[b]}", fontsize=6.3, color=S.INK, ha="left", va="bottom",
                bbox=dict(fc=S.PAPER, ec="none", pad=0.6), zorder=3)
        for (m, _), mk, col, dy in zip(MODELS, ("s", "o"), (S.INK, S.GREY), (0.0, 0.3)):
            g = gains(rows, m)
            h, _n = higher(g[a], g[b])
            ax.plot([0, 9], [i + dy] * 2, color=S.GRID, lw=0.6, zorder=1)
            S.dot(ax, h, i + dy, col, mk, ms=5.5)
            right = h == 0 or (4.5 <= h < 8.5)
            ax.text(h + (0.4 if right else -0.4), i + dy, str(h), fontsize=6, color=S.INK2, va="center",
                    ha="left" if right else "right")
    ax.set_yticks([]); ax.set_ylim(2.5, -0.55)
    ax.set_xlim(-0.3, 9.3); ax.set_xticks([0, 4.5, 9]); ax.set_xticklabels(["0", "even", "9"])
    ax.set_xlabel("run pairs where the first arm is higher (of 9)")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    h = [plt.Line2D([], [], marker="s", ls="", ms=5, mfc=S.INK, mec=S.PAPER, label="Sonnet 5.5"),
         plt.Line2D([], [], marker="o", ls="", ms=5, mfc=S.GREY, mec=S.PAPER, label="GPT-6.2 Sol")]
    ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.02, 0.99), ncol=2, frameon=False, fontsize=6.3,
              handletextpad=0.2, columnspacing=0.8, borderaxespad=0)
    S.title(ax, "c pairs")


def origin_panel(ax, rows, m, mname, L, labels):
    y, ticks, labs = 0, [], []
    for a, alab, *_ in ARMS:
        ax.text(0, y - 0.62, alab, fontsize=6.6, color=S.INK, ha="left", va="bottom", fontweight="bold")
        for s in SEEDS:
            r = next(r for r in rows if r["model"] == m and r["arm"] == a and r["seed"] == s)
            vals = {k: r.get(k) or 0 for k in ("data_chose", "found_typed", "recalled")}
            vals["rest"] = max(0, (r["genes"] or 0) - sum(vals.values()))
            tot = sum(vals.values()) or 1
            base = 0
            for k, _, col, h in ORIGIN:
                if vals[k]:
                    w = 100 * vals[k] / tot
                    S.stack_segment(ax, y, w, base, col, 0.72, horizontal=True, hatch=h)
                    base += w
            ax.text(103, y, str(r["genes"]), fontsize=6, color=S.INK2, va="center", ha="left")
            ticks.append(y); labs.append(f"seed {s}")
            y += 1
        y += 1.0
    ax.set_yticks(ticks); ax.set_yticklabels(labs if labels else [], fontsize=6)
    ax.set_ylim(y - 1.4, -1.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0", "50%", "100%"])
    ax.text(103, -1.25, "genes", fontsize=5.8, color=S.MUTE, ha="left", va="center")
    ax.set_xlabel("share of submitted genes")
    S.tidy(ax, "x"); spines(ax)
    ax.spines["bottom"].set_bounds(0, 100)
    S.title(ax, f"{L} {mname}")


def commit_panel(ax):
    for m, _ in MODELS:
        for s in SEEDS:
            d = json.loads((BATCH / m / "free" / f"k_aml_s{s}" / "digest.json").read_text())["header"]["v3"]
            b, f = d["blind_headline"], d["final_headline"]
            ax.plot([0, 1], [b, f], color=S.INK2, lw=0.8, zorder=2)
            for x, v in ((0, b), (1, f)):
                S.dot(ax, x, v, S.BLUE_D, "s" if m == "sonnet55" else "o", ms=5)
    ax.axhline(0, color=S.MUTE, lw=0.6, zorder=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["committed,\nnames hidden", "submitted,\nnames shown"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("held-out C-index gain")
    S.tidy(ax); spines(ax)
    S.title(ax, "f names hidden until commit")
    h = [plt.Line2D([], [], marker="s", ls="", ms=5, mfc=S.BLUE_D, mec=S.PAPER, label="Sonnet 5.5"),
         plt.Line2D([], [], marker="o", ls="", ms=5, mfc=S.BLUE_D, mec=S.PAPER, label="GPT-6.2 Sol")]
    ax.legend(handles=h, loc="center", bbox_to_anchor=(0.5, 0.3), frameon=False, fontsize=6.3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--readout", default=str(ROOT / "analysis/e2/core_readout.json"))
    ap.add_argument("--out", default=str(ROOT / "analysis/e2/figs"))
    a = ap.parse_args()
    S.apply()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "mathtext.fontset": "dejavusans"})
    rows = json.load(open(a.readout))
    fig = plt.figure(figsize=(S.LINEWIDTH_IN * 1.15, 5.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], height_ratios=[1, 1.45], wspace=0.4, hspace=0.36,
                          left=0.12, right=0.98, top=0.95, bottom=0.12)
    for c, (m, mname) in enumerate(MODELS):
        outcome_panel(fig.add_subplot(gs[0, c]), rows, m, mname, "ab"[c], c == 0)
        origin_panel(fig.add_subplot(gs[1, c]), rows, m, mname, "de"[c], c == 0)
    pair_panel(fig.add_subplot(gs[0, 2]), rows)
    commit_panel(fig.add_subplot(gs[1, 2]))
    hs = [plt.Rectangle((0, 0), 1, 1, fc=S.PAPER if h else col, ec=S.MUTE if h else S.PAPER, hatch=h, lw=0.5,
                        label=lab) for _, lab, col, h in ORIGIN]
    fig.legend(handles=hs, loc="lower left", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.1, 0.0),
               handlelength=1.2, columnspacing=1.2, title="d, e: where each submitted gene came from",
               title_fontsize=6.3, alignment="left")
    S.save(fig, a.out, "fig_e2_genes_only")
