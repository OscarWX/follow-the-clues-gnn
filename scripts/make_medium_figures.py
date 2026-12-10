"""Figures for the Medium post: one message per figure, large text for a narrow column.

    python scripts/make_medium_figures.py --out figures

Model numbers come from results/final.json. The hop shares and the label-homophily lifts are
copied from results/probe_final.md and section 2 of the Colab (same values as
make_report_figures.py). The twine #684 ranks come from the Colab's quick run (5 training
repositories, seed 0) and are labeled as such in the post.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

WITHIN, HELD = "within-repo test", "held-out repositories"
NAMES = {"Dense": "Dense (GREPO embeddings)", "MLP": "MLP on node features (no graph)",
         "R-GCN": "R-GCN (mean, structural edges)", "RelGNN": "RelGNN"}

INK = "#2B2D42"          # text
MUTED = "#6C757D"        # secondary text, axes
LINE = "#ADB5BD"         # arrows, reference lines
GRID = "#E9ECEF"
COLORS = {"Dense": "#CED4DA", "MLP": "#F4A261", "R-GCN": "#8AC1AE", "RelGNN": "#3D5A98"}
HIER = "#2A9D8F"         # hierarchy-only bar
SOFT = "#B9C6E0"         # other ablation bars
BAD = "#E76F51"          # "all but hierarchy"
CLUE = "#E9A23B"
CHANGED_FILL, CHANGED_TEXT = "#FBE1DA", "#C8553D"
NODE_FILL = "#F1F3F5"

_available = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans") if f in _available), "DejaVu Sans")

plt.rcParams.update({
    "font.family": FONT, "font.size": 12, "text.color": INK,
    "axes.titlesize": 13.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "axes.labelsize": 12, "axes.labelcolor": MUTED, "axes.edgecolor": LINE, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 11, "ytick.labelsize": 11,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "legend.fontsize": 11, "legend.frameon": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 1,
})


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", bbox_inches="tight", pad_inches=0.25, dpi=200, facecolor="white")
    plt.close(fig)


def hit10(res: dict, s: str, name: str) -> tuple[float, float]:
    m = res[s][name]
    return 100 * m["hit@10"], 100 * m.get("hit@10_std", 0.0)


def value_grid(ax, axis: str = "y") -> None:
    """Light grid lines behind the bars, and no spine on the value axis."""
    ax.grid(axis=axis, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left" if axis == "y" else "bottom"].set_visible(False)
    ax.tick_params(axis=axis, length=0)


def box(ax, xy, w, h, text, face, fontsize=11, weight="normal", ring=None, color=INK):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=face, ec=ring or "#DEE2E6", lw=2.6 if ring else 1, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, weight=weight, color=color, zorder=3)


def arrow(ax, a, b, color=LINE, lw=1.3):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=color, lw=lw, zorder=1))


def fig_issue_graph(out: Path) -> None:
    """twine #684 as a graph: the issue names one file; the fix changed two of its three functions."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0.3, 6)
    ax.axis("off")

    box(ax, (5, 5.3), 1.8, 0.6, "tests/", NODE_FILL, color=MUTED)
    box(ax, (5, 3.95), 3.3, 0.7, "test_integration.py", NODE_FILL, weight="bold", ring=CLUE)
    funcs = [(1.75, "test_pypi_upload()", "white", CLUE, "not changed", "MLP #3  ·  GNN #1"),
             (5.0, "test_pypiserver_upload()", CHANGED_FILL, CLUE, "changed", "MLP #16  ·  GNN #3"),
             (8.25, "test_devpi_upload()", CHANGED_FILL, None, "changed (not a clue)", "MLP #29  ·  GNN #4")]
    arrow(ax, (5, 5.0), (5, 4.32))
    for x, name, face, ring, status, ranks in funcs:
        arrow(ax, (5, 3.58), (x, 2.63))
        box(ax, (x, 2.3), 3.0, 0.62, name, face, ring=ring, fontsize=10.5)
        changed = status.startswith("changed")
        ax.text(x, 1.62, status, ha="center", va="center", fontsize=10.5, weight="bold",
                color=CHANGED_TEXT if changed else MUTED)
        ax.text(x, 1.22, ranks, ha="center", va="center", fontsize=10.5, color=INK)

    ax.text(9.95, 5.45, "+ 286 other classes and\nfunctions in the snapshot", ha="right", va="center",
            fontsize=9.5, color=MUTED)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=12, mfc="white", mec=CLUE, mew=2.6, label="clue node"),
               plt.Line2D([], [], marker="s", ls="", ms=12, mfc=CHANGED_FILL, mec="#DEE2E6", label="changed by the fix"),
               plt.Line2D([], [], color=LINE, lw=1.3, label="contains")]
    ax.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), handletextpad=0.5,
              columnspacing=2)
    save(fig, out, "fig1_twine_issue_graph")


def fig_pipeline(out: Path) -> None:
    """From one GitHub issue to one ranked list."""
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 2.4)
    ax.axis("off")
    steps = [("1", "GitHub issue", "title + body", "#FCE8D5"),
             ("2", "Code graph\nat issue time", "dirs, files,\nclasses, functions;\ncontains, calls,\ninherits", "#E3EAF6"),
             ("3", "16 features\nper node", "text scores,\nclue flags,\nnode type,\nchange history", "#E0F1EC"),
             ("4", "GNN", "3 relational\nlayers", "#ECE6F5"),
             ("5", "Ranked list", "every class\nand function;\nopen the top 10", "#FBE1DA")]
    xs = 1.1 + 2.45 * np.arange(len(steps))
    w = 1.95
    for x, (num, title, sub, face) in zip(xs, steps):
        ax.add_patch(FancyBboxPatch((x - w / 2, 0.1), w, 2.2, boxstyle="round,pad=0.02,rounding_size=0.14",
                                    fc=face, ec="none"))
        ax.text(x - w / 2 + 0.16, 2.08, num, ha="left", va="center", fontsize=9.5, color=MUTED, weight="bold")
        ax.text(x, 1.72, title, ha="center", va="center", fontsize=11.5, weight="bold")
        ax.text(x, 0.72, sub, ha="center", va="center", fontsize=9.5, color=MUTED)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w / 2 + 0.05, 1.2), (b - w / 2 - 0.05, 1.2), color=MUTED, lw=1.5)
    save(fig, out, "fig2_pipeline")


def fig_look(out: Path) -> None:
    """Distance from a clue stops mattering after one hop; changed functions cluster by file."""
    gold_share = [33.2, 23.7, 20.4, 22.7]
    hops = [f"{h}\n{g:.0f}% of fixes" for h, g in zip(["0 (clue)", "1", "2", "3+"], gold_share)]
    cand_share = [3.5, 8.2, 20.5, 67.8]
    lift = [g / c for g, c in zip(gold_share, cand_share)]
    relations = ["calls", "inherits", "same class", "same file", "changed together\nbefore"]
    lift_within = [30.0, 47.7, 34.9, 35.1, 35.5]
    lift_held = [57.5, 52.5, 72.2, 91.3, 73.2]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    x = np.arange(4)
    ax.bar(x, lift, 0.62, color=[COLORS["RelGNN"]] * 2 + [COLORS["Dense"]] * 2, zorder=2)
    ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=3)
    ax.text(3.42, 1.35, "chance", ha="right", fontsize=10, color=MUTED)
    ax.set_xticks(x, hops, fontsize=10.5)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("hops from the nearest clue")
    ax.set_ylabel("lift over chance")
    ax.set_title("Distance stops mattering after one hop")
    ax.set_ylim(0, 11)
    value_grid(ax)
    for xi, v in zip(x, lift):
        ax.text(xi, v + 0.25, f"{v:.1f}×", ha="center", fontsize=11.5, weight="bold")

    ax = axes[1]
    y = np.arange(len(relations))
    ax.barh(y - 0.19, lift_within, 0.36, color=COLORS["RelGNN"], label="within-repo test", zorder=2)
    ax.barh(y + 0.19, lift_held, 0.36, color=COLORS["MLP"], label="held-out repos", zorder=2)
    for yi, a, b in zip(y, lift_within, lift_held):
        ax.text(a + 1.2, yi - 0.19, f"{a:.0f}×", va="center", fontsize=9.5, color=MUTED)
        ax.text(b + 1.2, yi + 0.19, f"{b:.0f}×", va="center", fontsize=9.5, color=MUTED)
    ax.set_yticks(y, relations)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    ax.set_xlabel("lift: P(v changed | related u changed) / chance")
    ax.set_title("Changed functions come in clusters")
    ax.set_xlim(0, 105)
    value_grid(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right")
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig3_look_before_you_model")


def fig_main(out: Path, res: dict) -> None:
    """Hit@10 of the baseline, the MLP and the two GNNs on both test sets."""
    models = ["Dense", "MLP", "R-GCN", "RelGNN"]
    labels = {"Dense": "Dense retrieval", "MLP": "MLP (same inputs, no graph)", "R-GCN": "R-GCN", "RelGNN": "RelGNN"}
    sets = [(WITHIN, "Within-repo test  ·  311 issues"), (HELD, "Held-out repositories  ·  1,398 issues")]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    width = 0.19
    x = np.arange(len(sets))
    for j, m in enumerate(models):
        vals = [hit10(res, s, NAMES[m]) for s, _ in sets]
        bars = ax.bar(x + (j - 1.5) * (width + 0.015), [v for v, _ in vals], width, color=COLORS[m],
                      label=labels[m], zorder=2)
        ax.errorbar(x + (j - 1.5) * (width + 0.015), [v for v, _ in vals], yerr=[e for _, e in vals], fmt="none",
                    ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=3)
        for b, (v, e) in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + e + 0.6, f"{v:.1f}", ha="center", fontsize=10.5,
                    weight="bold" if m == "RelGNN" else "normal")
    ax.set_xticks(x, [label for _, label in sets])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Hit@10 (%)")
    ax.set_ylim(20, 54)
    value_grid(ax)
    ax.set_title("The graph adds 3–4 points over the same-input MLP", pad=44)
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1, columnspacing=1.2, fontsize=10.5)
    save(fig, out, "fig4_main_results")


def fig_edges(out: Path, res: dict) -> None:
    """Edge-type ablations on both test sets."""
    rows = [("all edges", "RelGNN", COLORS["RelGNN"]),
            ("hierarchy only", "RelGNN, hierarchy only", HIER),
            ("all but calls", "RelGNN - calls", SOFT),
            ("all but co-change", "RelGNN - co-change", SOFT),
            ("all but inheritance", "RelGNN - inherits", SOFT),
            ("co-change only", "RelGNN, co-change only", SOFT),
            ("calls only", "RelGNN, calls only", SOFT),
            ("all but hierarchy", "RelGNN - hierarchy", BAD)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, s, title in zip(axes, [HELD, WITHIN], ["Held-out repositories", "Within-repo test"]):
        mlp, _ = hit10(res, s, NAMES["MLP"])
        vals = [hit10(res, s, name) for _, name, _ in rows]
        y = np.arange(len(rows))
        ax.barh(y, [v for v, _ in vals], color=[c for *_, c in rows], height=0.62, zorder=2)
        ax.errorbar([v for v, _ in vals], y, xerr=[e for _, e in vals], fmt="none", ecolor=INK, elinewidth=0.9,
                    capsize=2.5, zorder=3)
        for yi, (v, e), (label, *_) in zip(y, vals, rows):
            ax.text(v + e + 0.15, yi, f"{v:.1f}", va="center", fontsize=10.5,
                    weight="bold" if label in ("hierarchy only", "all but hierarchy") else "normal")
        ax.axvline(mlp, color=COLORS["MLP"], ls=(0, (4, 3)), lw=1.6, zorder=4)
        ax.text(mlp + 0.08, -0.9, f"MLP, no edges ({mlp:.1f})", ha="left", va="center", fontsize=10,
                color="#D9822B", weight="bold")
        ax.set_ylim(len(rows) - 0.5, -1.25)
        ax.set_yticks(y, [label for label, *_ in rows])
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(mlp - 3, max(v + e for v, e in vals) + 1.8)
        ax.set_xlabel("Hit@10 (%)")
        ax.set_title(title)
        value_grid(ax, "x")
        ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig5_edge_ablations")


def fig_hops(out: Path, res: dict) -> None:
    """Hit@10 of changed functions by hop distance: the gain is all at hop 1."""
    hops = ["0 (clue)", "1", "2", "3+"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    x = np.arange(len(hops))
    for ax, s, title in zip(axes, [WITHIN, HELD], ["Within-repo test", "Held-out repositories"]):
        for j, m in enumerate(["MLP", "RelGNN"]):
            by_hop = res[s][NAMES[m]]["hit@10_by_hop"]
            vals = [100 * by_hop[h][0] for h in hops]
            bars = ax.bar(x + (j - 0.5) * 0.37, vals, 0.35, color=COLORS[m], zorder=2,
                          label="MLP (no graph)" if m == "MLP" else m)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", fontsize=10.5)
        counts = [res[s]["RelGNN"]["hit@10_by_hop"][h][1] for h in hops]
        ax.set_xticks(x, [f"{h}\n{c:,} fns" for h, c in zip(hops, counts)], fontsize=10.5)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel("hops from the nearest clue")
        ax.set_title(title)
        ax.set_ylim(0, 70)
        value_grid(ax)
    axes[0].set_ylabel("Hit@10 of changed functions (%)")
    axes[1].legend(loc="upper right")
    fig.tight_layout(w_pad=3)
    save(fig, out, "fig6_recall_by_hop")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    res = json.loads((RES / "final.json").read_text(encoding="utf-8"))["results"]
    fig_issue_graph(args.out)
    fig_pipeline(args.out)
    fig_look(args.out)
    fig_main(args.out, res)
    fig_edges(args.out, res)
    fig_hops(args.out, res)
    print("font:", FONT, "| wrote", sorted(p.name for p in args.out.glob("fig*.png")))


if __name__ == "__main__":
    main()
