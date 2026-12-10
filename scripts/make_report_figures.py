"""Figures for the final report, from results/final.json, scale*.json and a few probe numbers.

    python scripts/make_report_figures.py --out <folder>

Numbers that are not in a JSON file (hop shares of all candidates, label homophily, the
text reranker) are copied from results/probe_final.md, results/rerank_swerank-s0.md and
section 2.2 of the Colab, and marked as such below.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

SETS = ["within-repo test", "held-out repositories", "held-out repositories, last 20% of issues"]
SET_LABELS = ["within-repo test\n(311 issues)", "held-out repos\n(1,398 issues)", "held-out repos, last 20%\n(280 issues)"]
HOPS = ["0 (clue)", "1", "2", "3+"]
COLORS = {"Dense": "#8C8C8C", "MLP": "#DD8452", "R-GCN": "#55A868", "RelGNN": "#4C72B0", "RelGNN + text": "#8172B3"}
NAMES = {"Dense": "Dense (GREPO embeddings)", "MLP": "MLP on node features (no graph)",
         "R-GCN": "R-GCN (mean, structural edges)", "RelGNN": "RelGNN"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


FORMATS = ["pdf"]


def save(fig, out: Path, name: str) -> None:
    for ext in FORMATS:
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)


def load(tag: str) -> dict:
    return json.loads((RES / f"{tag}.json").read_text(encoding="utf-8"))["results"]


def hit10(res: dict, s: str, name: str) -> tuple[float, float]:
    m = res[s][name]
    return 100 * m["hit@10"], 100 * m.get("hit@10_std", 0.0)


def fig_data(out: Path) -> None:
    """Where changed functions sit relative to the clues, and label homophily per relation."""
    gold_share = [33.2, 23.7, 20.4, 22.7]        # within-repo test, Colab section 2.2
    cand_share = [3.5, 8.2, 20.5, 67.8]
    relations = ["calls", "inherits", "same class\n(siblings)", "same file", "changed together\nbefore"]
    lift_within = [30.0, 47.7, 34.9, 35.1, 35.5]  # results/probe_final.md, section 1
    lift_held = [57.5, 52.5, 72.2, 91.3, 73.2]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1, 0.8, 1.35]})
    x = np.arange(4)
    axes[0].bar(x - 0.2, gold_share, 0.4, color="#C44E52", label="changed functions")
    axes[0].bar(x + 0.2, cand_share, 0.4, color="#BBBBBB", label="all candidates")
    axes[0].set_xticks(x, HOPS)
    axes[0].set_xlabel("hops from the nearest clue")
    axes[0].set_ylabel("share (%)")
    axes[0].set_title("(a) Where the fixes are")
    axes[0].legend(frameon=False)

    lift = [g / c for g, c in zip(gold_share, cand_share)]
    axes[1].bar(x, lift, 0.6, color="#4C72B0")
    axes[1].axhline(1, color="black", lw=0.7, ls="--")
    axes[1].set_xticks(x, HOPS)
    axes[1].set_xlabel("hops from the nearest clue")
    axes[1].set_ylabel("lift over chance")
    axes[1].set_title("(b) Distance stops mattering at 2")
    axes[1].set_ylim(0, 11)
    for xi, v in zip(x, lift):
        axes[1].text(xi, v + 0.2, f"{v:.1f}x", ha="center", fontsize=7)

    y = np.arange(len(relations))
    axes[2].barh(y - 0.2, lift_within, 0.4, color="#4C72B0", label="within-repo test")
    axes[2].barh(y + 0.2, lift_held, 0.4, color="#DD8452", label="held-out repos")
    axes[2].set_yticks(y, relations)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("lift: P(v changed | u changed) / base rate")
    axes[2].set_title("(c) Changed functions come in clusters")
    axes[2].set_xlim(0, 100)
    axes[2].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "fig_data")
    plt.close(fig)


def fig_main(out: Path, res: dict) -> None:
    """Hit@10 of the main models on the three test sets."""
    rerank = [42.4, 50.4, 47.2]                    # results/rerank_swerank-s0.md, RelGNN seed 0 + SweRankEmbed
    models = ["Dense", "MLP", "R-GCN", "RelGNN"]
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    width = 0.17
    x = np.arange(len(SETS))
    for j, m in enumerate(models):
        vals = [hit10(res, s, NAMES[m]) for s in SETS]
        ax.bar(x + (j - 2) * width, [v for v, _ in vals], width, yerr=[e for _, e in vals], capsize=1.5,
               color=COLORS[m], label=m if m != "MLP" else "MLP (same inputs, no graph)",
               error_kw={"lw": 0.7})
    ax.bar(x + 2 * width, rerank, width, color=COLORS["RelGNN + text"], hatch="///", edgecolor="white",
           label="RelGNN + text reranker (1 seed)")
    ax.set_xticks(x, SET_LABELS)
    ax.set_ylabel("Hit@10 (%)")
    ax.set_ylim(20, 56)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.18))
    fig.tight_layout()
    save(fig, out, "fig_main")
    plt.close(fig)


def fig_edges(out: Path, res: dict) -> None:
    """Edge-type ablations: Hit@10 of RelGNN variants, within-repo and held-out."""
    rows = [("all edges (RelGNN)", "RelGNN"),
            ("hierarchy only", "RelGNN, hierarchy only"),
            ("calls only", "RelGNN, calls only"),
            ("co-change only", "RelGNN, co-change only"),
            ("all but hierarchy", "RelGNN - hierarchy"),
            ("all but calls", "RelGNN - calls"),
            ("all but inherits", "RelGNN - inherits"),
            ("all but co-change", "RelGNN - co-change")]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
    for ax, s, title in zip(axes, SETS[:2], ["within-repo test", "held-out repositories"]):
        mlp, _ = hit10(res, s, NAMES["MLP"])
        vals = [hit10(res, s, name) for _, name in rows]
        colors = ["#4C72B0"] + ["#2F6B3B" if label == "hierarchy only" else "#C44E52" if label == "all but hierarchy"
                                else "#9DB4D6" for label, _ in rows[1:]]
        y = np.arange(len(rows))
        ax.barh(y, [v for v, _ in vals], xerr=[e for _, e in vals], color=colors, height=0.65,
                error_kw={"lw": 0.7, "capsize": 1.5})
        ax.axvline(mlp, color=COLORS["MLP"], ls="--", lw=1, label="MLP (no edges)")
        ax.set_yticks(y, [label for label, _ in rows])
        ax.set_xlim(mlp - 3, max(v for v, _ in vals) + 1.5)
        ax.set_xlabel("Hit@10 (%)")
        ax.set_title(title)
    axes[0].invert_yaxis()                         # shared y axis: inverting both would undo it
    axes[1].legend(frameon=False, loc="center right")
    fig.tight_layout()
    save(fig, out, "fig_edges")
    plt.close(fig)


def fig_hops(out: Path, res: dict) -> None:
    """Hit@10 of changed functions by hop distance from the nearest clue."""
    models = ["Dense", "MLP", "R-GCN", "RelGNN"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.2), sharey=True)
    x = np.arange(len(HOPS))
    for ax, s, title in zip(axes, SETS[:2], ["within-repo test", "held-out repositories"]):
        for j, m in enumerate(models):
            by_hop = res[s][NAMES[m]]["hit@10_by_hop"]
            ax.bar(x + (j - 1.5) * 0.2, [100 * by_hop[h][0] for h in HOPS], 0.2, color=COLORS[m], label=m)
        counts = [res[s]["RelGNN"]["hit@10_by_hop"][h][1] for h in HOPS]
        ax.set_xticks(x, [f"{h}\n({c:,} fns)" for h, c in zip(HOPS, counts)])
        ax.set_xlabel("hops from the nearest clue")
        ax.set_title(title)
    axes[0].set_ylabel("Hit@10 of changed functions (%)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_hops")
    plt.close(fig)


def fig_scale(out: Path) -> None:
    """Held-out Hit@10 against the number of training repositories."""
    tags = {5: "scale5", 10: "scale10", 15: "final"}
    issues = {5: 176, 10: 460, 15: 1103}
    s = SETS[1]
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    for m in ["MLP", "RelGNN"]:
        vals = [hit10(load(tag), s, NAMES[m]) for tag in tags.values()]
        ax.errorbar(list(tags), [v for v, _ in vals], yerr=[e for _, e in vals], marker="o", ms=3.5, lw=1.2,
                    capsize=2, color=COLORS[m], label=m)
    ax.set_xticks(list(tags), [f"{k}\n({issues[k]:,} issues)" for k in tags])
    ax.set_xlabel("training repositories")
    ax.set_ylabel("held-out Hit@10 (%)")
    ax.set_ylim(43, 51)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_scale")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RES / "figures")
    ap.add_argument("--png", action="store_true", help="also write PNG previews")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.png:
        FORMATS.append("png")
    res = load("final")
    fig_data(args.out)
    fig_main(args.out, res)
    fig_edges(args.out, res)
    fig_hops(args.out, res)
    fig_scale(args.out)
    print("wrote", sorted(p.name for p in args.out.glob("fig_*.pdf")))


if __name__ == "__main__":
    main()
