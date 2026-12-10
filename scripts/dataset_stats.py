"""Per-repository statistics: issue counts, stack traces, and clue-to-fix hop distances.

The hop distance answers RQ2's first question (how far is the fix from the clues?)
on the snapshot alive at issue time, ignoring the version-history edges.

    python scripts/dataset_stats.py --repo-list configs/repos_dev.txt
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from clues.grepo import Repo  # noqa: E402
from clues.paths import read_repo_list  # noqa: E402
from clues.traceback import parse_tracebacks  # noqa: E402

STRUCTURAL_EDGES = (0, 1, 2, 3, 4, 5)  # contains, calls, inherits (+ reverses); not version links
MAX_HOPS = 6


def hop_distances(edge_index: torch.Tensor, num_nodes: int, sources: list[int], max_hops: int) -> torch.Tensor:
    """BFS distance from the nearest source to every node (-1 if farther than max_hops)."""
    dist = torch.full((num_nodes,), -1, dtype=torch.long)
    if not sources:
        return dist
    frontier = torch.zeros(num_nodes, dtype=torch.bool)
    frontier[sources] = True
    dist[frontier] = 0
    src, dst = edge_index
    for h in range(1, max_hops + 1):
        reached = torch.zeros(num_nodes, dtype=torch.bool)
        reached[dst[frontier[src]]] = True
        reached &= dist < 0
        if not reached.any():
            break
        dist[reached] = h
        frontier = reached
    return dist


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=[])
    ap.add_argument("--repo-list", type=Path)
    args = ap.parse_args()
    repos = args.repos + (read_repo_list(args.repo_list) if args.repo_list else [])

    total = collections.Counter()
    for name in repos:
        repo = Repo(name)
        g = repo.graph
        keep = torch.isin(g.edge_attr, torch.tensor(STRUCTURAL_EDGES))
        train, test = repo.split()
        hops = collections.Counter()
        n_trace = n_alive = 0
        for issue in repo.issues:
            n_trace += bool(parse_tracebacks(issue.text))
            alive = repo.alive(issue.time)
            n_alive += int(alive.sum())
            ei = g.edge_index[:, keep]
            ei = ei[:, alive[ei[0]] & alive[ei[1]]]
            dist = hop_distances(ei, g.num_nodes, issue.anchors, MAX_HOPS)
            for v in issue.gold_funcs:
                hops[int(dist[v]) if dist[v] >= 0 else f">{MAX_HOPS}"] += 1
        n = len(repo.issues)
        print(f"\n{name}: {n} issues (train {len(train)} / test {len(test)}), "
              f"{g.num_nodes} nodes over history, ~{n_alive / max(n, 1):.0f} alive per issue, "
              f"{n_trace} issues with a stack trace")
        gold_total = sum(hops.values())
        dist_str = ", ".join(f"{k}: {v / gold_total:.0%}" for k, v in sorted(hops.items(), key=lambda kv: str(kv[0])))
        print(f"  clue-to-fix hops over {gold_total} gold functions: {dist_str}")
        total.update(issues=n, traces=n_trace)
    print(f"\nall: {total['issues']} issues, {total['traces']} with a stack trace")


if __name__ == "__main__":
    main()
