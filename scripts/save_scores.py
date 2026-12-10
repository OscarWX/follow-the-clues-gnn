"""Train one ranker and save its score for every node of every validation and test issue.

    python scripts/save_scores.py --repo-list configs/repos_milestone.txt --test-repos geopandas streamlink \
        --model RelGNN --seed 0

Writes cache/scores/<model>_s<seed>.pt = {(repo, issue idx): float tensor over the snapshot's nodes}.
The text reranker (scripts/text_rerank.py) takes its candidate pool from these scores.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import run_experiments as R  # noqa: E402
from clues.instances import load_caches  # noqa: E402
from clues.paths import PROJECT_ROOT, read_repo_list  # noqa: E402


def scores_path(model: str, seed: int) -> Path:
    return PROJECT_ROOT / "cache" / "scores" / f"{re.sub(r'[^A-Za-z0-9]+', '-', model).strip('-')}_s{seed}.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=[])
    ap.add_argument("--repo-list", type=Path)
    ap.add_argument("--test-repos", nargs="*", default=[])
    ap.add_argument("--model", default="RelGNN", choices=list(R.MODELS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    repos = args.repos + (read_repo_list(args.repo_list) if args.repo_list else [])

    embs, insts = load_caches(repos + args.test_repos)
    split = R.split_instances(insts, args.test_repos)
    t = time.time()
    model = R.train_model(R.MODELS[args.model], list(split["train"]), split["val"], embs, args.seed, args.epochs, args.lr)
    print(f"trained {args.model} seed {args.seed} in {(time.time() - t) / 60:.1f} min", flush=True)

    out = {}
    with torch.no_grad():
        for key in ("val", "test", "heldout"):
            for inst in split[key]:
                out[(inst["repo"], inst["idx"])] = model(inst, embs[inst["repo"]]).float()
            if split[key]:
                r = R.evaluate(lambda i: out[(i["repo"], i["idx"])], split[key])
                print(f"{key:8s} {len(split[key]):5d} issues  hit@10 {100 * r['hit@10']:.1f}  mrr {100 * r['mrr']:.1f}", flush=True)
    path = scores_path(args.model, args.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
