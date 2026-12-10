"""Baselines and trained rankers on cached GREPO instances; writes results/<tag>.json and .md.

    python scripts/build_cache.py --repo-list configs/repos_dev.txt
    python scripts/run_experiments.py --repo-list configs/repos_dev.txt --tag dev

    python scripts/build_history.py --repo-list configs/repos_dev.txt       # needed by the final-report models
    python scripts/run_experiments.py --repo-list configs/repos_dev.txt --tag dev --milestone --select mrr

Metrics follow GREPO: Hit@K is per-issue recall at K over *all* changed functions
(ones missing from the snapshot count as misses), averaged over test issues; MRR
uses the first gold node. Trained models are early-stopped on validation loss
(``--select mrr`` gives the milestone behaviour) and reported as mean ± std over ``--seeds``.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from clues.instances import load_caches  # noqa: E402
from clues.metrics import KS  # noqa: E402
from clues.models import Ranker, baseline_scores, listwise_loss  # noqa: E402
from clues.paths import PROJECT_ROOT, read_repo_list  # noqa: E402

HOP_BUCKETS = ("0 (clue)", "1", "2", "3+", "unreached")

SIZE_BUCKETS = ("1", "2-3", "4-10", "11+")

# Milestone models: text scores, node type, and a product of projected code and query embeddings.
MILESTONE = {
    "MLP, no clue flags": dict(graph="none", use_seed=False),
    "MLP + clue flags": dict(graph="none", use_seed=True),
    "R-GCN, no clue flags": dict(graph="rgcn", use_seed=False),
    "GraphSAGE + clue flags": dict(graph="sage", use_seed=True),
    "Seeded R-GCN (ours)": dict(graph="rgcn", use_seed=True),
    "Seeded R-GCN, 1 layer": dict(graph="rgcn", use_seed=True, layers=1),
    "Seeded R-GCN, 3 layers": dict(graph="rgcn", use_seed=True, layers=3),
}

# Final-report models. Every model gets the same node inputs (text scores, node type, clue
# flags, change-history features; no embeddings) and differs from "RelGNN" in one thing.
HIERARCHY, CALLS, INHERITS, CO_CHANGE = (0, 1), (2, 3), (4, 5), (6,)
BASE = dict(graph="rel", layers=3, use_emb=False, use_hist=True, use_seed=True, dropout=0.1, jk=True)
FINAL = {
    "MLP on node features (no graph)": dict(BASE, graph="none"),
    "R-GCN (mean, structural edges)": dict(BASE, graph="rgcn"),
    "RelGNN": dict(BASE),
    # which relations matter
    "RelGNN - hierarchy": dict(BASE, relations=CALLS + INHERITS + CO_CHANGE),
    "RelGNN - calls": dict(BASE, relations=HIERARCHY + INHERITS + CO_CHANGE),
    "RelGNN - inherits": dict(BASE, relations=HIERARCHY + CALLS + CO_CHANGE),
    "RelGNN - co-change": dict(BASE, relations=HIERARCHY + CALLS + INHERITS),
    "RelGNN, hierarchy only": dict(BASE, relations=HIERARCHY),
    "RelGNN, calls only": dict(BASE, relations=CALLS),
    "RelGNN, co-change only": dict(BASE, relations=CO_CHANGE),
    # which inputs matter
    "RelGNN - history features": dict(BASE, use_hist=False),
    "RelGNN - clue flags": dict(BASE, use_seed=False),
    "RelGNN + embeddings": dict(BASE, use_emb=True),
    # aggregation and depth
    "RelGNN, mean only": dict(BASE, aggrs=("mean",)),
    "RelGNN, max only": dict(BASE, aggrs=("max",)),
    "RelGNN, 1 layer": dict(BASE, layers=1),
    "RelGNN, 2 layers": dict(BASE, layers=2),
    "RelGNN, 4 layers": dict(BASE, layers=4),
}
MODELS = {**MILESTONE, **FINAL}


def _bucket(h: int) -> str:
    return "unreached" if h < 0 else "0 (clue)" if h == 0 else "3+" if h >= 3 else str(h)


def _size_bucket(n: int) -> str:
    return "1" if n == 1 else "2-3" if n <= 3 else "4-10" if n <= 10 else "11+"


def score_issue(scores: torch.Tensor, inst: dict) -> dict:
    """Metrics for one issue, plus per-gold-node hit@10 tagged by hop distance."""
    cand = inst["cand"].nonzero().view(-1)
    order = cand[scores[cand].argsort(descending=True)]
    gold = set(inst["gold"].tolist())
    out = {f"hit@{k}": len(gold & set(order[:k].tolist())) / inst["n_gold"] for k in KS}
    hits = [i for i, v in enumerate(order.tolist(), 1) if v in gold]
    out["mrr"] = 1.0 / hits[0] if hits else 0.0
    top10 = set(order[:10].tolist())
    out["by_hop"] = [(_bucket(int(inst["hops"][g])), g in top10) for g in gold]
    out["n_missing"] = inst["n_gold"] - len(gold)
    return out


def aggregate(per_issue: list[dict], insts: list[dict]) -> dict:
    keys = [f"hit@{k}" for k in KS] + ["mrr"]
    res = {k: sum(p[k] for p in per_issue) / len(per_issue) for k in keys}
    hop = collections.defaultdict(list)
    for p in per_issue:
        for b, hit in p["by_hop"]:
            hop[b].append(hit)
    res["hit@10_by_hop"] = {b: (sum(hop[b]) / len(hop[b]), len(hop[b])) for b in HOP_BUCKETS if hop[b]}
    repo, size = collections.defaultdict(list), collections.defaultdict(list)
    for p, inst in zip(per_issue, insts):
        repo[inst["repo"]].append(p)
        size[_size_bucket(inst["n_gold"])].append(p["hit@10"])
    res["hit@10_by_repo"] = {r: (sum(p["hit@10"] for p in v) / len(v), len(v)) for r, v in repo.items()}
    res["by_repo"] = {r: {k: sum(p[k] for p in v) / len(v) for k in keys} for r, v in repo.items()}
    res["hit@10_by_size"] = {b: (sum(size[b]) / len(size[b]), len(size[b])) for b in SIZE_BUCKETS if size[b]}
    res["n"] = len(per_issue)
    return res


def evaluate(fn, insts: list[dict]) -> dict:
    return aggregate([score_issue(fn(inst), inst) for inst in insts], insts)


def train_model(cfg: dict, train: list[dict], val: list[dict], embs: dict, seed: int, epochs: int, lr: float,
                select: str = "loss", patience: int = 6) -> Ranker:
    """Train one ranker, one issue per step, and keep the epoch that is best on validation.

    ``select="loss"`` keeps the lowest validation listwise loss (smooth, and it counts every
    changed function); ``select="mrr"`` keeps the highest MRR, as in the milestone runs.
    """
    torch.manual_seed(seed)
    random.seed(seed)
    model = Ranker(**cfg)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    best, best_state, bad = -float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        random.shuffle(train)
        for inst in train:
            loss = listwise_loss(model(inst, embs[inst["repo"]]), inst)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            if select == "mrr":
                score = evaluate(lambda i: model(i, embs[i["repo"]]), val)["mrr"]
            else:
                losses = [listwise_loss(model(i, embs[i["repo"]]), i) for i in val]
                score = -statistics.mean(float(x) for x in losses if x is not None)
        if score > best + 1e-4:
            best, best_state, bad = score, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


_WORKER: dict = {}


def _init_worker(names: list[str], test_repos: list[str], threads: int, train_repos: list[str] | None = None) -> None:
    """Each worker process loads the caches once and keeps them for all its jobs."""
    torch.set_num_threads(threads)
    embs, insts = load_caches(names + test_repos)
    _WORKER.update(embs=embs, split=split_instances(insts, test_repos, train_repos))


def split_instances(insts: list[dict], test_repos: list[str], train_repos: list[str] | None = None) -> dict[str, list[dict]]:
    """train / val / test from each training repository's own split; held-out repositories are test-only.

    ``heldout`` is every issue of the held-out repositories. ``heldout_test`` is the last 20%
    of their issues, the same split GREPO evaluates on. ``train_repos`` limits the training
    issues to those repositories (for the data-scaling curve); validation and test sets stay whole.
    """
    split = collections.defaultdict(list)
    for inst in insts:
        if inst["repo"] in test_repos:
            split["heldout"].append(inst)
            if inst["split"] == "test":
                split["heldout_test"].append(inst)
        elif inst["split"] != "train" or train_repos is None or inst["repo"] in train_repos:
            split[inst["split"]].append(inst)
    return split


# name of each evaluation set -> (key in the split, file suffix)
TEST_SETS = {
    "within-repo test": ("test", "within-repo"),
    "held-out repositories": ("heldout", "held-out"),
    "held-out repositories, last 20% of issues": ("heldout_test", "held-out-last20"),
}


def _run_job(name: str, seed: int, epochs: int, lr: float, sets: list[str], select: str) -> tuple[str, int, dict]:
    embs, split = _WORKER["embs"], _WORKER["split"]
    model = train_model(MODELS[name], list(split["train"]), split["val"], embs, seed, epochs, lr, select)
    with torch.no_grad():
        res = {s: evaluate(lambda i: model(i, embs[i["repo"]]), split[TEST_SETS[s][0]]) for s in sets}
    return name, seed, res


def _mean_std(runs: list[dict]) -> dict:
    out = {}
    keys = [f"hit@{k}" for k in KS] + ["mrr"]
    for k in keys:
        vals = [r[k] for r in runs]
        out[k] = statistics.mean(vals)
        out[k + "_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
    for key in ("hit@10_by_hop", "hit@10_by_repo", "hit@10_by_size"):
        out[key] = {b: (statistics.mean(r[key][b][0] for r in runs), runs[0][key][b][1]) for b in runs[0][key]}
    out["by_repo"] = {repo: {k: statistics.mean(r["by_repo"][repo][k] for r in runs) for k in keys}
                      for repo in runs[0]["by_repo"]}
    out["n"] = runs[0]["n"]
    return out


def write_markdown(results: dict, path: Path, header: str, detail: list[str] | None = None) -> None:
    cols = [f"hit@{k}" for k in KS] + ["mrr"]
    lines = [header, "", "| Method | " + " | ".join(c.replace("hit", "Hit") .replace("mrr", "MRR") for c in cols) + " |",
             "| --- |" + " ---: |" * len(cols)]
    for name, r in results.items():
        cells = [f"{100 * r[c]:.1f}" + (f" ± {100 * r[c + '_std']:.1f}" if c + "_std" in r else "") for c in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    first = next(iter(results.values()))
    buckets = [b for b in HOP_BUCKETS if b in first["hit@10_by_hop"]]
    lines += ["", "Hit@10 over gold functions, by hop distance from the nearest clue node "
              "(count of gold functions in parentheses):", "",
              "| Method | " + " | ".join(f"{b} ({first['hit@10_by_hop'][b][1]})" for b in buckets) + " |",
              "| --- |" + " ---: |" * len(buckets)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{100 * r['hit@10_by_hop'].get(b, (0, 0))[0]:.1f}" for b in buckets) + " |")
    sizes = [b for b in SIZE_BUCKETS if b in first["hit@10_by_size"]]
    lines += ["", "Hit@10 by the number of functions the fix changed (number of test issues in parentheses):", "",
              "| Method | " + " | ".join(f"{b} ({first['hit@10_by_size'][b][1]})" for b in sizes) + " |",
              "| --- |" + " ---: |" * len(sizes)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{100 * r['hit@10_by_size'][b][0]:.1f}" for b in sizes) + " |")
    repos = list(first["hit@10_by_repo"])
    lines += ["", "Hit@10 by test repository (number of test issues in parentheses):", "",
              "| Method | " + " | ".join(f"{r} ({first['hit@10_by_repo'][r][1]})" for r in repos) + " |",
              "| --- |" + " ---: |" * len(repos)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{100 * r['hit@10_by_repo'][x][0]:.1f}" for x in repos) + " |")
    for repo in [x for x in (detail or []) if x in repos]:
        lines += ["", f"All metrics on {repo} ({first['hit@10_by_repo'][repo][1]} issues):", "",
                  "| Method | " + " | ".join(c.replace("hit", "Hit").replace("mrr", "MRR") for c in cols) + " |",
                  "| --- |" + " ---: |" * len(cols)]
        for name, r in results.items():
            lines.append(f"| {name} | " + " | ".join(f"{100 * r['by_repo'][repo][c]:.1f}" for c in cols) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=[])
    ap.add_argument("--repo-list", type=Path)
    ap.add_argument("--tag", default="dev")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--models", nargs="*", default=list(FINAL), help="model names to train (default: the final-report set)")
    ap.add_argument("--milestone", action="store_true", help="train the milestone set instead of the final-report set")
    ap.add_argument("--select", choices=("loss", "mrr"), default="loss", help="validation criterion for early stopping")
    ap.add_argument("--test-repos", nargs="*", default=[], help="held-out repositories: every issue is test-only")
    ap.add_argument("--workers", type=int, default=4, help="parallel (model, seed) training jobs")
    ap.add_argument("--threads", type=int, default=3, help="torch threads per worker")
    ap.add_argument("--detail-repos", nargs="*", default=None,
                    help="repositories that get a full Hit@K table (default: the held-out repositories)")
    ap.add_argument("--fresh", action="store_true", help="ignore finished runs saved in results/<tag>.runs.jsonl")
    ap.add_argument("--train-repos", type=int, default=None,
                    help="train on the first N training repositories only (validation and test sets are unchanged)")
    args = ap.parse_args()
    if args.milestone:
        args.models = list(MILESTONE)
    unknown = [m for m in args.models if m not in MODELS]
    if unknown:
        ap.error(f"unknown models {unknown}; choose from {list(MODELS)}")
    repos = args.repos + (read_repo_list(args.repo_list) if args.repo_list else [])

    embs, insts = load_caches(repos + args.test_repos)
    if any(MODELS[m].get("use_hist") or MODELS[m].get("graph") == "rel" for m in args.models) and "hist" not in insts[0]:
        ap.error("these models need the history cache; run scripts/build_history.py first")
    train_repos = repos[: args.train_repos] if args.train_repos else None
    split = split_instances(insts, args.test_repos, train_repos)
    test_sets = {s: split[key] for s, (key, _) in TEST_SETS.items() if split[key]}
    stats = {
        "repos": repos,
        "train_repos": train_repos or repos,
        "test_repos": args.test_repos,
        "issues": {k: len(v) for k, v in split.items()},
        "mean_alive_nodes": statistics.mean(i["nodes"].numel() for i in insts),
        "mean_candidates": statistics.mean(int(i["cand"].sum()) for i in insts),
        "mean_clues": statistics.mean(int((i["seed_ext"] | i["seed_inf"]).sum()) for i in insts),
        "mean_gold": statistics.mean(i["n_gold"] for i in insts),
        "gold_missing_from_snapshot": sum(i["n_gold"] - i["gold"].numel() for i in insts) / sum(i["n_gold"] for i in insts),
    }
    print(json.dumps(stats, indent=1), flush=True)

    results = {s: {} for s in test_sets}
    for s, test in test_sets.items():
        for name in baseline_scores(test[0]):
            r = results[s][name] = evaluate(lambda i, n=name: baseline_scores(i)[n], test)
            print(f"[{s}] {name:40s} hit@10 {100 * r['hit@10']:.1f}  mrr {100 * r['mrr']:.1f}", flush=True)
    test_sets = list(test_sets)  # the workers load their own copy of the data; free this one (about 2 GB)
    del embs, insts, split

    # Every finished (model, seed) run is appended to a .runs.jsonl file, so an interrupted
    # experiment continues where it stopped when the same command is run again.
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    runs_path = out_dir / f"{args.tag}.runs.jsonl"
    settings = {"repos": repos, "test_repos": args.test_repos, "train_repos": train_repos,
                "epochs": args.epochs, "lr": args.lr, "select": args.select}
    runs = collections.defaultdict(lambda: {s: [] for s in test_sets})
    done = set()
    if runs_path.exists() and not args.fresh:
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec["settings"] == settings and rec["model"] in args.models and rec["seed"] < args.seeds \
                    and (rec["model"], rec["seed"]) not in done and set(rec["results"]) == set(test_sets):
                done.add((rec["model"], rec["seed"]))
                for s in test_sets:
                    runs[rec["model"]][s].append(rec["results"][s])
        print(f"resuming: {len(done)} finished runs found in {runs_path.name}", flush=True)
    elif runs_path.exists():
        runs_path.unlink()

    t = time.time()
    jobs = [(name, seed) for name in args.models for seed in range(args.seeds) if (name, seed) not in done]
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(repos, args.test_repos, args.threads, train_repos)) as pool:
        futures = [pool.submit(_run_job, name, seed, args.epochs, args.lr, test_sets, args.select) for name, seed in jobs]
        for n_done, fut in enumerate(as_completed(futures), 1):
            name, seed, res = fut.result()
            for s in test_sets:
                runs[name][s].append(res[s])
            with runs_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"model": name, "seed": seed, "settings": settings, "results": res}) + "\n")
            print(f"  done {n_done}/{len(jobs)} {name} seed {seed}: " +
                  ", ".join(f"{TEST_SETS[s][1]} {100 * res[s]['hit@10']:.1f}" for s in test_sets) +
                  f" ({time.time() - t:.0f}s)", flush=True)
    for name in args.models:
        for s in test_sets:
            r = results[s][name] = _mean_std(runs[name][s])
            print(f"[{s}] {name:40s} hit@10 {100 * r['hit@10']:.1f} ± {100 * r['hit@10_std']:.1f}  "
                  f"mrr {100 * r['mrr']:.1f}", flush=True)

    (out_dir / f"{args.tag}.json").write_text(json.dumps({"stats": stats, "results": results}, indent=1), encoding="utf-8")
    detail = args.test_repos if args.detail_repos is None else args.detail_repos
    for s, res in results.items():
        header = (f"# Results: {args.tag}, {s}\n\nTraining repositories: {len(train_repos or repos)}; held-out: {args.test_repos or 'none'}; "
                  f"issues by split: {stats['issues']}. On average {stats['mean_alive_nodes']:.0f} alive nodes, "
                  f"{stats['mean_candidates']:.0f} candidates, {stats['mean_clues']:.0f} clue nodes and "
                  f"{stats['mean_gold']:.1f} changed functions per issue. Trained models: mean ± std over {args.seeds} seeds.")
        path = out_dir / f"{args.tag}_{TEST_SETS[s][1]}.md"
        write_markdown(res, path, header, detail)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
