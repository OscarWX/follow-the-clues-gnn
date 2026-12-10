"""Which signals carry the labels? A fast probe on cached instances (no GNN, no embeddings).

Three parts, written to results/probe_<tag>.md:

  1. Label homophily per relation: if u is changed by the fix and v is related to u,
     how often is v changed too, compared with the base rate?
  2. Untrained rankers built from one signal each (dense, file-level pooling, churn,
     co-change, issue memory), with Hit@10 by hop distance from the clues.
  3. A small listwise MLP on hand-made scalar features, adding one feature group at
     a time, to see which groups add information beyond text similarity.

    python scripts/build_history.py --repo-list configs/repos_milestone.txt --repos geopandas streamlink
    python scripts/feature_probe.py --repo-list configs/repos_milestone.txt --test-repos geopandas streamlink
"""

from __future__ import annotations

import argparse
import collections
import os
import random
import statistics
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from clues.instances import CACHE_DIR, load_caches  # noqa: E402
from clues.paths import PROJECT_ROOT, read_repo_list  # noqa: E402

KS = (1, 5, 10, 20)
BUCKETS = ("0 (clue)", "1", "2", "3+")
GROUPS = ("text", "clue", "file", "hist", "cc", "mem_train", "mem_online")
CONFIGS = {
    "text": ("text",),
    "text + clue flags": ("text", "clue"),
    "text + file pooling": ("text", "file"),
    "text + scores of the enclosing file and class": ("text", "parent"),
    "text + file pooling + enclosing file and class": ("text", "file", "parent"),
    "everything (text, clue, file, enclosing, history, co-change)": ("text", "clue", "file", "parent", "hist", "cc"),
    "text + history (churn, age, size, test)": ("text", "hist"),
    "text + co-change": ("text", "cc"),
    "text + issue memory (train issues)": ("text", "mem_train"),
    "text + file + history + co-change": ("text", "file", "hist", "cc"),
    "all code signals + clue flags": ("text", "clue", "file", "hist", "cc"),
    "all + issue memory (train issues)": ("text", "clue", "file", "hist", "cc", "mem_train"),
    "all + issue memory (online)": ("text", "clue", "file", "hist", "cc", "mem_online"),
}


def group_pool(x: torch.Tensor, group: torch.Tensor, n: int, reduce: str) -> torch.Tensor:
    """Pool x over nodes that share a group id and broadcast the result back to each node."""
    out = torch.zeros(n).scatter_reduce(0, group, x, reduce, include_self=False)
    return out[group]


def prepare(inst: dict, hist: dict) -> dict:
    """Per-candidate scalar features, grouped, plus what the metrics need."""
    cand = inst["cand"].nonzero().view(-1)
    n = inst["nodes"].numel()
    pos = torch.full((n,), -1, dtype=torch.long)
    pos[cand] = torch.arange(cand.numel())
    module = hist["module"].long()[cand]
    dense, dmean = inst["dense_max"].float()[cand], inst["dense_mean"].float()[cand]
    bt, bq = inst["bm25_text"].float()[cand], inst["bm25_query"].float()[cand]
    is_class = (inst["ntype"][cand] == 3).float()

    feats = {"text": [dense, dmean, bt, bq, is_class]}
    feats["clue"] = [inst["seed_ext"].float()[cand], inst["seed_inf"].float()[cand]]

    size = group_pool(torch.ones(cand.numel()), module, n, "sum")
    file_feats = [torch.log1p(size) / 5]
    for s in (dense, bt, bq):
        top = group_pool(s, module, n, "amax")
        file_feats += [top, group_pool(s, module, n, "mean"), s - top]
    file_feats.append(group_pool(feats["clue"][1], module, n, "sum") / size)
    feats["file"] = file_feats

    # Evidence on the enclosing file node and the enclosing class node themselves
    # (GREPO embeds and retrieves files and classes too, so they carry their own scores and clue flags).
    contains = inst["edge_type"] == 0
    parent = torch.full((n,), -1, dtype=torch.long)
    parent[inst["edge_index"][1, contains]] = inst["edge_index"][0, contains]
    par = parent[cand].clamp(min=0)
    in_class = ((parent[cand] >= 0) & (inst["ntype"][par] == 3)).float()
    mod_all = hist["module"].long()[cand]
    own = [inst[k].float() for k in ("dense_max", "dense_mean", "bm25_text", "bm25_query", "seed_ext", "seed_inf")]
    feats["parent"] = [s[mod_all] for s in own] + [s[par] * in_class for s in own] + [in_class]

    churn, age = hist["churn"].float()[cand], hist["age"].float()[cand]
    feats["hist"] = [torch.log1p(churn) / 3, 1 / (1 + age), torch.log1p(age) / 7,
                     hist["is_test"].float()[cand], torch.log1p(hist["code_lines"].float()[cand]) / 5]

    ei, w = hist["cc_edge_index"].long(), hist["cc_weight"].float()
    src, dst = pos[ei[0]], pos[ei[1]]  # partner -> node, both candidates
    top10 = torch.zeros(cand.numel())
    top10[dense.topk(min(10, cand.numel())).indices] = 1.0
    c = cand.numel()
    cc = [torch.zeros(c).index_add_(0, dst, w * dense[src]),
          torch.zeros(c).scatter_reduce(0, dst, w * dense[src], "amax", include_self=False),
          torch.zeros(c).index_add_(0, dst, w * top10[src]),
          torch.zeros(c).index_add_(0, dst, w) / 10]
    cc[0] = cc[0] / 10
    feats["cc"] = cc

    for tag in ("train", "online"):
        feats[f"mem_{tag}"] = [hist[f"mem_sum_{tag}"].float()[cand].clamp(max=5) / 5, hist[f"mem_max_{tag}"].float()[cand]]

    gold = inst["gold"][inst["cand"][inst["gold"]]]
    hops = inst["hops"][cand]
    return {
        "x": {g: torch.stack(v, 1) for g, v in feats.items()},
        "gold": pos[gold],
        "n_gold": inst["n_gold"],
        "hop": torch.where(hops < 0, torch.tensor(3), hops.clamp(max=3)),
        "repo": inst["repo"],
        "module": module,
        "cc": (src, dst, w),
        "sets": {"split": inst["split"]},
    }


def score_issue(scores: torch.Tensor, p: dict) -> dict:
    order = scores.argsort(descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(1, order.numel() + 1)
    r = rank[p["gold"]]
    out = {f"hit@{k}": float((r <= k).sum()) / p["n_gold"] for k in KS}
    out["mrr"] = 1.0 / float(r.min()) if r.numel() else 0.0
    out["by_hop"] = list(zip(p["hop"][p["gold"]].tolist(), (r <= 10).tolist()))
    return out


def aggregate(per_issue: list[dict]) -> dict:
    res = {k: statistics.mean(p[k] for p in per_issue) for k in [f"hit@{k}" for k in KS] + ["mrr"]}
    hop = collections.defaultdict(list)
    for p in per_issue:
        for b, hit in p["by_hop"]:
            hop[b].append(hit)
    res["by_hop"] = [statistics.mean(hop[b]) if hop[b] else 0.0 for b in range(4)]
    return res


# ---------------------------------------------------------------- part 1: label homophily

def homophily(data: list[dict], insts: list[dict], hists: list[dict]) -> dict:
    """P(v is gold | u is gold, u ~ v) per relation, and the lift over the base rate P(v is gold)."""
    hit, tot = collections.Counter(), collections.Counter()
    base_hit = base_tot = 0
    for p, inst in zip(data, insts):
        c = p["gold"].numel() and p["x"]["text"].shape[0]
        if not c or p["gold"].numel() < 1:
            continue
        is_gold = torch.zeros(c, dtype=torch.bool)
        is_gold[p["gold"]] = True
        base_hit += int(is_gold.sum())
        base_tot += c
        cand = inst["cand"].nonzero().view(-1)
        pos = torch.full((inst["nodes"].numel(),), -1, dtype=torch.long)
        pos[cand] = torch.arange(c)
        ei, et = inst["edge_index"], inst["edge_type"]
        for name, rels in (("calls / called by", (2, 3)), ("inherits / inherited by", (4, 5))):
            m = torch.isin(et, torch.tensor(rels))
            u, v = pos[ei[0, m]], pos[ei[1, m]]
            ok = (u >= 0) & (v >= 0) & is_gold[u.clamp(min=0)]
            hit[name] += int(is_gold[v[ok]].sum())
            tot[name] += int(ok.sum())
        # siblings: same parent (class or module), and same module
        contains = et == 0
        parent = torch.full((inst["nodes"].numel(),), -1, dtype=torch.long)
        parent[ei[1, contains]] = ei[0, contains]
        for name, group in (("same parent (siblings)", parent[cand]), ("same file", p["module"])):
            ids, inv = group.unique(return_inverse=True)
            size = torch.bincount(inv)
            n_gold = torch.bincount(inv, weights=is_gold.float())
            # ordered pairs (u gold, v != u) inside each group
            hit[name] += int((n_gold * (n_gold - 1)).sum())
            tot[name] += int((n_gold * (size - 1)).sum())
        src, dst, _ = p["cc"]
        ok = is_gold[dst]
        hit["co-changed before (top 10 partners)"] += int(is_gold[src[ok]].sum())
        tot["co-changed before (top 10 partners)"] += int(ok.sum())
    base = base_hit / base_tot
    return {"base": base, "rel": {k: (hit[k] / max(1, tot[k]), tot[k]) for k in tot}}


# ---------------------------------------------------------------- part 2: untrained rankers

def untrained(p: dict) -> dict[str, torch.Tensor]:
    x = p["x"]
    dense = x["text"][:, 0]
    file_top = x["file"][:, 1]
    return {
        "Dense": dense,
        "Dense + 0.5 x best dense score in the same file": dense + 0.5 * file_top,
        "Dense + 1.0 x best dense score in the same file": dense + file_top,
        "Churn (times changed before)": x["hist"][:, 0],
        "Recency (1 / commits since last change)": x["hist"][:, 1],
        "Co-change with the dense top 10": x["cc"][:, 2],
        "Dense + co-change with the dense top 10": dense + 0.2 * x["cc"][:, 2],
        "Issue memory (train issues)": x["mem_train"][:, 1],
        "Issue memory (online)": x["mem_online"][:, 1],
    }


# ---------------------------------------------------------------- part 3: listwise MLP on features

class Probe(nn.Module):
    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _features(p: dict, groups: tuple[str, ...]) -> torch.Tensor:
    return torch.cat([p["x"][g] for g in groups], 1)


def _loss(model: Probe, p: dict, groups: tuple[str, ...]) -> torch.Tensor | None:
    if p["gold"].numel() == 0:
        return None
    return -F.log_softmax(model(_features(p, groups)), 0)[p["gold"]].mean()


def _run(path: str, name: str, seed: int, epochs: int) -> tuple[str, int, dict]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    sets = torch.load(path, weights_only=False)
    groups = CONFIGS[name]
    model = Probe(_features(sets["train"][0], groups).shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    best, best_state, patience = float("inf"), None, 0
    train = list(sets["train"])
    for _ in range(epochs):
        model.train()
        random.shuffle(train)
        for p in train:
            loss = _loss(model, p, groups)
            if loss is None:
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = statistics.mean(float(l) for l in (_loss(model, p, groups) for p in sets["val"]) if l is not None)
        if val < best - 1e-4:
            best, best_state, patience = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 6:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        res = {s: aggregate([score_issue(model(_features(p, groups)), p) for p in sets[s]])
               for s in ("test", "heldout") if sets[s]}
    return name, seed, res


def _fmt(r: dict, std: dict | None = None) -> str:
    cells = []
    for k in [f"hit@{k}" for k in KS] + ["mrr"]:
        cells.append(f"{100 * r[k]:.1f}" + (f" ± {100 * std[k]:.1f}" if std and k == "hit@10" else ""))
    cells += [f"{100 * v:.1f}" for v in r["by_hop"]]
    return " | ".join(cells)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", nargs="*", default=[])
    ap.add_argument("--repo-list", type=Path)
    ap.add_argument("--test-repos", nargs="*", default=[])
    ap.add_argument("--tag", default="main")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS), help="subset of feature-group configurations to train")
    args = ap.parse_args()
    repos = args.repos + (read_repo_list(args.repo_list) if args.repo_list else [])
    configs = [c for c in CONFIGS if c in args.configs]

    _, insts = load_caches(repos + args.test_repos)
    hists = []
    for name in dict.fromkeys(i["repo"] for i in insts):
        hists += torch.load(CACHE_DIR / f"{name}.hist.pt", weights_only=False)["features"]
    assert all(i["idx"] == h["idx"] for i, h in zip(insts, hists)), "history cache out of sync; rebuild it"
    data = [prepare(i, h) for i, h in zip(insts, hists)]
    sets = collections.defaultdict(list)
    for p in data:
        sets["heldout" if p["repo"] in args.test_repos else p["sets"]["split"]].append(p)
    sets = {k: sets.get(k, []) for k in ("train", "val", "test", "heldout")}
    names = {"test": "within-repo test", "heldout": "held-out repositories"}
    head = "| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR | " + " | ".join(f"hop {b}" for b in BUCKETS) + " |"
    rule = "| --- |" + " ---: |" * 9
    lines = [f"# Signal probe: {args.tag}", "",
             f"Issues: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()) + ". Hop columns are Hit@10 over "
             "changed functions at that hop distance from the nearest clue node.", ""]

    lines += ["## 1. Label homophily per relation", "",
              "If u is changed by the fix and v is related to u, how often is v changed too? "
              "Lift = that probability divided by the base rate (share of all candidates that are changed).", ""]
    for s in ("test", "heldout"):
        if not sets[s]:
            continue
        members = {id(p) for p in sets[s]}
        keep = [i for i, p in enumerate(data) if id(p) in members]
        h = homophily([data[i] for i in keep], [insts[i] for i in keep], [hists[i] for i in keep])
        lines += [f"**{names[s]}** (base rate {100 * h['base']:.2f}%)", "",
                  "| Relation u ~ v | P(v changed given u changed) | Lift | Pairs |", "| --- | ---: | ---: | ---: |"]
        for k, (p_, n_) in h["rel"].items():
            lines.append(f"| {k} | {100 * p_:.1f}% | {p_ / h['base']:.1f}x | {n_} |")
        lines.append("")
    print("\n".join(lines), flush=True)

    part2 = ["## 2. Untrained rankers, one signal each", ""]
    for s in ("test", "heldout"):
        if not sets[s]:
            continue
        part2 += [f"**{names[s]}**", "", head, rule]
        for name in untrained(sets[s][0]):
            r = aggregate([score_issue(untrained(p)[name], p) for p in sets[s]])
            part2.append(f"| {name} | {_fmt(r)} |")
        part2.append("")
    print("\n".join(part2), flush=True)
    lines += part2

    t = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "probe_sets.pt")
        torch.save(sets, path)
        runs = collections.defaultdict(lambda: collections.defaultdict(list))
        with ProcessPoolExecutor(args.workers) as pool:
            futs = [pool.submit(_run, path, name, seed, args.epochs) for name in configs for seed in range(args.seeds)]
            for fut in as_completed(futs):
                name, seed, res = fut.result()
                for s, r in res.items():
                    runs[name][s].append(r)
                print(f"  done {name} seed {seed} ({time.time() - t:.0f}s)", flush=True)
    part3 = ["## 3. Listwise MLP on scalar features, by feature group", "",
             f"Two hidden layers of 64 units, no embeddings, no message passing; mean over {args.seeds} seeds "
             "(± std for Hit@10), early stopping on validation loss.", ""]
    for s in ("test", "heldout"):
        if not sets[s]:
            continue
        part3 += [f"**{names[s]}**", "", head, rule]
        for name in configs:
            rs = runs[name][s]
            keys = [f"hit@{k}" for k in KS] + ["mrr"]
            mean = {k: statistics.mean(r[k] for r in rs) for k in keys}
            mean["by_hop"] = [statistics.mean(r["by_hop"][b] for r in rs) for b in range(4)]
            std = {k: statistics.stdev(r[k] for r in rs) if len(rs) > 1 else 0.0 for k in keys}
            part3.append(f"| {name} | {_fmt(mean, std)} |")
        part3.append("")
    print("\n".join(part3), flush=True)
    lines += part3

    out = PROJECT_ROOT / "results" / f"probe_{args.tag}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
