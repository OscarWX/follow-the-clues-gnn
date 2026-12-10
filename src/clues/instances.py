"""Turn GREPO issues into per-issue ranking instances that every method shares.

One instance is the code graph alive at issue time plus everything a ranker may use:

  * ``nodes``: global node ids of the alive snapshot (local index = position here)
  * ``edge_index`` / ``edge_type``: structural edges between alive nodes, types 0-5
    (contains, calls, inherits and their reverses; version links are dropped)
  * ``ntype``: node type 0-4; ``cand``: classes and functions, the things we rank
  * ``seed_ext`` / ``seed_inf``: GREPO's clue nodes (extractor = named in the issue,
    inferer = guessed by an LLM)
  * ``dense_max`` / ``dense_mean``: cosine similarity between the node's code embedding
    and the issue's 5 rewritten-query embeddings (GREPO's 4096-d vectors)
  * ``bm25_text`` / ``bm25_query``: BM25 of the node's path + name + code against the
    raw issue text and against the rewritten queries, scaled to [0, 1] per issue
  * ``qemb``: mean query embedding; ``hops``: BFS distance from the nearest clue
  * ``gold``: local indices of changed functions that are alive; ``n_gold``: all of them

Each repository is cached once as ``<cache>/<repo>.pt`` with its node embeddings,
so training never touches the raw GREPO files. The dense scores above use the full
4096-d vectors; the cached ``emb`` and ``qemb`` (model inputs) are compressed to
``REDUCED_DIM`` with one fixed random projection shared by all repositories, which
keeps inner products approximately (Johnson-Lindenstrauss) at 1/16 of the memory.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from .grepo import Issue, Repo
from .paths import PROJECT_ROOT

STRUCTURAL_EDGES = (0, 1, 2, 3, 4, 5)
CANDIDATE_TYPES = (3, 4)
MAX_HOPS = 6
MAX_DOC_TOKENS = 1500
REDUCED_DIM = 256
CACHE_DIR = PROJECT_ROOT / "cache"


def _projection(dim: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(224)
    return torch.randn(dim, REDUCED_DIM, generator=gen) / REDUCED_DIM ** 0.5

_SPLIT_RE = re.compile(r"[A-Za-z][a-z]+|[A-Z]+(?![a-z])|\d+")


def tokenize(text: str) -> list[str]:
    """Lower-cased word pieces; splits snake_case, camelCase, paths, and dotted names."""
    return [t.lower() for t in _SPLIT_RE.findall(text) if len(t) > 1]


def bfs_hops(edge_index: torch.Tensor, n: int, sources: torch.Tensor, max_hops: int = MAX_HOPS) -> torch.Tensor:
    """Hop distance from the nearest source to every node; -1 when unreachable within max_hops."""
    dist = torch.full((n,), -1, dtype=torch.long)
    if sources.numel() == 0:
        return dist
    frontier = torch.zeros(n, dtype=torch.bool)
    frontier[sources] = True
    dist[frontier] = 0
    src, dst = edge_index
    for h in range(1, max_hops + 1):
        reached = torch.zeros(n, dtype=torch.bool)
        reached[dst[frontier[src]]] = True
        reached &= dist < 0
        if not reached.any():
            break
        dist[reached] = h
        frontier = reached
    return dist


def _bm25_scores(query: list[str], docs: list[list[str]]) -> torch.Tensor:
    from rank_bm25 import BM25Okapi

    if not query or not docs:
        return torch.zeros(len(docs))
    s = torch.tensor(BM25Okapi(docs).get_scores(query), dtype=torch.float)
    return s / s.max() if s.max() > 0 else s


def _load_embeddings(repo: Repo) -> torch.Tensor:
    from safetensors.torch import load_file

    emb = load_file(str(repo.paths.content_emb))["embeddings"]
    index = json.loads(Path(str(repo.paths.content_emb).replace("_embeddings.safetensors", "_embedding_index.json")).read_text())
    out = torch.zeros(repo.graph.num_nodes, emb.shape[1])
    out[torch.tensor(index["node_ids"])] = emb.float()
    return F.normalize(out, dim=1).half()


def build_instance(repo: Repo, issue: Issue, emb: torch.Tensor, qemb: torch.Tensor, docs: list[list[str]]) -> dict:
    g = repo.graph
    alive = repo.alive(issue.time)
    nodes = alive.nonzero().view(-1)
    local = torch.full((g.num_nodes,), -1, dtype=torch.long)
    local[nodes] = torch.arange(nodes.numel())

    keep = torch.isin(g.edge_attr, torch.tensor(STRUCTURAL_EDGES)) & alive[g.edge_index[0]] & alive[g.edge_index[1]]
    edge_index = local[g.edge_index[:, keep]]
    edge_type = g.edge_attr[keep].long()

    def flags(ids: list[int]) -> torch.Tensor:
        f = torch.zeros(nodes.numel(), dtype=torch.bool)
        ids = local[torch.tensor(ids, dtype=torch.long)] if ids else torch.empty(0, dtype=torch.long)
        f[ids[ids >= 0]] = True
        return f

    seed_ext, seed_inf = flags(issue.extractor_anchors), flags(issue.inferer_anchors)
    gold_ids = sorted(set(issue.gold_funcs))
    gold = local[torch.tensor(gold_ids)]
    sims = emb[nodes].float() @ F.normalize(qemb.float(), dim=1).T  # (n, 5)
    node_docs = [docs[i] for i in nodes.tolist()]
    return {
        "repo": repo.name,
        "idx": issue.idx,
        "nodes": nodes,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "ntype": g.type[nodes].long(),
        "cand": torch.isin(g.type[nodes], torch.tensor(CANDIDATE_TYPES)),
        "seed_ext": seed_ext,
        "seed_inf": seed_inf,
        "dense_max": sims.max(1).values,
        "dense_mean": sims.mean(1),
        "bm25_text": _bm25_scores(tokenize(issue.text), node_docs),
        "bm25_query": _bm25_scores(tokenize(" ".join(issue.queries)), node_docs),
        "qemb": (F.normalize(qemb.float().mean(0), dim=0) @ _projection(qemb.shape[1])).half(),
        "hops": bfs_hops(edge_index, nodes.numel(), (seed_ext | seed_inf).nonzero().view(-1)),
        "gold": gold[gold >= 0],
        "n_gold": len(gold_ids),
    }


def build_repo_cache(name: str, cache_dir: Path = CACHE_DIR) -> Path:
    """Build and save every issue instance of one repository, with its train/val/test split.

    Split: GREPO's within-repo 80/20 by issue index; the last 10% of the training
    issues become validation (used only for early stopping).
    """
    from safetensors.torch import load_file

    repo = Repo(name)
    emb = _load_embeddings(repo)
    qembs = load_file(str(repo.paths.query_emb_dir / "issue_query_embeddings.safetensors"))
    docs = []
    for row in repo.nodes:
        try:
            code = json.loads(row["attr"]).get("code", "") if row["attr"] else ""
        except (json.JSONDecodeError, TypeError):
            code = ""
        docs.append(tokenize(f"{row['path']} {row['name']} {row['name']}")[:50] + tokenize(code or "")[:MAX_DOC_TOKENS])

    train, test = repo.split()
    n_val = max(1, len(train) // 10) if len(train) >= 5 else 0
    split_of = {i.idx: "train" for i in train[: len(train) - n_val]}
    split_of.update({i.idx: "val" for i in train[len(train) - n_val:]})
    split_of.update({i.idx: "test" for i in test})

    instances = []
    for issue in repo.issues:
        q = qembs.get(f"issue_{issue.idx}")
        if q is None:
            continue
        inst = build_instance(repo, issue, emb, q, docs)
        inst["split"] = split_of[issue.idx]
        instances.append(inst)

    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{name}.pt"
    reduced = (emb.float() @ _projection(emb.shape[1])).half()
    torch.save({"repo": name, "emb": reduced, "instances": instances}, out)
    return out


def attach_history(inst: dict, hist: dict) -> None:
    """Add the history side-cache of one issue (see ``clues.history``) to its instance.

    ``hist``: five features per node (times changed, recency, age, test code, size), scaled
    to about [0, 1]; ``cc_edge_index`` / ``cc_weight``: co-change edges between candidates,
    partner -> node; ``module``: each node's enclosing file.
    """
    churn, age = hist["churn"].float(), hist["age"].float()
    inst["hist"] = torch.stack([torch.log1p(churn) / 3, 1 / (1 + age), torch.log1p(age) / 7,
                                hist["is_test"].float(), torch.log1p(hist["code_lines"].float()) / 5], 1).half()
    inst["cc_edge_index"] = hist["cc_edge_index"].long()
    inst["cc_weight"] = hist["cc_weight"].float()
    inst["module"] = hist["module"].long()


def load_caches(names: list[str], cache_dir: Path = CACHE_DIR) -> tuple[dict[str, torch.Tensor], list[dict]]:
    """Return per-repo node embeddings and the flat list of instances.

    If ``<repo>.hist.pt`` exists (``scripts/build_history.py``), its features are attached too.
    """
    embs, instances = {}, []
    for name in names:
        if not (cache_dir / f"{name}.pt").exists():
            print(f"warning: no cache for {name}, skipped")
            continue
        d = torch.load(cache_dir / f"{name}.pt", weights_only=False)
        embs[name] = d["emb"]
        hist_path = cache_dir / f"{name}.hist.pt"
        if hist_path.exists():
            feats = torch.load(hist_path, weights_only=False)["features"]
            if [h["idx"] for h in feats] != [i["idx"] for i in d["instances"]]:
                raise RuntimeError(f"{hist_path} does not match {name}.pt; rebuild it with scripts/build_history.py --force")
            for inst, h in zip(d["instances"], feats):
                attach_history(inst, h)
        instances.extend(d["instances"])
    return embs, instances
