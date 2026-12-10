"""Rankers over one issue's alive code graph.

Untrained baselines score nodes from cached features. The trained ``Ranker`` shares
one input encoder and swaps the message-passing part, so the ablations differ in
exactly one thing:

  * ``graph="none"``: an MLP per node (no message passing)
  * ``graph="sage"``: GraphSAGE layers that ignore edge types
  * ``graph="rgcn"``: R-GCN layers with one weight matrix per edge type
  * ``graph="rel"``: ``RelConv`` layers, mean and max pooling per edge type, over any
    subset of the structural relations and the co-change relation
  * ``use_seed``: whether the clue flags are part of the input (the "seeded" models)
  * ``use_hist``: whether the change-history features are part of the input
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, RGCNConv, SAGEConv

NUM_NODE_TYPES = 5
NUM_RELATIONS = 6  # structural: contains, calls, inherits, and their reverses
CO_CHANGE = 6      # extra relation from the change history (see clues.history)
ALL_RELATIONS = (0, 1, 2, 3, 4, 5, CO_CHANGE)
NUM_HIST = 5


# ---------------------------------------------------------------- untrained baselines

def personalized_pagerank(inst: dict, restart: float = 0.15, iters: int = 30) -> torch.Tensor:
    """Random walk with restart to the clue nodes, over the undirected structural graph."""
    n = inst["nodes"].numel()
    seeds = (inst["seed_ext"] | inst["seed_inf"]).float()
    s = seeds / seeds.sum() if seeds.sum() > 0 else torch.full((n,), 1.0 / n)
    src, dst = inst["edge_index"]
    deg = torch.zeros(n).index_add_(0, src, torch.ones(src.numel())).clamp(min=1)
    x = s.clone()
    for _ in range(iters):
        x = restart * s + (1 - restart) * torch.zeros(n).index_add_(0, dst, x[src] / deg[src])
    return x


def _rrf(*scores: torch.Tensor, k: float = 60.0) -> torch.Tensor:
    """Reciprocal rank fusion: sum of 1 / (k + rank) over the input rankings."""
    out = torch.zeros_like(scores[0])
    for s in scores:
        rank = torch.empty_like(s)
        rank[s.argsort(descending=True)] = torch.arange(1, s.numel() + 1, dtype=s.dtype)
        out += 1.0 / (k + rank)
    return out


def baseline_scores(inst: dict) -> dict[str, torch.Tensor]:
    seed = (inst["seed_ext"] | inst["seed_inf"]).float()
    ppr = personalized_pagerank(inst)
    return {
        "BM25 (issue text)": inst["bm25_text"],
        "BM25 (rewritten queries)": inst["bm25_query"],
        "Dense (GREPO embeddings)": inst["dense_max"],
        "Clues first, then dense": seed * 10 + inst["dense_max"],
        "PageRank from clues": ppr,
        "Dense + PageRank (RRF)": _rrf(inst["dense_max"], ppr),
    }


# ---------------------------------------------------------------- trained ranker

class RelConv(MessagePassing):
    """Typed message passing with several aggregators per relation.

    For each relation r, a node pools its r-neighbours' states with every aggregator
    (say mean and max), and the pooled vectors are mixed by that relation's weights:

        out_v = W_self h_v + sum_r W_r [ mean_{u in N_r(v)} w_uv h_u ; max_{u in N_r(v)} w_uv h_u ]

    Mean says how much evidence a neighbourhood holds on average; max says whether any
    single neighbour is a strong hit, which the mean of a large file washes out.
    Edge weights w_uv are 1 except on co-change edges.
    """

    def __init__(self, dim: int, num_relations: int, aggrs: tuple[str, ...] = ("mean", "max")):
        super().__init__(aggr=list(aggrs))
        self.self_lin = nn.Linear(dim, dim)
        self.rel_lins = nn.ModuleList(nn.Linear(dim * len(aggrs), dim, bias=False) for _ in range(num_relations))

    def forward(self, x: torch.Tensor, edges: list[tuple[torch.Tensor, torch.Tensor | None]]) -> torch.Tensor:
        out = self.self_lin(x)
        for lin, (edge_index, weight) in zip(self.rel_lins, edges):
            if edge_index.numel():
                out = out + lin(self.propagate(edge_index, x=x, weight=weight))
        return out

    def message(self, x_j: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
        return x_j if weight is None else weight.view(-1, 1) * x_j


class Ranker(nn.Module):
    """Score every alive node for one issue; higher means more likely to be changed by the fix.

    Input per node: query-code similarity scores, BM25 scores, node type, and optionally
    two clue flags (``use_seed``), change-history features (``use_hist``), and an
    elementwise product of projected code and query embeddings (``use_emb``). Then
    ``layers`` rounds of message passing with residual connections and a scoring head.

    ``graph`` picks the message passing: ``none`` (an MLP per node), ``sage``
    (GraphSAGE, ignores edge types), ``rgcn`` (R-GCN on the six structural relations),
    or ``rel`` (``RelConv`` on the relations listed in ``relations``; 6 is co-change).
    With ``jk`` the head reads the states of every layer, not only the last.
    """

    def __init__(self, graph: str = "rgcn", use_seed: bool = True, hidden: int = 64, layers: int = 2,
                 emb_dim: int = 256, dropout: float = 0.2, use_emb: bool = True, use_hist: bool = False,
                 relations: tuple[int, ...] = ALL_RELATIONS, aggrs: tuple[str, ...] = ("mean", "max"),
                 jk: bool = False):
        super().__init__()
        self.graph, self.use_seed, self.use_emb, self.use_hist = graph, use_seed, use_emb, use_hist
        self.relations, self.jk = tuple(relations), jk
        n_scalar = 4 + NUM_NODE_TYPES + (2 if use_seed else 0) + (NUM_HIST if use_hist else 0)
        if use_emb:
            self.proj = nn.Linear(emb_dim, hidden, bias=False)
        self.encode = nn.Sequential(nn.Linear(n_scalar + (hidden if use_emb else 0), hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden))
        if graph == "rgcn":
            self.convs = nn.ModuleList(RGCNConv(hidden, hidden, NUM_RELATIONS) for _ in range(layers))
        elif graph == "sage":
            self.convs = nn.ModuleList(SAGEConv(hidden, hidden) for _ in range(layers))
        elif graph == "rel":
            self.convs = nn.ModuleList(RelConv(hidden, len(self.relations), aggrs) for _ in range(layers))
        elif graph == "none":
            self.convs = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        else:
            raise ValueError(graph)
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.dropout = dropout
        if jk:
            self.head = nn.Sequential(nn.Linear(hidden * (layers + 1), hidden), nn.ReLU(), nn.Linear(hidden, 1))
        else:
            self.head = nn.Linear(hidden, 1)

    def features(self, inst: dict, emb: torch.Tensor) -> torch.Tensor:
        cols = [inst["dense_max"], inst["dense_mean"], inst["bm25_text"], inst["bm25_query"]]
        if self.use_seed:
            cols += [inst["seed_ext"].float(), inst["seed_inf"].float()]
        parts = [torch.stack(cols, 1), F.one_hot(inst["ntype"], NUM_NODE_TYPES).float()]
        if self.use_hist:
            parts.append(inst["hist"].float())
        if self.use_emb:
            parts.append(self.proj(emb[inst["nodes"]].float()) * self.proj(inst["qemb"].float()))
        return torch.cat(parts, 1)

    def relation_edges(self, inst: dict) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
        """One (edge_index, weight) pair per relation in ``self.relations``; the split is cached on the instance."""
        if "_by_relation" not in inst:
            split = {r: (inst["edge_index"][:, inst["edge_type"] == r], None) for r in range(NUM_RELATIONS)}
            split[CO_CHANGE] = (inst["cc_edge_index"], inst["cc_weight"])
            inst["_by_relation"] = split
        return [inst["_by_relation"][r] for r in self.relations]

    def forward(self, inst: dict, emb: torch.Tensor) -> torch.Tensor:
        h = self.encode(self.features(inst, emb))
        states = [h]
        for conv, norm in zip(self.convs, self.norms):
            if self.graph == "rgcn":
                m = conv(h, inst["edge_index"], inst["edge_type"])
            elif self.graph == "sage":
                m = conv(h, inst["edge_index"])
            elif self.graph == "rel":
                m = conv(h, self.relation_edges(inst))
            else:
                m = conv(h)
            h = norm(h + F.dropout(F.relu(m), self.dropout, self.training))
            states.append(h)
        return self.head(torch.cat(states, 1) if self.jk else h).squeeze(-1)


def listwise_loss(scores: torch.Tensor, inst: dict) -> torch.Tensor | None:
    """Softmax over the candidate nodes; average negative log-likelihood of the gold ones."""
    cand = inst["cand"].nonzero().view(-1)
    gold = inst["gold"][inst["cand"][inst["gold"]]]
    if gold.numel() == 0:
        return None
    pos = torch.full((inst["nodes"].numel(),), -1, dtype=torch.long)
    pos[cand] = torch.arange(cand.numel())
    logp = F.log_softmax(scores[cand], 0)
    return -logp[pos[gold]].mean()
