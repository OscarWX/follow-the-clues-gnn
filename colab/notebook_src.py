# %% [markdown]
# # Follow the Clues: what does a GNN learn when it looks for a bug in a code graph?
#
# *By Xiang Wan as part of the Stanford CS224W course project (Autumn 2026).*
#
# **The task.** Someone opens a GitHub issue ("uploading fails with a 400 error when ..."). Somewhere in a
# repository with thousands of functions, a handful have to change to fix it. *Issue localization* is the job of
# ranking the repository's functions so that the ones the fix will touch come first.
#
# **The data.** [GREPO](https://arxiv.org/abs/2602.13921) turns each repository into a graph: directories, files,
# classes and functions are nodes; "contains", "calls" and "inherits" are edges. Every issue comes with the
# functions its fix changed (the labels) and with a few *clue nodes*, code that looks related to the issue text.
#
# **The question.** Text search alone finds about 30% of the changed functions in its top 10. Does message passing
# over the code graph find more, and if it does, *which edges* is it using?
#
# **What this notebook does, top to bottom:**
#
# 1. loads 17 repositories (2,928 issues) and builds one PyTorch Geometric graph per issue;
# 2. looks at the data: what the clues really are, and how strongly "changed together" follows each edge type;
# 3. defines three rankers that share everything except message passing: an MLP, an R-GCN, and `RelGNN`, a
#    relational layer written with PyG's `MessagePassing`;
# 4. trains them and compares them on issues from the training repositories and on two repositories never seen
#    in training;
# 5. takes the trained GNN apart: where the gain sits, which edges it needs, and an interactive explorer that
#    shows, issue by issue, what each model ranked first and why.
#
# **How to run.** `Runtime > Run all`. By default the notebook runs a quick version of the experiment: it trains
# on 5 of the 15 training repositories with one seed, and took about 14 minutes on a laptop CPU. Its numbers are a
# little lower than in the full experiments, and the conclusions are the same. The saved outputs below come from that run.
# To train on all 15 repositories, set `FULL_RUN = True` in the first code cell (a GPU runtime helps; this mode
# has not been timed on Colab).
#
# Code, results and the scripts behind every number in the blog post:
# [github.com/OscarWX/follow-the-clues-gnn](https://github.com/OscarWX/follow-the-clues-gnn).

# %% [markdown]
# ## 0. Setup

# %%
import collections
import random
import subprocess
import sys
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message=".*torch.jit.script.*")

try:
    import torch_geometric
except ImportError:  # Colab ships PyTorch but not PyTorch Geometric
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "torch_geometric"])
    import torch_geometric

from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing, RGCNConv

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# False: quick run (5 training repositories). True: all 15 training repositories, as in the full experiments.
FULL_RUN = False

SEED = 0
print(f"torch {torch.__version__}, PyG {torch_geometric.__version__}, device {DEVICE}, "
      f"{'full' if FULL_RUN else 'quick'} run")

# %% [markdown]
# ## 1. Data: from a repository's history to one graph per issue
#
# ### 1.1 Download
#
# The raw GREPO files for these 17 repositories are 24 GB, almost all of it 4096-dimensional code embeddings.
# The models below never read those embeddings directly. They read four *text scores* per node that were computed
# from them once, offline. So the notebook downloads a 55 MB bundle that holds, for each repository:
#
# * the **temporal code graph**: node types, the range of commits in which each node exists, and the edges;
# * for each **issue**: its text, its time (a commit index), its split, and, for the nodes alive at that time, the
#   text scores, two change-history counters, the clue nodes and the changed functions.
#
# The four text scores of a node are: the highest and the mean cosine similarity between the node's code embedding
# and the issue's five LLM-rewritten search queries (GREPO ships both sets of embeddings, from Qwen3-Embedding-8B),
# and two BM25 scores of the node's path, name and source code, one against the raw issue text and one against the
# rewritten queries.

# %%
BUNDLE_URL = "https://github.com/OscarWX/follow-the-clues-gnn/releases/download/colab-v1/ftc_bundle.zip"


def load_bundle(url: str = BUNDLE_URL) -> dict:
    """Download (once) and load the data bundle: {repository name: repository dict}.

    If the download fails, Colab asks you to upload ``ftc_bundle.zip`` by hand.
    """
    unpacked, archive = Path("ftc_bundle.pt"), Path("ftc_bundle.zip")
    if not unpacked.exists():
        if not archive.exists():
            try:
                urllib.request.urlretrieve(url, archive)
            except Exception as err:  # no network, or the link moved
                print(f"Download failed ({err}). Please upload ftc_bundle.zip.")
                from google.colab import files
                files.upload()
        with zipfile.ZipFile(archive) as z:
            z.extractall(".")
    return torch.load(unpacked)


bundle = load_bundle()
repo = bundle["twine"]
print(f"{len(bundle)} repositories, {sum(len(r['issues']) for r in bundle.values())} issues")
print("one repository:", {k: (tuple(v.shape) if torch.is_tensor(v) else type(v).__name__) for k, v in repo.items()})
print("one issue:     ", {k: (tuple(v.shape) if torch.is_tensor(v) else v if not isinstance(v, str) else v[:40] + "...")
                          for k, v in repo["issues"][0].items()})

# %% [markdown]
# ### 1.2 Node types, edge types, features
#
# A repository graph covers the repository's **whole history**. A function that was edited ten times is ten nodes,
# each alive for a range of commits. An issue is filed at one moment, so the first processing step is to cut the
# snapshot that existed at that moment. That also rules out leaking the future: nothing created after the issue
# can be seen.

# %%
NODE_TYPES = ["directory", "file", "module (.py file)", "class", "function"]
EDGE_TYPES = ["contains", "contained by", "calls", "called by", "inherits", "inherited by"]
HIERARCHY, CALLS, INHERITS = (0, 1), (2, 3), (4, 5)   # edge types come in (relation, reverse) pairs
ALL_RELATIONS = HIERARCHY + CALLS + INHERITS
CANDIDATE_TYPES = (3, 4)                               # we rank classes and functions

# The 16 input features of a node, in the order they appear in ``data.x``.
FEATURE_GROUPS = {
    "text": [0, 1, 2, 3],        # dense max, dense mean, BM25 vs issue text, BM25 vs rewritten queries
    "clue": [4, 5],              # clue named in the issue, clue found by retrieval
    "type": [6, 7, 8, 9, 10],    # one-hot node type
    "history": [11, 12, 13, 14, 15],  # times changed, recency, age, is test code, size
}
ALL_FEATURES = tuple(FEATURE_GROUPS)


def hop_distance(edge_index: torch.Tensor, num_nodes: int, sources: torch.Tensor, max_hops: int = 6) -> torch.Tensor:
    """Breadth-first search: hops from the nearest source node to every node (-1 if out of reach)."""
    dist = torch.full((num_nodes,), -1, dtype=torch.long)
    if sources.numel() == 0:
        return dist
    frontier = torch.zeros(num_nodes, dtype=torch.bool)
    frontier[sources] = True
    dist[frontier] = 0
    src, dst = edge_index
    for hop in range(1, max_hops + 1):
        reached = torch.zeros(num_nodes, dtype=torch.bool)
        reached[dst[frontier[src]]] = True
        reached &= dist < 0
        if not reached.any():
            break
        dist[reached] = hop
        frontier = reached
    return dist


def enclosing_file(edge_index: torch.Tensor, edge_type: torch.Tensor, node_type: torch.Tensor) -> torch.Tensor:
    """For every node, the index of the .py file that contains it (other nodes map to themselves)."""
    contains = edge_type == 0                      # parent -> child
    parent = torch.full((node_type.numel(),), -1, dtype=torch.long)
    parent[edge_index[1, contains]] = edge_index[0, contains]
    file = torch.arange(node_type.numel())
    for _ in range(16):                            # climb class -> class -> ... -> module
        climb = (node_type[file] > 2) & (parent[file] >= 0)
        if not climb.any():
            break
        file = torch.where(climb, parent[file], file)
    return file


def build_snapshot(repo: dict, issue: dict) -> Data:
    """The code graph as it was when the issue was filed, as one PyG ``Data`` object.

    Nodes are the code entities alive at ``issue["time"]``; edges are the structural edges between
    them. ``x`` holds 16 features per node (see ``FEATURE_GROUPS``), ``y`` marks the functions the
    fix changed, and ``cand`` marks the nodes we rank (classes and functions).
    """
    t = issue["time"]
    alive = (repo["start"] <= t) & (t < repo["end"])
    node_id = alive.nonzero().view(-1)                         # global ids; position = local index
    local = torch.full((alive.numel(),), -1, dtype=torch.long)
    local[node_id] = torch.arange(node_id.numel())

    src, dst = repo["edge_index"].long()
    keep = alive[src] & alive[dst]
    edge_index = torch.stack([local[src[keep]], local[dst[keep]]])
    edge_type = repo["edge_type"][keep].long()
    node_type = repo["node_type"][node_id].long()
    n = node_id.numel()

    def flags(positions: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(n, dtype=torch.bool)
        out[positions.long()] = True
        return out

    clue_named, clue_retrieved = flags(issue["clue_named"]), flags(issue["clue_retrieved"])
    churn, age = issue["churn"].float(), issue["age"].float()   # times changed so far; commits since the last change
    history = torch.stack([torch.log1p(churn) / 3, 1 / (1 + age), torch.log1p(age) / 7,
                           repo["is_test"][node_id].float(),
                           torch.log1p(repo["code_lines"][node_id].float()) / 5], 1)
    x = torch.cat([issue["scores"].float(), clue_named.float()[:, None], clue_retrieved.float()[:, None],
                   F.one_hot(node_type, len(NODE_TYPES)).float(), history], 1)

    return Data(
        x=x, edge_index=edge_index, edge_type=edge_type,
        y=flags(issue["gold"]),                                # changed by the fix
        cand=torch.isin(node_type, torch.tensor(CANDIDATE_TYPES)),
        clue=clue_named | clue_retrieved,
        node_type=node_type, node_id=node_id,
        hop=hop_distance(edge_index, n, (clue_named | clue_retrieved).nonzero().view(-1)),
        file=enclosing_file(edge_index, edge_type, node_type),
        n_gold=issue["n_gold"],                                # all changed functions, even ones missing from the snapshot
        repo=repo["name"], issue_idx=issue["idx"], last20=issue["last20"],
    )


example = build_snapshot(repo, repo["issues"][60])
print(example)
print("node types:", dict(zip(NODE_TYPES, torch.bincount(example.node_type, minlength=5).tolist())))
print("edge types:", dict(zip(EDGE_TYPES, torch.bincount(example.edge_type, minlength=6).tolist())))
print(f"candidates: {int(example.cand.sum())}, clue nodes: {int(example.clue.sum())}, changed functions: {int(example.y.sum())}")

# %% [markdown]
# ### 1.3 Build every issue
#
# Splits follow GREPO. Inside each of the 15 training repositories, issues are ordered in time: the first 72% are
# for training, the next 8% for validation (early stopping only), the last 20% are the **within-repo test** set.
# Two more repositories, `geopandas` and `streamlink`, are never trained on: all of their issues form the
# **held-out** test set.

# %%
def build_datasets(bundle: dict) -> tuple[dict[str, list[Data]], dict[tuple[str, int], str]]:
    """One snapshot per issue, grouped by split, plus the issue texts for the explorer at the end."""
    datasets = {"train": [], "val": [], "test": [], "heldout": []}
    texts = {}
    for repo in bundle.values():
        for issue in repo["issues"]:
            datasets[issue["split"]].append(build_snapshot(repo, issue))
            texts[(repo["name"], issue["idx"])] = issue["text"]
    return datasets, texts


start = time.time()
datasets, issue_text = build_datasets(bundle)
print(f"built {sum(map(len, datasets.values()))} snapshots in {time.time() - start:.0f}s")

pd.DataFrame({
    split: {
        "issues": len(items),
        "repositories": len({d.repo for d in items}),
        "nodes per issue": round(sum(d.num_nodes for d in items) / len(items)),
        "edges per issue": round(sum(d.num_edges for d in items) / len(items)),
        "candidates per issue": round(sum(int(d.cand.sum()) for d in items) / len(items)),
        "clue nodes per issue": round(sum(int(d.clue.sum()) for d in items) / len(items), 1),
        "changed functions per issue": round(sum(d.n_gold for d in items) / len(items), 1),
    } for split, items in datasets.items()
}).T

# %% [markdown]
# So the job is hard in a specific way: about **10 needles among roughly 1,000 to 3,000 candidates** per issue,
# and a fix usually touches several functions at once.
#
# ### 1.4 Metrics and text-only baselines
#
# Following GREPO, **Hit@K** is the share of an issue's changed functions that appear in the top K, averaged over
# issues (so it is a per-issue recall). **MRR** is the reciprocal rank of the first changed function.

# %%
KS = (1, 5, 10, 20)
HOP_BUCKETS = ["0 (a clue)", "1", "2", "3+"]
SIZE_BUCKETS = ["1", "2-3", "4-10", "11+"]


def ranking(scores: torch.Tensor, data: Data) -> torch.Tensor:
    """Candidate node indices of one issue, best first."""
    cand = data.cand.nonzero().view(-1)
    return cand[scores[cand].argsort(descending=True)]


def issue_metrics(scores: torch.Tensor, data: Data) -> dict:
    """Hit@K and MRR for one issue, plus, for every changed function, its hop bucket and whether it made the top 10."""
    order = ranking(scores, data)
    is_gold = data.y[order]
    out = {f"Hit@{k}": float(is_gold[:k].sum()) / data.n_gold for k in KS}
    first = is_gold.nonzero()
    out["MRR"] = 1.0 / (int(first[0]) + 1) if first.numel() else 0.0
    in_top10 = torch.zeros(data.num_nodes, dtype=torch.bool)
    in_top10[order[:10]] = True
    gold = data.y.nonzero().view(-1)
    out["gold_hops"] = [(HOP_BUCKETS[min(h, 3)] if h >= 0 else "unreached", bool(hit))
                        for h, hit in zip(data.hop[gold].tolist(), in_top10[gold].tolist())]
    out["size"] = SIZE_BUCKETS[0 if data.n_gold == 1 else 1 if data.n_gold <= 3 else 2 if data.n_gold <= 10 else 3]
    return out


def summarize(per_issue: list[dict]) -> dict:
    """Average the per-issue metrics; also Hit@10 by hop distance and by the size of the fix."""
    res = {m: 100 * sum(p[m] for p in per_issue) / len(per_issue) for m in [f"Hit@{k}" for k in KS] + ["MRR"]}
    by_hop, by_size = collections.defaultdict(list), collections.defaultdict(list)
    for p in per_issue:
        by_size[p["size"]].append(p["Hit@10"])
        for bucket, hit in p["gold_hops"]:
            by_hop[bucket].append(hit)
    res["by_hop"] = {b: 100 * sum(by_hop[b]) / len(by_hop[b]) for b in HOP_BUCKETS if by_hop[b]}
    res["by_size"] = {b: 100 * sum(by_size[b]) / len(by_size[b]) for b in SIZE_BUCKETS if by_size[b]}
    return res


TEXT_BASELINES = {
    "BM25 (rewritten queries)": lambda d: d.x[:, 3],
    "Dense retrieval": lambda d: d.x[:, 0],
    "Clues first, then dense": lambda d: 10 * d.clue.float() + d.x[:, 0],
}
EVAL_SETS = {"within-repo test": datasets["test"], "held-out repositories": datasets["heldout"]}

results = {name: {} for name in EVAL_SETS}        # results[eval set][method] = summary
predictions = {name: {} for name in EVAL_SETS}    # predictions[eval set][method] = list of score tensors
for set_name, items in EVAL_SETS.items():
    for method, score_fn in TEXT_BASELINES.items():
        predictions[set_name][method] = [score_fn(d) for d in items]
        results[set_name][method] = summarize([issue_metrics(s, d) for s, d in zip(predictions[set_name][method], items)])


def results_table(set_name: str) -> pd.DataFrame:
    cols = [f"Hit@{k}" for k in KS] + ["MRR"]
    return pd.DataFrame({m: {c: r[c] for c in cols} for m, r in results[set_name].items()}).T.round(1)


results_table("within-repo test")

# %% [markdown]
# ## 2. Look before you model
#
# The project started from a story: *the clue nodes mark where the bug shows up; a GNN can follow call edges from
# there to where the bug lives.* Before building anything on that, two checks.
#
# ### 2.1 What are the clues?
#
# "Clues first, then dense" scores the same as plain dense retrieval in the table above. Here is why.

# %%
def clue_statistics(items: list[Data]) -> dict:
    """How the clue nodes relate to dense retrieval and to the labels."""
    top10_is_clue, gold_is_clue, clue_is_gold = [], [], []
    for d in items:
        if not d.y.any():
            continue
        top10 = ranking(d.x[:, 0], d)[:10]
        top10_is_clue.append(float(d.clue[top10].float().mean()))
        gold_is_clue.append(float(d.clue[d.y].float().mean()))
        clues = d.clue & d.cand
        clue_is_gold.append(float(d.y[clues].float().mean()) if clues.any() else 0.0)
    mean = lambda v: round(100 * sum(v) / len(v), 1)
    return {"dense top-10 that are clue nodes (%)": mean(top10_is_clue),
            "changed functions that are clue nodes (%)": mean(gold_is_clue),
            "clue nodes that are changed functions (%)": mean(clue_is_gold)}


pd.DataFrame({name: clue_statistics(items) for name, items in EVAL_SETS.items()})

# %% [markdown]
# Almost every one of dense retrieval's top-10 results is a clue node. That is no accident: most of GREPO's clues
# *are* the dense retriever's top hits for the rewritten queries. A clue flag is therefore close to "the text score
# is high", which the model already knows. And most changed functions are not clues at all.
#
# ### 2.2 Does a bug sit "a few hops from a clue"?
#
# If the follow-the-clues story held, changed functions would be much more common near clue nodes than far away.
# The plot compares, at each hop distance, the share of changed functions with the share of all candidates.

# %%
def hop_lift(items: list[Data]) -> pd.DataFrame:
    """At each hop distance from the nearest clue: share of changed functions / share of candidates."""
    gold, cand = torch.zeros(4), torch.zeros(4)
    for d in items:
        reachable = d.cand & (d.hop >= 0)
        bucket = d.hop.clamp(max=3)
        cand += torch.bincount(bucket[reachable], minlength=4)
        gold += torch.bincount(bucket[reachable & d.y], minlength=4)
    table = pd.DataFrame({"% of changed functions": 100 * gold / gold.sum(),
                          "% of all candidates": 100 * cand / cand.sum()}, index=HOP_BUCKETS)
    table["lift"] = table.iloc[:, 0] / table.iloc[:, 1]
    return table.round(2)


lift = hop_lift(datasets["test"])
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
lift.iloc[:, :2].plot.bar(ax=axes[0], rot=0, color=["#C44E52", "#8C8C8C"])
axes[0].set_xlabel("hops from the nearest clue node")
axes[0].set_ylabel("%")
axes[0].set_title("Where changed functions are")
axes[1].bar(HOP_BUCKETS, lift["lift"], color="#4C72B0")
axes[1].axhline(1, color="black", lw=0.8, ls="--")
axes[1].set_xlabel("hops from the nearest clue node")
axes[1].set_title("Lift over chance (1 = no information)")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
lift

# %% [markdown]
# Being a clue is informative (about 10 times chance) and so is being next to one (about 3 times). **At two hops
# the lift is 1: distance from a clue says nothing.** More than a third of the changed functions are that far out.
# "Follow the call chain from the clues" cannot be the mechanism.
#
# ### 2.3 What *does* predict a changed function? Other changed functions.
#
# A fix is a small cluster. If function *u* is changed by a fix and *v* is related to *u*, how often is *v* changed
# too? Dividing by the base rate (the share of all candidates that are changed) gives the lift of each relation.
# This is label homophily, measured per edge type.

# %%
def label_homophily(items: list[Data]) -> pd.DataFrame:
    """P(v changed | u changed, u ~ v) for each relation, and its lift over the base rate P(v changed)."""
    hit, total = collections.Counter(), collections.Counter()
    base_hit = base_total = 0
    for d in items:
        cand = d.cand.nonzero().view(-1)
        gold = d.y[cand].float()
        base_hit, base_total = base_hit + int(gold.sum()), base_total + cand.numel()
        src, dst = d.edge_index
        for name, relation in (("calls / called by", CALLS), ("inherits / inherited by", INHERITS)):
            edge = torch.isin(d.edge_type, torch.tensor(relation)) & d.cand[src] & d.cand[dst] & d.y[src]
            hit[name] += int(d.y[dst[edge]].sum())
            total[name] += int(edge.sum())
        # Same class or module (siblings), and same file: count ordered pairs (u changed, v != u) per group.
        parent = torch.full((d.num_nodes,), -1, dtype=torch.long)
        contains = d.edge_type == 0
        parent[dst[contains]] = src[contains]
        for name, group in (("same class or module (siblings)", parent[cand]), ("same file", d.file[cand])):
            _, inverse = group.unique(return_inverse=True)
            size = torch.bincount(inverse).float()
            n_gold = torch.bincount(inverse, weights=gold)
            hit[name] += int((n_gold * (n_gold - 1)).sum())
            total[name] += int((n_gold * (size - 1)).sum())
    base = base_hit / base_total
    return pd.DataFrame({name: {"P(v changed | u changed) %": 100 * hit[name] / total[name],
                                "base rate %": 100 * base, "lift": hit[name] / total[name] / base,
                                "pairs": total[name]} for name in total}).T.round(2)


homophily = {name: label_homophily(items) for name, items in EVAL_SETS.items()}
fig, ax = plt.subplots(figsize=(7, 2.8))
width = 0.38
for j, (name, table) in enumerate(homophily.items()):
    ax.barh([i + j * width for i in range(len(table))], table["lift"], height=width, label=name,
            color=["#4C72B0", "#DD8452"][j])
ax.set_yticks([i + width / 2 for i in range(len(table))], table.index)
ax.invert_yaxis()
ax.set_xlabel("lift: how many times more likely than chance that v is changed too")
ax.legend(fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
homophily["within-repo test"]

# %% [markdown]
# Every relation is strongly homophilous: a neighbour of a changed function is **30 to 90 times** more likely than
# chance to be changed too. The strongest and by far the most frequent relation is the plainest one, *being in the
# same file*. This is the structure a GNN can use. The catch is that at test time nobody knows which functions are
# changed, so the model has to pass *evidence* (text scores, clue flags) along these edges and let it pool.
#
# ## 3. Models
#
# All three rankers share one design, so that the comparison isolates message passing:
#
# 1. an input MLP turns the 16 node features into a 64-d state;
# 2. three layers update the state, each with a residual connection and LayerNorm;
# 3. a head reads the states of *all* layers (jumping knowledge) and outputs one score per node.
#
# They differ only in step 2:
#
# | Model | Layer update |
# | --- | --- |
# | MLP | a linear map of the node's own state (no neighbours) |
# | R-GCN | PyG's `RGCNConv`: per relation, the mean of the neighbours' states times that relation's weight matrix |
# | RelGNN | `RelConv` below: per relation, the mean **and** the max of the neighbours' states |
#
# ### 3.1 A relational layer with `MessagePassing`
#
# For a node $v$ with state $h_v$ and relations $r$ (contains, calls, ..., each with its reverse):
#
# $$h_v' = W_0 h_v + \sum_r W_r \big[\, \mathrm{mean}_{u \in N_r(v)} h_u \;\|\; \mathrm{max}_{u \in N_r(v)} h_u \,\big]$$
#
# Why two aggregators? A file may contain 80 functions of which one matches the issue. The mean over the file says
# "this file is mostly irrelevant"; the max says "something in here is a strong hit". PyG lets a layer use several
# aggregators at once by passing a list as `aggr`; the pooled vectors are concatenated.

# %%
class RelConv(MessagePassing):
    """Relational message passing with several aggregators per relation.

    Args:
        dim: size of the node states (input and output).
        relations: the edge types this layer listens to. Edges of other types are ignored,
            which is how the edge-type ablations are run.
        aggrs: aggregators applied to each relation's neighbourhood; their outputs are concatenated.
    """

    def __init__(self, dim: int, relations: tuple[int, ...] = ALL_RELATIONS, aggrs: tuple[str, ...] = ("mean", "max")):
        super().__init__(aggr=list(aggrs))           # a list makes PyG build a MultiAggregation
        self.relations = tuple(relations)
        self.self_lin = nn.Linear(dim, dim)
        self.rel_lins = nn.ModuleList(nn.Linear(dim * len(aggrs), dim, bias=False) for _ in self.relations)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        out = self.self_lin(x)
        for lin, relation in zip(self.rel_lins, self.relations):
            edges = edge_index[:, edge_type == relation]
            if edges.numel():
                out = out + lin(self.propagate(edges, x=x))   # propagate = message -> aggregate (mean || max)
        return out

    def message(self, x_j: torch.Tensor) -> torch.Tensor:
        return x_j                                    # the message is simply the neighbour's state


# A tiny check: node 2 has neighbours 0 and 1 under relation 0, so it should receive [mean ; max] of their states.
_layer = RelConv(dim=2, relations=(0,))
_x = torch.tensor([[1.0, 0.0], [3.0, 4.0], [0.0, 0.0]])
_edges = torch.tensor([[0, 1], [2, 2]])
print("pooled message at node 2:", _layer.propagate(_edges, x=_x)[2].tolist(), "(expected [2, 2, 3, 4])")

# %% [markdown]
# ### 3.2 The ranker

# %%
class Ranker(nn.Module):
    """Scores every node of one issue's snapshot; higher means more likely to be changed by the fix.

    Args:
        graph: ``"none"`` (MLP), ``"rgcn"`` (PyG's RGCNConv) or ``"rel"`` (RelConv).
        relations: edge types used by ``"rel"``.
        features: which feature groups of ``data.x`` the model may read (see ``FEATURE_GROUPS``).
        hidden, layers, dropout: the usual.
    """

    def __init__(self, graph: str = "rel", relations: tuple[int, ...] = ALL_RELATIONS,
                 features: tuple[str, ...] = ALL_FEATURES, hidden: int = 64, layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.graph, self.dropout = graph, dropout
        self.columns = sorted(c for group in features for c in FEATURE_GROUPS[group])
        self.encode = nn.Sequential(nn.Linear(len(self.columns), hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        if graph == "rel":
            self.convs = nn.ModuleList(RelConv(hidden, relations) for _ in range(layers))
        elif graph == "rgcn":
            self.convs = nn.ModuleList(RGCNConv(hidden, hidden, num_relations=len(EDGE_TYPES)) for _ in range(layers))
        elif graph == "none":
            self.convs = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        else:
            raise ValueError(f"unknown graph type {graph!r}")
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden * (layers + 1), hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, data: Data, drop_relations: tuple[int, ...] = ()) -> torch.Tensor:
        """``drop_relations`` hides those edge types for this call only (used to probe a trained model)."""
        edge_index, edge_type = data.edge_index, data.edge_type
        if drop_relations:
            keep = ~torch.isin(edge_type, torch.tensor(drop_relations, device=edge_type.device))
            edge_index, edge_type = edge_index[:, keep], edge_type[keep]
        h = self.encode(data.x[:, self.columns])
        states = [h]
        for conv, norm in zip(self.convs, self.norms):
            update = conv(h) if self.graph == "none" else conv(h, edge_index, edge_type)
            h = norm(h + F.dropout(F.relu(update), self.dropout, self.training))   # residual + LayerNorm
            states.append(h)
        return self.head(torch.cat(states, 1)).squeeze(-1)                         # jumping knowledge: read every layer


MODEL_CONFIGS = {
    "MLP (no graph)": dict(graph="none"),
    "R-GCN": dict(graph="rgcn"),
    "RelGNN": dict(graph="rel"),
    "RelGNN, hierarchy edges only": dict(graph="rel", relations=HIERARCHY),
    "RelGNN, no hierarchy edges": dict(graph="rel", relations=CALLS + INHERITS),
    "RelGNN, no clue flags": dict(graph="rel", features=("text", "type", "history")),
}
for name, config in MODEL_CONFIGS.items():
    print(f"{name:32s} {sum(p.numel() for p in Ranker(**config).parameters()):7,d} parameters")

# %% [markdown]
# ### 3.3 Loss: a softmax over the whole repository
#
# One issue is one ranking problem with several right answers. The loss is a softmax over all candidates of the
# snapshot, and the average negative log-likelihood of the changed functions:
#
# $$\mathcal{L} = -\frac{1}{|G|}\sum_{g \in G} \log \frac{\exp s_g}{\sum_{c \in \text{candidates}} \exp s_c}$$
#
# Every unchanged function is a negative, so there is no negative sampling to tune.

# %%
def listwise_loss(scores: torch.Tensor, data: Data) -> torch.Tensor | None:
    """Softmax over the candidates; mean negative log-likelihood of the changed ones (None if there are none)."""
    gold = data.y[data.cand]
    if not gold.any():
        return None
    return -F.log_softmax(scores[data.cand], dim=0)[gold].mean()


def train_ranker(config: dict, train: list[Data], val: list[Data], seed: int = 0, max_epochs: int = 40,
                 patience: int = 6, lr: float = 1e-3) -> tuple[Ranker, list[float]]:
    """Train one ranker, one issue per step, and keep the epoch with the lowest validation loss.

    Returns the model and its validation loss per epoch.
    """
    torch.manual_seed(seed)
    random.seed(seed)
    model = Ranker(**config).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    train = list(train)
    best_loss, best_state, bad_epochs, curve = float("inf"), None, 0, []
    for _ in range(max_epochs):
        model.train()
        random.shuffle(train)
        for data in train:
            loss = listwise_loss(model(data), data)
            if loss is None:
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            losses = [listwise_loss(model(d), d) for d in val]
            val_loss = float(torch.stack([x for x in losses if x is not None]).mean())
        curve.append(val_loss)
        if val_loss < best_loss - 1e-4:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval(), curve


@torch.no_grad()
def predict(model: Ranker, items: list[Data], drop_relations: tuple[int, ...] = ()) -> list[torch.Tensor]:
    """Scores for every issue in ``items`` (returned on the CPU, where the metrics are computed)."""
    return [model(d, drop_relations).cpu() for d in items]


def on_device(items: list[Data]) -> list[Data]:
    """Copies of the snapshots on the training device. The originals stay on the CPU for the analyses."""
    return items if DEVICE.type == "cpu" else [d.clone().to(DEVICE) for d in items]

# %% [markdown]
# ## 4. Train and compare
#
# Validation loss decides when to stop. (My first version stopped on validation MRR, which only looks at the first
# hit and jumps around from epoch to epoch; switching to the loss cut the seed-to-seed spread from as much as 4.7
# points to about 1.)

# %%
if FULL_RUN:
    train_issues = datasets["train"]
else:  # quick mode: the 5 smallest training repositories
    quick_repos = set(list(bundle)[:5])
    train_issues = [d for d in datasets["train"] if d.repo in quick_repos]
print(f"training issues: {len(train_issues)}, validation issues: {len(datasets['val'])}")

train_set, val_set = on_device(train_issues), on_device(datasets["val"])
DEVICE_SETS = {set_name: on_device(items) for set_name, items in EVAL_SETS.items()}   # the same issues, on the GPU


def evaluate_model(model: Ranker, set_name: str, drop_relations: tuple[int, ...] = ()) -> tuple[list[torch.Tensor], dict]:
    """Scores and summary metrics of a trained model on one evaluation set."""
    scores = predict(model, DEVICE_SETS[set_name], drop_relations)
    return scores, summarize([issue_metrics(s, d) for s, d in zip(scores, EVAL_SETS[set_name])])


models, curves = {}, {}
for name, config in MODEL_CONFIGS.items():
    start = time.time()
    models[name], curves[name] = train_ranker(config, train_set, val_set, seed=SEED)
    for set_name in EVAL_SETS:
        predictions[set_name][name], results[set_name][name] = evaluate_model(models[name], set_name)
    print(f"{name:32s} {len(curves[name]):2d} epochs, {time.time() - start:5.0f}s   Hit@10: "
          + ", ".join(f"{s} {results[s][name]['Hit@10']:.1f}" for s in EVAL_SETS))

# %%
fig, ax = plt.subplots(figsize=(6, 2.8))
for name, curve in curves.items():
    ax.plot(range(1, len(curve) + 1), curve, marker="o", ms=3, label=name)
ax.set_xlabel("epoch")
ax.set_ylabel("validation loss")
ax.legend(fontsize=7)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 4.1 Results
#
# The table shows this run (one seed). The last two columns repeat the numbers from the full experiments: the mean and
# standard deviation of Hit@10 over **5 seeds**, trained on all 15 repositories with the same code.

# %%
# Hit@10 (mean, std over 5 seeds) from the full experiments: (within-repo test, held-out repositories).
REPORT_HIT10 = {
    "BM25 (rewritten queries)": ((28.7, 0.0), (34.2, 0.0)),
    "Dense retrieval": ((29.5, 0.0), (39.2, 0.0)),
    "Clues first, then dense": ((29.7, 0.0), (39.2, 0.0)),
    "MLP (no graph)": ((37.5, 0.5), (45.9, 0.4)),
    "R-GCN": ((40.5, 1.1), (48.7, 0.6)),
    "RelGNN": ((41.2, 1.5), (48.8, 0.3)),
    "RelGNN, hierarchy edges only": ((41.4, 1.0), (49.4, 0.5)),
    "RelGNN, no hierarchy edges": ((38.1, 0.5), (46.5, 0.7)),
    "RelGNN, no clue flags": ((38.6, 1.1), (46.8, 0.9)),
}


def comparison_table() -> pd.DataFrame:
    rows = {}
    for method in results["within-repo test"]:
        row = {}
        for j, set_name in enumerate(EVAL_SETS):
            short = "within-repo" if j == 0 else "held-out"
            for metric in ("Hit@1", "Hit@5", "Hit@10", "MRR"):
                row[f"{short} {metric}"] = round(results[set_name][method][metric], 1)
            mean, std = REPORT_HIT10[method][j]
            row[f"{short} Hit@10 in the full experiments"] = f"{mean:.1f}" + (f" ± {std:.1f}" if std else "")
        rows[method] = row
    return pd.DataFrame(rows).T


comparison_table()

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.4))
methods = list(results["within-repo test"])
height = 0.38
for j, set_name in enumerate(EVAL_SETS):
    ax.barh([i + j * height for i in range(len(methods))], [results[set_name][m]["Hit@10"] for m in methods],
            height=height, label=set_name, color=["#4C72B0", "#DD8452"][j])
ax.set_yticks([i + height / 2 for i in range(len(methods))], methods, fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Hit@10 (%)")
ax.legend(fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

# %% [markdown]
# What to read from it (the 5-seed columns are the ones to trust):
#
# * **Learning helps.** An MLP on four text scores beats the best text retriever by 7 to 8 points.
# * **The graph helps.** With identical inputs, the GNNs beat the MLP by 3 to 4 points, several standard deviations.
# * **The fancy layer is not the reason.** `RelGNN` and plain R-GCN are within noise of each other.
# * **It is all hierarchy.** Keeping only "contains" edges loses nothing. Keeping only calls and inheritance drops
#   the GNN back to the MLP.
#
# ## 5. Taking the GNN apart
#
# ### 5.1 Where does the gain sit?
#
# Split the changed functions by how far they are from the nearest clue, and the issues by how many functions
# their fix touched.

# %%
focus = ["Dense retrieval", "MLP (no graph)", "R-GCN", "RelGNN"]
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
for ax, key, buckets, xlabel in ((axes[0], "by_hop", HOP_BUCKETS, "hops from the nearest clue node"),
                                 (axes[1], "by_size", SIZE_BUCKETS, "functions changed by the fix")):
    width = 0.8 / len(focus)
    for j, method in enumerate(focus):
        values = [results["within-repo test"][method][key].get(b, 0) for b in buckets]
        ax.bar([i + j * width for i in range(len(buckets))], values, width=width, label=method)
    ax.set_xticks([i + width * (len(focus) - 1) / 2 for i in range(len(buckets))], buckets)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Hit@10 (%)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_title("By distance from a clue (per changed function)")
axes[1].set_title("By size of the fix (per issue)")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# * The whole gain of the graph is at **one hop** from a clue: functions that sit next to a clue (in practice, in
#   the same file or class) go from under 5% to about 10%. On clue nodes themselves the MLP is already as good.
# * At two or more hops every method is near zero. That is about 40% of all changed functions, and it is the
#   real limit of this approach.
# * Fixes that touch 11 or more functions stay near 16% for everyone: ten slots cannot hold them.
#
# ### 5.2 Which edges does the trained model rely on?
#
# The ablations in section 4 *retrain* the model without some edges. A cheaper and more direct probe: take the
# trained `RelGNN` and hide one edge type **at inference only**. If the score drops, the model was using it.

# %%
PROBES = {
    "all edges (as trained)": (),
    "hide hierarchy (contains)": HIERARCHY,
    "hide calls": CALLS,
    "hide inheritance": INHERITS,
    "hide every edge": ALL_RELATIONS,
}
probe = {}
for label, hidden in PROBES.items():
    probe[label] = {}
    for set_name in EVAL_SETS:
        probe[label][set_name] = evaluate_model(models["RelGNN"], set_name, drop_relations=hidden)[1]["Hit@10"]
probe = pd.DataFrame(probe).T.round(1)
probe["change, within-repo"] = (probe.iloc[:, 0] - probe.iloc[0, 0]).round(1)
probe["change, held-out"] = (probe.iloc[:, 1] - probe.iloc[0, 1]).round(1)
probe

# %% [markdown]
# Hiding calls or inheritance barely moves the trained model. Hiding the hierarchy costs it most of what the graph
# gave. The GNN is doing something simple and sensible: **pooling evidence over a file and its classes, and
# handing it back to the functions inside.** "This file looks like the right place" lifts every function in it.
#
# ### 5.3 Explore it yourself
#
# Pick an issue and a model. You get the issue text, the model's top 10 (✓ = changed by the fix), where each changed
# function landed under every model, and a drawing of the code around the predictions. Issues are sorted so that
# number 0 is the one where the graph helped most; move the slider right for typical cases and far right for the
# ones where it hurt.

# %%
MODEL_NAMES = ["Dense retrieval", "MLP (no graph)", "R-GCN", "RelGNN"]


def rank_of(scores: torch.Tensor, data: Data) -> torch.Tensor:
    """Rank (1 = best) of every node among the candidates; non-candidates get 0."""
    order = ranking(scores, data)
    rank = torch.zeros(data.num_nodes, dtype=torch.long)
    rank[order] = torch.arange(1, order.numel() + 1)
    return rank


def node_label(data: Data, node: int, short: bool = False) -> str:
    """Path and qualified name of a node, e.g. /twine/package.py.HashManager.hash."""
    name = bundle[data.repo]["node_name"][int(data.node_id[node])] or "/"
    return name.rsplit("/", 1)[-1] if short else name


def issues_by_graph_gain(set_name: str) -> list[int]:
    """Issue numbers of an evaluation set, sorted by Hit@10(RelGNN) - Hit@10(MLP), biggest gain first."""
    items = EVAL_SETS[set_name]
    gain = [issue_metrics(g, d)["Hit@10"] - issue_metrics(m, d)["Hit@10"]
            for g, m, d in zip(predictions[set_name]["RelGNN"], predictions[set_name]["MLP (no graph)"], items)]
    return sorted(range(len(items)), key=lambda i: -gain[i])


ORDER = {set_name: issues_by_graph_gain(set_name) for set_name in EVAL_SETS}


def draw_neighbourhood(data: Data, scores: torch.Tensor, top_k: int = 10, max_files: int = 5,
                       max_rows: int = 8) -> None:
    """The model's top k and the changed functions, grouped under the file that contains them, with their ranks."""
    top = ranking(scores, data)[:top_k].tolist()
    gold = data.y.nonzero().view(-1).tolist()
    rank = rank_of(scores, data)
    src, dst = data.edge_index
    contains = data.edge_type == 0
    parent = torch.full((data.num_nodes,), -1, dtype=torch.long)
    parent[dst[contains]] = src[contains]
    node_type, clue = data.node_type, data.clue

    def file_of(node: int) -> int:
        while int(parent[node]) >= 0 and node_type[int(parent[node])] >= 2:
            node = int(parent[node])
        return node

    groups = collections.defaultdict(list)
    for node in set(top) | set(gold):
        groups[file_of(node)].append(node)
    for nodes in groups.values():
        nodes.sort(key=lambda n: int(rank[n]) or 10**9)
    files = sorted(groups, key=lambda f: int(rank[groups[f][0]]) or 10**9)[:max_files]
    rows = min(max_rows, max(len(groups[f]) for f in files))

    color = {"hit": "#55A868", "missed": "#C44E52", "wrong": "#4C72B0"}
    fig, ax = plt.subplots(figsize=(3.3 * len(files), 0.42 * rows + 1.6))
    for col, f in enumerate(files):
        x = col * 3.3
        ax.text(x, 0, node_label(data, f, short=True), fontsize=9, fontweight="bold", va="center",
                bbox=dict(boxstyle="round,pad=0.35", fc="#EEEEEE",
                          ec="#FF8C00" if clue[f] else "#BBBBBB", lw=2 if clue[f] else 1))
        shown = groups[f][:rows]
        ax.plot([x + 0.15, x + 0.15], [-0.45, -len(shown)], color="#CCCCCC", lw=1, zorder=0)
        prefix = node_label(data, f, short=True) + "."
        for row, node in enumerate(shown, start=1):
            kind = "hit" if node in gold and node in top else "missed" if node in gold else "wrong"
            ax.scatter([x + 0.15], [-row], s=70, color=color[kind], zorder=2,
                       edgecolors="#FF8C00" if clue[node] else "white", linewidths=2)
            name = node_label(data, node, short=True).removeprefix(prefix)
            name = name if len(name) <= 30 else "…" + name[-29:]
            ax.text(x + 0.4, -row, f"#{int(rank[node])}  {name}", fontsize=8, va="center")
        if len(groups[f]) > rows:
            ax.text(x + 0.4, -rows - 0.7, f"+ {len(groups[f]) - rows} more", fontsize=7, color="gray")
    handles = [plt.Line2D([], [], marker="o", ls="", color=color["hit"], label="changed, in the top 10"),
               plt.Line2D([], [], marker="o", ls="", color=color["missed"], label="changed, missed"),
               plt.Line2D([], [], marker="o", ls="", color=color["wrong"], label="in the top 10, not changed"),
               plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#FF8C00",
                          markeredgewidth=2, label="orange ring: clue node")]
    ax.legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=4, frameon=False)
    ax.set_xlim(-0.2, 3.3 * len(files))
    ax.set_ylim(-rows - 1, 0.6)
    ax.axis("off")
    ax.set_title("Grouped by file; #k is the node's rank among all candidates", fontsize=9, loc="left")
    plt.tight_layout()
    plt.show()


def explain_issue(test_set: str = "within-repo test", number: int = 0, model: str = "RelGNN") -> None:
    """Show one issue: its text, the model's top 10, where each changed function landed, and a drawing."""
    index = ORDER[test_set][number]
    data = EVAL_SETS[test_set][index]
    ranks = {m: rank_of(predictions[test_set][m][index], data) for m in MODEL_NAMES}
    hit10 = {m: issue_metrics(predictions[test_set][m][index], data)["Hit@10"] for m in MODEL_NAMES}

    print(f"{data.repo}, issue #{data.issue_idx}: {data.num_nodes} nodes, {int(data.cand.sum())} candidates, "
          f"{int(data.clue.sum())} clue nodes, {data.n_gold} changed functions")
    print("Hit@10:  " + "   ".join(f"{m} {100 * v:.0f}%" for m, v in hit10.items()))
    print("-" * 100)
    print(issue_text[(data.repo, data.issue_idx)][:700].strip())
    print("-" * 100)

    top = ranking(predictions[test_set][model][index], data)[:10].tolist()
    display(pd.DataFrame({
        "changed by the fix": ["✓" if data.y[n] else "" for n in top],
        f"top 10 of {model}": [node_label(data, n) for n in top],
        "clue": ["yes" if data.clue[n] else "" for n in top],
        "hops from a clue": [int(data.hop[n]) for n in top],
        "rank by dense": [int(ranks["Dense retrieval"][n]) for n in top],
        "rank by MLP": [int(ranks["MLP (no graph)"][n]) for n in top],
    }, index=range(1, len(top) + 1)))

    gold = data.y.nonzero().view(-1).tolist()
    display(pd.DataFrame({
        "changed function": [node_label(data, n) for n in gold],
        "hops from a clue": [int(data.hop[n]) for n in gold],
        **{f"rank by {m}": [int(ranks[m][n]) for n in gold] for m in MODEL_NAMES},
    }).sort_values(f"rank by {model}").head(15).reset_index(drop=True))
    draw_neighbourhood(data, predictions[test_set][model][index])


try:
    import ipywidgets as widgets
    widgets.interact(explain_issue,
                     test_set=widgets.Dropdown(options=list(EVAL_SETS), description="test set"),
                     number=widgets.IntSlider(min=0, max=len(EVAL_SETS["within-repo test"]) - 1, value=0,
                                              description="issue", continuous_update=False),
                     model=widgets.Dropdown(options=MODEL_NAMES, value="RelGNN", description="model"))
except ImportError:  # no widgets: show the first example
    explain_issue()

# %% [markdown]
# A static copy of the first example, for readers who view the notebook without running it:

# %%
explain_issue("within-repo test", 0, "RelGNN")

# %% [markdown]
# ## 6. What I take from this
#
# 1. **Measure the graph before you model it.** The clue nodes turned out to be the text retriever's own top
#    results, and changed functions cluster inside files. Those two facts predicted what the GNN would learn: its
#    job is to spread the clues' evidence to their neighbors, not to add an independent hint.
# 2. **The graph is worth 3 to 4 points of Hit@10 over an MLP with identical inputs**, on repositories seen in
#    training and on two never seen, with a seed-to-seed spread under 1 point.
# 3. **Bugs live in neighborhoods.** Containment edges alone give the full gain, call and inheritance edges add
#    nothing measurable once the hierarchy is there, the gain sits one hop from a clue, and the trained model
#    leans on the hierarchy, not on calls, when edges are hidden at test time.
# 4. **The next points come from better evidence.** Changed functions two or more hops from any clue (more than a
#    third of them) stay near 0% for every model, and depth does not change that. A text model trained for issue
#    localization, used to re-rank the GNN's top 50, adds another 1 to 2 points on top of the graph
#    (`results/rerank_swerank-s0.md` in the GitHub repository).
#
# **Limits.** One seed is shown here; the 5-seed numbers are in `results/final_*.md` in the GitHub repository.
# Co-change edges and code embeddings, which the full experiments test and find worth less than a point, are left
# out of this notebook to keep the download small. My evaluation ranks every class and function of the snapshot, while the GREPO paper ranks a subgraph
# around its anchors, so my numbers should not be compared directly with the paper's table.
