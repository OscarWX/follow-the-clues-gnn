import torch

from clues.instances import bfs_hops, tokenize
from clues.models import Ranker, listwise_loss, personalized_pagerank


def _toy_instance():
    # path graph 0-1-2-3 (contains edges both ways), clue on node 0, gold is node 1
    src = torch.tensor([0, 1, 1, 2, 2, 3])
    dst = torch.tensor([1, 0, 2, 1, 3, 2])
    n = 4
    return {
        "repo": "toy",
        "nodes": torch.arange(n),
        "edge_index": torch.stack([src, dst]),
        "edge_type": torch.tensor([0, 1, 0, 1, 0, 1]),
        "ntype": torch.tensor([1, 4, 4, 4]),
        "cand": torch.tensor([False, True, True, True]),
        "seed_ext": torch.tensor([True, False, False, False]),
        "seed_inf": torch.zeros(n, dtype=torch.bool),
        "dense_max": torch.zeros(n),
        "dense_mean": torch.zeros(n),
        "bm25_text": torch.zeros(n),
        "bm25_query": torch.zeros(n),
        "qemb": torch.randn(8).half(),
        "gold": torch.tensor([1]),
        "n_gold": 1,
    }


def test_tokenize_splits_identifiers():
    assert tokenize("SplashAwareDupeFilter.request_fingerprint") == ["splash", "aware", "dupe", "filter", "request", "fingerprint"]


def test_bfs_hops_on_path():
    inst = _toy_instance()
    assert bfs_hops(inst["edge_index"], 4, torch.tensor([0])).tolist() == [0, 1, 2, 3]


def test_pagerank_decays_with_distance():
    ppr = personalized_pagerank(_toy_instance())
    assert ppr[1] > ppr[2] > ppr[3]


def test_seeded_rgcn_learns_one_hop_neighbor():
    torch.manual_seed(0)
    inst = _toy_instance()
    emb = torch.randn(4, 8).half()
    model = Ranker(graph="rgcn", use_seed=True, hidden=16, layers=1, emb_dim=8, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(100):
        loss = listwise_loss(model(inst, emb), inst)
        opt.zero_grad()
        loss.backward()
        opt.step()
    scores = model(inst, emb)
    assert scores[1] > scores[2] and scores[1] > scores[3]


def test_relgnn_uses_co_change_edges():
    """Node 3 is three hops from the clue but co-changed with node 0; only the co-change relation can find it."""
    torch.manual_seed(0)
    inst = _toy_instance()
    inst.update(hist=torch.zeros(4, 5).half(), cc_edge_index=torch.tensor([[0], [3]]), cc_weight=torch.tensor([1.0]),
                gold=torch.tensor([3]))
    emb = torch.randn(4, 8).half()
    model = Ranker(graph="rel", relations=(6,), use_emb=False, use_hist=True, hidden=16, layers=1, dropout=0.0, jk=True)
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    for _ in range(100):
        loss = listwise_loss(model(inst, emb), inst)
        opt.zero_grad()
        loss.backward()
        opt.step()
    scores = model(inst, emb)
    assert scores[3] > scores[1] and scores[3] > scores[2]


def test_history_counts_changes_before_the_snapshot_only():
    from types import SimpleNamespace

    from clues.history import RepoHistory

    # Two functions (lineages a: nodes 0 -> 1 -> 2, b: nodes 3 -> 4). a is modified at commits 2 and 5,
    # b at commit 2, so at snapshot 3 they have co-changed once and a's later change must be invisible.
    graph = SimpleNamespace(
        num_nodes=5,
        type=torch.tensor([4, 4, 4, 4, 4]),
        starttimestamp=torch.tensor([0, 2, 5, 1, 2]),
        endtimestamp=torch.tensor([2, 5, 2 ** 62 + 1, 2, 2 ** 62 + 1]),
        edge_index=torch.tensor([[1, 2, 4], [0, 1, 3]]),  # newer -> older
        edge_attr=torch.tensor([6, 6, 6]),
    )
    table = {"modified": ["False", "True", "True", "False", "True"], "path": ["/a.py"] * 3 + ["/tests/b.py"] * 2,
             "attr": ['{"code": "x\\ny"}'] * 5, "start_commit": ["c0", "c2", "c5", "c1", "c2"]}
    history = RepoHistory(SimpleNamespace(graph=graph, nodes=table))
    f = history.features(3, torch.tensor([1, 4]), torch.tensor([True, True]))
    assert f["churn"].tolist() == [2, 2]          # creation + one modification each
    assert f["age"].tolist() == [1, 1]            # both last changed at commit 2
    assert f["is_test"].tolist() == [False, True]
    assert sorted(f["cc_edge_index"].T.tolist()) == [[0, 1], [1, 0]]
    later = history.features(6, torch.tensor([2, 4]), torch.tensor([True, True]))
    assert later["churn"].tolist() == [3, 2]
