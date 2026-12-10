# Follow the Clues: GNNs for issue localization on GREPO

Stanford CS224W (Autumn 2026) course project by Xiang (Oscar) Wan.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OscarWX/follow-the-clues-gnn/blob/main/colab/Follow_the_Clues.ipynb)

Given a GitHub issue and the repository as it was when the issue was filed, rank every class and
function so that the ones the fix changes come first. Each issue becomes its own PyTorch Geometric
graph (directories, files, classes and functions; containment, call, inheritance and co-change
edges), and a relational GNN scores every node. The data is [GREPO](https://arxiv.org/abs/2602.13921)
(KDD 2026): 15 small training repositories and two repositories held out completely, `geopandas`
and `streamlink`.

The main finding: **bugs live in neighborhoods, not call chains.** Message passing adds 3–4 points
of Hit@10 over an MLP with identical inputs, also on the held-out repositories, and the
containment hierarchy (directory → file → class → function) carries all of that gain. Calls,
inheritance and co-change edges can each be dropped without a measurable loss.

![Hit@10 on both test sets](figures/fig4_main_results.png)

## Results

Hit@10 (%), mean ± std over 5 seeds, trained on 15 repositories (1,103 issues). Full tables with
Hit@1/5/20, MRR and recall by hop distance are in [`results/`](results).

| Method | Within-repo test (311 issues) | Held-out repositories (1,398 issues) |
| --- | ---: | ---: |
| BM25 (rewritten queries) | 28.7 | 34.2 |
| Dense retrieval (GREPO embeddings) | 29.5 | 39.2 |
| MLP on node features (no graph) | 37.5 ± 0.5 | 45.9 ± 0.4 |
| R-GCN | 40.5 ± 1.1 | 48.7 ± 0.6 |
| RelGNN (mean + max per relation) | 41.6 ± 0.8 | 48.9 ± 0.3 |
| RelGNN, hierarchy edges only | 41.4 ± 1.0 | 49.4 ± 0.5 |
| RelGNN without hierarchy edges | 38.0 ± 1.2 | 46.5 ± 1.3 |

| File | Contents |
| --- | --- |
| `results/final_within-repo.md`, `final_held-out.md`, `final_held-out-last20.md` | all 18 configurations on the three test sets |
| `results/probe_final.md` | label homophily per relation, hand-made-feature baselines |
| `results/scale5_*.md`, `scale10_*.md` | the same models trained on 5 and 10 repositories |
| `results/rerank_swerank-s0.md` | RelGNN followed by a SweRankEmbed text reranker |
| `results/*.json` | the numbers behind the tables and figures |

## The Colab notebook

[`colab/Follow_the_Clues.ipynb`](colab/Follow_the_Clues.ipynb) is the self-contained version of the
project: it downloads a 55 MB data bundle (the release asset `colab-v1/ftc_bundle.zip`), builds one
graph per issue, looks at the data, trains an MLP, an R-GCN and RelGNN, probes which edges the
trained model uses, and opens an issue-by-issue explorer. `Runtime > Run all` runs a quick version
(5 training repositories, one seed); the saved outputs come from that run. Set `FULL_RUN = True` in
the first code cell to train on all 15 repositories.

The notebook is generated from [`colab/notebook_src.py`](colab/notebook_src.py):

```bash
python colab/build_notebook.py    # notebook_src.py -> Follow_the_Clues.ipynb
python colab/run_notebook.py      # execute it locally and save the outputs (needs colab/ftc_bundle.zip)
```

## Layout

```
src/clues/    GREPO loader, per-issue snapshots and features, history features, models, metrics
scripts/      download, caching, experiments, probes, reranking, figures, Colab bundle export
configs/      repository lists (repos_milestone.txt = the 15 training repos, repos_test_small.txt = the 2 held-out)
colab/        the notebook, its source, and the scripts that build and run it
results/      final result tables (Markdown) and raw numbers (JSON)
figures/      figures used in the blog post (scripts/make_medium_figures.py)
tests/        pytest unit tests
```

## Reproducing the full experiments

Setup (Python 3.10+; install the torch build for your machine first):

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
pip install -e ".[dev]"
pytest
```

On Windows, if importing torch fails with `OMP: Error #15`, set `KMP_DUPLICATE_LIB_OK=TRUE`.

Pipeline (everything runs on a laptop CPU; the experiment grid took about 3 hours with 6 workers,
and each worker needs about 2–3 GB of RAM):

```bash
# 1. download the 15 training and 2 held-out repositories from ModelScope
#    (about 24 GB, mostly GREPO's code embeddings)
python scripts/download_grepo.py --repo-list configs/repos_milestone.txt
python scripts/download_grepo.py --repo-list configs/repos_test_small.txt

# 2. per-issue snapshots, features and labels; then change-history features and co-change edges
for list in configs/repos_milestone.txt configs/repos_test_small.txt; do
    python scripts/build_cache.py --repo-list $list
    python scripts/build_history.py --repo-list $list --workers 6
done

# 3. the final grid (18 configurations x 5 seeds), data scaling, and the feature probe
python scripts/overnight.py

# 4. optional: text reranking on top of RelGNN
python scripts/save_scores.py --repo-list configs/repos_milestone.txt --test-repos geopandas streamlink \
    --model RelGNN --seed 0
python scripts/text_rerank.py --repo-list configs/repos_milestone.txt --test-repos geopandas streamlink \
    --first RelGNN --seed 0 --text-model Salesforce/SweRankEmbed-Small --kind bi --pool 50 --trust-remote-code

# 5. figures and the Colab bundle
python scripts/make_medium_figures.py --out figures
python scripts/export_colab_bundle.py --repo-list configs/repos_milestone.txt --test-repos geopandas streamlink
```

Set `GREPO_DATA_ROOT` to keep the GREPO files outside `data/grepo`. `slurm/job.sbatch` is a generic
template for running any of these commands on a cluster.

## Notes on the data

- A GREPO graph covers a repository's whole history: a node is alive at issue time `t` when
  `starttimestamp <= t < endtimestamp`, and each issue only sees that snapshot.
- Node types: 0 directory, 1 file, 2 module, 3 class, 4 function. Edge types come in pairs:
  0/1 contains, 2/3 calls, 4/5 inherits, 6/7 previous version of the same entity (not used).
- Hit@K follows GREPO: per-issue recall at K, averaged over issues. This pipeline ranks every class
  and function of the snapshot, while GREPO's models rank a one-hop subgraph around their anchors,
  so the numbers are not directly comparable with the GREPO paper's tables.
- An issue's `idx` here is its row in GREPO's `pulldata_re_full_1002/<repo>` table, not its GitHub
  number (twine idx 376 is GitHub issue #684, fixed in PR #956).

## Acknowledgements

Data and graph construction come from GREPO ([paper](https://arxiv.org/abs/2602.13921),
[code](https://github.com/qingpingmo/GREPO), MIT license). "RelGNN" is the name of the layer in
this project; it is unrelated to RelGNN from relational deep learning (Chen et al., ICML 2025).
