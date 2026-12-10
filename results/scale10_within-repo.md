# Results: scale10, within-repo test

Training repositories: 10; held-out: ['geopandas', 'streamlink']; issues by split: {'train': 460, 'val': 116, 'test': 311, 'heldout': 1398, 'heldout_test': 280}. On average 2054 alive nodes, 1608 candidates, 64 clue nodes and 10.4 changed functions per issue. Trained models: mean ± std over 5 seeds.

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 6.7 | 17.5 | 24.7 | 33.1 | 31.1 |
| BM25 (rewritten queries) | 7.4 | 22.0 | 28.7 | 35.2 | 37.2 |
| Dense (GREPO embeddings) | 6.7 | 19.4 | 29.5 | 39.8 | 37.0 |
| Clues first, then dense | 6.7 | 19.4 | 29.7 | 40.5 | 37.0 |
| PageRank from clues | 2.3 | 7.7 | 15.8 | 30.8 | 22.5 |
| Dense + PageRank (RRF) | 4.2 | 16.8 | 28.5 | 41.4 | 31.7 |
| MLP on node features (no graph) | 12.3 ± 0.1 | 28.9 ± 0.2 | 37.7 ± 0.9 | 46.4 ± 0.2 | 48.3 ± 0.6 |
| RelGNN | 12.4 ± 0.4 | 29.8 ± 1.0 | 39.9 ± 0.7 | 50.2 ± 0.7 | 49.5 ± 0.7 |

Hit@10 over gold functions, by hop distance from the nearest clue node (count of gold functions in parentheses):

| Method | 0 (clue) (965) | 1 (688) | 2 (593) | 3+ (661) | unreached (4) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 27.2 | 8.3 | 4.4 | 3.3 | 0.0 |
| BM25 (rewritten queries) | 35.1 | 4.9 | 2.0 | 0.5 | 0.0 |
| Dense (GREPO embeddings) | 45.3 | 0.7 | 0.2 | 0.3 | 0.0 |
| Clues first, then dense | 46.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| PageRank from clues | 25.4 | 4.1 | 0.0 | 0.0 | 0.0 |
| Dense + PageRank (RRF) | 43.9 | 1.2 | 0.0 | 0.0 | 0.0 |
| MLP on node features (no graph) | 52.0 | 3.8 | 0.7 | 0.6 | 0.0 |
| RelGNN | 49.0 | 11.9 | 2.5 | 0.5 | 0.0 |

Hit@10 by the number of functions the fix changed (number of test issues in parentheses):

| Method | 1 (63) | 2-3 (75) | 4-10 (96) | 11+ (77) |
| --- | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 38.1 | 32.4 | 21.5 | 10.2 |
| BM25 (rewritten queries) | 50.8 | 34.9 | 24.3 | 10.2 |
| Dense (GREPO embeddings) | 41.3 | 40.4 | 26.6 | 12.7 |
| Clues first, then dense | 42.9 | 40.4 | 26.3 | 12.5 |
| PageRank from clues | 19.0 | 22.0 | 14.1 | 9.1 |
| Dense + PageRank (RRF) | 42.9 | 36.9 | 25.4 | 12.4 |
| MLP on node features (no graph) | 57.1 | 49.5 | 34.2 | 14.4 |
| RelGNN | 55.9 | 58.3 | 34.4 | 15.8 |

Hit@10 by test repository (number of test issues in parentheses):

| Method | scrapy-splash (2) | segmentation_models.pytorch (5) | twine (21) | llama_deploy (7) | feature_engine (16) | icloud_photos_downloader (12) | jupyter-ai (37) | openai-agents-python (16) | ntc-templates (1) | csvkit (14) | instructlab (34) | dynaconf (32) | crawlee-python (36) | tox (42) | mesa (36) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 64.3 | 48.8 | 43.0 | 5.3 | 39.8 | 13.1 | 27.7 | 26.1 | 100.0 | 28.7 | 26.8 | 15.6 | 21.9 | 14.0 | 23.3 |
| BM25 (rewritten queries) | 57.1 | 41.2 | 51.2 | 4.4 | 41.3 | 21.1 | 24.6 | 25.6 | 100.0 | 31.6 | 31.8 | 22.6 | 26.0 | 26.8 | 24.0 |
| Dense (GREPO embeddings) | 64.3 | 55.4 | 47.6 | 1.7 | 43.9 | 11.6 | 16.5 | 26.6 | 100.0 | 36.4 | 25.0 | 25.6 | 27.1 | 28.1 | 39.7 |
| Clues first, then dense | 64.3 | 55.4 | 47.6 | 1.7 | 42.5 | 11.6 | 16.8 | 32.8 | 100.0 | 36.4 | 24.8 | 25.3 | 27.1 | 28.2 | 39.4 |
| PageRank from clues | 7.1 | 7.1 | 15.9 | 1.7 | 31.7 | 7.9 | 8.0 | 9.9 | 100.0 | 4.9 | 20.0 | 7.7 | 23.6 | 11.0 | 29.0 |
| Dense + PageRank (RRF) | 57.1 | 42.1 | 37.5 | 1.7 | 50.5 | 16.6 | 18.0 | 23.2 | 100.0 | 40.6 | 24.2 | 25.8 | 29.6 | 23.1 | 37.1 |
| MLP on node features (no graph) | 68.6 | 63.8 | 65.2 | 5.2 | 50.7 | 20.6 | 27.9 | 30.4 | 100.0 | 47.9 | 42.1 | 29.5 | 31.5 | 35.0 | 42.2 |
| RelGNN | 67.1 | 78.1 | 69.5 | 5.9 | 48.6 | 24.5 | 33.0 | 30.3 | 100.0 | 51.8 | 41.7 | 30.9 | 36.6 | 37.0 | 42.1 |
