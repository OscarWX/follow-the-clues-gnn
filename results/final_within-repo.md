# Results: final, within-repo test

Training repositories: 15; held-out: ['geopandas', 'streamlink']; issues by split: {'train': 1103, 'val': 116, 'test': 311, 'heldout': 1398, 'heldout_test': 280}. On average 2054 alive nodes, 1608 candidates, 64 clue nodes and 10.4 changed functions per issue. Trained models: mean ± std over 5 seeds.

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 6.7 | 17.5 | 24.7 | 33.1 | 31.1 |
| BM25 (rewritten queries) | 7.4 | 22.0 | 28.7 | 35.2 | 37.2 |
| Dense (GREPO embeddings) | 6.7 | 19.4 | 29.5 | 39.8 | 37.0 |
| Clues first, then dense | 6.7 | 19.4 | 29.7 | 40.5 | 37.0 |
| PageRank from clues | 2.3 | 7.7 | 15.8 | 30.8 | 22.5 |
| Dense + PageRank (RRF) | 4.2 | 16.8 | 28.5 | 41.4 | 31.7 |
| MLP on node features (no graph) | 12.3 ± 0.5 | 29.5 ± 0.2 | 37.5 ± 0.5 | 46.5 ± 0.3 | 49.0 ± 0.6 |
| R-GCN (mean, structural edges) | 12.9 ± 1.1 | 30.2 ± 0.4 | 40.5 ± 1.1 | 51.0 ± 0.9 | 50.2 ± 1.5 |
| RelGNN | 13.2 ± 0.4 | 30.8 ± 0.7 | 41.6 ± 0.8 | 52.0 ± 0.9 | 51.1 ± 1.2 |
| RelGNN - hierarchy | 12.4 ± 0.5 | 29.1 ± 0.9 | 38.0 ± 1.2 | 48.2 ± 0.8 | 48.6 ± 1.2 |
| RelGNN - calls | 13.2 ± 0.4 | 31.5 ± 0.4 | 42.0 ± 0.5 | 52.4 ± 0.8 | 52.0 ± 1.0 |
| RelGNN - inherits | 13.1 ± 0.8 | 31.4 ± 1.1 | 40.8 ± 0.7 | 51.8 ± 1.2 | 51.2 ± 1.1 |
| RelGNN - co-change | 13.1 ± 1.2 | 30.1 ± 0.8 | 41.2 ± 1.5 | 51.5 ± 1.5 | 51.0 ± 2.2 |
| RelGNN, hierarchy only | 13.8 ± 0.4 | 30.6 ± 1.2 | 41.4 ± 1.0 | 52.0 ± 1.4 | 51.9 ± 1.7 |
| RelGNN, calls only | 12.7 ± 0.4 | 29.7 ± 0.1 | 38.1 ± 0.5 | 47.0 ± 0.9 | 49.0 ± 0.9 |
| RelGNN, co-change only | 12.1 ± 0.4 | 29.4 ± 0.4 | 38.8 ± 0.4 | 48.1 ± 0.5 | 49.2 ± 0.3 |
| RelGNN - history features | 13.2 ± 0.4 | 30.6 ± 0.5 | 40.4 ± 0.6 | 51.6 ± 0.7 | 51.1 ± 1.3 |
| RelGNN - clue flags | 13.2 ± 0.4 | 29.8 ± 0.8 | 38.6 ± 1.1 | 50.2 ± 0.6 | 50.1 ± 0.8 |
| RelGNN + embeddings | 13.6 ± 1.3 | 30.6 ± 0.6 | 40.4 ± 0.6 | 50.3 ± 0.9 | 50.2 ± 2.6 |
| RelGNN, mean only | 13.4 ± 0.5 | 31.0 ± 0.6 | 41.3 ± 1.1 | 52.1 ± 0.8 | 51.0 ± 1.0 |
| RelGNN, max only | 12.8 ± 0.5 | 30.6 ± 0.8 | 41.2 ± 0.5 | 51.1 ± 0.7 | 50.5 ± 0.7 |
| RelGNN, 1 layer | 13.2 ± 0.8 | 30.2 ± 0.7 | 39.8 ± 0.8 | 49.8 ± 1.3 | 50.6 ± 1.2 |
| RelGNN, 2 layers | 12.7 ± 0.7 | 30.7 ± 0.8 | 41.1 ± 0.7 | 51.5 ± 0.7 | 51.2 ± 1.2 |
| RelGNN, 4 layers | 13.0 ± 0.6 | 31.1 ± 0.9 | 41.2 ± 1.1 | 51.7 ± 0.9 | 51.3 ± 1.1 |

Hit@10 over gold functions, by hop distance from the nearest clue node (count of gold functions in parentheses):

| Method | 0 (clue) (965) | 1 (688) | 2 (593) | 3+ (661) | unreached (4) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 27.2 | 8.3 | 4.4 | 3.3 | 0.0 |
| BM25 (rewritten queries) | 35.1 | 4.9 | 2.0 | 0.5 | 0.0 |
| Dense (GREPO embeddings) | 45.3 | 0.7 | 0.2 | 0.3 | 0.0 |
| Clues first, then dense | 46.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| PageRank from clues | 25.4 | 4.1 | 0.0 | 0.0 | 0.0 |
| Dense + PageRank (RRF) | 43.9 | 1.2 | 0.0 | 0.0 | 0.0 |
| MLP on node features (no graph) | 52.2 | 4.7 | 0.4 | 0.6 | 0.0 |
| R-GCN (mean, structural edges) | 51.1 | 9.3 | 2.1 | 0.7 | 0.0 |
| RelGNN | 51.6 | 10.9 | 3.2 | 1.1 | 0.0 |
| RelGNN - hierarchy | 50.7 | 9.1 | 1.2 | 0.6 | 0.0 |
| RelGNN - calls | 51.7 | 11.7 | 2.1 | 1.1 | 0.0 |
| RelGNN - inherits | 51.9 | 10.2 | 2.7 | 0.9 | 0.0 |
| RelGNN - co-change | 52.4 | 9.5 | 2.6 | 0.8 | 0.0 |
| RelGNN, hierarchy only | 53.2 | 9.0 | 1.4 | 0.8 | 0.0 |
| RelGNN, calls only | 51.4 | 7.2 | 0.9 | 0.4 | 0.0 |
| RelGNN, co-change only | 53.6 | 6.5 | 1.0 | 0.6 | 0.0 |
| RelGNN - history features | 50.4 | 10.1 | 3.7 | 0.9 | 0.0 |
| RelGNN - clue flags | 49.0 | 11.0 | 2.4 | 0.8 | 0.0 |
| RelGNN + embeddings | 50.6 | 11.5 | 2.7 | 0.6 | 0.0 |
| RelGNN, mean only | 51.4 | 10.7 | 2.0 | 1.0 | 0.0 |
| RelGNN, max only | 51.0 | 10.6 | 3.6 | 0.7 | 0.0 |
| RelGNN, 1 layer | 51.7 | 9.0 | 0.8 | 0.6 | 0.0 |
| RelGNN, 2 layers | 50.3 | 11.6 | 3.4 | 0.8 | 0.0 |
| RelGNN, 4 layers | 50.1 | 11.2 | 3.3 | 0.9 | 0.0 |

Hit@10 by the number of functions the fix changed (number of test issues in parentheses):

| Method | 1 (63) | 2-3 (75) | 4-10 (96) | 11+ (77) |
| --- | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 38.1 | 32.4 | 21.5 | 10.2 |
| BM25 (rewritten queries) | 50.8 | 34.9 | 24.3 | 10.2 |
| Dense (GREPO embeddings) | 41.3 | 40.4 | 26.6 | 12.7 |
| Clues first, then dense | 42.9 | 40.4 | 26.3 | 12.5 |
| PageRank from clues | 19.0 | 22.0 | 14.1 | 9.1 |
| Dense + PageRank (RRF) | 42.9 | 36.9 | 25.4 | 12.4 |
| MLP on node features (no graph) | 54.9 | 49.9 | 34.5 | 14.9 |
| R-GCN (mean, structural edges) | 60.3 | 55.7 | 35.7 | 15.6 |
| RelGNN | 60.3 | 57.2 | 37.2 | 16.3 |
| RelGNN - hierarchy | 53.3 | 51.3 | 34.7 | 16.6 |
| RelGNN - calls | 62.2 | 57.7 | 37.3 | 16.1 |
| RelGNN - inherits | 59.4 | 55.8 | 36.2 | 16.6 |
| RelGNN - co-change | 60.3 | 57.4 | 36.1 | 16.2 |
| RelGNN, hierarchy only | 62.5 | 56.3 | 36.5 | 15.8 |
| RelGNN, calls only | 56.8 | 49.7 | 34.5 | 15.8 |
| RelGNN, co-change only | 55.6 | 51.1 | 36.3 | 16.1 |
| RelGNN - history features | 57.5 | 56.0 | 36.7 | 15.8 |
| RelGNN - clue flags | 52.7 | 54.0 | 35.4 | 16.0 |
| RelGNN + embeddings | 58.4 | 55.2 | 35.8 | 16.7 |
| RelGNN, mean only | 61.6 | 57.4 | 35.7 | 16.1 |
| RelGNN, max only | 60.6 | 56.2 | 36.6 | 16.5 |
| RelGNN, 1 layer | 59.7 | 54.0 | 34.9 | 15.8 |
| RelGNN, 2 layers | 59.4 | 57.5 | 36.1 | 16.3 |
| RelGNN, 4 layers | 60.3 | 57.3 | 36.2 | 16.0 |

Hit@10 by test repository (number of test issues in parentheses):

| Method | scrapy-splash (2) | segmentation_models.pytorch (5) | twine (21) | llama_deploy (7) | feature_engine (16) | icloud_photos_downloader (12) | jupyter-ai (37) | openai-agents-python (16) | ntc-templates (1) | csvkit (14) | instructlab (34) | dynaconf (32) | crawlee-python (36) | tox (42) | mesa (36) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 64.3 | 48.8 | 43.0 | 5.3 | 39.8 | 13.1 | 27.7 | 26.1 | 100.0 | 28.7 | 26.8 | 15.6 | 21.9 | 14.0 | 23.3 |
| BM25 (rewritten queries) | 57.1 | 41.2 | 51.2 | 4.4 | 41.3 | 21.1 | 24.6 | 25.6 | 100.0 | 31.6 | 31.8 | 22.6 | 26.0 | 26.8 | 24.0 |
| Dense (GREPO embeddings) | 64.3 | 55.4 | 47.6 | 1.7 | 43.9 | 11.6 | 16.5 | 26.6 | 100.0 | 36.4 | 25.0 | 25.6 | 27.1 | 28.1 | 39.7 |
| Clues first, then dense | 64.3 | 55.4 | 47.6 | 1.7 | 42.5 | 11.6 | 16.8 | 32.8 | 100.0 | 36.4 | 24.8 | 25.3 | 27.1 | 28.2 | 39.4 |
| PageRank from clues | 7.1 | 7.1 | 15.9 | 1.7 | 31.7 | 7.9 | 8.0 | 9.9 | 100.0 | 4.9 | 20.0 | 7.7 | 23.6 | 11.0 | 29.0 |
| Dense + PageRank (RRF) | 57.1 | 42.1 | 37.5 | 1.7 | 50.5 | 16.6 | 18.0 | 23.2 | 100.0 | 40.6 | 24.2 | 25.8 | 29.6 | 23.1 | 37.1 |
| MLP on node features (no graph) | 71.4 | 62.5 | 63.1 | 8.5 | 49.3 | 22.2 | 29.2 | 29.2 | 100.0 | 45.7 | 38.4 | 31.6 | 32.6 | 34.1 | 43.2 |
| R-GCN (mean, structural edges) | 68.6 | 73.9 | 70.4 | 5.3 | 50.1 | 26.6 | 30.3 | 33.2 | 100.0 | 52.7 | 41.0 | 38.0 | 37.9 | 35.9 | 41.6 |
| RelGNN | 70.0 | 71.1 | 72.1 | 5.4 | 49.0 | 26.2 | 33.1 | 34.5 | 100.0 | 49.6 | 43.9 | 39.0 | 39.4 | 35.9 | 42.8 |
| RelGNN - hierarchy | 65.7 | 62.3 | 61.7 | 4.8 | 44.3 | 22.1 | 29.0 | 31.5 | 100.0 | 49.6 | 40.9 | 29.5 | 35.8 | 38.3 | 40.7 |
| RelGNN - calls | 67.1 | 71.2 | 70.0 | 4.7 | 51.1 | 25.6 | 36.7 | 32.3 | 100.0 | 51.9 | 43.5 | 39.9 | 37.5 | 36.8 | 44.2 |
| RelGNN - inherits | 71.4 | 73.8 | 69.1 | 5.3 | 51.0 | 27.7 | 32.9 | 32.9 | 100.0 | 50.8 | 42.7 | 35.5 | 37.9 | 35.6 | 42.6 |
| RelGNN - co-change | 71.4 | 75.1 | 69.8 | 5.0 | 51.5 | 28.7 | 30.7 | 36.9 | 100.0 | 49.1 | 42.9 | 37.7 | 38.3 | 36.5 | 42.9 |
| RelGNN, hierarchy only | 71.4 | 71.2 | 68.0 | 4.4 | 51.4 | 26.4 | 34.9 | 34.5 | 100.0 | 50.3 | 43.6 | 38.4 | 38.5 | 36.5 | 41.9 |
| RelGNN, calls only | 71.4 | 63.5 | 62.1 | 6.3 | 51.0 | 26.9 | 30.1 | 36.5 | 100.0 | 47.8 | 39.9 | 30.6 | 33.1 | 34.8 | 40.0 |
| RelGNN, co-change only | 71.4 | 62.4 | 61.4 | 4.1 | 53.5 | 23.1 | 29.7 | 28.9 | 100.0 | 48.9 | 40.5 | 31.6 | 35.4 | 37.2 | 43.8 |
| RelGNN - history features | 67.1 | 67.2 | 70.1 | 5.4 | 48.4 | 29.7 | 30.3 | 34.7 | 100.0 | 48.3 | 42.4 | 36.8 | 38.3 | 36.6 | 40.7 |
| RelGNN - clue flags | 67.1 | 62.9 | 68.2 | 6.2 | 46.9 | 29.2 | 29.9 | 29.6 | 100.0 | 49.0 | 41.1 | 33.9 | 39.7 | 33.1 | 36.4 |
| RelGNN + embeddings | 71.4 | 67.0 | 66.4 | 5.2 | 47.2 | 24.3 | 33.5 | 30.7 | 100.0 | 50.9 | 44.7 | 37.4 | 40.9 | 33.6 | 40.3 |
| RelGNN, mean only | 70.0 | 71.4 | 70.6 | 5.6 | 51.9 | 27.9 | 31.2 | 32.4 | 100.0 | 49.7 | 43.8 | 38.4 | 38.5 | 37.0 | 43.1 |
| RelGNN, max only | 71.4 | 69.8 | 69.3 | 5.6 | 51.8 | 28.9 | 32.3 | 34.4 | 100.0 | 49.7 | 42.8 | 40.2 | 38.2 | 36.2 | 41.1 |
| RelGNN, 1 layer | 71.4 | 65.1 | 70.0 | 5.8 | 51.2 | 27.0 | 32.3 | 35.3 | 100.0 | 48.1 | 43.7 | 33.9 | 38.0 | 34.0 | 37.8 |
| RelGNN, 2 layers | 72.9 | 71.2 | 68.7 | 4.7 | 47.9 | 28.2 | 33.6 | 33.3 | 100.0 | 49.9 | 45.3 | 37.1 | 37.5 | 35.0 | 43.8 |
| RelGNN, 4 layers | 68.6 | 69.8 | 70.8 | 5.3 | 48.7 | 28.9 | 31.7 | 33.1 | 100.0 | 49.6 | 44.7 | 37.9 | 39.3 | 35.7 | 42.4 |
