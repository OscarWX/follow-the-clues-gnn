# Results: final, held-out repositories

Training repositories: 15; held-out: ['geopandas', 'streamlink']; issues by split: {'train': 1103, 'val': 116, 'test': 311, 'heldout': 1398, 'heldout_test': 280}. On average 2054 alive nodes, 1608 candidates, 64 clue nodes and 10.4 changed functions per issue. Trained models: mean ± std over 5 seeds.

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 6.8 | 18.3 | 24.9 | 31.5 | 31.7 |
| BM25 (rewritten queries) | 10.1 | 26.7 | 34.2 | 41.8 | 43.7 |
| Dense (GREPO embeddings) | 10.4 | 30.3 | 39.2 | 47.5 | 46.9 |
| Clues first, then dense | 10.4 | 30.3 | 39.2 | 48.9 | 47.0 |
| PageRank from clues | 2.6 | 9.4 | 17.7 | 32.7 | 23.2 |
| Dense + PageRank (RRF) | 8.7 | 27.9 | 39.1 | 49.4 | 41.5 |
| MLP on node features (no graph) | 14.5 ± 0.2 | 36.8 ± 0.3 | 45.9 ± 0.4 | 53.3 ± 0.3 | 55.7 ± 0.1 |
| R-GCN (mean, structural edges) | 13.8 ± 0.8 | 38.6 ± 0.7 | 48.7 ± 0.6 | 56.8 ± 0.6 | 55.0 ± 1.2 |
| RelGNN | 14.2 ± 0.6 | 38.9 ± 0.4 | 48.9 ± 0.3 | 56.9 ± 0.1 | 55.0 ± 1.0 |
| RelGNN - hierarchy | 14.5 ± 0.7 | 36.8 ± 0.8 | 46.5 ± 1.3 | 54.7 ± 1.1 | 54.8 ± 1.2 |
| RelGNN - calls | 15.2 ± 0.3 | 39.4 ± 0.5 | 49.1 ± 0.6 | 57.2 ± 0.7 | 56.2 ± 0.9 |
| RelGNN - inherits | 14.2 ± 0.4 | 38.9 ± 0.7 | 48.8 ± 0.7 | 56.8 ± 0.6 | 55.3 ± 0.9 |
| RelGNN - co-change | 13.7 ± 0.7 | 38.5 ± 0.6 | 48.8 ± 0.3 | 56.7 ± 0.7 | 54.7 ± 1.4 |
| RelGNN, hierarchy only | 14.5 ± 0.4 | 39.1 ± 0.7 | 49.4 ± 0.5 | 57.3 ± 0.6 | 56.1 ± 0.7 |
| RelGNN, calls only | 14.7 ± 0.5 | 36.9 ± 0.7 | 46.5 ± 0.7 | 54.3 ± 0.7 | 55.5 ± 0.7 |
| RelGNN, co-change only | 14.8 ± 0.2 | 37.6 ± 0.4 | 47.2 ± 0.4 | 55.2 ± 0.4 | 55.6 ± 0.4 |
| RelGNN - history features | 14.6 ± 0.3 | 38.5 ± 0.8 | 48.0 ± 0.6 | 56.4 ± 0.7 | 55.6 ± 0.3 |
| RelGNN - clue flags | 13.4 ± 0.9 | 36.4 ± 1.3 | 46.8 ± 0.9 | 55.2 ± 0.7 | 53.0 ± 1.6 |
| RelGNN + embeddings | 13.3 ± 1.1 | 37.8 ± 2.2 | 47.3 ± 2.0 | 55.9 ± 1.3 | 54.2 ± 1.8 |
| RelGNN, mean only | 14.3 ± 0.4 | 39.2 ± 0.3 | 49.2 ± 0.4 | 57.2 ± 0.3 | 55.4 ± 0.5 |
| RelGNN, max only | 13.4 ± 1.0 | 38.4 ± 1.1 | 48.5 ± 0.5 | 56.7 ± 0.4 | 53.8 ± 1.9 |
| RelGNN, 1 layer | 14.4 ± 0.3 | 38.3 ± 0.3 | 48.4 ± 0.4 | 56.3 ± 0.5 | 55.7 ± 0.7 |
| RelGNN, 2 layers | 13.8 ± 0.6 | 38.5 ± 0.9 | 48.4 ± 0.9 | 56.5 ± 0.8 | 54.4 ± 1.1 |
| RelGNN, 4 layers | 14.2 ± 0.5 | 38.7 ± 0.4 | 48.6 ± 0.7 | 56.6 ± 0.7 | 55.0 ± 0.7 |

Hit@10 over gold functions, by hop distance from the nearest clue node (count of gold functions in parentheses):

| Method | 0 (clue) (4338) | 1 (3374) | 2 (3631) | 3+ (3715) | unreached (7) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 28.2 | 4.9 | 2.2 | 0.8 | 0.0 |
| BM25 (rewritten queries) | 42.4 | 5.8 | 1.7 | 0.5 | 0.0 |
| Dense (GREPO embeddings) | 54.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| Clues first, then dense | 54.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| PageRank from clues | 24.1 | 2.5 | 0.0 | 0.0 | 0.0 |
| Dense + PageRank (RRF) | 52.5 | 0.9 | 0.0 | 0.0 | 0.0 |
| MLP on node features (no graph) | 61.7 | 2.7 | 0.7 | 0.2 | 0.0 |
| R-GCN (mean, structural edges) | 61.6 | 7.1 | 0.8 | 0.2 | 0.0 |
| RelGNN | 61.7 | 7.5 | 1.0 | 0.2 | 0.0 |
| RelGNN - hierarchy | 59.9 | 6.7 | 0.5 | 0.1 | 0.0 |
| RelGNN - calls | 62.0 | 8.1 | 0.8 | 0.2 | 0.0 |
| RelGNN - inherits | 61.8 | 7.9 | 0.9 | 0.1 | 0.0 |
| RelGNN - co-change | 62.5 | 6.7 | 0.7 | 0.1 | 0.0 |
| RelGNN, hierarchy only | 63.7 | 6.9 | 0.6 | 0.2 | 0.0 |
| RelGNN, calls only | 60.8 | 4.7 | 0.6 | 0.2 | 0.0 |
| RelGNN, co-change only | 62.1 | 4.7 | 0.7 | 0.2 | 0.0 |
| RelGNN - history features | 60.4 | 7.9 | 1.0 | 0.1 | 0.0 |
| RelGNN - clue flags | 58.8 | 7.7 | 0.9 | 0.2 | 0.0 |
| RelGNN + embeddings | 60.5 | 7.2 | 0.6 | 0.1 | 0.0 |
| RelGNN, mean only | 62.2 | 7.7 | 0.9 | 0.2 | 0.0 |
| RelGNN, max only | 61.2 | 7.4 | 1.0 | 0.2 | 0.0 |
| RelGNN, 1 layer | 62.1 | 6.5 | 0.4 | 0.2 | 0.0 |
| RelGNN, 2 layers | 61.0 | 7.9 | 0.9 | 0.1 | 0.0 |
| RelGNN, 4 layers | 60.8 | 7.9 | 0.9 | 0.1 | 0.0 |

Hit@10 by the number of functions the fix changed (number of test issues in parentheses):

| Method | 1 (213) | 2-3 (441) | 4-10 (476) | 11+ (268) |
| --- | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 39.0 | 32.0 | 20.9 | 9.1 |
| BM25 (rewritten queries) | 49.8 | 43.9 | 30.1 | 13.4 |
| Dense (GREPO embeddings) | 58.2 | 49.5 | 35.4 | 13.9 |
| Clues first, then dense | 58.2 | 49.5 | 35.3 | 13.9 |
| PageRank from clues | 26.8 | 22.0 | 15.0 | 8.1 |
| Dense + PageRank (RRF) | 54.9 | 50.8 | 35.7 | 13.2 |
| MLP on node features (no graph) | 66.6 | 59.2 | 40.8 | 16.8 |
| R-GCN (mean, structural edges) | 69.9 | 62.1 | 44.7 | 17.2 |
| RelGNN | 69.4 | 62.2 | 45.1 | 17.3 |
| RelGNN - hierarchy | 64.6 | 59.1 | 43.5 | 16.8 |
| RelGNN - calls | 69.6 | 61.9 | 45.9 | 17.6 |
| RelGNN - inherits | 69.1 | 62.1 | 44.9 | 17.5 |
| RelGNN - co-change | 69.4 | 62.2 | 45.0 | 17.3 |
| RelGNN, hierarchy only | 70.5 | 62.2 | 45.9 | 17.8 |
| RelGNN, calls only | 67.2 | 59.4 | 42.2 | 16.5 |
| RelGNN, co-change only | 65.7 | 60.5 | 43.4 | 17.2 |
| RelGNN - history features | 68.6 | 61.0 | 44.0 | 17.2 |
| RelGNN - clue flags | 67.7 | 59.3 | 43.0 | 16.6 |
| RelGNN + embeddings | 67.2 | 60.2 | 43.6 | 17.0 |
| RelGNN, mean only | 69.9 | 62.4 | 45.5 | 17.5 |
| RelGNN, max only | 69.6 | 61.6 | 44.5 | 17.4 |
| RelGNN, 1 layer | 70.0 | 61.1 | 44.5 | 17.1 |
| RelGNN, 2 layers | 68.5 | 61.4 | 45.1 | 17.2 |
| RelGNN, 4 layers | 69.5 | 62.0 | 44.8 | 17.0 |

Hit@10 by test repository (number of test issues in parentheses):

| Method | geopandas (578) | streamlink (820) |
| --- | ---: | ---: |
| BM25 (issue text) | 21.8 | 27.1 |
| BM25 (rewritten queries) | 27.5 | 39.0 |
| Dense (GREPO embeddings) | 29.3 | 46.2 |
| Clues first, then dense | 29.4 | 46.1 |
| PageRank from clues | 13.5 | 20.6 |
| Dense + PageRank (RRF) | 26.3 | 48.0 |
| MLP on node features (no graph) | 34.5 | 54.0 |
| R-GCN (mean, structural edges) | 35.6 | 58.0 |
| RelGNN | 35.4 | 58.4 |
| RelGNN - hierarchy | 33.7 | 55.6 |
| RelGNN - calls | 35.5 | 58.7 |
| RelGNN - inherits | 35.2 | 58.3 |
| RelGNN - co-change | 35.2 | 58.4 |
| RelGNN, hierarchy only | 35.5 | 59.2 |
| RelGNN, calls only | 34.8 | 54.8 |
| RelGNN, co-change only | 34.3 | 56.3 |
| RelGNN - history features | 35.2 | 57.0 |
| RelGNN - clue flags | 34.5 | 55.5 |
| RelGNN + embeddings | 34.8 | 56.2 |
| RelGNN, mean only | 35.7 | 58.6 |
| RelGNN, max only | 35.0 | 58.0 |
| RelGNN, 1 layer | 35.8 | 57.2 |
| RelGNN, 2 layers | 34.9 | 58.0 |
| RelGNN, 4 layers | 34.9 | 58.3 |

All metrics on geopandas (578 issues):

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 7.6 | 16.2 | 21.8 | 28.3 | 33.4 |
| BM25 (rewritten queries) | 10.1 | 20.8 | 27.5 | 34.0 | 40.2 |
| Dense (GREPO embeddings) | 8.9 | 21.5 | 29.3 | 37.7 | 41.7 |
| Clues first, then dense | 8.9 | 21.5 | 29.4 | 38.2 | 41.9 |
| PageRank from clues | 2.0 | 6.7 | 13.5 | 23.5 | 18.6 |
| Dense + PageRank (RRF) | 5.5 | 17.2 | 26.3 | 38.3 | 31.3 |
| MLP on node features (no graph) | 12.6 | 26.6 | 34.5 | 42.9 | 50.5 |
| R-GCN (mean, structural edges) | 12.8 | 27.6 | 35.6 | 44.9 | 50.0 |
| RelGNN | 13.1 | 27.8 | 35.4 | 44.9 | 49.9 |
| RelGNN - hierarchy | 12.8 | 26.0 | 33.7 | 43.6 | 49.2 |
| RelGNN - calls | 13.2 | 27.6 | 35.5 | 44.8 | 50.2 |
| RelGNN - inherits | 13.4 | 27.6 | 35.2 | 44.6 | 50.5 |
| RelGNN - co-change | 12.9 | 27.4 | 35.2 | 44.7 | 49.5 |
| RelGNN, hierarchy only | 13.2 | 27.3 | 35.5 | 44.7 | 50.4 |
| RelGNN, calls only | 13.2 | 26.8 | 34.8 | 43.5 | 50.2 |
| RelGNN, co-change only | 12.5 | 26.2 | 34.3 | 44.0 | 49.6 |
| RelGNN - history features | 13.1 | 27.9 | 35.2 | 44.7 | 49.8 |
| RelGNN - clue flags | 13.0 | 26.8 | 34.5 | 44.1 | 49.7 |
| RelGNN + embeddings | 12.7 | 27.2 | 34.8 | 44.6 | 49.5 |
| RelGNN, mean only | 13.0 | 27.8 | 35.7 | 45.2 | 49.9 |
| RelGNN, max only | 12.5 | 27.1 | 35.0 | 44.6 | 49.0 |
| RelGNN, 1 layer | 13.4 | 27.9 | 35.8 | 45.1 | 51.3 |
| RelGNN, 2 layers | 12.8 | 27.5 | 34.9 | 44.2 | 49.2 |
| RelGNN, 4 layers | 13.1 | 27.0 | 34.9 | 44.2 | 49.6 |

All metrics on streamlink (820 issues):

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 6.2 | 19.8 | 27.1 | 33.8 | 30.5 |
| BM25 (rewritten queries) | 10.1 | 30.9 | 39.0 | 47.3 | 46.2 |
| Dense (GREPO embeddings) | 11.5 | 36.6 | 46.2 | 54.5 | 50.5 |
| Clues first, then dense | 11.5 | 36.6 | 46.1 | 56.5 | 50.6 |
| PageRank from clues | 3.1 | 11.3 | 20.6 | 39.2 | 26.4 |
| Dense + PageRank (RRF) | 11.0 | 35.5 | 48.0 | 57.3 | 48.7 |
| MLP on node features (no graph) | 15.8 | 43.9 | 54.0 | 60.7 | 59.4 |
| R-GCN (mean, structural edges) | 14.5 | 46.4 | 58.0 | 65.1 | 58.6 |
| RelGNN | 15.0 | 46.8 | 58.4 | 65.4 | 58.6 |
| RelGNN - hierarchy | 15.7 | 44.4 | 55.6 | 62.5 | 58.8 |
| RelGNN - calls | 16.6 | 47.8 | 58.7 | 65.9 | 60.4 |
| RelGNN - inherits | 14.8 | 46.9 | 58.3 | 65.4 | 58.6 |
| RelGNN - co-change | 14.3 | 46.3 | 58.4 | 65.2 | 58.4 |
| RelGNN, hierarchy only | 15.4 | 47.5 | 59.2 | 66.1 | 60.1 |
| RelGNN, calls only | 15.8 | 44.0 | 54.8 | 61.9 | 59.2 |
| RelGNN, co-change only | 16.4 | 45.6 | 56.3 | 63.1 | 59.8 |
| RelGNN - history features | 15.8 | 45.9 | 57.0 | 64.6 | 59.7 |
| RelGNN - clue flags | 13.6 | 43.1 | 55.5 | 63.1 | 55.3 |
| RelGNN + embeddings | 13.8 | 45.4 | 56.2 | 64.0 | 57.5 |
| RelGNN, mean only | 15.2 | 47.1 | 58.6 | 65.6 | 59.4 |
| RelGNN, max only | 14.0 | 46.4 | 58.0 | 65.3 | 57.1 |
| RelGNN, 1 layer | 15.1 | 45.7 | 57.2 | 64.2 | 58.8 |
| RelGNN, 2 layers | 14.5 | 46.2 | 58.0 | 65.3 | 58.1 |
| RelGNN, 4 layers | 15.0 | 46.9 | 58.3 | 65.2 | 58.9 |
