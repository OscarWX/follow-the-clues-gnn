# Results: final, held-out repositories, last 20% of issues

Training repositories: 15; held-out: ['geopandas', 'streamlink']; issues by split: {'train': 1103, 'val': 116, 'test': 311, 'heldout': 1398, 'heldout_test': 280}. On average 2054 alive nodes, 1608 candidates, 64 clue nodes and 10.4 changed functions per issue. Trained models: mean ± std over 5 seeds.

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 5.5 | 13.9 | 18.8 | 24.7 | 25.4 |
| BM25 (rewritten queries) | 9.5 | 27.9 | 33.8 | 39.6 | 41.4 |
| Dense (GREPO embeddings) | 10.1 | 27.7 | 36.0 | 43.6 | 42.3 |
| Clues first, then dense | 10.1 | 27.7 | 35.9 | 44.0 | 42.3 |
| PageRank from clues | 1.6 | 6.0 | 15.8 | 30.9 | 15.7 |
| Dense + PageRank (RRF) | 7.2 | 25.6 | 36.4 | 45.5 | 35.3 |
| MLP on node features (no graph) | 13.2 ± 0.7 | 34.8 ± 0.5 | 41.9 ± 0.6 | 48.6 ± 0.6 | 51.5 ± 0.7 |
| R-GCN (mean, structural edges) | 12.7 ± 1.0 | 38.3 ± 0.9 | 46.1 ± 0.3 | 52.8 ± 0.5 | 52.5 ± 1.3 |
| RelGNN | 13.4 ± 0.2 | 38.7 ± 0.5 | 46.3 ± 0.1 | 53.0 ± 0.3 | 52.3 ± 0.6 |
| RelGNN - hierarchy | 13.9 ± 0.7 | 35.3 ± 1.2 | 43.5 ± 1.6 | 51.5 ± 1.2 | 52.2 ± 1.4 |
| RelGNN - calls | 14.1 ± 0.8 | 39.2 ± 0.8 | 46.9 ± 1.0 | 53.3 ± 1.0 | 54.1 ± 1.5 |
| RelGNN - inherits | 13.0 ± 0.4 | 38.2 ± 1.2 | 46.1 ± 1.0 | 52.9 ± 0.8 | 52.2 ± 1.1 |
| RelGNN - co-change | 12.1 ± 1.1 | 37.9 ± 0.8 | 45.9 ± 0.6 | 52.7 ± 0.3 | 50.7 ± 2.2 |
| RelGNN, hierarchy only | 13.2 ± 0.5 | 37.3 ± 0.9 | 45.9 ± 0.9 | 52.6 ± 0.5 | 52.2 ± 1.0 |
| RelGNN, calls only | 13.4 ± 0.5 | 35.1 ± 1.1 | 43.5 ± 1.2 | 50.9 ± 1.2 | 51.9 ± 0.6 |
| RelGNN, co-change only | 14.0 ± 0.5 | 35.5 ± 0.7 | 44.6 ± 0.5 | 52.0 ± 0.7 | 52.3 ± 0.5 |
| RelGNN - history features | 14.3 ± 0.6 | 38.2 ± 1.1 | 45.7 ± 0.5 | 52.5 ± 0.6 | 53.4 ± 0.4 |
| RelGNN - clue flags | 12.8 ± 0.7 | 36.6 ± 1.2 | 44.9 ± 1.0 | 51.6 ± 0.5 | 50.3 ± 1.7 |
| RelGNN + embeddings | 12.8 ± 0.9 | 37.6 ± 2.0 | 44.7 ± 1.7 | 52.1 ± 1.7 | 51.4 ± 1.8 |
| RelGNN, mean only | 13.7 ± 0.9 | 38.9 ± 0.5 | 46.5 ± 0.2 | 53.1 ± 0.1 | 53.1 ± 0.6 |
| RelGNN, max only | 12.5 ± 1.4 | 37.8 ± 1.3 | 45.4 ± 1.0 | 52.4 ± 1.0 | 50.8 ± 3.1 |
| RelGNN, 1 layer | 13.8 ± 0.9 | 38.1 ± 0.6 | 45.8 ± 1.0 | 52.5 ± 0.5 | 53.3 ± 1.2 |
| RelGNN, 2 layers | 12.8 ± 1.1 | 38.5 ± 0.6 | 45.6 ± 0.9 | 52.6 ± 1.2 | 51.7 ± 1.6 |
| RelGNN, 4 layers | 13.6 ± 0.7 | 38.6 ± 0.4 | 45.8 ± 1.0 | 52.7 ± 0.8 | 52.8 ± 0.7 |

Hit@10 over gold functions, by hop distance from the nearest clue node (count of gold functions in parentheses):

| Method | 0 (clue) (726) | 1 (614) | 2 (1007) | 3+ (600) | unreached (1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 22.9 | 4.6 | 0.5 | 0.7 | 0.0 |
| BM25 (rewritten queries) | 44.6 | 7.5 | 0.4 | 0.5 | 0.0 |
| Dense (GREPO embeddings) | 55.2 | 0.2 | 0.0 | 0.0 | 0.0 |
| Clues first, then dense | 55.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| PageRank from clues | 23.1 | 1.6 | 0.0 | 0.0 | 0.0 |
| Dense + PageRank (RRF) | 54.1 | 0.5 | 0.0 | 0.0 | 0.0 |
| MLP on node features (no graph) | 61.2 | 3.3 | 0.2 | 0.1 | 0.0 |
| R-GCN (mean, structural edges) | 61.6 | 7.6 | 0.3 | 0.1 | 0.0 |
| RelGNN | 61.5 | 8.8 | 0.2 | 0.2 | 0.0 |
| RelGNN - hierarchy | 61.1 | 7.3 | 0.0 | 0.3 | 0.0 |
| RelGNN - calls | 62.2 | 9.5 | 0.4 | 0.3 | 0.0 |
| RelGNN - inherits | 61.4 | 8.6 | 0.2 | 0.2 | 0.0 |
| RelGNN - co-change | 62.5 | 7.7 | 0.1 | 0.0 | 0.0 |
| RelGNN, hierarchy only | 62.1 | 8.1 | 0.1 | 0.3 | 0.0 |
| RelGNN, calls only | 61.1 | 5.5 | 0.2 | 0.2 | 0.0 |
| RelGNN, co-change only | 62.9 | 5.6 | 0.1 | 0.3 | 0.0 |
| RelGNN - history features | 60.6 | 8.7 | 0.0 | 0.0 | 0.0 |
| RelGNN - clue flags | 59.4 | 8.9 | 0.2 | 0.2 | 0.0 |
| RelGNN + embeddings | 60.8 | 7.8 | 0.2 | 0.0 | 0.0 |
| RelGNN, mean only | 62.3 | 8.4 | 0.2 | 0.2 | 0.0 |
| RelGNN, max only | 60.9 | 7.7 | 0.3 | 0.3 | 0.0 |
| RelGNN, 1 layer | 61.7 | 7.7 | 0.1 | 0.2 | 0.0 |
| RelGNN, 2 layers | 61.3 | 8.8 | 0.1 | 0.1 | 0.0 |
| RelGNN, 4 layers | 60.9 | 8.9 | 0.2 | 0.1 | 0.0 |

Hit@10 by the number of functions the fix changed (number of test issues in parentheses):

| Method | 1 (33) | 2-3 (112) | 4-10 (87) | 11+ (48) |
| --- | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 36.4 | 22.6 | 14.8 | 4.8 |
| BM25 (rewritten queries) | 51.5 | 43.2 | 28.2 | 9.7 |
| Dense (GREPO embeddings) | 36.4 | 49.7 | 33.5 | 8.6 |
| Clues first, then dense | 36.4 | 49.7 | 33.2 | 8.6 |
| PageRank from clues | 21.2 | 22.3 | 11.0 | 5.5 |
| Dense + PageRank (RRF) | 36.4 | 51.6 | 32.3 | 8.2 |
| MLP on node features (no graph) | 52.7 | 56.7 | 36.0 | 10.7 |
| R-GCN (mean, structural edges) | 61.2 | 61.6 | 40.1 | 10.5 |
| RelGNN | 60.6 | 61.6 | 40.9 | 10.6 |
| RelGNN - hierarchy | 51.5 | 57.1 | 40.7 | 11.0 |
| RelGNN - calls | 62.4 | 61.8 | 41.2 | 11.8 |
| RelGNN - inherits | 60.6 | 61.4 | 40.5 | 10.7 |
| RelGNN - co-change | 60.0 | 61.0 | 40.3 | 11.0 |
| RelGNN, hierarchy only | 60.0 | 60.9 | 40.6 | 11.2 |
| RelGNN, calls only | 58.2 | 57.5 | 38.0 | 10.6 |
| RelGNN, co-change only | 53.3 | 59.7 | 40.3 | 11.1 |
| RelGNN - history features | 61.2 | 60.3 | 40.6 | 10.1 |
| RelGNN - clue flags | 61.2 | 59.8 | 38.8 | 10.3 |
| RelGNN + embeddings | 58.8 | 59.7 | 38.8 | 10.7 |
| RelGNN, mean only | 60.6 | 61.9 | 41.1 | 10.8 |
| RelGNN, max only | 58.8 | 60.9 | 39.5 | 10.6 |
| RelGNN, 1 layer | 60.6 | 61.2 | 39.9 | 10.5 |
| RelGNN, 2 layers | 58.8 | 60.5 | 40.8 | 10.6 |
| RelGNN, 4 layers | 60.0 | 60.8 | 40.7 | 10.6 |

Hit@10 by test repository (number of test issues in parentheses):

| Method | geopandas (116) | streamlink (164) |
| --- | ---: | ---: |
| BM25 (issue text) | 16.1 | 20.6 |
| BM25 (rewritten queries) | 21.1 | 42.8 |
| Dense (GREPO embeddings) | 21.5 | 46.3 |
| Clues first, then dense | 21.5 | 46.1 |
| PageRank from clues | 7.6 | 21.6 |
| Dense + PageRank (RRF) | 20.6 | 47.5 |
| MLP on node features (no graph) | 26.3 | 53.0 |
| R-GCN (mean, structural edges) | 28.8 | 58.4 |
| RelGNN | 28.2 | 59.2 |
| RelGNN - hierarchy | 26.2 | 55.7 |
| RelGNN - calls | 29.5 | 59.2 |
| RelGNN - inherits | 28.4 | 58.6 |
| RelGNN - co-change | 27.5 | 58.9 |
| RelGNN, hierarchy only | 27.8 | 58.8 |
| RelGNN, calls only | 28.2 | 54.3 |
| RelGNN, co-change only | 28.3 | 56.1 |
| RelGNN - history features | 29.0 | 57.5 |
| RelGNN - clue flags | 28.4 | 56.7 |
| RelGNN + embeddings | 28.0 | 56.5 |
| RelGNN, mean only | 29.2 | 58.8 |
| RelGNN, max only | 27.5 | 58.0 |
| RelGNN, 1 layer | 29.1 | 57.7 |
| RelGNN, 2 layers | 27.3 | 58.6 |
| RelGNN, 4 layers | 28.2 | 58.3 |

All metrics on geopandas (116 issues):

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 6.0 | 13.3 | 16.1 | 20.5 | 26.0 |
| BM25 (rewritten queries) | 7.3 | 17.4 | 21.1 | 27.0 | 30.5 |
| Dense (GREPO embeddings) | 6.2 | 15.1 | 21.5 | 27.4 | 30.8 |
| Clues first, then dense | 6.2 | 15.1 | 21.5 | 27.4 | 30.7 |
| PageRank from clues | 1.6 | 4.0 | 7.6 | 15.6 | 10.9 |
| Dense + PageRank (RRF) | 3.6 | 12.1 | 20.6 | 29.4 | 22.2 |
| MLP on node features (no graph) | 8.6 | 20.1 | 26.3 | 33.1 | 37.8 |
| R-GCN (mean, structural edges) | 8.2 | 22.8 | 28.8 | 36.7 | 40.4 |
| RelGNN | 8.5 | 22.5 | 28.2 | 36.3 | 39.4 |
| RelGNN - hierarchy | 9.1 | 20.1 | 26.2 | 35.8 | 38.9 |
| RelGNN - calls | 8.9 | 22.5 | 29.5 | 36.4 | 40.4 |
| RelGNN - inherits | 8.4 | 22.5 | 28.4 | 36.4 | 40.4 |
| RelGNN - co-change | 8.1 | 21.4 | 27.5 | 35.7 | 38.3 |
| RelGNN, hierarchy only | 8.5 | 19.5 | 27.8 | 34.6 | 38.6 |
| RelGNN, calls only | 8.5 | 20.8 | 28.2 | 36.1 | 38.9 |
| RelGNN, co-change only | 8.5 | 19.6 | 28.3 | 35.9 | 38.1 |
| RelGNN - history features | 9.7 | 23.0 | 29.0 | 37.1 | 40.3 |
| RelGNN - clue flags | 9.3 | 22.5 | 28.4 | 36.2 | 40.1 |
| RelGNN + embeddings | 8.1 | 22.5 | 28.0 | 37.2 | 38.7 |
| RelGNN, mean only | 8.9 | 22.6 | 29.2 | 36.5 | 40.4 |
| RelGNN, max only | 8.0 | 21.5 | 27.5 | 35.7 | 38.4 |
| RelGNN, 1 layer | 8.7 | 22.5 | 29.1 | 36.3 | 40.6 |
| RelGNN, 2 layers | 7.9 | 22.1 | 27.3 | 35.4 | 38.5 |
| RelGNN, 4 layers | 8.9 | 22.3 | 28.2 | 36.2 | 39.9 |

All metrics on streamlink (164 issues):

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 5.1 | 14.4 | 20.6 | 27.7 | 24.9 |
| BM25 (rewritten queries) | 11.1 | 35.4 | 42.8 | 48.5 | 49.1 |
| Dense (GREPO embeddings) | 12.8 | 36.7 | 46.3 | 55.1 | 50.4 |
| Clues first, then dense | 12.8 | 36.7 | 46.1 | 55.8 | 50.5 |
| PageRank from clues | 1.6 | 7.4 | 21.6 | 41.8 | 19.1 |
| Dense + PageRank (RRF) | 9.8 | 35.2 | 47.5 | 56.9 | 44.5 |
| MLP on node features (no graph) | 16.4 | 45.2 | 53.0 | 59.5 | 61.2 |
| R-GCN (mean, structural edges) | 15.9 | 49.2 | 58.4 | 64.2 | 61.0 |
| RelGNN | 16.8 | 50.1 | 59.2 | 64.8 | 61.3 |
| RelGNN - hierarchy | 17.4 | 46.1 | 55.7 | 62.6 | 61.6 |
| RelGNN - calls | 17.8 | 51.1 | 59.2 | 65.2 | 63.8 |
| RelGNN - inherits | 16.3 | 49.3 | 58.6 | 64.7 | 60.6 |
| RelGNN - co-change | 14.9 | 49.5 | 58.9 | 64.7 | 59.5 |
| RelGNN, hierarchy only | 16.5 | 49.9 | 58.8 | 65.3 | 61.8 |
| RelGNN, calls only | 16.9 | 45.2 | 54.3 | 61.3 | 61.1 |
| RelGNN, co-change only | 17.8 | 46.7 | 56.1 | 63.4 | 62.4 |
| RelGNN - history features | 17.6 | 48.9 | 57.5 | 63.4 | 62.7 |
| RelGNN - clue flags | 15.2 | 46.5 | 56.7 | 62.5 | 57.6 |
| RelGNN + embeddings | 16.2 | 48.3 | 56.5 | 62.7 | 60.4 |
| RelGNN, mean only | 17.1 | 50.4 | 58.8 | 64.8 | 62.2 |
| RelGNN, max only | 15.6 | 49.3 | 58.0 | 64.2 | 59.5 |
| RelGNN, 1 layer | 17.3 | 49.0 | 57.7 | 64.0 | 62.3 |
| RelGNN, 2 layers | 16.2 | 50.1 | 58.6 | 64.7 | 61.1 |
| RelGNN, 4 layers | 17.0 | 50.0 | 58.3 | 64.3 | 61.9 |
