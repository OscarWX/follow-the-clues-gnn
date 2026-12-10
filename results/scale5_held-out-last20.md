# Results: scale5, held-out repositories, last 20% of issues

Training repositories: 5; held-out: ['geopandas', 'streamlink']; issues by split: {'train': 176, 'val': 116, 'test': 311, 'heldout': 1398, 'heldout_test': 280}. On average 2054 alive nodes, 1608 candidates, 64 clue nodes and 10.4 changed functions per issue. Trained models: mean ± std over 5 seeds.

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 5.5 | 13.9 | 18.8 | 24.7 | 25.4 |
| BM25 (rewritten queries) | 9.5 | 27.9 | 33.8 | 39.6 | 41.4 |
| Dense (GREPO embeddings) | 10.1 | 27.7 | 36.0 | 43.6 | 42.3 |
| Clues first, then dense | 10.1 | 27.7 | 35.9 | 44.0 | 42.3 |
| PageRank from clues | 1.6 | 6.0 | 15.8 | 30.9 | 15.7 |
| Dense + PageRank (RRF) | 7.2 | 25.6 | 36.4 | 45.5 | 35.3 |
| MLP on node features (no graph) | 12.8 ± 0.9 | 33.5 ± 0.9 | 41.3 ± 0.3 | 47.8 ± 0.3 | 50.0 ± 1.0 |
| RelGNN | 12.3 ± 0.9 | 36.9 ± 0.5 | 45.8 ± 0.7 | 52.7 ± 0.5 | 51.1 ± 1.1 |

Hit@10 over gold functions, by hop distance from the nearest clue node (count of gold functions in parentheses):

| Method | 0 (clue) (726) | 1 (614) | 2 (1007) | 3+ (600) | unreached (1) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 22.9 | 4.6 | 0.5 | 0.7 | 0.0 |
| BM25 (rewritten queries) | 44.6 | 7.5 | 0.4 | 0.5 | 0.0 |
| Dense (GREPO embeddings) | 55.2 | 0.2 | 0.0 | 0.0 | 0.0 |
| Clues first, then dense | 55.2 | 0.0 | 0.0 | 0.0 | 0.0 |
| PageRank from clues | 23.1 | 1.6 | 0.0 | 0.0 | 0.0 |
| Dense + PageRank (RRF) | 54.1 | 0.5 | 0.0 | 0.0 | 0.0 |
| MLP on node features (no graph) | 61.7 | 2.4 | 0.1 | 0.1 | 0.0 |
| RelGNN | 63.3 | 7.8 | 0.0 | 0.0 | 0.0 |

Hit@10 by the number of functions the fix changed (number of test issues in parentheses):

| Method | 1 (33) | 2-3 (112) | 4-10 (87) | 11+ (48) |
| --- | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 36.4 | 22.6 | 14.8 | 4.8 |
| BM25 (rewritten queries) | 51.5 | 43.2 | 28.2 | 9.7 |
| Dense (GREPO embeddings) | 36.4 | 49.7 | 33.5 | 8.6 |
| Clues first, then dense | 36.4 | 49.7 | 33.2 | 8.6 |
| PageRank from clues | 21.2 | 22.3 | 11.0 | 5.5 |
| Dense + PageRank (RRF) | 36.4 | 51.6 | 32.3 | 8.2 |
| MLP on node features (no graph) | 46.7 | 56.3 | 36.8 | 10.5 |
| RelGNN | 58.2 | 60.4 | 41.7 | 11.0 |

Hit@10 by test repository (number of test issues in parentheses):

| Method | geopandas (116) | streamlink (164) |
| --- | ---: | ---: |
| BM25 (issue text) | 16.1 | 20.6 |
| BM25 (rewritten queries) | 21.1 | 42.8 |
| Dense (GREPO embeddings) | 21.5 | 46.3 |
| Clues first, then dense | 21.5 | 46.1 |
| PageRank from clues | 7.6 | 21.6 |
| Dense + PageRank (RRF) | 20.6 | 47.5 |
| MLP on node features (no graph) | 24.9 | 52.8 |
| RelGNN | 27.6 | 58.8 |

All metrics on geopandas (116 issues):

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 6.0 | 13.3 | 16.1 | 20.5 | 26.0 |
| BM25 (rewritten queries) | 7.3 | 17.4 | 21.1 | 27.0 | 30.5 |
| Dense (GREPO embeddings) | 6.2 | 15.1 | 21.5 | 27.4 | 30.8 |
| Clues first, then dense | 6.2 | 15.1 | 21.5 | 27.4 | 30.7 |
| PageRank from clues | 1.6 | 4.0 | 7.6 | 15.6 | 10.9 |
| Dense + PageRank (RRF) | 3.6 | 12.1 | 20.6 | 29.4 | 22.2 |
| MLP on node features (no graph) | 8.3 | 18.9 | 24.9 | 32.2 | 36.6 |
| RelGNN | 7.1 | 19.4 | 27.6 | 36.0 | 36.3 |

All metrics on streamlink (164 issues):

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 5.1 | 14.4 | 20.6 | 27.7 | 24.9 |
| BM25 (rewritten queries) | 11.1 | 35.4 | 42.8 | 48.5 | 49.1 |
| Dense (GREPO embeddings) | 12.8 | 36.7 | 46.3 | 55.1 | 50.4 |
| Clues first, then dense | 12.8 | 36.7 | 46.1 | 55.8 | 50.5 |
| PageRank from clues | 1.6 | 7.4 | 21.6 | 41.8 | 19.1 |
| Dense + PageRank (RRF) | 9.8 | 35.2 | 47.5 | 56.9 | 44.5 |
| MLP on node features (no graph) | 15.9 | 43.9 | 52.8 | 58.9 | 59.5 |
| RelGNN | 16.1 | 49.3 | 58.8 | 64.5 | 61.5 |
