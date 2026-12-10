# Results: scale5, held-out repositories

Training repositories: 5; held-out: ['geopandas', 'streamlink']; issues by split: {'train': 176, 'val': 116, 'test': 311, 'heldout': 1398, 'heldout_test': 280}. On average 2054 alive nodes, 1608 candidates, 64 clue nodes and 10.4 changed functions per issue. Trained models: mean ± std over 5 seeds.

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 6.8 | 18.3 | 24.9 | 31.5 | 31.7 |
| BM25 (rewritten queries) | 10.1 | 26.7 | 34.2 | 41.8 | 43.7 |
| Dense (GREPO embeddings) | 10.4 | 30.3 | 39.2 | 47.5 | 46.9 |
| Clues first, then dense | 10.4 | 30.3 | 39.2 | 48.9 | 47.0 |
| PageRank from clues | 2.6 | 9.4 | 17.7 | 32.7 | 23.2 |
| Dense + PageRank (RRF) | 8.7 | 27.9 | 39.1 | 49.4 | 41.5 |
| MLP on node features (no graph) | 13.0 ± 0.7 | 35.3 ± 0.5 | 45.1 ± 0.6 | 52.8 ± 0.5 | 52.8 ± 1.2 |
| RelGNN | 12.7 ± 0.6 | 37.3 ± 0.3 | 48.1 ± 0.4 | 56.2 ± 0.4 | 52.6 ± 0.7 |

Hit@10 over gold functions, by hop distance from the nearest clue node (count of gold functions in parentheses):

| Method | 0 (clue) (4338) | 1 (3374) | 2 (3631) | 3+ (3715) | unreached (7) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 28.2 | 4.9 | 2.2 | 0.8 | 0.0 |
| BM25 (rewritten queries) | 42.4 | 5.8 | 1.7 | 0.5 | 0.0 |
| Dense (GREPO embeddings) | 54.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| Clues first, then dense | 54.1 | 0.0 | 0.0 | 0.0 | 0.0 |
| PageRank from clues | 24.1 | 2.5 | 0.0 | 0.0 | 0.0 |
| Dense + PageRank (RRF) | 52.5 | 0.9 | 0.0 | 0.0 | 0.0 |
| MLP on node features (no graph) | 60.7 | 2.3 | 0.5 | 0.2 | 0.0 |
| RelGNN | 62.4 | 6.2 | 0.3 | 0.1 | 0.0 |

Hit@10 by the number of functions the fix changed (number of test issues in parentheses):

| Method | 1 (213) | 2-3 (441) | 4-10 (476) | 11+ (268) |
| --- | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 39.0 | 32.0 | 20.9 | 9.1 |
| BM25 (rewritten queries) | 49.8 | 43.9 | 30.1 | 13.4 |
| Dense (GREPO embeddings) | 58.2 | 49.5 | 35.4 | 13.9 |
| Clues first, then dense | 58.2 | 49.5 | 35.3 | 13.9 |
| PageRank from clues | 26.8 | 22.0 | 15.0 | 8.1 |
| Dense + PageRank (RRF) | 54.9 | 50.8 | 35.7 | 13.2 |
| MLP on node features (no graph) | 64.4 | 58.1 | 40.4 | 16.5 |
| RelGNN | 67.3 | 61.1 | 45.0 | 16.9 |

Hit@10 by test repository (number of test issues in parentheses):

| Method | geopandas (578) | streamlink (820) |
| --- | ---: | ---: |
| BM25 (issue text) | 21.8 | 27.1 |
| BM25 (rewritten queries) | 27.5 | 39.0 |
| Dense (GREPO embeddings) | 29.3 | 46.2 |
| Clues first, then dense | 29.4 | 46.1 |
| PageRank from clues | 13.5 | 20.6 |
| Dense + PageRank (RRF) | 26.3 | 48.0 |
| MLP on node features (no graph) | 33.8 | 53.0 |
| RelGNN | 34.7 | 57.5 |

All metrics on geopandas (578 issues):

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 7.6 | 16.2 | 21.8 | 28.3 | 33.4 |
| BM25 (rewritten queries) | 10.1 | 20.8 | 27.5 | 34.0 | 40.2 |
| Dense (GREPO embeddings) | 8.9 | 21.5 | 29.3 | 37.7 | 41.7 |
| Clues first, then dense | 8.9 | 21.5 | 29.4 | 38.2 | 41.9 |
| PageRank from clues | 2.0 | 6.7 | 13.5 | 23.5 | 18.6 |
| Dense + PageRank (RRF) | 5.5 | 17.2 | 26.3 | 38.3 | 31.3 |
| MLP on node features (no graph) | 12.7 | 26.0 | 33.8 | 42.2 | 49.3 |
| RelGNN | 11.3 | 25.7 | 34.7 | 44.1 | 46.9 |

All metrics on streamlink (820 issues):

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| BM25 (issue text) | 6.2 | 19.8 | 27.1 | 33.8 | 30.5 |
| BM25 (rewritten queries) | 10.1 | 30.9 | 39.0 | 47.3 | 46.2 |
| Dense (GREPO embeddings) | 11.5 | 36.6 | 46.2 | 54.5 | 50.5 |
| Clues first, then dense | 11.5 | 36.6 | 46.1 | 56.5 | 50.6 |
| PageRank from clues | 3.1 | 11.3 | 20.6 | 39.2 | 26.4 |
| Dense + PageRank (RRF) | 11.0 | 35.5 | 48.0 | 57.3 | 48.7 |
| MLP on node features (no graph) | 13.2 | 41.9 | 53.0 | 60.2 | 55.3 |
| RelGNN | 13.7 | 45.4 | 57.5 | 64.7 | 56.7 |
