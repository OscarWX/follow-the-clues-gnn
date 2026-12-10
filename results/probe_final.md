# Signal probe: final

Issues: train 1103, val 116, test 311, heldout 1398. Hop columns are Hit@10 over changed functions at that hop distance from the nearest clue node.

## 1. Label homophily per relation

If u is changed by the fix and v is related to u, how often is v changed too? Lift = that probability divided by the base rate (share of all candidates that are changed).

**within-repo test** (base rate 0.72%)

| Relation u ~ v | P(v changed given u changed) | Lift | Pairs |
| --- | ---: | ---: | ---: |
| calls / called by | 21.5% | 30.0x | 5604 |
| inherits / inherited by | 34.2% | 47.7x | 345 |
| same parent (siblings) | 25.0% | 34.9x | 28416 |
| same file | 25.1% | 35.1x | 63621 |
| co-changed before (top 10 partners) | 25.5% | 35.5x | 20325 |

**held-out repositories** (base rate 0.47%)

| Relation u ~ v | P(v changed given u changed) | Lift | Pairs |
| --- | ---: | ---: | ---: |
| calls / called by | 27.2% | 57.5x | 39429 |
| inherits / inherited by | 24.9% | 52.5x | 1591 |
| same parent (siblings) | 34.2% | 72.2x | 248287 |
| same file | 43.2% | 91.3x | 687480 |
| co-changed before (top 10 partners) | 34.7% | 73.2x | 85621 |

## 2. Untrained rankers, one signal each

**within-repo test**

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR | hop 0 (clue) | hop 1 | hop 2 | hop 3+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 6.7 | 19.4 | 29.5 | 39.8 | 37.0 | 45.3 | 0.7 | 0.2 | 0.3 |
| Dense + 0.5 x best dense score in the same file | 6.7 | 21.6 | 30.7 | 41.7 | 37.5 | 46.5 | 1.5 | 0.7 | 0.3 |
| Dense + 1.0 x best dense score in the same file | 6.7 | 22.0 | 31.4 | 41.9 | 37.4 | 46.3 | 2.2 | 0.8 | 0.3 |
| Churn (times changed before) | 0.6 | 2.0 | 3.3 | 8.1 | 8.7 | 3.4 | 3.3 | 1.3 | 1.1 |
| Recency (1 / commits since last change) | 0.4 | 2.2 | 4.9 | 7.4 | 7.1 | 4.9 | 2.6 | 3.2 | 1.8 |
| Co-change with the dense top 10 | 1.3 | 7.8 | 14.9 | 21.9 | 18.4 | 22.0 | 9.4 | 3.0 | 0.2 |
| Dense + co-change with the dense top 10 | 2.7 | 11.8 | 20.6 | 30.0 | 23.7 | 29.9 | 7.7 | 2.5 | 0.2 |
| Issue memory (train issues) | 1.9 | 5.4 | 9.2 | 13.8 | 13.9 | 9.1 | 6.5 | 4.6 | 1.4 |
| Issue memory (online) | 2.8 | 6.8 | 11.6 | 16.7 | 17.1 | 11.6 | 7.7 | 4.2 | 1.7 |

**held-out repositories**

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR | hop 0 (clue) | hop 1 | hop 2 | hop 3+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 10.4 | 30.3 | 39.2 | 47.5 | 46.9 | 54.0 | 0.1 | 0.0 | 0.0 |
| Dense + 0.5 x best dense score in the same file | 10.4 | 31.8 | 41.1 | 50.1 | 46.9 | 56.6 | 0.9 | 0.1 | 0.0 |
| Dense + 1.0 x best dense score in the same file | 10.4 | 31.7 | 41.3 | 50.5 | 46.7 | 56.6 | 1.8 | 0.3 | 0.0 |
| Churn (times changed before) | 0.5 | 2.5 | 3.6 | 6.1 | 7.5 | 3.9 | 1.9 | 0.8 | 0.7 |
| Recency (1 / commits since last change) | 0.1 | 0.6 | 1.2 | 2.3 | 2.7 | 1.5 | 0.7 | 0.4 | 0.5 |
| Co-change with the dense top 10 | 3.9 | 17.4 | 26.3 | 35.2 | 26.7 | 32.3 | 7.9 | 1.9 | 0.3 |
| Dense + co-change with the dense top 10 | 6.6 | 25.0 | 36.0 | 47.2 | 36.0 | 45.3 | 6.6 | 1.3 | 0.2 |
| Issue memory (train issues) | 3.9 | 11.0 | 13.8 | 17.2 | 20.1 | 15.5 | 5.1 | 1.9 | 0.7 |
| Issue memory (online) | 3.9 | 11.3 | 14.3 | 17.7 | 20.1 | 15.9 | 5.1 | 1.8 | 0.8 |

## 3. Listwise MLP on scalar features, by feature group

Two hidden layers of 64 units, no embeddings, no message passing; mean over 5 seeds (± std for Hit@10), early stopping on validation loss.

**within-repo test**

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR | hop 0 (clue) | hop 1 | hop 2 | hop 3+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| text | 12.4 | 28.9 | 36.8 ± 0.2 | 45.6 | 47.2 | 50.7 | 5.6 | 1.1 | 0.3 |
| text + clue flags | 12.1 | 28.8 | 37.7 ± 0.4 | 46.0 | 47.5 | 52.8 | 3.5 | 0.4 | 0.1 |
| text + file pooling | 13.1 | 29.4 | 38.4 ± 0.7 | 48.3 | 48.4 | 50.3 | 7.0 | 1.5 | 0.1 |
| text + scores of the enclosing file and class | 13.2 | 30.4 | 39.5 ± 0.5 | 48.8 | 49.6 | 50.8 | 9.6 | 1.4 | 0.3 |
| text + file pooling + enclosing file and class | 13.8 | 30.7 | 39.9 ± 0.6 | 49.2 | 50.2 | 51.3 | 8.9 | 1.7 | 0.3 |
| everything (text, clue, file, enclosing, history, co-change) | 13.0 | 30.7 | 40.9 ± 0.7 | 50.8 | 50.4 | 53.2 | 7.2 | 1.3 | 0.4 |
| text + history (churn, age, size, test) | 12.3 | 29.2 | 37.0 ± 0.3 | 45.9 | 47.9 | 49.9 | 6.2 | 0.9 | 0.8 |
| text + co-change | 12.4 | 28.4 | 36.7 ± 0.2 | 46.5 | 48.1 | 50.2 | 7.3 | 1.3 | 0.2 |
| text + issue memory (train issues) | 12.2 | 28.3 | 36.8 ± 0.4 | 45.5 | 48.1 | 49.2 | 7.8 | 0.9 | 0.5 |
| text + file + history + co-change | 13.3 | 29.5 | 39.2 ± 0.7 | 49.2 | 50.1 | 50.5 | 7.5 | 1.9 | 0.5 |
| all code signals + clue flags | 12.6 | 29.1 | 39.4 ± 0.4 | 49.3 | 48.7 | 52.2 | 5.3 | 1.0 | 0.2 |
| all + issue memory (train issues) | 11.9 | 29.5 | 38.2 ± 0.4 | 49.2 | 49.0 | 51.3 | 6.2 | 1.7 | 0.2 |
| all + issue memory (online) | 11.8 | 29.9 | 38.9 ± 0.5 | 49.5 | 49.6 | 52.1 | 6.2 | 1.5 | 0.2 |

**held-out repositories**

| Method | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR | hop 0 (clue) | hop 1 | hop 2 | hop 3+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| text | 14.0 | 36.3 | 46.0 ± 0.1 | 53.5 | 54.5 | 60.8 | 4.0 | 0.8 | 0.2 |
| text + clue flags | 13.7 | 37.2 | 46.5 ± 0.2 | 53.9 | 54.9 | 63.3 | 2.4 | 0.4 | 0.1 |
| text + file pooling | 14.2 | 37.6 | 48.0 ± 0.2 | 56.0 | 54.5 | 62.5 | 6.7 | 0.6 | 0.1 |
| text + scores of the enclosing file and class | 15.4 | 39.6 | 49.4 ± 0.1 | 56.8 | 57.6 | 63.4 | 8.4 | 0.7 | 0.1 |
| text + file pooling + enclosing file and class | 15.4 | 39.4 | 49.5 ± 0.3 | 57.0 | 57.4 | 63.2 | 8.5 | 0.6 | 0.1 |
| everything (text, clue, file, enclosing, history, co-change) | 15.0 | 39.5 | 49.4 ± 0.1 | 57.2 | 56.6 | 64.2 | 6.5 | 0.5 | 0.1 |
| text + history (churn, age, size, test) | 14.0 | 36.1 | 45.5 ± 0.2 | 52.9 | 54.9 | 59.4 | 4.6 | 1.0 | 0.2 |
| text + co-change | 14.2 | 36.9 | 46.5 ± 0.1 | 54.2 | 54.7 | 61.2 | 5.4 | 0.7 | 0.1 |
| text + issue memory (train issues) | 13.4 | 34.8 | 44.0 ± 0.4 | 52.2 | 53.1 | 57.4 | 4.8 | 1.1 | 0.2 |
| text + file + history + co-change | 14.1 | 37.5 | 47.7 ± 0.3 | 55.8 | 53.9 | 61.4 | 7.1 | 0.7 | 0.1 |
| all code signals + clue flags | 13.7 | 38.3 | 48.2 ± 0.2 | 55.9 | 54.3 | 63.4 | 5.4 | 0.5 | 0.1 |
| all + issue memory (train issues) | 13.8 | 37.1 | 47.5 ± 0.4 | 55.4 | 53.6 | 61.5 | 6.3 | 1.2 | 0.2 |
| all + issue memory (online) | 13.7 | 37.2 | 47.6 ± 0.3 | 55.5 | 53.4 | 61.8 | 6.3 | 1.0 | 0.2 |

