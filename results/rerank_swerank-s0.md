# Text reranking: swerank-s0

First stage: RelGNN (seed 0). Text model: Salesforce/SweRankEmbed-Small (bi-encoder), pool = top 50 of the first stage, issue text up to 384 tokens, function text up to 512 tokens. Pool order = z(first stage) + w x z(text); w = 1.0 was chosen on validation (best Hit@5 + Hit@10).

**validation** (116 issues; share of gold inside the pool: 64.5%)

| Ranking | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| First stage only | 10.6 | 28.2 | 37.4 | 48.5 | 49.0 |
| Fused, w = 0.0 | 10.6 | 28.2 | 37.4 | 48.5 | 49.0 |
| Fused, w = 0.1 | 10.5 | 27.9 | 37.9 | 48.5 | 48.8 |
| Fused, w = 0.25 | 11.4 | 29.3 | 38.4 | 49.9 | 49.8 |
| Fused, w = 0.5 | 12.4 | 30.2 | 40.3 | 51.2 | 49.9 |
| Fused, w = 1.0 | 12.7 | 31.3 | 39.6 | 51.4 | 51.8 |
| Fused, w = 2.0 | 13.2 | 31.1 | 39.3 | 50.4 | 54.7 |
| Fused, w = 4.0 | 12.2 | 29.1 | 39.6 | 48.8 | 52.0 |
| Fused, w = inf | 7.8 | 25.7 | 36.3 | 47.3 | 44.8 |

**within-repo test** (311 issues; share of gold inside the pool: 65.4%)

| Ranking | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| First stage only | 12.7 | 30.8 | 41.0 | 51.2 | 50.0 |
| Text score only inside the pool | 10.9 | 29.0 | 37.1 | 49.4 | 48.7 |
| Fused, w = 1.0 | 14.7 | 32.6 | 42.4 | 51.8 | 53.8 |

**held-out repositories** (1398 issues; share of gold inside the pool: 67.3%)

| Ranking | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| First stage only | 14.2 | 38.4 | 48.7 | 56.5 | 55.2 |
| Text score only inside the pool | 13.2 | 37.1 | 46.7 | 55.9 | 54.0 |
| Fused, w = 1.0 | 15.3 | 40.7 | 50.4 | 58.5 | 58.5 |

**held-out repositories, last 20% of issues** (280 issues; share of gold inside the pool: 61.3%)

| Ranking | Hit@1 | Hit@5 | Hit@10 | Hit@20 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| First stage only | 13.5 | 38.4 | 45.9 | 52.4 | 52.3 |
| Text score only inside the pool | 11.8 | 35.8 | 42.0 | 49.7 | 47.9 |
| Fused, w = 1.0 | 13.8 | 39.6 | 47.2 | 53.3 | 55.1 |
