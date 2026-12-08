# Benchmark results

Generated 2026-12-08 by `scripts/benchmark.py` on Python 3.13.18 / x86_64, single process. Synthetic data: 10,000 people -> 20,421 records, noise=0.5, seed=7. **All data is synthetic; see docs/DESIGN.md for what that does and does not prove.**

## Version history (same dataset)

| version | precision | recall | F1 | duplicates removed | over-merged clusters | candidate pairs | pair completeness | review queue | time |
|---|---|---|---|---|---|---|---|---|---|
| legacy exact-match | 99.71% | 35.28% | 52.12% | 41.43% | 6 | - | - | - | - |
| v1 prototype | 95.00% | 96.39% | 95.69% | 96.65% | 173 | 4,073,260 | 98.25% | 369 | 29.6s |
| v2 blocking | 94.50% | 96.58% | 95.53% | 96.91% | 197 | 683,649 | 99.41% | 394 | 16.3s |
| v3 final | 99.45% | 94.30% | 96.81% | 94.86% | 15 | 445,510 | 99.38% | 1414 | 12.1s |

**v3 + clerical review of the queue** (simulated reviewer, 1414 pairs, 605 of them true matches): precision 99.45%, recall 98.60%, duplicates removed 98.70%.

## Ablations (remove one v3 component at a time)

| change | precision | recall | F1 | over-merged clusters | candidate pairs | review queue |
|---|---|---|---|---|---|---|
| v3 final (reference) | 99.45% | 94.30% | 96.81% | 15 | 445,510 | 1414 |
| no twin guard | 95.05% | 96.31% | 95.67% | 180 | 445,510 | 418 |
| connected components instead of avg-link | 99.45% | 94.55% | 96.94% | 15 | 445,510 | 1414 |
| no exact blocks (LSH + DOB blocks only) | 99.50% | 91.93% | 95.56% | 14 | 435,725 | 1349 |
| no LSH (exact blocks only) | 98.13% | 95.97% | 97.04% | 72 | 66,818 | 1759 |

## Auto-merge threshold sweep (v3 model)

| auto-merge threshold | precision | recall | review queue |
|---|---|---|---|
| 0.5 | 99.36% | 96.14% | 1103 |
| 0.8 | 99.40% | 95.53% | 1218 |
| 0.9 | 99.42% | 95.05% | 1299 |
| 0.95 | 99.45% | 94.30% | 1414 |
| 0.99 | 99.49% | 90.49% | 1991 |
| 0.999 | 99.59% | 80.48% | 3532 |

## Blocking trade-off (MinHash-LSH bands x rows, plus exact blocks)

| bands x rows | candidate pairs | pair completeness |
|---|---|---|
| 20 x 4 | 4,171,675 | 99.71% |
| 30 x 5 | 2,483,808 | 99.61% |
| 50 x 6 | 1,689,609 | 99.53% |
| 80 x 8 | 683,649 | 99.41% |
| 120 x 9 | 518,621 | 99.37% |
| 150 x 10 | 421,095 | 99.33% |

## Robustness to data quality

| noise | legacy precision | legacy recall | engine precision | engine recall |
|---|---|---|---|---|
| 0.25 | 100.00% | 58.95% | 99.56% | 98.16% |
| 0.5 | 100.00% | 36.28% | 99.77% | 94.40% |
| 0.75 | 99.94% | 21.39% | 99.34% | 89.67% |
| 1.0 | 99.80% | 12.81% | 99.25% | 83.13% |

## Batch scale (single core, pure Python + NumPy)

| people | records | candidate pairs | seconds | records/s | F1 |
|---|---|---|---|---|---|
| 2,500 | 5,170 | 45,773 | 3.7 | 1,386 | 97.45% |
| 10,000 | 20,507 | 459,128 | 16.1 | 1,270 | 96.69% |
| 25,000 | 51,159 | 1,916,923 | 46.3 | 1,105 | 96.45% |
| 50,000 | 102,589 | 5,582,004 | 120.2 | 853 | 96.27% |

## Online matching (new patient at registration)

Index of 18,351 records, 2,040 held-out queries, one core:

- top-1 candidate is the right patient: 99.44% (of queries whose patient is already indexed)
- auto-match rate: 75.39%, auto-match precision: 99.61%
- latency p50 0.66 ms, p99 1.71 ms -> ~1,350 queries/s per core
