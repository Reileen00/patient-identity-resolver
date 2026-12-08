# patient-identity-resolver

**Privacy-preserving patient record matching.** Finds the same person across
EHR, lab and billing systems despite typos, nicknames, date-format mix-ups and
surname changes. It matches on **keyed encodings only**, so names and dates of
birth never leave the source system.

![precision and recall by version](results/versions.png)

## Results (synthetic benchmark: 10,000 people → 20,421 records)

| | precision | recall | duplicates removed | over-merged clusters |
|---|---|---|---|---|
| Legacy exact match (name + DOB) | 99.71% | 35.28% | 41.4% | 6 |
| **This engine (auto-merge only)** | **99.45%** | **94.30%** | **94.9%** | 15 |
| This engine + clerical review queue (7 pairs per 100 records) | 99.45% | 98.60% | 98.7% | — |

- **Online lookup:** 0.66 ms p50 / 1.71 ms p99 on one core.
- **Batch:** about 850–1,400 records/s on one core, in pure Python + NumPy.
- Full tables, ablations and sweeps: [`results/BENCHMARK.md`](results/BENCHMARK.md).
- To reproduce, run `python scripts/benchmark.py`.

> All data is synthetic, generated with ground truth by `patientmatch/synth.py`.
> See [DESIGN §5](docs/DESIGN.md) for what that does and doesn't prove.

## How it works

```
normalise → encode (HMAC-keyed Bloom filters) → block (MinHash-LSH + exact keyed blocks)
         → compare (agreement levels) → score (Fellegi–Sunter, EM, no labels)
         → guard (twin rule) → cluster (constrained average linkage) → review queue
```

| Doc | What's in it |
|---|---|
| [docs/DESIGN.md](docs/DESIGN.md) | Problem, goals, architecture, trade-offs, privacy caveats, scaling path |
| [docs/DECISION_LOG.md](docs/DECISION_LOG.md) | Each iteration: hypothesis → experiment → measured result |
| [docs/INTERVIEW_PLAYBOOK.md](docs/INTERVIEW_PLAYBOOK.md) | STAR answer, demo script, deep-dive Q&A, what not to claim |

## Quick start

```bash
pip install -e ".[dev]"        # numpy; pytest + matplotlib for dev
make test                      # 21 tests, ~7 s
make demo                      # legacy vs engine on 5k people
make bench                     # full benchmark (~10 min) -> results/

python -m patientmatch generate --people 5000
python -m patientmatch resolve                       # -> out/clusters.csv, review_queue.csv, model.json
python -m patientmatch explain <record_a> <record_b> # per-field evidence in bits
python -m patientmatch serve --mode shadow           # HTTP: /match /ingest /flags /metrics /health
```

### Rollout modes (`/flags`, changeable at runtime)

| mode | who answers | new engine runs? |
|---|---|---|
| `legacy` | old exact match | no |
| `shadow` | old exact match | yes; disagreements logged to JSONL |
| `canary` | new engine for N% (sticky by record) | yes |
| `enforce` | new engine | legacy still runs in shadow for rollback |

## Layout

```
patientmatch/
  synth.py      synthetic data with ground truth + hard negatives (twins, Jr/Sr)
  normalize.py  names, dates, postcodes, phones, nicknames
  encoding.py   keyed Bloom filters + HMAC tokens
  blocking.py   MinHash-LSH on encoded bits + exact keyed blocks
  compare.py    comparison vectors (swap / initial / day-month detection)
  model.py      Fellegi–Sunter with EM, explanations in bits
  cluster.py    connected components vs constrained average linkage
  engine.py     guards, batch resolver, online index, legacy baseline
  evaluate.py   pairwise, B-cubed, duplicate reduction, blocking quality
  service.py    HTTP service with feature-flagged rollout
scripts/benchmark.py   reproducible numbers + charts
scripts/impact_model.py  business-case formula (inputs are your assumptions)
```

## Known limitations

- Pure Python, so the 10k TPS path is designed but not built (see DESIGN §6).
- Candidate pairs still grow super-linearly at scale (DECISION_LOG D7).
- The Bloom-filter encoding isn't hardened against frequency attacks (DESIGN §7).
- There are no frequency-aware weights, so "Smith" agreeing counts as much as
  "Okafor" agreeing.

MIT licensed.
