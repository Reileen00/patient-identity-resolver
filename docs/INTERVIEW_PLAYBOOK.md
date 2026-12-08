# Interview playbook

How to use this project to answer *"Tell me about something original you built"*
and its cousins ("hardest technical problem", "time you dealt with ambiguity",
"a project you owned end to end").

> **Ground rule.** Every number below comes from `results/BENCHMARK.md`. Re-run
> `python scripts/benchmark.py` on your own machine before interviewing and
> quote *your* numbers. Say "synthetic benchmark" every time you cite one. The
> honesty is part of the signal.

---

## 1. What interviewers look for, and where this project shows it

| They look for | Where it shows in this repo | One line to say |
|---|---|---|
| **Originality with technical depth** | Privacy-preserving encoding + LSH on *encoded* bits + EM + domain guard (`encoding.py`, `blocking.py`, `model.py`, `engine.apply_guards`) | "Matching happens on keyed Bloom filters, so the matcher never sees a name or date of birth." |
| **End-to-end ownership** | Data generator → pipeline → evaluation harness → HTTP service → rollout flags → tests → docs | "I built the benchmark before the engine, so every change had a number attached." |
| **De-risking and fast iteration** | `DECISION_LOG.md` D4–D7: hypothesis → experiment → result, including one that *didn't* pay off (D6) | "Precision stalled at 94.5%. Error analysis showed twins. I fixed it in one iteration and measured it with an ablation." |
| **Invention → business impact** | Precision-first framing, review-queue economics, `scripts/impact_model.py` | "Legacy removed 41% of duplicates and this removes 95% at the same precision bar. Here's the formula for what that's worth." |

---

## 2. STAR answer (portfolio-project version, about 2 minutes)

**Situation.** Duplicate patient records are a known problem in healthcare.
The common fix is exact matching on name plus date of birth, which is safe but
misses most duplicates. I also wanted a design that could work across a
border under GDPR, where you can't just centralise raw identifiers.

**Task.** I set myself a measurable target: build a matcher that keeps
precision at 99% or above, since over-merging two patients is a clinical
safety issue, while beating the exact-match baseline on recall. It had to work
on encoded identifiers only and be safe to roll out.

**Action.**
- I built the evaluation harness first: a synthetic generator with ground
  truth and realistic errors, including twins and parents and children with
  the same name.
- I measured the legacy baseline: 99.7% precision but only 35% recall.
- The engine encodes names into keyed Bloom filters. It uses MinHash-LSH on the
  encoded bits to find candidates, then an unsupervised Fellegi–Sunter model
  fitted with EM, because there's no labelled data on day one.
- Iteration 1: blocking was the bottleneck. Adding DOB tokens to the LSH key
  plus exact keyed blocks cut candidate pairs 6× and *raised* blocking recall.
- Iteration 2: precision stalled at 94.5%. Error analysis showed twins break
  the model's independence assumption. I added a guard that routes those
  pairs to human review, and fixed the name similarity so the guard didn't
  destroy recall.
- I shipped it as a service with shadow, canary and enforce modes and a
  runtime rollback flag.

**Result** (synthetic benchmark, 20k records):
- Precision 99.45% vs 99.71% for legacy.
- Recall 94.3% vs 35.3%. Duplicates removed: 95% vs 41%.
- With the 7-per-100-records review queue worked through, recall reaches 98.6%.
- Online lookups run at about 0.7 ms p50 on one core.
- I documented the scaling path, and the limits, for getting to 10k TPS.

**Close with the learning.** "The biggest lesson was that the accuracy problem
was really a *blocking* problem and then a *correlated-evidence* problem. The
statistical model wasn't the weak point. I only found that because I measured
before optimising."

### If you build on this at work
Swap the Situation and Result for real ones, and keep the shape. Never move
these synthetic numbers into a story about a real employer.

---

## 3. 60-second version

"I built a privacy-preserving patient-matching engine. Hospitals typically
match on exact name plus DOB, which in my benchmark found only 35% of
duplicates. Mine encodes identifiers into keyed Bloom filters, so raw data
never leaves the source. It finds candidates with LSH and scores them with an
unsupervised Fellegi–Sunter model. Two measured iterations mattered: fixing
blocking (6× fewer comparisons, higher recall) and fixing twins (precision
from 94.5% to 99.45%). It ends up at 94% recall with no loss of precision
against legacy, and it ships behind shadow and canary flags. All the numbers
are from a reproducible synthetic benchmark, and I can show you the decision
log."

---

## 4. Live demo script (5 minutes)

```bash
python -m patientmatch demo --people 3000             # legacy vs engine side by side (~10 s)
python -m patientmatch generate --people 5000
python -m patientmatch resolve                        # writes out/clusters.csv, review_queue.csv, model.json
python -m patientmatch explain <id_a> <id_b>          # pick a pair from out/review_queue.csv: per-field bits
python -m patientmatch serve --mode shadow &          # then:
curl -s localhost:8080/match -d '{"first_name":"Bill","last_name":"Smyth","dob":"07/03/1980","sex":"M"}'
curl -s localhost:8080/flags -d '{"mode":"enforce"}'  # flip live; flip back = rollback
curl -s localhost:8080/metrics
```

Show `results/versions.png`, then open `DECISION_LOG.md` at D5. That's the
story in one picture and one page.

---

## 5. Deep-dive questions you should expect

**"Why not just train a classifier?"**
There were no labels on day one, and getting them needs clinical-records
staff. EM gives a working, explainable model now. The review queue then
produces labels for a supervised model later, compared head-to-head in shadow mode.

**"What's Fellegi–Sunter in one sentence?"**
For each field, compare how likely the observed agreement is between true
matches (m) versus non-matches (u). Sum log2(m/u) across fields to get a match
weight, and turn it into a probability with the prior.

**"How does LSH on Bloom filters work?"**
Each record's name filter is a set of bit positions. MinHash estimates Jaccard
similarity between those sets. Banding (b bands of r rows) means similar sets
collide in at least one band with probability 1 − (1 − s^r)^b. Bands and rows
let you trade candidate volume against blocking recall. The benchmark has the
curve.

**"Is the Bloom-filter encoding actually secure?"**
Not against a determined attacker who holds the encodings plus a population
name list; frequency attacks are known. It's a big improvement over shipping
plaintext, and hardening options exist (CLK, balancing, noise bits). Each
costs accuracy, and that's a decision to make with the DPO. DESIGN §7 covers it.

**"What happens with twins?"**
That's exactly where v2 failed. Twins share surname, DOB, address and phone,
so an independence-assuming model over-counts the evidence. The guard routes
them to human review instead of auto-merging. Precision went from 94.5% to
99.45%.

**"Where does it break?"**
- Unknown nicknames combined with typos.
- Surname change *plus* house move *plus* a new phone.
- Super-linear candidate growth at scale (D7).
- Synthetic error distributions that don't match real ones.

**"How would you get to 10k TPS?"**
- Today it's about 1,350 lookups/s per core in pure Python.
- Shard the index by block key.
- Move the popcount and compare loop to Rust or SIMD.
- Run stateless scorers behind a load balancer.

That's designed but not load-tested; say so.

**"How do you know it works on real data?"**
You don't, until you run it in shadow mode. Sample disagreements stratified by
score band, have clerks label them, and estimate production precision from
that sample. The service logs exactly what's needed.

**"What would you do differently?"**
- Build frequency-aware comparisons ("Smith" agreeing is weaker evidence than
  "Okafor" agreeing). FS supports this and I didn't implement it.
- Make the LSH parameters adapt to population size.

---

## 6. What NOT to claim

- ❌ Money saved, patients helped, or audits passed. Nothing has been deployed.
  Use `scripts/impact_model.py` and say "with these assumptions, the formula
  gives X".
- ❌ "10k TPS". It was measured at about 1.35k/s per core and not load-tested.
- ❌ "Patent pending" or "open-sourced and adopted" unless you actually do it.
- ❌ That average linkage improved accuracy. It didn't (D6), and saying so is a
  strength.

---

## 7. Make it yours (pick one or two before interviewing)

1. **Run it on a public benchmark.** FEBRL's generated datasets are the
   classic choice for record linkage research. Report your numbers alongside
   the synthetic ones.
2. **Port `compare` and `dice` to Rust** (PyO3) and benchmark the speed-up.
   That's a concrete systems story.
3. **Frequency-aware u-probabilities** for surnames. Measure the precision gain
   on common names.
4. **Supervised model from simulated review labels**, A/B'd against EM.
5. **Hardened encoding** (record-level CLK with balancing), plus a write-up on
   the accuracy cost.

Each one gives you a new D-entry for the decision log and a new "what I
learned" line.
