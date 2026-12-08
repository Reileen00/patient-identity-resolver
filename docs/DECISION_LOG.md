# Decision log

Each entry records what was tried, what was measured, and what was decided.
Unless stated otherwise, numbers come from the same synthetic dataset
(10,000 people → 20,421 records, noise 0.5, seed 7) and are reproduced by
`scripts/benchmark.py`.

---

## D1. Baseline first: measure the legacy exact match

**Context.** You can't claim an improvement without a baseline on the same data.

**Measured.** The legacy rule (exact normalised first + last name + DOB) has
**99.71% precision and 35.28% recall**, so it removes only 41% of duplicates.
It's safe but blind. Nicknames, typos, date formats and swapped day/month all
defeat it.

**Decision.** The target is to keep precision near the legacy level (≥ 99%)
while lifting recall substantially. Precision is the constraint and recall is
the objective.

---

## D2. Encode before matching (privacy by design)

**Options.**
- (a) Centralise raw PII and match on it.
- (b) Tokenise exact fields only.
- (c) Keyed Bloom-filter encoding of q-grams.

**Decision: (c).** It is the only option that keeps fuzzy matching *and*
keeps raw identifiers inside each source system. It's also the standard
approach in privacy-preserving record linkage (PPRL).

**Cost / risk.** Some accuracy loss compared with plaintext string metrics,
and known frequency attacks on field-level filters (see DESIGN §7). These are
accepted for the prototype and flagged for DPO review.

---

## D3. Unsupervised scoring (Fellegi–Sunter + EM) instead of a classifier

**Context.** On day one there's no labelled data. Labelling needs records staff
and governance approval.

**Decision.** Use a Fellegi–Sunter model with m/u parameters learned by EM from
the unlabelled candidate pairs. It needs no labels, each decision decomposes
into per-field evidence in bits, and the model is about 40 numbers.

**Planned evolution.** Clerical-review decisions become labels. Once there are
enough of them, train a supervised model on the same comparison vectors and
A/B it against the FS model in shadow mode.

---

## D4. v1 → v2: blocking was the bottleneck, not the model

**v1 measured.** MinHash-LSH with 20 bands × 4 rows on name bits only
produced **4,073,260 candidate pairs** with 98.25% pair completeness. That is
about 200 comparisons per record, mostly unrelated people with common names
like "John Smith".

**Hypothesis.** Adding DOB tokens to the LSH key would make it far more
selective. Exact keyed blocks (name, phone, DOB + area/first name/surname)
would then recover the pairs that LSH can't see, such as surname changes and
DOB typos.

**Experiment.** Sweep bands × rows with and without the extra blocks (table in
`results/BENCHMARK.md`).

**Result.** 80 × 8 plus exact blocks gives **683,649 pairs (6× fewer) at
99.41% pair completeness (higher than v1)**. End-to-end time fell from about
30s to about 16s.

**Ablation (final system).** Removing the exact blocks drops recall from 94.3%
to 91.9%. They're cheap and they earn their place.

---

## D5. v2 → v3: precision stalled at ~95% because of twins

**Symptom.** v2 had **94.50% precision with 197 over-merged clusters**. An
over-merge is the failure that hurts patients.

**Root cause, from error analysis.** The largest false-merge pattern was
`(first=0, last=3, dob=3, sex=*, postcode=2, phone=1)`. These are twins:
different first names, but the same surname, DOB, address and household phone.
Fellegi–Sunter assumes fields are independent given match status. Within a
household they aren't, so four correlated agreements outvote one decisive
disagreement.

**Fix (two parts).**
1. **Guard rule.** Never auto-merge when first names clearly differ, or when
   sex differs and first names aren't an exact or nickname match. Those pairs
   go to the human review queue instead.
2. **Better first-name similarity.** The guard initially cost a lot of recall
   (it fell to about 88%), because bigram Dice scores transposition typos
   ("Jmaes" vs "James") as "clearly different". Adding unigrams to the name
   q-grams and re-cutting the agreement levels (0.45 / 0.70 / 0.90) recovered
   most of it. Measured on true pairs with differing first names, this moved
   the share above the cut from 59% to 72%, while non-matches above the cut
   rose only from 0.7% to 1.5%.

**Result.** **Precision 94.50% → 99.45%, over-merged clusters 197 → 15**, and
recall 96.6% → 94.3%. The lost recall isn't thrown away. It sits in a review
queue of 1,414 pairs (about 7 per 100 records, one-off). With those pairs
reviewed, recall reaches 98.60% at 99.45% precision.

**Ablation.** Removing the guard from v3 drops precision to 95.05% with 180
over-merges, so it is the single most important precision component.

---

## D6. Clustering: average linkage vs. connected components (honest result)

**Hypothesis.** Connected components "chain" (A~B, B~C ⇒ A=C), so constrained
average linkage should cut over-merges.

**Result.** On this dataset, **once the guard exists, it makes no measurable
difference.** Both give 99.45% precision. Average linkage loses 0.25 pts of
recall. The guard already removes the bridge edges that cause chaining. The unit
test `test_average_linkage_prevents_chaining` shows the mechanism works.

**Decision.** Keep average linkage as the default. It's cheap insurance against
chaining patterns the synthetic data may not contain. Revisit with real data. I
would *not* claim it as an accuracy win.

---

## D7. Scale: candidate pairs grew super-linearly

**Symptom.** With block cap 300, candidate pairs per record grew from about 9
(2.5k people) to about 114 (50k people). Common-name LSH buckets grow linearly
with the population, so the pairs inside them grow quadratically.

**Fix.** Lower the oversized-block cap from 300 to 50. At 25k people this cut
pairs **3.74M → 1.92M with pair completeness 99.45% → 99.41%**. The dropped
pairs are almost all common-name collisions that other blocks already cover.

**Not yet solved.** Pairs per record still grow, to about 54 at 50k people.
Throughput falls from about 1,400 to about 850 records/s. The next step is
adaptive LSH parameters (more rows as the population grows) or frequency-aware
blocking. It's listed in the roadmap and not claimed as done.

---

## D8. Rollout design: shadow → canary → enforce

**Decision.** The match service ships with four runtime modes behind a flag
(`/flags` endpoint). In shadow mode it logs every disagreement with legacy to
JSONL for clerical sampling. Canary routing is sticky by record hash. Rollback
is a flag flip with no deploy.

**Why.** Synthetic accuracy isn't production accuracy (DESIGN §5). Shadow
mode measures the real disagreement rate before any patient sees a decision.
