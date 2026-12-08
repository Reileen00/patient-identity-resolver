# Design doc: privacy-preserving patient identity resolution

*Status: v0.3 prototype · Owner: you · Reviewers: (records lead, DPO, platform eng)*

## 1. Problem

A hospital group runs three systems that each register patients independently:
an EHR, a lab system and billing. The same person ends up with several records
under slightly different details: "William Smith 1980-03-07" in the EHR,
"BILL SMITH 19800307" in billing, "W. Smith 07/03/1980" in the lab. The
consequences are:

* **Clinical risk.** Lab results and allergies land on the wrong chart or on no
  chart at all.
* **Cost.** Repeated tests, rejected claims and manual reconciliation work.
* **Blocked expansion.** A new EU site has to link records across a border.
  GDPR makes shipping raw identifiers to a central matcher hard to justify.

The **legacy matcher** uses an exact match on normalised name and DOB. It almost
never merges wrongly, but it misses most real duplicates.

## 2. Goals / non-goals

| Goals | Non-goals (for now) |
|---|---|
| Pairwise precision ≥ 99% on auto-merges (over-merges are the clinical hazard) | Replacing the EMPI vendor |
| Recall well above legacy; uncertain pairs go to humans, not to a coin flip | Matching on clinical content (diagnoses, meds) |
| Match on **encoded** identifiers only; raw PII stays in the source system | Hardened PPRL against a well-resourced attacker (see §7) |
| Explainable decisions (per-field evidence) for audit | Real-time golden-record survivorship rules |
| Online path for registration desk, < 10 ms p99 per lookup | |
| Safe rollout: shadow → canary → enforce, instant rollback | |

## 3. Architecture

```
 source system (EHR / lab / billing)          central matcher (sees encodings only)
 ┌────────────────────────────────┐          ┌──────────────────────────────────────────┐
 │ normalise → encode (HMAC key)  │ ───────▶ │ block → compare → score → guard → cluster │
 └────────────────────────────────┘          └──────────────────────────────────────────┘
                                                         │                  │
                                               review queue (clerk)   golden patient IDs
```

| Stage | File | What it does | Why this choice |
|---|---|---|---|
| Normalise | `normalize.py` | Strips accents and punctuation, parses 4 date formats, maps nicknames, cleans postcodes and phones | Cheap, and it removes most of the easy misses |
| Encode | `encoding.py` | Keyed Bloom filters for name and postcode q-grams; keyed HMAC tokens for DOB parts, sex and phone | Fuzzy similarity survives encoding (Dice on bits), so the matcher never sees PII |
| Block | `blocking.py` | MinHash-LSH on name+DOB filter bits, plus exact keyed blocks (DOB+area, DOB+first, DOB+surname, name, phone) | LSH tolerates typos. Exact blocks catch surname changes and DOB errors, which LSH misses by design |
| Compare | `compare.py` | Turns each field into an agreement level. Missing ≠ disagree. Detects name swaps, day/month swaps and initials | Discrete levels keep the model small and explainable |
| Score | `model.py` | Fellegi–Sunter model fitted with EM, **no labels needed** | There's no labelled data on day one. Weights in bits are auditable |
| Guard | `engine.apply_guards` | Never auto-merges when first names clearly differ, or when sex differs and first names aren't exact | Twins break FS's independence assumption (see Decision log D5) |
| Cluster | `cluster.py` | Greedy constrained average linkage | Stops "chaining", where one bridge record glues two people together |
| Serve | `service.py` | HTTP `/match` `/ingest` `/flags` `/metrics` with legacy/shadow/canary/enforce modes | Rollout is reversible with a flag flip |

## 4. Key trade-offs

* **Precision over recall.** An over-merge puts patient A's allergy on patient
  B's chart. A missed merge is a duplicate, which is annoying and costly but
  recoverable. So the system auto-merges only at ≥ 0.95 posterior with guards,
  and sends the 0.50–0.95 band to a human.
* **Unsupervised first, supervised later.** EM fits m/u probabilities from the
  unlabelled candidate pairs. Once clerks have reviewed a few thousand pairs,
  those decisions become labels for a supervised model (e.g. gradient boosting
  over the same comparison vectors), which the review queue then evaluates.
* **Blocking recall is the ceiling.** A pair that is never compared can't be
  matched. That's why pair completeness is tracked as its own metric and the
  pairs dropped by block caps are reported rather than hidden.

## 5. What the synthetic benchmark does and does not prove

It **does** show that the pipeline works end to end. It also shows the
direction and rough size of each design decision (via ablations) and the
precision/recall/review-volume trade-off.

It does **not** prove production accuracy. Real error distributions differ.
Real data has default values (01/01/1900), shared family phones, data-entry
habits per site, and adversarial-looking edge cases. Before claiming production
numbers you need (a) a labelled sample of real pairs, drawn by stratified
sampling across score bands, and (b) a shadow-mode run against live traffic.
`service.py` is built for (b).

## 6. Scaling path to 10k TPS

Measured today: about 0.5–1 ms per online lookup on a single core in pure
Python (see `results/BENCHMARK.md`). The path from there:

1. **Shard by block key.** LSH band keys and exact keys hash cleanly onto N
   index shards. A query fans out to the shards that own its keys, which is
   about 85 keys and usually fewer than 10 shards per query.
2. **Hot path in Rust or C.** The Dice-on-bitsets and comparison loop is about
   80% of the CPU time, and it's a trivially vectorisable popcount workload.
3. **Stateless scorers, horizontally scaled.** The model is a JSON file of about
   40 floats.
4. **Streaming batch** (Flink, Kafka Streams or Spark) for nightly full
   re-resolution with the same `compare` and `model` code.

These steps are designed but **not built or load-tested** in this repo. Say so if asked.

## 7. Privacy and security notes

* The key is shared between source systems and held in a KMS. Rotation
  re-encodes everything, which is supported because encoding is deterministic
  given the key.
* Field-level Bloom filters are vulnerable to **frequency/cryptanalysis
  attacks** if an attacker has the encodings *and* a population name list.
  Known mitigations are record-level filters (CLK) with balancing, XOR-folding,
  random bit noise, and salting with a stable attribute. None of them is
  implemented here, and they cost some accuracy. That trade-off has to be
  agreed with the DPO.
* Exact HMAC tokens for DOB and phone resist brute force only as long as the key
  stays secret. The DOB space is small (about 36k values), so if the key leaks,
  those tokens are effectively plaintext.

## 8. Open questions

* Survivorship: which source wins for each field in the golden record?
* Un-merge workflow and audit trail when a clerk reverses an auto-merge.
* Per-site drift monitoring: alert when the share of pairs in each agreement
  level shifts.
