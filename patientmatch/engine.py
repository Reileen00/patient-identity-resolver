"""End-to-end pipelines: legacy baseline, batch resolver, and online index."""
from __future__ import annotations

import random
import time
from collections import defaultdict
from dataclasses import dataclass, field

from . import normalize as nz
from .blocking import BlockingConfig, MinHasher, block_keys, candidate_pairs
from .cluster import average_linkage, connected_components
from .compare import compare
from .encoding import EncodedRecord, Encoder
from .model import FSModel
from .synth import Record


# -------------------------------------------------------------- policy -----

GUARD_CAP = 0.90  # sits inside the review band: guarded pairs go to a human


def apply_guards(vec: tuple, p: float, twin_guard: bool = True, cap: float = GUARD_CAP) -> float:
    """Domain rules layered on top of the statistical model.

    Fellegi-Sunter assumes fields are independent given match status. Within a
    household they are not: twins share surname, DOB, postcode and phone, so
    the model sees four strong agreements and outvotes the one disagreeing
    first name. The guard never auto-merges a pair whose first names clearly
    disagree; it routes it to clerical review instead.
    """
    if not twin_guard or p <= cap:
        return p
    first, _last, _dob, sex = vec[0], vec[1], vec[2], vec[3]
    if first == 0:                       # clearly different first names
        return cap
    if sex == 0 and first is not None and first < 3:
        return cap                       # opposite-sex twins: Patricia vs Pieter
    return p


# ------------------------------------------------------------ baseline -----

def legacy_exact_match(records: list[Record]) -> list[int]:
    """What many hospitals actually run: exact match on name + DOB."""
    keys: dict[tuple, int] = {}
    labels = []
    for i, r in enumerate(records):
        dob = nz.parse_dob(r.dob)
        k = (nz.clean_name(r.first_name), nz.clean_name(r.last_name), dob)
        if not k[0] or not k[1] or dob is None:
            k = ("__unique__", i)
        labels.append(keys.setdefault(k, i))
    return labels


# --------------------------------------------------------------- batch -----

@dataclass
class ResolverConfig:
    auto_merge: float = 0.95        # posterior needed to merge without a human
    review_low: float = 0.50        # [review_low, auto_merge) -> clerical review queue
    clustering: str = "avg_link"    # "avg_link" | "components"
    link_threshold: float = 0.5
    em_sample: int = 200_000        # fit EM on at most this many candidate pairs
    twin_guard: bool = True
    blocking: BlockingConfig = field(default_factory=BlockingConfig)
    seed: int = 3


@dataclass
class ResolveResult:
    labels: list[int]
    pairs: set
    scored: dict
    review_queue: list[tuple[int, int, float]]
    model: FSModel
    timings: dict
    blocking_stats: object


def encode_all(records: list[Record], encoder: Encoder) -> list[EncodedRecord]:
    return [encoder.encode(r.record_id, r.source, r.first_name, r.last_name, r.sex,
                           r.dob, r.postcode, r.phone) for r in records]


def resolve(records: list[Record], cfg: ResolverConfig | None = None,
            encoder: Encoder | None = None, model: FSModel | None = None) -> ResolveResult:
    cfg = cfg or ResolverConfig()
    encoder = encoder or Encoder()
    t = {}
    t0 = time.perf_counter()
    enc = encode_all(records, encoder)
    t["encode_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    pairs, bstats = candidate_pairs(enc, cfg.blocking)
    t["block_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    plist = list(pairs)
    vecs = [compare(enc[a], enc[b]) for a, b in plist]
    t["compare_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if model is None:
        rng = random.Random(cfg.seed)
        sample = vecs if len(vecs) <= cfg.em_sample else rng.sample(vecs, cfg.em_sample)
        model = FSModel.initial().fit(sample)
    cap = min(GUARD_CAP, cfg.auto_merge - 1e-6)  # guarded pairs always land below auto-merge
    cache: dict[tuple, float] = {}
    scored = {}
    for (a, b), v in zip(plist, vecs):
        p = cache.get(v)
        if p is None:
            p = cache[v] = apply_guards(v, model.posterior(v), cfg.twin_guard, cap)
        scored[(a, b)] = p
    t["score_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if cfg.clustering == "components":
        labels = connected_components(len(enc), scored, cfg.auto_merge)
    else:
        labels = average_linkage(len(enc), scored, cfg.auto_merge, cfg.link_threshold)
    review = sorted(((a, b, p) for (a, b), p in scored.items()
                     if cfg.review_low <= p < cfg.auto_merge and labels[a] != labels[b]),
                    key=lambda x: -x[2])
    t["cluster_s"] = time.perf_counter() - t0
    t["total_s"] = sum(t.values())
    return ResolveResult(labels, pairs, scored, review, model, t, bstats)


# -------------------------------------------------------------- online -----

class OnlineIndex:
    """Incremental matcher for the 'new patient registering at reception' path.

    add() indexes an already-resolved record; match() scores a new record
    against the index and returns ranked candidates with explanations.
    """

    def __init__(self, model: FSModel, encoder: Encoder | None = None,
                 blocking: BlockingConfig | None = None, guard_cap: float = GUARD_CAP):
        self.model = model
        self.guard_cap = guard_cap
        self.encoder = encoder or Encoder()
        self.cfg = blocking or BlockingConfig()
        self.mh = MinHasher(self.cfg.bands, self.cfg.rows, seed=self.cfg.seed)
        self.records: list[EncodedRecord] = []
        self.cluster_of: list[int] = []
        self.blocks: dict[tuple, list[int]] = defaultdict(list)

    def _encode(self, r: dict) -> EncodedRecord:
        return self.encoder.encode(r.get("record_id", ""), r.get("source", ""),
                                   r.get("first_name", ""), r.get("last_name", ""),
                                   r.get("sex", ""), r.get("dob", ""),
                                   r.get("postcode", ""), r.get("phone", ""))

    def add(self, r: dict, cluster_id: int | None = None) -> int:
        e = self._encode(r)
        idx = len(self.records)
        self.records.append(e)
        self.cluster_of.append(idx if cluster_id is None else cluster_id)
        for k in block_keys(e, self.cfg, self.mh):
            self.blocks[k].append(idx)
        return idx

    def match(self, r: dict, top: int = 5) -> list[dict]:
        e = self._encode(r)
        cands: set[int] = set()
        for k in block_keys(e, self.cfg, self.mh):
            members = self.blocks.get(k)
            if members and len(members) <= self.cfg.max_block:
                cands.update(members)
        best: dict[int, tuple[float, int, tuple]] = {}
        for i in cands:
            v = compare(e, self.records[i])
            p = apply_guards(v, self.model.posterior(v), cap=self.guard_cap)
            c = self.cluster_of[i]
            if c not in best or p > best[c][0]:
                best[c] = (p, i, v)
        ranked = sorted(best.items(), key=lambda kv: -kv[1][0])[:top]
        return [{"cluster_id": c, "record_id": self.records[i].rid, "probability": round(p, 4),
                 "explanation_bits": self.model.explain(v)} for c, (p, i, v) in ranked]
