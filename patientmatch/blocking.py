"""Candidate generation (blocking).

Comparing every record with every other is O(n^2): 1M records = 5x10^11 pairs.
Blocking only compares records that share at least one *block key*.

Two complementary blockers, both working on encoded data only:

1. MinHash-LSH over the bits of the name Bloom filter. Records whose name
   bit-sets have high Jaccard similarity collide in at least one band with
   high probability: P = 1 - (1 - s^r)^b. Tolerant of typos and swaps.
2. Exact keyed-token blocks on (DOB + postcode area) and (DOB + canonical
   first name). These recover people whose *surname* changed (marriage) -
   which name-LSH misses by design.

Oversized blocks (e.g. everyone named "John Smith" in London) are capped and
the number of pairs dropped is reported, so recall loss is visible rather than
silent.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .encoding import BLOCK_BITS, EncodedRecord


@dataclass
class BlockingConfig:
    bands: int = 80
    rows: int = 8
    max_block: int = 50   # was 300; see DECISION_LOG D7
    use_lsh: bool = True
    use_dob_blocks: bool = True
    use_exact_blocks: bool = True
    seed: int = 11


@dataclass
class BlockingStats:
    n_pairs: int = 0
    n_blocks: int = 0
    capped_blocks: int = 0
    capped_pairs_skipped: int = 0
    per_blocker: dict = field(default_factory=dict)


class MinHasher:
    def __init__(self, bands: int, rows: int, n_bits: int = BLOCK_BITS, seed: int = 11):
        rng = np.random.default_rng(seed)
        self.bands, self.rows = bands, rows
        n_hash = bands * rows
        # A random permutation per hash function, as a lookup table over bit positions.
        self.perm = np.stack([rng.permutation(n_bits) for _ in range(n_hash)]).astype(np.int32)
        self.n_bytes = n_bits // 8

    def bits_of(self, x: int) -> np.ndarray:
        arr = np.frombuffer(x.to_bytes(self.n_bytes, "little"), dtype=np.uint8)
        return np.flatnonzero(np.unpackbits(arr, bitorder="little"))

    def band_keys(self, x: int) -> list[tuple]:
        idx = self.bits_of(x)
        if idx.size == 0:
            return []
        sig = self.perm[:, idx].min(axis=1).reshape(self.bands, self.rows)
        return [(b, *map(int, row)) for b, row in enumerate(sig)]


def block_keys(rec: EncodedRecord, cfg: BlockingConfig, mh: MinHasher | None) -> list[tuple]:
    keys: list[tuple] = []
    if cfg.use_lsh and mh is not None and rec.block_bits:
        keys += [("lsh", *k) for k in mh.band_keys(rec.block_bits)]
    if cfg.use_dob_blocks and rec.dob:
        if rec.pc_out:
            keys.append(("dob_pc", rec.dob["full"], rec.pc_out))
        if rec.fn_canon:
            keys.append(("dob_fn", rec.dob["full"], rec.fn_canon))
        if rec.ln_tok:
            # DOB + exact surname catches heavy first-name differences
            # (unknown nicknames, initials)
            keys.append(("dob_ln", rec.dob["full"], rec.ln_tok))
    if cfg.use_exact_blocks:
        if rec.ln_tok and rec.fn_canon:
            keys.append(("name", rec.ln_tok, rec.fn_canon))   # catches DOB errors
        if rec.phone:
            keys.append(("phone", rec.phone))                 # catches name changes
    return keys


def candidate_pairs(records: list[EncodedRecord], cfg: BlockingConfig | None = None
                    ) -> tuple[set[tuple[int, int]], BlockingStats]:
    cfg = cfg or BlockingConfig()
    mh = MinHasher(cfg.bands, cfg.rows, seed=cfg.seed) if cfg.use_lsh else None
    blocks: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        for k in block_keys(r, cfg, mh):
            blocks[k].append(i)

    stats = BlockingStats(n_blocks=len(blocks))
    pairs: set[tuple[int, int]] = set()
    per = defaultdict(int)
    for key, members in blocks.items():
        m = len(members)
        if m < 2:
            continue
        if m > cfg.max_block:
            stats.capped_blocks += 1
            stats.capped_pairs_skipped += m * (m - 1) // 2
            continue
        for x in range(m):
            a = members[x]
            for y in range(x + 1, m):
                b = members[y]
                p = (a, b) if a < b else (b, a)
                if p not in pairs:
                    pairs.add(p)
                    per[key[0]] += 1
    stats.n_pairs = len(pairs)
    stats.per_blocker = dict(per)
    return pairs, stats
