"""Privacy-preserving record encoding.

Each source system encodes its own records locally with a shared secret key
and ships ONLY the encodings to the matcher. Raw names, dates of birth and
phone numbers never leave the source system - which is what makes
cross-border (e.g. EU/GDPR) linkage negotiable with a data-protection officer.

Two encodings are used:

* Field-level Bloom filters (Schnell et al., 2009): the q-grams of a string are
  hashed with keyed HMAC into a fixed-length bit array. Similar strings share
  q-grams, so similarity survives encoding and is measured with the Dice
  coefficient on bits. Stored as Python ints -> popcount is one C call.
* Keyed exact tokens: HMAC digests for fields that only need equality
  (sex, phone, DOB components).

Caveat worth saying out loud in an interview: plain field-level Bloom
filters are vulnerable to frequency attacks if an adversary gets the
encodings AND a population name list. Mitigations (salting per record
attribute, balanced filters, XOR-folding, adding noise bits) are listed in
docs/DESIGN.md; this repo implements key rotation hooks and per-field salts,
not the stronger hardening.
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from functools import lru_cache

from . import normalize as nz

BLOOM_BITS = 512
BLOOM_K = 12
BLOCK_BITS = 1024


def _name_grams(s: str) -> list[str]:
    """Bigrams + unigrams. Unigrams make transpositions ('Jmaes') and
    single-letter typos keep most of their similarity; measured on the
    synthetic set this lifts recall on differing first names from 59% to 72%
    at a Dice cut of 0.6 while non-matches above the cut go 0.7% -> 1.5%."""
    return _qgrams(s) + [f"1{c}" for c in s]


def _bigrams_only(s: str) -> list[str]:
    return _qgrams(s)


def _qgrams(s: str, q: int = 2) -> list[str]:
    if not s:
        return []
    padded = f"_{s}_"
    return [padded[i:i + q] for i in range(len(padded) - q + 1)]


class Encoder:
    """Turns a raw record dict into an EncodedRecord. Holds the secret key."""

    def __init__(self, secret: bytes = b"demo-secret-rotate-me", bloom_bits: int = BLOOM_BITS,
                 bloom_k: int = BLOOM_K, dob_in_block_key: bool = True,
                 name_unigrams: bool = True):
        self.secret = secret
        self.name_unigrams = name_unigrams
        self.dob_in_block_key = dob_in_block_key
        self.L = bloom_bits
        self.k = bloom_k
        # bind the caches to this instance (key-dependent)
        self._positions = lru_cache(maxsize=200_000)(self._positions_uncached)
        self._token = lru_cache(maxsize=200_000)(self._token_uncached)

    # -- primitives -------------------------------------------------------
    def _positions_uncached(self, salt: str, gram: str, L: int) -> tuple[int, ...]:
        d = hmac.new(self.secret, f"{salt}|{gram}".encode(), hashlib.sha256).digest()
        h1 = int.from_bytes(d[:8], "big")
        h2 = int.from_bytes(d[8:16], "big") | 1
        return tuple((h1 + i * h2) % L for i in range(self.k))

    def bloom(self, salt: str, grams, L: int | None = None) -> int:
        L = L or self.L
        bits = 0
        for g in grams:
            for p in self._positions(salt, g, L):
                bits |= 1 << p
        return bits

    def _token_uncached(self, salt: str, value: str) -> bytes:
        return hmac.new(self.secret, f"{salt}|{value}".encode(), hashlib.sha256).digest()[:8]

    def token(self, salt: str, value: str) -> bytes | None:
        return self._token(salt, value) if value else None

    # -- record encoding --------------------------------------------------
    def encode(self, rid: str, source: str, first_name: str, last_name: str, sex: str,
               dob: str, postcode: str, phone: str) -> "EncodedRecord":
        ng = _name_grams if self.name_unigrams else _bigrams_only
        fn, ln = nz.clean_name(first_name), nz.clean_name(last_name)
        fn_canon = nz.canonical_first(first_name)
        initial = nz.is_initial(first_name)
        ymd = nz.parse_dob(dob)
        pc = nz.clean_postcode(postcode)
        pc_out = nz.postcode_outward(postcode)
        ph = nz.clean_phone(phone)
        sx = nz.clean_sex(sex)

        if ymd:
            y, m, d = ymd
            dob_tok = {
                "full": self.token("dob", f"{y:04d}{m:02d}{d:02d}"),
                "y": self.token("dob_y", str(y)),
                "m": self.token("dob_m", str(m)),
                "d": self.token("dob_d", str(d)),
                "md_sorted": self.token("dob_md", f"{y}|{min(m, d)}|{max(m, d)}"),
            }
        else:
            dob_tok = {}

        # Blocking filter: first+last name q-grams under ONE salt so a
        # first/last swap produces the same bits; canonical nickname adds
        # shared grams between "Bill" and "William".
        block_grams = set(_qgrams(fn)) | set(_qgrams(ln)) | {f"#{fn_canon}"}
        if self.dob_in_block_key and ymd:
            # DOB tokens make the LSH key far more selective (fewer "John Smith"
            # collisions) while a single-component DOB error only removes a
            # few of the shared tokens.
            y, m, d = ymd
            block_grams |= {f"@y{y}", f"@md{min(m, d)}-{max(m, d)}", f"@ym{y}-{m}", f"@yd{y}-{d}"}
        return EncodedRecord(
            rid=rid,
            source=source,
            fn=self.bloom("fn", ng(fn)) if fn and not initial else 0,
            ln=self.bloom("ln", ng(ln)) if ln else 0,
            ln_tok=self.token("lnt", ln),
            fn_as_ln=self.bloom("ln", ng(fn)) if fn and not initial else 0,
            fn_canon=self.token("fnc", fn_canon) if fn and not initial else None,
            fn_initial=self.token("fni", fn[:1]) if fn else None,
            sex=self.token("sex", sx),
            dob=dob_tok,
            pc=self.bloom("pc", _qgrams(pc)) if pc else 0,
            pc_out=self.token("pco", pc_out),
            phone=self.token("ph", ph),
            block_bits=self.bloom("blk", sorted(block_grams), BLOCK_BITS) if (fn or ln) else 0,
        )


@dataclass(slots=True)
class EncodedRecord:
    rid: str
    source: str
    fn: int
    ln: int
    ln_tok: bytes | None
    fn_as_ln: int
    fn_canon: bytes | None
    fn_initial: bytes | None
    sex: bytes | None
    dob: dict
    pc: int
    pc_out: bytes | None
    phone: bytes | None
    block_bits: int


def dice(a: int, b: int) -> float | None:
    """Dice coefficient of two Bloom filters; None if either is empty (missing)."""
    if not a or not b:
        return None
    na, nb = a.bit_count(), b.bit_count()
    return 2.0 * (a & b).bit_count() / (na + nb)


def set_bits(x: int) -> list[int]:
    out, i = [], 0
    while x:
        if x & 1:
            out.append(i)
        x >>= 1
        i += 1
    return out
