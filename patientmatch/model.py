"""Unsupervised Fellegi-Sunter match model, fitted with EM.

Why unsupervised: in healthcare you rarely have thousands of labelled
match/non-match pairs on day one, and labelling requires clinical-records
staff. EM learns, per field and level:
    m = P(level | records are the same person)
    u = P(level | records are different people)
from the *unlabelled* candidate pairs, plus the prior lambda = P(match).

A pair's match weight is sum(log2(m/u)) over non-missing fields; its
posterior P(match) follows from the weight and lambda. Every decision is
therefore explainable field by field - a requirement for clinical audit.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field

from .compare import FIELD_NAMES, FIELDS

EPS = 1e-6


@dataclass
class FSModel:
    m: dict[str, list[float]] = field(default_factory=dict)
    u: dict[str, list[float]] = field(default_factory=dict)
    lam: float = 0.1
    iterations: int = 0

    # ------------------------------------------------------------------ fit
    @classmethod
    def initial(cls) -> "FSModel":
        m, u = {}, {}
        for f, n in FIELDS.items():
            # m skewed to top level, u skewed to level 0
            m[f] = _norm([0.05] + [0.1] * (n - 2) + [0.8]) if n > 2 else [0.1, 0.9]
            u[f] = _norm([0.85] + [0.1] * (n - 2) + [0.05]) if n > 2 else [0.5, 0.5]
        return cls(m, u, 0.1)

    def fit(self, vectors: list[tuple], max_iter: int = 50, tol: float = 1e-5) -> "FSModel":
        patterns = Counter(vectors)  # compress: many pairs share a vector
        items = list(patterns.items())
        total = sum(patterns.values())
        for it in range(max_iter):
            m_acc = {f: [EPS] * n for f, n in FIELDS.items()}
            u_acc = {f: [EPS] * n for f, n in FIELDS.items()}
            g_sum = 0.0
            for vec, cnt in items:
                g = self.posterior(vec)
                g_sum += g * cnt
                for f, lvl in zip(FIELD_NAMES, vec):
                    if lvl is None:
                        continue
                    m_acc[f][lvl] += g * cnt
                    u_acc[f][lvl] += (1 - g) * cnt
            new_lam = g_sum / total
            new_m = {f: _norm(v) for f, v in m_acc.items()}
            new_u = {f: _norm(v) for f, v in u_acc.items()}
            delta = abs(new_lam - self.lam) + max(
                abs(a - b) for f in FIELDS for a, b in zip(new_m[f], self.m[f]))
            self.m, self.u, self.lam = new_m, new_u, min(max(new_lam, EPS), 1 - EPS)
            self.iterations = it + 1
            if delta < tol:
                break
        return self

    # -------------------------------------------------------------- scoring
    def weight(self, vec: tuple) -> float:
        w = 0.0
        for f, lvl in zip(FIELD_NAMES, vec):
            if lvl is not None:
                w += math.log2(self.m[f][lvl] / self.u[f][lvl])
        return w

    def posterior(self, vec: tuple) -> float:
        prior_w = math.log2(self.lam / (1 - self.lam))
        z = self.weight(vec) + prior_w
        if z > 60:
            return 1.0
        if z < -60:
            return 0.0
        return 1.0 / (1.0 + 2.0 ** (-z))

    def explain(self, vec: tuple) -> dict:
        """Per-field contribution in bits - what a records clerk sees."""
        return {f: (None if lvl is None else round(math.log2(self.m[f][lvl] / self.u[f][lvl]), 2))
                for f, lvl in zip(FIELD_NAMES, vec)}

    # ---------------------------------------------------------- persistence
    def to_json(self) -> str:
        return json.dumps({"m": self.m, "u": self.u, "lambda": self.lam,
                           "iterations": self.iterations}, indent=2)

    @classmethod
    def from_json(cls, s: str) -> "FSModel":
        d = json.loads(s)
        return cls(d["m"], d["u"], d["lambda"], d.get("iterations", 0))


def _norm(v: list[float]) -> list[float]:
    t = sum(v)
    return [x / t for x in v]
