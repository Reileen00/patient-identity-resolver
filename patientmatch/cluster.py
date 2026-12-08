"""Turn scored pairs into patient clusters (one cluster = one golden record).

Naive approach: connected components over every edge above threshold.
Failure mode: *chaining*. A~B and B~C merge A and C even if A and C are
obviously different people (twin A - shared-address record B - twin C).
In a hospital, an over-merge is far worse than a missed merge: it puts one
patient's allergies on another patient's chart.

Fix used here: greedy constrained average-linkage. Edges are processed from
strongest to weakest; two clusters merge only if the AVERAGE posterior over
all cross-cluster record pairs clears `link_threshold` (unscored pairs count
as 0). One strong bridge edge can no longer glue two people together.
"""
from __future__ import annotations

from collections import defaultdict


class _DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra
        return ra


def connected_components(n: int, scored: dict[tuple[int, int], float], threshold: float) -> list[int]:
    dsu = _DSU(n)
    for (a, b), p in scored.items():
        if p >= threshold:
            dsu.union(a, b)
    return [dsu.find(i) for i in range(n)]


def average_linkage(n: int, scored: dict[tuple[int, int], float], threshold: float,
                    link_threshold: float = 0.5, max_cluster: int = 25) -> list[int]:
    dsu = _DSU(n)
    members: dict[int, list[int]] = {i: [i] for i in range(n)}

    def score(a: int, b: int) -> float:
        return scored.get((a, b) if a < b else (b, a), 0.0)

    edges = sorted(((p, a, b) for (a, b), p in scored.items() if p >= threshold), reverse=True)
    for p, a, b in edges:
        ra, rb = dsu.find(a), dsu.find(b)
        if ra == rb:
            continue
        A, B = members[ra], members[rb]
        if len(A) + len(B) > max_cluster:
            continue
        if len(A) * len(B) > 1:
            avg = sum(score(x, y) for x in A for y in B) / (len(A) * len(B))
            if avg < link_threshold:
                continue
        root = dsu.union(ra, rb)
        other = rb if root == ra else ra
        members[root] = A + B if root == ra else B + A
        del members[other]
    return [dsu.find(i) for i in range(n)]


def clusters_from_labels(labels: list[int]) -> dict[int, list[int]]:
    out: dict[int, list[int]] = defaultdict(list)
    for i, l in enumerate(labels):
        out[l].append(i)
    return out
