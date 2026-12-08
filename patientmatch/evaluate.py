"""Metrics. Uses ground truth from the synthetic generator only."""
from __future__ import annotations

from collections import Counter, defaultdict


def _c2(n: int) -> int:
    return n * (n - 1) // 2


def pairwise(pred: list[int], truth: list[int]) -> dict:
    """Pairwise precision/recall/F1 of a clustering against ground truth."""
    cells = Counter(zip(pred, truth))
    tp = sum(_c2(c) for c in cells.values())
    pp = sum(_c2(c) for c in Counter(pred).values())
    ap = sum(_c2(c) for c in Counter(truth).values())
    p = tp / pp if pp else 1.0
    r = tp / ap if ap else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": pp - tp, "fn": ap - tp}


def bcubed(pred: list[int], truth: list[int]) -> dict:
    pc, tc = defaultdict(list), defaultdict(list)
    for i, (p, t) in enumerate(zip(pred, truth)):
        pc[p].append(i)
        tc[t].append(i)
    cells = Counter(zip(pred, truth))
    n = len(pred)
    prec = sum(cells[(pred[i], truth[i])] / len(pc[pred[i]]) for i in range(n)) / n
    rec = sum(cells[(pred[i], truth[i])] / len(tc[truth[i]]) for i in range(n)) / n
    return {"b3_precision": prec, "b3_recall": rec, "b3_f1": 2 * prec * rec / (prec + rec)}


def duplicate_reduction(pred: list[int], truth: list[int]) -> dict:
    """How many redundant records remain, vs. the raw data.

    redundant records = records - distinct entities. A perfect resolver
    removes all of them. Over-merges are counted separately because
    removing a 'duplicate' by merging two real people is not a win.
    """
    n = len(truth)
    entities = len(set(truth))
    before = n - entities
    # count per truth entity how many predicted clusters it is split across
    split = defaultdict(set)
    for p, t in zip(pred, truth):
        split[t].add(p)
    remaining = sum(len(s) - 1 for s in split.values())
    # over-merged clusters: predicted clusters containing >1 entity
    mixed = defaultdict(set)
    for p, t in zip(pred, truth):
        mixed[p].add(t)
    overmerged_clusters = sum(1 for s in mixed.values() if len(s) > 1)
    entities_in_overmerge = sum(len(s) for s in mixed.values() if len(s) > 1)
    return {
        "redundant_before": before,
        "redundant_after": remaining,
        "duplicate_reduction": 1 - remaining / before if before else 1.0,
        "overmerged_clusters": overmerged_clusters,
        "people_affected_by_overmerge": entities_in_overmerge,
    }


def blocking_quality(pairs: set[tuple[int, int]], truth: list[int]) -> dict:
    by_e = defaultdict(list)
    for i, t in enumerate(truth):
        by_e[t].append(i)
    true_pairs = sum(_c2(len(v)) for v in by_e.values())
    found = sum(1 for a, b in pairs if truth[a] == truth[b])
    n = len(truth)
    return {
        "candidate_pairs": len(pairs),
        "pair_completeness": found / true_pairs if true_pairs else 1.0,
        "reduction_ratio": 1 - len(pairs) / _c2(n),
        "true_pairs": true_pairs,
    }
