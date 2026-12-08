"""Reproducible benchmark. Writes results/benchmark.json, results/BENCHMARK.md and charts.

    python scripts/benchmark.py            # full run (~5-8 min on a laptop)
    python scripts/benchmark.py --quick    # smaller sizes (~1 min)

Every number in docs/INTERVIEW_PLAYBOOK.md comes from this script's output.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
from dataclasses import asdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from patientmatch import compare as cmp_mod  # noqa: E402
from patientmatch.blocking import BlockingConfig, candidate_pairs  # noqa: E402
from patientmatch.encoding import Encoder  # noqa: E402
from patientmatch.engine import (OnlineIndex, ResolverConfig, encode_all,  # noqa: E402
                                 legacy_exact_match, resolve)
from patientmatch.evaluate import (bcubed, blocking_quality, duplicate_reduction,  # noqa: E402
                                   pairwise)
from patientmatch.synth import generate  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "results")

# Versions, reconstructed from docs/DECISION_LOG.md
VERSIONS = {
    "v1 prototype": dict(
        encoder=dict(name_unigrams=False, dob_in_block_key=False),
        name_cuts=(0.6, 0.8, 0.95),
        cfg=dict(clustering="components", twin_guard=False,
                 blocking=BlockingConfig(bands=20, rows=4, use_exact_blocks=False, max_block=300))),
    "v2 blocking": dict(
        encoder=dict(name_unigrams=False, dob_in_block_key=True),
        name_cuts=(0.6, 0.8, 0.95),
        cfg=dict(clustering="components", twin_guard=False, blocking=BlockingConfig(max_block=300))),
    "v3 final": dict(
        encoder=dict(), name_cuts=(0.45, 0.7, 0.9),
        cfg=dict(clustering="avg_link", twin_guard=True, blocking=BlockingConfig())),
}


def run_version(recs, truth, spec):
    old = cmp_mod.NAME_CUTS
    cmp_mod.NAME_CUTS = spec["name_cuts"]
    try:
        res = resolve(recs, ResolverConfig(**spec["cfg"]), encoder=Encoder(**spec["encoder"]))
    finally:
        cmp_mod.NAME_CUTS = old
    return res, summarize(res.labels, truth, res)


def summarize(labels, truth, res=None):
    pw, dr, b3 = pairwise(labels, truth), duplicate_reduction(labels, truth), bcubed(labels, truth)
    out = {"precision": pw["precision"], "recall": pw["recall"], "f1": pw["f1"],
           "false_merges_pairs": pw["fp"], "duplicate_reduction": dr["duplicate_reduction"],
           "overmerged_clusters": dr["overmerged_clusters"],
           "people_in_overmerges": dr["people_affected_by_overmerge"], **b3}
    if res is not None:
        bq = blocking_quality(res.pairs, truth)
        rq = res.review_queue
        out.update(candidate_pairs=bq["candidate_pairs"], pair_completeness=bq["pair_completeness"],
                   review_queue=len(rq), review_queue_true=sum(truth[a] == truth[b] for a, b, _ in rq),
                   seconds=res.timings["total_s"])
    return out


def human_review(res, truth):
    """Simulate a records clerk who reviews the queue (oracle = ground truth)."""
    from patientmatch.cluster import _DSU
    n = len(truth)
    dsu = _DSU(n)
    for i, l in enumerate(res.labels):
        dsu.union(l, i)
    for a, b, _ in res.review_queue:
        if truth[a] == truth[b]:
            dsu.union(a, b)
    labels = [dsu.find(i) for i in range(n)]
    return summarize(labels, truth)


def online_bench(people, seed=21):
    recs = generate(people, seed=seed)
    truth = [r.entity_id for r in recs]
    rng = random.Random(seed)
    idx = list(range(len(recs)))
    rng.shuffle(idx)
    cut = int(0.9 * len(idx))
    train, test = [recs[i] for i in idx[:cut]], [recs[i] for i in idx[cut:]]
    res = resolve(train)
    oi = OnlineIndex(res.model)
    t0 = time.perf_counter()
    for r, l in zip(train, [train[i].entity_id for i in range(len(train))]):
        oi.add(asdict(r), l)  # cluster id = true entity, to score retrieval cleanly
    build_s = time.perf_counter() - t0
    known = {r.entity_id for r in train}
    lat, hit, should, auto_ok, auto_bad, n_auto = [], 0, 0, 0, 0, 0
    for r in test:
        t = time.perf_counter()
        c = oi.match(asdict(r))
        lat.append((time.perf_counter() - t) * 1000)
        if r.entity_id in known:
            should += 1
            if c and c[0]["cluster_id"] == r.entity_id:
                hit += 1
        if c and c[0]["probability"] >= 0.95:
            n_auto += 1
            if c[0]["cluster_id"] == r.entity_id:
                auto_ok += 1
            else:
                auto_bad += 1
    lat.sort()
    return {"index_records": len(train), "queries": len(test), "index_build_s": build_s,
            "top1_recall_for_known_patients": hit / should if should else None,
            "auto_match_precision": auto_ok / n_auto if n_auto else None,
            "auto_match_rate": n_auto / len(test),
            "latency_ms_p50": lat[len(lat) // 2], "latency_ms_p99": lat[int(0.99 * len(lat))],
            "single_core_qps": 1000 / statistics.mean(lat)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    people = 3000 if a.quick else 10_000
    R: dict = {"meta": {"python": platform.python_version(), "machine": platform.machine(),
                        "processor": platform.processor() or "n/a", "people": people,
                        "noise": 0.5, "seed": 7, "date": time.strftime("%Y-%m-%d")}}

    print("== headline / version history")
    recs = generate(people, 0.5, 7)
    truth = [r.entity_id for r in recs]
    R["meta"]["records"] = len(recs)
    R["versions"] = {"legacy exact-match": summarize(legacy_exact_match(recs), truth)}
    final = None
    for name, spec in VERSIONS.items():
        res, s = run_version(recs, truth, spec)
        R["versions"][name] = s
        print(f"  {name:20s} P={s['precision']:.4f} R={s['recall']:.4f} pairs={s['candidate_pairs']}")
        final = res
    R["after_human_review"] = human_review(final, truth)

    print("== ablations on v3")
    R["ablations"] = {}
    for label, change in [("no twin guard", dict(twin_guard=False)),
                          ("connected components instead of avg-link", dict(clustering="components")),
                          ("no exact blocks (LSH + DOB blocks only)",
                           dict(blocking=BlockingConfig(use_exact_blocks=False))),
                          ("no LSH (exact blocks only)", dict(blocking=BlockingConfig(use_lsh=False)))]:
        res = resolve(recs, ResolverConfig(**change))
        R["ablations"][label] = summarize(res.labels, truth, res)

    print("== threshold sweep")
    R["threshold_sweep"] = []
    for th in (0.5, 0.8, 0.9, 0.95, 0.99, 0.999):
        res = resolve(recs, ResolverConfig(auto_merge=th, review_low=min(0.5, th - 0.01)), model=final.model)
        s = summarize(res.labels, truth, res)
        R["threshold_sweep"].append({"auto_merge": th, **{k: s[k] for k in ("precision", "recall", "review_queue")}})

    print("== blocking trade-off")
    enc = encode_all(recs, Encoder())
    R["blocking_curve"] = []
    for b, r in ((20, 4), (30, 5), (50, 6), (80, 8), (120, 9), (150, 10)):
        pairs, _ = candidate_pairs(enc, BlockingConfig(bands=b, rows=r, max_block=300))
        q = blocking_quality(pairs, truth)
        R["blocking_curve"].append({"bands": b, "rows": r, "candidate_pairs": q["candidate_pairs"],
                                    "pair_completeness": q["pair_completeness"]})

    print("== noise sweep")
    R["noise_sweep"] = []
    for nz in (0.25, 0.5, 0.75, 1.0):
        rs = generate(people // 2, nz, 9)
        tr = [r.entity_id for r in rs]
        R["noise_sweep"].append({"noise": nz, "legacy": summarize(legacy_exact_match(rs), tr),
                                 "engine": summarize(resolve(rs).labels, tr)})

    print("== scale")
    R["scale"] = []
    for p in ((1000, 3000) if a.quick else (2500, 10_000, 25_000, 50_000)):
        rs = generate(p, 0.5, 13)
        res = resolve(rs)
        R["scale"].append({"people": p, "records": len(rs), "candidate_pairs": len(res.pairs),
                           "seconds": res.timings["total_s"], "timings": res.timings,
                           "records_per_s": len(rs) / res.timings["total_s"],
                           "f1": pairwise(res.labels, [r.entity_id for r in rs])["f1"]})
        print(f"  {p} people: {res.timings['total_s']:.1f}s")

    print("== online")
    R["online"] = online_bench(3000 if a.quick else 10_000)

    with open(os.path.join(OUT, "benchmark.json"), "w") as f:
        json.dump(R, f, indent=2)
    write_markdown(R)
    try:
        make_charts(R)
    except ImportError:
        print("matplotlib not installed - skipping charts")
    print("wrote results/")


def pct(x):
    return f"{100 * x:.2f}%"


def write_markdown(R):
    m = R["meta"]
    L = [f"# Benchmark results\n",
         f"Generated {m['date']} by `scripts/benchmark.py` on Python {m['python']} / {m['machine']}, "
         f"single process. Synthetic data: {m['people']:,} people -> {m['records']:,} records, "
         f"noise={m['noise']}, seed={m['seed']}. **All data is synthetic; see docs/DESIGN.md for what that does and "
         f"does not prove.**\n",
         "## Version history (same dataset)\n",
         "| version | precision | recall | F1 | duplicates removed | over-merged clusters | candidate pairs | pair completeness | review queue | time |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, s in R["versions"].items():
        L.append(f"| {k} | {pct(s['precision'])} | {pct(s['recall'])} | {pct(s['f1'])} | "
                 f"{pct(s['duplicate_reduction'])} | {s['overmerged_clusters']} | "
                 f"{s.get('candidate_pairs', '-'):,} | {pct(s['pair_completeness']) if 'pair_completeness' in s else '-'} | "
                 f"{s.get('review_queue', '-')} | {s['seconds']:.1f}s |" if "seconds" in s else
                 f"| {k} | {pct(s['precision'])} | {pct(s['recall'])} | {pct(s['f1'])} | "
                 f"{pct(s['duplicate_reduction'])} | {s['overmerged_clusters']} | - | - | - | - |")
    h = R["after_human_review"]
    v3 = R["versions"]["v3 final"]
    L += ["", f"**v3 + clerical review of the queue** (simulated reviewer, {v3['review_queue']} pairs, "
          f"{v3['review_queue_true']} of them true matches): precision {pct(h['precision'])}, recall {pct(h['recall'])}, "
          f"duplicates removed {pct(h['duplicate_reduction'])}.\n",
          "## Ablations (remove one v3 component at a time)\n",
          "| change | precision | recall | F1 | over-merged clusters | candidate pairs | review queue |",
          "|---|---|---|---|---|---|---|",
          f"| v3 final (reference) | {pct(v3['precision'])} | {pct(v3['recall'])} | {pct(v3['f1'])} | {v3['overmerged_clusters']} | {v3['candidate_pairs']:,} | {v3['review_queue']} |"]
    for k, s in R["ablations"].items():
        L.append(f"| {k} | {pct(s['precision'])} | {pct(s['recall'])} | {pct(s['f1'])} | {s['overmerged_clusters']} | {s['candidate_pairs']:,} | {s['review_queue']} |")
    L += ["", "## Auto-merge threshold sweep (v3 model)\n", "| auto-merge threshold | precision | recall | review queue |", "|---|---|---|---|"]
    for t in R["threshold_sweep"]:
        L.append(f"| {t['auto_merge']} | {pct(t['precision'])} | {pct(t['recall'])} | {t['review_queue']} |")
    L += ["", "## Blocking trade-off (MinHash-LSH bands x rows, plus exact blocks)\n",
          "| bands x rows | candidate pairs | pair completeness |", "|---|---|---|"]
    for b in R["blocking_curve"]:
        L.append(f"| {b['bands']} x {b['rows']} | {b['candidate_pairs']:,} | {pct(b['pair_completeness'])} |")
    L += ["", "## Robustness to data quality\n", "| noise | legacy precision | legacy recall | engine precision | engine recall |", "|---|---|---|---|---|"]
    for n in R["noise_sweep"]:
        L.append(f"| {n['noise']} | {pct(n['legacy']['precision'])} | {pct(n['legacy']['recall'])} | "
                 f"{pct(n['engine']['precision'])} | {pct(n['engine']['recall'])} |")
    L += ["", "## Batch scale (single core, pure Python + NumPy)\n", "| people | records | candidate pairs | seconds | records/s | F1 |", "|---|---|---|---|---|---|"]
    for s in R["scale"]:
        L.append(f"| {s['people']:,} | {s['records']:,} | {s['candidate_pairs']:,} | {s['seconds']:.1f} | {s['records_per_s']:,.0f} | {pct(s['f1'])} |")
    o = R["online"]
    L += ["", "## Online matching (new patient at registration)\n",
          f"Index of {o['index_records']:,} records, {o['queries']:,} held-out queries, one core:\n",
          f"- top-1 candidate is the right patient: {pct(o['top1_recall_for_known_patients'])} (of queries whose patient is already indexed)",
          f"- auto-match rate: {pct(o['auto_match_rate'])}, auto-match precision: {pct(o['auto_match_precision'])}",
          f"- latency p50 {o['latency_ms_p50']:.2f} ms, p99 {o['latency_ms_p99']:.2f} ms -> ~{o['single_core_qps']:,.0f} queries/s per core",
          ""]
    with open(os.path.join(OUT, "BENCHMARK.md"), "w") as f:
        f.write("\n".join(L))


def make_charts(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    S1, S2 = "#257de0", "#f47230"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False})

    # 1. version history: precision & recall
    names = list(R["versions"])
    P = [R["versions"][n]["precision"] * 100 for n in names]
    Rc = [R["versions"][n]["recall"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(names))
    w = 0.36
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], P, w, color=S1, label="precision")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], Rc, w, color=S2, label="recall")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xticks(list(x), names)
    ax.set_ylim(0, 110)
    ax.set_ylabel("% of record pairs")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Each iteration, same data: precision and recall", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "versions.png"), dpi=160)
    plt.close(fig)

    # 2. threshold sweep
    t = R["threshold_sweep"]
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = [str(r["auto_merge"]) for r in t]
    ax.plot(xs, [r["precision"] * 100 for r in t], color=S1, lw=2, marker="o", ms=5)
    ax.plot(xs, [r["recall"] * 100 for r in t], color=S2, lw=2, marker="o", ms=5)
    ax.text(len(xs) - 1 + 0.1, t[-1]["precision"] * 100, "precision", color=INK, va="center")
    ax.text(len(xs) - 1 + 0.1, t[-1]["recall"] * 100, "recall", color=INK, va="center")
    ax.set_xlim(-0.3, len(xs) + 0.3)
    ax.set_xlabel("auto-merge threshold (posterior probability)")
    ax.set_ylabel("%")
    ax.yaxis.grid(True, color=GRID)
    ax.set_title("Auto-merge threshold: precision vs recall", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "threshold_sweep.png"), dpi=160)
    plt.close(fig)

    # 3. noise robustness (F1)
    ns = R["noise_sweep"]
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = [n["noise"] for n in ns]
    ax.plot(xs, [n["engine"]["f1"] * 100 for n in ns], color=S1, lw=2, marker="o", ms=5)
    ax.plot(xs, [n["legacy"]["f1"] * 100 for n in ns], color=S2, lw=2, marker="o", ms=5)
    ax.text(xs[-1] + 0.03, ns[-1]["engine"]["f1"] * 100, "engine", color=INK, va="center")
    ax.text(xs[-1] + 0.03, ns[-1]["legacy"]["f1"] * 100, "legacy exact-match", color=INK, va="center")
    ax.set_xlim(0.2, 1.3)
    ax.set_ylim(0, 105)
    ax.set_xlabel("noise level in source data (0.5 = default benchmark)")
    ax.set_ylabel("F1 %")
    ax.yaxis.grid(True, color=GRID)
    ax.set_title("Accuracy as data quality degrades", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "noise_robustness.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
