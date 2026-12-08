"""Command line entry point:  python -m patientmatch <command> ...

  generate  make a synthetic dataset with ground truth
  resolve   batch-resolve a CSV, write clusters + review queue + model
  explain   show why two records do / don't match
  serve     run the HTTP match service (feature-flagged rollout)
  demo      generate -> baseline vs engine, in one command
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import asdict

from .engine import ResolverConfig, apply_guards, encode_all, legacy_exact_match, resolve
from .encoding import Encoder
from .compare import compare
from .evaluate import bcubed, duplicate_reduction, pairwise
from .model import FSModel
from .synth import generate, load_csv, save_csv


def _fmt(d: dict) -> str:
    return ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items())


def cmd_generate(a):
    recs = generate(a.people, a.noise, a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    save_csv(recs, a.out)
    print(f"wrote {len(recs)} records for {a.people}+ people -> {a.out}")


def cmd_resolve(a):
    recs = load_csv(a.input)
    res = resolve(recs, ResolverConfig(auto_merge=a.auto_merge, review_low=a.review_low))
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "clusters.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record_id", "cluster_id"])
        for r, l in zip(recs, res.labels):
            w.writerow([r.record_id, l])
    with open(os.path.join(a.out_dir, "review_queue.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record_a", "record_b", "probability"])
        for x, y, p in res.review_queue:
            w.writerow([recs[x].record_id, recs[y].record_id, f"{p:.4f}"])
    with open(os.path.join(a.out_dir, "model.json"), "w") as f:
        f.write(res.model.to_json())
    print(f"{len(recs)} records -> {len(set(res.labels))} patients; "
          f"{len(res.review_queue)} pairs for review; {res.timings['total_s']:.1f}s")
    if all(r.entity_id >= 0 for r in recs):
        truth = [r.entity_id for r in recs]
        print("engine  :", _fmt(pairwise(res.labels, truth)))
        print("baseline:", _fmt(pairwise(legacy_exact_match(recs), truth)))


def cmd_explain(a):
    recs = {r.record_id: r for r in load_csv(a.input)}
    model = FSModel.from_json(open(a.model).read())
    enc = encode_all([recs[a.a], recs[a.b]], Encoder())
    v = compare(enc[0], enc[1])
    p = model.posterior(v)
    print(json.dumps({"a": asdict(recs[a.a]), "b": asdict(recs[a.b]), "levels": dict(zip(
        ["first", "last", "dob", "sex", "postcode", "phone"], v)),
        "bits": model.explain(v), "model_probability": round(p, 4),
        "after_guards": round(apply_guards(v, p), 4)}, indent=2, default=str))


def cmd_serve(a):
    from .service import Flags, MatchService, serve
    recs = load_csv(a.data)
    model = FSModel.from_json(open(a.model).read())
    clusters = {}
    if a.clusters:
        with open(a.clusters) as f:
            clusters = {row["record_id"]: int(row["cluster_id"]) for row in csv.DictReader(f)}
    svc = MatchService(model, Flags(mode=a.mode, canary_pct=a.canary_pct), shadow_log=a.shadow_log)
    svc.load([asdict(r) for r in recs], [clusters.get(r.record_id, i) for i, r in enumerate(recs)])
    serve(svc, a.host, a.port)


def cmd_demo(a):
    recs = generate(a.people, a.noise, a.seed)
    truth = [r.entity_id for r in recs]
    print(f"{len(recs)} records, {len(set(truth))} real people, noise={a.noise}\n")
    base = legacy_exact_match(recs)
    res = resolve(recs)
    for name, lab in (("legacy exact-match", base), ("engine", res.labels)):
        pw, dr, b3 = pairwise(lab, truth), duplicate_reduction(lab, truth), bcubed(lab, truth)
        print(f"{name:20s} precision={pw['precision']:.4f} recall={pw['recall']:.4f} f1={pw['f1']:.4f} "
              f"dup_reduction={dr['duplicate_reduction']:.1%} over-merged={dr['overmerged_clusters']}")
    print(f"\nreview queue: {len(res.review_queue)} pairs; timings: "
          + ", ".join(f"{k}={v:.1f}s" for k, v in res.timings.items()))


def main(argv=None):
    p = argparse.ArgumentParser(prog="patientmatch")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate"); g.set_defaults(fn=cmd_generate)
    g.add_argument("--people", type=int, default=10_000)
    g.add_argument("--noise", type=float, default=0.5)
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--out", default="data/records.csv")

    r = sub.add_parser("resolve"); r.set_defaults(fn=cmd_resolve)
    r.add_argument("--input", default="data/records.csv")
    r.add_argument("--out-dir", default="out")
    r.add_argument("--auto-merge", type=float, default=0.95)
    r.add_argument("--review-low", type=float, default=0.50)

    e = sub.add_parser("explain"); e.set_defaults(fn=cmd_explain)
    e.add_argument("a"); e.add_argument("b")
    e.add_argument("--input", default="data/records.csv")
    e.add_argument("--model", default="out/model.json")

    s = sub.add_parser("serve"); s.set_defaults(fn=cmd_serve)
    s.add_argument("--data", default="data/records.csv")
    s.add_argument("--clusters", default="out/clusters.csv")
    s.add_argument("--model", default="out/model.json")
    s.add_argument("--mode", default="shadow", choices=["legacy", "shadow", "canary", "enforce"])
    s.add_argument("--canary-pct", type=int, default=10)
    s.add_argument("--shadow-log", default="out/shadow_disagreements.jsonl")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8080)

    d = sub.add_parser("demo"); d.set_defaults(fn=cmd_demo)
    d.add_argument("--people", type=int, default=5_000)
    d.add_argument("--noise", type=float, default=0.5)
    d.add_argument("--seed", type=int, default=7)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
