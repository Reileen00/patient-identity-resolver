"""Back-of-envelope business-impact model.

    python scripts/impact_model.py --records 2000000 --dup-rate 0.08 \
        --cost-per-duplicate 50 --review-cost 4

Every default below is a PLACEHOLDER ASSUMPTION, not a sourced fact. Replace
them with your organisation's numbers (finance, HIM/records team) before you
quote a figure. In an interview, show the formula and the assumptions - that
is more credible than a single big number.
"""
import argparse
import json
import os

HERE = os.path.dirname(__file__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=int, default=2_000_000, help="patient records across systems")
    ap.add_argument("--dup-rate", type=float, default=0.08, help="share of records that are redundant duplicates (ASSUMPTION)")
    ap.add_argument("--cost-per-duplicate", type=float, default=50.0,
                    help="annual cost of one unresolved duplicate: repeat tests, denied claims, manual work (ASSUMPTION)")
    ap.add_argument("--review-cost", type=float, default=4.0, help="cost of one clerical review decision (ASSUMPTION)")
    ap.add_argument("--benchmark", default=os.path.join(HERE, "..", "results", "benchmark.json"))
    a = ap.parse_args()

    R = json.load(open(a.benchmark))
    legacy = R["versions"]["legacy exact-match"]["duplicate_reduction"]
    v3 = R["versions"]["v3 final"]
    engine = v3["duplicate_reduction"]
    review_per_record = v3["review_queue"] / R["meta"]["records"]

    dups = a.records * a.dup_rate
    extra_resolved = dups * (engine - legacy)
    gross = extra_resolved * a.cost_per_duplicate
    review = a.records * review_per_record * a.review_cost
    print(f"duplicates in estate           : {dups:,.0f}  (records x dup-rate)")
    print(f"resolved by legacy / engine    : {legacy:.1%} / {engine:.1%}  (from synthetic benchmark)")
    print(f"extra duplicates resolved      : {extra_resolved:,.0f}")
    print(f"gross annual saving            : {gross:,.0f}  (x cost-per-duplicate)")
    print(f"one-off clerical review cost   : {review:,.0f}  ({review_per_record:.3f} reviews/record x review-cost)")
    print(f"first-year net                 : {gross - review:,.0f}")
    print("\nAll inputs except the two resolution rates are assumptions - replace them before quoting.")


if __name__ == "__main__":
    main()
