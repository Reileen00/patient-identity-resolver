"""Turn a candidate pair of encoded records into a discrete comparison vector.

Each field gets an agreement *level* (0 = disagree ... higher = stronger
agreement) or None when either side is missing. Missing is NOT treated as
disagreement - a billing system that never captures phone numbers shouldn't
count as evidence against a match.
"""
from __future__ import annotations

from .encoding import EncodedRecord, dice

# field name -> number of levels (used by the EM model)
FIELDS: dict[str, int] = {
    "first": 4,     # 0 diff | 1 similar | 2 very similar / initial match | 3 exact or nickname
    "last": 4,      # 0 diff | 1 similar | 2 very similar | 3 exact
    "dob": 4,       # 0 diff | 1 two of y/m/d agree | 2 day-month swap | 3 exact
    "sex": 2,
    "postcode": 3,  # 0 diff | 1 same outward/area | 2 exact
    "phone": 2,
}
FIELD_NAMES = tuple(FIELDS)

# Dice cut-offs for name agreement levels 1/2/3. Level 0 (< 0.45) means "clearly
# different names" and is what the twin guard keys on - see engine.apply_guards
# and docs/DECISION_LOG.md (D5) for how these were chosen.
NAME_CUTS = (0.45, 0.7, 0.9)


def _level(sim: float | None, cuts=(0.6, 0.8, 0.95)) -> int | None:
    if sim is None:
        return None
    lvl = 0
    for c in cuts:
        if sim >= c:
            lvl += 1
    return lvl


def compare(a: EncodedRecord, b: EncodedRecord) -> tuple:
    # --- names, with first/last swap detection ---
    fn_sim = dice(a.fn, b.fn)
    ln_sim = dice(a.ln, b.ln)
    swap_sim = None
    if a.fn and b.ln and a.ln and b.fn:
        s1, s2 = dice(a.fn_as_ln, b.ln), dice(a.ln, b.fn_as_ln)
        swap_sim = min(s1, s2) if s1 is not None and s2 is not None else None
    if swap_sim is not None and swap_sim > 0.8 and (fn_sim or 0) < NAME_CUTS[0]:
        first, last = 3, 3
    else:
        if a.fn_canon is not None and a.fn_canon == b.fn_canon:
            first = 3
        elif (not a.fn or not b.fn) and a.fn_initial and b.fn_initial:
            # one side recorded only an initial: weak evidence either way
            first = 2 if a.fn_initial == b.fn_initial else 0
        else:
            first = _level(fn_sim, NAME_CUTS)
        last = _level(ln_sim, NAME_CUTS)

    # --- date of birth ---
    if not a.dob or not b.dob:
        dob = None
    elif a.dob["full"] == b.dob["full"]:
        dob = 3
    elif a.dob["md_sorted"] == b.dob["md_sorted"]:
        dob = 2
    else:
        agree = sum(a.dob[k] == b.dob[k] for k in ("y", "m", "d"))
        dob = 1 if agree >= 2 else 0

    sex = None if not a.sex or not b.sex else int(a.sex == b.sex)

    pc_sim = dice(a.pc, b.pc)
    if pc_sim is None:
        postcode = None
    elif pc_sim > 0.99:
        postcode = 2
    elif a.pc_out is not None and a.pc_out == b.pc_out:
        postcode = 1
    else:
        postcode = 0

    phone = None if not a.phone or not b.phone else int(a.phone == b.phone)
    return (first, last, dob, sex, postcode, phone)
