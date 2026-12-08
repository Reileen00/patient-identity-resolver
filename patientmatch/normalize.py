"""Field normalisation: the boring step that wins most of the accuracy."""
from __future__ import annotations

import re
import unicodedata
from datetime import date

# Intentionally a SUBSET of synth.GEN_NICKNAMES (e.g. no Ted->Edward, Liam->William,
# Kit->Christopher, Peggy->Margaret, Dick->Richard, Sandy->Alexander) so the
# benchmark measures how the engine copes with nicknames it has never seen.
NICKNAMES = {
    "bill": "william", "will": "william", "billy": "william",
    "bob": "robert", "rob": "robert", "bobby": "robert", "robbie": "robert",
    "rick": "richard", "rich": "richard",
    "jim": "james", "jimmy": "james", "jamie": "james",
    "jack": "john", "johnny": "john",
    "mike": "michael", "mikey": "michael",
    "joe": "joseph", "joey": "joseph",
    "tom": "thomas", "tommy": "thomas",
    "charlie": "charles", "chuck": "charles",
    "chris": "christopher",
    "dan": "daniel", "danny": "daniel",
    "matt": "matthew", "tony": "anthony", "steve": "steven",
    "andy": "andrew", "ed": "edward", "eddie": "edward",
    "alex": "alexander", "nick": "nicholas", "ben": "benjamin", "sam": "samuel",
    "liz": "elizabeth", "beth": "elizabeth", "betty": "elizabeth",
    "maggie": "margaret", "meg": "margaret",
    "pat": "patricia", "patty": "patricia",
    "jen": "jennifer", "jenny": "jennifer",
    "kate": "katherine", "katie": "katherine", "kathy": "katherine",
    "becky": "rebecca", "vicky": "victoria",
    "debbie": "deborah", "sue": "susan", "kim": "kimberly",
}

_NON_ALPHA = re.compile(r"[^a-z]")


def clean_name(s: str) -> str:
    """"  Müller-O'Brien " -> "mullerobrien": lowercase ASCII letters only."""
    if not s:
        return ""
    s = s.strip().lower()
    for a, b in (("ß", "ss"), ("ł", "l"), ("ø", "o"), ("æ", "ae"), ("œ", "oe")):
        s = s.replace(a, b)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return _NON_ALPHA.sub("", s)


def canonical_first(name: str) -> str:
    n = clean_name(name)
    return NICKNAMES.get(n, n)


def is_initial(name: str) -> bool:
    return len(clean_name(name)) == 1


_DATE_PATTERNS = (
    (re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$"), ("y", "m", "d")),
    (re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$"), ("d", "m", "y")),
    (re.compile(r"^(\d{4})(\d{2})(\d{2})$"), ("y", "m", "d")),
    (re.compile(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})$"), ("d", "m", "y")),
)


def parse_dob(s: str) -> tuple[int, int, int] | None:
    """Return (year, month, day) or None. Tolerates impossible dates (keeps parts)."""
    s = (s or "").strip()
    for rx, order in _DATE_PATTERNS:
        m = rx.match(s)
        if m:
            parts = dict(zip(order, map(int, m.groups())))
            return parts["y"], parts["m"], parts["d"]
    return None


def clean_postcode(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def postcode_outward(s: str) -> str:
    """UK 'SW1 4AB' -> 'SW1'; numeric EU codes -> first 3 digits."""
    raw = (s or "").strip().upper()
    if not raw:
        return ""
    if raw[0].isalpha() and " " in raw:
        return raw.split()[0]
    c = clean_postcode(raw)
    return c[:3]


def clean_phone(s: str) -> str:
    d = re.sub(r"\D", "", s or "")
    return d[-7:] if len(d) >= 7 else ""


def clean_sex(s: str) -> str:
    s = (s or "").strip().upper()[:1]
    return s if s in ("M", "F") else ""


def valid_date(y: int, m: int, d: int) -> bool:
    try:
        date(y, m, d)
        return True
    except ValueError:
        return False
