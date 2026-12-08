"""Synthetic patient-record generator with ground truth.

Real patient data can't be put in a portfolio, so this module produces a
realistic stand-in: one population of "true" people, each copied into 1-4
records across three source systems (EHR, lab, billing), each with its own
formatting conventions and error profile.

It deliberately includes the cases that break naive matchers:
  * typos, transpositions, dropped diacritics, nicknames (incl. ones the
    normaliser's dictionary does NOT know about)
  * first/last name swaps, surname change after marriage, house moves
  * day/month swaps in dates of birth, missing fields
  * hard negatives: twins (same surname, DOB, address) and parent/child
    pairs (same name, same address, different DOB), plus Zipf-distributed
    names so that "John Smith" collisions are common
"""
from __future__ import annotations

import csv
import random
import unicodedata
from dataclasses import dataclass, asdict, field
from datetime import date, timedelta

FIRST_NAMES_M = [
    "James", "John", "Robert", "Michael", "William", "David", "Richard", "Joseph",
    "Thomas", "Charles", "Christopher", "Daniel", "Matthew", "Anthony", "Mark",
    "Steven", "Andrew", "Joshua", "Kenneth", "Kevin", "Brian", "George", "Edward",
    "Timothy", "Jonathan", "Samuel", "Benjamin", "Patrick", "Alexander", "Nicholas",
    "José", "Luis", "Jürgen", "François", "Søren", "Mateusz", "Giuseppe", "Lars",
    "Henrik", "Pieter", "Raj", "Arjun", "Mohammed", "Ahmed", "Omar", "Kofi",
    "Liam", "Noah", "Oliver", "Elijah", "Lucas", "Mason", "Ethan", "Jacob",
]
FIRST_NAMES_F = [
    "Mary", "Patricia", "Jennifer", "Linda", "Elizabeth", "Barbara", "Susan",
    "Jessica", "Sarah", "Karen", "Margaret", "Nancy", "Lisa", "Betty", "Dorothy",
    "Sandra", "Ashley", "Kimberly", "Emily", "Donna", "Michelle", "Catherine",
    "Rebecca", "Victoria", "Katherine", "Christine", "Deborah", "Rachel", "Samantha",
    "Zoë", "Chloé", "Anaïs", "Björk", "Małgorzata", "Ingrid", "Sofía", "Lucía",
    "Priya", "Ananya", "Fatima", "Aisha", "Amara", "Olivia", "Emma", "Ava",
    "Sophia", "Isabella", "Mia", "Charlotte", "Amelia", "Harper", "Evelyn",
]
SURNAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis",
    "Rodriguez", "Martinez", "Hernandez", "Lopez", "Wilson", "Anderson", "Taylor",
    "Thomas", "Moore", "Jackson", "Martin", "Lee", "Thompson", "White", "Harris",
    "Clark", "Lewis", "Robinson", "Walker", "Young", "Allen", "King", "Wright",
    "Scott", "Green", "Baker", "Adams", "Nelson", "Hill", "Campbell", "Mitchell",
    "Roberts", "Carter", "Phillips", "Evans", "Turner", "Parker", "Collins",
    "Edwards", "Stewart", "Morris", "Murphy", "Cook", "Rogers", "Morgan", "Cooper",
    "Müller", "Schmidt", "Schneider", "Fischer", "Weber", "Meyer", "Wagner",
    "Becker", "Hoffmann", "Schäfer", "Dubois", "Lefèvre", "Moreau", "Laurent",
    "García", "Fernández", "González", "Rossi", "Russo", "Ferrari", "Esposito",
    "Nowak", "Kowalski", "Wiśniewski", "Jensen", "Nielsen", "Hansen", "Johansson",
    "Andersson", "de Vries", "van Dijk", "Bakker", "O'Brien", "O'Connor",
    "McDonald", "MacLeod", "Patel", "Sharma", "Singh", "Khan", "Ali", "Okafor",
    "Mensah", "Nguyen", "Tran", "Kim", "Park", "Chen", "Wang", "Li", "Zhang",
]
# Nicknames used by the generator. The normaliser deliberately only knows a
# subset of these (see normalize.NICKNAMES) so the benchmark isn't rigged.
GEN_NICKNAMES = {
    "William": ["Bill", "Will", "Billy", "Liam"],
    "Robert": ["Bob", "Rob", "Bobby", "Robbie"],
    "Richard": ["Rick", "Dick", "Rich"],
    "James": ["Jim", "Jimmy", "Jamie"],
    "John": ["Jack", "Johnny"],
    "Michael": ["Mike", "Mikey"],
    "Joseph": ["Joe", "Joey"],
    "Thomas": ["Tom", "Tommy"],
    "Charles": ["Charlie", "Chuck"],
    "Christopher": ["Chris", "Kit"],
    "Daniel": ["Dan", "Danny"],
    "Matthew": ["Matt"],
    "Anthony": ["Tony"],
    "Steven": ["Steve"],
    "Andrew": ["Andy", "Drew"],
    "Edward": ["Ed", "Eddie", "Ted"],
    "Alexander": ["Alex", "Sandy"],
    "Nicholas": ["Nick"],
    "Benjamin": ["Ben"],
    "Samuel": ["Sam"],
    "Elizabeth": ["Liz", "Beth", "Betty", "Eliza"],
    "Margaret": ["Maggie", "Peggy", "Meg"],
    "Patricia": ["Pat", "Patty", "Trish"],
    "Jennifer": ["Jen", "Jenny"],
    "Katherine": ["Kate", "Katie", "Kathy"],
    "Catherine": ["Cathy", "Cat"],
    "Rebecca": ["Becky", "Becca"],
    "Victoria": ["Vicky", "Tori"],
    "Christine": ["Chris", "Chrissy"],
    "Deborah": ["Debbie", "Deb"],
    "Samantha": ["Sam", "Sammy"],
    "Susan": ["Sue", "Susie"],
    "Kimberly": ["Kim"],
    "Dorothy": ["Dot", "Dottie"],
}
CITIES = [
    ("London", "SW1"), ("London", "E14"), ("Manchester", "M1"), ("Leeds", "LS2"),
    ("Bristol", "BS1"), ("Berlin", "10115"), ("Munich", "80331"), ("Paris", "75001"),
    ("Lyon", "69001"), ("Madrid", "28001"), ("Dublin", "D02"), ("Amsterdam", "1012"),
    ("Warsaw", "00-001"), ("Copenhagen", "1050"), ("Milan", "20121"),
]
SOURCES = ("ehr", "lab", "billing")


@dataclass
class Person:
    entity_id: int
    first: str
    last: str
    sex: str
    dob: date
    city: str
    postcode: str
    phone: str


@dataclass
class Record:
    record_id: str
    source: str
    first_name: str
    last_name: str
    sex: str
    dob: str
    postcode: str
    phone: str
    entity_id: int = field(default=-1)  # ground truth; never used by the matcher


def _zipf_choice(rng: random.Random, items: list[str], s: float = 1.05) -> str:
    weights = [1.0 / (i + 1) ** s for i in range(len(items))]
    return rng.choices(items, weights=weights, k=1)[0]


def _postcode(rng: random.Random, outward: str) -> str:
    if outward[0].isalpha():  # UK/IE style: outward + inward
        return f"{outward} {rng.randint(1, 9)}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}{rng.choice('ABDEFGHJLNPQRSTUWXYZ')}"
    return outward if rng.random() < 0.6 else f"{outward}{rng.randint(0, 9)}"


def _phone(rng: random.Random) -> str:
    return "07" + "".join(str(rng.randint(0, 9)) for _ in range(9))


def _new_person(rng: random.Random, eid: int) -> Person:
    sex = rng.choice("MF")
    first = _zipf_choice(rng, FIRST_NAMES_M if sex == "M" else FIRST_NAMES_F)
    last = _zipf_choice(rng, SURNAMES)
    dob = date(1930, 1, 1) + timedelta(days=rng.randint(0, 33000))
    city, outward = rng.choice(CITIES)
    return Person(eid, first, last, sex, dob, city, _postcode(rng, outward), _phone(rng))


# ---------------------------------------------------------------- noise ----

def _typo(rng: random.Random, s: str) -> str:
    if len(s) < 3:
        return s
    i = rng.randint(1, len(s) - 2)
    op = rng.random()
    if op < 0.3:   # substitution
        return s[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + s[i + 1:]
    if op < 0.55:  # deletion
        return s[:i] + s[i + 1:]
    if op < 0.8:   # transposition
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s[:i] + s[i] + s[i:]  # duplication


def _strip_accents_lossy(s: str) -> str:
    """Mimic a legacy ASCII-only system: Müller -> Muller, Søren -> Soren."""
    for a, b in (("ß", "ss"), ("ł", "l"), ("Ł", "L"), ("ø", "o"), ("Ø", "O")):
        s = s.replace(a, b)
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _fmt_dob(rng: random.Random, d: date, source: str) -> str:
    if source == "ehr":
        return d.isoformat()                       # 1985-03-07
    if source == "lab":
        return d.strftime("%d/%m/%Y")              # 07/03/1985
    return d.strftime("%Y%m%d")                    # 19850307


def _noisy_record(rng: random.Random, p: Person, source: str, rid: str, noise: float) -> Record:
    first, last, sex, dob = p.first, p.last, p.sex, p.dob
    postcode, phone = p.postcode, p.phone
    n = noise * {"ehr": 0.7, "lab": 1.0, "billing": 1.4}[source]

    if rng.random() < n * 0.35 and first in GEN_NICKNAMES:
        first = rng.choice(GEN_NICKNAMES[first])
    if rng.random() < n * 0.30:
        first = _typo(rng, first)
    if rng.random() < n * 0.30:
        last = _typo(rng, last)
    if rng.random() < n * 0.25:
        first, last = _strip_accents_lossy(first), _strip_accents_lossy(last)
    if rng.random() < n * 0.04:
        first, last = last, first                          # swapped fields
    if p.sex == "F" and rng.random() < n * 0.06:
        last = _zipf_choice(rng, SURNAMES)                 # married name
    if rng.random() < n * 0.06 and dob.day <= 12:
        try:
            dob = dob.replace(month=dob.day, day=dob.month)  # US/EU confusion
        except ValueError:
            pass
    if rng.random() < n * 0.05:
        dob = dob + timedelta(days=rng.choice([-365, 365, -1, 1, 10, -10]))
    if rng.random() < n * 0.10:
        city, outward = rng.choice(CITIES)                 # moved house
        postcode = _postcode(rng, outward)
    if rng.random() < n * 0.15:
        phone = ""
    if rng.random() < n * 0.10:
        phone = _phone(rng)                                # new number
    if rng.random() < n * 0.08:
        postcode = ""
    if rng.random() < n * 0.05:
        sex = ""
    # cosmetic formatting differences by source
    if source == "billing":
        first, last = first.upper(), last.upper()
    elif source == "lab" and rng.random() < 0.5:
        first = first[0] + "." if rng.random() < n * 0.2 else first  # initial only
    return Record(rid, source, first, last, sex, _fmt_dob(rng, dob, source), postcode, phone, p.entity_id)


def generate(n_people: int = 10_000, noise: float = 0.5, seed: int = 7,
             twin_rate: float = 0.02, family_rate: float = 0.02) -> list[Record]:
    """Return a shuffled list of records with ground-truth entity_id."""
    rng = random.Random(seed)
    people: list[Person] = []
    eid = 0
    while len(people) < n_people:
        p = _new_person(rng, eid); eid += 1
        people.append(p)
        r = rng.random()
        if r < twin_rate:  # twin: same surname, dob, address, phone household
            sex = rng.choice("MF")
            fn = _zipf_choice(rng, FIRST_NAMES_M if sex == "M" else FIRST_NAMES_F)
            if fn != p.first:
                people.append(Person(eid, fn, p.last, sex, p.dob, p.city, p.postcode, p.phone)); eid += 1
        elif r < twin_rate + family_rate:  # parent/child with same name ("Jr")
            child_dob = p.dob + timedelta(days=rng.randint(20 * 365, 40 * 365))
            if child_dob < date(2024, 1, 1):
                people.append(Person(eid, p.first, p.last, p.sex, child_dob, p.city, p.postcode, _phone(rng))); eid += 1

    records: list[Record] = []
    for p in people:
        k = rng.choices([1, 2, 3, 4], weights=[0.35, 0.35, 0.2, 0.1])[0]
        for _ in range(k):
            src = rng.choice(SOURCES)
            records.append(_noisy_record(rng, p, src, f"{src}-{len(records):07d}", noise))
    rng.shuffle(records)
    return records


def save_csv(records: list[Record], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(records[0]).keys()))
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))


def load_csv(path: str) -> list[Record]:
    with open(path, encoding="utf-8") as f:
        return [Record(**{**row, "entity_id": int(row.get("entity_id", -1) or -1)}) for row in csv.DictReader(f)]
