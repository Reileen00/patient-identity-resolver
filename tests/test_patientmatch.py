import json
import threading
import urllib.request
from dataclasses import asdict

import pytest

from patientmatch import normalize as nz
from patientmatch.cluster import average_linkage, connected_components
from patientmatch.compare import compare
from patientmatch.encoding import Encoder, dice
from patientmatch.engine import ResolverConfig, apply_guards, legacy_exact_match, resolve
from patientmatch.evaluate import duplicate_reduction, pairwise
from patientmatch.model import FSModel
from patientmatch.service import Flags, MatchService, make_handler
from patientmatch.synth import generate


def enc(**kw):
    base = dict(rid="x", source="ehr", first_name="William", last_name="Smith", sex="M",
                dob="1980-03-07", postcode="SW1 4AB", phone="07123456789")
    base.update(kw)
    return Encoder().encode(**base)


# --------------------------------------------------------------- normalise
def test_clean_name_strips_accents_and_punctuation():
    assert nz.clean_name("  Müller-O'Brien ") == "mullerobrien"
    assert nz.clean_name("Wiśniewski") == "wisniewski"


@pytest.mark.parametrize("s,exp", [("1985-03-07", (1985, 3, 7)), ("07/03/1985", (1985, 3, 7)),
                                   ("19850307", (1985, 3, 7)), ("garbage", None), ("", None)])
def test_parse_dob_formats(s, exp):
    assert nz.parse_dob(s) == exp


# ---------------------------------------------------------------- encoding
def test_encoding_is_keyed():
    a = Encoder(b"k1").encode("1", "ehr", "Ann", "Lee", "F", "1990-01-01", "", "")
    b = Encoder(b"k2").encode("1", "ehr", "Ann", "Lee", "F", "1990-01-01", "", "")
    assert a.fn != b.fn and a.dob["full"] != b.dob["full"]


def test_dice_similarity_survives_encoding():
    e = Encoder()
    jon, john, mary = (e.bloom("fn", ["_j", "jo", "on", "n_"]), e.bloom("fn", ["_j", "jo", "oh", "hn", "n_"]),
                       e.bloom("fn", ["_m", "ma", "ar", "ry", "y_"]))
    assert dice(jon, john) > dice(jon, mary)
    assert dice(0, jon) is None


# ----------------------------------------------------------------- compare
def test_compare_exact_and_nickname():
    v = compare(enc(), enc(first_name="Bill", dob="07/03/1980", source="lab"))
    assert v[0] == 3 and v[1] == 3 and v[2] == 3


def test_compare_day_month_swap_and_missing_phone():
    v = compare(enc(), enc(dob="1980-07-03", phone=""))
    assert v[2] == 2 and v[5] is None


def test_compare_detects_name_swap():
    v = compare(enc(), enc(first_name="Smith", last_name="William"))
    assert v[0] == 3 and v[1] == 3


# ------------------------------------------------------------------- model
def test_em_learns_sensible_parameters():
    recs = generate(1500, seed=1)
    res = resolve(recs)
    m, u = res.model.m, res.model.u
    assert m["dob"][3] > 0.8 and u["dob"][3] < 0.05
    assert 0 < res.model.lam < 0.5


def test_twin_guard_blocks_auto_merge():
    twin_vec = (0, 3, 3, 1, 2, 1)
    assert apply_guards(twin_vec, 0.9999) < 0.95
    assert apply_guards((3, 3, 3, 1, 2, 1), 0.9999) == 0.9999
    assert apply_guards(twin_vec, 0.9999, twin_guard=False) == 0.9999


# ----------------------------------------------------------------- cluster
def test_average_linkage_prevents_chaining():
    # A-B strong, B-C strong, A-C strongly *not* scored (=0): components chain, avg-link doesn't
    scored = {(0, 1): 0.99, (1, 2): 0.98}
    assert len(set(connected_components(3, scored, 0.95))) == 1
    assert len(set(average_linkage(3, scored, 0.95, link_threshold=0.6))) == 2


# -------------------------------------------------------------- evaluate
def test_pairwise_metrics():
    truth = [0, 0, 1, 1]
    assert pairwise(truth, truth)["f1"] == 1.0
    assert pairwise([0, 0, 0, 0], truth)["precision"] == pytest.approx(2 / 6)
    assert duplicate_reduction([0, 1, 2, 3], truth)["duplicate_reduction"] == 0.0


# --------------------------------------------------------- end to end
def test_engine_beats_legacy_on_synthetic_data():
    recs = generate(2000, seed=3)
    truth = [r.entity_id for r in recs]
    base = pairwise(legacy_exact_match(recs), truth)
    eng = pairwise(resolve(recs).labels, truth)
    assert eng["recall"] > base["recall"] + 0.3
    assert eng["precision"] > 0.97
    assert eng["f1"] > base["f1"]


# ----------------------------------------------------------------- service
@pytest.fixture(scope="module")
def svc():
    recs = generate(800, seed=5)
    res = resolve(recs)
    s = MatchService(res.model, Flags(mode="shadow"))
    s.load([asdict(r) for r in recs], res.labels)
    return s, recs, res


def test_shadow_mode_serves_legacy(svc):
    s, recs, _ = svc
    s.flags = Flags(mode="shadow")
    q = asdict(recs[0]) | {"first_name": recs[0].first_name + "x"}
    assert s.match(q)["engine"] == "legacy"


def test_enforce_mode_serves_engine_and_finds_typo(svc):
    s, recs, res = svc
    s.flags = Flags(mode="enforce")
    r = recs[0]
    out = s.match(asdict(r) | {"record_id": "new-1", "last_name": r.last_name[:-1] + "q"})
    assert out["engine"] == "v2"
    assert out["candidates"] and out["candidates"][0]["cluster_id"] == res.labels[0]


def test_canary_is_sticky_per_record(svc):
    s, recs, _ = svc
    s.flags = Flags(mode="canary", canary_pct=50)
    r = asdict(recs[1])
    assert len({s.match(r)["engine"] for _ in range(5)}) == 1


def test_bad_flags_rejected():
    with pytest.raises(ValueError):
        Flags(mode="yolo").validate()


def test_http_roundtrip_and_runtime_rollback(svc):
    from http.server import ThreadingHTTPServer
    s, recs, _ = svc
    s.flags = Flags(mode="enforce")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(s))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        def post(path, body):
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req).read())
        assert post("/match", asdict(recs[2]))["engine"] == "v2"
        assert post("/flags", {"mode": "legacy"})["mode"] == "legacy"   # instant rollback
        assert post("/match", asdict(recs[2]))["engine"] == "legacy"
        m = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics").read())
        assert m["latency_ms"]["p50"] is not None
    finally:
        httpd.shutdown()
