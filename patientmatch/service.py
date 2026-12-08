"""HTTP match service with feature-flagged rollout.

Rollout modes (the de-risking story):
  legacy   - only the old exact-match logic answers. New engine not called.
  shadow   - legacy answers; new engine runs on the same request and every
             disagreement is logged for clerical review. Zero patient impact.
  canary   - new engine answers for `canary_pct`% of requests (stable hash of
             record_id, so a given patient always gets the same path);
             the rest stay in shadow.
  enforce  - new engine answers everything; legacy still runs in shadow for
             one release so rollback is a flag flip, not a deploy.

Stdlib only (http.server) so it runs anywhere; swap for FastAPI/gRPC in prod.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import normalize as nz
from .engine import GUARD_CAP, OnlineIndex
from .model import FSModel

MODES = ("legacy", "shadow", "canary", "enforce")


@dataclass
class Flags:
    mode: str = "shadow"
    canary_pct: int = 10
    auto_merge: float = 0.95
    review_low: float = 0.50

    def validate(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not 0 <= self.canary_pct <= 100:
            raise ValueError("canary_pct must be 0..100")


@dataclass
class Metrics:
    requests: Counter = field(default_factory=Counter)
    decisions: Counter = field(default_factory=Counter)
    disagreements: int = 0
    latencies_ms: deque = field(default_factory=lambda: deque(maxlen=10_000))

    def snapshot(self) -> dict:
        lat = sorted(self.latencies_ms)
        pct = (lambda q: round(lat[min(len(lat) - 1, int(q * len(lat)))], 3)) if lat else (lambda q: None)
        return {"requests": dict(self.requests), "decisions": dict(self.decisions),
                "shadow_disagreements": self.disagreements,
                "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "p99": pct(0.99)}}


class MatchService:
    def __init__(self, model: FSModel, flags: Flags | None = None, shadow_log: str | None = None):
        self.flags = flags or Flags()
        self.flags.validate()
        self.index = OnlineIndex(model)
        self.legacy: dict[tuple, int] = {}
        self.metrics = Metrics()
        self.shadow_log = shadow_log
        self._lock = threading.Lock()
        self._next_cluster = 0

    # ---------------------------------------------------------------- data
    @staticmethod
    def _legacy_key(r: dict):
        dob = nz.parse_dob(r.get("dob", ""))
        fn, ln = nz.clean_name(r.get("first_name", "")), nz.clean_name(r.get("last_name", ""))
        return (fn, ln, dob) if fn and ln and dob else None

    def load(self, records: list[dict], cluster_ids: list[int]) -> None:
        for r, c in zip(records, cluster_ids):
            self.index.add(r, c)
            k = self._legacy_key(r)
            if k:
                self.legacy.setdefault(k, c)
            self._next_cluster = max(self._next_cluster, c + 1)

    # ------------------------------------------------------------- decide
    def _legacy_decision(self, r: dict) -> dict:
        k = self._legacy_key(r)
        c = self.legacy.get(k) if k else None
        return {"engine": "legacy", "decision": "match" if c is not None else "new",
                "cluster_id": c}

    def _engine_decision(self, r: dict) -> dict:
        self.index.guard_cap = min(GUARD_CAP, self.flags.auto_merge - 1e-6)
        cands = self.index.match(r)
        top = cands[0] if cands else None
        p = top["probability"] if top else 0.0
        if p >= self.flags.auto_merge:
            d = "match"
        elif p >= self.flags.review_low:
            d = "review"
        else:
            d = "new"
        return {"engine": "v2", "decision": d, "cluster_id": top["cluster_id"] if top and d != "new" else None,
                "probability": p, "candidates": cands}

    def _use_engine(self, r: dict) -> bool:
        m = self.flags.mode
        if m == "enforce":
            return True
        if m == "canary":
            h = int(hashlib.sha1(r.get("record_id", json.dumps(r, sort_keys=True)).encode()).hexdigest(), 16)
            return h % 100 < self.flags.canary_pct
        return False

    def match(self, r: dict) -> dict:
        t0 = time.perf_counter()
        mode = self.flags.mode
        legacy = self._legacy_decision(r)
        if mode == "legacy":
            out = legacy
        else:
            new = self._engine_decision(r)
            out = new if self._use_engine(r) else legacy
            if (new["decision"], new["cluster_id"]) != (legacy["decision"], legacy["cluster_id"]):
                with self._lock:
                    self.metrics.disagreements += 1
                if self.shadow_log:
                    with self._lock, open(self.shadow_log, "a") as f:
                        f.write(json.dumps({"ts": time.time(), "record": r, "legacy": legacy,
                                            "v2": {k: v for k, v in new.items() if k != "candidates"},
                                            "served": out["engine"]}) + "\n")
        with self._lock:
            self.metrics.requests[mode] += 1
            self.metrics.decisions[f'{out["engine"]}:{out["decision"]}'] += 1
            self.metrics.latencies_ms.append((time.perf_counter() - t0) * 1000)
        return {**out, "mode": mode}

    def ingest(self, r: dict) -> dict:
        """Register a new record: match it, then index it under the chosen cluster."""
        res = self.match(r)
        cid = res["cluster_id"] if res["decision"] == "match" else None
        with self._lock:
            if cid is None:
                cid = self._next_cluster
                self._next_cluster += 1
            self.index.add(r, cid)
            k = self._legacy_key(r)
            if k:
                self.legacy.setdefault(k, cid)
        return {**res, "assigned_cluster": cid}


# ----------------------------------------------------------------- HTTP -----

def make_handler(svc: MatchService):
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True, "records": len(svc.index.records)})
            if self.path == "/metrics":
                return self._send(200, svc.metrics.snapshot())
            if self.path == "/flags":
                return self._send(200, svc.flags.__dict__)
            self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/match":
                    return self._send(200, svc.match(body))
                if self.path == "/ingest":
                    return self._send(200, svc.ingest(body))
                if self.path == "/flags":  # runtime flag flip = instant rollback
                    new = Flags(**{**svc.flags.__dict__, **body})
                    new.validate()
                    svc.flags = new
                    return self._send(200, new.__dict__)
                self._send(404, {"error": "not found"})
            except (ValueError, TypeError) as e:
                self._send(400, {"error": str(e)})

    return H


def serve(svc: MatchService, host: str = "127.0.0.1", port: int = 8080) -> None:
    httpd = ThreadingHTTPServer((host, port), make_handler(svc))
    print(f"serving on http://{host}:{port}  mode={svc.flags.mode}")
    httpd.serve_forever()
