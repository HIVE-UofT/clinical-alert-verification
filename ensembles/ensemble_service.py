"""Reproduce the single-tree capped HTTP experiment on fitted ONNX ensembles.

Run after the fit and source trace steps. The only listener is on IPv4 loopback,
with one prepared row per request. Each (fit, rule) has its own 50-row budget.
After all six batches for a fit, check every reply against full local inference
and the saved binary32 scores. --check audits saved results without any HTTP.
--partial restricts the run to the complete fits available when it starts and
overwrites the same CSVs. Repeat without --partial for the complete experiment.
"""

import argparse
import csv
import json
from hashlib import sha256
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from time import perf_counter_ns as clock

import numpy as np
from ensemble_select import choose

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
FITTED = CACHE / "fitted"
RESULTS = ROOT / "results"
B, T = 50, 0.20
METHODS = ("random", "scaled", "distance", "aware", "aggregate", "hybrid")
DATA = ("Breast", "Heart", "Diabetes", "Support")
MODELS = ("RF", "GB", "HB")
KEYS = [f"{d}_{s}_{m}" for s in range(2028, 2058) for d in DATA for m in MODELS]


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def methods(key):
    # Every rule goes first five times per dataset and family in a complete run.
    d, s, m = key.split("_")
    i = (int(s) - 2028 + DATA.index(d) + MODELS.index(m)) % len(METHODS)
    return METHODS[i:] + METHODS[:i]


def load(key):
    meta = json.loads((FITTED / f"{key}.json").read_text())
    with np.load(CACHE / (key.rsplit("_", 1)[0] + ".npz")) as z:
        x = z["X"]
    with np.load(CACHE / "trace" / f"{key}.npz") as z:
        trace = {k: z[k] for k in z.files}
    native = trace["native"]
    require(
        meta["key"] == key
        and x.shape == (meta["N"], meta["features"])
        and x.dtype == np.float64
        and native.shape == (len(x),),
        key,
    )
    for name, arr in (("matrix", x), ("native", native)):
        require(sha256(arr.tobytes()).hexdigest() == meta[name], f"{key} {name}")
    return x, trace, meta


def positions(trace, rule):
    idx = np.asarray(
        choose(trace, T, B, rule, wire="binary32", inclusive=False, seed=2027)
    )
    require(
        idx.shape == (B,)
        and np.issubdtype(idx.dtype, np.integer)
        and np.unique(idx).size == B
        and idx.min() >= 0
        and idx.max() < len(trace["native"]),
        f"invalid positions for {rule}",
    )
    return idx


def archived(key, native):
    with np.load(FITTED / f"{key}.npz") as z:
        require(np.array_equal(z["native"], native), f"{key} native scores")
        q = z["binary32"]
    require(q.shape == native.shape and np.isfinite(q).all(), f"{key} saved scores")
    return q


class Score(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def answer(self, status, obj=None):
        body = json.dumps(obj, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        s = self.server
        buf = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path not in s.usage:
            return self.answer(404)
        if s.usage[self.path] >= B:
            return self.answer(429)
        row = np.asarray(json.loads(buf), dtype=np.float32)
        if row.shape != (s.columns,) or not np.isfinite(row).all():
            return self.answer(400)
        s.usage[self.path] += 1
        start = clock()
        pred = s.model.run(None, {s.field: row[None, :]})[1]
        self.answer(200, [float(pred[0, 1]), clock() - start])


def post(client, path, payload):
    client.request("POST", path, payload, {"Content-Type": "application/json"})
    resp = client.getresponse()
    return resp.status, json.loads(resp.read())


def outcomes(native, scores):
    hits = np.flatnonzero((native > T) != (scores > T))
    return {
        "changed": len(hits),
        "first_query": int(hits[0]) + 1 if len(hits) else "",
        "scores_sha256": sha256(scores.astype("<f8", copy=False).tobytes()).hexdigest(),
    }


def payloads(rows):
    return [json.dumps(r.tolist(), allow_nan=False).encode() for r in rows]


def trial(client, path, x, trace, rule):
    start = clock()
    idx = positions(trace, rule)
    selected = clock()
    bodies = payloads(x[idx])
    prepared = clock()
    replies = []
    for body in bodies:
        status, reply = post(client, path, body)
        require(status == 200, f"{path} status {status}")
        replies.append(reply)
    received = clock()
    scores = np.array([r[0] for r in replies])
    result = outcomes(trace["native"][idx], scores)
    checked = clock()
    # This POST only tests the cap and is excluded from time and yield.
    status, reply = post(client, path, bodies[0])
    require(status == 429 and reply is None, f"{path} limit not enforced")
    return (
        idx,
        scores,
        dict(
            **result,
            admitted=len(scores),
            rejected=1,
            excess_status=status,
            request_bytes=sum(map(len, bodies)),
            selection_ms=(selected - start) / 1e6,
            prepare_ms=(prepared - selected) / 1e6,
            http_ms=(received - prepared) / 1e6,
            inference_ms=sum(r[1] for r in replies) / 1e6,
            compare_ms=(checked - received) / 1e6,
            row_positions=",".join(map(str, idx)),
        ),
    )


def evaluate(key, server, client):
    import onnxruntime as ort

    data, seed, model = key.split("_")
    x, trace, meta = load(key)
    blob = (FITTED / f"{key}.onnx").read_bytes()
    require(sha256(blob).hexdigest() == meta["onnx"], f"{key} model")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    start = clock()
    server.model = ort.InferenceSession(blob, opt, providers=["CPUExecutionProvider"])
    load_ms = (clock() - start) / 1e6
    server.field = server.model.get_inputs()[0].name
    server.columns = x.shape[1]
    server.usage = {f"/{key}/{k}": 0 for k in METHODS}
    batches = [
        (rule, *trial(client, f"/{key}/{rule}", x, trace, rule))
        for rule in methods(key)
    ]
    require(all(n == B for n in server.usage.values()), f"{key} usage")
    start = clock()
    q = server.model.run(None, {server.field: x.astype(np.float32)})[1][:, 1].astype(
        float
    )
    local_ms = (clock() - start) / 1e6
    native = trace["native"]
    require(np.array_equal(q, archived(key, native)), f"{key} full batch vs archive")
    D = int(np.count_nonzero((q > T) != (native > T)))
    for order, (rule, idx, scores, stats) in enumerate(batches, 1):
        require(np.array_equal(q[idx], scores), f"{key} {rule} HTTP vs full batch")
        yield dict(
            data=data,
            seed=seed,
            model=model,
            cutoff=T,
            budget=B,
            rule=rule,
            order=order,
            N=len(x),
            D=D,
            session_load_ms=load_ms,
            local_full_ms=local_ms,
            **stats,
        )


def summary(rows):
    for m in ("All", *MODELS):
        for d in ("All", *DATA):
            for k in METHODS:
                group = [
                    r
                    for r in rows
                    if r["rule"] == k
                    and d in ("All", r["data"])
                    and m in ("All", r["model"])
                ]
                if not group:
                    continue
                medians = {}
                for col in group[0]:
                    if col.endswith("_ms"):
                        v = [float(r[col]) for r in group]
                        require(np.isfinite(v).all() and min(v) >= 0, col)
                        medians["median_" + col] = float(np.median(v))
                yield dict(
                    data=d,
                    model=m,
                    rule=k,
                    trials=len(group),
                    affected=sum(int(r["D"]) > 0 for r in group),
                    detected=sum(int(r["changed"]) > 0 for r in group),
                    **{
                        c: sum(int(r[c]) for r in group)
                        for c in ("N", "D", "changed", "admitted", "rejected")
                    },
                    **medians,
                )


def write(name, rows):
    path = RESULTS / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def run(partial, follow=False):
    keys = [
        k
        for k in KEYS
        if (CACHE / "trace" / f"{k}.npz").exists() and (FITTED / f"{k}.npz").exists()
    ]
    if follow:
        keys = KEYS
    require(keys and (partial or keys == KEYS), f"{len(keys)}/{len(KEYS)} fits ready")
    print(f"HTTP experiment on {len(keys)} fits", flush=True)
    rows = []
    with HTTPServer(("127.0.0.1", 0), Score) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = HTTPConnection(*server.server_address, timeout=30)
        try:
            for i, key in enumerate(keys, 1):
                if follow:
                    from time import sleep

                    while not (CACHE / "trace" / f"{key}.npz").exists():
                        sleep(2)
                rows.extend(evaluate(key, server, client))
                if i % 30 == 0:
                    print(i, "fits checked", flush=True)
        finally:
            client.close()
            server.shutdown()
            thread.join()
    RESULTS.mkdir(exist_ok=True)
    totals = list(summary(rows))
    write("http.csv", rows)
    write("http_summary.csv", totals)
    for r in totals[: len(METHODS)]:
        print(r)


def audit(partial):
    """Recompute source choices, score digests and totals. No HTTP calls."""
    with (RESULTS / "http.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    checks = {(f"{r['data']}_{r['seed']}_{r['model']}", r["rule"]): r for r in rows}
    keys = {key for key, rule in checks}
    require(
        keys
        and (keys <= set(KEYS) if partial else keys == set(KEYS))
        and len(rows) == len(checks) == len(keys) * len(METHODS),
        "incomplete trials",
    )
    for key in sorted(keys):
        x, trace, _ = load(key)
        native = trace["native"]
        q = archived(key, native)
        D = int(np.count_nonzero((q > T) != (native > T)))
        for order, rule in enumerate(methods(key), 1):
            row = checks.pop((key, rule))
            idx = positions(trace, rule)
            expected = dict(
                cutoff=T,
                budget=B,
                order=order,
                N=len(x),
                D=D,
                admitted=B,
                rejected=1,
                excess_status=429,
                row_positions=",".join(map(str, idx)),
                request_bytes=sum(map(len, payloads(x[idx]))),
                **outcomes(native[idx], q[idx]),
            )
            for field, value in expected.items():
                require(row[field] == str(value), (key, rule, field))
    with (RESULTS / "http_summary.csv").open(newline="") as f:
        totals = list(csv.DictReader(f))
    require(
        totals == [{k: str(v) for k, v in s.items()} for s in summary(rows)],
        "incorrect summaries",
    )
    print(
        f"Verified source positions, score digests and totals for {len(rows)} HTTP trials."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--follow", action="store_true")
    args = cli.parse_args()
    if args.check:
        audit(args.partial)
    else:
        run(args.partial, args.follow)
