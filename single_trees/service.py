"""Test candidate batches against a row-limited ONNX HTTP service on loopback.

Run python single_trees/service.py from the staged analysis folder. Use --check for an offline
check of sample positions and event counts without starting the service.
The server receives exactly
one prepared numeric row per POST. Each (tree, policy) has its own 50-request
allowance. A 51st POST verifies enforcement. Source scores and prepared inputs
are already available when selection starts. No external service is contacted.
"""

import argparse
import csv
from hashlib import sha256
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Thread
from time import perf_counter_ns as clock
from zipfile import ZipFile

import numpy as np


from policy import choose

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B, T = 50, 0.20
METHODS = ("aware", "random", "split", "distance", "combined")
FIELDS = ("left", "right", "feature", "threshold", "positive", "native")


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


class Score(BaseHTTPRequestHandler):
    """One session for the current tree. Each policy has a distinct URL."""

    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, *args):
        pass

    def answer(self, status, result):
        body = json.dumps(result, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        s = self.server
        buf = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path not in s.usage:
            return self.answer(404, None)
        if s.usage[self.path] >= B:
            return self.answer(429, None)
        row = np.asarray(json.loads(buf), dtype=np.float32)
        if row.shape != (s.columns,) or not np.isfinite(row).all():
            return self.answer(400, None)
        s.usage[self.path] += 1
        t0 = clock()
        pred = s.model.run(None, {s.field: row.reshape(1, -1)})[1]
        elapsed = clock() - t0
        self.answer(200, [float(pred[0, 1]), elapsed])


def trial(client, path, X, sel, native):
    started = clock()
    payloads = [json.dumps(r.tolist(), allow_nan=False).encode() for r in X[sel]]
    prepared = clock()
    replies = []
    for body in payloads:
        client.request("POST", path, body, {"Content-Type": "application/json"})
        resp = client.getresponse()
        require(resp.status == 200, f"HTTP {resp.status}")
        replies.append(json.loads(resp.read()))
    end = clock()
    scores = np.array([r[0] for r in replies])
    changed = np.flatnonzero((scores > T) != (native[sel] > T))
    checked = clock()
    # Outside the timed region. The excess POST must never be scored.
    client.request("POST", path, payloads[0], {"Content-Type": "application/json"})
    resp = client.getresponse()
    resp.read()
    require(resp.status == 429, "service accepted a query beyond its allowance")
    return scores, dict(
        changed=len(changed),
        first_query=int(changed[0]) + 1 if changed.size else "",
        request_bytes=sum(map(len, payloads)),
        prepare_ms=(prepared - started) / 1e6,
        http_ms=(end - prepared) / 1e6,
        inference_ms=sum(r[1] for r in replies) / 1e6,
        compare_ms=(checked - end) / 1e6,
        excess_status=resp.status,
        row_positions=",".join(map(str, sel)),
    )


def checked(z, name, digest):
    blob = z.read(name)
    require(sha256(blob).hexdigest() == digest, name)
    return blob


def evaluate(meta, numbers, models, server, client, order):
    name = f"{meta['data']}_{meta['seed']}_std"
    stem = name + "_" + meta["model"]
    prefix = meta["run"] + "/"
    xbuf = checked(numbers, prefix + name + ".npz", meta["matrix_npz"])
    abuf = checked(numbers, prefix + stem + ".npz", meta["result_npz"])
    with np.load(BytesIO(xbuf), allow_pickle=False) as data:
        X = data["X"]
    with np.load(BytesIO(abuf), allow_pickle=False) as data:
        a = {k: data[k] for k in FIELDS}
    require(len(X) == meta["n"] and X.dtype == np.float64, stem)
    blob = checked(models, stem + ".onnx", meta["onnx"])
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    start = clock()
    session = ort.InferenceSession(blob, options, providers=["CPUExecutionProvider"])
    load_ms = (clock() - start) / 1e6
    server.columns = X.shape[1]
    server.field = session.get_inputs()[0].name
    server.model = session
    server.usage = {f"/{stem}/{k}": 0 for k in METHODS}
    trials = []
    # Rotate the first method so no rule always pays the initial call overhead.
    for method in METHODS[order:] + METHODS[:order]:
        begin = clock()
        sel = np.asarray(
            choose(X, a, T, B, method, wire="binary32", inclusive=False, seed=2027)
        )
        sel_ms = (clock() - begin) / 1e6
        require(
            sel.shape == (B,)
            and len(np.unique(sel)) == B
            and np.all((sel >= 0) & (sel < len(X))),
            "bad sample",
        )
        scores, stats = trial(client, f"/{stem}/{method}", X, sel, a["native"])
        trials.append((method, sel, scores, dict(selection_ms=sel_ms, **stats)))
    require(all(n == B for n in server.usage.values()), "unexpected query count")
    # Only after every service trial, score all rows directly and compare
    # the returned values to both the service and archived ONNX outputs.
    begin = clock()
    q = session.run(None, {server.field: X.astype(np.float32)})[1][:, 1].astype(float)
    local_ms = (clock() - begin) / 1e6
    with np.load(BytesIO(abuf), allow_pickle=False) as data:
        require(np.array_equal(q, data["ONNX"]), f"{stem}: full score mismatch")
    flips = int(np.sum((q > T) != (a["native"] > T)))
    for method, sel, scores, stats in trials:
        require(np.array_equal(scores, q[sel]), f"{stem}: HTTP score mismatch")
        yield dict(
            data=meta["data"],
            seed=meta["seed"],
            model=meta["model"],
            cutoff=T,
            budget=B,
            rule=method,
            N=len(X),
            D=flips,
            session_load_ms=load_ms,
            local_full_ms=local_ms,
            **stats,
        )


def run():
    with (
        ZipFile(ROOT / "numbers.zip") as numbers,
        ZipFile(ROOT / "models.zip") as models,
    ):
        entries = [
            m
            for m in json.loads(numbers.read("manifest.json"))
            if m["mode"] == "std" and m["model"] in ("Tree", "Leaf20")
        ]
        require(len(entries) == 240, "incomplete evidence")
        with HTTPServer(("127.0.0.1", 0), Score) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = HTTPConnection(*server.server_address, timeout=30)
            try:
                out = [
                    row
                    for i, meta in enumerate(entries)
                    for row in evaluate(
                        meta, numbers, models, server, client, i % len(METHODS)
                    )
                ]
            finally:
                client.close()
                server.shutdown()
                thread.join()
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    with (results / "service.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    summary = []
    for group in ("All", "Breast", "Heart", "Diabetes", "Support"):
        for method in METHODS:
            rows = [
                r for r in out if r["rule"] == method and group in ("All", r["data"])
            ]
            times = {
                f"median_{col}": float(np.median([r[col] for r in rows]))
                for col in rows[0]
                if col.endswith("_ms")
            }
            summary.append(
                dict(
                    data=group,
                    rule=method,
                    trials=len(rows),
                    affected=sum(r["D"] > 0 for r in rows),
                    detected=sum(r["changed"] > 0 for r in rows),
                    admitted=len(rows) * B,
                    rejected=len(rows),
                    **times,
                )
            )
    with (results / "service_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for row in summary[: len(METHODS)]:
        print(row)


def audit():
    """Recompute positions and outcomes. Timings require an actual service run."""
    results = HERE / "results"
    with (results / "service.csv").open(newline="") as f:
        saved = list(csv.DictReader(f))
    checks = {(r["data"], int(r["seed"]), r["model"], r["rule"]): r for r in saved}
    require(len(checks) == len(saved) == 240 * len(METHODS), "wrong number of trials")
    with ZipFile(ROOT / "numbers.zip") as numbers:
        for meta in json.loads(numbers.read("manifest.json")):
            if meta["mode"] != "std" or meta["model"] not in ("Tree", "Leaf20"):
                continue
            base = f"{meta['run']}/{meta['data']}_{meta['seed']}_std"
            xbuf = checked(numbers, base + ".npz", meta["matrix_npz"])
            abuf = checked(
                numbers, base + "_" + meta["model"] + ".npz", meta["result_npz"]
            )
            with np.load(BytesIO(xbuf), allow_pickle=False) as data:
                X = data["X"]
            with np.load(BytesIO(abuf), allow_pickle=False) as data:
                a = {k: data[k] for k in FIELDS}
                exported = data["ONNX"]
                reference = data["batch20"]
            changed = (a["native"] > T) != (exported > T)
            for kind in METHODS:
                key = meta["data"], int(meta["seed"]), meta["model"], kind
                row = checks.pop(key)
                idx = choose(
                    X, a, T, B, kind, wire="binary32", inclusive=False, seed=2027
                )
                got = np.array([int(i) for i in row["row_positions"].split(",")])
                require(np.array_equal(got, idx), key)
                if kind == "combined":
                    require(np.array_equal(got, reference), key)
                hit = np.flatnonzero(changed[got])
                expected = dict(
                    cutoff=T,
                    budget=B,
                    N=len(X),
                    D=int(changed.sum()),
                    changed=len(hit),
                    excess_status=429,
                    first_query=int(hit[0]) + 1 if len(hit) else "",
                )
                require(all(row[k] == str(v) for k, v in expected.items()), key)
    require(not checks, "unmatched samples")
    with (results / "service_summary.csv").open(newline="") as f:
        summary = list(csv.DictReader(f))
    groups = ("All", "Breast", "Heart", "Diabetes", "Support")
    require(len(summary) == len(groups) * len(METHODS), "summary length")
    require(
        {(r["data"], r["rule"]) for r in summary}
        == {(d, k) for d in groups for k in METHODS},
        "summary groups",
    )
    for s in summary:
        rows = [
            r
            for r in saved
            if r["rule"] == s["rule"] and s["data"] in ("All", r["data"])
        ]
        count = len(rows)
        expected = dict(
            trials=count,
            affected=sum(int(r["D"]) > 0 for r in rows),
            detected=sum(int(r["changed"]) > 0 for r in rows),
            admitted=count * B,
            rejected=count,
        )
        require(all(int(s[k]) == v for k, v in expected.items()), s["rule"])
        for col in rows[0]:
            if col.endswith("_ms"):
                vals = [float(r[col]) for r in rows]
                require(
                    np.isfinite(vals).all()
                    and min(vals) >= 0
                    and float(s["median_" + col]) == np.median(vals),
                    col,
                )
    print(
        "Service sample positions, decision counts and summary arithmetic verified for all",
        len(saved),
        "trials.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if cli.parse_args().check:
        audit()
    else:
        run()
