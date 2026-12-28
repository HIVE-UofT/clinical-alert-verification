"""Wall time of a binary32 ONNX alert check, including all local preparation.

Run after fitting in the pinned environment. Only load joblib models created locally.
See timing_env.json for the measurement protocol. The --check option recomputes
the summaries without loading any fitted model or using the HTTP server.
"""

import argparse
from hashlib import sha256
from http.client import HTTPConnection
from http.server import HTTPServer
import json
import os
from pathlib import Path
import platform
import sys
from threading import Thread
from time import perf_counter_ns as clock

for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[var] = "1"
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "ensembles"))
DATA = ("Breast", "Heart", "Support", "Diabetes")
KINDS = ("RF", "GB", "HB")
BUDGETS = (5, 50)
MODES = ("source", "joint", "closest")
SEEDS = range(2028, 2033)
REPS = 3
WIRE, CUTOFF = "binary32", 0.50
SAMPLE = 50


def load(root, key, server):
    import joblib
    import onnxruntime as ort

    folder = root / "cache" / "fitted"
    file = folder / (key + ".onnx")
    start = clock()
    with np.load(root / "cache" / (key.rsplit("_", 1)[0] + ".npz")) as z:
        x = z["X"]
    prepared = clock()
    model = joblib.load(folder / (key + ".joblib")).steps[-1][1]
    fitted = clock()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    server.model = ort.InferenceSession(
        str(file), options, providers=["CPUExecutionProvider"]
    )
    server.field = server.model.get_inputs()[0].name
    server.columns = x.shape[1]
    loaded = clock()
    # Reference vectors are checked only after the candidate choices.
    info = json.loads((folder / (key + ".json")).read_text())
    assert sha256(x.tobytes()).hexdigest() == info["matrix"]
    assert sha256(file.read_bytes()).hexdigest() == info["onnx"]
    with np.load(folder / (key + ".npz")) as z:
        reference = z["native"], z[WIRE]
    setup = dict(
        matrix_load_ms=(prepared - start) / 1e6,
        model_load_ms=(fitted - prepared) / 1e6,
        session_load_ms=(loaded - fitted) / 1e6,
        setup_ms=(loaded - start) / 1e6,
    )
    return x, model, file, reference, setup


def prepare(x, model, file, kind):
    """Time the original score call in the baseline selector and charge all other tracing to targeting."""
    from ensemble_trace import trace_all
    from numerical_replay import aligned, rescore

    original = model.predict_proba
    native_ns = []

    def score(a):
        start = clock()
        values = original(a)
        native_ns.append(clock() - start)
        return values

    assert "predict_proba" not in model.__dict__
    model.predict_proba = score
    try:
        start = clock()
        w = x.astype(np.float32).astype(float)
        trace = trace_all(model, x, {WIRE: w})
        traced = clock()
    finally:
        del model.predict_proba
    assert len(native_ns) == 1
    # Includes reading the actual ONNX file and pairing splits with source nodes.
    aligned_start = clock()
    splits = aligned(model, kind, file)
    parsed = clock()
    trace["joint_" + WIRE] = rescore(model, x, w, splits, trace["native"])
    end = clock()
    return trace, dict(
        native_ms=native_ns[0] / 1e6,
        trace_ms=(traced - start - native_ns[0]) / 1e6,
        alignment_ms=(parsed - aligned_start) / 1e6,
        joint_replay_ms=(end - parsed) / 1e6,
    )


def selected(trace, mode, b):
    from ensemble_select import order
    from ranking import rank

    n = len(trace["native"])
    start = clock()
    if mode == "closest":
        idx = order(abs(trace["native"] - CUTOFF))[:b]
    else:
        priority = rank(trace, CUTOFF, WIRE, mode=mode)
        picks = priority[: 4 * b // 5]
        rest = np.setdiff1d(np.arange(n), picks)
        rng = np.random.default_rng(2027)
        idx = rng.permutation(
            np.r_[picks, rng.choice(rest, b - len(picks), replace=False)]
        )
    elapsed = (clock() - start) / 1e6
    assert len(np.unique(idx)) == b and idx.min() >= 0 and idx.max() < n
    return idx, elapsed


def query(method, x, p, idx, server, client, expected):
    from ensemble_service import payloads, post

    path = "/score"
    server.usage = {path: 0}
    session = server.model
    feature = server.field
    start = clock()
    xx = x[idx]
    if method == "http":
        inp = payloads(xx)
    else:
        inp = xx.astype(np.float32)
    prepared = clock()
    if method == "batch":
        q = session.run(None, {feature: inp})[1][:, 1].astype(float)
    elif method == "serial":
        q = np.empty(len(xx), dtype=float)
        for i in range(len(xx)):
            q[i] = session.run(None, {feature: inp[i : i + 1]})[1][0, 1]
    elif method == "http":
        q = np.empty(len(xx), dtype=float)
        for i, body in enumerate(inp):
            status, reply = post(client, path, body)
            if status != 200:
                raise RuntimeError(f"Local service returned {status}")
            q[i] = reply[0]
    else:
        raise ValueError(method)
    received = clock()
    n_changed = np.count_nonzero((p[idx] > CUTOFF) != (q > CUTOFF))
    end = clock()
    np.testing.assert_array_equal(q, expected[idx])
    if method == "http":
        assert server.usage[path] == len(xx)
    return dict(
        prepare_ms=(prepared - start) / 1e6,
        request_ms=(received - prepared) / 1e6,
        compare_ms=(end - received) / 1e6,
        query_ms=(end - start) / 1e6,
        changed=int(n_changed),
    )


def prefix(values, mode):
    return {f"{mode}_{k}": v for k, v in values.items()}


def trials(root, key, server, client):
    from ensemble_select import choose

    data, seed, kind = key.split("_")
    x, model, file, (native, expected), setup = load(root, key, server)
    n = len(x)
    # Replicate zero primes the paths, model kernels and loopback connection.
    for rep in range(REPS + 1):
        rng = np.random.default_rng(
            [202701, DATA.index(data), int(seed), KINDS.index(kind), rep]
        )
        trace, phase = prepare(x, model, file, kind)
        np.testing.assert_array_equal(trace["native"], native)
        control = rng.choice(n, SAMPLE, replace=False)
        full = slice(None) if rep else control

        def run(method, idx):
            return query(method, x, trace["native"], idx, server, client, expected)

        modes = [("all", n)] + [(mode, b) for mode in MODES for b in BUDGETS]
        rng.shuffle(modes)
        targets = []
        for mode, b in modes:
            if mode == "all":
                batch = run("batch", slice(None))
                serial = run("serial", full)
                http = run("http", control)
                continue
            idx, rank_ms = selected(trace, mode, b)
            methods = ["http", "serial", "batch"]
            rng.shuffle(methods)
            times = {m: run(m, idx) for m in methods}
            if mode == "source":
                # The baseline selector invokes an empty group draw before sampling the residual.
                baseline_selection = choose(trace, CUTOFF, b, "aggregate", wire=WIRE)
                np.testing.assert_array_equal(np.sort(idx), np.sort(baseline_selection))
            assert len(set(v["changed"] for v in times.values())) == 1
            targeted = dict(
                mode=mode,
                B=b,
                rank_ms=rank_ms,
                selection_sha256=sha256(
                    np.sort(idx).astype("<i8").tobytes()
                ).hexdigest(),
            )
            for m, v in times.items():
                targeted.update(prefix(v, m))
            targets.append(targeted)
        if rep == 0:
            continue
        assert batch["changed"] == serial["changed"]
        for target in targets:
            phases = phase.copy()
            if target["mode"] != "joint":
                phases["alignment_ms"] = phases["joint_replay_ms"] = 0.0
            if target["mode"] == "closest":
                phases["trace_ms"] = 0.0
            yield dict(
                data=data,
                model=kind,
                seed=int(seed),
                trial=rep,
                N=n,
                **target,
                **setup,
                **phases,
                **prefix(batch, "all_batch"),
                **prefix(serial, "all_serial"),
                **prefix(http, "control_http"),
            )


def derive(rows):
    frame = pd.DataFrame(rows).copy()

    def total(*keys):
        return frame[list(keys)].sum(axis=1)

    frame["extra_ms"] = total("trace_ms", "alignment_ms", "joint_replay_ms", "rank_ms")
    frame["break_even_us"] = 1000 * frame.extra_ms / (frame.N - frame.B)
    for engine in ("serial", "batch", "http"):
        frame[engine + "_ms"] = total("native_ms", "extra_ms", engine + "_query_ms")
        if engine != "http":
            frame["all_" + engine + "_ms"] = total(
                "native_ms", "all_" + engine + "_query_ms"
            )
    frame["control_http_us"] = frame.control_http_query_ms * 1000 / SAMPLE
    frame["projected_all_http_ms"] = (
        frame.native_ms + frame.control_http_us * frame.N / 1000
    )
    return frame


def summarize(frame):
    assert (
        len(frame)
        == len(SEEDS) * len(DATA) * len(KINDS) * len(MODES) * len(BUDGETS) * REPS
    )
    groups = ["data", "model", "seed", "mode", "B"]
    for column, expected in zip(groups, (DATA, KINDS, SEEDS, MODES, BUDGETS)):
        assert set(frame[column]) == set(expected)
    assert not frame.duplicated(groups + ["trial"]).any()
    assert set(frame.trial) == set(range(1, REPS + 1))
    assert (frame.N > frame.B).all()
    assert frame.batch_changed.between(0, frame.B).all()
    assert frame.batch_changed.le(frame.all_batch_changed).all()
    assert frame.all_batch_changed.le(frame.N).all()
    assert frame.control_http_changed.between(0, SAMPLE).all()
    assert frame.groupby(groups).batch_changed.nunique().eq(1).all()
    assert frame.groupby(groups).selection_sha256.nunique().eq(1).all()
    assert frame.groupby(groups).trial.nunique().eq(REPS).all()
    assert frame.all_batch_changed.eq(frame.all_serial_changed).all()
    assert (
        frame.batch_changed.eq(frame.serial_changed).all()
        and frame.http_changed.eq(frame.serial_changed).all()
    )
    assert (frame.filter(regex="_(ms|us)$") >= 0).all().all()
    for m in ("all_batch", "all_serial", "batch", "serial", "http", "control_http"):
        pieces = [
            m + "_" + phase + "_ms" for phase in ("prepare", "request", "compare")
        ]
        np.testing.assert_allclose(frame[pieces].sum(axis=1), frame[m + "_query_ms"])
    np.testing.assert_allclose(
        frame.matrix_load_ms + frame.model_load_ms + frame.session_load_ms,
        frame.setup_ms,
    )
    times = [c for c in frame.columns if c.endswith(("_ms", "_us"))]
    fits = frame.groupby(groups + ["N"], as_index=False)[times].median()
    records = []
    for data in ("All", *DATA):
        f = fits if data == "All" else fits[fits.data == data]
        for (mode, b), g in f.groupby(["mode", "B"]):
            counts = {}
            for endpoint, full in [
                ("batch", "all_batch_ms"),
                ("serial", "all_serial_ms"),
                ("http", "projected_all_http_ms"),
            ]:
                counts[endpoint + "_faster"] = int(
                    (g[endpoint + "_ms"] < g[full]).sum()
                )
            records.append(
                dict(
                    data=data,
                    mode=mode,
                    B=b,
                    fits=len(g),
                    **counts,
                    **{k: g[k].median() for k in times},
                    q25_us=g.break_even_us.quantile(0.25),
                    q75_us=g.break_even_us.quantile(0.75),
                    min_us=g.break_even_us.min(),
                    max_us=g.break_even_us.max(),
                )
            )
    return fits, pd.DataFrame(records)


def measure(root, out):
    from ensemble_service import Score, B

    assert B == SAMPLE and max(BUDGETS) <= B
    out.mkdir(parents=True, exist_ok=True)
    import onnxruntime as ort
    import sklearn
    import onnx

    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":")[-1].strip()
                break
    info = dict(
        cpu=cpu,
        platform=platform.system() + " " + platform.machine(),
        ort=ort.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        sklearn=sklearn.__version__,
        onnx=onnx.__version__,
        python=platform.python_version(),
        settings="CPU, single-threaded inference, binary32, strict 0.50, seeds 2028-2032",
        repetitions=REPS,
        http_control=SAMPLE,
        clock="perf_counter_ns",
        setup="One-time matrix and model loading and ORT session creation reported separately. Prepared numeric records. Excludes training, preprocessing, compilation and warmup.",
        protocol="Median of three warmed repetitions for each fit and budget, then median across fits. Charge the timed native prediction to every method. A source trace is charged in full to each source and joint run. Joint additionally includes file read, split alignment and replay. Each rule ranks independently. Costs of repeated phases are counted once per verification. Channels share preparation and selections.",
        endpoints="Actual local batch, local sequential and loopback HTTP for every selection. Actual exhaustive direct batch and sequential ORT. Project exhaustive sequential HTTP from 50 uniform test requests per fit and repetition. Keep-alive HTTP/1.1, one record at a time. No imposed delay. No early stopping.",
        threshold="Break-even microseconds per record = 1000 times additional preparation milliseconds / (N - B). This linear model assumes common per-record cost with sequential access. The two approaches do not have equivalent coverage.",
    )
    (out / "timing_env.json").write_text(json.dumps(info, indent=2) + "\n")
    keys = [f"{d}_{s}_{m}" for d in DATA for s in SEEDS for m in KINDS]
    np.random.default_rng(20271227).shuffle(keys)
    rows = []
    with HTTPServer(("127.0.0.1", 0), Score) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = HTTPConnection(*server.server_address, timeout=60)
        try:
            for i, key in enumerate(keys, 1):
                rows.extend(trials(root, key, server, client))
                print(i, key, flush=True)
        finally:
            client.close()
            server.shutdown()
            thread.join()
    frame = derive(rows)
    frame.to_csv(out / "timing.csv", index=False)
    fits, summary = summarize(frame)
    for table, name in [
        (fits, "timing_fits"),
        (summary, "timing_summary"),
    ]:
        table.to_csv(out / (name + ".csv"), index=False)
    return summary


def verify(out):
    frame = pd.read_csv(out / "timing.csv")
    check = derive(frame)
    pd.testing.assert_frame_equal(check, frame, rtol=1e-9, atol=1e-8)
    fits, summary = summarize(frame)
    for tab, name in [(fits, "timing_fits"), (summary, "timing_summary")]:
        pd.testing.assert_frame_equal(
            tab, pd.read_csv(out / (name + ".csv")), rtol=1e-9, atol=1e-8
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE.parent / "ensembles")
    parser.add_argument("--out", type=Path, default=BASE / "results")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if not args.check:
        measure(args.root, args.out)
    tab = verify(args.out)
    print(
        tab[tab.data == "All"][
            "mode B fits break_even_us batch_ms all_batch_ms serial_ms all_serial_ms http_ms projected_all_http_ms batch_faster serial_faster http_faster".split()
        ]
        .round(3)
        .to_string(index=False)
    )
