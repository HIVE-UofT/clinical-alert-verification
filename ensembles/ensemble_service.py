"""Local HTTP scoring for the ONNX timing experiment."""
import json
from http.server import BaseHTTPRequestHandler
from time import perf_counter_ns as clock
import numpy as np

B = 50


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


def payloads(rows):
    return [json.dumps(r.tolist(), allow_nan=False).encode() for r in rows]
