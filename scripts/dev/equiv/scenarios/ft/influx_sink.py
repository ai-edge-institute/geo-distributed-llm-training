#!/usr/bin/env python3
"""Minimal InfluxDB v2 write sink for smoke runs: accepts /api/v2/write, answers 204, counts points.

usage: influx_sink.py PORT_FILE COUNTS_JSON [MAX_LIFETIME_S]
Writes the chosen port to PORT_FILE, and every 2 s (and at SIGTERM) dumps
{"bucket|measurement|type": count} to COUNTS_JSON. Nothing is stored beyond the counts.
"""
import collections, gzip, json, os, re, signal, sys, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port_file, counts_file = sys.argv[1], sys.argv[2]
max_lifetime = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0  # 0: run until SIGTERM
t_start = time.time()
counts = collections.Counter()
lock = threading.Lock()


def dump():
    with lock:
        data = dict(sorted(counts.items()))
    with open(counts_file + ".tmp", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(counts_file + ".tmp", counts_file)


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(n)
        if self.headers.get("Content-Encoding") == "gzip":
            body = gzip.decompress(body)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        bucket = q.get("bucket", [""])[0]
        with lock:
            for line in body.decode("utf-8", "replace").splitlines():
                head = re.split(r"(?<!\\) ", line, maxsplit=1)[0]
                parts = re.split(r"(?<!\\),", head)
                tags = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
                counts[f"{bucket}|{parts[0]}|{tags.get('type', '')}"] += 1
        self.send_response(204)
        self.end_headers()

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status":"pass"}')

    def log_message(self, *a):
        pass


srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
with open(port_file, "w") as f:
    f.write(str(srv.server_address[1]))


def ticker():
    while True:
        time.sleep(2)
        dump()
        if max_lifetime and time.time() - t_start > max_lifetime:
            os._exit(0)


threading.Thread(target=ticker, daemon=True).start()


def stop(*_):
    dump()
    sys.exit(0)


signal.signal(signal.SIGTERM, stop)
srv.serve_forever()
