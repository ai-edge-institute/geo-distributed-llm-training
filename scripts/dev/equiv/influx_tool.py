#!/usr/bin/env python3
"""influx_tool.py - local InfluxDB helper for the telemetry scenarios (Q5, Q5c, E6). Standard library only.

  influx_tool.py env                 print `export GDLT_INFLUX_*=...` lines (and the same values as VIS_INFLUX_*,
                                     which refs before P7.3 read) for eval in the driver (never written to a
                                     file; the token is not logged)
  influx_tool.py ensure-bucket       create the scratch bucket once if it does not exist
  influx_tool.py count --start ISO --stop ISO [--measurement backbone] [--run TAG]
                                     contract v2 (measurement backbone, the default):
                                     JSON {"types": {type: n}, "clients": {"role:rank": n},
                                     "by": {"type|role:rank": n}, "tags": {tag: [values]}, "untagged": n,
                                     "gpu_tags": {"role:rank": [gpu tag values of its gpu_util points]}}
                                     contract v1 (--measurement pretraining|finetuning):
                                     JSON {"types": {type: n}, "clients": {client: n}, "by": {"type|client": n}}
  influx_tool.py times --start ISO --stop ISO --run TAG --types a,b
                                     JSON {"rank": {"type": [ns timestamps]}} of the client points (contract v2)

Connection data come from the visualisation stack's config.env (Makefile syntax: `$$` is `$`,
`#` starts a comment): INFLUXDB_PORT, INFLUXDB_ORG, INFLUXDB_TOKEN. The file is named by $GDLT_VIS_CONFIG
(required; scripts/dev/equiv/local.env sets it for the harness). Bucket: $GDLT_INFLUX_BUCKET
(default gdlt_refactor_test; gdlt_backbone for runs that feed the dashboards; `env` refuses buckets ending
in _synth, which hold synthetic data only).
"""
import csv
import io
import json
import os
import shlex
import sys
import urllib.error
import urllib.parse
import urllib.request

CONFIG = os.environ.get("GDLT_VIS_CONFIG", "")
BUCKET = os.environ.get("GDLT_INFLUX_BUCKET", "gdlt_refactor_test")


def read_config():
    if not CONFIG:
        sys.exit("influx_tool.py: set GDLT_VIS_CONFIG to the config.env of the local InfluxDB stack "
                 "(INFLUXDB_PORT, INFLUXDB_ORG, INFLUXDB_TOKEN), e.g. in scripts/dev/equiv/local.env")
    cfg = {}
    with open(CONFIG) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip().rstrip(":?").strip()
            cfg[k] = v.strip().replace("$$", "$")
    url = f"http://localhost:{cfg.get('INFLUXDB_PORT', '18086')}"
    return url, cfg["INFLUXDB_ORG"], cfg["INFLUXDB_TOKEN"]


def request(method, url, token, body=None, ctype="application/json", accept="application/json"):
    data = body.encode() if isinstance(body, str) else body
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": f"Token {token}", "Content-Type": ctype, "Accept": accept})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode()


def ensure_bucket():
    url, org, token = read_config()
    q = urllib.parse.urlencode({"name": BUCKET, "org": org})
    try:
        found = json.loads(request("GET", f"{url}/api/v2/buckets?{q}", token)).get("buckets", [])
    except urllib.error.HTTPError as e:   # InfluxDB 2.7 answers a name filter without a match with 404
        if e.code != 404:
            raise
        found = []
    if found:
        print(f"bucket {BUCKET} exists")
        return
    orgs = json.loads(request("GET", f"{url}/api/v2/orgs?{urllib.parse.urlencode({'org': org})}", token)).get("orgs", [])
    if not orgs:
        sys.exit(f"org {org} not found")
    body = json.dumps({"orgID": orgs[0]["id"], "name": BUCKET, "retentionRules": [{"type": "expire", "everySeconds": 30 * 86400}],
                       "description": "GDLT refactor harness scratch bucket (Q5/E6)"})
    request("POST", f"{url}/api/v2/buckets", token, body)
    print(f"bucket {BUCKET} created (retention 30 d)")


V2_TAGS = ["run", "site", "rank", "role", "task", "method"]


def query(flux):
    url, org, token = read_config()
    return request("POST", f"{url}/api/v2/query?{urllib.parse.urlencode({'org': org})}", token, flux,
                   ctype="application/vnd.flux", accept="application/csv")


def flux_str(v):
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def count_v2(start, stop, run):
    run_filter = f" and r.run == {flux_str(run)}" if run else ""
    cols = ["type"] + V2_TAGS + ["gpu"]   # gpu: tag of the gpu_util points only (contract v2.1)
    flux = (f'from(bucket: "{BUCKET}") |> range(start: {start}, stop: {stop}) '
            f'|> filter(fn: (r) => r._measurement == "backbone" and r._field == "value"{run_filter}) '
            f'|> group(columns: {json.dumps(cols)}) |> count() |> keep(columns: {json.dumps(cols + ["_value"])})')
    by, types, clients, tags, untagged, gpu_tags = {}, {}, {}, {t: set() for t in V2_TAGS}, 0, {}
    for row in csv.DictReader(io.StringIO(query(flux))):
        if not row.get("_value") or not row.get("type") or row["_value"] == "_value":   # repeated header rows
            continue
        n = int(row["_value"])
        if any(not row.get(t) for t in V2_TAGS):
            untagged += n
        for t in V2_TAGS:
            tags[t].add(row.get(t, ""))
        who = f"{row.get('role', '')}:{row.get('rank', '')}"
        key = f"{row['type']}|{who}"
        by[key] = by.get(key, 0) + n
        types[row["type"]] = types.get(row["type"], 0) + n
        clients[who] = clients.get(who, 0) + n
        if row["type"] == "gpu_util":
            gpu_tags.setdefault(who, set()).add(row.get("gpu", ""))
    print(json.dumps({"bucket": BUCKET, "measurement": "backbone", "run": run, "start": start, "stop": stop,
                      "types": dict(sorted(types.items())), "clients": dict(sorted(clients.items())),
                      "by": dict(sorted(by.items())), "tags": {t: sorted(v) for t, v in tags.items()},
                      "untagged": untagged, "gpu_tags": {k: sorted(v) for k, v in sorted(gpu_tags.items())}}))


def times(start, stop, run, types_):
    tf = " or ".join(f"r.type == {flux_str(t)}" for t in types_)
    flux = (f'from(bucket: "{BUCKET}") |> range(start: {start}, stop: {stop}) '
            f'|> filter(fn: (r) => r._measurement == "backbone" and r._field == "value" and r.role == "client" '
            f'and r.run == {flux_str(run)} and ({tf})) '
            f'|> keep(columns: ["_time", "type", "rank"]) |> group()')
    out = {}
    for row in csv.DictReader(io.StringIO(query(flux))):
        if not row.get("_time") or not row.get("type") or row["_time"] == "_time":
            continue
        out.setdefault(row["rank"], {}).setdefault(row["type"], []).append(row["_time"])
    print(json.dumps(out))


def count(start, stop, measurement):
    flux = (f'from(bucket: "{BUCKET}") |> range(start: {start}, stop: {stop}) '
            f'|> filter(fn: (r) => r._measurement == "{measurement}") '
            f'|> group(columns: ["type", "client"]) |> count() |> keep(columns: ["type", "client", "_value"])')
    out = query(flux)
    by, types, clients = {}, {}, {}
    for row in csv.DictReader(io.StringIO(out)):
        if not row.get("_value") or not row.get("type"):
            continue
        n = int(row["_value"])
        by[f"{row['type']}|{row.get('client', '')}"] = n
        types[row["type"]] = types.get(row["type"], 0) + n
        clients[row.get("client", "")] = clients.get(row.get("client", ""), 0) + n
    print(json.dumps({"bucket": BUCKET, "measurement": measurement, "start": start, "stop": stop,
                      "types": dict(sorted(types.items())), "clients": dict(sorted(clients.items())), "by": dict(sorted(by.items()))}))


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    cmd = argv[1]
    try:
        if cmd == "env":
            if BUCKET.endswith("_synth"):
                sys.exit(f"influx_tool: refusing to point a run at {BUCKET!r}: *_synth buckets hold synthetic data only")
            url, org, token = read_config()
            for k, v in (("URL", url), ("ORG", org), ("TOKEN", token), ("BUCKET", BUCKET)):
                for prefix in ("GDLT_INFLUX_", "VIS_INFLUX_"):
                    print(f"export {prefix}{k}={shlex.quote(v)}")
        elif cmd == "ensure-bucket":
            ensure_bucket()
        elif cmd == "count":
            start = argv[argv.index("--start") + 1]
            stop = argv[argv.index("--stop") + 1]
            meas = argv[argv.index("--measurement") + 1] if "--measurement" in argv else "backbone"
            run = argv[argv.index("--run") + 1] if "--run" in argv else None
            if meas == "backbone":
                count_v2(start, stop, run)
            else:
                count(start, stop, meas)
        elif cmd == "times":
            start = argv[argv.index("--start") + 1]
            stop = argv[argv.index("--stop") + 1]
            run = argv[argv.index("--run") + 1]
            times(start, stop, run, argv[argv.index("--types") + 1].split(","))
        else:
            sys.exit(__doc__)
    except urllib.error.HTTPError as e:
        sys.exit(f"influx_tool: HTTP {e.code} on {e.url.split('?')[0]}")
    except urllib.error.URLError as e:
        sys.exit(f"influx_tool: cannot reach InfluxDB ({e.reason})")


if __name__ == "__main__":
    main(sys.argv)
