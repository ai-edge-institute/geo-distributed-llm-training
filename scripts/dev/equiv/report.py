#!/usr/bin/env python3
"""report.py <run-dir> --profile P --tier T --gpus-used LIST --scn JSON --yaml STR

Writes <run-dir>/meta.json, <run-dir>/summary.md and <run-dir>/run.exit. Called by finish.sh.
run.exit is 0 when every final client incarnation exited 0, the budget did not expire, the driver did
not abort, every client produced step lines, and the scenario check (if any) passed.
"""
import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys


def read_env(path):
    """Read the declare -p lines of run.env through bash (arrays included)."""
    script = f'source {shlex.quote(path)}; for v in OUT SCENARIO SCENARIO_FILE REF SHA WT DIRTY SEED GPUS GPU_SELECT BUDGET KEEP_STATE DIST_PORT SESSION HARNESS_SHA HARNESS_DIRTY START_UTC ORIG_ARGS; do printf "%s\\0%s\\0" "$v" "${{!v}}"; done; printf "PS_PORTS\\0%s\\0" "${{PS_PORTS[*]}}"'
    raw = subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.split("\0")
    return dict(zip(raw[0::2], raw[1::2]))


def fingerprint():
    fp = {"hostname": platform.node(), "python": sys.version.split()[0], "executable": sys.executable}
    try:
        import torch
        fp.update(torch=torch.__version__, cuda=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(), nccl=".".join(map(str, torch.cuda.nccl.version())) if hasattr(torch.cuda, "nccl") else None)
    except Exception as e:  # noqa: BLE001
        fp["torch_error"] = str(e)
    for mod in ("numpy", "grpc", "google.protobuf", "pydantic", "transformers", "peft", "yaml"):
        try:
            m = __import__(mod, fromlist=["__version__"])
            fp[mod] = getattr(m, "__version__", None)
        except Exception:  # noqa: BLE001
            fp[mod] = None
    try:
        fp["nvidia_driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                             capture_output=True, text=True, timeout=30).stdout.split("\n")[0].strip()
    except Exception:  # noqa: BLE001
        fp["nvidia_driver"] = None
    fp["hash"] = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:16]
    return fp


def load_trace(run):
    clients = {}
    for p in sorted(glob.glob(os.path.join(run, "trace", "client*.jsonl"))):
        r = int(re.search(r"client(\d+)\.jsonl$", p).group(1))
        clients[r] = [json.loads(l) for l in open(p) if l.strip()]
    ps = {}
    for p in sorted(glob.glob(os.path.join(run, "trace", "ps*.json"))):
        ps[int(re.search(r"ps(\d+)\.json$", p).group(1))] = json.load(open(p))
    return clients, ps


RE_SOURCE = re.compile(r'^\s*(?:source|\.)\s+"\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)/([^"]+)"', re.M)


def scenario_files(path, seen=None):
    """The scenario file and the helper files it sources from its own directory (recursively):
    {name: sha256}. Recognises `source "$(dirname "${BASH_SOURCE[0]}")/<file>"` and the `.` form."""
    seen = {} if seen is None else seen
    if not path or not os.path.exists(path) or os.path.basename(path) in seen:
        return seen
    data = open(path, "rb").read()
    seen[os.path.basename(path)] = hashlib.sha256(data).hexdigest()
    for name in RE_SOURCE.findall(data.decode("utf-8", "replace")):
        scenario_files(os.path.join(os.path.dirname(path), name), seen)
    return seen


def scenario_sha256(path):
    """sha256 over the scenario file and every helper it sources (name and content, in sourcing order)."""
    files = scenario_files(path)
    if not files:
        return None
    h = hashlib.sha256()
    for name, digest in files.items():
        h.update(f"{name} {digest}\n".encode())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--tier", required=True)
    ap.add_argument("--gpus-used", default="")
    ap.add_argument("--scn", default="{}")
    ap.add_argument("--yaml", default="")
    a = ap.parse_args()
    run = os.path.abspath(a.run)
    env = read_env(os.path.join(run, "run.env"))
    drv = json.load(open(os.path.join(run, "driver.json"))) if os.path.exists(os.path.join(run, "driver.json")) else {}
    check = json.load(open(os.path.join(run, "check.json"))) if os.path.exists(os.path.join(run, "check.json")) else None
    clients, ps = load_trace(run)
    commands = []
    if os.path.exists(os.path.join(run, "logs", "commands.tsv")):
        for line in open(os.path.join(run, "logs", "commands.tsv")):
            name, cvd, cmd = line.rstrip("\n").split("\t", 2)
            commands.append({"name": name, "cuda_visible_devices": cvd, "cmd": cmd})
    envtxt = open(os.path.join(run, "logs", "env.txt")).read().split("\n") if os.path.exists(os.path.join(run, "logs", "env.txt")) else []
    gpu_check = open(os.path.join(run, "logs", "gpu_check.txt")).read() if os.path.exists(os.path.join(run, "logs", "gpu_check.txt")) else None

    exits = drv.get("exit", {})
    finals = drv.get("final_clients", {})
    problems = []
    if not drv:
        problems.append("no driver.json")
    if drv.get("abort"):
        problems.append("driver abort: " + drv["abort"])
    if drv.get("timeout"):
        problems.append("budget expired")
    if os.path.exists(os.path.join(run, ".watchdog_fired")):
        problems.append("watchdog fired")
    for r, name in sorted(finals.items()):
        if exits.get(name) != 0:
            problems.append(f"{name} exited {exits.get(name)}")
    for r in range(json.loads(a.scn).get("clients", 0)):
        if not any(e["kind"] == "step" for e in clients.get(r, [])):
            problems.append(f"client{r}: no step lines in the trace")
    if check is not None and not check.get("pass"):
        problems.append("scenario check failed: " + check.get("message", ""))
    rc = 0 if not problems else 1

    meta = {
        "scenario": env.get("SCENARIO"), "scenario_file": env.get("SCENARIO_FILE"),
        "scenario_sha256": scenario_sha256(env.get("SCENARIO_FILE", "")),
        "scenario_files": scenario_files(env.get("SCENARIO_FILE", "")),
        "profile": a.profile, "tier": a.tier, "scenario_params": json.loads(a.scn), "yaml_overrides": a.yaml.split(),
        "ref": env.get("REF"), "sha": env.get("SHA"), "worktree": env.get("WT"), "worktree_dirty": env.get("DIRTY") or "",
        "harness_sha": env.get("HARNESS_SHA"), "harness_dirty_files": env.get("HARNESS_DIRTY"),
        "seed": int(env.get("SEED", "0")), "deterministic": True,
        "gpus": env.get("GPUS"), "gpus_used": a.gpus_used, "gpu_select": env.get("GPU_SELECT"), "gpu_check": gpu_check,
        "ports": {"ps": env.get("PS_PORTS", "").split(), "dist": env.get("DIST_PORT")},
        "budget_s": int(env.get("BUDGET", "0")), "tmux_session": env.get("SESSION"), "invocation": env.get("ORIG_ARGS"),
        "commands": commands, "env": [l for l in envtxt if l], "env_fingerprint": fingerprint(),
        "start_utc": env.get("START_UTC"), "driver": drv, "end_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exit_codes": exits, "final_clients": finals, "check": check, "problems": problems, "run_exit": rc,
    }
    with open(os.path.join(run, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    L = [f"# {meta['scenario']} @ {meta['ref']} ({(meta['sha'] or '')[:10]})", "",
         f"- result: **{'PASS' if rc == 0 else 'FAIL'}**" + ("" if not problems else " - " + "; ".join(problems)),
         f"- profile {a.profile}, tier {a.tier}, seed {meta['seed']}, cards {a.gpus_used or 'none'}, budget {meta['budget_s']} s",
         f"- start {meta['start_utc']}, driver {drv.get('driver_start')} -> {drv.get('driver_end')}",
         f"- exit codes: {json.dumps(exits, sort_keys=True)}"]
    if json.loads(a.scn).get("note"):
        L.append(f"- note: {json.loads(a.scn)['note']}")
    if check is not None:
        L.append(f"- check: {'pass' if check.get('pass') else 'FAIL'} - {check.get('message')}")
    L += ["", "| client | inc | steps | first iter | last iter | last loss | evals | syncs (iter:version) | ckpts |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r, evs in sorted(clients.items()):
        for inc in sorted({e.get("inc", 0) for e in evs}):
            e2 = [e for e in evs if e.get("inc", 0) == inc]
            st = [e for e in e2 if e["kind"] == "step"]
            sy = [e for e in e2 if e["kind"] == "sync"]
            syncs = " ".join("%s:%s" % (x["iter"], x["version"]) for x in sy)
            L.append(f"| {r} | {inc} | {len(st)} | {st[0]['iter'] if st else '-'} | {st[-1]['iter'] if st else '-'} | "
                     f"{st[-1]['loss'] if st else '-'} | {sum(1 for e in e2 if e['kind'] == 'eval')} | "
                     f"{syncs or '-'} | {sum(1 for e in e2 if e['kind'] == 'ckpt')} |")
    if ps:
        L += ["", "| PS | rounds | workers per round | big steps per round | modes | restored sends | outdated |", "|---|---|---|---|---|---|---|"]
        for k, p in sorted(ps.items()):
            rr = p["rounds"]
            L.append(f"| {k} | {len(rr)} | {[x['aggregated_workers'] for x in rr]} | {[x['big_steps'] for x in rr]} | "
                     f"{sorted({x['mode'] for x in rr if x['mode']})} | {len(p['restored'])} | {len(p['outdated'])} |")
    L += ["", f"Files: meta.json, logs/, trace/, state/ ({'checkpoints + ' if a.tier == 'Q' or env.get('KEEP_STATE') == '1' else ''}state_stats.json)", ""]
    with open(os.path.join(run, "summary.md"), "w") as f:
        f.write("\n".join(L))
    with open(os.path.join(run, "run.exit"), "w") as f:
        f.write(f"{rc}\n")
    print(f"report: run exit {rc}" + (f" ({'; '.join(problems)})" if problems else ""))


if __name__ == "__main__":
    main()
