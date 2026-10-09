#!/usr/bin/env python3
"""trace.py <run-dir>: (re)parse the logs of a harness run into trace files.

Inputs (in <run-dir>/logs/): client<r>[-r<i>].log (stdout+stderr), client<r>[-r<i>].train.log
(the trainer's own logger file, rank 0), ps<k>.log (PS stdout; it carries the PS logger output).
Outputs (in <run-dir>/trace/):
  client<r>.jsonl  one JSON object per line; kinds: step, eval, sync, params, batch0, restore,
                   init, ckpt. Every object has "inc" (0 = first launch, i = i-th relaunch).
  ps<k>.json       rounds (aggregated workers, big steps, mode, versions, MB in/out), init,
                   restored-worker sends, outdated gradients, totals.

The regexes accept both `main` wording and the `vis-ravan` / `vis-hybrid-lora` wording
(step lines every 50 iterations, "Synchronized with parameter server. Sent: ... New version: v",
"EPOCH e | Train: .. | Val: ..", "Received gradients (x MB) - Total accumulated: a/b",
"LoRA|RAVAN aggregation complete - new version: v").
Losses are printed with four decimals by the trainers, so the trace resolution is 1e-4.
"""
import datetime as _dt
import glob
import json
import os
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")
TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) - (\w+) - (.*)$")
N = r"[-+]?(?:\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|nan|inf)"

RE_STEP = re.compile(r"epoch (\d+)\s*\|\s*step (\d+)\s*\|\s*loss (" + N + ")")
RE_TIME = re.compile(r"\|\s*time (" + N + r")\s*ms")
RE_LR = re.compile(r"\|\s*lr (" + N + ")")
RE_VAL = re.compile(r"epoch (\d+)\s*\|\s*step (\d+)\s*\|\s*val loss (" + N + ")")
RE_EPOCH_SUM = re.compile(r"EPOCH (\d+) \| Train: (" + N + r") \| Val: (" + N + ")")
RE_SYNC_AT = re.compile(r"Global sync at iter (\d+)")
RE_SENT = re.compile(r"Sent gradients to parameter server\. Data sent: (" + N + r") MB")
RE_RECV = re.compile(r"Received updated parameters from parameter server\. Data received: (" + N + r") MB")
RE_LOADT = re.compile(r"Time taken to load model parameters: (" + N + r") seconds")
RE_RAVAN_SYNC = re.compile(r"Synchronized with parameter server\. Sent: (" + N + r")\s*MB, Received: (" + N
                           + r")\s*MB, New version: (\d+)")
RE_SAVE_SYNC = re.compile(r"Saving checkpoint at global sync \(iter (\d+)\)")
RE_SAVE = re.compile(r"[Ss]aving (best )?checkpoint to (\S+)")
RE_PARAMS = re.compile(r"Selected layer (\S+) - parameters")
RE_BATCH = re.compile(r"^([XY]): (tensor\(.*\))\s*$")
RE_RESTORE = re.compile(r"Retrieved latest model state \(version (\d+), (" + N + r") MB\)")
RE_INIT_SENT = re.compile(r"Sent initial model \(version (\d+), (" + N + r") MB\)")
RE_INIT_RECV = re.compile(r"Received initial model \(version (\d+), (" + N + r") MB\)")
RE_SYNC_CKPT = re.compile(r"sync-model_version-(\d+)-iter-(\d+)-epoch-(\d+)\.pt$")
RE_NUMS = re.compile(N)
RE_TENSOR_END = re.compile(r"device='[^']*'\)\s*$")

# PS
RE_PS_GRAD = re.compile(r"Received gradients \(version (-?\d+)\) from worker\. Current update size: (\d+)/(\d+)\. Big steps: (\d+)")
RE_PS_GRAD_R = re.compile(r"Received gradients \((" + N + r")\s*MB\) - Total accumulated: (\d+)/(\d+)")
RE_PS_RAVAN = re.compile(r"Received RAVAN state \((" + N + r")\s*MB\) with (\d+) parameters - Total accumulated: (\d+)/(\d+)")
RE_PS_OUTDATED = re.compile(r"Received outdated gradients \(version (-?\d+)\)")
RE_PS_DATA = re.compile(r"(Received|Sent) (" + N + r") (MB|GB|TB) of data\. Total data (?:received|sent): (" + N + r") (MB|GB|TB)")
RE_PS_AVG = re.compile(r"Averaging gradients based on (\d+) workers")
RE_PS_APPLIED = re.compile(r"All gradients received and applied\. Total big steps: (\d+)")
RE_PS_ROUND = re.compile(r"Round (\d+): (triggering PS all-reduce sync|local update only)")
RE_PS_AR_DONE = re.compile(r"PS all-reduce sync complete\. Time taken: (" + N + r") seconds")
RE_PS_AR = re.compile(r"PS rank (\d+): All-reduced model parameters")
RE_PS_SENT_PARAMS = re.compile(r"Sent updated parameters \(version (-?\d+)\)")
RE_PS_RESTORED = re.compile(r"Sent latest model state \(version (-?\d+)\) to a restarted worker")
RE_PS_INIT_SENT = re.compile(r"Sent initial model \(version (-?\d+)\) to a worker")
RE_PS_INIT_FROM0 = re.compile(r"Received initial model from PS0 via torch\.distributed")
RE_PS_INIT_RECV = re.compile(r"Received initial model and initialized optimizer|Received initial model \((" + N + r")\s*MB\)")
RE_PS_AGG_DONE = re.compile(r"(LoRA gradient|RAVAN) aggregation complete - new version: (\d+)")
RE_PS_RAVAN_SEND = re.compile(r"Sending RAVAN update with (\d+) parameters, version: (\d+)")
RE_PS_RECV_T = re.compile(r"Time taken to receive gradients: (" + N + r") seconds")
RE_PS_STATE_T = re.compile(r"Time taken to send latest model state")
UNIT = {"MB": 1.0, "GB": 1024.0, "TB": 1024.0 * 1024.0}


def fnum(s):
    return float(s)


def read_lines(path):
    """Yield (timestamp-or-None, text) with ANSI codes removed; continuation lines carry ts None."""
    if not os.path.exists(path):
        return []
    out = []
    with open(path, errors="replace") as f:
        for raw in f:
            line = ANSI.sub("", raw.rstrip("\n"))
            m = TS.match(line)
            if m:
                ts = _dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")
                out.append((ts, m.group(3)))
            else:
                out.append((None, line))
    return out


def ms_between(a, b):
    if a is None or b is None:
        return None
    return round((b - a).total_seconds() * 1000.0, 3)


def parse_client(lines):
    """Return {kind: [events]} for one log source."""
    ev = {k: [] for k in ("step", "eval", "sync", "params", "batch0", "restore", "init", "ckpt_save")}
    cur_sync = None
    last_iter = None
    sync_seq = 0
    i = 0
    n = len(lines)
    while i < n:
        ts, t = lines[i]
        m = RE_VAL.search(t)
        if m:
            ev["eval"].append({"kind": "eval", "epoch": int(m.group(1)), "iter": int(m.group(2)), "val_loss": fnum(m.group(3))})
            i += 1
            continue
        m = RE_STEP.search(t)
        if m:
            it = int(m.group(2))
            e = {"kind": "step", "epoch": int(m.group(1)), "iter": it, "loss": fnum(m.group(3)), "lr": None, "ms": None}
            m2 = RE_LR.search(t)
            if m2:
                e["lr"] = fnum(m2.group(1))
            m2 = RE_TIME.search(t)
            if m2:
                e["ms"] = fnum(m2.group(1))
            ev["step"].append(e)
            last_iter = it
            i += 1
            continue
        m = RE_EPOCH_SUM.search(t)
        if m:
            ev["eval"].append({"kind": "eval", "epoch": int(m.group(1)), "iter": last_iter, "val_loss": fnum(m.group(3)),
                               "train_loss": fnum(m.group(2))})
            i += 1
            continue
        m = RE_SYNC_AT.search(t)
        if m:
            sync_seq += 1
            cur_sync = {"kind": "sync", "seq": sync_seq, "iter": int(m.group(1)), "version": None, "sent_mb": None,
                        "recv_mb": None, "rtt_ms": None, "load_s": None, "_t0": ts}
            ev["sync"].append(cur_sync)
            i += 1
            continue
        m = RE_SENT.search(t)
        if m and cur_sync is not None:
            cur_sync["sent_mb"] = fnum(m.group(1))
            i += 1
            continue
        m = RE_RECV.search(t)
        if m and cur_sync is not None:
            cur_sync["recv_mb"] = fnum(m.group(1))
            cur_sync["rtt_ms"] = ms_between(cur_sync.get("_t0"), ts)
            i += 1
            continue
        m = RE_LOADT.search(t)
        if m and cur_sync is not None:
            cur_sync["load_s"] = fnum(m.group(1))
            i += 1
            continue
        m = RE_RAVAN_SYNC.search(t)
        if m:
            if cur_sync is not None and cur_sync["version"] is None and cur_sync["sent_mb"] is None and cur_sync["recv_mb"] is None:
                # completes the sync opened by "Global sync at iter N" (step-based sync on the vis-ravan lineage)
                cur_sync.update(version=int(m.group(3)), sent_mb=fnum(m.group(1)), recv_mb=fnum(m.group(2)))
            else:
                sync_seq += 1
                cur_sync = {"kind": "sync", "seq": sync_seq, "iter": None, "version": int(m.group(3)),
                            "sent_mb": fnum(m.group(1)), "recv_mb": fnum(m.group(2)), "rtt_ms": None, "load_s": None, "_t0": ts}
                ev["sync"].append(cur_sync)
            i += 1
            continue
        m = RE_SAVE_SYNC.search(t)
        if m:
            it = int(m.group(1))
            if cur_sync is not None and cur_sync["iter"] is None:
                cur_sync["iter"] = it
            ev["ckpt_save"].append({"kind": "ckpt_save", "what": "sync", "iter": it})
            i += 1
            continue
        m = RE_SAVE.search(t)
        if m:
            ev["ckpt_save"].append({"kind": "ckpt_save", "what": "best" if m.group(1) else "regular", "iter": last_iter})
            i += 1
            continue
        m = RE_RESTORE.search(t)
        if m:
            ev["restore"].append({"kind": "restore", "version": int(m.group(1)), "mb": fnum(m.group(2))})
            i += 1
            continue
        m = RE_INIT_SENT.search(t) or RE_INIT_RECV.search(t)
        if m:
            ev["init"].append({"kind": "init", "how": "sent" if "Sent" in t else "received", "version": int(m.group(1)),
                               "mb": fnum(m.group(2))})
            i += 1
            continue
        m = RE_PARAMS.search(t)
        if m:
            name = m.group(1)
            block = [t.split(" - parameters", 1)[1]]
            j = i + 1
            # the tensor print ends with "requires_grad=True)" or, for a frozen parameter, "device='...')"
            while ("requires_grad=True)" not in block[-1] and not RE_TENSOR_END.search(block[-1])
                   and j < n and lines[j][0] is None):
                block.append(lines[j][1])
                j += 1
            text = " ".join(s.strip() for s in block)
            body = text.split("tensor(", 1)[1] if "tensor(" in text else text
            body = body.split("requires_grad")[0]
            nums = [float(x) for x in RE_NUMS.findall(body.replace("...", " "))]
            ev["params"].append({"kind": "params", "layer": name, "after_sync": sync_seq, "iter": cur_sync["iter"] if cur_sync else None,
                                 "values": nums, "text": " ".join(text.split())})
            i = j
            continue
        m = RE_BATCH.match(t)
        if m:
            ev["batch0"].append({"kind": "batch0", "which": m.group(1), "text": m.group(2)})
            i += 1
            continue
        i += 1
    for s in ev["sync"]:
        s.pop("_t0", None)
    return ev


def merge_sources(train, stdout):
    """Per kind: the trainer log file when it has events of that kind, else stdout. Sync events are merged
    field by field: a field the log file leaves empty is taken from the stdout event of the same sync
    (matched by iteration, in order), e.g. the MB of vis-ravan's stdout-only "Synchronized ..." line."""
    out = {}
    for k in set(train) | set(stdout):
        out[k] = train.get(k) or stdout.get(k) or []
    if train.get("sync") and stdout.get("sync"):
        pool = {}
        for e in stdout["sync"]:
            pool.setdefault(e.get("iter"), []).append(e)
        merged = []
        for e in train["sync"]:
            e = dict(e)
            cands = pool.get(e.get("iter")) if e.get("iter") is not None else None
            if cands:
                o = cands.pop(0)
                for f, v in o.items():
                    if e.get(f) is None and v is not None:
                        e[f] = v
            merged.append(e)
        out["sync"] = merged
    return out


def ckpt_names(run, client_dir):
    names = set()
    for root in (os.path.join(run, "work", client_dir), os.path.join(run, "state", client_label(client_dir))):
        for p in glob.glob(os.path.join(root, "**", "*.pt"), recursive=True):
            names.add(os.path.basename(p))
    stats = os.path.join(run, "state", "state_stats.json")
    if os.path.exists(stats):
        try:
            for key in json.load(open(stats)):
                lab, _, name = key.partition("/")
                if lab == client_label(client_dir):
                    names.add(name)
        except (ValueError, OSError):
            pass
    return sorted(names)


def client_label(client_dir):
    """c0 -> client0, c1r1 -> client1-r1"""
    m = re.match(r"c(\d+)(?:r(\d+))?$", client_dir)
    if not m:
        return client_dir
    return f"client{m.group(1)}" + (f"-r{m.group(2)}" if m.group(2) else "")


def trace_clients(run):
    logs = os.path.join(run, "logs")
    labels = set()
    for p in glob.glob(os.path.join(logs, "client*.log")):
        b = os.path.basename(p)
        m = re.match(r"(client\d+(?:-r\d+)?)\.(?:train\.)?log$", b)
        if m:
            labels.add(m.group(1))
    by_rank = {}
    for lab in labels:
        m = re.match(r"client(\d+)(?:-r(\d+))?$", lab)
        by_rank.setdefault(int(m.group(1)), []).append((int(m.group(2) or 0), lab))
    written = []
    for r, incs in sorted(by_rank.items()):
        events = []
        for inc, lab in sorted(incs):
            ev = merge_sources(parse_client(read_lines(os.path.join(logs, lab + ".train.log"))),
                               parse_client(read_lines(os.path.join(logs, lab + ".log"))))
            cdir = f"c{r}" + (f"r{inc}" if inc else "")
            names = ckpt_names(run, cdir)
            # sync versions from the sync checkpoint names (main logs the version nowhere else)
            ver_by_iter = {}
            for nm in names:
                m = RE_SYNC_CKPT.search(nm)
                if m:
                    ver_by_iter[int(m.group(2))] = int(m.group(1))
            for s in ev.get("sync", []):
                if s["version"] is None and s["iter"] in ver_by_iter:
                    s["version"] = ver_by_iter[s["iter"]]
            order = ["init", "restore", "batch0", "step", "eval", "sync", "params", "ckpt_save"]
            for k in order:
                for e in ev.get(k, []):
                    e = dict(e)
                    e["inc"] = inc
                    events.append(e)
            for nm in names:
                events.append({"kind": "ckpt", "inc": inc, "name": nm})
        path = os.path.join(run, "trace", f"client{r}.jsonl")
        with open(path, "w") as f:
            for e in events:
                f.write(json.dumps(e, sort_keys=True) + "\n")
        written.append((path, len(events)))
    return written


def parse_ps(lines):
    ps = {"rounds": [], "init": {"recv_mb": [], "sent_mb": [], "init_sends": [], "from_ps0": False, "received_initial": False},
          "restored": [], "outdated": [], "totals": {"recv_mb": None, "sent_mb": None}}
    open_round = {"recv": [], "recv_mb": [], "recv_s": []}
    last = None          # last closed round (receives the "Sent ..." lines of its SENDING phase)
    phase = "init"
    restore_mb = None     # "Sent X MB" of a restored-worker transfer precedes its label line
    expect_restore = False

    def close(mode=None, version=None):
        nonlocal open_round, last, phase
        workers = open_round.get("aggregated_workers")
        if workers is None and open_round["recv"]:   # vis-ravan logs no "Averaging ... N workers"
            workers = len(open_round["recv"])
        rnd = {"round": len(ps["rounds"]) + 1, "aggregated_workers": workers,
               "big_steps": open_round.get("big_steps"), "mode": mode, "version": version,
               "grads": sorted(open_round["recv"], key=lambda g: json.dumps(g, sort_keys=True)),
               "recv_mb": sorted(open_round["recv_mb"]), "sent_mb": [], "versions_sent": [],
               "allreduced": False, "allreduce_s": None, "recv_s": open_round["recv_s"]}
        ps["rounds"].append(rnd)
        last = rnd
        open_round = {"recv": [], "recv_mb": [], "recv_s": []}
        phase = "sending"

    for ts, t in lines:
        m = RE_PS_DATA.search(t)
        if m:
            mb = fnum(m.group(2)) * UNIT[m.group(3)]
            tot = fnum(m.group(4)) * UNIT[m.group(5)]
            if m.group(1) == "Received":
                ps["totals"]["recv_mb"] = tot
                if phase == "init":
                    ps["init"]["recv_mb"].append(mb)
                else:
                    open_round["recv_mb"].append(mb)
            else:
                ps["totals"]["sent_mb"] = tot
                if expect_restore:
                    restore_mb = mb
                    expect_restore = False
                elif phase == "init" or last is None:
                    ps["init"]["sent_mb"].append(mb)
                else:
                    last["sent_mb"].append(mb)
            continue
        m = RE_PS_GRAD.search(t)
        if m:
            phase = "receiving"
            open_round["recv"].append({"version": int(m.group(1)), "big_steps": int(m.group(4)), "of": int(m.group(3))})
            continue
        m = RE_PS_GRAD_R.search(t) or RE_PS_RAVAN.search(t)
        if m:
            phase = "receiving"
            open_round["recv_mb"].append(fnum(m.group(1)))
            open_round["recv"].append({"of": int(m.group(m.lastindex))})
            continue
        m = RE_PS_OUTDATED.search(t)
        if m:
            ps["outdated"].append({"version": int(m.group(1)), "round": len(ps["rounds"]) + 1})
            continue
        m = RE_PS_RECV_T.search(t)
        if m:
            phase = "receiving"
            open_round["recv_s"].append(fnum(m.group(1)))
            continue
        if RE_PS_STATE_T.search(t):
            expect_restore = True
            continue
        m = RE_PS_AVG.search(t)
        if m:
            open_round["aggregated_workers"] = int(m.group(1))
            continue
        m = RE_PS_APPLIED.search(t)
        if m:
            open_round["big_steps"] = int(m.group(1))
            continue
        m = RE_PS_ROUND.search(t)
        if m:
            close(mode="allreduce" if "triggering" in m.group(2) else "local")
            continue
        m = RE_PS_AGG_DONE.search(t)
        if m:
            close(mode=m.group(1).split()[0].lower(), version=int(m.group(2)))
            continue
        m = RE_PS_AR.search(t)
        if m and last is not None:
            last["allreduced"] = True
            continue
        m = RE_PS_AR_DONE.search(t)
        if m and last is not None:
            last["allreduce_s"] = fnum(m.group(1))
            continue
        m = RE_PS_SENT_PARAMS.search(t) or RE_PS_RAVAN_SEND.search(t)
        if m and last is not None:
            v = int(m.group(m.lastindex))
            last["versions_sent"].append(v)
            if last["version"] is None:
                last["version"] = v
            continue
        m = RE_PS_RESTORED.search(t)
        if m:
            ps["restored"].append({"version": int(m.group(1)), "after_round": len(ps["rounds"]), "mb": restore_mb})
            restore_mb = None
            continue
        m = RE_PS_INIT_SENT.search(t)
        if m:
            ps["init"]["init_sends"].append(int(m.group(1)))
            continue
        if RE_PS_INIT_FROM0.search(t):
            ps["init"]["from_ps0"] = True
            continue
        if RE_PS_INIT_RECV.search(t):
            ps["init"]["received_initial"] = True
            continue
    if open_round["recv"]:
        ps["unfinished_round"] = {"grads": open_round["recv"], "recv_mb": open_round["recv_mb"]}
    return ps


def trace_ps(run):
    written = []
    for p in sorted(glob.glob(os.path.join(run, "logs", "ps*.log"))):
        m = re.match(r"ps(\d+)\.log$", os.path.basename(p))
        if not m:
            continue
        ps = parse_ps(read_lines(p))
        ps["ps"] = int(m.group(1))
        path = os.path.join(run, "trace", f"ps{m.group(1)}.json")
        with open(path, "w") as f:
            json.dump(ps, f, indent=1, sort_keys=True)
        written.append((path, len(ps["rounds"])))
    return written


def main(argv):
    if len(argv) != 2 or not os.path.isdir(argv[1]):
        sys.exit(__doc__)
    run = os.path.abspath(argv[1])
    os.makedirs(os.path.join(run, "trace"), exist_ok=True)
    for path, n in trace_clients(run):
        print(f"trace: {os.path.relpath(path, run)}: {n} events")
    for path, n in trace_ps(run):
        print(f"trace: {os.path.relpath(path, run)}: {n} rounds")


if __name__ == "__main__":
    main(sys.argv)
