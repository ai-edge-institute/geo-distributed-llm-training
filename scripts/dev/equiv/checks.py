#!/usr/bin/env python3
"""checks.py <check> <run-dir> [options] - scenario-specific assertions; writes <run-dir>/check.json.

  multi_ps   <run> --rounds N            every PS ran N rounds, each with an all-reduce; PS>0 got the
                                         initial model from PS0; the clients of different PSs hold
                                         identical models for every version both checkpointed
             [--no-state]                no checkpoints (smoke): skip the model comparison and require instead
                                         that every client logged N syncs
  recovery   <run> --rounds N --victim R the victim client was killed after round 1 and relaunched with
                                         --restore_from_failure; its restored model equals the model the
                                         other clients (or its own first incarnation) loaded at the same
                                         version; the PS ran N rounds with all workers and no outdated
                                         gradients; the run reached round N
             [--ps-restore-log no]       the PS does not log restore sends (finetuning PS): the restore is
                                         taken from the client trace only (default: exactly one PS send)
             [--extra-problems "a; b"]   problems found by the scenario itself, reported with the others
  resume     <run> [--client R] [--rounds N]
                                         init_from: resume (Q11): incarnation 0 of client R (default 0) ran
                                         and exited 0 with ckpt.pt == its latest regular checkpoint; incarnation
                                         1 logged "Resumed from <ckpt.pt>: iteration k, best_val_loss v" with
                                         k = the iteration of that checkpoint > 0 and v = the best val loss of
                                         incarnation 0; its first step is k and its steps run on from k without
                                         gaps; no evaluation at k; its syncs (N, default 2) stay on the sync
                                         schedule of incarnation 0; no sync checkpoint of the initial model
  resume_equiv <run> --from-iter K [--client R] [--rel X] [--abs Y] [--log TEXT] [--state-exact]
                                         a resumed run matches the uninterrupted one (E10, Q14, issue #56):
                                         incarnation 0 of client R ran uninterrupted; incarnation 1 resumed from
                                         its checkpoint (copied as ckpt.pt) and logged "Resumed from <ckpt.pt>:
                                         iteration K"; its steps run on from K (or from the start of K's gradient-
                                         accumulation cycle when it logged a restart) without gaps and every step
                                         loss, eval loss and sync iteration of incarnation 1 equals incarnation 0's
                                         at the same iteration within |d| <= max(Y, X*|a|) (default exact); TEXT
                                         (optional) is in incarnation 1's log; both exited 0; --state-exact: every
                                         checkpoint both wrote at the same iteration holds equal model and optimizer
                                         tensors (state_stats.json)
  round_timeout <run> --rounds N0,N1,...
                                         PS --round_timeout (Q13, issue #40; check only): the PS log of ps0 has
                                         at least one "Round r: aggregated k/n workers after timeout" with
                                         k < n and at least one "Round r: discarded stale update"; every client
                                         exited 0 (driver.json, no budget expiry) and logged N<r> syncs
  telemetry  <run> --clients N [--allow-missing t1,t2] [--require t3,t4] [--ps-require t5] [--no-ps]
             [--legacy pretraining|finetuning] [--task pretrain|finetune] [--method none|lora|...]
                                         contract v2 (docs/telemetry.md): points of the run's tag (<run>/run_tag)
                                         per `type`, role and rank in $GDLT_INFLUX_BUCKET during the run; every
                                         client has all contract-v2 client types (except the allowed ones, plus
                                         --require), the PS (role ps) all PS types (plus --ps-require) unless
                                         --no-ps; every point carries run/site/rank/role/task/method; the
                                         points of one client report share one timestamp (every loss_train,
                                         loss_eval, eval_f1 and compute_time point has a step_curr point of the
                                         same rank at the same time); contract v2.1: every gpu_util point has
                                         a `gpu` tag, and no step-report type (loss_train, lr_curr, mem_curr)
                                         shares a timestamp with an eval or sync report (loss_eval,
                                         compute_time), i.e. no stale value is resent; --legacy also requires
                                         the contract-v1 points (VIS_LEGACY_MEASUREMENT=1) for every client

  data_shard <run> --clients N [--mode client|none]
                                         data_shard (issue #37, Q12/E4s): every process of every client logged
                                         one "data_shard=<mode> shard <g>/<n> (<k> windows|examples, ...)" line
                                         (stdout and the logger copy count once);
                                         the shards are 0..n-1, each owned once; their training ranges are
                                         pairwise disjoint (mode client); n = N for single-process clients
check.json: {"pass": bool, "message": str, "values": {..., "compare": {...}}}; compare.py requires the
"compare" values of golden and candidate to be equal.
"""
import json
import os
import re
import subprocess
import sys
import datetime as dt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

V1_TYPES = ["data_received_tot", "data_sent_tot", "epoch_curr", "epoch_tot", "gpu_util", "loss_eval", "loss_train",
            "lr_curr", "mem_curr", "mem_peak", "mem_resv", "mem_resv_max", "rtt_avg_ms", "rtt_latest_ms", "step_curr", "step_tot"]
TIME_DEPENDENT = {"gpu_util"}   # reported by a 1 s polling thread
# contract v2 (P5): the v1 client types plus the timing phases and the byte counters of every sync round
V2_CLIENT_TYPES = V1_TYPES + ["bytes_down", "bytes_up", "compute_time", "down_time", "up_time", "wait_time"]
V2_PS_TYPES = ["aggregated_workers", "allreduce_ms", "bytes_in", "bytes_out", "round"]
PAIRED_WITH_STEP = ["loss_train", "loss_eval", "eval_f1", "compute_time"]   # same timestamp as a step_curr
# contract v2.1: types of the step report, and the marker types of the eval and sync reports; a step type at
# the timestamp of an eval or sync report would be a resent (stale) value
STEP_ONLY = ["loss_train", "lr_curr", "mem_curr"]
OTHER_REPORTS = ["loss_eval", "compute_time"]
TASKS = {"pretrain", "finetune"}
METHODS = {"none", "lora", "ravan", "hybrid_lora"}


def arg(argv, name, default=None, cast=str):
    return cast(argv[argv.index(name) + 1]) if name in argv else default


def write(run, ok, msg, values):
    with open(os.path.join(run, "check.json"), "w") as f:
        json.dump({"pass": bool(ok), "message": msg, "values": values}, f, indent=1)
    print(f"check: {'PASS' if ok else 'FAIL'} - {msg}")
    return 0 if ok else 1


def trace(run):
    clients, ps = {}, {}
    for name in os.listdir(os.path.join(run, "trace")):
        m = re.match(r"client(\d+)\.jsonl$", name)
        if m:
            clients[int(m.group(1))] = [json.loads(l) for l in open(os.path.join(run, "trace", name)) if l.strip()]
        m = re.match(r"ps(\d+)\.json$", name)
        if m:
            ps[int(m.group(1))] = json.load(open(os.path.join(run, "trace", name)))
    return clients, ps


def sync_ckpts(run, label):
    """{version: [ref]} of the sync checkpoints of one client; a ref is a file path when the file was kept
    (Q-tier, --keep-state) and "stats:<key>" otherwise (state_stats.json entry)."""
    out = {}
    pat = re.compile(r"sync-model_version-(\d+)-iter-(\d+)-epoch-(\d+)\.pt$")
    d = os.path.join(run, "state", label)
    if os.path.isdir(d):
        for n in sorted(os.listdir(d)):
            m = pat.match(n)
            if m:
                out.setdefault(int(m.group(1)), []).append(os.path.join(d, n))
    if not out:
        sp = os.path.join(run, "state", "state_stats.json")
        if os.path.exists(sp):
            for key in sorted(json.load(open(sp))):
                lab, _, n = key.partition("/")
                m = pat.match(n)
                if lab == label and m:
                    out.setdefault(int(m.group(1)), []).append("stats:" + key)
    return out


_STATS = {}


def model_diff(a, b):
    """max |d| over the model tensors (files), or over sum/abs_sum/max/min of the model tensors (stats)."""
    if not a.startswith("stats:") and not b.startswith("stats:"):
        import state as st
        return st.max_abs_diff(a, b, part="model")
    run = a.split("/state/")[0] if not a.startswith("stats:") else None
    if "stats" not in _STATS:
        _STATS["stats"] = json.load(open(os.path.join(_STATS["run"], "state", "state_stats.json")))
    st_all = _STATS["stats"]
    def entry(ref):
        if ref.startswith("stats:"):
            return st_all[ref[6:]]["tensors"]
        lab = os.path.basename(os.path.dirname(ref))
        return st_all[f"{lab}/{os.path.basename(ref)}"]["tensors"]
    ta = {k: v for k, v in entry(a).items() if k.startswith("model/")}
    tb = {k: v for k, v in entry(b).items() if k.startswith("model/")}
    if set(ta) != set(tb) or not ta:
        return float("inf"), "tensor names differ or no model tensors in the stats"
    worst, where = 0.0, None
    for k in ta:
        for f in ("sum", "abs_sum", "max", "min"):
            d = abs(ta[k][f] - tb[k][f])
            if where is None or d > worst:
                worst, where = d, f"{k}.{f} (stats)"
    del run
    return worst, where


def multi_ps(run, argv):
    rounds = arg(argv, "--rounds", 2, int)
    no_state = "--no-state" in argv
    clients, ps = trace(run)
    probs, vals = [], {"rounds": {}, "model_diffs": {}}
    for k, p in sorted(ps.items()):
        rr = p["rounds"]
        vals["rounds"][f"ps{k}"] = [(x["mode"], x["allreduced"]) for x in rr]
        if len(rr) != rounds:
            probs.append(f"ps{k}: {len(rr)} rounds, expected {rounds}")
        if any(x["mode"] != "allreduce" or not x["allreduced"] for x in rr):
            probs.append(f"ps{k}: a round without all-reduce")
        if k > 0 and not p["init"].get("from_ps0"):
            probs.append(f"ps{k}: initial model not received from PS0")
    if len(ps) < 2:
        probs.append(f"only {len(ps)} PS trace(s)")
    if no_state:
        syncs = {f"client{r}": sum(1 for e in ev if e["kind"] == "sync") for r, ev in sorted(clients.items())}
        vals["syncs"] = syncs
        if len(clients) < 2:
            probs.append(f"only {len(clients)} client trace(s)")
        probs += [f"{c}: {n} syncs, expected {rounds}" for c, n in syncs.items() if n != rounds]
        vals["compare"] = {"rounds": vals["rounds"], "syncs": syncs}
        return write(run, not probs, "; ".join(probs) or
                     f"{len(ps)} PSs x {rounds} all-reduce rounds; every client {rounds} syncs (no state compared)", vals)
    per_client = {r: sync_ckpts(run, f"client{r}") for r in clients}
    ranks = sorted(per_client)
    compared = 0
    for v in sorted(set.intersection(*(set(per_client[r]) for r in ranks)) if ranks else []):
        base = per_client[ranks[0]][v][0]
        for r in ranks[1:]:
            d, where = model_diff(base, per_client[r][v][0])
            vals["model_diffs"][f"v{v} client{ranks[0]}-client{r}"] = d
            compared += 1
            if d != 0.0:
                probs.append(f"version {v}: client{ranks[0]} and client{r} models differ (max |d| {d:.3g} at {where})")
    if compared == 0:
        probs.append("no common sync checkpoint version to compare the PS states")
    vals["compare"] = {"rounds": vals["rounds"]}
    return write(run, not probs, "; ".join(probs) or f"{len(ps)} PSs x {rounds} all-reduce rounds; client models equal at {compared} version(s)", vals)


def recovery(run, argv):
    rounds = arg(argv, "--rounds", 3, int)
    victim = arg(argv, "--victim", 1, int)
    ps_restore_log = arg(argv, "--ps-restore-log", "yes") != "no"
    extra = arg(argv, "--extra-problems", "")
    clients, ps = trace(run)
    probs, vals = [], {}
    probs += [x.strip() for x in extra.split(";") if x.strip()]
    drv = json.load(open(os.path.join(run, "driver.json"))) if os.path.exists(os.path.join(run, "driver.json")) else {}
    vals["exit"] = drv.get("exit", {})
    if f"client{victim}-r1" not in drv.get("final_clients", {}).values():
        probs.append(f"client{victim} was not relaunched")
    ev = clients.get(victim, [])
    first = [e for e in ev if e.get("inc", 0) == 0]
    second = [e for e in ev if e.get("inc", 0) == 1]
    s1 = [e for e in first if e["kind"] == "sync"]
    restore = [e for e in second if e["kind"] == "restore"]
    s2 = [e for e in second if e["kind"] == "sync"]
    vals["victim_syncs"] = [len(s1), len(s2)]
    vals["restored_version"] = restore[0]["version"] if restore else None
    if len(s1) < 1:
        probs.append("victim did not complete round 1 before the kill")
    if not restore:
        probs.append("relaunched victim did not restore from the PS")
    total_rounds = 0
    for k, p in sorted(ps.items()):
        rr = p["rounds"]
        total_rounds = max(total_rounds, len(rr))
        workers = [x["aggregated_workers"] for x in rr]
        vals[f"ps{k}_workers"] = workers
        vals[f"ps{k}_restored"] = p.get("restored", [])
        if len(rr) != rounds:
            probs.append(f"ps{k}: {len(rr)} rounds, expected {rounds}")
        expect = sum(1 for e in clients if e % len(ps) == k)
        if any(w != expect for w in workers):
            probs.append(f"ps{k}: aggregated workers {workers}, expected {expect} each round")
        if p.get("outdated"):
            probs.append(f"ps{k}: outdated gradients {p['outdated']}")
        if ps_restore_log and len(p.get("restored", [])) != 1:
            probs.append(f"ps{k}: {len(p.get('restored', []))} restored-worker sends, expected 1")
    if restore and s1 and restore[0]["version"] != 1:
        probs.append(f"restored version {restore[0]['version']}, expected 1 (kill after round 1)")
    # restored state == PS latest: the relaunch's version-v checkpoint equals what another client
    # (or the victim's first incarnation) loaded from the PS at version v
    v = restore[0]["version"] if restore else None
    mine = sync_ckpts(run, f"client{victim}-r1").get(v, [])
    refs = []
    for r in clients:
        if r != victim:
            refs += sync_ckpts(run, f"client{r}").get(v, [])
    refs += sync_ckpts(run, f"client{victim}").get(v, [])
    if v is not None and mine and refs:
        d, where = model_diff(mine[0], refs[0])
        vals["restored_vs_ps_model_max_abs_diff"] = d
        vals["restored_compared_with"] = os.path.relpath(refs[0], run)
        if d != 0.0:
            probs.append(f"restored model differs from the PS model of version {v} (max |d| {d:.3g} at {where})")
    elif v is not None:
        probs.append(f"no checkpoints of version {v} to compare the restored model (relaunch {len(mine)}, others {len(refs)})")
    if total_rounds < rounds:
        probs.append(f"training reached round {total_rounds}, expected {rounds}")
    vals["compare"] = {"victim_syncs": vals["victim_syncs"], "restored_version": vals["restored_version"],
                       **{k: vals[k] for k in vals if k.endswith("_workers")}}
    return write(run, not probs, "; ".join(probs) or
                 f"victim client{victim} killed after round 1, restored version {v}, restored model == PS model, {total_rounds} rounds", vals)


RE_RESUMED = re.compile(r"Resumed from (\S+): iteration (\d+), best_val_loss (\S+)")
RE_RESTART = re.compile(r"training restarts at iteration (\d+)")   # a resume inside a gradient-accumulation cycle
RE_REGULAR_CKPT = re.compile(r"^(?:best-)?(\d+)-(\d+)-[-+]?[\d.]+\.pt$")


def resume(run, argv):
    r = arg(argv, "--client", 0, int)
    rounds = arg(argv, "--rounds", 2, int)
    clients, ps = trace(run)
    probs, vals = [], {}
    drv = json.load(open(os.path.join(run, "driver.json"))) if os.path.exists(os.path.join(run, "driver.json")) else {}
    ex = drv.get("exit", {})
    vals["exit"] = ex
    for n in (f"client{r}", f"client{r}-r1"):
        if ex.get(n) != 0:
            probs.append(f"{n} exit {ex.get(n)}, expected 0")
    ev = clients.get(r, [])
    a = [e for e in ev if e.get("inc", 0) == 0]
    b = [e for e in ev if e.get("inc", 0) == 1]
    if not b:
        probs.append(f"client{r} has no resumed incarnation (inc 1) in the trace")
    # incarnation 0: its latest regular checkpoint and ckpt.pt (same bytes)
    stats_path = os.path.join(run, "state", "state_stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
    regular = []
    for key, st in stats.items():
        lab, _, name = key.partition("/")
        m = RE_REGULAR_CKPT.match(name)
        if lab == f"client{r}" and m:
            regular.append((int(m.group(1)), name, st.get("sha256")))
    latest = max(regular) if regular else None
    a_ckpt = stats.get(f"client{r}/ckpt.pt")
    vals["phase_a_latest"] = latest[1] if latest else None
    if latest is None:
        probs.append(f"client{r}: no regular checkpoint in phase A")
    elif a_ckpt is None:
        probs.append(f"client{r}: phase A wrote no ckpt.pt")
    elif a_ckpt.get("sha256") != latest[2]:
        probs.append(f"client{r}: ckpt.pt differs from the latest regular checkpoint {latest[1]}")
    k_a = latest[0] if latest else None
    vals["phase_a_ckpt_iter"] = k_a
    if a_ckpt is not None and a_ckpt.get("scalars", {}).get("iter_num") != k_a:
        probs.append(f"client{r}: ckpt.pt iter_num {a_ckpt.get('scalars', {}).get('iter_num')}, expected {k_a}")
    # incarnation 1: the Resumed line
    found = None
    for name in (f"client{r}-r1.train.log", f"client{r}-r1.log"):
        p = os.path.join(run, "logs", name)
        if os.path.exists(p):
            for line in open(p, errors="replace"):
                m = RE_RESUMED.search(re.sub(r"\x1b\[[0-9;]*m", "", line))
                if m:
                    found = m
                    break
        if found:
            break
    if not found:
        probs.append(f"client{r}-r1: no 'Resumed from ...' line")
        k = None
    else:
        k = int(found.group(2))
        vals["resumed_iter"] = k
        vals["resumed_best_val_loss"] = found.group(3)
        if not found.group(1).endswith("/ckpt/rank%d/ckpt.pt" % r) and not found.group(1).endswith("/ckpt.pt"):
            probs.append(f"client{r}-r1: resumed from {found.group(1)}, not a ckpt.pt")
        if k <= 0:
            probs.append(f"client{r}-r1: resumed at iteration {k}, expected > 0")
        if k_a is not None and k != k_a:
            probs.append(f"client{r}-r1: resumed at iteration {k}, phase A's latest checkpoint is iteration {k_a}")
        a_evals = [e["val_loss"] for e in a if e["kind"] == "eval" and e.get("val_loss") is not None]
        if a_evals and found.group(3) != f"{min(a_evals):.4f}":
            probs.append(f"client{r}-r1: best_val_loss {found.group(3)}, phase A's best eval {min(a_evals):.4f}")
    steps = [e["iter"] for e in b if e["kind"] == "step"]
    vals["phase_b_steps"] = [steps[0], steps[-1], len(steps)] if steps else []
    restart = _restart_iter(run, r)
    vals["restart_iter"] = restart
    if not steps:
        probs.append(f"client{r}-r1: no step lines")
    elif k is not None:
        first = restart if restart is not None else k
        if steps[0] != first:
            probs.append(f"client{r}-r1: first step {steps[0]}, expected {first} (the resumed iteration {k}"
                         + (f", restarted at the start of its accumulation cycle {restart})" if restart is not None else ")"))
        if steps != list(range(steps[0], steps[0] + len(steps))):
            probs.append(f"client{r}-r1: steps not contiguous from {steps[0]}")
    b_evals = [e["iter"] for e in b if e["kind"] == "eval"]
    vals["phase_b_evals"] = b_evals
    if k is not None and k in b_evals:
        probs.append(f"client{r}-r1: evaluated again at the resumed iteration {k}")
    a_sync = [e["iter"] for e in a if e["kind"] == "sync"]
    b_sync = [e["iter"] for e in b if e["kind"] == "sync"]
    vals["syncs"] = [a_sync, b_sync]
    if len(b_sync) != rounds:
        probs.append(f"client{r}-r1: {len(b_sync)} syncs, expected {rounds}")
    if a_sync:
        period = a_sync[0] + 1
        off = [i for i in b_sync if (i + 1) % period]
        if off:
            probs.append(f"client{r}-r1: syncs {off} off phase A's schedule (every {period} iterations)")
    b_names = [e["name"] for e in b if e["kind"] == "ckpt"]
    if any(n.startswith("sync-model_version-") and "-iter-0-" in n for n in b_names):
        probs.append(f"client{r}-r1: wrote a sync checkpoint of the initial model")
    vals["phase_b_ckpts"] = sorted(b_names)
    vals["compare"] = {k2: vals.get(k2) for k2 in ("phase_a_ckpt_iter", "resumed_iter", "resumed_best_val_loss",
                                                 "restart_iter", "phase_b_steps", "phase_b_evals", "syncs")}
    return write(run, not probs, "; ".join(probs) or
                 f"resumed at iteration {k} from ckpt.pt (= {vals['phase_a_latest']}), first step {steps[0] if steps else None}, "
                 f"syncs {b_sync} on the schedule of phase A {a_sync}", vals)


def _restart_iter(run, r):
    """The iteration a resumed incarnation restarted at inside a gradient-accumulation cycle (None: no restart)."""
    for name in (f"client{r}-r1.train.log", f"client{r}-r1.log"):
        p = os.path.join(run, "logs", name)
        if os.path.exists(p):
            m = RE_RESTART.search(re.sub(r"\x1b\[[0-9;]*m", "", open(p, errors="replace").read()))
            if m:
                return int(m.group(1))
    return None


CKPT_ITER = re.compile(r"^(?:(best)-|)(\d+)-\d+-.*\.pt$|^sync-model_version-\d+-iter-(\d+)-epoch-\d+\.pt$")


def _state_exact(run, r, probs, vals):
    """--state-exact: every checkpoint both incarnations wrote at the same iteration (regular / best by iteration,
    sync by iteration: the versions differ) holds the same model and optimizer tensors (state_stats.json: shape,
    sum, abs_sum, max, min equal) and the same iter_num."""
    sp = os.path.join(run, "state", "state_stats.json")
    stats = json.load(open(sp)) if os.path.exists(sp) else {}
    by = {}
    for key, st in stats.items():
        lab, _, name = key.partition("/")
        m = CKPT_ITER.match(name)
        if lab in (f"client{r}", f"client{r}-r1") and m:
            kind = "sync" if m.group(3) else "regular"
            it = int(m.group(3) or m.group(2))
            by.setdefault((kind, it), {})[lab] = (name, st)
    compared = []
    for (kind, it), both in sorted(by.items()):
        if len(both) != 2:
            continue
        (na, a), (nb, b) = both[f"client{r}"], both[f"client{r}-r1"]
        ta, tb = a.get("tensors", {}), b.get("tensors", {})
        diff = [k for k in sorted(set(ta) | set(tb)) if ta.get(k) != tb.get(k)]
        if a.get("scalars", {}).get("iter_num") != b.get("scalars", {}).get("iter_num"):
            diff.append("iter_num")
        compared.append(f"{kind} {it}: {len(ta)} tensors")
        if diff or not ta:
            probs.append(f"{kind} checkpoint of iteration {it} ({na} vs {nb}): {len(diff)} tensors differ "
                         f"(first: {diff[:2]})")
    vals["state_compared"] = compared
    if not compared:
        probs.append("--state-exact: no checkpoint written by both incarnations at the same iteration")


def resume_equiv(run, argv):
    r = arg(argv, "--client", 0, int)
    k = arg(argv, "--from-iter", None, int)
    rel = arg(argv, "--rel", 0.0, float)
    tol_abs = arg(argv, "--abs", 0.0, float)
    want_log = arg(argv, "--log", None)
    state_exact = "--state-exact" in argv
    clients, _ = trace(run)
    probs, vals = [], {}
    drv = json.load(open(os.path.join(run, "driver.json"))) if os.path.exists(os.path.join(run, "driver.json")) else {}
    ex = drv.get("exit", {})
    vals["exit"] = ex
    for n in (f"client{r}", f"client{r}-r1"):
        if ex.get(n) != 0:
            probs.append(f"{n} exit {ex.get(n)}, expected 0")
    ev = clients.get(r, [])
    a = [e for e in ev if e.get("inc", 0) == 0]
    b = [e for e in ev if e.get("inc", 0) == 1]
    texts = []
    for name in (f"client{r}-r1.train.log", f"client{r}-r1.log"):
        p = os.path.join(run, "logs", name)
        if os.path.exists(p):
            texts.append(re.sub(r"\x1b\[[0-9;]*m", "", open(p, errors="replace").read()))
    text = "\n".join(texts)
    m = RE_RESUMED.search(text)
    if not m:
        probs.append(f"client{r}-r1: no 'Resumed from ...' line")
    else:
        vals["resumed_iter"] = int(m.group(2))
        if k is not None and int(m.group(2)) != k:
            probs.append(f"client{r}-r1: resumed at iteration {m.group(2)}, expected {k}")
    if want_log and want_log not in text:
        probs.append(f"client{r}-r1: no line with '{want_log}'")

    def within(x, y):
        return abs(x - y) <= max(tol_abs, rel * abs(x))

    a_steps = {e["iter"]: e["loss"] for e in a if e["kind"] == "step" and e.get("loss") is not None}
    b_steps = [(e["iter"], e["loss"]) for e in b if e["kind"] == "step" and e.get("loss") is not None]
    if not b_steps:
        probs.append(f"client{r}-r1: no step lines")
    else:
        its = [i for i, _ in b_steps]
        restart = _restart_iter(run, r)
        vals["restart_iter"] = restart
        first = restart if restart is not None else k
        if first is not None and its[0] != first:
            probs.append(f"client{r}-r1: first step {its[0]}, expected {first}")
        if its != list(range(its[0], its[0] + len(its))):
            probs.append(f"client{r}-r1: steps not contiguous from {its[0]}")
        missing = [i for i in its if i not in a_steps]
        if missing:
            probs.append(f"client{r}: the uninterrupted run has no steps {missing[:3]}... of the resumed run")
        diffs = [(abs(a_steps[i] - x), i, a_steps[i], x) for i, x in b_steps if i in a_steps]
        worst = max(diffs) if diffs else (0.0, None, None, None)
        vals["steps_compared"] = len(diffs)
        vals["step_loss_max_abs"] = worst[0]
        bad = [d for d in diffs if not within(d[2], d[3])]
        if bad:
            d = bad[0]
            probs.append(f"{len(bad)} of {len(diffs)} step losses differ beyond the tolerance (first: iteration {d[1]} "
                         f"{d[2]} vs {d[3]})")
    a_evals = {e["iter"]: e["val_loss"] for e in a if e["kind"] == "eval" and e.get("val_loss") is not None}
    b_evals = [(e["iter"], e["val_loss"]) for e in b if e["kind"] == "eval" and e.get("val_loss") is not None]
    vals["evals"] = [[i, a_evals.get(i), x] for i, x in b_evals]
    for i, x in b_evals:
        if i not in a_evals or not within(a_evals[i], x):
            probs.append(f"client{r}-r1: eval at {i} = {x}, uninterrupted {a_evals.get(i)}")
    a_sync = [e["iter"] for e in a if e["kind"] == "sync"]
    b_sync = [e["iter"] for e in b if e["kind"] == "sync"]
    vals["syncs"] = [a_sync, b_sync]
    off = [i for i in b_sync if i not in a_sync]
    if off or not b_sync:
        probs.append(f"client{r}-r1: syncs {b_sync} not among the uninterrupted run's {a_sync}")
    if state_exact:
        _state_exact(run, r, probs, vals)
    vals["compare"] = {k2: vals.get(k2) for k2 in ("resumed_iter", "syncs")}
    return write(run, not probs, "; ".join(probs) or
                 f"resumed at iteration {vals.get('resumed_iter')}: {vals.get('steps_compared')} steps, "
                 f"{len(b_evals)} evals and syncs {b_sync} match the uninterrupted run (max |d| step loss "
                 f"{vals.get('step_loss_max_abs')})"
                 + (f"; checkpoints equal: {', '.join(vals.get('state_compared', []))}" if state_exact else ""), vals)


SHARD_RE = re.compile(r"data_shard=(\w+) shard (\d+)/(\d+) \((\d+) (windows|examples), "
                      r"(?:window starts|examples) \[(\d+), (\d+)\)\)")


def data_shard(run, argv):
    nclients = arg(argv, "--clients", 2, int)
    mode = arg(argv, "--mode", "client")
    probs, shards = [], {}
    logs = sorted(f for f in os.listdir(os.path.join(run, "logs")) if re.match(r"client\d+\.log$", f))
    if len(logs) != nclients:
        probs.append(f"{len(logs)} client logs, expected {nclients}")
    for name in logs:
        found = (SHARD_RE.search(l) for l in open(os.path.join(run, "logs", name), errors="replace"))
        lines = sorted({m.groups() for m in found if m})   # print and logger.info write the same line
        if not lines:
            probs.append(f"{name}: no data_shard line")
        for md, g, n, k, unit, a, b in lines:
            if md != mode:
                probs.append(f"{name}: data_shard={md}, expected {mode}")
            key = int(g)
            if key in shards:
                probs.append(f"shard {g} logged twice ({shards[key]['log']}, {name})")
            shards[key] = {"log": name, "n": int(n), "items": int(k), "unit": unit, "range": [int(a), int(b)]}
            if int(b) - int(a) != int(k):
                probs.append(f"{name}: shard {g} range [{a}, {b}) does not hold {k} {unit}")
    counts = {s["n"] for s in shards.values()}
    if len(counts) != 1:
        probs.append(f"shard counts differ: {sorted(counts)}")
    elif mode == "client":
        n = counts.pop()
        if sorted(shards) != list(range(n)):
            probs.append(f"shards {sorted(shards)} logged, expected 0..{n - 1}")
        if n < nclients:
            probs.append(f"{n} shards for {nclients} clients")
        ranges = sorted((s["range"][0], s["range"][1], g) for g, s in shards.items())
        for (a0, b0, g0), (a1, b1, g1) in zip(ranges, ranges[1:]):
            if a1 < b0:
                probs.append(f"shards {g0} [{a0}, {b0}) and {g1} [{a1}, {b1}) overlap")
    vals = {"shards": {str(g): s for g, s in sorted(shards.items())}}
    vals["compare"] = {"shards": {str(g): [s["n"], s["items"], s["range"]] for g, s in sorted(shards.items())}}
    desc = ", ".join(f"{g}/{s['n']} [{s['range'][0]}, {s['range'][1]}) {s['log']}" for g, s in sorted(shards.items()))
    return write(run, not probs, "; ".join(probs) or f"data_shard={mode}: {desc}; disjoint", vals)


def _influx(*args):
    p = subprocess.run([sys.executable, os.path.join(HERE, "influx_tool.py"), *args],
                       capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.strip()[:200] or f"influx_tool {args[0]} exit {p.returncode}")
    return json.loads(p.stdout)


def telemetry(run, argv):
    n = arg(argv, "--clients", 1, int)
    allow_missing = set(filter(None, arg(argv, "--allow-missing", "").split(",")))
    require = [t for t in arg(argv, "--require", "").split(",") if t]   # extra types every client must report
    ps_require = [t for t in arg(argv, "--ps-require", "").split(",") if t]
    want_ps = "--no-ps" not in argv
    legacy = arg(argv, "--legacy", None)
    want_task = arg(argv, "--task", None)
    want_method = arg(argv, "--method", None)
    drv = json.load(open(os.path.join(run, "driver.json")))
    start = drv["driver_start"]
    end = dt.datetime.strptime(drv["driver_end"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    stop = (end + dt.timedelta(seconds=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    tag_file = os.path.join(run, "run_tag")
    tag = open(tag_file).read().strip() if os.path.exists(tag_file) else None
    probs = []
    if not tag:
        probs.append("no run tag (<run>/run_tag): counting every backbone point of the window")
    try:
        res = _influx("count", "--start", start, "--stop", stop, *(["--run", tag] if tag else []))
    except Exception as e:
        return write(run, False, f"influx count failed: {e}", {})
    res["run_tag"] = tag
    client_types = [t for t in V2_CLIENT_TYPES if t not in allow_missing] + require
    ps_types = V2_PS_TYPES + ps_require if want_ps else []
    missing = [t for t in V2_CLIENT_TYPES + require + ps_types if t not in res["types"]]
    res.update(missing_types=missing, allowed_missing=sorted(allow_missing), required_extra=require,
               ps_required=ps_types)
    want = {f"client:{r}" for r in range(n)} | ({"ps:ps"} if want_ps else set())
    if not want <= set(res["clients"]):
        probs.append(f"writers {sorted(res['clients'])}, expected {sorted(want)}")
    for who, types in [(f"client:{r}", client_types) for r in range(n)] + ([("ps:ps", ps_types)] if want_ps else []):
        lack = [t for t in types if f"{t}|{who}" not in res["by"]]
        if lack:
            probs.append(f"{who} lacks {lack}")
    if res.get("untagged"):
        probs.append(f"{res['untagged']} points without one of the tags run/site/rank/role/task/method")
    tags = res.get("tags", {})
    if not set(tags.get("task", [])) <= TASKS or (want_task and tags.get("task") != [want_task]):
        probs.append(f"task tags {tags.get('task')}")
    if not set(tags.get("method", [])) <= METHODS or (want_method and tags.get("method") != [want_method]):
        probs.append(f"method tags {tags.get('method')}")
    if not set(tags.get("role", [])) <= {"client", "ps"}:
        probs.append(f"role tags {tags.get('role')}")
    # one timestamp per client report: the paired types sit on a step_curr point of the same rank
    pairing = {}
    if tag:
        try:
            tm = _influx("times", "--start", start, "--stop", stop, "--run", tag,
                         "--types", ",".join(sorted(set(["step_curr"] + PAIRED_WITH_STEP + STEP_ONLY + OTHER_REPORTS))))
        except Exception as e:
            tm = {}
            probs.append(f"influx times failed: {e}")
        for rank, by_type in sorted(tm.items()):
            steps = set(by_type.get("step_curr", []))
            for t in PAIRED_WITH_STEP:
                pts = by_type.get(t, [])
                lone = sum(1 for x in pts if x not in steps)
                pairing[f"{t}|{rank}"] = [len(pts), lone]
                if lone:
                    probs.append(f"rank {rank}: {lone}/{len(pts)} {t} points without a step_curr at the same time")
            other = set().union(*(by_type.get(t, []) for t in OTHER_REPORTS))
            for t in STEP_ONLY:
                stale = sum(1 for x in by_type.get(t, []) if x in other)
                pairing[f"{t}|{rank}|in_eval_or_sync"] = stale
                if stale:
                    probs.append(f"rank {rank}: {stale} {t} points resent by an eval or sync report")
    res["pairing"] = pairing
    # contract v2.1: gpu_util carries the local rank as tag `gpu`
    gpu_tags = res.get("gpu_tags", {})
    for who in sorted(k for k in res["clients"] if k.startswith("client:")):
        if f"gpu_util|{who}" in res["by"] and (not gpu_tags.get(who) or "" in gpu_tags.get(who, [])):
            probs.append(f"{who}: gpu_util points without a gpu tag ({gpu_tags.get(who)})")
    if legacy:
        try:
            v1 = _influx("count", "--start", start, "--stop", stop, "--measurement", legacy)
        except Exception as e:
            v1 = {"types": {}, "clients": {}, "by": {}}
            probs.append(f"influx count ({legacy}) failed: {e}")
        res["legacy"] = v1
        v1_types = [t for t in V1_TYPES if t not in allow_missing]
        for r in range(n):
            lack = [t for t in v1_types if f"{t}|Worker {r}" not in v1["by"]]
            if lack:
                probs.append(f"legacy {legacy}: Worker {r} lacks {lack}")
    res["compare"] = {k: v for k, v in res["by"].items() if k.split("|")[0] not in TIME_DEPENDENT}
    note = f"; missing (allowed): {sorted(set(missing) & allow_missing)}" if set(missing) & allow_missing else ""
    leg = f"; legacy {legacy}: {sum(res['legacy']['types'].values())} points" if legacy else ""
    return write(run, not probs, "; ".join(probs[:5]) or
                 f"run {tag}: {sum(res['types'].values())} points, {len(res['types'])} types, writers "
                 f"{sorted(res['clients'])}, tags ok, report timestamps paired{leg}{note}", res)


RE_TIMEOUT_AGG = re.compile(r"Round (\d+): aggregated (\d+)/(\d+) workers after timeout")
RE_STALE = re.compile(r"Round (\d+): discarded stale update from worker (\S+) \(version (-?\d+) < (-?\d+)\)")


def round_timeout(run, argv):
    rounds = [int(x) for x in arg(argv, "--rounds", "").split(",") if x]
    clients, _ = trace(run)
    drv = json.load(open(os.path.join(run, "driver.json"))) if os.path.exists(os.path.join(run, "driver.json")) else {}
    probs = []
    log = os.path.join(run, "logs", "ps0.log")
    text = open(log, errors="replace").read() if os.path.exists(log) else ""
    timed_out = [tuple(int(g) for g in m.groups()) for m in RE_TIMEOUT_AGG.finditer(text)]
    stale = [(int(m.group(1)), int(m.group(3)), int(m.group(4))) for m in RE_STALE.finditer(text)]
    partial = [t for t in timed_out if t[1] < t[2]]
    if not text:
        probs.append("no PS log (logs/ps0.log)")
    if not partial:
        probs.append(f"no round aggregated with fewer workers after timeout ({len(timed_out)} timed-out rounds)")
    if not stale:
        probs.append("no discarded stale update")
    if any(v >= cur for _, v, cur in stale):
        probs.append(f"a 'stale' update not older than the current version: {stale}")
    if drv.get("timeout"):
        probs.append("budget expired")
    if drv.get("abort"):
        probs.append(f"driver abort: {drv['abort']}")
    exits = drv.get("exit", {})
    syncs = {}
    for r, n in enumerate(rounds):
        name = f"client{r}"
        if exits.get(name) != 0:
            probs.append(f"{name} exit {exits.get(name)}")
        syncs[name] = sum(1 for e in clients.get(r, []) if e.get("kind") == "sync")
        if syncs[name] != n:
            probs.append(f"{name}: {syncs[name]} syncs, expected {n}")
    vals = {"timed_out_rounds": timed_out, "stale_updates": stale, "syncs": syncs, "exits": exits,
            "compare": {}}
    return write(run, not probs, "; ".join(probs) or
                 f"{len(timed_out)} rounds aggregated after timeout ({len(partial)} with fewer workers), "
                 f"{len(stale)} stale updates discarded; syncs {syncs}; clients exit 0", vals)


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    run = os.path.abspath(argv[2])
    _STATS["run"] = run
    fn = {"multi_ps": multi_ps, "recovery": recovery, "data_shard": data_shard, "resume": resume,
          "resume_equiv": resume_equiv, "round_timeout": round_timeout, "telemetry": telemetry}.get(argv[1])
    if fn is None:
        sys.exit(__doc__)
    sys.exit(fn(run, argv[3:]))


if __name__ == "__main__":
    main(sys.argv)
