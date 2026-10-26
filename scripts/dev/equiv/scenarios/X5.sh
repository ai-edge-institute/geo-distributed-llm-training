# shellcheck shell=bash
# X5 - parameter-server restart with client --ps_reconnect (issue #55), modelled on X3 / Q4: 1 PS + 2 baby clients
# on one card (the Q4 set-up: sync every 50 big steps, 4 rounds), both clients with --ps_reconnect 300. The PS is
# SIGKILLed between rounds 2 and 3 (at client 0's first step line after its second sync) and started again on the
# same port 5 s later (a fresh process with its own log folder, work/ps0r1). The clients' round-3 upload fails
# (unreachable, or refused as a session of the earlier PS), they reconnect and join again: worker 0 re-bootstraps the
# fresh PS with its last global model (version 2), worker 1 downloads it, both reset to it and finish rounds 3 and 4
# (versions 3 and 4). Check only (no golden): both clients exit 0 with 4 completed syncs and one rejoin each, worker 0
# re-bootstrapped and worker 1 downloaded, the fresh PS took version 2 from worker 0 and sent versions 3 and 4, the
# clients' sync checkpoints carry versions 0-3 (the numbering continues across the restart; pretraining writes no sync
# checkpoint for its last round).
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=gpu
SCN_TIER=Q
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=50
SCN_ROUNDS=4
SCN_YAML=(device=cuda log_interval=1 eval_interval=50 eval_iters=5 max_checkpoints=2 max_sync_checkpoints=100)
SCN_CLIENT_ARGS="--ps_reconnect 300"
SCN_BUDGET=600
SCN_NOTE="X5: PS SIGKILLed between rounds 2 and 3 and restarted on the same port; clients --ps_reconnect re-bootstrap it"
scn_after_launch() {
    local t0 cmd
    t0=$(date +%s)
    until (( $(grep -ac "Time taken to load model parameters" "$OUT/logs/client0.log" 2>/dev/null) >= 2 )); do
        gdlt_alive "${PIDS[client0]}" || { gdlt_log "X5: client0 exited before its second sync"; return 1; }
        (( $(date +%s) - t0 > 300 )) && { gdlt_log "X5: no second sync of client0 in 300 s"; return 1; }
        sleep 0.2
    done
    gdlt_log "X5: killing ps0 between rounds 2 and 3"
    echo "$(date -u +%FT%TZ) SIGKILL ps0 after client0's round 2" >> "$OUT/logs/fault.log"
    gdlt_stop ps0 KILL
    sleep 5
    cmd=$(scn_ps_cmd 0)
    mkdir -p "$OUT/work/ps0r1"
    gdlt_start ps0r1 "" "${cmd//$OUT\/work\/ps0\//$OUT/work/ps0r1/}"
    PIDS[ps0]=${PIDS[ps0r1]}   # the driver watches ps0: the fresh process
    t0=$(date +%s)
    until ss -Htln "sport = :${PS_PORTS[0]}" | grep -q .; do
        gdlt_alive "${PIDS[ps0r1]}" || { gdlt_log "X5: the fresh PS exited before listening"; return 1; }
        (( $(date +%s) - t0 > 120 )) && { gdlt_log "X5: the fresh PS is not listening after 120 s"; return 1; }
        sleep 0.5
    done
    echo "$(date -u +%FT%TZ) fresh PS ps0r1 listening on ${PS_PORTS[0]}" >> "$OUT/logs/fault.log"
    gdlt_log "X5: fresh PS listening on ${PS_PORTS[0]}"
}
scn_check() {
    CUDA_VISIBLE_DEVICES="" "$GDLT_PY" - "$OUT" "$SCN_ROUNDS" <<'PYEOF'
import json, os, re, sys
out, rounds = sys.argv[1], int(sys.argv[2])
probs, vals = [], {}
read = lambda p: open(p, errors="replace").read() if os.path.exists(p) else ""
drv = json.load(open(os.path.join(out, "driver.json"))) if os.path.exists(os.path.join(out, "driver.json")) else {}
stats_path = os.path.join(out, "state", "state_stats.json")   # checkpoint names (state.py collect ran before)
stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}
if drv.get("timeout"):
    probs.append("budget expired")
if drv.get("abort"):
    probs.append(f"driver abort: {drv['abort']}")
for r, how in ((0, "re-bootstrapped"), (1, "downloaded the model the parameter server was re-bootstrapped with")):
    name = f"client{r}"
    if drv.get("exit", {}).get(name) != 0:
        probs.append(f"{name} exit {drv.get('exit', {}).get(name)}")
    log, train = read(os.path.join(out, "logs", f"{name}.log")), read(os.path.join(out, "logs", f"{name}.train.log"))
    syncs = train.count("Received updated parameters from parameter server")
    rejoins = re.findall(r"Rejoined the parameter server .*", train)
    versions = sorted({int(m.group(1)) for key in stats if key.startswith(f"{name}/")
                       for m in [re.search(r"/sync-model_version-(\d+)-", key)] if m})
    vals[name] = {"syncs": syncs, "rejoins": len(rejoins), "checkpoint_versions": versions}
    if syncs != rounds:
        probs.append(f"{name}: {syncs} completed syncs, expected {rounds}")
    if len(rejoins) != 1 or how not in rejoins[0]:
        probs.append(f"{name}: rejoin lines {rejoins[:2]} (expected one with '{how}')")
    elif "(version 2 -> 2)" not in rejoins[0]:
        probs.append(f"{name}: rejoined at another version: {rejoins[0][:200]}")
    # pretraining writes no sync checkpoint for the round that reaches --max_sync_rounds: versions 0 .. rounds-1
    if versions != list(range(rounds)):
        probs.append(f"{name}: sync checkpoint versions {versions}, expected 0-{rounds - 1}")
    if "Traceback" in log:
        probs.append(f"{name}: traceback")
fresh = read(os.path.join(out, "logs", "ps0r1.log"))
sent = sorted({int(v) for v in re.findall(r"Sent updated parameters \(version (\d+)\)", fresh)})
vals["fresh_ps"] = {"versions_sent": sent}
if not re.search(r"Worker 0 joined \(reconnect\).*uploads the initial model", fresh):
    probs.append("fresh PS: no reconnect join of worker 0 that uploads the initial model")
if not re.search(r"Worker 1 joined \(reconnect\).*downloads the initial model", fresh):
    probs.append("fresh PS: no reconnect join of worker 1 that downloads the initial model")
if "Received initial model and initialized optimizer" not in fresh:
    probs.append("fresh PS: no initial model")
if sent != list(range(3, rounds + 1)):
    probs.append(f"fresh PS: sent versions {sent}, expected 3-{rounds}")
ok = not probs
msg = "; ".join(probs) if probs else (f"ok: PS restarted between rounds 2 and 3; worker 0 re-bootstrapped it with version 2, "
                                    f"worker 1 downloaded it; both clients {rounds} syncs, checkpoint versions 0-{rounds - 1}; "
                                    f"fresh PS sent versions {sent}")
json.dump({"pass": ok, "message": msg, "values": dict(vals, compare={})}, open(os.path.join(out, "check.json"), "w"), indent=1)
print(msg)
sys.exit(0 if ok else 1)
PYEOF
}
