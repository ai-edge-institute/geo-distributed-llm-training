# shellcheck shell=bash
# E8bT - telemetry variant of E8b: E8b (RAVAN QA, GPT-2 on full SQuAD, 1 PS + 2 clients on 2 cards, 2 rounds) with
# --enable_stats_upload on clients and PS (telemetry contract v2.1, docs/telemetry.md; settings in _telemetry.sh).
# Training is E8b unchanged: compare with golden/refactor-merged/E8b, --profile gpu --scenario-alias E8bT=E8b.
# Check: the contract check (checks.py telemetry) with eval_f1, eval_em.
source "$H/scenarios/E8b.sh"
SCN_CLIENT_ARGS="--enable_stats_upload"
SCN_NOTE="E8bT: E8b with telemetry contract v2.1 (--enable_stats_upload on clients and PS)"
source "$H/scenarios/_telemetry.sh"
scn_launch_env() { tel_launch_env; }
scn_check() { "$GDLT_PY" "$H/checks.py" telemetry "$OUT" --clients "$SCN_CLIENTS" --task finetune --method ravan --require eval_f1,eval_em; }
