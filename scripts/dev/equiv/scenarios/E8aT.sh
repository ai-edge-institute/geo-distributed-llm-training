# shellcheck shell=bash
# E8aT - telemetry variant of E8a: E8a (LoRA QA, GPT-2 on full SQuAD, 1 PS + 2 clients on 2 cards, 2 rounds) with
# --enable_stats_upload on clients and PS (telemetry contract v2.1, docs/telemetry.md; settings in _telemetry.sh).
# Training is E8a unchanged: compare with golden/refactor-merged/E8a, --profile gpu --scenario-alias E8aT=E8a.
# Check: the contract check (checks.py telemetry) with eval_f1, eval_em.
source "$H/scenarios/E8a.sh"
SCN_CLIENT_ARGS="--enable_stats_upload"
SCN_NOTE="E8aT: E8a with telemetry contract v2.1 (--enable_stats_upload on clients and PS)"
source "$H/scenarios/_telemetry.sh"
scn_launch_env() { tel_launch_env; }
scn_check() { "$GDLT_PY" "$H/checks.py" telemetry "$OUT" --clients "$SCN_CLIENTS" --task finetune --method lora --require eval_f1,eval_em; }
