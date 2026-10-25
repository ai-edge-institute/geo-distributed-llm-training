# shellcheck shell=bash
# E8cT - telemetry variant of E8c: E8c (hybrid LoRA QA, GPT-2 on full SQuAD, 1 PS + 2 clients on 2 cards, 2 rounds)
# with --enable_stats_upload on clients and PS (telemetry contract v2.1, docs/telemetry.md; settings in _telemetry.sh).
# Training is E8c unchanged: compare with golden/refactor-merged/E8c, --profile gpu --scenario-alias E8cT=E8c.
# Check: the contract check (checks.py telemetry) with eval_f1, eval_em and the hybrid LoRA types.
source "$H/scenarios/E8c.sh"
SCN_CLIENT_ARGS="--enable_stats_upload"
SCN_NOTE="E8cT: E8c with telemetry contract v2.1 (--enable_stats_upload on clients and PS)"
source "$H/scenarios/_telemetry.sh"
scn_launch_env() { tel_launch_env; }
scn_check() { "$GDLT_PY" "$H/checks.py" telemetry "$OUT" --clients "$SCN_CLIENTS" --task finetune --method hybrid_lora --require eval_f1,eval_em,idle_latest_ms,idle_avg_ms,big_steps_latest,big_steps_all; }
