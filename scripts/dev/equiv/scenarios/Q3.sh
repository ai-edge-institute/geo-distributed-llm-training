# shellcheck shell=bash
# Q3 - pretrain, multi-PS: 2 PS (gloo, CPU) x 1 client each, ps_sync_interval 1, 2 rounds, one card. gpu profile.
# Topology of the former scripts/ci/test_ps{0,1}.sh + test_client{0,1}.sh (removed in P7.12; see "RFC criterion"
# in docs/validation.md): client 0 -> PS0, client 1 -> PS1, both with
# rpc_worker_rank 0 (so both clients get the same seed and the same data order - baseline behaviour);
# only PS0 accepts the initial upload and broadcasts it to PS1.
# Check: every PS ran 2 all-reduce rounds; the two clients hold identical models at every version both saved.
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=gpu
SCN_GPUS=1
SCN_PS=2
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=2
SCN_PS_SYNC_INTERVAL=1
scn_check() { "$GDLT_PY" "$H/checks.py" multi_ps "$OUT" --rounds "$SCN_ROUNDS"; }
