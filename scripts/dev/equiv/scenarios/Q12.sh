# shellcheck shell=bash
# Q12 - per-client data sharding (issue #37): Q2's topology (1 PS + 2 single-process baby clients on one card,
# sync every 5 big steps, 3 rounds) with the YAML key data_shard: client. gpu profile.
# Check (checks.py data_shard): each client logged one "data_shard=client shard <g>/2" line, the shards are 0
# and 1, and their training window ranges are disjoint (client 0 reads the first half of train.bin, client 1
# the second half).
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=gpu
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=3
SCN_YAML+=(data_shard=client)
scn_check() { "$GDLT_PY" "$H/checks.py" data_shard "$OUT" --clients "$SCN_CLIENTS" --mode client; }
