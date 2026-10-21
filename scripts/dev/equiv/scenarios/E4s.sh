# shellcheck shell=bash
# E4s - E4 (GPT-2 124M FedAvg, 1 PS + 3 clients, one card each, torchrun nproc 1, 3 rounds x 20 big steps)
# with the YAML key data_shard: client (issue #37): client r trains on shard r/3 of the OpenWebText windows.
# fedavg profile, compared with its own golden (E4 itself stays the data_shard: none reference).
# Check (checks.py data_shard): shards 0, 1, 2 of 3, one per client, with disjoint window ranges.
source "$(dirname "${BASH_SOURCE[0]}")/E4.sh"
SCN_YAML+=(data_shard=client)
scn_check() { "$GDLT_PY" "$H/checks.py" data_shard "$OUT" --clients "$SCN_CLIENTS" --mode client; }
