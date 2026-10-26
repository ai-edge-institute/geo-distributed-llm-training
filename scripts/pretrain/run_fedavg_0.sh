#!/bin/bash
# FedAvg configuration, client 0 of 3 (client/config/openwebtext_0_fedavg.yaml) against scripts/ps/run_ps_fedavg.sh
# (port 4343, 3 workers). One torchrun process per card.
#
# Usage: scripts/pretrain/run_fedavg_0.sh [cards] [ps_host] [client.main options...]
#   cards    comma list of CUDA device indices (default SITE_CUDA_ID from the environment, else 0)
#   ps_host  parameter-server host (default localhost)
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
. scripts/pretrain/_cards.sh

SYNC_STEPS=150         # big steps between two syncs; not exported (pydantic would also read it as the client default)
MAX_SYNC_ROUNDS=200    # 33 hrs, with 10 mins sync interval -> 33*6 = 198 rounds; not exported either
CARDS=${SITE_CUDA_ID:-0}
PS_ADDR=localhost
if [[ $# -gt 0 && "$1" != -* ]]; then [[ -z "$1" ]] || CARDS=$1; shift; fi
if [[ $# -gt 0 && "$1" != -* ]]; then [[ -z "$1" ]] || PS_ADDR=$1; shift; fi
gdlt_cards "$CARDS"

echo "Sync steps: $SYNC_STEPS"
echo "Max Sync Rounds: $MAX_SYNC_ROUNDS"
echo "Cards $CUDA_VISIBLE_DEVICES ($NPROC process(es)), parameter server $PS_ADDR:4343"
exec torchrun --standalone --nproc_per_node="$NPROC" -m client.main --config "client/config/openwebtext_0_fedavg.yaml" --rpc_worker_rank 0 --rpc_num_workers 3 --rpc_master_addr="$PS_ADDR" --save_on_sync --sync_mode "sync" --sync_steps $SYNC_STEPS --max_sync_rounds $MAX_SYNC_ROUNDS --rpc_master_port 4343 "$@"
