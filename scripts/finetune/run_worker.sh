#!/bin/bash
# Usage: scripts/finetune/run_worker.sh <rank> <ps_port> [num_workers] [config]
# One finetuning client (rank <rank> of [num_workers], default 8) against the parameter server on localhost:<ps_port>,
# with client/config/question_answering.yaml unless [config] is given. Replaces run_worker0.sh ... run_worker7.sh.
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
RANK=${1:?usage: run_worker.sh <rank> <ps_port> [num_workers] [config]}
PORT=${2:?usage: run_worker.sh <rank> <ps_port> [num_workers] [config]}
export OMP_NUM_THREADS=4
exec python -m client.main \
                --rpc_master_addr localhost \
                --rpc_master_port "$PORT" \
                --rpc_worker_rank "$RANK" \
                --rpc_num_workers "${3:-8}" \
                --config "${4:-./client/config/question_answering.yaml}"
