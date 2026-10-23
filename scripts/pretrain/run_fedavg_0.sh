#!/bin/bash
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too

SYNC_STEPS=150   # big steps between two syncs; not exported (pydantic would also read it as the client default)
export CUDA_VISIBLE_DEVICES=1
export MAX_SYNC_ROUNDS=200 # 33 hrs, with 10 mins sync interval -> 33*6 = 198 rounds

echo "Sync steps: $SYNC_STEPS"
echo "Max Sync Rounds: $MAX_SYNC_ROUNDS"
torchrun --standalone --nproc_per_node=1 -m client.main --config "client/config/openwebtext_0_fedavg.yaml" --rpc_worker_rank 0 --rpc_master_addr=localhost --save_on_sync --sync_mode "sync" --sync_steps $SYNC_STEPS --max_sync_rounds $MAX_SYNC_ROUNDS --rpc_master_port 4343
