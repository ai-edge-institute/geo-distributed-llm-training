cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
export OMP_NUM_THREADS=32
export CUDA_VISIBLE_DEVICES=3
torchrun --standalone --nproc_per_node=$1 -m client.train \
    --config config/shakespear_char.yaml \
    --rpc_worker_rank 1