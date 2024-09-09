export OMP_NUM_THREADS=32
export CUDA_VISIBLE_DEVICES=2,3
torchrun --standalone --nproc_per_node=$1 train.py \
    --config config/shakespear_char.yaml \
    --rpc_worker_rank 0