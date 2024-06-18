export OMP_NUM_THREADS=32
torchrun --standalone --nproc_per_node=$1 train.py