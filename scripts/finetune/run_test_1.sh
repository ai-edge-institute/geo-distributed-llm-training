cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
export OMP_NUM_THREADS=32
export CUDA_VISIBLE_DEVICES=1

PROJECT_DIR="$(pwd)"
SHARED_DIR="$PROJECT_DIR/shared"

# Check if virtual environment exists, if not create one
if [ ! -d ".venv" ]; then
    echo "Creating a virtual environment..."
    python -m venv venv
fi

# Activate the virtual environment
source .venv/bin/activate

# Update PYTHONPATH if needed
export PYTHONPATH="$PYTHONPATH:$SHARED_DIR"


torchrun \
    --standalone \
    --nproc_per_node=$1 \
    -m client.train \
    --config config/shakespear_char.yaml \
    --use_low_precision \
    --rpc_worker_rank 0