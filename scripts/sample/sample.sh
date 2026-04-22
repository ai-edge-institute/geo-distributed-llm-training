cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
CUDA_VISIBLE_DEVICES=1 python -m client.sample --checkpoint_path "$1" --prompt "$2"
