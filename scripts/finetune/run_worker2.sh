cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
export OMP_NUM_THREADS=4
export OTEL_EXPORTER_OTLP_ENDPOINT=$2:4317
export OTEL_SERVICE_NAME="worker_2"
python -m client.train \
                --rpc_master_addr localhost \
                --rpc_master_port $1 \
                --rpc_worker_rank 2 \
                --config ./client/config/question_answering.yaml