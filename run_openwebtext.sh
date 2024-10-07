export OTEL_EXPORTER_OTLP_ENDPOINT=18.117.102.66:4317
export OTEL_SERVICE_NAME="wisconsin"
torchrun --standalone --nproc_per_node=$1 -m client.train --config "client/config/openwebtext.yaml" --use_low_precision --rpc_worker_rank "0" --rpc_master_addr "18.219.166.102"