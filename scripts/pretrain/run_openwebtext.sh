#!/bin/bash
# GPT-2 124M pretraining client on OpenWebText (client/config/openwebtext_gpt.yaml), FSDP under torchrun with one
# process per card. Settings come from sites.env (copy of sites.env.example) when present; arguments win.
#
# Usage: scripts/pretrain/run_openwebtext.sh [ps_host] [cards] [client.main options...]
#   ps_host  parameter-server host (default SITE_PS_ADDR)
#   cards    comma list of CUDA device indices, one process each (default SITE_CUDA_ID, else 0), e.g. 0,1
#   options  passed to client.main unchanged, e.g. --max_sync_rounds 10 --rpc_worker_rank 1
# The parameter server's port is SITE_PS_PORT (default 4242), the client's RPC rank 0 unless an option says otherwise.
# scripts/pretrain/run_relaunch.sh is the same launcher with --restore_from_failure.
cd "$(dirname "$(readlink -f "$0")")/../.."   # jump to repo root regardless of caller's CWD; readlink -f resolves symlinks so PATH-based invocation works too
if [ -f sites.env ]; then set -a; . ./sites.env; set +a; fi
. scripts/pretrain/_cards.sh

if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
    echo "error: the first argument is the parameter-server host; the cards follow it" >&2
    echo "usage: $0 [ps_host] [cards] [client.main options...]   (the old form <num_gpus> <ps_host> is gone)" >&2
    exit 2
fi
PS_ADDR=${SITE_PS_ADDR:-}
if [[ $# -gt 0 && "$1" != -* ]]; then [[ -z "$1" ]] || PS_ADDR=$1; shift; fi
[[ -n "$PS_ADDR" ]] || { echo "error: parameter-server host: argument 1 or SITE_PS_ADDR in sites.env" >&2; exit 2; }
CARDS=${SITE_CUDA_ID:-0}
if [[ $# -gt 0 && "$1" != -* ]]; then [[ -z "$1" ]] || CARDS=$1; shift; fi
gdlt_cards "$CARDS"
PS_PORT=${SITE_PS_PORT:-4242}

echo "Parameter server: $PS_ADDR:$PS_PORT; cards $CARDS ($NPROC process(es))"
exec torchrun --standalone --nproc_per_node="$NPROC" -m client.main --config "client/config/openwebtext_gpt.yaml" \
    --rpc_worker_rank 0 --rpc_master_addr "$PS_ADDR" --rpc_master_port "$PS_PORT" --save_on_sync "$@"
