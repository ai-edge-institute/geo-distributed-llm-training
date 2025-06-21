#!/bin/bash

torchrun --standalone --nproc_per_node=1 -m client.train --config "client/config/openwebtext_llama.yaml" --rpc_worker_rank "0" --rpc_master_addr=127.0.0.1 --disable_opentele --save_on_sync 
