#!/bin/bash
# Four-site hybrid-LoRA demo: client 0 (OSU). Settings come from scripts/finetune/sites/.env
# (see .env.example) or the environment.
SITE_NAME="OSU"
SITE_RANK=0
. "$(dirname "$(readlink -f "$0")")/_site_client.sh"
