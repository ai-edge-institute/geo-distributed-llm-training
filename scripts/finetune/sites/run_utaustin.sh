#!/bin/bash
# Four-site hybrid-LoRA demo: client 2 (UT-Austin). Settings come from scripts/finetune/sites/.env
# (see .env.example) or the environment.
SITE_NAME="UT-Austin"
SITE_RANK=2
. "$(dirname "$(readlink -f "$0")")/_site_client.sh"
