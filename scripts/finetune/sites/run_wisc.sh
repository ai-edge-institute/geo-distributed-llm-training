#!/bin/bash
# Four-site hybrid-LoRA demo: client 3 (Wisconsin). Settings come from scripts/finetune/sites/.env
# (see .env.example) or the environment.
SITE_NAME="Wisconsin"
SITE_RANK=3
. "$(dirname "$(readlink -f "$0")")/_site_client.sh"
