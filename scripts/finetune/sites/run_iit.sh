#!/bin/bash
# Four-site hybrid-LoRA demo: client 1 (IIT). Settings come from scripts/finetune/sites/.env
# (see .env.example) or the environment.
SITE_NAME="IIT"
SITE_RANK=1
. "$(dirname "$(readlink -f "$0")")/_site_client.sh"
