# shellcheck shell=bash
# Q2 - pretrain, baby GPT-2: 1 PS (CPU) + 2 clients on one card, sync every 5 big steps, 3 rounds. gpu profile.
source "$(dirname "${BASH_SOURCE[0]}")/_q_baby.sh"
SCN_PROFILE=gpu
SCN_GPUS=1
SCN_PS=1
SCN_CLIENTS=2
SCN_NPROC=0
SCN_SYNC_INTERVAL=5
SCN_ROUNDS=3
