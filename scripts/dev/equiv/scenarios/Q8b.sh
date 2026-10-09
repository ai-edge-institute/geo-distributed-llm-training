# shellcheck shell=bash
# Q8b (P3) - LoRA text generation, GPT-2 124M from HF weights, character-level shakespeare;
# 1 PS (CPU) + 2 clients on one card, sync every 10 big steps, 2 rounds, every step logged. gpu profile.
# Shared settings: _p3_ft.sh.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_ft.sh"
P3_METHOD=lora
SCN_CONFIG=$P3_SCN_DIR/ft/textgen_gpt2_shakespeare.yaml
SCN_YAML=(log_interval=1)
SCN_NOTE="P3 Q8b: LoRA text-gen, shakespeare_char, ADAPTATION_METHOD=lora"
scn_prepare() { gdlt_link_shakespeare; }
scn_check() { p3_check 1 ""; }
