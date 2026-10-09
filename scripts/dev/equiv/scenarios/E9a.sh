# shellcheck shell=bash
# E9a (P3 gate) - LoRA (q/k/v/o/gate/up/down_proj, r 8) on Llama-3.2-1B, text generation; settings in _p3_e9.sh.
source "$(dirname "${BASH_SOURCE[0]}")/_p3_e9.sh"
P3_METHOD=lora
SCN_NOTE="P3 E9a: LoRA text-gen, Llama-3.2-1B-Instruct under torchrun, shakespeare (LLaMA tokens), 2 clients on 2 cards"
scn_check() { p3_check 1 ""; }
