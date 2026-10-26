# shellcheck shell=bash
# _cards.sh: sourced by the torchrun launchers of scripts/pretrain/ (never run directly).
#
# torchrun gives local rank r the device cuda:r of the visible cards, so a launcher must start exactly one
# process per visible card. gdlt_cards picks the cards and derives the process count from them.
#
# gdlt_cards <cards> [nproc]
#   cards  comma list of CUDA device indices, exported as CUDA_VISIBLE_DEVICES (for example 0 or 2,3);
#          "" leaves CUDA_VISIBLE_DEVICES as it is (every card of the node unless the caller restricted it)
#   nproc  torchrun processes per node; default: the number of cards in <cards> (1 when <cards> is "")
# Sets NPROC. Exits with status 2 and a message when <cards> is malformed or <nproc> differs from its card count.
gdlt_cards() {
    local cards=$1 n=""
    if [[ -n "$cards" ]]; then
        if ! [[ "$cards" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
            echo "error: cards must be a comma list of CUDA device indices such as 0 or 0,1 (got '$cards')" >&2
            exit 2
        fi
        export CUDA_VISIBLE_DEVICES=$cards
        n=$(( $(tr -cd , <<< "$cards" | wc -c) + 1 ))
    fi
    NPROC=${2:-${n:-1}}
    if ! [[ "$NPROC" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: the number of GPUs must be a positive integer (got '$NPROC')" >&2
        exit 2
    fi
    if [[ -n "$n" && "$NPROC" != "$n" ]]; then
        echo "error: $NPROC process(es) for the $n card(s) $cards: torchrun starts one process per card" >&2
        exit 2
    fi
}
