#!/bin/bash
# Relaunch a client of scripts/pretrain/run_openwebtext.sh after a failure: the same launcher (same arguments,
# same sites.env settings) with --restore_from_failure, so the client starts from the parameter server's latest
# global model.
#
# Usage: scripts/pretrain/run_relaunch.sh [ps_host] [cards] [client.main options...]   (see run_openwebtext.sh)
exec bash "$(dirname "$(readlink -f "$0")")/run_openwebtext.sh" "$@" --restore_from_failure
