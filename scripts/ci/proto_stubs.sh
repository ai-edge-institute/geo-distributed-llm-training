#!/usr/bin/env bash
# proto_stubs.sh - check that the committed gRPC stubs are what compile_grpc.sh generates from the .proto.
#
# Usage: scripts/ci/proto_stubs.sh [--python PY]
#
# The stubs record the generator they came from (parameter_server_pb2_grpc.py: GRPC_GENERATED_VERSION;
# parameter_server_pb2.py: "Protobuf Python Version"). The check needs exactly that grpcio-tools version
# (pip install grpcio-tools==<GRPC_GENERATED_VERSION>; it bundles the matching protoc), regenerates the stubs
# into a temporary directory with the command of compile_grpc.sh and diffs them against the committed files.
# Exit 0 when identical, 1 on a difference, 2 when the generator version does not match.
set -euo pipefail
PY=python
while (( $# )); do
    case "$1" in
        --python) PY=$2; shift 2 ;;
        -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
ROOT=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel)
cd "$ROOT"
PROTO=shared/grpc_parameter_server/parameter_server.proto
STUBS=(shared/grpc_parameter_server/parameter_server_pb2.py shared/grpc_parameter_server/parameter_server_pb2_grpc.py)

want=$(sed -n "s/^GRPC_GENERATED_VERSION = '\([^']*\)'.*/\1/p" "${STUBS[1]}")
want_pb=$(sed -n 's/^# Protobuf Python Version: //p' "${STUBS[0]}")
[[ -n "$want" ]] || { echo "proto_stubs: no GRPC_GENERATED_VERSION in ${STUBS[1]}" >&2; exit 2; }
have=$("$PY" -c 'import importlib.metadata as m; print(m.version("grpcio-tools"))' 2>/dev/null || echo none)
echo "proto_stubs: committed stubs from grpcio-tools $want (protobuf $want_pb); generator here: grpcio-tools $have"
if [[ "$have" != "$want" ]]; then
    echo "proto_stubs: install grpcio-tools==$want to run this check" >&2
    exit 2
fi

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
grep -q -- "-I. --python_out=. --grpc_python_out=. $PROTO" compile_grpc.sh \
    || echo "proto_stubs: warning: compile_grpc.sh no longer uses the command this check mirrors" >&2
"$PY" -m grpc_tools.protoc -I. --python_out="$T" --grpc_python_out="$T" "$PROTO"
rc=0
for f in "${STUBS[@]}"; do
    if diff -u "$f" "$T/$f"; then echo "proto_stubs: $f up to date"; else rc=1; fi
done
(( rc == 0 )) && echo "proto_stubs: PASS" || echo "proto_stubs: FAIL (run compile_grpc.sh with grpcio-tools==$want and commit the stubs)"
exit "$rc"
