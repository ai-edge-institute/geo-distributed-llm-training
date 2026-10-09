# shellcheck shell=bash
# Q1c for CI (GitHub Actions runner, no GPU): the harness scenario Q1c (baby GPT-2, 1 PS + 1 client, CPU only,
# 3 rounds of 5 big steps), unchanged, plus pinned CPU numerics so that a golden recorded on one x86-64 machine
# reproduces bit for bit on another:
#   - two intra-op threads (reductions are split by thread count);
#   - AVX2 code paths in PyTorch's own kernels (ATEN_CPU_CAPABILITY), in MKL (MKL_CBWR, conditional numerical
#     reproducibility) and in oneDNN (ONEDNN_MAX_CPU_ISA), so an AVX-512 host and an AVX2-only runner agree.
# Used by scripts/ci/q1c_cpu.sh (`run.sh --scenario Q1c --scenario-dir scripts/ci/scenarios`); the golden is
# tests/golden/Q1c (see its README.md).
source "$(dirname "${BASH_SOURCE[0]}")/../../dev/equiv/scenarios/Q1c.sh"
SCN_ENV="OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 ONEDNN_MAX_CPU_ISA=AVX2"
SCN_BUDGET=480
SCN_NOTE="CI variant of Q1c: CPU only, 2 threads, AVX2 code paths pinned (scripts/ci/scenarios/Q1c.sh)"
