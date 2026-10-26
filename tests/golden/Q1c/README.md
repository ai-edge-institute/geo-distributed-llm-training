# Golden: Q1c on CPU (CI)

The reference run of the CI job `q1c-cpu` (`.github/workflows/ci.yml`, `scripts/ci/q1c_cpu.sh`). The job runs
scenario Q1c on the checked-out commit and compares it with this directory:

```
compare.py tests/golden/Q1c <run> --profile cpu --no-state --normalise-paths
```

| Item | Value |
|---|---|
| Scenario | `scripts/ci/scenarios/Q1c.sh` = harness scenario Q1c (baby GPT-2 of `client/config/shakespear_char.yaml`, 1 PS + 1 client, `device: cpu`, no visible GPU, `--sync_mode sync --sync_interval 5 --max_sync_rounds 3`, `log_interval 1`, eval every 10 iterations on 5 batches) plus pinned CPU numerics: 2 threads, `ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2`, `ONEDNN_MAX_CPU_ISA=AVX2` |
| Recorded at | `main` @ `0f41ac5` (2026-10-21, after PR 42 made the client write `ckpt.pt`; first recorded at `7088a8e` on 2026-10-09), seed 4096, `GDLT_DETERMINISTIC=1`, harness of the same sha |
| Machine | AMD EPYC 9354 (AVX-512 capable, pinned to the AVX2 code paths above), Python 3.10.20, torch 2.5.1, numpy 2.2.6, grpcio 1.80.0, protobuf 5.29.3, transformers 4.44.2 |
| Data | tiny-shakespeare, char level (`client/data/shakespeare_char/prepare.py`); `q1c_cpu.sh` checks the sha256 of `input.txt`, `train.bin`, `val.bin` before the run |
| Result | 59 steps, 6 evals, 3 syncs (iterations 19, 39, 59), 6 checkpoint files (5 named ones plus `ckpt.pt`, the latest regular checkpoint); PS 3 rounds x 1 worker x 5 big steps; run exit 0 |
| Files | `trace/client0.jsonl`, `trace/ps0.json` (what `compare.py` reads), `meta.json` (scenario, sha, commands, environment; the recording host name is replaced by `<recording host>`, the paths of the recording machine by `<work>` (the `--work` directory of `q1c_cpu.sh`), `<worktree>` and `<python>`), `summary.md`. The checkpoints are not kept: the CI comparison skips the tensor check (`--no-state`); the step losses, evaluations, syncs, PS rounds, parameter samples, first batch and checkpoint names are compared exactly. |

The `cpu` profile is bit-exact. Two machines agree only when their CPU kernels round the same way, hence the pinned
thread count and instruction-set paths. If the runner ever fails this comparison by a last-digit loss difference
while the code under test did not change, that is a platform difference, not a regression: compare the run
with `--profile gpu` (abs 1e-5 on the printed losses) to confirm, and record a new golden on the runner image.

Re-recording (on the validation server, after an intended behaviour change, declared in the PR):

```
scripts/dev/equiv/run.sh --scenario Q1c --scenario-dir scripts/ci/scenarios --ref <ref> --seed 4096 --out <dir>
```

then copy `trace/`, `meta.json` and `summary.md` of `<dir>` here and replace the host name and the absolute paths in
`meta.json` by the placeholders above. `meta.json` is a record of the recording run: `compare.py` reads only its
scenario and seed, so the placeholders do not affect the comparison.
