# Validation harness (equivalence runs)

`scripts/dev/equiv/` runs a fixed scenario against any git ref, turns the logs into traces, and compares
two runs with a tolerance profile. Every refactor PR and every phase gate uses it: a PR shows that its
candidate run matches the golden run of the ref it claims to preserve.

Built in Phase 0 (issue #9). Baseline: branch `baseline-harness` = tag `pre-refactor-main` + the seed
overlay (one commit, see below).

## Quick start

```bash
H=scripts/dev/equiv
V=/research/nfs_liu_1736/william/problem3_refactor/validation

# golden (once per source ref) and candidate (per commit)
$H/run.sh --scenario Q2 --ref baseline-harness --seed 4096 --out $V/golden/baseline-harness/Q2
$H/run.sh --scenario Q2 --ref HEAD --seed 4096 --out $V/candidate/<branch>/$(git rev-parse --short HEAD)/Q2
$H/compare.py $V/golden/baseline-harness/Q2 $V/candidate/<branch>/<sha>/Q2 --profile gpu --md
```

`run.sh` blocks until the run is finished and exits with the run's code; `--detach` returns right after
the launch (poll `<out>/run.exit`). Long E-tier runs: start `run.sh` itself inside `tmux`, since it first
waits for idle cards and then for the box-wide `bin/heavy` lock.

## run.sh

```
run.sh --scenario <ID> --ref <git-ref> --out <dir> [--seed N] [--gpus i,j,k] [--budget SEC]
       [--scenario-dir DIR] [--keep-state] [--detach]
```

| Option | Meaning |
|---|---|
| `--ref` | Any ref of the clone. HEAD and raw shas are resolved in the calling worktree. The run uses the worktree `$W/ref-<ref with / replaced by ->` (`$W/ref-sha-<10 hex>` for HEAD or a sha), created when missing and checked out detached at the resolved sha. Agents' own worktrees are never touched. `--ref .` runs the calling worktree as it is; its uncommitted changes are recorded in `meta.json`. |
| `--out` | Run directory; must not exist or be empty. |
| `--seed` | Exported as `GDLT_SEED` (default 4096). `GDLT_DETERMINISTIC=1` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` are always exported. Refs whose client entry point defines `--seed` / `--deterministic` (T1.0 on) also get the flags. |
| `--gpus` | Physical card indices. Without it the runner calls `bin/gpu_idle <SCN_GPUS>` (10 idle polls a minute apart). At most three cards. |
| `--budget` | Seconds from launch to forced stop (default: the scenario's `SCN_BUDGET`). |
| `--keep-state` | Keep E-tier checkpoints in `state/` (Q-tier always keeps them). |

What happens:

1. The ref is resolved and its worktree checked out (under a per-worktree lock; a run holds the lock
   shared, so another sha cannot be checked out under a running job).
2. The scenario file is sourced on top of the defaults in `lib.sh`; per client a copy of the YAML is
   written to `<out>/work/c<r>/config.yaml` with the scenario's overrides (`SCN_YAML`). On refs before
   T1.1b the copy gets `log_dir` and `model.out_dir` inside `<out>/work/c<r>/`; on refs with run
   directories (T1.1b, detected by `--runs_root` in the client's `--help`) those keys are refused, so
   the copy keeps the YAML's `run_name` and the client gets `--runs_root <out>/work/c<r>/runs`
   (outputs in `<out>/work/c<r>/runs/<run_name>/{logs,ckpt/rank<N>,artifacts/rank<N>}`). PS logs go to
   `<out>/work/ps<k>/ps_logs-<port>/` (old refs) or `<out>/work/ps<k>/ps_logs/<port>/` (T1.1b on).
   The ref's own `runs/`, `runs_ps/`, `out-*`, `ps_logs*` are never written.
3. `scn_prepare` links the prepared data into the ref worktree (never copies).
4. Ports for the PS(s) and the gloo group come from an allocator (`validation/locks/ports/`), so two runs
   never clash.
5. A tmux session `eq-<ID>-<basename of out>` runs `bin/heavy` (box-wide lock, nice, thread caps) around
   `driver.sh` + `finish.sh`, with `watchdog.sh` in a second window.
6. `driver.sh` (holding the lock) re-checks the chosen cards with `nvidia-smi` (`logs/gpu_check.txt`; cards
   picked by `gpu_idle` that turned busy are re-picked with a short idle test; co-location is logged, not
   a stop), starts the PS(s) on CPU (`CUDA_VISIBLE_DEVICES=""`), waits for their ports, starts the clients
   (each in its own session, pid files in `pids/`), runs `scn_after_launch`, waits for the clients or the
   budget, then stops the PS(s).
7. `finish.sh` copies the trainers' log files into `logs/`, runs `trace.py`, collects state, runs
   `scn_check`, writes `meta.json`, `summary.md`, `run.exit`, and releases the ports.
8. The watchdog kills every recorded process group if the run is not finished `budget + 900 s` after the
   driver started.

Everything that is not a training process runs with `CUDA_VISIBLE_DEVICES=""`.

## Run directory

```
<out>/
  meta.json        scenario, profile, ref, sha, seed, cards (selection + launch check), ports, commands,
                   env (GDLT_*, CUBLAS_*, thread caps), env fingerprint (python/torch/cuda/nccl/packages/driver),
                   dataloader workers, start/end UTC, exit codes, scenario check, problems, run exit
  summary.md       one screen: result, exit codes, per-client steps/evals/syncs, PS rounds
  logs/            invocation.txt, commands.tsv, env.txt, gpu_check.txt, driver.log, finish.log, watchdog.log,
                   ps<k>.log, client<r>[-r<i>].log (stdout), client<r>[-r<i>].train.log (trainer logger, rank 0),
                   other rank/PS log files, fault.log (Q4/E5)
  trace/           client<r>.jsonl, ps<k>.json
  state/           Q-tier: the checkpoints, state/<client>/<file>.pt; always: state_stats.json
  check.json       scenario check (Q3, Q4, Q5, E3, E5, E6)
  work/            the trainers' working directories (configs, logs; checkpoints are moved out or deleted)
  run.env, driver.json, pids/
```

`client1-r1` is the first relaunch of client 1 (`inc` 1 in the trace).

### Trace

`trace.py <run-dir>` (re)parses the logs; it is safe to run again after changing the parser.

| kind | fields | from |
|---|---|---|
| `step` | inc, iter, epoch, loss, lr (null on main), ms | `epoch E \| step N \| loss L \| time T ms` |
| `eval` | inc, iter, epoch, val_loss (+ train_loss on vis-ravan) | `... \| val loss V`, `EPOCH e \| Train: .. \| Val: ..` |
| `sync` | inc, seq, iter, version, sent_mb, recv_mb, rtt_ms, load_s | `Global sync at iter`, `Sent gradients ... Data sent`, `Received updated parameters ... Data received`, `Time taken to load model parameters`, vis-ravan `Synchronized with parameter server. Sent: .. Received: .. New version: v`; the version comes from the sync checkpoint name on main |
| `params` | inc, layer, after_sync, values | `print_layer_params` (init and after every sync) |
| `batch0` | inc, which (X/Y), text | first-batch print (data order) |
| `init`, `restore` | version, mb | initial model sent/received, `Retrieved latest model state` |
| `ckpt` | inc, name | checkpoint files of the run |

The trainer's own log file is preferred per kind; stdout is the fallback (vis-ravan prints syncs and
evals only to stdout). PS trace: rounds (aggregated workers, total big steps, mode local/allreduce,
all-reduced flag, version sent, per-gradient version and big steps, MB received and sent), initial model,
sends to restarted workers, outdated gradients, totals. vis-ravan wording (`Received gradients (x MB) -
Total accumulated: a/b`, `LoRA gradient|RAVAN aggregation complete - new version: v`) is accepted.

Resolution: the trainers print losses with 4 decimals and the PS prints payloads in MB with 2 decimals.
The tensor-wise state comparison is the precise check.

## compare.py

```
compare.py <golden-dir> <candidate-dir> --profile cpu|gpu|fsdp|feature [--md] [--normalise-paths]
           [--rename-map map.json] [--tolerances file] [--no-state]
```

One row per check, `--md` for a markdown table (paste it into the PR), exit 1 on any failure:
per client step losses (aligned by incarnation and iteration; a missing or extra step fails), eval
losses, syncs (iter, version, MB), parameter samples, first batch, init/restore events, checkpoint
names; per PS the rounds; per checkpoint the tensors (Q-tier: tensor-wise from the files, model and
optimizer state; otherwise `state_stats.json`, with sum/abs-sum bounded by `atol * numel`); the
candidate's scenario check (and equality of its `compare` values with the golden's).
`--rename-map` takes `{regex: replacement}` for documented checkpoint renames (T1.1b kept every checkpoint
file name, so no map is needed from `refactor-phase1-t1.1b-run-dirs` on).
`--normalise-paths` strips run directories from compared strings.
Checkpoints are read with a tolerant unpickler, so files written by any ref load from any checkout.

### Profiles and tolerances (`scripts/dev/equiv/tolerances.json`)

| Profile | Step / eval loss | State (per element) | Parameter samples | Payload MB |
|---|---|---|---|---|
| `cpu` | exact | exact | exact | exact |
| `gpu` | abs 1e-5 (= identical printed value) | atol 1e-6 | abs 1e-4 (print resolution) | exact |
| `fsdp` | rel 1e-3 per step, RMSE 1e-3 | atol 1e-4 | abs 1e-3 | exact |
| `feature` | rel 1e-2, RMSE 1e-2 (placeholder) | atol 1e-2 | abs 1e-2 | rel 1 % |

Sync iterations and versions, PS round structure, the first batch and checkpoint names are exact in
every profile. The fsdp and feature values are provisional until the P0 noise floor (P0-B: Q2 and E1
twice with the same seed) and the P2 quantisation error replace them; change them only in
`tolerances.json` and say so in the PR.

## Scenarios (`scripts/dev/equiv/scenarios/<ID>.sh`)

| ID | What | Cards | Profile |
|---|---|---|---|
| Q1 | baby GPT-2, 1 PS + 1 client, sync every 5 big steps, 3 rounds | 1 (see note) | cpu (bit-exact) |
| Q2 | Q1 with 2 clients on one card | 1 | gpu |
| Q3 | 2 PS (gloo) x 1 client, ps_sync_interval 1, 2 rounds; check: PS states equal | 1 | gpu |
| Q4 | Q2, client 1 killed after round 1 and restored; check: restored == PS, 3 rounds | 1 | gpu |
| Q5 | Q2 + `--enable_stats_upload` to the local InfluxDB, bucket `gdlt_refactor_test` | 1 | gpu |
| E1 | GPT-2 124M FSDP, 1 PS + 1 client x nproc 2, 2 rounds x 8 big steps | 2 | fsdp |
| E2 | Llama-3.2-1B from scratch, 1 PS + 2 clients, 2 rounds x 1 big step, no checkpoints | 2 | fsdp |
| E3 | GPT-2 124M, 2 PS x 1 client, 3 rounds; check: PS states equal | 2 | fsdp |
| E4 | GPT-2 124M FedAvg configs, 1 PS + 3 clients, 3 rounds x 20 big steps | 3 | fsdp |
| E5 | E1 topology with a kill and restore after round 1, 3 rounds | 2 | fsdp |
| E6 | E4 + upload to the local stack | 3 | fsdp |

Q-tier scenarios share `_q_baby.sh` (shakespear_char.yaml, batch 2, equivalent batch 8, `log_interval 1`,
eval every 10 iterations on 5 batches); the GPT-2 E-tier scenarios share `_e_gpt2.sh`.

A scenario file is bash. It sets variables and may define functions; everything not set comes from
`scn_defaults` in `lib.sh`:

| Variable | Default | Meaning |
|---|---|---|
| `SCN_PROFILE` | gpu | comparator profile |
| `SCN_TIER` | first letter of the ID | Q keeps checkpoints, E keeps `state_stats.json` only |
| `SCN_GPUS` | 1 | cards (0 = CPU) |
| `SCN_PS`, `SCN_CLIENTS` | 1, 1 | client r talks to PS r % SCN_PS with RPC rank r / SCN_PS |
| `SCN_NPROC` | 0 | torchrun processes per client (0 = plain `python -m`) |
| `SCN_CONFIG`, `SCN_CONFIGS` | shakespear_char.yaml, () | YAML (per-client list optional), relative to the repo |
| `SCN_YAML` | () | overrides `key=value` (dotted keys) for the generated YAML |
| `SCN_SYNC_INTERVAL`, `SCN_ROUNDS` | 5, 3 | `--sync_interval` (big steps), `--max_sync_rounds` |
| `SCN_PS_SYNC_INTERVAL` | 1 | multi-PS all-reduce interval |
| `SCN_SAVE_ON_SYNC` | 1 | pass `--save_on_sync` |
| `SCN_BUDGET` | 900 | seconds |
| `SCN_PS_ARGS`, `SCN_CLIENT_ARGS`, `SCN_ENV` | "" | extra arguments / environment |

| Function | Called | Default |
|---|---|---|
| `scn_prepare` | run.sh, before launch | none (Q: link shakespeare_char; E: link OpenWebText bins) |
| `scn_ps_cmd <k>` | driver | `python -m server.parameter_server` (`server.main` if present) with port, worker count, log folder, multi-PS arguments |
| `scn_client_cmd <r> <workdir> [extra]` | driver | `python -m client.train` (`client.main` if present), torchrun when `SCN_NPROC>0`, `--sync_mode sync --sync_interval --max_sync_rounds --save_on_sync`, `--seed/--deterministic/--runs_root` when supported |
| `scn_launch_env` | driver, before launch | none (Q5/E6 export the InfluxDB connection without logging it) |
| `scn_after_launch` | driver, after the clients start | none (Q4/E5: kill and relaunch) |
| `scn_check` | finish.sh | none; writes `check.json` (helpers in `checks.py`) |

Refs with another CLI (vis-ravan: time-based sync only, no `--sync_mode`/`--max_sync_rounds`, adapters
chosen by `ADAPTATION_METHOD`) need their own `scn_client_cmd` / `scn_ps_cmd` in the scenario file; keep
such scenarios in the harness tree (`--scenario-dir` to try one out first).

## Golden store

```
validation/golden/<ref-name>/<ID>/          e.g. golden/baseline-harness/Q2, golden/snapshot-vis-ravan/Q8
validation/candidate/<branch>/<short-sha>/<ID>/
validation/p<N>/<task>/                     reports, noise-floor runs, phase gates
```

A golden is recorded once per source ref with a fixed seed (4096) and reused; its `meta.json` holds the
exact command, sha, env fingerprint and cards. Q-tier goldens keep their checkpoints (a few hundred MB);
E-tier goldens keep `state_stats.json` only (both volumes are 99 % full).

## Seed overlay and nondeterminism

`baseline-harness` adds to `client/train.py` of `pre-refactor-main`: when `GDLT_SEED` is set it replaces
the `int(time.time()) % (2**32 - 1)` term of both seeds (`seed_everything` and the dataloader
`base_seed`); with `GDLT_DETERMINISTIC=1` it asserts `CUBLAS_WORKSPACE_CONFIG=:4096:8` and calls
`torch.use_deterministic_algorithms(True, warn_only=True)`. Without the variables the code path is
unchanged. T1.0 turns this into the client flags `--seed N` / `--deterministic` (`client/utils/training_utils.py`:
`seed_term`, `configure_determinism`); the environment variables keep working, and `--seed` wins over `GDLT_SEED`
when both are given. The runner passes both the variables and, on refs that accept them, the flags.

Other sources of nondeterminism on `main`, and how the harness handles them:

| Source | Behaviour | Handling |
|---|---|---|
| Seeds | `RANDOM_SEED * rpc_worker_rank + dist_rank + time` | overlay; same seed for clients with equal rpc rank (Q3/E3 topology) |
| Dataloader | 8 workers (hard-coded), each a copy of `IterableTextDataset` with `np.random.default_rng(base_seed)`; each worker shuffles its own contiguous index range with an identically seeded rng; batches interleave round-robin | deterministic given the seed; worker count recorded in meta.json and kept fixed |
| `shuffle` | train set only; val set unshuffled | - |
| Dropout | 0.2 in the baby config; torch RNG (CPU and CUDA generators seeded by `torch.manual_seed`) | seeded |
| GPU kernels | atomics in embedding backward and others | `use_deterministic_algorithms(True, warn_only=True)`; ops without a deterministic kernel warn (see the client logs) |
| Fused AdamW on CUDA | elementwise | deterministic |
| PS aggregation | gradients summed in arrival order in fp32 | two terms commute exactly (Q2, Q4); three or more (E4) do not |
| PS optimizer | SGD lr 1.0 on the averaged deltas; no RNG; the PS has no seed and starts from the model worker 0 uploads | deterministic |
| FSDP / NCCL | reduction order, bf16 mixed precision | fsdp profile; tolerance from the noise floor |
| Multi-PS all-reduce (gloo) | sum of 2 in fixed rank order, then /2 | deterministic |
| Time-based sync (`async`) | depends on wall clock | not used by the harness (always `--sync_mode sync`) |

## Sharp edges of the baseline

- `device: cpu` cannot run on `pre-refactor-main`: the CPU branch of `init_dataloader` passes
  `persistent_workers=True` with `num_workers=0` (DataLoader raises), the shuffle log in
  `IterableTextDataset.__iter__` references `worker_id` that only exists in worker processes, and the step
  logging calls `torch.cuda.reset_peak_memory_stats()` unconditionally. The baseline is not patched for it,
  so Q1 runs its single client on one card with deterministic algorithms and is compared bit-exact.
- `shakespear_char_cpu.yaml` and `shakespear_char_small.yaml` use the old flat layout (no `model:`,
  no `log_dir`) and do not validate against `TrainingConfig`; the scenarios use `shakespear_char.yaml`.
- `--max_sync_rounds` breaks out before the sync checkpoint of the last round, so N rounds leave N sync
  checkpoints (version 0 at start plus versions 1..N-1).
- The E-tier dataloader keeps a shuffled int64 index array of the whole shard per worker (about 72 GB
  RAM per GPT-2 client on the 18 GB OpenWebText bins) and needs tens of seconds to start.
- The trainer logs losses with 4 decimals; the gpu profile's 1e-5 therefore means "identical printed value".
- Q4/E5 kill the victim at the first step line after its round-1 sync (the sync checkpoint is written
  before that line); the sync interval leaves seconds before the round-2 send. The check fails loudly
  if the race is ever lost (outdated gradients, wrong restored version, wrong worker counts).

## Data

| Dataset | Source | Used by |
|---|---|---|
| `shakespeare_char` | `client/data/shakespeare_char/prepare.py`, run once in `worktrees/p0-harness`; linked (`GDLT_DATA_SHAKESPEARE`) | Q1-Q5 |
| `openwebtext_gpt` / `openwebtext` | GPT-2-token bins already prepared in `old/e2e3a_main_ckp202601/client/data/openwebtext_gpt` (18 GB, `GDLT_DATA_OWT_GPT`); linked | E1, E3-E6 |
| `openwebtext_llama` | `e2e3a_main/client/data/openwebtext_llama` (32 GB, `GDLT_DATA_OWT_LLAMA`); linked | E2 |
| `squad_subset` | `scripts/dev/equiv/prepare_squad_subset.py --root <repo>` from the cached `datasets--squad` (2000 train / 200 val, seed 4096) | P3 (Q8, E8) |

## Other tools

- `scripts/ci/repo_hygiene.sh [-C repo] [--allow regex]`: blobs over 1 MB outside `images/` and paths
  matching `venv|site-packages|node_modules|.pt|.bin|.safetensors|.npy|.log|wandb/|.ipynb_checkpoints`
  across all refs; exit 1 when anything is listed.
- `scripts/dev/equiv/state.py equal a.pt b.pt [--atol X]`: tensor-wise comparison of two checkpoints.
- `scripts/dev/equiv/influx_tool.py ensure-bucket | count --start --stop`: the local InfluxDB helper.
