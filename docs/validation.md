# Validation harness (equivalence runs)

`scripts/dev/equiv/` runs a fixed scenario against any git ref, turns the logs into traces, and compares
two runs with a tolerance profile. Every refactor PR and every phase gate uses it: a PR shows that its
candidate run matches the golden run of the ref it claims to preserve.

Built in Phase 0 (issue #9). Baseline: `baseline-harness` = the pre-consolidation `main` (`11eff39`) + the seed
overlay (one commit, see below). The overlay commit is not in this repository: `baseline-harness` names the
goldens recorded from it.

## Quick start

```bash
H=scripts/dev/equiv
V=<your validation root>     # $GDLT_V, see "Harness environment" below

# golden (once per source ref) and candidate (per commit)
$H/run.sh --scenario Q2 --ref <source-ref> --seed 4096 --out $V/golden/<source-ref>/Q2
$H/run.sh --scenario Q2 --ref HEAD --seed 4096 --out $V/candidate/<branch>/$(git rev-parse --short HEAD)/Q2
$H/compare.py $V/golden/<source-ref>/Q2 $V/candidate/<branch>/<sha>/Q2 --profile gpu --md
```

`run.sh` blocks until the run is finished and exits with the run's code; `--detach` returns right after
the launch (poll `<out>/run.exit`). Long E-tier runs: start `run.sh` itself inside `tmux`, since it first
waits for idle cards and then for the box-wide `bin/heavy` lock.

### Harness environment

The machine settings come from environment variables, else from `scripts/dev/equiv/local.env` (git-ignored;
copy `local.env.example`, which explains every variable), else from neutral defaults. `lib.sh` reads the file
on every run (also in the tmux session of the run, which does not inherit the caller's environment); a variable
already set in the environment wins over the file (`scripts/ci/q1c_cpu.sh` relies on that).

| Variable | Meaning | Default |
|---|---|---|
| `GDLT_P` | harness root: `bin/heavy` (one heavy job at a time), `bin/gpu_idle` (prints idle cards) | parent directory of the clone |
| `GDLT_C`, `GDLT_W`, `GDLT_V` | the clone, the ref worktrees, the validation root (goldens, candidates, locks, data) | the clone's main worktree, `$GDLT_P/worktrees`, `$GDLT_P/validation` |
| `GDLT_PY` | interpreter of the trainers and the tools | `python` |
| `GDLT_HF_HOME` | Hugging Face cache (the runs are offline) | `$HF_HOME`, else `~/.cache/huggingface` |
| `GDLT_HF_LLAMA_CACHE` | hub-layout cache holding `meta-llama/Llama-3.2-1B-Instruct` (E9a, E9b) | `$GDLT_HF_HOME/hub` |
| `GDLT_DATA_SHAKESPEARE`, `GDLT_DATA_OWT_GPT`, `GDLT_DATA_OWT_LLAMA` | prepared data, linked into the ref worktrees | `$GDLT_V/data/<name>` |
| `GDLT_VIS_CONFIG` | `config.env` of the local InfluxDB stack, read by `influx_tool.py` (telemetry scenarios) | none |

The file is looked up as `$GDLT_LOCAL_ENV` (when set), then `local.env` next to `lib.sh`, then
`scripts/dev/equiv/local.env` of the clone's main worktree. `run.sh --ref <ref>` sources the `lib.sh` of the
calling checkout, not the one of the ref worktree, so one file in the calling worktree (or in the main worktree)
serves every ref.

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
compare.py <golden-dir> <candidate-dir> --profile cpu|gpu|fsdp|fedavg|feature [--md] [--normalise-paths]
           [--rename-map map.json] [--tolerances file] [--no-state] [--scenario-alias CAND=GOLDEN]
           [--declared-new REGEX]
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
`--scenario-alias E6=E4` lets a candidate of a scenario that only adds to another (E6 = E4 + telemetry upload)
be compared with a golden of the other; the `scenario` row then shows `E6 (as E4)`.
`--declared-new '^ckpt[.]pt$'` accepts candidate checkpoint files that match the regex and that the golden lacks
as a declared addition (a passing row lists them): goldens recorded before issue #36 have no `ckpt.pt`.
Checkpoints are read with a tolerant unpickler, so files written by any ref load from any checkout.

### Profiles and tolerances (`scripts/dev/equiv/tolerances.json`)

| Profile | Step / eval loss | State (per element) | Parameter samples | Payload MB |
|---|---|---|---|---|
| `cpu` | exact | exact | exact | exact |
| `gpu` | abs 1e-5 (= identical printed value) | atol 1e-6 | abs 1e-4 (print resolution) | exact |
| `fsdp` | rel 1e-3 per step, RMSE 1e-3 | atol 1e-4 | abs 1e-3 | exact |
| `fedavg` | rel 3.5e-2 per step, RMSE 5.1e-2; eval abs 5.7e-2 | atol 3.5e-3 | abs 1e-3 | exact |
| `feature` | rel 1e-2, RMSE 1e-2 (placeholder) | atol 1e-2 | abs 1e-2 | rel 1 % |

Sync iterations and versions, PS round structure, the first batch and checkpoint names are exact in
every profile. Change tolerances only in `tolerances.json` and say so in the PR.

Numbers behind the values (P0-B, 2026-10-09, `baseline-harness` e521715, seed 4096, every pair a golden and a
same-seed repeat; details in `validation/p0/goldens/REPORT.md`):

| Profile | Measured spread | Rule | Result |
|---|---|---|---|
| `cpu` | Q1: 59 steps, 6 evals, 5 checkpoints all identical (every tensor max\|d\| 0) | exact | unchanged |
| `gpu` | Q2, Q3, Q4 on one card: every step, eval and checkpoint tensor identical (max\|d\| 0) | margin for later refs, not noise | unchanged |
| `fsdp` | E1 (GPT-2 124M, FSDP nproc 2, bf16, 191 steps, 2 rounds): step and eval losses identical as printed (4 decimals); state_stats max/min Δ 3.2e-7, sum/abs-sum Δ 9.2e-9 per element | max(10 x spread, plan default) | defaults kept: loss rel 1e-3, RMSE 1e-3, state atol 1e-4; recorded as `_noise_floor_fsdp` in `tolerances.json` |
| `fedavg` | E4 (3 x GPT-2 124M, bf16, 3 x 719 steps, 3 rounds), two same-code pairs: baseline-harness repeat vs its golden, and the P1 gate run vs that repeat. Step loss max rel 0.01155, RMSE 0.01686; eval max abs 0.0187; state_stats max/min 0.00114, sum/abs-sum 7.1e-6 per element | 3 x the largest same-code spread, everything else as fsdp | loss rel 0.035, RMSE 0.051, eval abs 0.057, state atol 0.0035; recorded as `_noise_floor_fedavg` (with the run directories) in `tolerances.json` |
| `feature` | Q6 (quant, minmax_uint16) refactored code vs CommOpt-multi-ps (`golden-commopt`): every loss, sync, PS round and checkpoint tensor identical (also 27/27 under `gpu`); E7 under `fsdp` | P2 quantisation error | provisional values kept (no spread to calibrate on) |

Why E4 and E6 have their own profile (T1.5): they do not reproduce within `fsdp` even at the same code. The
baseline-harness E4 repeat failed its own golden (24/36: step loss of all three clients, eval loss, state stats).
Two sources: the PS sums three clients' gradients in arrival order (fp32 addition of three terms is
order-dependent), and the bf16 clients run Flash Attention's backward, which has no deterministic kernel
(`use_deterministic_algorithms(..., warn_only=True)` only warns). The first differences show up before the first PS
sync (iter 205-209, sync at 239) as one bf16 step of the printed loss (9.0 vs 9.0469). A same-code E4 pair under
`fedavg` passes 36/36; a copy of the gate run with one step loss raised by 0.5 fails it (35/36,
`validation/p1/t1.5/cmp-fedavg/cmp_E4_perturbed_negative.md`).

The fsdp spread was measured on different card pairs (golden 1,2, repeat 0,1) and is far below the defaults;
E-tier state is compared through `state_stats.json`, not element-wise, and the losses only to print resolution.

## Scenarios (`scripts/dev/equiv/scenarios/<ID>.sh`)

| ID | What | Cards | Profile |
|---|---|---|---|
| Q1 | baby GPT-2, 1 PS + 1 client, sync every 5 big steps, 3 rounds | 1 (see note) | cpu (bit-exact) |
| Q2 | Q1 with 2 clients on one card | 1 | gpu |
| Q3 | 2 PS (gloo) x 1 client, ps_sync_interval 1, 2 rounds; check: PS states equal | 1 | gpu |
| Q4 | Q2, client 1 killed after round 1 and restored; check: restored == PS, 3 rounds | 1 | gpu |
| Q12 | data sharding (issue #37): Q2 with `data_shard: client`; check `checks.py data_shard`: shards 0/2 and 1/2, one per client, disjoint window ranges | 1 | gpu |
| Q1c | Q1 on CPU only (`device: cpu`, no visible card; refs from T1.4 on) | 0 | cpu |
| Q11 | resume (issue #36): Q1 topology, phase A 2 rounds with `always_save_checkpoint` (checkpoint every 10 iterations, the last at 39) exits, the PS is replaced by a fresh one, phase B (`client0-r1`, same run directory) starts with `init_from: resume` and runs 2 rounds; check `checks.py resume`: resumed at phase A's latest checkpoint, first step = that iteration, no repeated eval, syncs on phase A's schedule, `ckpt.pt` == the latest named checkpoint | 1 | gpu |
| Q13 | round timeout (issue #40): 1 PS with `--round_timeout 3` + 2 clients on one card, client 0 every 5 big steps x 6 rounds, client 1 every 400 x 2; check only (`checks.py round_timeout`: at least one round aggregated with 1/2 workers after the timeout, at least one stale update discarded, both clients exit 0 with their rounds); no golden, since which rounds time out depends on wall-clock timing | 1 | check only |
| Q5 | Q2 + `--enable_stats_upload` on clients and PS to the local InfluxDB, bucket `gdlt_refactor_test`; check: telemetry contract v2 (`docs/telemetry.md`): every client and PS type, tags, one timestamp per report (`checks.py telemetry`); settings in `scenarios/_telemetry.sh` | 1 | gpu |
| Q6 | Q2 with `--payload_compression quant --quantization_mode minmax_uint16` on clients and PS; golden from `golden-commopt` (CommOpt-multi-ps + seed overlay, its boolean flags) | 1 | feature |
| Q5c | Q5 with `--payload_compression quant --quantization_mode minmax_uint16` and `VIS_LEGACY_MEASUREMENT=1`; check: Q5's plus `comp_time_quant`, `comp_time_encode`, `comp_payload_sz`, `comp_overhead_pct`, `comp_ratio`, `skew_factor` for both clients, PS `comp_ratio`, and the contract-v1 measurement `pretraining` (`checks.py telemetry --require --ps-require --legacy`) | 1 | feature (check only) |
| E1 | GPT-2 124M FSDP, 1 PS + 1 client x nproc 2, 2 rounds x 8 big steps | 2 | fsdp |
| E2 | Llama-3.2-1B from scratch, 1 PS + 2 clients, 2 rounds x 1 big step, no checkpoints | 2 | fsdp |
| E3 | GPT-2 124M, 2 PS x 1 client, 3 rounds; check: PS states equal | 2 | fsdp |
| E4 | GPT-2 124M FedAvg configs, 1 PS + 3 clients, 3 rounds x 20 big steps | 3 | fedavg |
| E4s | E4 with `data_shard: client` (issue #37): client r trains on shard r/3; golden `p7-done-3cbc761/E4s` (recorded 2026-10-23); check `checks.py data_shard` | 3 | fedavg |
| E5 | E1 topology with a kill and restore after round 1, 3 rounds | 2 | fsdp |
| E6 | E4 + upload (clients and PS, contract v2) to the local stack (compare with E4 runs: `--scenario-alias E6=E4`); `GDLT_INFLUX_BUCKET=gdlt_backbone GDLT_RUN_TAG=<tag> GDLT_SITES="osu utaustin umich"` makes it a dashboard run | 3 | fedavg |
| E7 | E1 topology with `--payload_compression quant --quantization_mode minmax_uint16` on client and PS; golden from `golden-commopt` (flag style picked from the ref) | 2 | fsdp |
| E7T | telemetry variant of E7: E7 + `--enable_stats_upload` on client and PS (contract v2.1, `scenarios/_telemetry.sh`); compare with E7 goldens (`--scenario-alias E7T=E7`); check: `checks.py telemetry` with the client compression types and PS `comp_ratio` | 2 | fsdp |
| L1 | smoke test (check only, no golden): Llama-3.2-1B from scratch, 1 PS + 1 client without torchrun, 8 iterations, 2 syncs, no checkpoints | 1 | - |
| Q8 | P3 finetuning: LoRA, GPT2ForQuestionAnswering, SQuAD subset 2000/400, 1 PS + 2 clients on one card, 10 big steps x 2 rounds, eval every 10 (`_p3_ft.sh`) | 1 | gpu |
| Q8b | P3: LoRA text generation, GPT-2 124M (HF weights), shakespeare_char, 10 x 2 | 1 | gpu |
| Q9 | P3: RAVAN text generation (4 heads), 25 x 4; check: PS RAVAN aggregations | 1 | gpu |
| Q10 | P3: hybrid LoRA text generation (`lora_phase_iters 5`), 10 x 2; check: LoRA / LLM phase lines | 1 | gpu |
| E8a/E8b/E8c | P3 gate: LoRA / RAVAN (torchrun nproc 1, FSDP + PEFT) / hybrid LoRA (single process), GPT2ForQuestionAnswering on the full SQuAD v1.1, 1 PS + 2 clients (one card each), equivalent batch 32, 25 big steps x 2 rounds (`_p3_e8.sh`) | 2 | gpu |
| E8aT/E8bT/E8cT | telemetry variants of E8a/E8b/E8c: the base scenario + `--enable_stats_upload` on clients and PS (contract v2.1, `scenarios/_telemetry.sh`); compare with the base goldens (`--scenario-alias E8aT=E8a` etc.); check: `checks.py telemetry` with `eval_f1`, `eval_em` (E8cT also the hybrid LoRA types) | 2 | gpu |
| E9a/E9b | P3 gate: Llama-3.2-1B-Instruct weights (`hf_model_id`), LoRA (torchrun nproc 1) / RAVAN (single process), text generation on tiny-shakespeare with Llama tokens, 1 PS + 2 clients (one card each), 12 big steps x 2 rounds (`_p3_e9.sh`) | 2 | gpu |
| X1 | P4 negative test (check only): the Q8 LoRA client and the finetuning PS with `--payload_compression quant` must be refused (client `ValueError`, PS argparse exit 2); a finetuning PS without the flag listens as positive control (`_x_neg.sh`) | 1 | - (check) |
| X2 | P4 negative test (check only): finetuning PS command lines with multi-PS flags (`--ps_rank/--num_ps/--ps_sync_interval/--dist_master_*`, for lora, ravan, hybrid_lora) must be refused (exit 2) | 0 | - (check) |
| X3 | P4 fault recovery on the finetuning paradigm: E8a (LoRA QA, FSDP nproc 1) with 3 rounds, client 1 killed after round 1 and relaunched with `--restore_from_failure`; check `checks.py recovery --ps-restore-log no` (the finetuning PS does not log restore sends) | 2 | gpu |
| X4 | P4 smoke (no golden): E2 (Llama-3.2-1B from scratch, FSDP nproc 1) with 2 PSs x 1 client, all-reduce every round, 2 rounds, no checkpoints; check `checks.py multi_ps --no-state` | 2 | - (check) |
| X5 | parameter-server restart (issue #55, check only): the Q4 set-up (1 PS + 2 baby clients, 50 big steps x 4 rounds) with `--ps_reconnect 300`; the PS is SIGKILLed between rounds 2 and 3 and restarted on the same port; check (in `X5.sh`): both clients exit 0 with 4 syncs and one rejoin each, worker 0 re-bootstrapped the fresh PS with version 2 and worker 1 downloaded it, the fresh PS sent versions 3 and 4, sync checkpoint versions 0-3 | 1 | - (check) |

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

### Recorded goldens: `baseline-harness` (P0-B, 2026-10-09)

Ref `baseline-harness` = `e521715a68945f04591ddcd50595a21b73638cba` (`11eff39` + seed overlay; the commit is not in
this repository); harness from `refactor-phase1` `f5beed9` (worktree `p0-goldens`) for Q1-Q4 and E1-E4, `4bdc6e8`
for E5 (process-tree stop); Q4 re-checked with the final harness `fe29d7e`: 33/33 against its golden. Q1-Q4 and E1
were each followed by a second run with the same seed into `validation/p0/noise/<ID>-repeat/` and compared against
it. Durations are `meta.json` start to end (launch to finish, without the wait for idle cards and the `heavy` lock).

Command: `run.sh --scenario <ID> --ref baseline-harness --seed 4096 --keep-state --gpus <card> --out validation/golden/baseline-harness/<ID>`
(Q-tier, card from `bin/gpu_idle 1`); E-tier without `--keep-state` and `--gpus`, with `--budget 2400`.

| ID | Cards | Golden duration | Repeat duration | Repeat vs golden | Spread measured |
|---|---|---|---|---|---|
| Q1 | 1 (card 0) | 23 s | 21 s | `cpu`: 15/15 pass | 59 steps, 6 evals identical; every tensor of 5 checkpoints max\|d\| 0 |
| Q2 | 1 (card 0) | 26 s | 25 s | `gpu`: 27/27 pass | 2 x 59 steps, 2 x 6 evals identical; 10 checkpoints max\|d\| 0 |
| Q3 | 1 (card 0) | 25 s | 29 s | `gpu`: 27/27 pass | 2 x 39 steps, 2 x 4 evals identical; 8 checkpoints max\|d\| 0; check: 2 PSs x 2 all-reduce rounds, client models equal |
| Q4 | 1 (card 0) | 36 s | 158 s (about 120 s of it waiting for the `heavy` lock) | `gpu`: 33/33 pass | 599 + 609 steps, 2 x 12 evals identical; 13 checkpoints max\|d\| 0; check: victim restored at version 1 == PS model |
| E1 | 2 (1,2) | 96 s | 92 s (cards 0,1) | `fsdp`: 13/13 pass | 191 steps and 1 eval identical as printed; state_stats max/min Δ 3.2e-7, sum/abs-sum Δ 9.2e-9 per element (the noise floor below) |
| E2 | 2 (0,1) | 284 s | - | - | 2 clients x 119 steps, 2 rounds of 2 workers x 1 big step; no checkpoints by design (Llama-1B, 15 GB each), so no state |
| E3 | 2 (0,1) | 183 s | - | - | 2 x 287 steps, 2 evals each; 2 PSs x 3 all-reduce rounds; check pass: client models equal at 3 versions |
| E4 | 3 (0,1,3; three-card window from `gpu_idle 3`, no fallback) | 301 s | - | - | 3 x 719 steps, 2 evals each; 3 rounds of 3 workers x 60 big steps; not expected to be bit-reproducible (3-term PS sum in arrival order) |
| E5 | 2 (0,1) | 164 s (harness `4bdc6e8`, second attempt) | - | - | victim killed at iter 98 after its round-1 sync (95), relaunched with `--restore_from_failure`: 99 + 191 steps; PS 3 rounds x 1 worker x 8 big steps, 1 restored send, 0 outdated; check pass: restored version 1 == PS model. First attempt failed on the harness stop defect (sharp edge below); its logs are in `validation/p0/goldens/E5-fail1-orphan-ranks/` |

The E-tier runs are much shorter than the plan's 20-30 minutes (step counts above); the scenarios are left as
they are for now, and the fsdp noise floor is measured on these lengths. Only E1 has a same-seed repeat.

The Q-tier is bit-reproducible on one card: the gpu profile's margins are never used by a same-seed repeat.
The checkpoint files' sha256 differ between any two runs although every tensor is equal: the pickles embed
`model_args.out_dir` (the run directory). Compare checkpoints tensor-wise (`compare.py`, `state.py equal`), not by
file hash; `state_stats.json` keeps the sha only to identify the file.

## Phase gates

### P1 gate (T1.5, 2026-10-09): `refactor-phase1` @ `9a0b5ab`

Candidate `9a0b5abf9d` (P0 harness, T1.0, T1.1b, T1.2, T1.3, T1.4), seed 4096, harness of the same sha
(E4/E6 re-compared with the `fedavg` profile of this section's commit). Goldens `golden/baseline-harness/<ID>`
(`e521715a68`); Q5 against `golden/refactor-phase1-t1.4-f5a47f5/Q5` (T1.4 recorded the new `loss_train` count);
E6 has no baseline golden: recorded at the gate (`golden/refactor-phase1-9a0b5ab/E6`) and compared with the E4
golden. Candidates in `validation/candidate/refactor-phase1/9a0b5ab/`, cards from `bin/gpu_idle`, every run
through `bin/heavy`. Duration: meta.json start to end (golden in brackets). Report: `validation/p1/t1.5/`.

| Scenario | Profile | Cards | Duration s | Comparator | Scenario check | Result |
|---|---|---|---|---|---|---|
| Q1 | cpu | 1 | 23 (23) | 15/15 | - | pass |
| Q2 | gpu | 1 | 27 (26) | 27/27 | - | pass |
| Q3 | gpu | 1 | 29 (25) | 27/27 | 2 PSs x 2 all-reduce rounds, client models equal | pass |
| Q4 | gpu | 1 | 41 (36) | 33/33 | victim restored at v1 == PS model, 3 rounds | pass |
| Q5 | gpu | 1 | 28 (25) | 28/28 | 2020 points, 16 types, both workers | pass |
| E1 | fsdp | 0,1 | 98 (96) | 13/13 | - | pass |
| E2 | fsdp | 0,1 | 286 (284) | 13/13 | - | pass |
| E3 | fsdp | 0,1 | 252 (183) | 27/27 | 2 PSs x 3 all-reduce rounds, client models equal at 3 versions | pass |
| E4 | fedavg | 0,1,3 | 297 (301) | 36/36 (fsdp: 25/36, within the same-code spread) | - | pass |
| E5 | fsdp | 0,1 | 157 (164) | 18/18 | victim restored at v1 == PS model, 3 rounds | pass |
| E6 | fedavg, vs E4 golden (`--scenario-alias E6=E4`) | 0,1,3 | 302 | 37/37 | 32442 points, 16 types (all contract types incl. `loss_train`), 3 workers | pass |

The gate runs are the Phase-1 goldens: `validation/golden/phase1-done/{Q1..Q5,E1..E6}` (copies, README there).

### P2 gate (2026-10-09): `refactor-phase1b` @ `fd3edcf`

Candidate `fd3edcf9df` = `refactor-phase1b` after PR #26 (vis-main), #27 (CommOpt-multi-ps, `shared/compression`) and
#28 (vis-main-compression); fresh detached worktree, harness of the same sha, seed 4096, cards from `bin/gpu_idle`,
every run through `bin/heavy`, scenario budgets, E-tier `state_stats.json` only. Goldens `golden/phase1-done/<ID>`
(`9a0b5ab`); E7 against `golden/golden-commopt/E7`, recorded first in the gate at `golden-commopt` `59d495d`
(`CommOpt-multi-ps` + hand-ported seed overlay + equiv-only import guards; it runs the E1 FSDP topology unchanged).
Candidates in `validation/candidate/refactor-phase1b/fd3edcf/`. Duration: meta.json start to end, including the wait
for the `heavy` lock (golden in brackets). Report: `validation/p2/GATE.md`, `validation/p2/gate/`.

| Scenario | Profile | Golden | Cards | Duration s | Comparator | Scenario check | Result |
|---|---|---|---|---|---|---|---|
| Q1 | cpu | phase1-done | 0 | 64 (23) | 15/15 | - | pass |
| Q2 | gpu | phase1-done | 1 | 26 (27) | 27/27 | - | pass |
| Q3 | gpu | phase1-done | 1 | 30 (29) | 27/27 | 2 PSs x 2 all-reduce rounds, client models equal | pass |
| Q4 | gpu | phase1-done | 1 | 42 (41) | 33/33 | victim restored at v1 == PS model, 3 rounds | pass |
| Q5 | gpu | phase1-done | 1 | 27 (28) | 28/28 | 2020 points, 16 types, both workers | pass |
| E1 | fsdp | phase1-done | 0,1 | 93 (98) | 13/13 | - | pass |
| E3 | fsdp | phase1-done | 0,1 | 181 (252) | 27/27 | 2 PSs x 3 all-reduce rounds, client models equal at 3 versions | pass |
| E4 | fedavg | phase1-done | 0,1,3 | 429 (297) | 36/36 | - | pass |
| E7 | fsdp | golden-commopt/E7 | 0,1 | 101 (100) | 13/13 | - | pass |

Rows with max |Δ| > 0 (all others 0): E1 state_stats 3.95e-07; E3 parameter samples 1e-4 (print resolution) and
state_stats up to 3.07e-06; E7 state_stats 2.01e-07; E4 step loss up to 0.0937 (one bf16 quantum at loss 7-9),
eval up to 0.0062, state_stats up to 4.23e-04 (within `fedavg`; same kind as the P1 same-code spread). E1, E3 and
E7 losses are identical as printed.

E7 payloads (golden: the branch's stdout prints; candidate: the `shared/compression` log lines), identical:

| Direction | Payload | Uncompressed | Ratio |
|---|---|---|---|
| client -> PS (gradients) | 237.2289 MB | 474.4670 MB | 0.49999 |
| PS -> client (model state) | 310.9167 MB | 474.4700 MB | 0.655293 |

Tied weights: the PS -> client archive quantises `state_dict()`, in which `lm_head.weight` and `transformer.wte.weight`
are one tensor; `torch.save` stores it once, the archive twice (a behaviour of CommOpt-multi-ps, kept). Hence 0.655
instead of about 0.5 for GPT-2 124M (and 0.99 for the baby GPT-2 of Q6).

The gate runs are the Phase-2 goldens: `validation/golden/phase2-done/{Q1..Q5,E1,E3,E4,E7}` (copies, README there);
E2, E5, E6 were not rerun and keep their `phase1-done` goldens. L1 (single-process LLaMA smoke test) ran at
`refactor-phase1b` `619061f` (PR #28, same trainer trees as `fd3edcf`): pass, 7 steps, 2 syncs; at `dd34063` (before
the fix) the client failed at the first step.

### P3b equivalence (issue #12, 2026-10-09): `refactor-phase2` after the merges with main

The finetuning scenarios run on both CLIs: `_p3_ft.sh` detects the modular one (`client/tasks/finetune/`) and
then starts `client.main` (YAML `task_type=finetune`, `adaptation=<method>`, `--runs_root`, seed flags) and the PS
with `--task_type finetune --adaptation <method> --sync_mode sync`. Candidates at `306bf37` (after the merge of
`4bf78d6`), harness `4bf78d6`, seed 4096, one card from `bin/gpu_idle 1`; every comparison max |Δ| 0.

| Scenario | Golden | Profile | Result |
|---|---|---|---|
| Q8, Q8b, Q10 | `golden/refactor-phase2-bef64c4` | gpu | 26/26, 20/20, 20/20 |
| Q9 | `golden/p3a-pre-port-harness-98e3742` | gpu | 24/24 |
| Q1 / Q2 / Q3 / Q4 / Q5 | `golden/phase2-done` (Q1-Q4 also `baseline-harness`) | cpu / gpu | 15/15, 27/27, 27/27, 33/33, 28/28 |

Report: `validation/p3/3b/REPORT.md`.

### P3 gate (2026-10-09): `refactor-phase2` @ `af3367d`

First goldens `golden/refactor-phase2-af3367d/{E8a,E8b,E8c,E9a,E9b}`, each repeated once on cards 0,1 (`gpu_idle 2`);
every repeat passes the gpu profile with max |Δ| 0 (E8: 26/26, E9: 20/20). E8a/E8b and E9a execute the FSDP finetuning
path (torchrun nproc 1, bf16, use_orig_params); RAVAN on LLaMA under FSDP is deferred (E9b single process). Record:
`validation/p3/3b/GATE.md`.

### P4 gate (issue #13, 2026-10-09): `main` @ `a1eed26` (goldens `golden/refactor-merged`)

E10: every scenario once at the merged sha, from a fresh detached worktree (harness of the same sha; X1-X4 from this
branch via `--scenario-dir`), seed 4096, cards from `bin/gpu_idle` (re-checked before every launch), every run through
`bin/heavy`, scenario budgets, E-tier `state_stats.json` only; each run against the latest golden of its paradigm.
Candidates `validation/candidate/main/a1eed26/`; record `validation/p4/GATE.md`, full comparator rows
`validation/p4/REPORT.md`. Duration: meta.json start to end. All 30 runs exit 0; 23 comparisons, all pass.

| Run | Profile | Golden (ref) | Cards | Duration s | Comparator | Scenario check | Result |
|---|---|---|---|---|---|---|---|
| Q1 | cpu | `phase2-done/Q1` (P2 gate run at fd3edcf) | 0 | 23 | 15/15 | - | pass |
| Q2 | gpu | `phase2-done/Q2` | 0 | 27 | 27/27 | - | pass |
| Q3 | gpu | `phase2-done/Q3` | 0 | 31 | 27/27 | 2 PSs x 2 all-reduce rounds; client models equal at 2 versions | pass |
| Q4 | gpu | `phase2-done/Q4` | 0 | 40 | 33/33 | victim client1 killed after round 1, restored v1 == PS model, 3 rounds | pass |
| Q5 | gpu | `phase2-done/Q5` | 0 | 27 | 28/28 | 2020 points, 16 types, both workers | pass |
| Q6 | feature | `golden-commopt/Q6` (59d495d) | 0 | 27 | 27/27 | - | pass |
| Q5c | check only | - | 0 | 27 | - | 2584 points, 22 types (v1 + 6 compression types), both workers | pass |
| Q1c | check only (CPU) | - | none | 33 | - | run exit 0 | pass |
| Q8 | gpu | `refactor-phase2-bef64c4/Q8` | 0 | 61 | 26/26 | 2 syncs per client, val f1/em lines | pass |
| Q8b | gpu | `refactor-phase2-bef64c4/Q8b` | 0 | 50 | 20/20 | 2 syncs per client | pass |
| Q9 | gpu | `p3a-pre-port-harness-98e3742/Q9` | 0 | 89 | 24/24 | 4 syncs per client | pass |
| Q10 | gpu | `refactor-phase2-bef64c4/Q10` | 0 | 78 | 20/20 | 2 syncs per client, LoRA / LLM phase lines | pass |
| L1 | check only | - | 0 | 192 | - | run exit 0, step lines, 2 syncs | pass |
| X1 | check only | - | 0 | 76 | - | 2 probes refused with the expected message; control PS listened, received nothing | pass |
| X2 | check only (CPU) | - | none | 14 | - | 3 probes refused with the expected message; control PS listened, received nothing | pass |
| E1 | fsdp | `phase2-done/E1` | 0,1 | 95 | 13/13 | - | pass |
| E2 | fsdp | `phase1-done/E2` (9a0b5ab) | 0,2 | 299 | 13/13 | - | pass |
| E3 | fsdp | `phase2-done/E3` | 0,2 | 179 | 27/27 | 2 PSs x 3 all-reduce rounds; client models equal at 3 versions | pass |
| E5 | fsdp | `phase1-done/E5` (9a0b5ab) | 0,3 | 150 | 18/18 | victim client0 killed after round 1, restored v1 == PS model, 3 rounds | pass |
| E7 | fsdp | `phase2-done/E7` | 0,3 | 97 | 13/13 | - | pass |
| E8a | gpu | `refactor-phase2-af3367d/E8a` | 0,3 | 123 | 26/26 | 2 syncs per client, val f1/em | pass |
| E8b | gpu | `refactor-phase2-af3367d/E8b` | 0,3 | 223 | 26/26 | 2 syncs per client | pass |
| E8c | gpu | `refactor-phase2-af3367d/E8c` | 0,3 | 164 | 26/26 | 2 syncs per client | pass |
| E9a | gpu | `refactor-phase2-af3367d/E9a` | 0,3 | 292 | 20/20 | 2 syncs per client | pass |
| E9b | gpu | `refactor-phase2-af3367d/E9b` | 0,3 | 312 | 20/20 | 2 syncs per client | pass |
| X3 | gpu (first golden) | - | 0,3 | 185 | - | victim client1 killed after round 1 (iter 102), restored v1 (479.28 MB), restored model == client0's v1 model (state_stats max \|d\| 0), 3 PS rounds x 2 workers | pass |
| X3-repeat | gpu | the X3 run above | 0,3 | 184 | 32/32 | same as X3 | pass |
| X4 | check only (smoke) | - | 2,3 | 298 | - | 2 PSs x 2 all-reduce rounds; both clients 2 syncs; no state compared | pass |
| E4 | fedavg | `phase2-done/E4` | 0,1,2 (3-card window, no fallback) | 300 | 36/36 | - | pass |
| E6 | fedavg | `phase1-done/E6` (9a0b5ab) | 0,1,2 (no fallback) | 587 | 37/37 | 32449 points, 16 types, 3 workers | pass |

Rows with max |Δ| > 0 (every other comparator row is 0; all within tolerance):

| Run | Largest rows | Tolerance |
|---|---|---|
| E1 | parameter samples 1e-4 (print resolution); state_stats 9.46e-07 | abs 1e-3; atol 1e-4 |
| E2 | step loss 0.0008 (client0), 0.0007 (client1) | rel 1e-3 / RMSE 1e-3 |
| E3 | eval loss 0.0032 (both clients, loss about 9: rel 3.5e-4); state_stats 1.06e-05 | rel 1e-3; atol 1e-4 |
| E5 | parameter samples 1e-4; state_stats 5.29e-07 | abs 1e-3; atol 1e-4 |
| E7 | eval loss 0.0016 (rel about 1.7e-4); parameter samples 1e-4; state_stats 3.6e-07 | rel 1e-3; abs 1e-3; atol 1e-4 |
| E4 | step loss 0.0937 / 0.0937 / 0.0469 (one bf16 quantum at loss 7-9) | fedavg rel 0.035 / RMSE 0.051 |
| E6 | step loss 0.141 (client0), 0.0937 (clients 1, 2) | fedavg rel 0.035 / RMSE 0.051 |

All Q-tier runs, E8a-E9b and the X3 repeat: every row max |Δ| 0 (bit-identical losses, syncs, PS rounds and state).

RFC matrix (RFC #2 §5; issue #13 P4.2/P4.3):

| # | Model | Adaptation | Task | FSDP | Multi-PS | Scenario(s) | Result |
|---|---|---|---|---|---|---|---|
| 1 | GPT-2 baby | none (pretraining) | text generation | no | no | Q1 (cpu), Q2, Q5 (telemetry), Q6 (compression); Q1c on CPU only; Q5c compression telemetry | pass (Q1c, Q5c: check only, pass) |
| 2 | GPT-2 baby | none | text generation | no | yes (2 PS) | Q3 | pass |
| 3 | GPT-2 124M | none | text generation | yes (nproc 2) | no | E1; E7 (+ payload compression) | pass |
| 4 | GPT-2 124M | none | text generation | yes (nproc 1 per client) | yes (2 PS) | E3 | pass |
| 5 | GPT-2 124M | none, FedAvg (3 clients) | text generation | yes (nproc 1) | no | E4; E6 (+ telemetry) | pass (fedavg) |
| 6 | Fault recovery, pretraining | none | text generation | no / yes | no | Q4 / E5 | pass / pass |
| 7 | Llama-3.2-1B | none | text generation | yes (nproc 1) | no | E2; L1 (single process) | pass (L1: check only, pass) |
| 8 | Llama-3.2-1B | none | text generation | yes (nproc 1) | yes (2 PS) | X4 | smoke, no golden: pass (2 PSs x 2 all-reduce rounds, both clients 2 syncs, PS1 initial model from PS0; no state) |
| 9 | GPT-2 (HF weights) | LoRA | text generation | no | no | Q8b | pass |
| 10 | GPT-2 (HF weights) | LoRA | text generation | yes | no | - | not run: no scenario; the FSDP LoRA path runs in E8a (QA) and E9a (text generation, Llama) |
| 11 | GPT2ForQuestionAnswering | LoRA | QA (SQuAD) | no / yes (nproc 1) | no | Q8 / E8a | pass / pass |
| 12 | GPT-2 (HF weights) | RAVAN | text generation | no | no | Q9 | pass |
| 13 | GPT2ForQuestionAnswering | RAVAN | QA | yes (nproc 1) | no | E8b | pass |
| 14 | GPT-2 (HF weights) | hybrid LoRA | text generation | no | no | Q10 | pass |
| 15 | GPT2ForQuestionAnswering | hybrid LoRA | QA | no | no | E8c | pass |
| 16 | GPT-2 | hybrid LoRA | any | yes | - | - | **deferred**: hybrid LoRA under FSDP raises NotImplementedError (P3b) |
| 17 | Llama-3.2-1B(-Instruct weights) | LoRA | text generation | yes (nproc 1) | no | E9a | pass |
| 18 | Llama-3.2-1B(-Instruct weights) | RAVAN | text generation | no | no | E9b | pass |
| 19 | Llama-3.2-1B | RAVAN | text generation | yes | - | - | **deferred**: torch 2.5 FSDP (use_orig_params, bf16) fails on RAVAN's trainable tied embedding (`attempting to assign a gradient with dtype BFloat16 to a tensor with dtype float`, P3b GATE) |
| 20 | GPT-2 / Llama | LoRA, RAVAN, hybrid LoRA | any | any | yes | X2 (refusal) | **deferred**: multi-PS all-reduce is pretraining-only (T1.4); RAVAN / LoRA with multi-PS needs an all-reduce over the adapter state. The refusal is tested: X2 pass |
| 21 | GPT-2 | LoRA + payload compression | QA | no | no | X1 (refusal) | **deferred**: v1 sends named pseudo-gradients and RAVAN states uncompressed (RFC P4.3 smoke not possible). The refusal is tested: X1 pass |
| 22 | Fault recovery, finetuning | LoRA | QA | yes (nproc 1) | no | X3 (+ same-seed repeat) | pass; first golden (repeat vs golden 32/32, max \|Δ\| 0) |

The gate runs are the post-merge goldens: `validation/golden/refactor-merged/<run>` (copies, README there); X3 is the
first finetuning fault-recovery golden, X4 a smoke run without golden.

### P5 telemetry contract v2 (issue #14, 2026-10-09): `refactor-phase5-telemetry` @ `a7a05c3`

Candidates `validation/candidate/refactor-phase5-telemetry/a7a05c3/<ID>`, seed 4096, cards from `bin/gpu_idle`.
Default behaviour (telemetry off) against the existing goldens, every comparison max |Δ| 0:

| Scenario | Golden | Profile | Result |
|---|---|---|---|
| Q1 / Q2 / Q3 / Q4 | `golden/phase2-done` | cpu / gpu | 15/15, 27/27, 27/27, 33/33 |
| Q8 | `golden/refactor-phase2-bef64c4` | gpu | 26/26 |
| Q9 | `golden/p3a-pre-port-harness-98e3742` | gpu | 24/24 |

Telemetry on (contract v2, `docs/telemetry.md`):

| Scenario | Compared with | Training | Contract check (`checks.py telemetry`) |
|---|---|---|---|
| Q5 | `golden/phase2-done/Q5` (contract v1) | 27/27 rows, max \|Δ\| 0 | pass: 1719 points, 27 types, clients 0, 1 and the PS; the scenario-check row differs from the v1 golden by design. **New golden** `golden/refactor-phase5-telemetry-a7a05c3/Q5`; a repeat passes against it 28/28 (point counts included) |
| Q5c | (check only) | - | pass: 33 types (client and PS compression types) + 1704 points of the v1 measurement `pretraining` (`VIS_LEGACY_MEASUREMENT=1`) |
| E6 (dashboard run `p5_e6_pretrain_3site_20261009`, `gdlt_backbone`, sites osu/utaustin/umich, cards 0,1,2) | `golden/phase1-done/E6`, fedavg | 36/36 rows within fedavg (step loss max \|Δ\| 0.141 abs, within rel 0.035) | pass: 26722 points, 27 types, 3 clients + PS |
| E8aT = E8a + telemetry (`p5_e8a_lora_qa_2site_20261009`) | `golden/refactor-phase2-af3367d/E8a`, gpu | 25/25 rows, max \|Δ\| 0 | pass: 5096 points, 29 types incl. `eval_f1`, `eval_em` |
| E7T = E7 + telemetry (`p5_e7_comp_1site_20261009`) | `golden/phase2-done/E7`, fsdp | 14/14, losses \|Δ\| 0, state 3.57e-07 | pass: 2507 points, 33 types incl. compression (client) and PS `comp_ratio` |
| E8cT = E8c + telemetry (`p5_e8c_hybrid_qa_2site_20261009`) | `golden/refactor-phase2-af3367d/E8c`, gpu | 25/25 rows, max \|Δ\| 0 | pass: 5115 points, 33 types incl. the hybrid LoRA types |
| E8bT = E8b + telemetry (`p5_e8b_ravan_qa_2site_20261010`, rerun 2026-10-10 after the driver incident; ref e55dd34, cards 0,1) | `golden/refactor-phase2-af3367d/E8b`, gpu | 25/25 rows, max \|Δ\| 0; check row differs by design | pass: 5265 points, 29 types; the RAVAN PS (`ReceiveRavanState`/`SendRavanUpdate`) wrote `aggregated_workers`, `bytes_in`, `bytes_out`, `round`, `allreduce_ms` |

Dashboard checks of the four runs (`make check PROJECT=backbone`, demo and ops): all queries return data (demo 26/26 each; ops 38/38, 41/41, 45/45, 45/45). E8aT, E7T and E8cT were scenario files outside the repository at the time (`validation/p5/code/scenarios/`, run
with `--scenario-dir`; they source E8a/E7/E8c and `_telemetry.sh`); since P7.13 all four telemetry variants live in
`scripts/dev/equiv/scenarios/` (see "Telemetry scenarios at 2b14adf"). Dashboard checks (`make check PROJECT=backbone`) and
screenshots: `validation/p5/code/REPORT.md`.

### P6 release gate (2026-10-10): `main` @ `0289e8f`

E1, E4, E8a at the final `main` tip against the P4 goldens (`golden/refactor-merged`), `--ref 0289e8f`, harness of the same
sha, seed 4096, cards from one `bin/gpu_idle 3` window (0,1,2; two-card runs on 0,1), nvidia-smi and a torch CUDA probe per
card before every launch, every run through `bin/heavy`, E tier `state_stats.json` only. Candidates
`validation/candidate/main/0289e8f/`; record `validation/p6/GATE.md`, comparator tables `validation/p6/gate/cmp_<run>.md`.
Duration: meta.json start to end. All runs exit 0; all comparisons pass.

| Run | Profile | Golden (ref) | Cards | Duration s | Comparator | Scenario check | Result |
|---|---|---|---|---|---|---|---|
| E4 | fedavg | `refactor-merged/E4` | 0,1,2 (no fallback) | 308 | 36/36 (step loss max \|Δ\| 0.0937, state 7.47e-04) | - | pass |
| E1 | fsdp | `refactor-merged/E1` | 0,1 | 96 | 13/13 (state 2.61e-07) | - | pass |
| E8a | gpu | `refactor-merged/E8a` | 0,1 | 139 | 26/26, max \|Δ\| 0 | 2 syncs per client, val f1/em | pass |

## P7 E-tier runs at 3cbc761 (2026-10-23)

The E-tier runs deferred by the P7 PRs (#41, #42, #44, #45, #46) at `main` @ `3cbc761`, `--ref 3cbc761`,
harness of the same sha, seed 4096, every run through `bin/heavy`, E tier `state_stats.json` only. Cards from one
`bin/gpu_idle N` window per driver mode (`validation/p7/e/bin/wave.sh two|three`), nvidia-smi and a torch CUDA probe per card
before every launch. Candidates `validation/p7/e/cand/<run>`, comparator tables `validation/p7/e/cmp/cmp_<name>.md`, record
`validation/p7/e/RECORD.md`. Duration: meta.json start to end. All runs exit 0; every training row of every comparison passes.

| Run | Profile | Golden (ref) | Cards | Duration s | Comparator | Scenario check | Result |
|---|---|---|---|---|---|---|---|
| E4 | fedavg | `refactor-merged/E4`, `--declared-new '^ckpt[.]pt$'` | 0,2,3 | 498 | 37/37 (step loss max \|Δ\| 0.0937, state 8.19e-04) | - | pass |
| E4s | fedavg | none: first golden | 0,2,3 | 389 | informational vs `refactor-merged/E4` (`--scenario-alias E4s=E4`): 32/38, the 6 FAILs are step loss and first batch of each client (different shard per client, expected) | `checks.py data_shard` pass: shards 0/3, 1/3, 2/3 of 9035581465 windows, disjoint | pass; golden |
| E4s-r2 | fedavg | E4s | 0,2,3 | 392 | 40/40 (step loss max \|Δ\| 0.0469, state 3.22e-05) | pass, same shard ranges | pass |
| E6 (`p7_e6_pretrain_3site_20261021`, `gdlt_backbone`, sites osu/utaustin/umich) | fedavg | `refactor-merged/E6`, `--declared-new '^ckpt[.]pt$'`; `refactor-merged/E4` (`--scenario-alias E6=E4`) | 0,2,3 | 455 | 37/38: every training row pass, the scenario-check row differs by design (contract-v1 golden check); vs E4 38/38 | `checks.py telemetry` pass: 22400 points, 27 types, writers client:0/1/2 and ps:ps | pass; golden |
| E8aT (`p7_e8a_lora_qa_2site_20261021`, sites osu/umich; scenario file `validation/p5/code/scenarios/E8aT.sh`) | gpu | `refactor-merged/E8a` (`--scenario-alias E8aT=E8a`, `--declared-new '^ckpt[.]pt$'`) | 2,3 | 174 | 26/27: every training row max \|Δ\| 0, the scenario-check row differs by design (golden: sync check) | `checks.py telemetry` pass: 4244 points, 29 types incl. `eval_f1`, `eval_em` | pass |

- E4: `--round_timeout` (P7.5, off by default) is equivalence-neutral at E4 scale; the only new row is the declared
  `ckpt.pt` of P7.1.
- E4s: first golden for `data_shard: client` (P7.2) at E4 scale; a same-seed repeat reproduces it 40/40.
- E6 and E8aT: telemetry contract v2.1 (P7.3) exercised at E scale on pretraining (3 sites) and LoRA QA finetuning
  (2 sites); the upload changes no training number.
- E6: a same-seed repeat (2026-10-24, `--ref 3cbc761`, cards 1,2,3, run tag `p7_e6_pretrain_3site_r2_20261024`,
  `validation/p7/pre/main/cand/E6-r2`) reproduces the `p7-done-3cbc761/E6` golden 40/40 under `fedavg`
  (`validation/p7/pre/main/cmp/cmp_E6-r2_vs_golden.md`; `checks.py telemetry` 22282 points, 27 types, same writers).

Golden directory: `validation/golden/p7-done-3cbc761/{E4s,E6}` (README there). Compare later E4s runs with
`--profile fedavg` (the scenario-check row compares the `data_shard` check) and E6 runs with `--profile fedavg` and
`checks.py telemetry` (the scenario-check row compares per-writer point counts, `gpu_util` excluded).

## Post-merge gates at c9cbbbf (2026-10-24)

#51 (E-tier record), #50 (P7.11) and #49 (P7.12) were validated separately on their branches and landed on `main` as
rebases; `main` @ `c9cbbbf` is their union, so both tiers were run again on it: harness of the same sha, `--ref c9cbbbf`,
seed 4096, every run through `bin/heavy`, one `bin/gpu_idle` window per driver plus nvidia-smi and a torch CUDA probe per
card before every launch. Drivers `validation/p7/post/bin/{gate.sh,ewave.sh,e1_rerun.sh,e5_rerun.sh}`; candidates and
tables under `validation/p7/post/` (Q tier `cand,cmp/main-c9cbbbf/`, E tier `main/{cand,cmp}/`).

Q tier (06:44-07:16 UTC, card 2, one run after the other): Q1 16/16 (`cpu`); Q2 28/28, Q3 28/28, Q4 34/34, Q8 27/27,
Q8b 20/20, Q9 24/24, Q10 20/20 (`gpu`, `golden/refactor-merged`, `--declared-new '^ckpt[.]pt$'`); Q5 29/29 and Q6 28/28
(`golden/p7-3-da189e4`); Q11 21/21 (`golden/p7-1-5c68548`); Q12 30/30 (`golden/p7-2-ed0dda8`); the Q13, X1 and X2 checks
pass; L1 exits 0. Bit-exact wherever the profile demands it.

E tier (07:43-09:30 UTC; goldens `golden/refactor-merged/<ID>`, `--declared-new '^ckpt[.]pt$'`; duration = run.sh wall):

| Run | Profile | Cards | Duration s | Comparator | Scenario check | Result |
|---|---|---|---|---|---|---|
| E8a | gpu | 1,2 | 163 | 27/27, max \|Δ\| 0 | 2 syncs per client | pass |
| E8b | gpu | 1,2 | 293 | 27/27, max \|Δ\| 0 | 2 syncs per client | pass |
| X3 | gpu | 1,2 | 243 | 33/33, max \|Δ\| 0 | victim restored, restored model == PS model | pass |
| E4 | fedavg | 1,2,3 | 434 | 37/37 (step loss max \|Δ\| 0.0937, state 1.14e-03) | - | pass |
| E1 | fsdp | 1,2; rerun 2,3 | 113; 133 | first run 10/14: client0 died at step 99 with a CUDA error when another user's job started on card 1 mid-run (steps 0-98 identical to the golden); rerun 14/14 (step loss max \|Δ\| 0, state 1.2e-06) | - | pass (rerun) |
| E3 | fsdp | 2,3 | 262 | 28/28 (step loss max \|Δ\| 0, state 1.06e-05) | 2 PSs x 3 all-reduce rounds, client models equal | pass |
| E5 | fsdp | 2,3; repeat 2,3 | 193; 193 | first run 18/19: one step-loss point of the restored incarnation (step 123) 9.1406 vs 9.0469, the other 287 points and the final loss identical; same-seed repeat 19/19 (step loss max \|Δ\| 0, state 1.41e-05) | victim restored, restored model == PS model (both runs) | pass (repeat) |
| E7 | fsdp | 2,3 | 133 | 14/14 (step loss max \|Δ\| 0, state 1.57e-06) | - | pass |
| E8c | gpu | 2,3 | 274 | 27/27, max \|Δ\| 0 | 2 syncs per client | pass |
| E9a | gpu | 2,3 | 310 | 20/20, max \|Δ\| 0 | 2 syncs per client | pass |
| E9b | gpu | 2,3 | 348 | 20/20, max \|Δ\| 0 | 2 syncs per client | pass |
| E2 | fsdp | 2,3 | 274 | 13/13 (step loss max \|Δ\| 0.0006) | - | pass |
| X4 | smoke | 2,3 | 293 | check only | 2 PSs x 2 all-reduce rounds, every client 2 syncs | pass |

The finetuning path (E8*, E9*, X3) is bit-exact against the goldens; the pretraining rows are within the fsdp and fedavg
tolerances with the magnitudes seen on the branches. The E1 failure was interference, not a code difference. The E5 point
is a one-off (the repeat on the same cards reproduces the golden exactly) and is recorded so that a recurrence is noticed.

## Telemetry scenarios at 2b14adf (2026-10-25)
Q tier at `34a3f81` (2026-10-25 04:50-05:22 UTC, card 0, driver `validation/p7/post/bin/gate.sh`): X2 Q1 Q2 Q3 Q4
Q5 Q6 Q8 Q8b Q9 Q10 Q11 Q12 Q13 X1 L1 all exit 0; every comparison bit-exact against the golden each scenario was
recorded with (Q1 16/16, Q2 28/28, Q3 28/28, Q4 34/34, Q5 29/29, Q6 28/28, Q8 27/27, Q8b 20/20, Q9 24/24,
Q10 20/20, Q11 21/21, Q12 30/30), the same counts as at c9cbbbf; Q13, X1, X2 and L1 checks pass. Tables under
`validation/p7/post/cmp/main-34a3f81/`.

The telemetry variants E7T, E8aT, E8bT and E8cT (`scripts/dev/equiv/scenarios/`, moved from
`validation/p5/code/scenarios/`) run from the repository at `2b14adf` (the commit that added them; this record is the
commit after it, docs only): `--ref 2b14adf`, harness of the same sha, seed 4096, run through `bin/heavy`, E tier
`state_stats.json` only, default scratch bucket `gdlt_refactor_test`. Cards from `bin/gpu_idle 2` (10 polls) before each
run, then nvidia-smi and a torch CUDA probe per card under `validation/locks/card.lock` right before the launch (driver
`validation/p7/13/bin/tel.sh`). Compared with `golden/refactor-merged/<base>`, `--scenario-alias <ID>=<base>
--declared-new '^ckpt[.]pt$'`; candidates `validation/p7/13/cand/<ID>`, tables `validation/p7/13/cmp/cmp_<ID>.md`.
Duration: run.sh wall. All runs exit 0; every training row of every comparison passes.

| Run | Profile | Golden + alias | Cards | Duration s | Comparator | Telemetry check (`checks.py telemetry`) | Result |
|---|---|---|---|---|---|---|---|
| E7T | fsdp | `refactor-merged/E7`, `E7T=E7` | 0,1 | 134 | 15/15 (step loss max \|Δ\| 0, state 1.69e-05) | pass: 2100 points, 33 types, writers client:0 and ps:ps | pass |
| E8aT | gpu | `refactor-merged/E8a`, `E8aT=E8a` | 0,1 | 163 | 26/27: every training row max \|Δ\| 0, the scenario-check row differs by design (golden: sync check) | pass: 4228 points, 29 types incl. `eval_f1`, `eval_em` | pass |
| E8bT | gpu | `refactor-merged/E8b`, `E8bT=E8b` | 0,1 | 286 | 26/27: every training row max \|Δ\| 0, the scenario-check row differs by design (golden: sync/RAVAN check) | pass: 4399 points, 29 types | pass |
| E8cT | gpu | `refactor-merged/E8c`, `E8cT=E8c` | 0,1 | 263 | 26/27: every training row max \|Δ\| 0, the scenario-check row differs by design (golden: sync check) | pass: 4254 points, 33 types incl. the hybrid LoRA types | pass |

## Seed overlay and nondeterminism

`baseline-harness` adds to `client/train.py` of the pre-consolidation `main` (`11eff39`): when `GDLT_SEED` is set it replaces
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

- torchrun (torch 2.5) starts every worker rank with `start_new_session=True`: killing the torchrun process
  or its process group leaves the ranks running. `gdlt_stop` therefore signals the whole process tree taken
  before the signal (fixed after the first E5 golden attempt, in which the "killed" client's ranks kept
  training next to the relaunched client and the PS rejected the relaunched client's gradient as outdated).
- `device: cpu` cannot run on the pre-consolidation `main` (`11eff39`): the CPU branch of `init_dataloader` passes
  `persistent_workers=True` with `num_workers=0` (DataLoader raises), the shuffle log in
  `IterableTextDataset.__iter__` references `worker_id` that only exists in worker processes, and the step
  logging calls `torch.cuda.reset_peak_memory_stats()` unconditionally. The baseline is not patched for it,
  so Q1 runs its single client on one card with deterministic algorithms and is compared bit-exact.
  T1.4 (`refactor-phase1-t1.4-task-type`) fixes the CPU path; `Q1c` is Q1 with `device: cpu` and no visible
  card, for refs from T1.4 on.
- Single-process clients never upload `loss_train` before T1.4 (the loss stays a tensor and the exporter
  accepts only int/float), so Q5 allows the gap; from T1.4 on the point count of `loss_train` equals the
  number of logged steps and Q5 is compared against a golden recorded at T1.4.
- `shakespear_char_cpu.yaml` and `shakespear_char_small.yaml` used the old flat layout (no `model:`,
  no `log_dir`) and did not validate against `TrainingConfig` (removed in P7.12); the scenarios use
  `shakespear_char.yaml`.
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
| `shakespeare_char` | `client/data/shakespeare_char/prepare.py`, run once; linked (`GDLT_DATA_SHAKESPEARE`) | Q1-Q5 |
| `openwebtext_gpt` / `openwebtext` | GPT-2-token bins of `client/data/openwebtext_gpt/prepare.py` (18 GB, `GDLT_DATA_OWT_GPT`); linked | E1, E3-E6 |
| `openwebtext_llama` | Llama-token bins of `client/data/openwebtext_llama/prepare.py` (32 GB, `GDLT_DATA_OWT_LLAMA`); linked | E2 |
| `shakespeare_llama` | `scripts/dev/equiv/prepare_shakespeare_llama.py input.txt <dir>` (tiny-shakespeare, Llama-3.2-1B tokenizer, uint32), `$GDLT_V/p3/data/shakespeare_llama` | E9 |
| `squad_full` | `scripts/dev/equiv/prepare_squad_subset_ft.py <dir> 87599 10570` (all of SQuAD v1.1, tokenised like `client/data/squad/prepare.py`; dict of tensors, `gdlt-squad-tensors-1`), `$GDLT_V/p3/data/squad_full_t` (`squad_full`: the same examples as the pickled `datasets.Dataset` the client read before issue #58) | E8 |
| `squad_subset` | `scripts/dev/equiv/prepare_squad_subset_ft.py <dir> 2000 400` (the first 2000 train / 400 validation examples, as above), `$GDLT_V/p3/data/squad_subset_t` (`squad_subset`: the pickled `datasets.Dataset` of before issue #58, same examples) | Q8, X1 |

## CI (GitHub Actions)

`.github/workflows/ci.yml` runs on every push and pull request, two jobs of at most ten minutes each on a hosted
runner without a GPU. Every step is a script under `scripts/ci/` and runs the same way locally.

| Job | Step | Script |
|---|---|---|
| `checks` | `bash -n` on every tracked `*.sh` and every tracked file with a bash/sh shebang | `scripts/ci/check_scripts.sh` |
| `checks` | history hygiene scan over all fetched refs (`fetch-depth: 0`) | `scripts/ci/repo_hygiene.sh` |
| `checks` | gRPC stubs: install the grpcio-tools version the committed stubs name (`GRPC_GENERATED_VERSION`, today 1.66.0 with protobuf 5.27.2 headers), regenerate into a temporary directory with the command of `compile_grpc.sh`, diff | `scripts/ci/proto_stubs.sh` |
| `q1c-cpu` | torch 2.5.1+cpu and `scripts/ci/requirements-cpu.txt`; prepare shakespeare_char and check its hashes; run Q1c (`--scenario-dir scripts/ci/scenarios --ref .`) with a pass-through `bin/heavy` under a private harness root; compare with `tests/golden/Q1c` under the `cpu` profile with `--no-state` | `scripts/ci/q1c_cpu.sh` |

`scripts/ci/scenarios/Q1c.sh` is Q1c (3 rounds of 5 big steps, 59 steps) plus pinned CPU numerics, so that a
golden recorded on an AVX-512 host reproduces on an AVX2-only runner: two threads, `ATEN_CPU_CAPABILITY=avx2`,
`MKL_CBWR=AVX2`, `ONEDNN_MAX_CPU_ISA=AVX2`. The golden (`tests/golden/Q1c`, its README holds the provenance) keeps
the traces, `meta.json` and `summary.md`, not the checkpoints. The step losses, evaluations, syncs, PS rounds,
parameter samples, first batch and checkpoint names are compared exactly.

## Other tools

- `scripts/ci/repo_hygiene.sh [-C repo] [--allow regex]`: blobs over 1 MB outside `images/` and paths
  matching `venv|site-packages|node_modules|.pt|.bin|.safetensors|.npy|.log|wandb/|.ipynb_checkpoints`
  across all refs; exit 1 when anything is listed.
- `scripts/dev/equiv/state.py equal a.pt b.pt [--atol X]`: tensor-wise comparison of two checkpoints.
- `scripts/dev/equiv/influx_tool.py ensure-bucket | env | count --start --stop [--run TAG] [--measurement M] | times`:
  the local InfluxDB helper (contract v2 by default; `--measurement pretraining` counts the v1 layout).

## RFC criterion: `scripts/ci/test_*.sh`

The four scripts (`test_ps0.sh`, `test_ps1.sh`, `test_client0.sh`, `test_client1.sh`: 2 PSs with gloo all-reduce
every 3 rounds, one client each, time-based sync every 60 s, `openwebtext_gpt.yaml`) were run once, unchanged,
from `refactor-phase1` `f5beed9` on one card under `bin/heavy`, time-boxed to 10 minutes
(`validation/p0/goldens/p0b_ci.sh`, outputs in `validation/p0/goldens/ci/`). The scripts hard-code
`CUDA_VISIBLE_DEVICES=0` and `=2`; a `python` shim first on `PATH` replaced it with the chosen card for the
clients and with none for the PSs. Result (2026-10-09, card 2): all four started (PSs 02:01:37Z, clients
02:01:52Z), each client synced 7 times (first at iteration 23) in 458 steps with no traceback, each PS logged
9 all-reduce lines, and all four were still running at the time box (02:12:01Z) and stopped on SIGTERM
(02:12:26Z, no SIGKILL needed). The scripts write `out/` (git-ignored; checkpoints deleted after hashing) and
`ps_logs_rank<k>-<port>/` into the repo root; the latter is not covered by the `ps_logs/` ignore pattern.
The four scripts were removed in P7.12 (#48): they were not run by CI, and scenario Q3 covers their topology.
