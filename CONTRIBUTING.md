# Contributing

This repository is shared by several groups and carries their history. The rules below keep `main` releasable
and keep every change provable: a pull request shows, with the equivalence harness, that the behaviour it claims
to keep is unchanged. The decisions behind them are in RFC issue #2.

## Branches and merges

- `main` is the only long-lived branch. Work happens on a topic branch and reaches `main` through a pull request.
- Within a topic branch, rebase freely (`git rebase --committer-date-is-author-date` keeps the dates). Larger
  efforts that span several pull requests use a working branch and are merged into `main` with
  `git merge --no-ff`, so they stay visible in the history.
- History on the upstream is never rewritten: no force-push to a shared branch, no rewritten commits that are
  already pushed.
- Branches that are retired are tagged `archive/<branch>` before the branch is deleted; branches whose commits
  are all in `main` are deleted without a tag.
- Generated stubs: change `shared/grpc_parameter_server/parameter_server.proto` additively only (new RPCs and
  messages, never renumbered fields) and regenerate with `bash compile_grpc.sh` using grpcio-tools 1.66.0, the
  version the committed stubs carry; CI fails when the stubs and the `.proto` disagree.
- Repository hygiene: no checkpoints, datasets, virtual environments, logs or other large or generated files.
  `scripts/ci/repo_hygiene.sh` (blobs over 1 MB outside `images/`; paths matching venv, site-packages, `*.pt`,
  `*.bin`, `*.safetensors`, `*.npy`, `*.log`, `wandb/`) must pass on every pull request.

## Behaviour-preservation contract

- Every pull request leaves the default behaviour unchanged. A new feature ships behind a flag or YAML key whose
  default reproduces the current path.
- Every pull request that touches the training path (client, tasks, models, data, parameter servers, protocol,
  compression) carries the equivalence table below, with the golden and the candidate it compared.
- An intended behaviour change (a bug fix that changes numbers, a new default) is declared in the pull request:
  what changes and why, the comparison that shows the difference is the declared one and nothing else, and a new
  golden recorded at the change.

## Validation protocol

The harness is `scripts/dev/equiv/` ([`docs/validation.md`](docs/validation.md) is the full reference).

```bash
H=scripts/dev/equiv
$H/run.sh --scenario Q2 --ref HEAD --seed 4096 --out <candidate-dir>            # the change
$H/compare.py <golden-dir> <candidate-dir> --profile gpu --md                  # the PR table rows
```

### Tiers

| Tier | When | What | Where |
|---|---|---|---|
| CI | every push and pull request (GitHub Actions) | `bash -n` on every script, the hygiene scan, the gRPC stubs, Q1c on the CPU against `tests/golden/Q1c` (bit-exact, without the checkpoint tensors) | `.github/workflows/ci.yml` |
| Q (quick) | every pull request that touches the training path | baby GPT-2 (`client/config/shakespear_char.yaml`), step-based sync, fixed seed, minutes on a CPU or one GPU: Q1 / Q1c (one client), Q2 (two clients), Q3 (two parameter servers), Q4 (fault recovery), Q5 (telemetry), Q6 (compression), Q8 to Q10 (LoRA, RAVAN, hybrid LoRA) | the validation server |
| E (exit) | once per larger change set, before it reaches `main` | the real models on up to three GPUs, time-boxed: E1 GPT-2 FSDP, E2 LLaMA-1B, E3 two parameter servers, E4 FedAvg (three clients), E5 fault recovery, E6 telemetry, E7 compression, E8 GPT-2 LoRA / RAVAN / hybrid LoRA on SQuAD, E9 LLaMA-1B LoRA / RAVAN, X1 to X5 (refusals, finetuning fault recovery, LLaMA with two parameter servers, parameter-server restart) | the validation server |

Pick the scenarios the change can affect; when in doubt run all Q scenarios. Every run uses `--sync_mode sync`
(time-based sync is not reproducible), seed 4096 and `GDLT_DETERMINISTIC=1` (the harness sets both).

### Golden provenance

- A golden is a harness run directory recorded once per source ref with seed 4096; its `meta.json` holds the
  exact commands, the sha, the environment fingerprint and the cards. It is never edited after the fact.
- Each scenario is compared with the latest golden of its paradigm. Today these are the runs of the
  consolidation gate at `main` @ `a1eed26`: `validation/golden/refactor-merged/<ID>/` on the
  validation server (listed in `docs/validation.md`, "P4 gate"). The CI golden `tests/golden/Q1c` was recorded at
  `main` @ `7088a8e`.
- A feature absorbed from another branch is compared with a golden recorded from that branch's own tip (plus the
  seed overlay), not with `main`.
- After a declared behaviour change, record a new golden at the change (`--ref <sha>`), name it after the ref
  (`validation/golden/<ref>-<short-sha>/<ID>/`), and say in the pull request which golden it replaces.

### Tolerance profiles

`compare.py --profile` reads `scripts/dev/equiv/tolerances.json`:

| Profile | Used for | Step / eval loss | State (per element) | Parameter samples | Payload MB |
|---|---|---|---|---|---|
| `cpu` | Q1, Q1c | exact | exact | exact | exact |
| `gpu` | Q2-Q5, Q8-Q10, E8, E9, X3 | abs 1e-5 (= the same printed value) | atol 1e-6 | abs 1e-4 | exact |
| `fsdp` | E1-E3, E5, E7 | rel 1e-3 per step, RMSE 1e-3 | atol 1e-4 | abs 1e-3 | exact |
| `fedavg` | E4, E6 | rel 3.5e-2, RMSE 5.1e-2; eval abs 5.7e-2 | atol 3.5e-3 | abs 1e-3 | exact |
| `feature` | Q6 | rel 1e-2, RMSE 1e-2 | atol 1e-2 | abs 1e-2 | rel 1 % |

Sync iterations and versions, the parameter-server rounds, the first batch and the checkpoint names are exact in
every profile. The `fsdp` and `fedavg` values come from measured same-code spreads (the noise floor in
`tolerances.json`). Change a tolerance only in `tolerances.json`, in its own commit, with the measurement that
justifies it, and say so in the pull request.

### The pull-request table

Paste the comparator output and one summary row per scenario (example rows; `1234abc` stands for the candidate):

| Scenario | Profile | Golden (ref @ sha) | Candidate (sha) | Cards | Comparator | Scenario check | Result |
|---|---|---|---|---|---|---|---|
| Q2 | gpu | `refactor-merged/Q2` (`a1eed26`) | `1234abc` | 1 | 27/27 | - | pass |
| Q4 | gpu | `refactor-merged/Q4` (`a1eed26`) | `1234abc` | 1 | 33/33 | victim restored at v1 == PS model | pass |

Below it: the exact `run.sh` and `compare.py` commands, every row whose largest difference is not 0 (with its
tolerance), and anything that was not run and why. A cell that could not be run is marked as such, never filled
in from another run.

## Licence of contributions

The repository is distributed under the Business Source License 1.1 (`LICENSE`), which converts to the Apache
License 2.0 four years after each version is published. By submitting a contribution you agree that the Licensor
named in `LICENSE` may distribute it under these terms, grant commercial licences to it and release it under the
Change License, and you confirm that you hold the rights needed to grant this (your employer or university may
have to agree). Code taken from another project goes under `third_party/` with its licence text and a line in
`third_party/README.md`; it keeps its own licence.

## Attribution

Every contributor's commits stay in the history.

| Case | Recipe |
|---|---|
| Branch with manageable conflicts (merge base close to `main`, same layout) | `git merge --no-ff <branch>`; conflicts resolved in the merge commit; the original commits untouched |
| Branch that diverged too far or has another layout | ancestry merge, then port: `git merge --no-ff -s ours <branch>` records every original commit without taking its tree; the logic is then ported in small commits whose messages name the source commits and carry `Co-authored-by: Name <email>` trailers taken from `git log --format='%an <%ae>' <source-commit>` |
| Branch that is the base of the work | continue on top of it, so its history is inherited |
| A few commits of interest | `git cherry-pick -x <commit>` |
| Branch with large or generated blobs | the hygiene scan fails: rewrite a copy with `git filter-repo` into `clean/<branch>`, ancestry-merge the copy, tag the raw tip `archive/<branch>-raw` |

Commit messages and trailers name human authors only. Junk in a branch tree (pip freezes, backup protos, per-worker
copies of launch scripts, scratch tests) is dropped in the port commit, never by rewriting the branch.
`.mailmap` folds the names one person committed under into one, so `git shortlog -sne` counts each contributor
once.
