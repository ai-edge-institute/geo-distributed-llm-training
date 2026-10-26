# Architecture

This document describes how the backbone is put together: the components and how one training round flows
through them, the gRPC protocol, then each module in detail. Usage is in `docs/usage.md`, finetuning in
`docs/finetuning.md`, the test harness in `docs/validation.md`, the mapping to the position paper
("Democratizing LLM Training with the Edge") in `docs/paper-mapping.md`. The overview sections are seeded from the
branch study written before the 2026 consolidation and corrected to the merged code.

## Overview

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/topology-dark.svg">
  <img alt="Two sites, each a client, send pseudo-gradients to a parameter server over gRPC and load the global model it sends back; a second parameter server and InfluxDB with Grafana are optional." src="../images/topology-light.svg">
</picture>

Inside a client and a parameter server:

```
 site A (one node)                                   site B (one node)
 +--------------------------------------+            +-----------------------+
 | client: python -m client.main        |            | client (rank 1)       |
 |   or torchrun ... -m client.main     |            |  ...                  |
 |  main.py      generic loop           |            +-----------+-----------+
 |  task         PretrainTask |         |                        |
 |               FinetuneTask           |                        |
 |  sync_manager when / how to sync     |                        |
 |  parameter_client  gRPC stub         |                        |
 +------------------+-------------------+                        |
                    | gRPC, 64 KiB chunks (pseudo-gradients up, global model down)
                    v                                            v
 +---------------------------------------------------------------------------+
 | parameter server: python -m server.parameter_server                       |
 |   one ParameterServer servicer, --task_type picks its round strategy:      |
 |   pretrain: PretrainRounds (phases, averaging, SGD lr 1, multi-PS)         |
 |   finetune: FinetuneRounds (named deltas, RAVAN states, sync / async)      |
 +-------------------------------------+-------------------------------------+
                                       | --num_ps >= 2 (pretraining only):
                                       | gloo all-reduce every --ps_sync_interval rounds
                                       v
                       other parameter servers (server/multi_ps.py)
```

- A **client** is one site (the paper's client). The code also calls it a worker: `--rpc_worker_rank` is its index
  among the `--rpc_num_workers` clients of its parameter server. It trains on one GPU (plain
  `python -m client.main`), on several GPUs of one node (`torchrun`, FSDP: one process per **FSDP rank**; FSDP
  rank 0, `master_process` in the code, talks to the parameter server), or on the CPU (`device: cpu`).
- A **task** holds everything that depends on what is trained: data loaders, model, loss, evaluation and the
  synchronised payload. `PretrainTask` (the paper's Paradigm 1, federated pretraining) sends full
  pseudo-gradients; `FinetuneTask` (Paradigm 2, federated fine-tuning) sends named adapter deltas (LoRA, hybrid
  LoRA) or RAVAN products. A pseudo-gradient is `global - local`, the paper's delta with the opposite sign.
- The **parameter server** owns the global model. After every round it averages the clients' payloads and
  sends the new model back. It keeps the latest model so that a restarted client can rejoin.
- With several parameter servers (pretraining), each serves its own clients and the servers all-reduce their
  models over a gloo process group.

### Level 1 and Level 2

The paper splits the system into unified building blocks (Level 1) and two application paradigms (Level 2).
The same split in the code (sections, Algorithm 1 and protocol steps: `docs/paper-mapping.md`):

| Paper | Code |
|---|---|
| Level 1: parameter servers | `server/parameter_server.py` (both task types), `server/multi_ps.py` (`--num_ps`, `--ps_rank`, `--ps_sync_interval`) |
| Level 1: communication (gRPC protocol) | `shared/grpc_parameter_server/` (`.proto`, stubs), `client/parameter_client.py`, `shared/config.py` |
| Level 1: synchronisation | `client/sync_manager.py`; local steps H = client `--sync_steps` (`--sync_mode sync`), wall-clock interval T = PS `--sync_seconds` (`--sync_mode async`, `CheckSyncStatus`) |
| Level 1: compression | `shared/compression/` (`--payload_compression`, `--quantization_mode`); `--use_low_precision` |
| Level 1: fault tolerance | `--restore_from_failure` -> `GetLatestModelState`; client `--ps_reconnect` (PS restart); PS `--ack_timeout` (a silent client is dropped); client checkpoints (`--save_on_sync`, `eval_interval`) |
| Level 2: Paradigm 1, federated pretraining | `task_type: pretrain` -> `client/tasks/pretrain_task.py` |
| Level 2: Paradigm 2, federated fine-tuning | `task_type: finetune` -> `client/tasks/finetune/` (`adaptation: lora` = FedIT, `hybrid_lora`, `ravan`) + the PS with `--task_type finetune` (`FinetuneRounds` in `server/parameter_server.py`) |

`BaseTask` (`client/tasks/base_task.py`) is the interface between the two levels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/paradigms-dark.svg">
  <img alt="Pretraining sends the pseudo-gradient of every parameter and gets the whole model back; fine-tuning sends the pseudo-gradients of the adapters and gets their global values back; both share the training loop, the protocol, recovery, checkpoints and telemetry." src="../images/paradigms-light.svg">
</picture>

### One round

```mermaid
sequenceDiagram
    participant C0 as Client 0 (bootstrap)
    participant PS as Parameter server
    participant C1 as Client 1
    C0->>PS: join (rank, task type, adaptation, compression)
    C1->>PS: join
    C0->>PS: initial model
    PS->>C1: initial model
    loop every round
        Note over C0,C1: local training for H big steps or T seconds
        C0->>PS: pseudo-gradient (global - local, version v)
        C1->>PS: pseudo-gradient (global - local, version v)
        Note over PS: mean, SGD at learning rate 1, version v+1
        PS->>C0: global model v+1
        PS->>C1: global model v+1
        C0->>PS: acknowledgement
        C1->>PS: acknowledgement
    end
```

1. **Join and initial model.** Every client joins first (`NegotiateInitialUpload`, before it loads its data and its
   model): the PS checks the rank, the task type, the adaptation and the payload compression and hands out a
   session (see "gRPC protocol"). The bootstrap client (worker 0 of PS rank 0, the paper's master client) then
   sends its freshly initialised model as a state dict (`ReceiveInitialModel`); PS rank 0 broadcasts it to the
   other parameter servers; every other client downloads it (`SendInitialModel`, `NotifyInitialModelReceived`) and
   loads it into the model it built from its own YAML. A client started with `--restore_from_failure` downloads
   the server's latest model instead (`GetLatestModelState`).
2. **Local training.** The loop in `client/main.py` runs micro-steps with gradient accumulation up to
   `equivalent_batch_size`; one optimizer step is a "big step". `global_sync_model` (a CPU copy of the last
   global model, master process only) stays untouched.
3. **Sync decision** (`SyncManager.should_sync`): `--sync_mode sync` after `--sync_steps` big steps (all FSDP
   ranks agree with an all-reduce MIN); `--sync_mode async` when the parameter server answers `CheckSyncStatus`
   with yes (time-based, `--sync_seconds` on the server). Both options were called `--sync_interval`, which still
   works on both sides.
4. **Upload.** The task builds the payload (`sync_payload`): for pretraining `global_sync_model - local` per
   parameter (the pseudo-gradient, the paper's delta with the opposite sign). It is serialised with `torch.save` (or the compression codec) and streamed (`ReceiveGradients`)
   with the number of big steps and the model version it is based on.
5. **Aggregation.** When all workers of the round have sent (or, with `--round_timeout`, when the round's timer
   expires), the server divides the summed pseudo-gradients by the number of contributors and applies them with
   SGD at learning rate 1: the new global model is the mean of the local models (FedAvg). A gradient based on an
   outdated model version is discarded (`Round r: discarded stale update ...`). Every `--ps_sync_interval` rounds
   the parameter servers all-reduce (average) their models.
6. **Download.** Each client fetches the new model (`SendUpdatedParameters`, `NotifyParametersReceived`), the task
   loads it into the model and `global_sync_model` (`apply_sync`), the model version advances, and with
   `--save_on_sync` a sync checkpoint is written.

### Parameter-server phases (pretraining)

```
INIT_RECEIVING --(initial model from worker 0, or from PS rank 0)--> INIT_SENDING
INIT_SENDING   --(every worker acknowledged the initial model)-----> RECEIVING
RECEIVING      --(all workers of the round sent)--> ALLREDUCE_SYNC (multi-PS round) --> SENDING
                                                 \--------------------------------> SENDING
SENDING        --(every worker acknowledged the new model)---------> RECEIVING
GetLatestModelState (restore) is served in any phase from latest_model_state.
```

A round's **participants** are the ranks that uploaded in it (`round_uploads`, rank -> session): fresh uploads
(based on the current model version, summed into `accumulated_grads` and counted in `total_aggregated_worker_num`)
and stale ones (an older version, discarded but counted). RECEIVING ends when every rank that has not been dropped
has uploaded (`--rpc_num_workers` of them while nobody was dropped); SENDING ends when every participant has
acknowledged (`NotifyParametersReceived`). An upload that arrives in SENDING waits for the next RECEIVING, so it
joins the next round; a client is in at most one round at a time (it uploads, waits in `SendUpdatedParameters` for
SENDING, acknowledges, then trains again), and a second upload of one session in a round is refused. The round
summary (`All gradients received and applied. Total big steps: n`) counts the big steps of the applied uploads;
a discarded stale upload's big steps are named in its own line.

**Acknowledgement timeout** (`--ack_timeout SEC`, default 600, 0 = off): INIT_SENDING and SENDING wait for
acknowledgements; when one has not arrived `--ack_timeout` seconds after the phase began, the PS drops the
silent client (`Round r: worker k (session ...) did not acknowledge ... within 600 s; dropped`; telemetry
`dropped_workers`), ends the phase with the acknowledgements it has, and expects uploads from the remaining ranks
only. A client that died between its upload and its acknowledgement therefore no longer wedges the PS. A dropped
client's requests are refused; it comes back with `--restore_from_failure` (or `--ps_reconnect`), which makes the
rank expected again. The finetuning PS applies the same timeout to the acknowledgement of every update it sent.
While the PS waits for clients (an INIT phase, a round with some uploads, the acknowledgements) and nothing has
moved for 60 s, it logs every minute which ranks it heard from and which it waits for.

**Round timeout** (`--round_timeout SEC`, issue #40; default 0 = off): the first upload of a round arms a timer
(`_arm_round_timer`). When it expires and the round is still in RECEIVING, the PS aggregates the fresh uploads
it has (`Round r: aggregated k/n workers after timeout`), advances the version and switches to SENDING; only the
k' participants (fresh plus stale) are waited for in SENDING. A straggler that uploads later has an older
version: its update is discarded, it joins the round in progress and receives that round's parameters, so it
never wedges the phase machine. A round of stale uploads only ends at the timer and serves the current
parameters without a model update. Completing a round cancels its timer and bumps `_round_token`, so a timer
that fires late is a no-op. Not available with several parameter servers (their all-reduce assumes equal round
counts). The timer, its token and the stale check are one implementation for both task types
(`ParameterServer._arm_round_timer`, `_complete_round`, `_is_stale`); the finetuning PS (`--task_type finetune
--sync_mode sync`) has no phases: it drops stale named gradients and RAVAN states (their senders fetch the
current state), and the timer aggregates the pending uploads at expiry.

## gRPC protocol (`shared/grpc_parameter_server/parameter_server.proto`)

| RPC | Direction | Purpose | Paper (protocol step) |
|---|---|---|---|
| `NegotiateInitialUpload` | client -> PS | the join: checks the client, hands out its session and says what it does next (upload the initial model: the bootstrap client, worker 0 of PS rank 0; download it; or download the latest model) | 1, model initialization |
| `ReceiveInitialModel` | client -> PS, stream | initial model upload | 2, initial parameter upload |
| `SendInitialModel` / `NotifyInitialModelReceived` | PS -> client, stream / ack | initial model download | 3, initial parameter distribution |
| `CheckSyncStatus` | client -> PS | time-based sync decision (`--sync_mode async`, PS `--sync_seconds`) | wall-clock interval T |
| `ReceiveGradients` | client -> PS, stream | pseudo-gradients (pretraining; named deltas for LoRA / hybrid LoRA) | 4, PushDelta |
| `SendUpdatedParameters` / `NotifyParametersReceived` | PS -> client, stream / ack | new global model | 4, StreamModel |
| `GetLatestModelState` / `NotifyModelStateReceived` | PS -> client, stream / ack | restore after a failure | 6, latest parameter retrieval |
| `ReceiveRavanState` / `SendRavanUpdate` | client -> PS / PS -> client, streams | RAVAN products (finetuning only; the pretraining PS answers `UNIMPLEMENTED`) | 4, for RAVAN |

The `.proto` file carries the same mapping as comments on every RPC.

Payloads are `torch.save` dicts of tensors and plain values (or `np.savez` archives with `--payload_compression`)
streamed in chunks of `GRPC_CHUNK_SIZE` = 64 KiB (`shared/config.py`), and both sides load them with
`torch.load(..., weights_only=True)`: no pickled object crosses the network. The initial model is the bootstrap
client's state dict with the parameter names in `parameters()` order, the tied tensors (`{alias: canonical}`,
e.g. GPT-2's `lm_head.weight` = `transformer.wte.weight`), its model arguments and the version
(`shared/model_payload.py`); the PS applies the pretraining pseudo-gradients by name in that order and keeps tied
tensors shared, the other clients load the state into the model they built, and PS rank 0 forwards the same bytes
to the other parameter servers. `--use_low_precision` casts payloads to bf16. The stubs are generated by
`compile_grpc.sh` with grpcio-tools 1.66.0; the CI checks that they match the `.proto`.

**Protocol version 2: sessions.** A client joins once (`NegotiateInitialUpload` with its rank, protocol version,
join kind `initial` | `restore` | `reconnect`, task type, adaptation, payload compression, quantisation mode). The
PS refuses, by name and before any payload moves: a rank outside `[0, --rpc_num_workers)` (INVALID_ARGUMENT); a
task type, adaptation (when the PS was given `--adaptation`) or payload compression that differs from its own; a
second `initial` join of a rank whose session is live (a duplicate `--rpc_worker_rank`); a `restore` join when it has
no model; an `initial` join once it is past the initial model exchange (relaunch with `--restore_from_failure`). It
answers with the session token, the action and its model version. A `restore` or `reconnect` join replaces the
rank's earlier session. Every later request carries the rank and the token (`ClientRequest`, or the first
message of an upload stream); the PS refuses (FAILED_PRECONDITION, with the trailing metadata `gdlt-refusal:
<reason>`) a request without a session (a protocol-version-1 client), with a session of an earlier PS process
(`restarted`), of a replaced or a dropped session, and a second upload of one session in a round. A token
identifies a join, not a person: it is neither a secret nor an authentication.

**Network boundary.** The protocol has no TLS and no authentication (`grpc.insecure_channel` /
`add_insecure_port`): anyone who reaches the PS port can join as a free rank, upload updates and read the model.
Run the parameter servers and the clients on trusted networks only (a VPN or a private network between the
sites). The payload format closes code execution through the payloads (no pickle); it does not make the port
safe to expose. The PS binds its port with `grpc.so_reuseport` off, so a second PS on a busy port fails at start.

**Deadlines and failures** (`client/parameter_client.py`). `connect()` waits at most 60 s for the PS and fails with
the address before the client loads its data and its model. The join and the acknowledgements have a 60 s
deadline; the payload calls (uploads, downloads, and `CheckSyncStatus`, which the pretraining PS answers only in
RECEIVING) have `--rpc_timeout` (default 1800 s: a sync-mode download waits for the round). A call running for
more than 30 s is logged every minute with the RPC and the address. No call is retried. A failed call ends the
client with one line (`parameter server <addr>:<port> unreachable during <rpc>: <status>`, or the PS's refusal),
promptly: `client/main.py` exits with `os._exit` after flushing its logs (before, a failed GPU client lingered
about 80 s: torch's DataLoader joins each persistent, pinned-memory worker at exit with a 5 s timeout).

**Parameter-server restart** (client `--ps_reconnect SEC`, default 0 = exit; one process per client, not with
RAVAN). When the PS becomes unreachable, was restarted (the session belongs to an earlier process) or dropped the
client, the client abandons the round, waits up to `--ps_reconnect` seconds for a PS on the same address and joins
again (`reconnect`). If that PS has a model (the same process, or a restarted one that another client already
re-bootstrapped) the client adopts it and its version, as `--restore_from_failure` does. If it has none (a fresh
process), worker 0 uploads its last global model (`global_sync_model`) with its version as the initial model and
the other workers download it, so the version numbering continues. Every client resets its local model and
`global_sync_model` to that model and logs how many local big steps it discarded; the abandoned round does not
count towards `--max_sync_rounds`. Restored: the global model and its version. Lost: the local training since
the last sync, the PS's round in progress (its pending uploads) and its counters; the optimizer state stays on
the clients. Use it for a PS that is restarted on the same address (a crash, a host reboot); without it, a PS
failure ends every client and the run is restarted by hand (`--restore_from_failure` needs a PS that still has
the model). Multi-PS groups cannot replace a member (the gloo group is fixed at start).

## Repository layout

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/repository-dark.svg">
  <img alt="client/ and server/ both import shared/; scripts/ holds the launchers and the harness; blue outlines mark the extension points." src="../images/repository-light.svg">
</picture>

```
client/
  main.py                 entry point and generic loop (see "Client entry and tasks")
  sync_manager.py         SyncManager: sync decision and round trip
  parameter_client.py     ParameterClient: gRPC calls, chunking, byte counters, PayloadCodec
  train.py                deprecated shim -> client.main
  tasks/
    base_task.py          BaseTask, SyncPayload (Gradients, State)
    pretrain_task.py      PretrainTask
    finetune/             FinetuneTask: task.py, adapters.py, data.py, evaluation.py
  model/                  gpt2.py (nanoGPT: GPT, Block, CausalSelfAttention, MLP), llama.py (LlamaForCausalLM wrapper)
  utils/
    config.py             TrainingConfig, ModelConfig, AdaptationConfig, enums, is_llama, HF_MODEL_IDS, run paths
    training_utils.py     initialize_model (the model factory of both tasks), make_checkpoint, load_model_state,
                          configure_optimizers, get_lr, seed_term, configure_determinism, setup_distributed_training
    evaluation.py         model_loss (GPT-2 / LLaMA / QA loss dispatch), estimate_loss (validation loss), QA metrics
    data.py               dataset and DataLoader builders (the split rules come from the tasks)
    IterableTextDataset.py  memory-mapped token stream split by shard and dataloader worker
    data_shard.py         data_shard: none | client (global shard index of a process)
    fsdp_utils.py         bf16 support check, mixed-precision policies, FSDP policy, full-state gather, broadcast
                          of a full state from rank 0
    telemetry.py          TelemetryExporter, PS exporter, InfluxWriter (telemetry contract v2)
    ravan_integration.py  RAVAN layers and their application to a model
    utils.py              CheckpointManager, colour printing
  config/                 YAML configurations
  data/<dataset>/         prepare.py per dataset
  sample.py               sampling from a checkpoint; dispatches on its saved TrainingConfig
server/
  parameter_server.py     ParameterServer servicer of both task types, PretrainRounds / FinetuneRounds, CLI
  multi_ps.py             multi-PS functions (gloo), pretraining only
shared/
  config.py               GRPC_CHUNK_SIZE
  compression/            PayloadCodec, quantisation, Huffman coding
  grpc_parameter_server/  .proto and generated stubs
scripts/
  pretrain/ (sites/), ps/, finetune/ (sites/, tools/), sample/   launchers
  dev/equiv/              equivalence harness; dev/smoke_pretrain.sh (tmux demo, via the Makefile), dev/compression_selftest.py
  ci/                     the CI checks: check_scripts.sh, repo_hygiene.sh, proto_stubs.sh, q1c_cpu.sh
docs/                     usage.md, architecture.md, paper-mapping.md, finetuning.md, telemetry.md, validation.md,
                          colosseum.md, history.md
tests/golden/Q1c/         the golden of the CPU CI
images/                   figures of the README and of docs/ (light and dark SVG)
third_party/              licence texts of code that came from other projects
runs/<run_name>/          client outputs: logs/, ckpt/rank<N>/, artifacts/rank<N>/ (git-ignored)
runs_ps/<port>/           parameter-server log (git-ignored)
```

## Data, models, checkpoints

- **Data** (`IterableTextDataset`): `client/data/<dataset>/{train,val}.bin` are packed token ids, read with
  `np.memmap` (uint16 for GPT-2, uint32 for LLaMA). The training windows are split into contiguous shards by the
  YAML key `data_shard` (`client/utils/data_shard.py`), then by dataloader worker (8 workers); each worker shuffles
  its range with a seeded generator; samples are windows of `block_size + 1` tokens split into input and shifted
  target. Finetuning loaders are in `client/tasks/finetune/data.py`.
  - `data_shard: none` (default) keeps the two legacy splits: pretraining splits by the FSDP rank of one client only
    (torchrun `RANK` of `WORLD_SIZE`; a single-process client reads the whole file), so different clients read the
    same data and differ only by their shuffle seed; finetuning (text generation and QA) splits by RPC worker
    (`--rpc_worker_rank` of `--rpc_num_workers`) only, so the FSDP ranks of one client read the same data.
  - `data_shard: client`: both tasks give every process the global shard `rpc_worker_rank * world_size + rank` of
    `rpc_num_workers * world_size` (a single-process client is rank 0 of world 1), disjoint across clients and FSDP
    ranks. `--rpc_worker_rank` counts the clients of one parameter server, so with several parameter servers the
    clients of different PSs get the same shards.
  - Validation data is not affected by `data_shard` (pretraining: FSDP split; finetuning: RPC split).
  - Every process logs `data_shard=<mode> shard <g>/<n> (<k> windows|examples, ...)` at start-up.
- **Models**: `client/model/gpt2.py` (nanoGPT GPT-2; `init_from: hf` loads the GPT-2 weights);
  `client/model/llama.py` (Hugging Face `LlamaForCausalLM`; `llama_1b` = Llama-3.2-1B, `llama_8b` = Llama-3.1-8B;
  the model shifts the labels itself). Finetuning adds PEFT LoRA, RAVAN layers and the Hugging Face QA heads.
- **Checkpoints** (`CheckpointManager`, `client/utils/utils.py`): under `runs/<run_name>/ckpt/rank<N>/`, at the
  evaluations `best-<iter>-<epoch>-<val_loss>.pt` when the validation loss improves and, with
  `always_save_checkpoint`, `<iter>-<epoch>-<val_loss>.pt` otherwise (at most `max_checkpoints` of each), and with
  `--save_on_sync` `sync-model_version-<v>-iter-<i>-epoch-<e>.pt` (at most `max_sync_checkpoints`). Retention
  counts the files in the directory by name pattern, not what the process wrote: at start-up it logs the
  checkpoints of earlier runs, after every write it removes the oldest files of that kind (modification time, then
  iteration) beyond the limit, so a restarted or resumed run keeps the limit too. `ckpt.pt` is the latest regular
  (best or `<iter>-`) checkpoint: a hard link (or a copy) swapped in with `os.replace`, never counted or evicted.
  A checkpoint (format 2, `make_checkpoint` in `client/utils/training_utils.py`) holds the model state, the
  optimizer state (`optimizer_format`: `local` = `optimizer.state_dict()` of a single process; `fsdp_full` = under
  torchrun the full state gathered on rank 0 with `FSDP.optim_state_dict`, keyed by parameter name), the model
  arguments, `iter_num`, `resume_iter`, `sync`, the best validation loss, the config as a plain dict, `data` (the
  data stream: dataset, `data_shard`, client count, world size, rank 0's training shard) and, for hybrid LoRA,
  `hybrid_lora` (both optimizers, the phase, the big steps since the last sync). Every checkpoint is read with
  `torch.load(weights_only=True)` (`load_checkpoint`); a checkpoint of an older version, which pickled the
  `TrainingConfig`, still loads that way (only this code's configuration classes are allowed).
  A regular checkpoint is written at the top of iteration `iter_num` (after its evaluation, before its forward
  pass), a sync checkpoint after iteration `iter_num` was trained and synchronised; `resume_iter` is where a resumed
  run continues (`iter_num`, or `iter_num + 1` for a sync checkpoint). `init_from: resume` loads `ckpt.pt`
  (`initialize_model`, finetuning text generation after the adapters are set up); before the client joins the
  parameter server `check_resume` (`client/utils/startup.py`) refuses a checkpoint written with another dataset,
  `data_shard`, training shard or torchrun world size, and one whose optimizer form does not fit (a `local` state
  under torchrun, an older torchrun checkpoint that holds FSDP rank 0's shard only, a `fsdp_full` state without
  torchrun). `main.py` then continues with iteration `resume_iter` (a regular checkpoint written inside a
  gradient-accumulation cycle: with the cycle's first micro-step, so that its accumulated gradients are computed
  again): best validation loss, the optimizer state
  (`task.restore_optimizer`: under torchrun every rank takes its shard of the full state with
  `FSDP.optim_state_dict_to_load`; hybrid LoRA both optimizers and its phase), LR schedule, data position (the first
  `resume_iter` batches are skipped) and the step-based sync schedule follow; the evaluation of a regular
  checkpoint's iteration and the version-0 sync checkpoint are not repeated (`docs/usage.md`, "Run directories").

## Telemetry

Telemetry contract v2.1 ([`docs/telemetry.md`](telemetry.md)). `--enable_stats_upload` creates a
`TelemetryExporter` (`client/utils/telemetry.py`) in every
client process. It reads `GDLT_INFLUX_URL`, `GDLT_INFLUX_ORG`, `GDLT_INFLUX_TOKEN`, `GDLT_INFLUX_BUCKET` (fallback
`VIS_INFLUX_*`) and writes the measurement `backbone` with the tags `run`, `site`, `rank`, `role`, `task`,
`method`, `type` (plus `gpu` on `gpu_util`), through an asynchronous batched writer (retries, flushing `close()`).
The master process writes a step report on logged iterations, an eval report after each evaluation and a sync
report once per sync round, each with only the types its event measured (from `SyncManager`, with the timing phases
taken from `ParameterClient.last_timing`); the GPU-utilisation thread reports `gpu_util` once per second. The
parameter servers (`--enable_stats_upload --run_name`) report one point per type per round (`PSRoundStats`).
`VIS_LEGACY_MEASUREMENT=1` also writes the contract-v1 layout (measurement of the task, tag `client`).

## Client entry and tasks

Since T1.2 (issue #6) the client is split into an entry point with the generic loop, a sync manager and
a task. The start command is `python -m client.main` (`torchrun ... -m client.main` for FSDP);
`python -m client.train` still works: `client/train.py` is a deprecated shim that calls
`client.main.main()`. Command-line arguments, YAML keys, defaults, log lines and checkpoint names are
the same as before the split.

```
client/
  main.py              entry point and generic loop
  sync_manager.py      sync decision + parameter-server round trip
  tasks/
    base_task.py       BaseTask interface, SyncPayload / Gradients / State
    pretrain_task.py   PretrainTask (GPT-2 / LLaMA pretraining)
    finetune/          FinetuneTask (LoRA / RAVAN / hybrid LoRA finetuning), see "Finetuning task"
  train.py             deprecated shim -> client.main
```

### `client/main.py`

Owns everything that does not depend on what is trained:

- arguments (`ProgramArguments`, a pydantic-settings model: unprefixed environment variables such as
  `SEED` act as defaults), the YAML config and the run directories;
- the trainer logger, the GPU utilisation logger thread, the InfluxDB exporter (`--enable_stats_upload`);
- task dispatch (`create_task`) on the YAML key `task_type` (`TaskTypeEnum`, default `pretrain`, so
  existing YAMLs keep working): `pretrain` -> `PretrainTask`; `finetune` -> `FinetuneTask`;
- the InfluxDB exporter (`client/utils/telemetry.py`, contract v2, `docs/telemetry.md`) tags every point with the
  run, site, rank, role, task and method; the task's `measurement` is the v1 measurement it also writes with
  `VIS_LEGACY_MEASUREMENT=1`;
- the distributed set-up, the parameter-server connection and the join (master process, before the data and
  the model are loaded), the initial model exchange (upload by the bootstrap client, worker 0; download into the
  model built from the YAML otherwise; `--restore_from_failure`), and the prompt exit of a failing client
  (`run()`: one line for a parameter-server error, the traceback otherwise, then `os._exit`);
- `global_sync_model`, the CPU copy of the last global model (master process only, `None` on other
  ranks); it is passed to the sync manager and the task, never created by them;
- the generic loop: LR schedule, gradient accumulation (`model.no_sync()` while accumulating under FSDP),
  gradient clipping, optimizer step, eval cadence (`eval_interval`), regular and best checkpoints,
  `--save_on_sync` checkpoints (`sync-model_version-<v>-iter-<i>-epoch-<e>.pt`), `--max_sync_rounds`,
  step logging and telemetry, shutdown.

The order of the RNG-consuming calls is the one of the original `train.py`: `seed_everything`, determinism,
dataloaders (`task.build_dataloaders`), model (`task.build_model`), FSDP wrap, optimizer.

### `client/sync_manager.py`

`SyncManager` decides when to synchronise and runs one round trip:

- `on_big_step()` counts optimizer steps since the last sync;
- `should_sync()`: `--sync_mode async` asks the parameter server (`CheckSyncStatus`) on the master and
  broadcasts the answer to the FSDP ranks; `--sync_mode sync` compares the big-step count with
  `--sync_steps` (old name `--sync_interval`) and all-reduces the readiness with `MIN` across the FSDP ranks;
- `sync(model, global_sync_model, iter_num)`: `task.sync_payload` -> `send_gradients` -> `get_updated_parameters`
  -> `task.apply_sync`, with the round-trip time and byte counters for telemetry, the parameter print and
  the load time. A `Gradients` payload with `names` is sent with them (`send_gradients(..., names=...)`); a
  `State` payload goes through `send_ravan_state` / `get_ravan_update`. It keeps `model_version` (master
  only), which `main.py` uses for the sync checkpoint names. With `--ps_reconnect` a parameter-server failure
  makes it reconnect, join again and reset the model (`task.reset_to_global`); `sync()` then returns False
  and the round does not count.

### `client/tasks/`

`BaseTask` is the interface the loop calls; a task holds what depends on the model and the data:

| Method | Returns | Pretraining (`PretrainTask`) |
|---|---|---|
| `measurement` | telemetry measurement name | `"pretraining"` |
| `build_dataloaders(config, rank, world_size, seed)` | `(train, val)` | `IterableTextDataset` on `client/data/<dataset>/{train,val}.bin`, 8 workers |
| `build_model(config)` | `(model, checkpoint or None)` | `initialize_model` (scratch, resume, GPT-2 / LLaMA) |
| `fsdp_policy(config)` | `(sharding, mixed_precision, wrap_policy)` | `sharding_strategy`, bf16 when supported, wrap `CausalSelfAttention` / `MLP` |
| `trainable_params(model)` | parameters | all parameters |
| `forward_and_backward(model, batch, config, scale)` | loss | GPT-2 / LLaMA loss, divided by `scale` (accumulation steps under FSDP; `None` = no scaling on a single process) |
| `evaluate(model, val_loader, config)` | `{"val_loss": ...}` | `estimate_loss` over `eval_iters` batches |
| `sync_payload(model, global_sync_model)` | `SyncPayload` | `Gradients`: `global_sync_model` minus the current state, per parameter |
| `apply_sync(model, global_sync_model, update)` | - | load the full state from the parameter server into both models |
| `on_step(iter_num, sync_round)` | - | no-op hook |

`SyncPayload` has two kinds: `Gradients` (a `list` of tensors in `parameters()` order, or, with the optional
`names`, one tensor per named parameter) and `State` (a `dict` of name -> tensor, for partial states such as
the RAVAN products). They are plain `list` / `dict` subclasses, so they serialise like the containers they
replace.

Hooks with defaults (the default is the pretraining behaviour; a task overrides a hook only where its
loop differs, P3b):

| Hook | Default (pretraining) | Finetuning (`FinetuneTask`) |
|---|---|---|
| `seed_term(cli_seed, purpose, restore_from_failure)` | `seed_term(--seed)` (`--seed` > `GDLT_SEED` > time) for the model and the data seed | `0`; the data seed gets `seed_term(--seed)` with `--restore_from_failure` only |
| `on_determinism()` | no-op | math SDPA only (memory-efficient / flash backward are nondeterministic) |
| `on_initial_model(model)` | unchanged | moved to the device at once (initial model of workers > 0, restored state) |
| `place_model(model, device)` | `model.to(device)` (single process) | unchanged (worker 0 with ravan keeps the RAVAN parameters on the CPU until the first sync, as before) |
| `describe_model(model)` | `number of parameters: ..M` | PEFT `print_trainable_parameters` / RAVAN summary |
| `fsdp_kwargs(config)` | `{}` | `{"use_orig_params": True}` |
| `build_optimizer(model, config, device_type)` | `configure_optimizers` (AdamW) | the same; hybrid LoRA: two AdamW behind `HybridOptimizer` |
| `log_first_batch(batch, logger)` / `batch_to_device(...)` | print X / Y; move `(X, Y)` | no print; `(X, Y)` or a dict (QA) |
| `log_step_now(iter_num, config)` | `(iter_num + 1) % log_interval == 0` | `iter_num % log_interval == 0` when the YAML sets `log_interval`, else every 50 |
| `log_eval(results, epoch, iter_num, logger)` | none | `val f1` / `val em` (QA), the epoch summary line |
| `log_params_after_sync` | `True` (parameter sample after a sync) | `False` |
| `log_sync_summary` | `False` | `True`: `Synchronized with parameter server. Sent: ..MB, Received: ..MB, New version: v` |
| `checkpoint_last_sync_round` | `False` (`--max_sync_rounds` stops before the sync checkpoint of the last round and prints no stop line) | `True` (writes it, then prints `Reached max_sync_rounds`) |
| `on_step(iter_num, sync_round)` | no-op | hybrid LoRA phase switch |

`number of parameters` counts differently per model family: `GPT.get_num_params()` (`client/model/gpt2.py`,
nanoGPT) excludes the position embedding (`non_embedding=True`; the token embedding is tied to the output layer
and counted), `Llama.get_num_params()` (`client/model/llama.py`) counts every parameter. The printed numbers of
a GPT-2 and a LLaMA run are therefore not directly comparable; the line is kept as it is.

`checkpoint_last_sync_round` is `False` for pretraining on purpose: the goldens of the equivalence harness were
recorded with it. A pretraining run that ends at `--max_sync_rounds` therefore has no sync checkpoint of its last
round (its last one is that of the round before) and ends without a stop line.

Behaviour kept from the original `train.py` on purpose (candidates for later tasks, not changed here):
on a single process (no `torchrun`) the loss is not divided by the accumulation steps.

Changed in P2 (declared fix, from vis-main-compression 3f1eae7): on a single process the model was called with
the GPT-2 signature only, so LLaMA could not train without `torchrun`; the single-process path now dispatches on
the model type like the `torchrun` path (GPT-2 unchanged).

Changed in T1.4 (declared fixes of baseline defects):
- the exporter gets the step loss as a Python float on both paths (`float(lossf)`); before, a single-process
  client passed the loss tensor and the exporter dropped every `loss_train` point. The single-process step line
  still formats the tensor, so the CUDA allocator sees the same tensor lifetimes and the logged memory figures
  stay the same;
- `device: cpu` runs without a visible GPU: the CPU loaders are built like the CUDA ones (same worker count,
  so the same data order, and `eval_batch_size`) without pinned memory, `persistent_workers` only with
  workers; the CUDA memory statistics of the step line are zeros and the peak reset is skipped when no GPU
  is visible. With a card visible every log line is unchanged.

Adding a task: implement `BaseTask` in `client/tasks/` (a module or a package), return it from
`create_task` in `client/main.py`, override hooks only where the task's loop must differ.

## Finetuning task

`task_type: finetune` (issue #12, P3b), the paper's Paradigm 2 (federated fine-tuning). Usage and YAML keys:
`docs/finetuning.md`.

```
client/tasks/finetune/
  task.py         FinetuneTask, model initialisation (init_from), sync payloads
  adapters.py     PEFT LoRA, RAVAN (client/utils/ravan_integration.py), target modules (get_gpt2_target_modules
                  for GPT-2 question answering), set_requires_grad,
                  HybridOptimizer (the two hybrid-LoRA optimizers)
  data.py         text-generation (.bin) and SQuAD question-answering loaders
  evaluation.py   validation loss, QA exact match / F1, test-accuracy pass, epoch summary
server/
  parameter_server.py  FinetuneRounds: the finetuning steps of the one PS (--task_type finetune)
```

`FinetuneTask` is keyed by `adaptation.method` (`lora | ravan | hybrid_lora`) and `finetune_task`
(`text_generation | question_answering`); its measurement is `finetuning`. It carries the loop of the
finetuning lineage (refactor-phase2 before the merge with main) behind the hooks above; the equivalence
scenarios Q8 (LoRA QA), Q8b (LoRA text generation), Q9 (RAVAN), Q10 (hybrid LoRA) match the goldens of that
lineage bit for bit.

| | lora (the paper's FedIT) | hybrid_lora | ravan |
|---|---|---|---|
| model | PEFT `get_peft_model` (r 8, alpha 32, dropout 0.1 by default) | as lora | `RavanLayer` on the target modules (4 heads) |
| trainable | adapters (+ QA head) | LoRA phase: adapters (+ QA head); LLM phase: backbone | as set up by `apply_ravan_to_model` |
| `sync_payload` | `Gradients` with names: `global_sync_model - local` of every parameter with `requires_grad` | the same for the parameters of the current phase | `State`: `s_i * R_i` per `lora_R_` parameter |
| PS | per name: mean of the deltas, SGD lr 1.0 (new global = mean of the local values) | as lora | mean of the products |
| `apply_sync` | load the sent parameters back into the model and `global_sync_model`; the rest stays local | as lora | load into R, scaling reset to 1 |

Default target modules: the nanoGPT GPT-2 (`client/model/gpt2.py`, text generation) `attn.c_attn`,
`attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`; Hugging Face GPT-2 for QA: auto-detected attention / MLP modules;
LLaMA: `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`. `init_from: hf` loads the Hugging Face
weights (GPT-2 or LLaMA, text generation or QA; GPT-2 text generation is the nanoGPT GPT-2 with the GPT-2
weights); `gpt2` and `pretrain` are accepted as older spellings of `hf`.

Hybrid LoRA: after every PS sync `hybrid_lora.lora_phase_iters` big steps (default 5) of the LoRA phase,
then the LLM phase until the next sync; the phase is chosen at the start of a big step (`on_step`).

Under FSDP (`torchrun`) the model is wrapped with `use_orig_params=True` (GPT-2 blocks / `GPT2Block` /
`LlamaDecoderLayer`), the payload is computed from the full state dict and loaded back with the
distributed-checkpoint broadcast (a copy of the partial dict: `set_model_state_dict` fills it with every key); the
RAVAN scalings are 1-element tensors (FSDP refuses scalar parameters). `hybrid_lora` under FSDP and RAVAN on
LLaMA under FSDP are refused at start-up, before the client joins the parameter server (`check_startup` in
`client/utils/startup.py`; docs/finetuning.md, "FSDP").

## Parameter server

```
server/
  parameter_server.py  gRPC servicer (ParameterServer) of both task types, the round strategies PretrainRounds and
                       FinetuneRounds, the CLI and serve()
  multi_ps.py          multi-PS all-reduce over a gloo process group (no servicer state), pretraining only
```

### One servicer, two round strategies

`python -m server.parameter_server --task_type pretrain|finetune` starts the one servicer `ParameterServer`. It
implements every RPC once: the logger and log format, data-size accounting, the telemetry hooks (`PSRoundStats`),
the model version (`model_version`, `latest_model_state`), the initial-model handshake, `GetLatestModelState`,
chunked streaming, the round timer and the stale-update discard, the CLI and `serve()`. The steps in which the
task types differ are the hooks of a round strategy held as `self.rounds`, one class per task type in the same
file; a reader finds the differences side by side in the two classes:

| Hook | `PretrainRounds` (`--task_type pretrain`) | `FinetuneRounds` (`--task_type finetune`) |
|---|---|---|
| `install_initial_model`, `initial_model_installed` | the state dict, the parameters in the bootstrap client's order + SGD optimizer; multi-PS broadcast from PS rank 0; INIT_SENDING (RECEIVING with one worker) | a copy of the uploaded state (tied tensors shared) is the global state |
| `initial_model_ready`, `initial_model_acknowledged` | the INIT_SENDING phase; the acknowledgement of every downloading rank, then RECEIVING | worker 0's upload is in (`--round_wait` limit); no-op |
| `decode_gradients` / `decode_ravan_state` | dense pseudo-gradients through `PayloadCodec` (compression) | named pseudo-gradients (`names` required) / RAVAN products |
| `check_upload`, `add_upload` | a second upload of one session in a round is refused; a stale upload stays in the round (not in the mean) | a stale upload (`--sync_mode sync`) is dropped; in `sync` mode a second upload of one session replaces its pending one |
| `aggregate` | mean of the fresh uploads, SGD lr 1.0; every `--ps_sync_interval` rounds the multi-PS all-reduce (`server/multi_ps.py`) | mean per named parameter subtracted from the global state / mean of the RAVAN products |
| `encode_result` | the whole model | the global values of the parameters the round's uploads named (LoRA: adapters and task head; hybrid LoRA: the current phase), not the whole state |
| `uploads_open`, `result_ready`, `parameters_acknowledged` | the phase machine (RECEIVING, SENDING, `Notify*` acknowledgements) | `sync`: an update request waits for its round's aggregation, at most `--round_wait` (default 600 s; its expiry is a warning that names the missing ranks); `async`: no waits |
| `awaited_acks`, `release`, `wait_status` | INIT_SENDING / SENDING acknowledgements (`--ack_timeout`) | the acknowledgement of every update sent (`--ack_timeout`) |
| `should_sync` (`CheckSyncStatus`) | in RECEIVING, after `--sync_seconds` | after `--sync_seconds` or when a round is full (sync timer thread) |
| `detailed_log` | every transfer with size and time, `Sent ...` lines | one line per upload and per aggregation; a `Server stats` line every minute |
| gRPC threads, chunk size | 2 x `--rpc_num_workers` + 8, 64 KiB | 2 x `--rpc_num_workers` + 8, 1 MiB |

Both strategies keep the log lines that `scripts/dev/equiv/trace.py` and `checks.py` parse; the finetuning PS
does not log transfers (`detailed_log = False`), as before the merge. `--sync_mode` and `--adaptation` (informational)
belong to finetuning; the multi-PS flags and `--payload_compression` to pretraining. The initial model comes
from worker 0 in both. `ReceiveRavanState` / `SendRavanUpdate` answer `UNIMPLEMENTED` with `--task_type pretrain`.

### `server/multi_ps.py`

Since T1.3 (issue #7) the four multi-PS operations are plain functions; `PretrainRounds` keeps thin
delegates with the old method names, the phase machine (`ALLREDUCE_SYNC` between `RECEIVING` and
`SENDING`), the counters and every log line.

| Function | Called by |
|---|---|
| `setup_pytorch_distributed(ps_rank, num_ps, master_addr, master_port, timeout_s)` | `PretrainRounds.__init__` when `--num_ps >= 2` (the group's timeout is `--ps_sync_timeout`) |
| `broadcast_initial_model(bytes)` / `receive_initial_model_from_ps0()` -> `bytes` | PS rank 0 after the initial upload / the listener thread of PS ranks >= 1, which loads the payload (`weights_only=True`); the bytes travel as a uint8 tensor (no pickle) |
| `perform_model_allreduce(params, num_ps, timeout_s)` | `PretrainRounds.aggregate` in the `ALLREDUCE_SYNC` phase, every `--ps_sync_interval` rounds (a monitored barrier bounded by `--ps_sync_timeout`) |
| `cleanup_distributed()` | server shutdown (`serve` -> `PretrainRounds.cleanup`) |

Keyword-only extras keep the servicer's log lines where they were: `perform_model_allreduce` takes
`after_barrier` / `after_allreduce` callbacks (the "Starting model parameter all-reduce" and "All-reduced
model parameters" lines), and `receive_initial_model_from_ps0(stats=d)` sets `d["bytes"]` to the payload
size for the received-data counter. PS rank 0 still broadcasts the initial model from `ReceiveInitialModel` (`PretrainRounds.initial_model_installed`).

Every wait between the parameter servers is bounded by `--ps_sync_timeout` (default 1800 s): a failed receive or
broadcast of the initial model, or an all-reduce whose barrier the other parameter servers do not reach in time,
is logged as an error and stops the PS process (exit 1) instead of leaving it in INIT_RECEIVING or in the barrier.
The barrier runs under the PS lock with that bound.

Multi-PS all-reduce is pretraining-only infrastructure: every PS averages full model parameters.
The server accepts `--task_type pretrain|finetune` (default `pretrain`); the multi-PS flags (`--num_ps`,
`--ps_rank`, `--ps_sync_interval`, `--ps_sync_timeout`, `--dist_master_addr`, `--dist_master_port`) are refused with any other
task type (exit 2, the message names the flags given). Finetuning tasks decide their own aggregation strategy.

## Payload compression (`shared/compression/`)

From the `CommOpt-multi-ps` branch (P2, issue #10). Off by default; with `off` the payloads are the
`torch.save` dicts of before and nothing in the package runs.

| Flag (client and PS; both sides must agree) | Values |
|---|---|
| `--payload_compression` | `off` (default), `quant` (min-max quantisation), `quant_huffman` (quantisation + Huffman coding) |
| `--quantization_mode` | `minmax_uint16` (default), `minmax_uint8` |

What is compressed: the per-round gradient upload (`ParameterClient.send_gradients` -> `ReceiveGradients`)
and the updated-parameter download (`SendUpdatedParameters` -> `ParameterClient.get_updated_parameters`).
The initial model, the restore path (`GetLatestModelState`) and the multi-PS all-reduce are not.

```
shared/compression/
  compression.py     PayloadCodec (encode/decode of gradients and of the model state), CompressionStats, skew_factor,
                     split_aliases / cast_state (tied tensors once)
  quantization.py    min-max uint8/uint16 of one flat float32 vector (all gradients, or the whole state)
  huffman_coding.py  Huffman tree/codes, vectorised encoder and segment decoder (numpy; no bitarray), tree
                     serialisation
```

- Quantisation uses one min/max over the whole payload: the dequantised error of every element is at most
  half a step, `(max - min) / (2^b - 1) / 2`. The arithmetic is the branch's, unchanged.
- Wire format `gdlt-payload-2` (issues #58, #60): an `np.savez` archive of numeric arrays only, read with
  `np.load(allow_pickle=False)`: `header` (UTF-8 JSON: modes, min / max, symbol count, tensor shapes; for a model
  state the names and the tied aliases; `big_steps` / `model_version` or `version`; the Huffman bit count and
  segment size) and `quantized_vector`, or with Huffman `encoded_payload`, the tree arrays `left` / `right` /
  `freq` / `symbol` and `sync` (the bit offset of every segment). The decoder checks the array set, the dtypes and
  that the shapes add up to the decoded symbols, and refuses anything else (`ValueError`); the branch's archive
  (pickled `tensor_shapes`, `allow_pickle=True`) is not read any more. The quantised values and the Huffman bytes
  are the branch's (checked by `scripts/dev/compression_selftest.py` against a reference implementation).
- Tied tensors are sent once: a model state is quantised over the tensors that own their storage, a tied alias
  (GPT-2's `lm_head.weight` = `transformer.wte.weight`) travels as a name and is decoded as the same tensor; the
  logged and telemetry ratio counts what is sent (GPT-2 124M, uint16: 248.8 MB instead of 326.0 MB, ratio 0.500
  of 497.5 MB). With `--use_low_precision` the PS converts every storage to bf16 once (`cast_state`), so
  `torch.save` keeps the embedding shared.
- Cost (issue #58): the gradients are concatenated once (the branch grew the vector tensor by tensor); the Huffman
  encoder packs the codes into 64-bit words and the decoder decodes the segments between the `sync` offsets in lock
  step with a 16-bit table (longer codes walk the tree), instead of a Python loop per bit; the PS encodes a round's
  parameters once per model version and serves the same bytes to every client (both task types).
- Hooks: `ParameterClient` owns a `PayloadCodec` (`_serialize_gradients`, `_load_parameters` /
  `_unpack_parameters`) and keeps the last `CompressionStats` (`last_send_stats`, `last_receive_stats`);
  `SyncManager.sync` logs one line per direction. The PS logs one line per decode and per send.
  The branch's stdout prints in the hot path are gone.
- `--use_low_precision` (bf16 payloads) cannot be combined with compression (the client and the PS refuse the
  combination at start).
- Telemetry (`--enable_stats_upload`, compression on): every sync report carries
  `comp_time_quant` (s), `comp_time_encode` (s, -1 without Huffman), `comp_payload_sz` (MB), `comp_overhead_pct`,
  `comp_ratio` (compressed / uncompressed) and `skew_factor` (-1 without Huffman) of the last gradient upload
  (from vis-main-compression; `TelemetryExporter.set_compression_stats`), and the PS writes `comp_ratio` per
  round (`docs/telemetry.md`). With compression off none is written.
- Site launchers of the 2025 two-PS compression experiment: `scripts/pretrain/sites/` (settings in `sites.env`).
- Changed from the branch: `--payload_compression` takes a mode instead of being a switch, and
  `--huffman_coding` is folded into `quant_huffman`; the decoded `big_steps` / versions are Python ints.

Validation: Q1-Q5 with the default are unchanged; scenario Q6 (Q2 with `quant`/`minmax_uint16`) is compared with
a golden recorded from `CommOpt-multi-ps` + seed overlay (`golden-commopt`), see `docs/validation.md`.
