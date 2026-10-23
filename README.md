# Geo-distributed LLM training (GDLT)

A backbone for training and finetuning language models across sites that are far apart: the system of the
position paper "Democratizing LLM Training with the Edge", with its two paradigms, federated pretraining
(Paradigm 1) and federated fine-tuning (Paradigm 2), on one set of building blocks. Every site runs a
**client**: a single GPU, or several GPUs of one node under FSDP. Clients train locally and, every few
optimizer steps (or every few minutes), exchange a pseudo-gradient (the paper's delta, with the opposite sign)
with a **parameter server** over gRPC. The parameter server averages what it receives and sends the new global
model back; with two or more parameter servers, the servers also average their models among themselves.
[`docs/paper-mapping.md`](docs/paper-mapping.md) maps the paper's sections, Algorithm 1 and protocol steps to
the code.

What the repository covers:

- Paradigm 1, federated pretraining (`task_type: pretrain`): GPT-2 (the nanoGPT implementation; 124M by
  default, size set in the YAML) and LLaMA (Llama-3.2-1B, Llama-3.1-8B) on OpenWebText or any token file;
  FedAvg-style configurations with several clients;
- Paradigm 2, federated fine-tuning (`task_type: finetune`), parameter-efficient: LoRA (the paper's FedIT),
  RAVAN and hybrid LoRA, for text generation and question answering (SQuAD), on GPT-2 or LLaMA
  ([`docs/finetuning.md`](docs/finetuning.md));
- several parameter servers that all-reduce their models over gloo (pretraining);
- optional compression of the per-round payloads (min-max quantisation, Huffman coding);
- fault recovery: a restarted client fetches the latest global model from its parameter server;
- telemetry to InfluxDB / Grafana;
- an equivalence harness that runs fixed scenarios against any git ref and compares them with recorded goldens
  ([`docs/validation.md`](docs/validation.md)), and a CPU-only CI.

## Terms

| Term | Meaning |
|---|---|
| client (site) | the training processes of one site: one `python -m client.main` process, or one `torchrun` group on one node. The code also calls it a worker: `--rpc_worker_rank` is its index among the `--rpc_num_workers` clients of its parameter server |
| FSDP rank | one process of a client under `torchrun`. FSDP rank 0 (`master_process` in the code) is the only one that talks to the parameter server |
| bootstrap client (worker 0) | the client with `--rpc_worker_rank 0` on PS rank 0, the paper's "master client": it uploads the initial model, every other client downloads it |
| parameter server (PS) | holds the global model, averages the clients' pseudo-gradients; with several, each has a PS rank (`--ps_rank`) |
| pseudo-gradient | `global - local` per synchronised parameter, the negative of the paper's delta; the PS applies the mean with SGD at learning rate 1, so the new global model is the mean of the local models |
| big step | one optimizer step after gradient accumulation; the paper's local step |
| sync round | one upload, aggregation and download |
| local steps H, interval T | the two synchronisation cadences: client `--sync_steps` (big steps, `--sync_mode sync`) and PS `--sync_seconds` (wall-clock seconds, `--sync_mode async`) |

The full table, with the paper's sections, Algorithm 1 and the protocol steps, is in
[`docs/paper-mapping.md`](docs/paper-mapping.md).

## Repository layout

```
client/
  main.py                entry point (python -m client.main): arguments, run directories, the generic training
                         loop (LR schedule, accumulation, clipping, eval, checkpoints), task dispatch
  sync_manager.py        when to synchronise, and one round trip with the parameter server
  parameter_client.py    gRPC client of the parameter server (chunked payloads, retries, byte counters)
  tasks/
    base_task.py         BaseTask: the interface the loop calls
    pretrain_task.py     PretrainTask: GPT-2 / LLaMA pretraining (task_type: pretrain, the default)
    finetune/            FinetuneTask: LoRA / RAVAN / hybrid LoRA (task_type: finetune)
  model/                 gpt2.py (nanoGPT GPT-2), llama.py (Hugging Face LLaMA)
  utils/                 config (TrainingConfig), model factory and training utilities, loss and evaluation,
                         data builders, IterableTextDataset, FSDP helpers,
                         InfluxDB exporter (telemetry.py), RAVAN layers, checkpoint manager
  config/                YAML configurations (shakespear_char.yaml = the baby GPT-2 used for tests)
  data/<dataset>/        prepare.py per dataset (shakespeare_char, openwebtext_gpt, openwebtext_llama, squad)
  sample.py              text generation / QA from any client checkpoint (python -m client.sample)
  train.py               deprecated shim for python -m client.train
server/
  parameter_server.py    gRPC parameter server (python -m server.parameter_server): aggregation, phases,
                         fault recovery, CLI
  multi_ps.py            all-reduce between parameter servers (gloo), pretraining only
  ravan_ps.py            parameter server of the finetuning task (--task_type finetune)
shared/
  grpc_parameter_server/ parameter_server.proto and its generated stubs (compile_grpc.sh regenerates them)
  compression/           payload codec: quantisation, Huffman coding
  config.py              gRPC chunk size
scripts/
  pretrain/, ps/         launchers of the pretraining runs and of the parameter server (sites/: multi-site runs)
  finetune/              finetuning launchers, the LoRA-vs-RAVAN comparison, the four-site demo
  sample/                generation from checkpoints
  dev/equiv/             equivalence harness (run.sh, compare.py, scenarios/)
  ci/                    repository hygiene scan and the CI steps
docs/                    architecture.md, finetuning.md, telemetry.md, validation.md, colosseum.md, paper-mapping.md
Makefile, sites.env.example   targets of the 2025 multi-site pretraining demo (make help)
runs/, runs_ps/          run outputs (git-ignored; see "Run directories")
```

[`docs/architecture.md`](docs/architecture.md) describes how the pieces fit together.

## Install

Python 3.10. The versions below are the ones every validation run used; newer versions are likely to work but
are not tested.

```bash
pip install torch==2.5.1          # a CUDA build for GPUs; the CPU build is enough for the baby model
pip install -r client/requirements.txt          # client (also enough for the parameter server)
```

| Package | Tested version |
|---|---|
| torch | 2.5.1 (CUDA 12.4) |
| grpcio / protobuf | 1.80.0 / 5.29.3 (stubs generated with grpcio-tools 1.66.0) |
| pydantic / pydantic-settings | 2.13.2 / 2.13.1 |
| transformers / peft | 4.44.2 / 0.12.0 |
| numpy | 2.2.6 |
| influxdb-client | 1.50.0 (telemetry only) |

The data preparation scripts also need `requests`, `tiktoken` and `datasets`.

## Quick start: the baby GPT-2 on one GPU

One parameter server and one client on one machine; the model is the 1-layer GPT-2 of
`client/config/shakespear_char.yaml` on tiny-shakespeare (characters). It runs in under a minute.

```bash
python client/data/shakespeare_char/prepare.py        # client/data/shakespeare_char/{train,val}.bin

# parameter server (CPU is enough), one client
CUDA_VISIBLE_DEVICES= python -m server.parameter_server --rpc_master_port 4242 --rpc_num_workers 1 --sync_seconds 60 &

# client: synchronise every 5 optimizer steps, stop after 3 rounds
CUDA_VISIBLE_DEVICES=0 python -m client.main --config client/config/shakespear_char.yaml \
    --rpc_master_addr localhost --rpc_master_port 4242 --rpc_num_workers 1 --rpc_worker_rank 0 \
    --sync_mode sync --sync_steps 5 --max_sync_rounds 3 --save_on_sync
```

The client writes `runs/shakespear_char/{logs,ckpt/rank0}`, the parameter server `runs_ps/4242/parameter_server.log`.
Stop the parameter server when the client has finished. For a second client, start the parameter server with
`--rpc_num_workers 2` and a second client with `--rpc_worker_rank 1`.

Without a GPU: copy the YAML, add `device: cpu`, and start the client with `CUDA_VISIBLE_DEVICES=` (this is what
the CI runs).

### Synchronisation

| Client flags | Behaviour |
|---|---|
| `--sync_mode sync --sync_steps N` | every client synchronises after N optimizer ("big") steps (the paper's local steps H); deterministic, used by every test |
| `--sync_mode async` (default) | the client asks the parameter server after every big step; the server answers yes once its `--sync_seconds` have passed (the paper's wall-clock interval T) |
| `--max_sync_rounds M` | stop after M rounds (`-1`, the default, runs until the epochs are done) |
| `--save_on_sync` | a checkpoint at every synchronisation (`sync-model_version-<v>-iter-<i>-epoch-<e>.pt`) |
| `--restore_from_failure` | start from the parameter server's latest global model instead of the initial-model exchange |

| Parameter-server flag | Behaviour |
|---|---|
| `--round_timeout SEC` (default 0 = off) | the paper's straggler timeout at the PS: a timer starts at the first upload of a round; when it expires the PS aggregates the uploads it has, advances the model version and sends the new parameters, so one slow client cannot stall the round. A late client's upload, based on an older version, is discarded (PS log `Round r: discarded stale update ...`, telemetry `stale_updates`) and the client continues from the parameters it gets back; clients need no flag. Pretraining with one PS (refused with `--num_ps` > 1); finetuning PS with `--sync_mode sync` only |

`--sync_steps` (client) and `--sync_seconds` (parameter server) were both called `--sync_interval`, which
counted big steps on the client and seconds on the server; the old name still works on both sides (the
equivalence harness uses it to drive older revisions).

One synchronisation: the client sends `global - local` for every parameter (the pseudo-gradient, i.e. the
paper's delta with the opposite sign), the server averages the pseudo-gradients of its clients and applies them
with SGD at learning rate 1 (so the new global model is the mean of the local models), and every client loads
the new global model. Without `--round_timeout` the server waits for all `--rpc_num_workers` clients of a round;
an update based on an older model version (for example from a client relaunched with `--restore_from_failure`)
is never averaged in.

## Pretraining

Paradigm 1 of the paper, federated pretraining: `task_type: pretrain` (the default), every parameter is
synchronised.

- **GPT-2 124M on OpenWebText**: prepare the tokens with `client/data/openwebtext_gpt/prepare.py` (about 18 GB,
  uint16), then `scripts/ps/run_ps.sh <workers> <sync_seconds> [port]` and `scripts/pretrain/run_openwebtext.sh
  <num_gpus> <ps_host>` (FSDP with `torchrun`, `client/config/openwebtext_gpt.yaml`).
- **LLaMA**: `client/data/openwebtext_llama/prepare.py` (uint32 tokens), `scripts/pretrain/run_llama_osu.sh
  [num_gpus] [ps_host]` / `run_llama_utaustin.sh` (`client/config/openwebtext_llama.yaml`, Llama-3.2-1B from
  scratch); the site settings come from `sites.env` (copy `sites.env.example`). `make help` lists the Makefile
  targets of the 2025 two-site demo.
- **FedAvg configurations**: three clients with `client/config/openwebtext_{0,1,2}_fedavg.yaml`,
  `scripts/pretrain/run_fedavg_{0,1,2}.sh` against `scripts/ps/run_ps_fedavg.sh`. These YAMLs read
  `dataset: openwebtext`, for which there is no prepare script: link `client/data/openwebtext` to the GPT-2 bins
  of `client/data/openwebtext_gpt` (`ln -s openwebtext_gpt client/data/openwebtext`).
- **Relaunch after a failure**: `scripts/pretrain/run_relaunch.sh <num_gpus> <ps_host>` (`--restore_from_failure`).

FSDP: `torchrun --standalone --nproc_per_node=<gpus> -m client.main ...`; every FSDP rank trains, FSDP rank 0
talks to the parameter server and broadcasts the result. The YAML key `sharding_strategy` picks the FSDP sharding; bf16 mixed
precision is used when the GPU supports it.

## Finetuning

Paradigm 2 of the paper, federated fine-tuning: `task_type: finetune` in the YAML selects the finetuning task;
the parameter server is started with `--task_type finetune`. Adapters: `adaptation: lora | ravan | hybrid_lora`
(`lora` is the paper's FedIT); tasks: `finetune_task: text_generation | question_answering`. The paper's
zeroth-order and FSL-SAGE methods are not on `main` ([`docs/paper-mapping.md`](docs/paper-mapping.md)).

```bash
python client/data/squad/prepare.py
CUDA_VISIBLE_DEVICES= python -m server.parameter_server --task_type finetune --adaptation lora \
    --rpc_master_port 4242 --rpc_num_workers 2 --sync_seconds 60 --sync_mode sync &
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python -m client.main --config client/config/question_answering.yaml \
      --rpc_master_addr localhost --rpc_master_port 4242 --rpc_num_workers 2 --rpc_worker_rank $r \
      --sync_mode sync --sync_steps 100 --save_on_sync &
done
```

Every YAML key, the synchronised payload of each adapter and the FSDP status are in
[`docs/finetuning.md`](docs/finetuning.md); the launchers are in `scripts/finetune/`.

## Several parameter servers

Clients are split between parameter servers; PS rank 0 receives the initial model from the bootstrap client
and passes it to the other servers; every `--ps_sync_interval` rounds the servers average their models with an
all-reduce over a gloo process group. Pretraining only: with `--task_type finetune` these flags
are refused.

```bash
# PS rank 0 and PS rank 1 (one client each)
python -m server.parameter_server --rpc_master_port 4242 --rpc_num_workers 1 --sync_seconds 60 \
    --num_ps 2 --ps_rank 0 --ps_sync_interval 1 --dist_master_addr <ps0-host> --dist_master_port 29500
python -m server.parameter_server --rpc_master_port 4243 --rpc_num_workers 1 --sync_seconds 60 \
    --num_ps 2 --ps_rank 1 --ps_sync_interval 1 --dist_master_addr <ps0-host> --dist_master_port 29500
```

`scripts/pretrain/sites/` holds the launchers of the 2025 two-server experiment (settings in `sites.env`).

## Payload compression

`--payload_compression off | quant | quant_huffman` and `--quantization_mode minmax_uint16 | minmax_uint8`, on the
clients and on the parameter server (both sides must agree; default `off`). The per-round gradient upload and
the parameter download are compressed; the initial model, the restore path and the PS-to-PS all-reduce are
not. Not with `--use_low_precision` (bf16 payloads) and not with the finetuning task. Details:
"Payload compression" in [`docs/architecture.md`](docs/architecture.md).

## Telemetry

`--enable_stats_upload` on the clients and on the parameter server sends metrics to InfluxDB (telemetry contract
v2.1, [`docs/telemetry.md`](docs/telemetry.md)); the connection comes from the environment: `GDLT_INFLUX_URL`,
`GDLT_INFLUX_ORG`, `GDLT_INFLUX_TOKEN`, `GDLT_INFLUX_BUCKET` (real runs: `gdlt_backbone`; the older `VIS_INFLUX_*`
names are still read as a fallback). Every point is in the measurement `backbone` with the tags `run` (the base
run name, without `--run_name_suffix`: clients and PS of one run share it; the launchers take it from
`GDLT_RUN_NAME`, which also switches on the PS upload), `site` (`GDLT_SITE`, default the hostname), `rank`,
`role` (`client` | `ps`), `task`, `method` and `type` (metric name); `gpu_util` points also carry `gpu` (the
local rank). Clients write a step report (progress, `loss_train`, learning rate, GPU memory), an eval report
(`loss_eval`; QA adds `eval_f1`, `eval_em`) and per sync round a sync report (round trip, the time split
`compute_time` / `up_time` / `wait_time` / `down_time`, the bytes moved, plus the compression and hybrid-LoRA
statistics when those are on); the parameter server reports `round`, `aggregated_workers`, `bytes_in`,
`bytes_out`, `allreduce_ms` (and `comp_ratio`, compressed / raw tensor bytes) per round. The Grafana dashboards
`backbone-demo` / `backbone-ops` of the visualisation repository read this contract; `docker-compose.yml` starts
a local InfluxDB 2 + Grafana. `VIS_LEGACY_MEASUREMENT=1` also writes the earlier layout (measurement
`pretraining` / `finetuning`, tag `client="Worker <rank>"`).

## Reproducible runs (`--seed`, `--deterministic`)

By default every client process seeds itself with `4096 * rpc_worker_rank + dist_rank + int(time.time())`,
so two runs never match. Two client flags make runs repeatable:

| Flag | Effect |
|---|---|
| `--seed N` | replaces the `int(time.time())` term of both seeds (model init / torch RNG and the data order) with `N`; the per-worker offsets stay, so workers still differ from each other |
| `--deterministic` | calls `torch.use_deterministic_algorithms(True, warn_only=True)` and sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` when it is unset (an explicit value is kept); ops without a deterministic kernel log a warning |

The environment variables `GDLT_SEED=N` and `GDLT_DETERMINISTIC=1` (used by the equivalence harness in
`scripts/dev/equiv/`, see `docs/validation.md`) have the same effect. When both are given, the command
line wins: `--seed` overrides `GDLT_SEED`; determinism is on if either asks for it. Note that the client
arguments are a pydantic-settings model, so, as for every other client argument, the environment variables
`SEED` and `DETERMINISTIC` are also read as defaults for these two flags.

## Run directories

Every client writes its output into one run directory:

```
{runs_root}/{run_name}/
├── logs/                     {model}-{local_rank}-{YYYYmmdd-HHMMSS}.log, {model}-gpu_utilization-...log
├── ckpt/rank{N}/             ckpt.pt, best-<iter>-<epoch>-<val_loss>.pt, <iter>-<epoch>-<val_loss>.pt,
│                             sync-model_version-<v>-iter-<i>-epoch-<e>.pt (with --save_on_sync)
└── artifacts/rank{N}/        created empty, reserved for future outputs
```

`N` is the client's `--rpc_worker_rank`. Three knobs choose the directory:

| Knob | Where | Default | Meaning |
|---|---|---|---|
| `run_name` | YAML (`run_name: openwebtext_llama`) or `--run_name` | the config file stem (`client/config/openwebtext_llama.yaml` -> `openwebtext_llama`) | the run directory name; `--run_name` overrides the YAML |
| `--run_name_suffix` | CLI | none | appended with `_` to the YAML `run_name` (or the stem): `--run_name_suffix smoketest` -> `openwebtext_llama_smoketest`; ignored when `--run_name` is given |
| `--runs_root` | CLI | `runs` | the parent directory: a bare name (relative to the current directory) or an absolute path (`/scratch/exps`) |

```bash
python -m client.main --config client/config/shakespear_char.yaml ...                        # runs/shakespear_char/
python -m client.main --config client/config/shakespear_char.yaml --run_name_suffix dbg ...  # runs/shakespear_char_dbg/
python -m client.main --config client/config/shakespear_char.yaml --runs_root /tmp/exps ...  # /tmp/exps/shakespear_char/
```

Checkpoints (written by the master process at the evaluations, every `eval_interval` iterations from
iteration `eval_interval - 1` on, skipping iteration 0):

| File | Written | Kept |
|---|---|---|
| `best-<iter>-<epoch>-<val_loss>.pt` | when the validation loss improves | the last `max_checkpoints` |
| `<iter>-<epoch>-<val_loss>.pt` | with `always_save_checkpoint: true`, when it does not improve | the last `max_checkpoints` |
| `ckpt.pt` | with each of the two above: the latest of them (a hard link to it, or a copy where the file system has no hard links, swapped in atomically) | always, one file |
| `sync-model_version-<v>-iter-<i>-epoch-<e>.pt` | with `--save_on_sync`: the initial model and after every synchronisation | the last `max_sync_checkpoints` |

Every checkpoint holds `model`, `optimizer`, `model_args`, `iter_num`, `best_val_loss` and `config`. A regular
checkpoint is written at the top of iteration `iter_num`, after its evaluation and before its forward pass.

Two runs with the same run name share the directory: log files carry the rank and a timestamp, and
`ckpt.pt` is shared on purpose so that `init_from: resume` finds `{runs_root}/{run_name}/ckpt/rank{N}/ckpt.pt`.
A resumed run therefore needs the same `run_name`, `--runs_root` and `--rpc_worker_rank` as the run it resumes.
It loads the model and optimizer state, logs `Resumed from <ckpt.pt>: iteration <k>, best_val_loss <v>` and
continues with iteration `k` (not evaluated again): the learning-rate schedule, the best validation loss, the
data stream (the first `k` batches are read and skipped, so the epoch follows) and, with `--sync_mode sync`, the
synchronisation schedule (big steps since the last synchronisation) carry on; it writes no sync checkpoint of
the initial model. Not restored: the random number generators, the parameter server state (start a fresh PS:
worker 0 uploads the resumed model as the initial model) and `--max_sync_rounds`, which counts the rounds of
the resumed process only. Question-answering finetuning refuses `resume`. Use `--run_name_suffix` for runs that
must not share a directory.

The YAML keys `log_dir` and `model.out_dir` were removed (issue #5): a YAML that still sets them is refused at
start-up (`removed config key(s) log_dir, model.out_dir ...`); delete both keys and set `run_name` instead
(`sed -i '/^log_dir:/d; /^ *out_dir:/d' my.yaml`). Checkpoint file names are unchanged.

The parameter server writes its log to `<log_folder>/<port>/parameter_server.log`; `--log_folder` defaults
to `runs_ps`.

## Configuration

A run is configured by one YAML file (`--config`, validated by `TrainingConfig` in `client/utils/config.py`)
plus command-line flags for everything that differs between sites (addresses, ranks, synchronisation, seeds,
run directories; `python -m client.main --help`). Frequently used YAML keys:

| Key | Meaning |
|---|---|
| `task_type` | `pretrain` (default; Paradigm 1, federated pretraining) or `finetune` (Paradigm 2, federated fine-tuning) |
| `dataset` | directory under `client/data/` with `train.bin` / `val.bin` |
| `data_shard` | `none` (default; legacy: pretraining splits the training data by FSDP rank only, finetuning by client only) or `client` (every process trains on its own shard `rpc_worker_rank * world_size + rank` of `rpc_num_workers * world_size`); validation data is not split by it ([`docs/architecture.md`](docs/architecture.md)) |
| `batch_size`, `equivalent_batch_size` | micro-batch per process; the gradient accumulation fills up to the equivalent batch |
| `learning_rate`, `min_lr`, `warmup_iters`, `lr_decay_iters`, `weight_decay`, `beta1`, `beta2`, `grad_clip` | optimizer and schedule (AdamW, cosine decay) |
| `eval_interval`, `eval_iters`, `log_interval` | evaluation and logging cadence (iterations) |
| `init_from` | `scratch` (default), `resume` (the run directory's `ckpt.pt`), `hf` (the Hugging Face weights of `model.name`: GPT-2 or LLaMA, both tasks; `gpt2` and `pretrain` are accepted as older spellings of `hf`). Pretraining crops a GPT-2 loaded with the weights to the YAML `block_size`, finetuning keeps its 1024 positions |
| `model.name`, `model.n_layer`, `model.n_head`, `model.n_embd`, `model.block_size`, `model.dropout` | model (`gpt2` default, `llama_1b`, `llama_8b`) |
| `device`, `sharding_strategy` | `cuda` (default) or `cpu`; FSDP sharding under `torchrun` |
| `max_checkpoints`, `max_sync_checkpoints` | how many regular / sync checkpoints are kept |

## Validation and CI

Every change to the training path is checked with the equivalence harness: a scenario (a fixed topology, YAML
and seed) is run at the change and compared with a golden run recorded before it, with a tolerance profile
(`cpu` bit-exact, `gpu`, `fsdp`, `fedavg`, `feature`). Quick scenarios (Q tier) run in minutes on a CPU or
one GPU; exit scenarios (E tier) run the real models on up to three GPUs. See
[`docs/validation.md`](docs/validation.md) for the scenarios, the golden store and the recorded phase gates, and
[`CONTRIBUTING.md`](CONTRIBUTING.md) for what a pull request has to show.

## Documentation

| File | Content |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | components, data and control flow, protocol, tasks, parameter servers, compression |
| [`docs/paper-mapping.md`](docs/paper-mapping.md) | the position paper's terms, sections, Algorithm 1 and protocol steps mapped to the code; what the paper describes and `main` does not implement |
| [`docs/finetuning.md`](docs/finetuning.md) | LoRA, RAVAN, hybrid LoRA: YAML keys, launch, FSDP status |
| [`docs/telemetry.md`](docs/telemetry.md) | telemetry contract v2: tags, metric types, units, cadence, PS metrics, legacy layout |
| [`docs/validation.md`](docs/validation.md) | equivalence harness, scenarios, tolerance profiles, goldens, phase-gate records |
| [`docs/colosseum.md`](docs/colosseum.md) | building containers and running on the Colosseum testbed |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | branches, validation protocol, attribution |

## History

The repository was consolidated in 2026 (issues #1, #2 and #9 to #16): the pretraining branch became the modular
`main`, the pretraining feature branches (`vis-main`, `CommOpt-multi-ps`, `vis-main-compression`) and the
finetuning branches (`vis-ravan`, `vis-hybrid-lora` and their predecessors) were merged with every original
commit kept in the history. Branches that were not merged are preserved as `archive/<branch>` tags; the
pre-consolidation `main` is the tag `pre-refactor-main`. The release tags of the 2025 experiments are
`pretraining_y2025_v1.0`, `ravan_y2025_v1.0`, `hybrid_lora_y2025_v1.0` and `compression_y2025_v1.0`.
