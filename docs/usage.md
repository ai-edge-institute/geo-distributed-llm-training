# Usage

The reference behind the [README](../README.md): installation and data, the launch commands of both paradigms, every
flag of the client and of the parameter server, run directories, checkpoints and resume, telemetry and the
launchers. How the pieces work inside is in [`architecture.md`](architecture.md).

## Install

Python 3.10. [`requirements.txt`](../requirements.txt) pins the versions every validation run used; newer versions
are likely to work but are not tested. Install torch first, in the build that fits the machine:

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124   # GPUs (CUDA 12.4)
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu     # or: CPU only (enough for the baby model)
pip install -r requirements.txt
```

| Package | Pinned version |
|---|---|
| torch | 2.5.1 (CUDA 12.4 build on GPUs) |
| grpcio / protobuf | 1.80.0 / 5.29.3 (the stubs are generated with grpcio-tools 1.66.0, also pinned) |
| pydantic / pydantic-settings | 2.13.2 / 2.13.1 |
| transformers / peft | 4.44.2 / 0.12.0 |
| numpy, PyYAML, tqdm | 2.2.6, 6.0.3, 4.67.3 |
| influxdb-client | 1.50.0 (telemetry only) |
| nvidia-ml-py3 | 7.352.0 (the GPU utilisation log) |
| datasets, tiktoken, requests | 3.6.0, 0.12.0, 2.33.1 (data preparation only) |

`client/requirements.txt`, `server/requirements.txt` and both Dockerfiles use this file; the CI installs its CPU
subset `scripts/ci/requirements-cpu.txt` with the same pins.

### Data

Every client reads `client/data/<dataset>/` (YAML `dataset`) relative to the repository root; each `prepare.py`
writes its files next to itself.

| Dataset | Prepare | Files | Used by |
|---|---|---|---|
| `shakespeare_char` | `python client/data/shakespeare_char/prepare.py` | `train.bin`, `val.bin` (uint16 character ids, 65 symbols), `meta.pkl` | the baby GPT-2 from scratch (quick start, tests, RAVAN smoke run) |
| `openwebtext_gpt` | `python client/data/openwebtext_gpt/prepare.py` | `train.bin`, `val.bin` (uint16 GPT-2 BPE ids, about 18 GB) | GPT-2 pretraining; GPT-2 text-generation finetuning |
| `openwebtext_llama` | `python client/data/openwebtext_llama/prepare.py` | `train.bin`, `val.bin` (uint32 LLaMA ids) | LLaMA pretraining and text generation |
| `squad` | `python client/data/squad/prepare.py` | `train_gpt2.bin`, `val_gpt2.bin` (tensors, about 190 MB) | GPT-2 question answering |

The FedAvg YAMLs read `dataset: openwebtext`: link it to the GPT-2 bins
(`ln -s openwebtext_gpt client/data/openwebtext`). Token ids must come from the tokenizer of the model's weights:
the character ids fit only a model trained from scratch ([`finetuning.md`](finetuning.md), "YAML keys").

## Pretraining

Paradigm 1, federated pretraining: `task_type: pretrain` (the default); every parameter is synchronised.

- **GPT-2 124M on OpenWebText**: `scripts/ps/run_ps.sh <clients> <sync_seconds> [port]` on the parameter-server
  host, then at each site `scripts/pretrain/run_openwebtext.sh [ps_host] [cards] [client options]` (FSDP under
  `torchrun`, one process per card, `client/config/openwebtext_gpt.yaml`); a second client adds
  `--rpc_num_workers 2 --rpc_worker_rank 1`.
- **LLaMA**: `scripts/pretrain/run_llama_osu.sh [num_gpus] [ps_host]` / `run_llama_utaustin.sh`
  (`client/config/openwebtext_llama.yaml`, Llama-3.2-1B from scratch); the site settings come from `sites.env` (copy
  `sites.env.example`). `make help` lists the Makefile targets of the 2025 two-site demo.
- **FedAvg configuration**: three clients with `client/config/openwebtext_{0,1,2}_fedavg.yaml`,
  `scripts/pretrain/run_fedavg_{0,1,2}.sh [cards] [ps_host]` against `scripts/ps/run_ps_fedavg.sh`.
- **Relaunch after a failure**: `scripts/pretrain/run_relaunch.sh [ps_host] [cards]` (the same launcher with
  `--restore_from_failure`).

FSDP: `torchrun --standalone --nproc_per_node=<gpus> -m client.main ...`; every FSDP rank trains, FSDP rank 0 talks
to the parameter server and broadcasts the result. The YAML key `sharding_strategy` picks the FSDP sharding; bf16
mixed precision is used when the GPU supports it.

## Finetuning

Paradigm 2, federated fine-tuning: `task_type: finetune` in the YAML, the parameter server with
`--task_type finetune`; `adaptation: lora | ravan | hybrid_lora`,
`finetune_task: text_generation | question_answering`. The commands, every finetuning key, the synchronised payload
of each adapter and the FSDP status are in [`finetuning.md`](finetuning.md); the launchers are in
`scripts/finetune/` (below).

## Synchronisation

One round: every client sends `global - local` for every synchronised parameter (the pseudo-gradient, the paper's
delta with the opposite sign); the parameter server averages the pseudo-gradients of its clients and applies them
with SGD at learning rate 1, so the new global model is the mean of the local models; every client loads it. Without
`--round_timeout` the server waits for all `--rpc_num_workers` clients of a round; an update based on an older model
version is never averaged in.

| Client flag | Behaviour |
|---|---|
| `--sync_mode sync --sync_steps N` | every client synchronises after N optimizer ("big") steps (the paper's local steps H); deterministic, used by every test |
| `--sync_mode async` (default) | the client asks the parameter server after every big step; the server answers yes once its `--sync_seconds` have passed (the paper's wall-clock interval T) |
| `--max_sync_rounds M` | stop after M rounds (`-1`, the default, runs until the epochs are done) |
| `--save_on_sync` | a checkpoint at every synchronisation (`sync-model_version-<v>-iter-<i>-epoch-<e>.pt`) |
| `--restore_from_failure` | join a running parameter server again and start from its latest global model instead of the initial-model exchange |
| `--rpc_timeout SEC` (default 1800) | deadline of the payload calls; the join and the acknowledgements have 60 s, the connection check 60 s |
| `--ps_reconnect SEC` (default 0 = exit) | wait up to SEC seconds for a parameter server restarted on the same address and join it again |

| Parameter-server flag | Behaviour |
|---|---|
| `--sync_seconds SEC` (default 60) | the wall-clock interval of `--sync_mode async` clients |
| `--round_timeout SEC` (default 0 = off) | the paper's straggler timeout: a timer starts at the first upload of a round; at expiry the PS aggregates the uploads it has, advances the model version and sends the new parameters. A late upload, based on an older version, is discarded (PS log `Round r: discarded stale update ...`, telemetry `stale_updates`) and its client continues from the parameters it gets back. Pretraining with one PS (refused with `--num_ps` > 1); finetuning PS with `--sync_mode sync` only |
| `--ack_timeout SEC` (default 600, 0 = off) | a client that does not acknowledge the initial model or a round's parameters in time is dropped (`... did not acknowledge ... within N s; dropped`, telemetry `dropped_workers`); the round goes on and later rounds expect the remaining clients |
| `--round_wait SEC` (default 600) | finetuning PS with `--sync_mode sync`: how long an update request waits for its round to be aggregated |

`--sync_steps` (client) and `--sync_seconds` (parameter server) were both called `--sync_interval`, which counted
big steps on the client and seconds on the server; the old name still works on both sides (the equivalence harness
uses it to drive older revisions).

## Fault recovery

What each mechanism covers, and what it needs:

- **A client fails and is relaunched**: start it again with the same `--rpc_worker_rank` and
  `--restore_from_failure`. It joins again (the join replaces its old session, and the server stops waiting for its
  acknowledgement), downloads the server's latest global model and trains on. Needs a parameter server that is still
  running and has a model; the relaunched client's local steps since its last synchronisation are lost and its
  optimizer starts fresh (the local checkpoint is not read on this path).
- **A client fails and stays down**: after its upload, `--ack_timeout` drops it and the run continues with the
  others. Before its upload, a round waits for it until it is relaunched, unless the server runs with
  `--round_timeout`, which then aggregates every round without it at the timer.
- **A slow client** stalls nobody only with `--round_timeout` (one parameter server, or the finetuning server in
  `--sync_mode sync`); its late update is discarded, not averaged in.
- **The parameter server fails**: by default every client ends with one line
  (`parameter server <addr>:<port> unreachable during <rpc>: <status>`) and exits at once; the run is restarted by
  hand (`init_from: resume` continues each client from its last regular checkpoint, below). With
  `--ps_reconnect SEC` (single-process clients, not RAVAN) the clients wait for a parameter server restarted on the
  same address and join it; a fresh server gets worker 0's last global model with its version, the others download
  it; every client resets to that model and logs the local big steps it discarded. Several parameter servers cannot
  replace a member (the gloo group is fixed at start).

No call is retried; every call has a deadline. Details: [`architecture.md`](architecture.md), "gRPC protocol".

## Several parameter servers

Clients are split between parameter servers; PS rank 0 receives the initial model from the bootstrap client and
passes it to the other servers; every `--ps_sync_interval` rounds the servers average their models with an
all-reduce over a gloo process group (a wait longer than `--ps_sync_timeout`, default 1800 s, stops the server).
Pretraining only: with `--task_type finetune` these flags are refused.

```bash
# PS rank 0 and PS rank 1 (one client each)
python -m server.parameter_server --rpc_master_port 4242 --rpc_num_workers 1 --sync_seconds 60 \
    --num_ps 2 --ps_rank 0 --ps_sync_interval 1 --dist_master_addr <ps0-host> --dist_master_port 29500
python -m server.parameter_server --rpc_master_port 4243 --rpc_num_workers 1 --sync_seconds 60 \
    --num_ps 2 --ps_rank 1 --ps_sync_interval 1 --dist_master_addr <ps0-host> --dist_master_port 29500
```

Every server numbers its clients from 0, so `data_shard: client` gives the clients of different servers the same
shards (no multi-server client index yet), and their telemetry needs `--stats_upload_rank` to keep them apart.
`scripts/pretrain/sites/` holds the launchers of the 2025 two-server experiment (settings in `sites.env`).

## Payload compression

`--payload_compression off | quant | quant_huffman` and `--quantization_mode minmax_uint16 | minmax_uint8`, on the
clients and on the parameter server (default `off`; a client with another setting is refused when it joins). The
per-round gradient upload and the parameter download are compressed; the initial model, the restore path and the
all-reduce between servers are not. Tied tensors (GPT-2's embedding and output layer) are sent once and the logged
ratio counts what is sent. Not with `--use_low_precision` (bf16 payloads; client and server refuse the combination)
and not with the finetuning task. The wire format `gdlt-payload-2` is not compatible with archives of the
`CommOpt-multi-ps` branch. Details: [`architecture.md`](architecture.md), "Payload compression".

## Telemetry

`--enable_stats_upload` on the clients and on the parameter server sends metrics to InfluxDB (telemetry contract
v2.1, [`telemetry.md`](telemetry.md)); the connection comes from the environment: `GDLT_INFLUX_URL`,
`GDLT_INFLUX_ORG`, `GDLT_INFLUX_TOKEN`, `GDLT_INFLUX_BUCKET` (real runs: `gdlt_backbone`; the older `VIS_INFLUX_*`
names are still read as a fallback). Without them the flag is refused at start-up. Every point is in the measurement
`backbone` with the tags `run` (the base run name, without `--run_name_suffix`: clients and PS of one run share it;
the launchers take it from `GDLT_RUN_NAME` and switch the upload on when `GDLT_INFLUX_URL` is set), `site`
(`GDLT_SITE`, default the hostname), `rank`, `role` (`client` | `ps`), `task`, `method` and `type` (metric name);
`gpu_util` points also carry `gpu` (the local rank). Clients write a step report (progress, `loss_train`, learning
rate, GPU memory), an eval report (`loss_eval`; QA adds `eval_f1`, `eval_em`) and per sync round a sync report
(round trip, the time split `compute_time` / `up_time` / `wait_time` / `down_time`, the bytes moved, plus the
compression and hybrid-LoRA statistics when those are on); the parameter server reports `round`,
`aggregated_workers`, `bytes_in`, `bytes_out`, `allreduce_ms` (and `comp_ratio`, compressed / raw tensor bytes) per
round. A database that is down or slow never stalls training: the first failed write is logged at once with the URL
and the error, a continuing failure once a minute, a request times out after 10 s and the exit waits at most 5 s.
The Grafana dashboards `backbone-demo` / `backbone-ops` of the visualisation repository read this contract;
`docker-compose.yml` starts a local InfluxDB 2 + Grafana. `VIS_LEGACY_MEASUREMENT=1` also writes the earlier layout
(measurement `pretraining` / `finetuning`, tag `client="Worker <rank>"`).

## Reproducible runs

By default every pretraining process seeds itself with `4096 * rpc_worker_rank + dist_rank + int(time.time())`, so
two runs never match. Two client flags make runs repeatable:

| Flag | Effect |
|---|---|
| `--seed N` | replaces the `int(time.time())` term of both seeds (model init / torch RNG and the data order) with `N`; the per-worker offsets stay, so workers still differ from each other |
| `--deterministic` | calls `torch.use_deterministic_algorithms(True, warn_only=True)` and sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` when it is unset (an explicit value is kept); ops without a deterministic kernel log a warning |

The environment variables `GDLT_SEED=N` and `GDLT_DETERMINISTIC=1` (used by the equivalence harness,
[`validation.md`](validation.md)) have the same effect; the command line wins (`--seed` over `GDLT_SEED`;
determinism is on if either asks for it). Finetuning seeds every process with `4096 * rpc_worker_rank + dist_rank`
only and ignores `--seed` / `GDLT_SEED`, except for the data seed of `--restore_from_failure`. The client arguments
are a pydantic-settings model: an environment variable named like an option without the dashes (`SEED`, `CONFIG`,
...) is read as its default, which is why the site settings files use `SITE_` names.

## Run directories

Every client writes its output into one run directory:

```
{runs_root}/{run_name}/
├── logs/                     {model}-w{rpc_rank}-r{rank}-{YYYYmmdd-HHMMSS}-{pid}.log, {model}-gpu_utilization-w...log
├── ckpt/rank{N}/             ckpt.pt, best-<iter>-<epoch>-<val_loss>.pt, <iter>-<epoch>-<val_loss>.pt,
│                             sync-model_version-<v>-iter-<i>-epoch-<e>.pt (with --save_on_sync)
└── artifacts/rank{N}/        created empty, reserved for future outputs
```

`N` is the client's `--rpc_worker_rank`; a log file name carries the RPC rank, the process rank and the pid, so the
clients of one run on one host never share a file. Three knobs choose the directory:

| Knob | Where | Default | Meaning |
|---|---|---|---|
| `run_name` | YAML or `--run_name` | the config file stem | the run directory name; `--run_name` overrides the YAML |
| `--run_name_suffix` | CLI | none | appended with `_` to the YAML `run_name` (or the stem): `--run_name_suffix dbg` -> `shakespear_char_dbg`; ignored when `--run_name` is given |
| `--runs_root` | CLI | `runs` | the parent directory: a bare name (relative to the current directory) or an absolute path |

The YAML keys `log_dir` and `model.out_dir` were removed (issue #5): a YAML that still sets them is refused at
start-up (`removed config key(s) log_dir, model.out_dir ...`); delete both keys and set `run_name` instead
(`sed -i '/^log_dir:/d; /^ *out_dir:/d' my.yaml`). The parameter server writes its log to
`<log_folder>/<port>/parameter_server.log` (`--log_folder`, default `runs_ps`).

### Checkpoints

Written by FSDP rank 0 at the evaluations (every `eval_interval` iterations from iteration `eval_interval - 1` on,
skipping iteration 0) and, with `--save_on_sync`, at the synchronisations:

| File | Written | Kept |
|---|---|---|
| `best-<iter>-<epoch>-<val_loss>.pt` | when the validation loss improves | the newest `max_checkpoints` |
| `<iter>-<epoch>-<val_loss>.pt` | with `always_save_checkpoint: true`, when it does not improve | the newest `max_checkpoints` |
| `ckpt.pt` | with each of the two above: the latest of them (a hard link, or a copy, swapped in atomically) | always, one file |
| `sync-model_version-<v>-iter-<i>-epoch-<e>.pt` | with `--save_on_sync`: the initial model and after every synchronisation | the newest `max_sync_checkpoints` |

Retention counts the files in the directory by name pattern and modification time, at start-up and after every
write: files of earlier runs count, `max_checkpoints` applies to each kind (best, regular) separately, `ckpt.pt` is
never removed. A pretraining run that ends at `--max_sync_rounds` writes no sync checkpoint of its last round and
prints no stop line (kept on purpose for the goldens); finetuning writes it and prints `Reached max_sync_rounds`. A
checkpoint (format 2) holds `model`, `optimizer` (under `torchrun` the full state gathered on rank 0), the model
arguments, `iter_num`, `resume_iter`, `best_val_loss`, the config as a plain dict, the data stream (`data`) and, for
hybrid LoRA, both optimizers and the phase. It is read with `torch.load(weights_only=True)`; checkpoints of earlier
versions still load.

### Resume

`init_from: resume` continues from `{runs_root}/{run_name}/ckpt/rank{N}/ckpt.pt`, so a resumed run needs the same
`run_name`, `--runs_root` and `--rpc_worker_rank`, and the same data stream: `dataset`, `data_shard`,
`torchrun --nproc_per_node` and training shard (the same `--rpc_num_workers` for `data_shard: client` and for
finetuning). A mismatch is refused before the client joins, in one line naming both values. The run logs
`Resumed from <ckpt.pt>: iteration <k>, best_val_loss <v>` and continues with iteration `k` (not evaluated again;
a regular checkpoint written inside a gradient-accumulation cycle restarts at the cycle's first micro-step, logged
as `training restarts at iteration <j>`, so that the micro-batches the checkpoint does not hold are accumulated
again):
the learning-rate schedule, the best validation loss, the optimizer state (under `torchrun` every rank takes its
shard; an older `torchrun` checkpoint is refused), the data position (the first `k` batches are skipped) and, with
`--sync_mode sync`, the synchronisation schedule carry on; hybrid LoRA also restores both optimizers and its phase.
Not restored: the random number generators, the parameter server's state (start a fresh one: worker 0 uploads the
resumed model as the initial model) and `--max_sync_rounds`, which counts the rounds of the resumed process. To
resume from a sync checkpoint, copy it to `ckpt.pt`: training continues with the iteration after it (a sync
checkpoint of an earlier version repeats its iteration). A resume from a sync checkpoint continues exactly as the
uninterrupted run (scenarios E10 under `torchrun`, Q14 for hybrid LoRA: every loss and checkpoint tensor equal). A
resume from a regular checkpoint equals it up to the floating-point rounding of the first synchronisation: the fresh
parameter server starts from the resumed local model, while the uninterrupted run's computes the pseudo-gradient
against the last global model, so the global model after that sync differs in the last bits and the runs drift
apart at that level. Question answering and LLaMA finetuning refuse `resume`.
Use `--run_name_suffix` for runs that must not share a directory.

## Configuration

A run is one YAML file (`--config`, validated by `TrainingConfig` in `client/utils/config.py`) plus the flags of
everything that differs between sites. Unknown keys (with a "did you mean"), values out of range and an empty file
are refused. The adapter keys (`adaptation.*`, `hybrid_lora.*`, `hf_model_id`) are in
[`finetuning.md`](finetuning.md).

| Key | Default | Meaning |
|---|---|---|
| `task_type` | `pretrain` | `pretrain` (Paradigm 1) or `finetune` (Paradigm 2) |
| `finetune_task` (old: `task`) | `text_generation` | finetuning: `text_generation` or `question_answering` |
| `init_from` | `scratch` | `scratch`, `resume` (the run directory's `ckpt.pt`), `hf` (the Hugging Face weights of `model.name`; `gpt2` and `pretrain` are older spellings). Pretraining crops a GPT-2 loaded with the weights to `block_size`, finetuning keeps its 1024 positions |
| `run_name` | the config stem | the run directory (above) |
| `dataset` | `shakespeare_char` | directory under `client/data/` |
| `data_shard` | `none` | `none`: pretraining splits the training data by FSDP rank only, finetuning by client only; `client`: every process trains on the shard `rpc_worker_rank * world_size + rank` of `rpc_num_workers * world_size`. Validation data is not split by it |
| `batch_size`, `eval_batch_size` | 64, 12 | micro-batch per process for training / evaluation |
| `equivalent_batch_size` | 480 | the batch of one optimizer (big) step: the accumulation steps are `equivalent_batch_size / (batch_size * world_size)` (`gradient_accumulation_steps` in a YAML is overwritten) |
| `num_epochs` | 1 | epochs over the training data |
| `learning_rate`, `min_lr`, `warmup_iters`, `lr_decay_iters`, `decay_lr` | 6e-4, 6e-5, 2000, 600000, true | AdamW schedule: linear warm-up, cosine decay |
| `weight_decay`, `beta1`, `beta2`, `grad_clip` | 0.1, 0.9, 0.95, 1.0 | AdamW and gradient clipping (0 = off) |
| `eval_interval`, `eval_iters`, `log_interval` | 1000, 200, 1 | evaluation and logging cadence in iterations; `eval_iters: -1` = the whole validation loader |
| `eval_only` | false | evaluate once and exit: no training, no parameter server, no `--rpc_master_addr` |
| `always_save_checkpoint`, `max_checkpoints`, `max_sync_checkpoints` | true, 10, 100 | checkpoints (above) |
| `device`, `backend`, `sharding_strategy` | `cuda`, `nccl`, `full_shard` | `cpu`, `cuda` or `cuda:<n>`; the torch.distributed backend and the FSDP sharding (`full_shard`, `no_shard`) under `torchrun` |
| `model.name` | `gpt2` | `gpt2`, `llama_1b` (Llama-3.2-1B), `llama_8b` (Llama-3.1-8B) |
| `model.n_layer`, `n_head`, `n_embd`, `block_size`, `dropout`, `bias`, `vocab_size` | 12, 12, 768, 1024, 0.0, false, from the data | GPT-2 shape (LLaMA takes its architecture from `model.name`) |

Before anything is loaded the client checks its arguments and their combinations (rank within the client count,
compression with low precision or finetuning, the documented refusals), the batch sizes, the device, the prepared
data files, the Hugging Face model in the cache when the hub is offline, and the telemetry settings; each failure is
one line that names the setting and what to do.

## Flags

Client (`python -m client.main`, `--help` lists them):

| Flag | Default | Meaning |
|---|---|---|
| `--config` | required | the YAML of the run |
| `--rpc_master_addr`, `--rpc_master_port` | -, 4242 | the parameter server |
| `--rpc_num_workers`, `--rpc_worker_rank` | 1, required | clients of that server and this client's index among them |
| `--sync_mode`, `--sync_steps` (old: `--sync_interval`), `--max_sync_rounds`, `--save_on_sync` | `async`, 60, -1, off | synchronisation (above) |
| `--restore_from_failure`, `--ps_reconnect`, `--rpc_timeout` | off, 0, 1800 | fault recovery and deadlines (above) |
| `--payload_compression`, `--quantization_mode`, `--use_low_precision` | `off`, `minmax_uint16`, off | payload encoding (above) |
| `--enable_stats_upload`, `--stats_upload_rank` | off, the worker rank | telemetry (above) |
| `--seed`, `--deterministic` | time-based, off | reproducible runs (above) |
| `--run_name`, `--run_name_suffix`, `--runs_root` | -, -, `runs` | run directories (above) |

Parameter server (`python -m server.parameter_server`):

| Flag | Default | Meaning |
|---|---|---|
| `--task_type` | `pretrain` | the clients' task type; a client of the other one is refused |
| `--rpc_master_port`, `--rpc_num_workers` | 4242, 1 | port and clients per round (ranks `0 .. n-1`) |
| `--sync_seconds` (old: `--sync_interval`), `--round_timeout`, `--ack_timeout` | 60, 0, 600 | synchronisation (above) |
| `--sync_mode`, `--adaptation`, `--round_wait` | `async`, -, 600 | finetuning only ([`finetuning.md`](finetuning.md)) |
| `--num_ps`, `--ps_rank`, `--ps_sync_interval`, `--ps_sync_timeout`, `--dist_master_addr`, `--dist_master_port` | 1, 0, 1, 1800, `localhost`, 29500 | several parameter servers (above), pretraining only |
| `--payload_compression`, `--quantization_mode`, `--use_low_precision` | `off`, `minmax_uint16`, off | as on the clients |
| `--enable_stats_upload`, `--run_name` | off, `GDLT_RUN_NAME` or `ps-<port>` | telemetry (above) |
| `--log_folder` | `runs_ps` | the log goes to `<log_folder>/<port>/parameter_server.log` |

## Sampling from a checkpoint

`python -m client.sample --checkpoint <file or directory>`
(`scripts/sample/sample.sh <checkpoint> [prompt] [options]`) generates text, or answers a question, with any client
checkpoint; it rebuilds the model and the adapter from the config saved in the checkpoint.

| Option | Default | Meaning |
|---|---|---|
| `--checkpoint` (also `--checkpoint_path`, `--checkpoint_folder`) | required | a checkpoint file, or a directory (its newest `*.pt`) |
| `--config` | from the checkpoint | the run's YAML, for a checkpoint that does not carry its config |
| `--prompt` | a newline | text generation: the prompt; `FILE:<path>` reads it from a file |
| `--num_samples`, `--max_new_tokens` (also `--max_tokens`) | 1, 200 | samples and tokens per sample |
| `--temperature`, `--top_k`, `--seed` | 0.8, 200, 1337 | sampling |
| `--device` | `cuda` when available, else `cpu` | where to run |
| `--interactive` | off | LLaMA: stream the tokens as they are generated |
| `--question`, `--context` | - | question answering (without them: an interactive loop) |

## Launchers

Every launcher starts from the repository root wherever it is called from; the finetuning launchers record their
processes in pid files and stop only those.

| Launcher | Starts | Arguments and settings |
|---|---|---|
| `scripts/ps/run_ps.sh` | a parameter server | `<clients> <sync_seconds> [port] [server options]`; `SITE_PYTHON`; telemetry when `GDLT_INFLUX_URL` is set, run tag `GDLT_RUN_NAME` |
| `scripts/ps/run_ps_env.sh` | a parameter server from environment variables (the container entry point) | `RPC_NUM_WORKERS`, `SYNC_SECONDS`, `RPC_MASTER_PORT`, `LOG_FOLDER`, `USE_LOW_PRECISION` |
| `scripts/ps/run_ps_fedavg.sh` | the server of the FedAvg configuration | port 4343, 3 clients |
| `scripts/pretrain/run_openwebtext.sh`, `run_relaunch.sh` | a GPT-2 OpenWebText client (`torchrun`, one process per card); the relaunch adds `--restore_from_failure` | `[ps_host] [cards] [client options]`; `sites.env` |
| `scripts/pretrain/run_fedavg_{0,1,2}.sh` | the three FedAvg clients | `[cards] [ps_host] [client options]` |
| `scripts/pretrain/run_llama_{osu,utaustin}.sh` | the LLaMA clients of the 2025 two-site demo | `[num_gpus] [ps_host]`; `sites.env` |
| `scripts/pretrain/sites/run_ps{0,1}.sh`, `run_{osu,utaustin,wisc}.sh` | the 2025 two-server compression experiment | `sites.env` (`SITE_PS0_ADDR`, `SITE_PS_DIST_MASTER_ADDR`, ...) |
| `scripts/finetune/run_worker.sh` | one question-answering client | `<rank> <ps_port> [clients] [config]` |
| `scripts/finetune/quick_test.sh`, `compare_qna_methods.sh` | RAVAN and LoRA on SQuAD, one after the other, with their server | outputs under `results/` |
| `scripts/finetune/train-ravan.sh` | RAVAN on the baby GPT with its server | `[epochs] [client options]` |
| `scripts/finetune/sites/run_{osu,iit,utaustin,wisc}.sh`, `test_local.sh` | the four-site hybrid-LoRA demo; `test_local.sh` runs it on one machine | `scripts/finetune/sites/.env` (copy `.env.example`) |
| `scripts/sample/sample.sh`, `generate.sh` | `client.sample` | `<checkpoint> [prompt] [options]`; `generate.sh <checkpoint> <prompt> [interactive]` for LLaMA |
| `scripts/dev/smoke_pretrain.sh` | a tmux smoke run of LLaMA pretraining (through the Makefile) | `[session] [clients] [cuda_device] [port] [conda_env]` |
| `Makefile` | `start_ps`, `start_client_osu`, `start_client_utaustin`, `test_local_pipeline_begin` / `_end` (a tmux demo) | `make help`; `sites.env` |
| `docker-compose.yml`, `client.Dockerfile`, `server.Dockerfile` | InfluxDB, Grafana, a parameter server and a client | `GDLT_INFLUX_TOKEN`, `INFLUXDB_ADMIN_PASSWORD`, `GRAFANA_ADMIN_PASSWORD`; the Colosseum testbed: [`colosseum.md`](colosseum.md) |
