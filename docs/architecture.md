# Architecture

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
  train.py             deprecated shim -> client.main
```

### `client/main.py`

Owns everything that does not depend on what is trained:

- arguments (`ProgramArguments`, a pydantic-settings model: unprefixed environment variables such as
  `SEED` act as defaults), the YAML config and the run directories;
- the trainer logger, the GPU utilisation logger thread, the InfluxDB exporter (`--enable_stats_upload`);
- task dispatch (`create_task`) on the YAML key `task_type` (`TaskTypeEnum`, default `pretrain`, so
  existing YAMLs keep working): `pretrain` -> `PretrainTask`; `finetune` raises `NotImplementedError` until P3;
- the InfluxDB exporter writes to the measurement the task names: `FluxdbExporter(measurement=task.measurement)`;
- the distributed set-up, the parameter-server connection and the initial model exchange
  (upload by worker 0, download otherwise, `--restore_from_failure`);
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
  `--sync_interval` and all-reduces the readiness with `MIN` across the FSDP ranks;
- `sync(model, global_sync_model, iter_num)`: `task.sync_payload` -> `send_gradients` -> `get_updated_parameters`
  -> `task.apply_sync`, with the round-trip time and byte counters for telemetry, the parameter print and
  the load time. It keeps `model_version` (master only), which `main.py` uses for the sync checkpoint names.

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

`SyncPayload` has two kinds: `Gradients` (a `list` of tensors in `parameters()` order) and `State`
(a `dict` of name -> tensor, for partial states such as adapters). They are plain `list` / `dict`
subclasses, so they serialise like the containers they replace.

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

Adding a task (P3, finetuning): implement `BaseTask` in `client/tasks/<name>_task.py`, return it from
`create_task` in `client/main.py`; the loop and the sync manager stay unchanged.

## Parameter server

```
server/
  parameter_server.py  gRPC servicer (ParameterServer): phases, aggregation, counters, log lines; CLI
  multi_ps.py          multi-PS all-reduce over a gloo process group (no servicer state)
```

### `server/multi_ps.py`

Since T1.3 (issue #7) the four multi-PS operations are plain functions; `ParameterServer` keeps thin
delegates with the old method names, the phase machine (`ALLREDUCE_SYNC` between `RECEIVING` and
`SENDING`), the counters and every log line.

| Function | Called by |
|---|---|
| `setup_pytorch_distributed(ps_rank, num_ps, master_addr, master_port)` | `ParameterServer.__init__` when `--num_ps >= 2` |
| `receive_initial_model_from_ps0()` -> `nn.Module` | the listener thread of PS ranks >= 1; the result becomes `self.model` |
| `perform_model_allreduce(model, num_ps)` | `ReceiveGradients` in the `ALLREDUCE_SYNC` phase, every `--ps_sync_interval` rounds |
| `cleanup_distributed()` | server shutdown (`serve`) |

Keyword-only extras keep the servicer's log lines where they were: `perform_model_allreduce` takes
`after_barrier` / `after_allreduce` callbacks (the "Starting model parameter all-reduce" and "All-reduced
model parameters" lines), and `receive_initial_model_from_ps0(stats=d)` sets `d["bytes"]` to the payload
size for the received-data counter. PS rank 0 still broadcasts the initial model from `ReceiveInitialModel`.

Multi-PS all-reduce is pretraining-only infrastructure: every PS averages full model parameters.
The server accepts `--task_type pretrain|finetune` (default `pretrain`); the multi-PS flags (`--num_ps`,
`--ps_rank`, `--ps_sync_interval`, `--dist_master_addr`, `--dist_master_port`) are refused with any other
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
  compression.py     PayloadCodec (encode/decode of gradients and of the model state), CompressionStats, skew_factor
  quantization.py    min-max uint8/uint16 of one flat float32 vector (all gradients, or the whole state)
  huffman_coding.py  Huffman tree/codes/encode/decode (numpy; no bitarray), tree serialisation
```

- Quantisation uses one min/max over the whole payload: the dequantised error of every element is at most
  half a step, `(max - min) / (2^b - 1) / 2`. The arithmetic is the branch's, unchanged.
- The wire format is the branch's `np.savez` archive (same keys and order), so archives are interchangeable
  with `CommOpt-multi-ps`; the Huffman bytes equal the branch's `bitarray` output (checked by
  `scripts/dev/compression_selftest.py` against a reference implementation).
- Hooks: `ParameterClient` owns a `PayloadCodec` (`_serialize_gradients`, `_load_parameters` /
  `_unpack_parameters`) and keeps the last `CompressionStats` (`last_send_stats`, `last_receive_stats`);
  `SyncManager.sync` logs one line per direction. The PS logs one line per decode and per send.
  The branch's stdout prints in the hot path are gone.
- `--use_low_precision` (bf16 payloads) cannot be combined with compression (the client refuses at start).
- Telemetry (`--enable_stats_upload`, compression on): after the first compressed sync every report carries
  `comp_time_quant` (s), `comp_time_encode` (s, -1 without Huffman), `comp_payload_sz` (MB), `comp_overhead_pct`,
  `comp_ratio` (compressed / uncompressed) and `skew_factor` (-1 without Huffman) of the last gradient upload
  (from vis-main-compression; `FluxdbExporter.set_compression_stats`). With compression off none is written.
- Site launchers of the 2025 two-PS compression experiment: `scripts/pretrain/sites/` (settings in `sites.env`).
- Changed from the branch: `--payload_compression` takes a mode instead of being a switch, and
  `--huffman_coding` is folded into `quant_huffman`; the decoded `big_steps` / versions are Python ints.

Validation: Q1-Q5 with the default are unchanged; scenario Q6 (Q2 with `quant`/`minmax_uint16`) is compared with
a golden recorded from `CommOpt-multi-ps` + seed overlay (`golden-commopt`), see `docs/validation.md`.
