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
  the load time. A `Gradients` payload with `names` is sent with them (`send_gradients(..., names=...)`); a
  `State` payload goes through `send_ravan_state` / `get_ravan_update`. It keeps `model_version` (master
  only), which `main.py` uses for the sync checkpoint names.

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
| `checkpoint_last_sync_round` | `False` (`--max_sync_rounds` stops before the sync checkpoint of the last round) | `True` (writes it, then prints `Reached max_sync_rounds`) |
| `on_step(iter_num, sync_round)` | no-op | hybrid LoRA phase switch |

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

`task_type: finetune` (issue #12, P3b). Usage and YAML keys: `docs/finetuning.md`.

```
client/tasks/finetune/
  task.py         FinetuneTask, model initialisation (init_from), sync payloads
  adapters.py     PEFT LoRA, RAVAN (client/utils/ravan_integration.py), target modules, set_requires_grad,
                  HybridOptimizer (the two hybrid-LoRA optimizers)
  data.py         text-generation (.bin) and SQuAD question-answering loaders
  evaluation.py   validation loss, QA exact match / F1, test-accuracy pass, epoch summary
server/
  ravan_ps.py     RavanParameterServer(ParameterServer): the finetuning PS
```

`FinetuneTask` is keyed by `adaptation.method` (`lora | ravan | hybrid_lora`) and `finetune_task`
(`text_generation | question_answering`); its measurement is `finetuning`. It carries the loop of the
finetuning lineage (refactor-phase2 before the merge with main) behind the hooks above; the equivalence
scenarios Q8 (LoRA QA), Q8b (LoRA text generation), Q9 (RAVAN), Q10 (hybrid LoRA) match the goldens of that
lineage bit for bit.

| | lora | hybrid_lora | ravan |
|---|---|---|---|
| model | PEFT `get_peft_model` (r 8, alpha 32, dropout 0.1 by default) | as lora | `RavanLayer` on the target modules (4 heads) |
| trainable | adapters (+ QA head) | LoRA phase: adapters (+ QA head); LLM phase: backbone | as set up by `apply_ravan_to_model` |
| `sync_payload` | `Gradients` with names: `global_sync_model - local` of every parameter with `requires_grad` | the same for the parameters of the current phase | `State`: `s_i * R_i` per `lora_R_` parameter |
| PS | per name: mean of the deltas, SGD lr 1.0 (new global = mean of the local values) | as lora | mean of the products |
| `apply_sync` | load the sent parameters back into the model and `global_sync_model`; the rest stays local | as lora | load into R, scaling reset to 1 |

Default target modules: the nanoGPT GPT-2 (`client/model/gpt2.py`, text generation) `attn.c_attn`,
`attn.c_proj`, `mlp.c_fc`, `mlp.c_proj`; Hugging Face GPT-2 for QA: auto-detected attention / MLP modules;
LLaMA: `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`. `init_from: hf` loads the Hugging Face
weights (GPT-2 or LLaMA, text generation or QA); `gpt2` stays the nanoGPT GPT-2 with the GPT-2 weights.

Hybrid LoRA: after every PS sync `hybrid_lora.lora_phase_iters` big steps (default 5) of the LoRA phase,
then the LLM phase until the next sync; the phase is chosen at the start of a big step (`on_step`).

Under FSDP (`torchrun`) the model is wrapped with `use_orig_params=True` (GPT-2 blocks / `GPT2Block` /
`LlamaDecoderLayer`), the payload is computed from the full state dict and loaded back with the
distributed-checkpoint broadcast (a copy of the partial dict: `set_model_state_dict` fills it with every key); the
RAVAN scalings are 1-element tensors (FSDP refuses scalar parameters). `hybrid_lora` under FSDP raises
`NotImplementedError`; RAVAN on LLaMA under FSDP is deferred (docs/finetuning.md, "FSDP").

## Parameter server

```
server/
  parameter_server.py  gRPC servicer (ParameterServer): phases, aggregation, counters, log lines; CLI
  multi_ps.py          multi-PS all-reduce over a gloo process group (no servicer state)
  ravan_ps.py          finetuning PS (RavanParameterServer), started with --task_type finetune
```

### `server/ravan_ps.py`

`--task_type finetune` starts `RavanParameterServer`, a subclass of `ParameterServer` that reuses its logger
and overrides every RPC: `ReceiveGradients` takes named pseudo-gradients (lora, hybrid_lora),
`ReceiveRavanState` / `SendRavanUpdate` (proto additions) the RAVAN products; aggregation as in the table
above. `--sync_mode sync` (finetuning only) makes `SendUpdatedParameters` / `SendRavanUpdate` wait until the
round is aggregated (step-based clients); `async` keeps the time-based `CheckSyncStatus`. `--adaptation` is
informational. The initial model comes from worker 0.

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
