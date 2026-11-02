# Paper to code mapping

This page maps the position paper "Democratizing LLM Training with the Edge: Challenges, Systems, and the Road
Ahead" (Section III, "A Unified System for Geo-distributed LLM Training", and Section IV) to this repository,
so that a reader of either can find the corresponding part of the other. Paper terms are quoted as the paper
prints them; flags, YAML keys and paths are those of `main`. The last section lists what the paper describes and
`main` does not implement, with the issue that tracks it where there is one.

## Glossary

| Paper | Code | Notes |
|---|---|---|
| "client" (a site; "worker clients") | a **client**: one `python -m client.main` process, or one `torchrun` process group on one node, at one site | The code also calls a client a "worker": `--rpc_worker_rank` (0 .. `--rpc_num_workers` - 1) is the client's index among the clients of its parameter server. |
| (no paper term) | **FSDP rank**: one process of a client under `torchrun` (`RANK`, `LOCAL_RANK`) | Every FSDP rank trains; FSDP rank 0, called `master_process` in the code, is the only process of a client that talks to the parameter server. `master_process` is not the paper's master client. |
| "master client" (Client 1), "client 0" in Section III-B4 | the **bootstrap client**: worker 0 (`--rpc_worker_rank 0`) of PS rank 0 | It is the only client that `NegotiateInitialUpload` allows to upload the initial model Θ0; every other client downloads it. |
| "parameter server (PS)" | `server/parameter_server.py` (`ParameterServer`; `--task_type pretrain`: `PretrainRounds`, `--task_type finetune`: `FinetuneRounds`) | With several parameter servers, each has a **PS rank** (`--ps_rank`); PS rank 0 distributes Θ0 to the others. |
| "Paradigm 1: Federated Pretraining" | `task_type: pretrain` (YAML, the default); PS `--task_type pretrain` | `client/tasks/pretrain_task.py` |
| "Paradigm 2: Federated Fine-tuning" | `task_type: finetune` (YAML); PS `--task_type finetune` | `client/tasks/finetune/`, `server/parameter_server.py` (`FinetuneRounds`) |
| "Level 1: Unified System Building Blocks" | `shared/`, `server/`, `client/parameter_client.py`, `client/sync_manager.py`, the generic loop of `client/main.py` | See "Level 1 and Level 2" below. |
| "Level 2: Application Paradigms" | `client/tasks/` (`BaseTask` and its two implementations) | |
| "deltas" δc := ϕc − ϕPS | **pseudo-gradients** `global - local` = −δc (`Gradients` in `client/tasks/base_task.py`, the `grads` of the payload, the RPC `ReceiveGradients`) | The sign is the opposite of the paper's delta, so that the PS can apply the mean with a plain SGD step (next row). |
| "global learning rate η" | no flag: SGD with learning rate 1.0 on the PS | The PS sets `param.grad` to the mean pseudo-gradient and steps SGD at lr 1.0, so the new global model is the mean of the clients' models: η = 1 in Algorithm 1 line 12. |
| "global model" Θ, ϕPS | the PS's model (`latest_model_state`, `model_version`); on the client, `global_sync_model` (a CPU copy of the last global model, kept by the master process) | |
| "local steps H" | client `--sync_steps` (old name `--sync_interval`) with `--sync_mode sync` | counted in **big steps**: one optimizer step after gradient accumulation up to `equivalent_batch_size` |
| "sync timeout T" (Algorithm 1), "configurable wall-clock interval" (Section III-B1e) | PS `--sync_seconds` (old name `--sync_interval`) with client `--sync_mode async` (the client default) | The client asks the PS (`CheckSyncStatus`) after every big step; the PS says yes once `--sync_seconds` have passed since the last sync. |
| straggler "timeout T at the PS": clients that time out share their current parameters | PS `--round_timeout SEC` (#40; default off) | The timer starts at the first upload of a round; at expiry the PS aggregates the uploads it has. A straggler's later upload is based on an older model version and is discarded; the straggler continues from the current parameters. The paper's straggler uploads what it has at T; here the straggler finishes its local steps, uploads, and its update is discarded (the client is not told; it simply loads the parameters it receives). |
| "federated round", "synchronization cycle" | a **sync round**: upload, aggregation, download (`SyncManager.sync`) | `--max_sync_rounds` bounds them. |
| reparametrization ϕ = ϕ(θ) | what `sync_payload` sends: every parameter (pretraining), the trainable parameters (LoRA, hybrid LoRA), the RAVAN products (RAVAN) | `client/tasks/*`, see "Fine-tuning methods" |
| "FedIT" | `adaptation: lora` | |
| "Hybrid LoRA" | `adaptation: hybrid_lora` | |
| "RAVAN" | `adaptation: ravan` | |

## Level 1 and Level 2

Figure 3 of the paper splits the system into unified building blocks (Level 1) and the two application
paradigms (Level 2). In this repository:

| Paper (Figure 3) | Code |
|---|---|
| Level 1: "Parameter Servers" | `server/parameter_server.py` (both task types), `server/multi_ps.py` (several parameter servers) |
| Level 1: "gRPC Comm. Protocol" | `shared/grpc_parameter_server/parameter_server.proto` (+ generated stubs), `client/parameter_client.py`, `shared/config.py` (`GRPC_CHUNK_SIZE`) |
| Level 1: synchronisation | `client/sync_manager.py` (`SyncManager`: when to sync, one round trip), PS `CheckSyncStatus` |
| Level 1: "Network Compression" | `shared/compression/` (`--payload_compression`, `--quantization_mode`), `--use_low_precision` |
| Level 1: "Fault Tolerance" | `--restore_from_failure` (client) -> `GetLatestModelState` (PS); client `--ps_reconnect` (rejoin a restarted PS); PS `--ack_timeout` (drop a client that stopped answering); client checkpoints (`--save_on_sync`, `eval_interval`) |
| Level 2: "Pretraining Paradigm" | `client/tasks/pretrain_task.py` (`PretrainTask`, `task_type: pretrain`) |
| Level 2: "Finetuning Paradigm" | `client/tasks/finetune/` (`FinetuneTask`, `task_type: finetune`) + the finetuning PS (`--task_type finetune`, `FinetuneRounds` in `server/parameter_server.py`) |

The interface between the two levels is `BaseTask` (`client/tasks/base_task.py`): the generic loop and the sync
manager call `sync_payload` (what to send) and `apply_sync` (how to load the update); everything else the
paradigm needs (data, model, loss, evaluation, FSDP policy) is a task method or hook (`docs/architecture.md`,
"Client entry and tasks").

## Paper section to code

| Paper | Code, flags, keys |
|---|---|
| III-A Design goals G1-G3 | G1: per-client micro-batch and gradient accumulation (YAML `batch_size`, `equivalent_batch_size`), FSDP inside a client. G2: compression, wall-clock cadence. G3: clients make outbound gRPC calls only; a relaunched client rejoins with `--restore_from_failure` |
| III-B1 Architecture overview | `docs/architecture.md`, "Overview" |
| III-B1b "Parameter server (PS)" | `python -m server.parameter_server`; aggregation = mean of the pseudo-gradients + SGD lr 1.0 (pretraining, `PretrainRounds.aggregate`) or the mean of the named deltas per parameter (finetuning, `FinetuneRounds.aggregate`); a pseudo-gradient based on an outdated model version is discarded (pretraining PS; finetuning PS in `sync` mode). Deployment on AWS is not code; TLS and access control are not implemented (all channels are `grpc.insecure_channel` / `add_insecure_port`): run the PS and the clients on trusted networks only. Payloads are loaded with `weights_only=True` (no pickled objects); the session token of a join identifies it, it does not authenticate (`docs/architecture.md`, "gRPC protocol") |
| III-B1c "Multi-PS distributed learning" | `--num_ps`, `--ps_rank`, `--ps_sync_interval` (all-reduce every N client-PS rounds), `--dist_master_addr`, `--dist_master_port`; `server/multi_ps.py`: `torch.distributed` `all_reduce` (sum, then divided by `--num_ps`) over gloo; PS rank 0 broadcasts Θ0. Pretraining only (refused with `--task_type finetune`) |
| III-B1d "Client" | `python -m client.main` or `torchrun ... -m client.main` (FSDP; YAML `sharding_strategy`); bf16 mixed precision under FSDP when the GPU supports it; the optimizer (AdamW) and its state stay on the client; only pseudo-gradients go over the WAN. The micro-batch size is set in the YAML, not adjusted automatically |
| III-B1e "Synchronization cadence" | wall-clock: client `--sync_mode async` + PS `--sync_seconds` (`CheckSyncStatus`); step-based: client `--sync_mode sync --sync_steps N`. The finetuning PS also takes `--sync_mode sync`, then it answers the download only after the round is aggregated |
| III-B2 "Communication Protocol" | gRPC on one fixed port (`--rpc_master_port`); payloads are `torch.save` dicts (or `np.savez` archives with compression) streamed in 64 KiB chunks (`GRPC_CHUNK_SIZE`; the finetuning PS sends 1 MiB chunks). The RPCs are client-streaming or server-streaming calls, each opened by the client; there is no bidirectional stream. Protocol version 2: a client joins once and carries its rank and session on every call. The connection check waits at most 60 s; every call has a deadline (60 s for the join and the acknowledgements, `--rpc_timeout` for the payload calls); no call is retried (`client/utils/config.py`) |
| III-B3 "Network Compression" | `--payload_compression quant\|quant_huffman` and `--quantization_mode minmax_uint8\|minmax_uint16` on clients and PS (both sides must agree; default `off`); one min/max over the flattened payload (`shared/compression/quantization.py`), Huffman coding over the quantised bytes (`huffman_coding.py`). Static: chosen at launch, no adaptation to the link rate. `--use_low_precision` sends bf16 payloads instead (not combinable with compression). The per-round upload and download are compressed; the initial model, the restore path and the PS all-reduce are not; not available for the finetuning task |
| III-B4 "Fault Tolerance and Rejoin Logic" | relaunch the client with `--restore_from_failure`: its master process joins again (`NegotiateInitialUpload`, join kind `restore`, which replaces its earlier session) and loads the PS's latest global model (`GetLatestModelState`); the session token is not an authentication. A client that does not acknowledge a round within `--ack_timeout` (PS, default 600 s) is dropped and the round goes on without it. Two levels of checkpoints on the client (`CheckpointManager`, `client/utils/utils.py`): with `--save_on_sync`, one after every sync (`sync-model_version-<v>-iter-<i>-epoch-<e>.pt`, at most `max_sync_checkpoints`, default 100); every `eval_interval` iterations (default 1000) a checkpoint, `best-*.pt` when the validation loss improved (at most `max_checkpoints` of each kind, default 10). The PS keeps its state in memory only. PS failure: with `--ps_reconnect` the clients wait for a PS restarted on the same address and rejoin it (worker 0 re-bootstraps a fresh PS with its last global model, the version numbering continues); otherwise relaunch everything; worker 0 with `init_from: resume` starts from its checkpoint and uploads it as the initial model (resume path: #36) |
| III-B5 "Protocol Walk-through" | see "Protocol steps 1-6" below |
| III-C1 meta-algorithm (Algorithm 1) | see "Algorithm 1" below |
| III-C2 "Paradigm 1: Federated Pretraining" | `task_type: pretrain`; GPT-2 (`client/model/gpt2.py`) and LLaMA (`client/model/llama.py`, `model.name: llama_1b`) on OpenWebText (`client/data/openwebtext_gpt`, `openwebtext_llama`); gradient accumulation up to `equivalent_batch_size`; FSDP. "quantized to BF16 or INT8 depending on the observed network link speed": `--use_low_precision` (bf16) or `--quantization_mode minmax_uint8`, chosen by hand. FedAvg baseline: `client/config/openwebtext_{0,1,2}_fedavg.yaml`, `scripts/pretrain/run_fedavg_*.sh`. Multi-PS Llama3-1B run: `scripts/pretrain/sites/` |
| III-C3 "Paradigm 2: Federated Fine-tuning" | `task_type: finetune`, `adaptation`, `finetune_task: question_answering` (SQuAD, `client/data/squad/prepare.py`) or `text_generation`; PS `--task_type finetune`; `docs/finetuning.md` |
| IV-B "Fault Tolerance and Elastic Membership" | not on `main`: the number of clients is fixed at launch (`--rpc_num_workers`) |
| IV-C "Communication Efficiency and Adaptive Compression" | not on `main` (static compression only) |
| IV-E "Privacy, Security, and Trust" | not on `main`: no differential privacy, no robust aggregation, no TLS or authentication |

## Algorithm 1

| Line | Paper | Code |
|---|---|---|
| 1 | Input: θ0, local steps H, sync timeout T, global learning rate η | YAML (model, `init_from`), client `--sync_steps` (H, `--sync_mode sync`) or PS `--sync_seconds` (T, `--sync_mode async`); η is fixed at 1.0 |
| 2 | PS initializes θPS ← θ0 | the bootstrap client builds θ0 (`task.build_model`) and uploads it (`ReceiveInitialModel`); the PS does not create a model itself |
| 3 | Reparametrize and extract trainable parameters ϕ := ϕ(θPS) | on the clients: `task.build_model` (identity for pretraining; PEFT LoRA or RAVAN layers for finetuning) and `task.sync_payload` (which tensors go up) |
| 4, 14 | repeat ... until terminated | the client loop in `client/main.py` until `--max_sync_rounds` rounds or the epochs (`num_epochs`) are done; the PS runs until it is stopped |
| 5 | PS distributes ϕPS to clients | `SendUpdatedParameters` (finetuning RAVAN: `SendRavanUpdate`), acknowledged with `NotifyParametersReceived`; first round: `SendInitialModel` |
| 6-7 | for each client in parallel: ϕc ← ϕPS | `task.apply_sync` loads the update into the model and into `global_sync_model` |
| 8 | Locally update ϕc until H steps or timeout T, whichever comes first | the generic loop (`client/main.py`) and `SyncManager.should_sync`: either H (`--sync_mode sync`) or T (`--sync_mode async`), chosen at launch; there is no "whichever comes first" combination |
| 9 | Compute and send deltas δc := ϕc − ϕPS | `task.sync_payload` builds `global_sync_model - local` (= −δc), `ParameterClient.send_gradients` -> `ReceiveGradients` (RAVAN: `send_ravan_state` -> `ReceiveRavanState`) |
| 10 | If interrupted: request ϕPS from PS and restart local training | manual relaunch with `--restore_from_failure` -> `GetLatestModelState`; an interruption is not detected automatically |
| 11 | end for | the PS waits until every client of the round has sent (`--rpc_num_workers`), or, with `--round_timeout`, until the timer started by the round's first upload expires (#40) |
| 12 | ϕPS = ϕPS + η · (1/N) Σ δc | `ParameterServer.ReceiveGradients` -> `PretrainRounds.aggregate`: mean of the pseudo-gradients of the clients whose model version is current, SGD lr 1.0 (η = 1). Finetuning: mean per named parameter (`FinetuneRounds._apply_pseudo_gradients`) or mean of the RAVAN products (`aggregate_ravan_states`) |
| 13 | Restore and checkpoint global model θPS = θ(ϕPS) | the PS keeps the latest state in memory (`latest_model_state`, served by `GetLatestModelState`); the clients write `global_sync_model` to `sync-*.pt` with `--save_on_sync` |
| 15 | Output: global model θPS | the last `sync-*.pt` checkpoint of any client (the PS writes nothing to disk) |

## Protocol steps 1-6

The circled numbers of Figure 1 and Section III-B5. The `.proto` file carries the same mapping as comments.

| Step | Paper | RPCs and code |
|---|---|---|
| 1 | "Model initialization": the master client initializes Θ0 from a pretrained checkpoint or random weights | every client joins (`NegotiateInitialUpload`: rank, task type, adaptation, compression; the PS hands out a session); the bootstrap client (worker 0) builds the model (YAML `init_from`, e.g. `scratch` or `hf`); only worker 0 of PS rank 0 is told to upload |
| 2 | "Initial parameter upload": a single PushDelta call | `ReceiveInitialModel` (client stream): the state dict, parameter names, tied tensors and model arguments, no pickled module; PS rank 0 forwards Θ0 to the other parameter servers (`server/multi_ps.py`) |
| 3 | "Initial parameter distribution" through the StreamModel pipes | `SendInitialModel` (server stream) + `NotifyInitialModelReceived`; the PS moves from `INIT_SENDING` to `RECEIVING` once every client has acknowledged |
| 4 | "Periodical parameter synchronization": compute Δ, quantize it "based on the observed network link rate", send it; the PS de-quantizes, applies FedAvg and streams Θ back | cadence: `CheckSyncStatus` (`--sync_mode async`) or `--sync_steps` (`sync`); upload (PushDelta): `ReceiveGradients` / `ReceiveRavanState`; download (StreamModel): `SendUpdatedParameters` / `SendRavanUpdate` + `NotifyParametersReceived`; quantisation is static (`--payload_compression`) |
| 5 | "Client relaunch": re-authenticate with a one-time token | relaunch by hand with `--restore_from_failure`, which joins again (`NegotiateInitialUpload`, join kind `restore`) and gets a new session; the session token is not an authentication (insecure channels); after a PS restart, `--ps_reconnect` rejoins without a relaunch |
| 6 | "Latest parameter retrieval": fetch Θ, load the last optimizer states, resume | `GetLatestModelState` (server stream) + `NotifyModelStateReceived`; the model is loaded from the PS state; the optimizer is created anew (this path does not read the local checkpoint; `init_from: resume` does, see the last section) |

## Fine-tuning methods

The paper evaluates five distributed fine-tuning algorithms (Section III-C3). Three are on `main`:

| Paper | On `main` | Reparametrization ϕ / payload |
|---|---|---|
| "Federated LoRA-based fine-tuning" (a version of FedIT) | `adaptation: lora` | the LoRA adapters A, B (and the QA head for question answering): every parameter with `requires_grad`, as named pseudo-gradients |
| "Hybrid LoRA" | `adaptation: hybrid_lora` | after every sync, `hybrid_lora.lora_phase_iters` big steps (default 5) train the private adapters, then the backbone trains until the next sync; the payload is the parameters trainable at sync time, so with `--sync_steps` larger than `lora_phase_iters` the backbone is shared and the adapters stay local |
| "Multi-headed LoRA Adapters (RAVAN)" | `adaptation: ravan` | the heads Hi are the `lora_R_*` parameters with their scalings si; the clients send the products si · Ri (`ReceiveRavanState`), the PS returns their mean |
| "Zeroth-order federated fine-tuning" | no: archived branch `grpc-FedDisco` (tag `archive/grpc-FedDisco`) | ϕ = (s, g) |
| "Federated split learning (FSL-SAGE)" | no: separate repository [`ai-edge-institute/yr4-split-learning`](https://github.com/ai-edge-institute/yr4-split-learning) (F-server / S-server design outside Algorithm 1) | |

## Described in the paper, not on `main`

| Paper | Status on `main` | Tracked in |
|---|---|---|
| per-client data partitions ("their local datasets") | opt-in: YAML `data_shard: client` gives every client (and every FSDP rank) its own contiguous shard of one shared training file; the default `none` keeps the legacy splits (pretraining by FSDP rank only, finetuning by client only); separate per-site datasets are not modelled. With several parameter servers `data_shard: client` does not separate the clients of different servers: the shard index uses `--rpc_worker_rank`, which every PS counts from 0, so those clients read the same shards (no multi-PS client index yet) | #37 |
| one-time token on rejoin; "TLS encryption and access control" at the PS | not implemented: `grpc.insecure_channel` / `add_insecure_port`; the session of a join is a token that identifies it, not an authentication; trusted networks only | - |
| quantisation chosen from "the observed network link rate"; adaptive compression (IV-C) | static `--payload_compression` / `--quantization_mode` / `--use_low_precision` | - |
| restore "its last saved optimizer states" | `--restore_from_failure` loads the PS model only. `init_from: resume` restores the model, the optimizer state and the position in the data from the client's `ckpt.pt` for pretraining and for GPT-2 text-generation finetuning; it is refused at start-up for question answering and for LLaMA finetuning (`client/utils/startup.py`) | #36, #56 |
| micro-batch size and mixed precision "automatically adjusted" | set in the YAML (`batch_size`, `equivalent_batch_size`); bf16 under FSDP when supported | - |
| "Locally update ϕc until H steps or timeout T, whichever comes first" | one cadence per run (`--sync_mode`) | - |
| a "global learning rate η" | fixed at 1.0 | - |
| "immediate retransmission" on a communication error | no call is retried; every call has a deadline and a failure ends the client with one line, or, with `--ps_reconnect`, the client rejoins the restarted PS | - |
| zeroth-order fine-tuning | archived branch `grpc-FedDisco` (tag `archive/grpc-FedDisco`) | - |
| FSL-SAGE | repository `ai-edge-institute/yr4-split-learning` | - |
| DiLoCo and FedNova baselines (Section III-C2, Figure 5) | tag `archive/ton-experiment` | - |
| elastic membership, frontier-scale models, federated alignment / RLHF, differential privacy, Byzantine robustness, incentive design (Section IV) | research directions; not implemented | - |
