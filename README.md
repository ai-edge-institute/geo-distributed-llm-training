# Geo-distributed LLM training (GDLT)

GDLT trains and finetunes language models across sites that are far apart. Every site runs a client on its own
GPUs; the clients train locally and, every few optimizer steps or minutes, send a pseudo-gradient over gRPC to a
parameter server, which averages them and sends the new global model back. Federated pretraining (every parameter
is synchronised) and parameter-efficient federated fine-tuning (LoRA, RAVAN, hybrid LoRA: only the adapters are
synchronised) run on this one set of building blocks. It is the system of the position paper "Democratizing LLM
Training with the Edge: Challenges, Systems, and the Road Ahead" (arXiv:2610.32215, 2026).

[![CI](https://img.shields.io/github/actions/workflow/status/ai-edge-institute/geo-distributed-llm-training/ci.yml?branch=main)](https://github.com/ai-edge-institute/geo-distributed-llm-training/actions/workflows/ci.yml)
![Python 3.10](https://img.shields.io/badge/python-3.10-blue)
[![arXiv](https://img.shields.io/badge/arXiv-2610.32215-b31b1b)](https://arxiv.org/abs/2610.32215)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/topology-dark.svg">
  <img alt="Two sites, each a client, send pseudo-gradients to a parameter server over gRPC and load the global model it sends back; a second parameter server and InfluxDB with Grafana are optional." src="images/topology-light.svg">
</picture>

*Each site trains locally and exchanges pseudo-gradients and the global model with the parameter server.*

## Quick start

Install Python 3.10 and the pinned packages
(`pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124`, then
`pip install -r requirements.txt`; [details](docs/usage.md#install)). From the repository root, the baby GPT-2
(one layer, 3.3 M parameters), one parameter server and one client:

```bash
python client/data/shakespeare_char/prepare.py   # tiny-shakespeare as character ids, about 1 MB

# the parameter server (the CPU is enough), in the background
CUDA_VISIBLE_DEVICES= python -m server.parameter_server --rpc_master_port 4242 --rpc_num_workers 1 &

# one client on card 0: synchronise every 5 optimizer steps, stop after 3 rounds
CUDA_VISIBLE_DEVICES=0 python -m client.main --config client/config/shakespear_char.yaml \
    --rpc_master_addr localhost --rpc_master_port 4242 --rpc_num_workers 1 --rpc_worker_rank 0 \
    --sync_mode sync --sync_steps 5 --max_sync_rounds 3 --save_on_sync

kill %1                                          # stop the parameter server
```

What you just ran: the client uploaded its freshly initialised model as the initial global model, trained 20
iterations per round (5 optimizer steps of 4 micro-batches) and three times sent its pseudo-gradient to the
parameter server and loaded the averaged model back. The client's log and its sync checkpoints are in
`runs/shakespear_char/` (versions 0 to 2; the checkpoint of the last round is not written), the server's log is
`runs_ps/4242/parameter_server.log`.

Without a GPU: copy `client/config/shakespear_char.yaml`, add the line `device: cpu` to the copy, and run the client
command with `CUDA_VISIBLE_DEVICES=` and `--config <the copy>` (the CI runs this model on the CPU).

## The two paradigms

| | Paradigm 1: federated pretraining | Paradigm 2: federated fine-tuning |
|---|---|---|
| YAML | `task_type: pretrain` (the default) | `task_type: finetune`, `adaptation: lora \| ravan \| hybrid_lora`, `finetune_task: text_generation \| question_answering` |
| What crosses the wire | the pseudo-gradient of every parameter up, the whole global model down | the pseudo-gradients of the trained parameters up (LoRA: adapters and task head; hybrid LoRA: the current phase), their global values down; RAVAN: the head products up, their mean down |
| Parameter server | `--task_type pretrain` (`PretrainRounds`): mean of the pseudo-gradients applied with SGD at learning rate 1 (FedAvg); several servers all-reduce; payload compression | `--task_type finetune` (`FinetuneRounds`): mean per named parameter, or of the RAVAN products; `--sync_mode sync \| async` |
| Models and data | GPT-2 (nanoGPT, 124M by default) and LLaMA (Llama-3.2-1B, Llama-3.1-8B) on OpenWebText or any token file, FSDP under `torchrun` | GPT-2 or LLaMA from the Hugging Face weights; SQuAD question answering or text generation |
| Read on | [`docs/usage.md`](docs/usage.md#pretraining), [`docs/architecture.md`](docs/architecture.md) | [`docs/finetuning.md`](docs/finetuning.md) |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/paradigms-dark.svg">
  <img alt="Pretraining sends the pseudo-gradient of every parameter and gets the whole model back; fine-tuning sends the pseudo-gradients of the adapters and gets their global values back; both share the training loop, the protocol, recovery, checkpoints and telemetry." src="images/paradigms-light.svg">
</picture>

## Choose your run

| Run | Start with | More |
|---|---|---|
| GPT-2 pretraining on OpenWebText, FSDP | `scripts/ps/run_ps.sh 1 600` on the server host, `scripts/pretrain/run_openwebtext.sh <ps-host> 0,1` at the site (data: `python client/data/openwebtext_gpt/prepare.py`) | [Pretraining](docs/usage.md#pretraining) |
| LoRA finetuning on SQuAD, two clients | server `--task_type finetune --adaptation lora --rpc_num_workers 2 --sync_mode sync`; clients `--config client/config/question_answering.yaml --rpc_num_workers 2 --rpc_worker_rank <r> --sync_mode sync --sync_steps 100` | [Finetuning](docs/finetuning.md#quick-start-one-ps-two-clients-one-machine) |
| Two parameter servers | `--num_ps 2 --ps_rank <k> --ps_sync_interval 1 --dist_master_addr <ps0-host>` on each server; each serves its own clients | [Several parameter servers](docs/usage.md#several-parameter-servers) |
| Payload compression | `--payload_compression quant_huffman --quantization_mode minmax_uint8` on the clients and the server | [Payload compression](docs/usage.md#payload-compression) |
| Telemetry | `docker compose up -d influxdb grafana`; `GDLT_INFLUX_URL`, `_ORG`, `_TOKEN`, `_BUCKET` in the environment; `--enable_stats_upload` on the clients and the server | [Telemetry](docs/usage.md#telemetry) |
| Fault recovery | `--restore_from_failure` (a relaunched client), server `--round_timeout SEC` (stragglers) and `--ack_timeout SEC` (silent clients, default 600), client `--ps_reconnect SEC` (a restarted server) | [Fault recovery](docs/usage.md#fault-recovery) |

## How a round works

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

Every client joins once; the server checks its rank, task type, adaptation and compression. Worker 0 uploads its
freshly built model as the initial global model, the others download it. Each client trains for H big steps
(`--sync_steps`) or until the server says T seconds (`--sync_seconds`) have passed, then uploads its pseudo-gradient
with the model version it is based on. When all clients of the round have sent, the server applies the mean with
SGD at learning rate 1 and sends the new model back; every client loads it and acknowledges. With `--round_timeout`
the server aggregates what arrived when the round's timer expires and discards the late, older-version uploads. A
client that does not acknowledge within `--ack_timeout` is dropped, and the later rounds go on without it.

## Concepts

| Term | Meaning |
|---|---|
| client (site) | one `python -m client.main` process, or one `torchrun` group on one node; `--rpc_worker_rank` is its index among the `--rpc_num_workers` clients of its parameter server |
| parameter server | `python -m server.parameter_server`: holds the global model and its version and averages what the clients send; several servers have a `--ps_rank` and all-reduce their models |
| pseudo-gradient | `global - local` per synchronised parameter, the paper's delta with the opposite sign; the server applies the mean with SGD at learning rate 1, so the new global model is the mean of the local models |
| big step | one optimizer step after gradient accumulation up to `equivalent_batch_size`; the paper's local step |
| round | one upload, aggregation and download; `--max_sync_rounds` bounds them |
| `--sync_steps` / `--sync_seconds` | the two cadences: every H big steps (client `--sync_mode sync --sync_steps H`), or every T seconds of wall clock (client `--sync_mode async`, server `--sync_seconds T`) |

[`docs/paper-mapping.md`](docs/paper-mapping.md) maps every term, section, Algorithm 1 and the protocol steps of
the paper to the code.

## Repository map

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/repository-dark.svg">
  <img alt="client/ (entry point, sync manager, tasks, gRPC client) and server/ (parameter server, multi-PS all-reduce) both import shared/ (protocol, compression, chunk size); scripts/ holds the launchers and the harness; blue outlines mark the extension points." src="images/repository-light.svg">
</picture>

```
client/        what every site runs (python -m client.main): training loop, tasks, models, data, configs
server/        what each parameter server runs (python -m server.parameter_server), for both paradigms
shared/        what both import: the gRPC protocol (.proto and stubs), payload compression, chunk size
scripts/       how runs are started and checked: launchers, the harness (dev/equiv/), the CI steps (ci/)
docs/          the documentation listed below
tests/         the golden the CPU CI compares against (tests/golden/Q1c)
images/        the figures of this README and of docs/
third_party/   the licences of code that came from other projects
```

### Where to plug in

- **A task or paradigm**: implement `BaseTask` (`client/tasks/base_task.py`: data, model, loss, evaluation,
  `sync_payload`, `apply_sync`, hooks) and return it from `create_task` in `client/main.py`.
- **An aggregation rule**: a round strategy next to `PretrainRounds` / `FinetuneRounds` in
  `server/parameter_server.py` (`decode_gradients`, `aggregate`, `encode_result`, ...), chosen by `--task_type`.
- **A payload encoding**: `PayloadCodec` in `shared/compression/compression.py` (`encode_gradients`,
  `decode_gradients`, `encode_state`, `decode_state`), a new mode of `--payload_compression`.
- **A test**: a harness scenario `scripts/dev/equiv/scenarios/<ID>.sh`, modelled on the closest one
  ([`docs/validation.md`](docs/validation.md)).

## Configuration and flags

A run is one YAML file plus the flags of what differs between sites. The keys used most:

| YAML key | Meaning |
|---|---|
| `task_type` | `pretrain` (default) or `finetune` |
| `adaptation`, `finetune_task` | finetuning: `lora`, `ravan` or `hybrid_lora`; `text_generation` or `question_answering` |
| `model.name` | `gpt2` (default; its size from `model.n_layer`, `n_head`, `n_embd`, `block_size`), `llama_1b`, `llama_8b` |
| `init_from` | `scratch` (default), `hf` (the Hugging Face weights), `resume` (the run directory's `ckpt.pt`) |
| `dataset` | directory under `client/data/` with the prepared token files |
| `batch_size`, `equivalent_batch_size` | micro-batch per process; one big step accumulates up to the equivalent batch |
| `data_shard` | `none` (default) or `client`: every client and FSDP rank trains on its own shard |
| `eval_interval`, `max_checkpoints` | iterations between evaluations (and regular checkpoints); checkpoints kept of each kind |

| Flag | Meaning |
|---|---|
| `--rpc_master_addr`, `--rpc_master_port` | where the parameter server listens (client; the server takes the port) |
| `--rpc_num_workers`, `--rpc_worker_rank` | clients per parameter server, and this client's index among them |
| `--sync_mode`, `--sync_steps` | `sync`: every N big steps; `async` (default): when the server's `--sync_seconds` have passed |
| `--max_sync_rounds` | stop after M rounds (default -1: run the epochs) |
| `--save_on_sync` | a checkpoint at every round |
| `--seed`, `--deterministic` | repeatable runs |

Every key and flag, the run directories, checkpoints and resume: [`docs/usage.md`](docs/usage.md).

## Validation and CI

Every change to the training path is checked with the equivalence harness (`scripts/dev/equiv/`): a scenario (a
fixed topology, YAML and seed) runs at any git ref and is compared with a golden recorded before the change, under
a tolerance profile (`cpu` bit-exact, `gpu`, `fsdp`, `fedavg`, `feature`). Q-tier scenarios run in minutes on a
CPU or one GPU, E-tier scenarios run the real models on up to three GPUs. The CI (GitHub Actions, no GPU) runs
`bash -n` on every script, the repository hygiene scan, the freshness check of the gRPC stubs and scenario Q1c on
the CPU against the committed golden `tests/golden/Q1c`. See [`docs/validation.md`](docs/validation.md), and
[`CONTRIBUTING.md`](CONTRIBUTING.md) for what a pull request has to show.

## Documentation

| File | Content |
|---|---|
| [`docs/usage.md`](docs/usage.md) | install and data, launch commands, every flag and YAML key, run directories, checkpoints, resume, launchers |
| [`docs/architecture.md`](docs/architecture.md) | components, data and control flow, protocol, tasks, parameter servers, compression |
| [`docs/paper-mapping.md`](docs/paper-mapping.md) | the position paper's terms, sections, Algorithm 1 and protocol steps mapped to the code; what the paper describes and `main` does not implement |
| [`docs/finetuning.md`](docs/finetuning.md) | LoRA, RAVAN, hybrid LoRA: YAML keys, launch, what is synchronised, FSDP status |
| [`docs/telemetry.md`](docs/telemetry.md) | telemetry contract v2.1: tags, metric types, units, cadence, parameter-server metrics |
| [`docs/validation.md`](docs/validation.md) | equivalence harness, scenarios, tolerance profiles, goldens, phase-gate records |
| [`docs/history.md`](docs/history.md) | how the branches of 2024 and 2025 became this `main` |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | branches, validation protocol, attribution |

## Citation

Cite the position paper:

```bibtex
@article{luo2026democratizing,
  title   = {Democratizing {LLM} Training with the Edge: Challenges, Systems, and the Road Ahead},
  author  = {Luo, Ziyue and Cai, Jiaxuan and LeDenmat, Cedric and Nair, Srijith and Nourzad, Fatemeh and
             Krishnan, Rohith and Wu, Qinhang and Zhang, Jifan and Lee, Sungjae and Li, Zhe and Qiu, Peiwen and
             Shah, Siddharth and Sharma, Rishabh and Srinivasan, Sundararajan and Xia, Yinglun and Zheng, Xue and
             Liu, Zidong and Ying, Bicheng and Chowdhury, Kaushik and Joshi, Gauri and Liang, Yingbin and
             Nowak, Robert and Parthasarathy, Srinivasan and Prakash, Saurav and Ravindran, Balaraman and
             Shakkottai, Sanjay and Shroff, Ness B. and Yang, Haibo and Yener, Aylin and Liu, Jia},
  journal = {arXiv preprint arXiv:2610.32215},
  year    = {2026}
}
```

[`CITATION.cff`](CITATION.cff) carries the same reference for GitHub's "Cite this repository".

## Licence and acknowledgements

The repository is distributed under the [Business Source License 1.1](LICENSE) (SPDX `BUSL-1.1`): you may copy,
modify, redistribute and make non-production use of the code, and the Additional Use Grant allows production use
for non-commercial academic research and teaching; other production use needs a commercial licence from the
Licensor, The Ohio State University on behalf of the AI-EDGE Institute (ai-edge@osu.edu). Four years after a
version is published it becomes available under the Apache License 2.0, the Change License. Code that came from other
projects keeps its own licence (nanoGPT, the Colosseum container definition, pytorch/examples); the notices are
under `third_party/` ([`third_party/README.md`](third_party/README.md)). The 2025 experiments are tagged `pretraining_y2025_v1.0`,
`ravan_y2025_v1.0`, `hybrid_lora_y2025_v1.0` and `compression_y2025_v1.0`. The pretraining and finetuning
branches of every contributor were merged with each original commit kept in the history, so `git log` credits
their authors; [`docs/history.md`](docs/history.md) tells how the branches came together. The work was supported by
the NSF AI Institute for Future Edge Networks and Distributed Intelligence (AI-EDGE) at The Ohio State University.
