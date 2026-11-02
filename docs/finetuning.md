# Finetuning (LoRA, RAVAN, hybrid LoRA)

Parameter-efficient finetuning of GPT-2 or LLaMA across sites, the position paper's Paradigm 2 (federated
fine-tuning): every client (site) trains adapters on its share of the data, a parameter server averages them at
every global sync. The code is the finetuning task of the modular client (`client/tasks/finetune/`, see
"Finetuning task" in `docs/architecture.md`) and the parameter server started with `--task_type finetune` (`FinetuneRounds` in
`server/parameter_server.py`).

| Paper (Section III-C3) | Here |
|---|---|
| "Federated LoRA-based fine-tuning" (a version of FedIT) | `adaptation: lora` |
| "Hybrid LoRA" | `adaptation: hybrid_lora` |
| "Multi-headed LoRA Adapters (RAVAN)" | `adaptation: ravan` |
| "Zeroth-order federated fine-tuning" | not on `main`: archived branch `grpc-FedDisco` (tag `archive/grpc-FedDisco`) |
| "Federated split learning (FSL-SAGE)" | not in this repository: [`ai-edge-institute/yr4-split-learning`](https://github.com/ai-edge-institute/yr4-split-learning) |

The paper's terms are mapped to the code in `docs/paper-mapping.md`.

## Quick start (one PS, two clients, one machine)

```bash
# data: SQuAD tokenised for GPT-2, client/data/squad/{train,val}_gpt2.bin (tensors, about 190 MB)
python client/data/squad/prepare.py

# parameter server (CPU)
CUDA_VISIBLE_DEVICES= python -m server.parameter_server --task_type finetune --adaptation lora \
    --rpc_master_port 4242 --rpc_num_workers 2 --sync_seconds 60 --sync_mode sync &

# clients (one per site / card)
for r in 0 1; do
  CUDA_VISIBLE_DEVICES=$r python -m client.main --config client/config/question_answering.yaml \
      --rpc_master_addr localhost --rpc_master_port 4242 --rpc_num_workers 2 --rpc_worker_rank $r \
      --sync_mode sync --sync_steps 100 --save_on_sync &
done
```

Outputs go to `runs/<run_name>/{logs,ckpt/rank<N>,artifacts/rank<N>}` (`--runs_root`, `--run_name`), the PS
log to `runs_ps/<port>/parameter_server.log`. Text generation with the GPT-2 weights
(`client/config/quick_test_config.yaml`) reads GPT-2 BPE tokens: `python client/data/openwebtext_gpt/prepare.py`
(about 18 GB); see "YAML keys" for which data fits which model.

## YAML keys

| Key | Values | Default |
|---|---|---|
| `task_type` | `finetune` | `pretrain` |
| `finetune_task` (old key: `task`) | `text_generation`, `question_answering` | `text_generation` |
| `adaptation` | `lora`, `ravan`, `hybrid_lora`, or a mapping (below) | unset: the `ADAPTATION_METHOD` environment variable (deprecated), else `lora` |
| `adaptation.method` | as above | `lora` |
| `adaptation.r`, `lora_alpha`, `lora_dropout` | adapter rank, scaling numerator, dropout | 8, 32, 0.1 |
| `adaptation.target_modules` | module names (full paths or suffixes) | by model and task (below) |
| `adaptation.ravan_num_heads`, `ravan_b_var`, `ravan_r_var`, `ravan_a_var`, `ravan_init_scheme` | RAVAN settings | 4, 0.0, 0.02, 0.02, `random_normal` |
| `hybrid_lora.lora_phase_iters` | big steps of the LoRA phase after every sync | 5 |
| `init_from` | `hf` (Hugging Face weights; `gpt2` and `pretrain` are older spellings of `hf`), `scratch`, `resume` (GPT-2 text generation only, below) | `scratch` |
| `model.name` | `gpt2`, `llama_1b`, `llama_8b` | `gpt2` |
| `hf_model_id` | Hugging Face id or local snapshot directory for `init_from: hf` | by `model.name` (`gpt2`, `meta-llama/Llama-3.2-1B`, `meta-llama/Llama-3.1-8B`) |

`adaptation`, `hybrid_lora` and `hf_model_id` are refused unless `task_type` is `finetune`. `init_from: resume`
(the run directory's `ckpt.pt`) works for GPT-2 text generation with every adapter; question answering and LLaMA
finetuning refuse it at start-up (`client/utils/startup.py`): start them from `hf`.

| Model / task | `init_from` | Model class | Default target modules |
|---|---|---|---|
| GPT-2, text generation | `hf` | `client/model/gpt2.py` `GPT` with the GPT-2 weights (1024 positions, not cropped); reads GPT-2 BPE ids | `attn.c_attn attn.c_proj mlp.c_fc mlp.c_proj` |
| GPT-2, question answering | `hf` (`scratch` = old spelling) | `GPT2ForQuestionAnswering` | the attention / MLP projections (auto-detected); the QA head trains too |
| LLaMA, text generation | `hf` | `client/model/llama.py` (`LlamaForCausalLM`), `meta-llama/Llama-3.2-1B` / `Llama-3.1-8B` | `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` |
| LLaMA, question answering | `hf` | `LlamaForQuestionAnswering` | as above; QA data for the LLaMA tokenizer is not prepared by `client/data/squad/prepare.py` |

Text generation reads `client/data/<dataset>/{train,val}.bin`, token ids of the model's tokenizer (uint16 for
GPT-2, uint32 for LLaMA). With `init_from: hf` they must come from the tokenizer of those weights: GPT-2 BPE for
GPT-2 (`client/data/openwebtext_gpt`), the LLaMA tokenizer for LLaMA (`client/data/openwebtext_llama`). The
character-level `shakespeare_char` (65 ids) fits only a GPT trained from scratch (`init_from: scratch`, the baby GPT
of `client/config/finetune_shakespeare_char.yaml`): the GPT-2 weights would read its ids as GPT-2 tokens
(punctuation and single letters), and `client.sample` decodes every sampled id outside the 65 characters to
U+FFFD. Question answering reads `client/data/<dataset>/{train,val}_<model>.bin`.
The training data are split by `data_shard`: `none` (default) across the RPC workers (`--rpc_worker_rank` of
`--rpc_num_workers`), `client` into the global shard `rpc_worker_rank * world_size + rank` of
`rpc_num_workers * world_size` (disjoint across clients and FSDP ranks, `client/utils/data_shard.py`). The
validation data are split across the RPC workers in both modes.

Seeds: a finetuning process seeds the model and the data order with `4096 * rpc_worker_rank + dist_rank` only;
`--seed` and `GDLT_SEED` are ignored, except for the data seed of a client started with `--restore_from_failure`
(`FinetuneTask.seed_term`), so the seeds are the same in every run, with or without `--seed`.

## Parameter server

`python -m server.parameter_server --task_type finetune [--adaptation lora|ravan|hybrid_lora] [--sync_mode async|sync]`

- A client joins with its task type and adaptation; the PS refuses a pretraining client, and, when it was started
  with `--adaptation`, a client with another adaptation.
- `--sync_mode sync` with clients started with `--sync_mode sync --sync_steps N`: every client syncs after N
  big steps (the paper's local steps H) and the PS answers once every client has sent (deterministic); an update
  request waits at most `--round_wait` seconds (default 600) for its round, then the PS logs a warning with the
  missing workers and sends the current state (the client's next upload replaces its pending one). `async`
  (default): the clients ask the PS every big step; it triggers a sync every `--sync_seconds` seconds (the
  paper's interval T; with two or more clients the first one to ask gets the trigger).
- `--sync_steps` (client) and `--sync_seconds` (PS) were both called `--sync_interval`; the old name still works
  on both sides.
- The multi-PS flags (`--num_ps`, ...) are refused with `--task_type finetune`.

## What is synchronised

- lora (FedIT): the adapters (and the QA head): each client sends `global - local` per parameter with
  `requires_grad` (the pseudo-gradient, the paper's delta with the opposite sign), the PS averages them per
  parameter (new global value = mean of the clients' values).
- hybrid_lora: as lora, for the parameters of the current phase (LoRA phase: adapters; LLM phase: backbone).
  With `--sync_steps` larger than `hybrid_lora.lora_phase_iters` a sync falls in the LLM phase, so the backbone
  is shared and the adapters stay private, as in the paper.
  A hybrid LoRA checkpoint holds both optimizers (LoRA and LLM), the phase and the big steps since the last sync
  (`hybrid_lora`); `init_from: resume` restores all three, so the resumed run continues in the phase it stopped in
  (a sync checkpoint resumes at the start of the LoRA phase that follows every sync). A checkpoint of an older
  version holds only the optimizer of the phase that was active: it is loaded into the optimizer whose parameter
  groups it fits, the other one starts fresh (logged).
- ravan: the products `s_i * R_i` (the paper's heads H_i are the `lora_R_` parameters); the PS averages them; each client loads the mean into R and resets the
  scaling to 1.
- What comes back (lora, hybrid_lora): the PS sends the global values of the parameters the round's uploads named
  (LoRA: the adapters and the QA head; hybrid LoRA: the parameters of the current phase) with the model version,
  not its whole global state, and each client loads exactly the parameters it uploaded (a missing one is an
  error). For GPT-2 124M a LoRA round moves about 4.5 MB each way instead of 4.5 MB up and 479 MB (QA) or 627 MB
  (text generation) down. The whole global state still travels for the initial model and for
  `--restore_from_failure`.

## Evaluation and telemetry

Every `eval_interval` iterations: validation loss on `eval_iters` batches (question answering adds `val f1` and
`val em`), a test-accuracy pass over the whole validation split, the line `EPOCH ... | Val: ... | Test Acc: ...`.
With `--enable_stats_upload` (and `GDLT_INFLUX_URL/ORG/TOKEN/BUCKET`) the client uploads telemetry contract v2.1
(`docs/telemetry.md`: measurement `backbone`, tags `task=finetune`, `method=<adaptation>`; `eval_f1`, `eval_em`
for question answering); the finetuning PS writes its per-round points with `--enable_stats_upload --run_name
<run>`. `VIS_LEGACY_MEASUREMENT=1` adds the v1 measurement `finetuning` (`f1_val`, `em_val`).
`VIS_INFLUX_MEASUREMENT` is not read any more; the site launchers (`scripts/finetune/sites/`) share the run tag
`GDLT_RUN_NAME` and give each client its run directory with `--run_name_suffix`.

## FSDP

`torchrun --nproc_per_node K -m client.main ...` wraps the model with `use_orig_params=True` and bf16 mixed
precision; the sync payload is computed from the full state dict and the update is loaded with the
distributed-checkpoint broadcast; QA F1 / EM are all-reduced over the ranks. The RAVAN scalings become 1-element
tensors under FSDP (FSDP refuses scalar parameters).

| Adapter | Single process | torchrun / FSDP |
|---|---|---|
| lora | yes | yes (P3 gate E8a: GPT-2 QA; E9a: Llama-3.2-1B, nproc 1) |
| ravan | yes | GPT-2: yes (E8b, nproc 1). LLaMA: refused at start-up: with the trainable tied embedding / lm_head, torch 2.5 FSDP (use_orig_params, bf16) fails in the first forward after an optimizer step (bf16 gradient assigned to an fp32 parameter in `_use_sharded_grad_views`); run it as one process per client |
| hybrid_lora | yes | refused at start-up (it toggles `requires_grad` between parameter groups, which has not been validated with FSDP) |

Only one rank per client has been run (nproc 1). The two refusals come from `check_startup`
(`client/utils/startup.py`), before the client joins the parameter server, so nothing is uploaded.

## Scripts

`scripts/finetune/`: `run_worker.sh <rank> <ps_port> [num_workers] [config]` (one QA client), `quick_test.sh`,
`compare_qna_methods.sh` (LoRA vs RAVAN on SQuAD), `train-ravan.sh` (RAVAN on the baby GPT,
`client/config/finetune_shakespeare_char.yaml`), `sites/` (the four-site hybrid-LoRA demo, `.env.example`;
`sites/test_local.sh` runs it on one machine through `make test_local_pipeline_begin`). Per-run settings that the old client read from the
environment (`ADAPTATION_METHOD`, `NUM_EPOCHS`, `ALWAYS_SAVE_CHECKPOINT`, `RUN_TAG`) are now YAML keys written by
`scripts/finetune/make_config.py` and `--run_name`.

## Equivalence scenarios

`scripts/dev/equiv/scenarios/`: Q8 (LoRA QA), Q8b (LoRA text generation), Q9 (RAVAN), Q10 (hybrid LoRA); E8a/E8b
(LoRA / RAVAN on GPT-2 SQuAD under torchrun nproc 1), E8c (hybrid LoRA, single process), E9a (Llama-3.2-1B(-Instruct)
LoRA under torchrun) and E9b (RAVAN, single process) on tiny-shakespeare tokenised with the Llama tokenizer
(`scripts/dev/equiv/prepare_shakespeare_llama.py`); two cards each. See `docs/validation.md`. Q8b, Q9 and Q10 feed the
character-level shakespeare to the GPT-2 weights on purpose: they compare the mechanics of two code versions, not
the quality of the text.
