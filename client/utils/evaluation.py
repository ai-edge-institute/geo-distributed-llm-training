"""Loss and validation loss of both tasks (one implementation; survey finding 14).

``model_loss`` is the one GPT-2 / LLaMA / question-answering loss dispatch; ``estimate_loss`` the one
validation loop (tqdm bars, the ``Validation Loss: x.xxxx`` print, the all-reduce over the FSDP ranks), with
the question-answering span metrics of the finetuning task. Pretraining uses the same functions; its batches
are ``(X, Y)`` pairs, so the question-answering branches never apply to it.
"""

import os

import torch
import torch.distributed as dist
from tqdm import tqdm

from client.utils.config import FinetuneTaskEnum, ModelTypeEnum, TaskTypeEnum, is_llama


def is_question_answering(config):
    """Whether ``config`` is a question-answering finetuning run (dict batches, ``model(**batch)``)."""
    return config.task_type == TaskTypeEnum.finetune and config.finetune_task == FinetuneTaskEnum.question_answering


def batch_to(batch, device, non_blocking):
    """Move a batch ((X, Y) or a dict of tensors) to ``device``."""
    if isinstance(batch, dict):
        if non_blocking:
            return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        return {k: v.to(device) for k, v in batch.items()}
    X, Y = batch
    if non_blocking:
        return X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
    return X.to(device), Y.to(device)


def model_loss(model, batch, config):
    """``(loss, outputs)`` of one batch: GPT-2 ``model(X, Y)`` (outputs = logits), LLaMA
    ``model(input_ids=X, labels=X)`` (the model shifts the labels), question answering ``model(**batch)``.
    An unknown model name raises ``ValueError``."""
    if is_question_answering(config):
        outputs = model(**batch)
        return outputs.loss, outputs
    X, Y = batch
    if config.model.name == ModelTypeEnum.gpt2:
        logits, loss = model(X, Y)
        return loss, logits
    if is_llama(config):
        # For Hugging Face's CausalLM, clone the input IDs to labels as the model internally handles the shift by one operation.
        outputs = model(input_ids=X, labels=X.clone())
        return outputs.loss, outputs
    raise ValueError(f"Unknown model type: {config.model.name}")


def qa_span_metrics(outputs, batch):
    """
    Token-span exact match and F1 for extractive QA (SQuAD-style start/end positions).

    The predicted span is [min(argmax start, argmax end), max(...)]; EM requires both
    boundaries to match the gold span, F1 is the token-overlap F1 between the spans.
    Returns (exact_match_sum, f1_sum, num_examples) for the batch.
    """
    pred_s_raw = outputs.start_logits.argmax(dim=-1)
    pred_e_raw = outputs.end_logits.argmax(dim=-1)
    s = torch.minimum(pred_s_raw, pred_e_raw)
    e = torch.maximum(pred_s_raw, pred_e_raw)

    gold_s = batch["start_positions"]
    gold_e = batch["end_positions"]

    em = ((s == gold_s) & (e == gold_e)).float()

    overlap = (torch.minimum(e, gold_e) - torch.maximum(s, gold_s) + 1).clamp(min=0)
    pred_len = (e - s + 1).clamp(min=1)
    gold_len = (gold_e - gold_s + 1).clamp(min=1)
    prec = overlap / pred_len
    rec = overlap / gold_len
    f1 = (2 * prec * rec) / (prec + rec).clamp(min=1e-8)

    return em.sum().item(), f1.sum().item(), s.size(0)


@torch.no_grad()
def estimate_loss(model, eval_iters, config, val_dataloader, dist_training, qa_metrics=None):
    """Mean validation loss over eval_iters batches (-1: the whole loader), printed as ``Validation Loss``.

    Under torchrun the per-rank sums are all-reduced and rank 0 prints. For question answering pass a dict
    as qa_metrics: it is filled with 'f1' and 'exact_match' (percentages) computed on the same batches.
    """
    model.eval()
    eval_iters = len(val_dataloader) if eval_iters == -1 else eval_iters
    device_type = "cuda" if "cuda" in config.device else "cpu"
    losses = torch.zeros(3).to(config.device)
    qa = is_question_answering(config) and qa_metrics is not None

    if dist_training:
        local_rank = int(os.environ.get("LOCAL_RANK", -1))
        rank = int(os.environ.get("RANK", -1))
        world_size = int(os.environ.get("WORLD_SIZE", -1))

        assert (
            local_rank != -1 and rank != -1 and world_size != -1
        ), "Rank information not found"

        if rank == 0:
            inner_pbar = tqdm(range(eval_iters), colour="green", desc="Validation Epoch")

        if qa:
            qa_sums = torch.zeros(3, dtype=torch.float64, device=config.device)  # em, f1, examples
        with torch.no_grad():
            for batch_idx, batch in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break
                assert device_type == "cuda", "Distributed training should be done on GPU"

                # pinned batches go to the GPU asynchronously (non_blocking=True)
                batch = batch_to(batch, config.device, non_blocking=True)
                loss, outputs = model_loss(model, batch, config)
                if qa:
                    b_em, b_f1, b_n = qa_span_metrics(outputs, batch)
                    qa_sums += torch.tensor([b_em, b_f1, b_n], dtype=torch.float64, device=config.device)
                losses[0] += loss.item()  # summing up batch loss
                losses[1] += 1  # count steps

                if rank == 0:
                    inner_pbar.update(1)

        dist.all_reduce(losses, op=dist.ReduceOp.SUM)  # sum the losses across all processes
        val_loss = losses[0] / losses[1]
        if qa:
            # the FSDP ranks of one client see the same validation batches; the sums are averaged over ranks
            dist.all_reduce(qa_sums, op=dist.ReduceOp.SUM)
            em_sum, f1_sum, n_qa = qa_sums.tolist()
            qa_metrics["exact_match"] = 100.0 * em_sum / max(n_qa, 1)
            qa_metrics["f1"] = 100.0 * f1_sum / max(n_qa, 1)
        if rank == 0:
            inner_pbar.close()
            print(f"Validation Loss: {val_loss:.4f}")
    else:
        inner_pbar = tqdm(range(eval_iters), colour="green", desc="Validation Epoch")
        em_sum, f1_sum, n_qa = 0.0, 0.0, 0
        with torch.no_grad():
            for batch_idx, batch in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break

                batch = batch_to(batch, config.device, non_blocking=(device_type == "cuda"))
                loss, outputs = model_loss(model, batch, config)
                if qa:
                    b_em, b_f1, b_n = qa_span_metrics(outputs, batch)
                    em_sum += b_em
                    f1_sum += b_f1
                    n_qa += b_n

                losses[0] += loss.item()  # summing up batch loss
                losses[1] += 1  # count steps
                inner_pbar.update(1)

        val_loss = losses[0] / losses[1]
        inner_pbar.close()
        print(f"Validation Loss: {val_loss:.4f}")
        if qa:
            qa_metrics["exact_match"] = 100.0 * em_sum / max(n_qa, 1)
            qa_metrics["f1"] = 100.0 * f1_sum / max(n_qa, 1)

    model.train()
    return val_loss
