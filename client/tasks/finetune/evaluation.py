"""Evaluation of the finetuning task (issue #12, 3b.2): validation loss, QA exact match / F1, the test
accuracy pass and the epoch summary line.

Carried over from the finetuning branch (``estimate_loss`` of its ``client/train.py``; ``qa_span_metrics``,
``calculate_test_accuracy``, ``log_epoch_metrics`` of its ``client/utils/training_utils.py``). The
single-process path is unchanged; the FSDP path computes the loss of every model family (the branch
called the GPT-2 signature only).
"""

import os

import torch
import torch.distributed as dist
from tqdm import tqdm

from client.utils.config import FinetuneTaskEnum, ModelTypeEnum


def is_llama_model(config):
    return config.model.name in (ModelTypeEnum.llama_1b, ModelTypeEnum.llama_8b)


def batch_to(batch, device, non_blocking):
    """Move a finetuning batch ((X, Y) or a dict of tensors) to ``device``."""
    if isinstance(batch, dict):
        if non_blocking:
            return {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        return {k: v.to(device) for k, v in batch.items()}
    X, Y = batch
    if non_blocking:
        return X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
    return X.to(device), Y.to(device)


def model_loss(model, batch, config):
    """``(loss, outputs)`` of one batch: GPT-2 text generation ``model(X, Y)``, LLaMA text generation
    ``model(input_ids=X, labels=X)`` (the model shifts the labels), question answering ``model(**batch)``."""
    if config.finetune_task == FinetuneTaskEnum.question_answering:
        outputs = model(**batch)
        return outputs.loss, outputs
    X, Y = batch
    if is_llama_model(config):
        # For Hugging Face's CausalLM, clone the input IDs to labels as the model internally handles the shift by one operation.
        outputs = model(input_ids=X, labels=X.clone())
        return outputs.loss, outputs
    logits, loss = model(X, Y)
    return loss, logits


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
    """Mean validation loss over eval_iters batches.

    For question answering (single-process path) pass a dict as qa_metrics: it is filled
    with 'f1' and 'exact_match' (percentages) computed on the same batches.
    """
    model.eval()
    eval_iters = len(val_dataloader) if eval_iters == -1 else eval_iters
    device_type = "cuda" if "cuda" in config.device else "cpu"
    losses = torch.zeros(3).to(config.device)

    if dist_training:
        local_rank = int(os.environ.get("LOCAL_RANK", -1))
        rank = int(os.environ.get("RANK", -1))
        world_size = int(os.environ.get("WORLD_SIZE", -1))

        assert (
            local_rank != -1 and rank != -1 and world_size != -1
        ), "Rank information not found"

        if rank == 0:
            inner_pbar = tqdm(range(eval_iters), colour="green", desc="Validation Epoch")

        qa = config.finetune_task == FinetuneTaskEnum.question_answering and qa_metrics is not None
        qa_sums = torch.zeros(3, dtype=torch.float64, device=config.device)  # em, f1, examples
        with torch.no_grad():
            for batch_idx, batch in tqdm(enumerate(val_dataloader)):
                if batch_idx >= eval_iters:
                    break
                assert device_type == "cuda", "Distributed training should be done on GPU"

                batch = batch_to(batch, config.device, non_blocking=True)
                loss, outputs = model_loss(model, batch, config)
                if qa:
                    b_em, b_f1, b_n = qa_span_metrics(outputs, batch)
                    qa_sums += torch.tensor([b_em, b_f1, b_n], dtype=torch.float64, device=config.device)
                losses[0] += loss.item()
                losses[1] += 1

                if rank == 0:
                    inner_pbar.update(1)

        dist.all_reduce(losses, op=dist.ReduceOp.SUM)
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
                if config.finetune_task == FinetuneTaskEnum.question_answering and qa_metrics is not None:
                    b_em, b_f1, b_n = qa_span_metrics(outputs, batch)
                    em_sum += b_em
                    f1_sum += b_f1
                    n_qa += b_n

                losses[0] += loss.item()
                losses[1] += 1
                inner_pbar.update(1)

        val_loss = losses[0] / losses[1]
        inner_pbar.close()
        print(f"Validation Loss: {val_loss:.4f}")
        if qa_metrics is not None and config.finetune_task == FinetuneTaskEnum.question_answering:
            qa_metrics["exact_match"] = 100.0 * em_sum / max(n_qa, 1)
            qa_metrics["f1"] = 100.0 * f1_sum / max(n_qa, 1)

    model.train()
    return val_loss


def calculate_test_accuracy(model, test_dataloader, config, device):
    """Calculate testing accuracy based on task type (a pass over the whole validation split)"""
    model.eval()
    total_samples = 0
    correct_predictions = 0
    total_loss = 0.0

    device_type = "cuda" if "cuda" in device else "cpu"

    with torch.no_grad():
        for batch in test_dataloader:
            batch = batch_to(batch, device, non_blocking=(device_type == "cuda"))
            if config.finetune_task == FinetuneTaskEnum.text_generation:
                X, Y = batch
                loss, outputs = model_loss(model, batch, config)
                if is_llama_model(config):
                    # next-token prediction: logits at t predict X[t+1]
                    predictions = torch.argmax(outputs.logits[:, :-1], dim=-1)
                    targets = X[:, 1:]
                else:
                    predictions = torch.argmax(outputs, dim=-1)
                    targets = Y
                mask = (targets != -100)  # Ignore padding tokens
                correct_predictions += (predictions == targets)[mask].sum().item()
                total_samples += mask.sum().item()

            elif config.finetune_task == FinetuneTaskEnum.question_answering:
                outputs = model(**batch)
                loss = outputs.loss

                # Exact match accuracy for QA
                start_predictions = torch.argmax(outputs.start_logits, dim=-1)
                end_predictions = torch.argmax(outputs.end_logits, dim=-1)

                start_correct = (start_predictions == batch['start_positions'])
                end_correct = (end_predictions == batch['end_positions'])
                exact_match = (start_correct & end_correct)

                correct_predictions += exact_match.sum().item()
                total_samples += batch['input_ids'].size(0)

            total_loss += loss.item()

    accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0
    avg_loss = total_loss / len(test_dataloader) if len(test_dataloader) > 0 else 0.0

    model.train()

    return {
        'test_accuracy': accuracy,
        'test_loss': avg_loss,
        'total_samples': total_samples
    }


def log_epoch_metrics(epoch, train_loss, val_loss, test_accuracy, param_info, logger):
    print(
        f"EPOCH {epoch:03d} | "
        f"Train: {train_loss:.4f} | "
        f"Val: {val_loss:.4f} | "
        f"Test Acc: {test_accuracy:.4f} | "
        f"Params: {param_info['trainable_parameters']:,}"
    )
