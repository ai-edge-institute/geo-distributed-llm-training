"""Evaluation of the finetuning task (issue #12, 3b.2): the test accuracy pass and the epoch summary line.

Carried over from the finetuning branch (``calculate_test_accuracy``, ``log_epoch_metrics`` of its
``client/utils/training_utils.py``). The validation loss, the QA exact match / F1 and the loss dispatch are
shared with pretraining: ``estimate_loss``, ``qa_span_metrics`` and ``model_loss`` in
``client/utils/evaluation.py``.
"""

import torch

from client.utils.config import FinetuneTaskEnum, is_llama
from client.utils.evaluation import batch_to, model_loss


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
                if is_llama(config):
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
