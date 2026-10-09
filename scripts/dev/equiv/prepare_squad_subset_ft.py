#!/usr/bin/env python3
"""
Write a small tokenised SQuAD subset in the format the finetuning branches read
(client/train.py, task question_answering: torch.load("client/data/<dataset>/{train,val}_gpt2.bin")).

The tokenisation is the one of client/data/squad/prepare.py on refactor-phase2 / vis-ravan
(GPT-2 fast tokenizer, pad = eos, max_length 384, truncation only_second, padding max_length,
start/end token positions from the answer offsets); only the number of examples differs:
the first N_TRAIN training and the first N_VAL validation examples, in dataset order.

usage: prepare_squad_subset_ft.py OUT_DIR [N_TRAIN] [N_VAL]
Reads the cached `squad` dataset and `gpt2` tokenizer under $HF_HOME (offline).
"""
import os
import sys

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from datasets import load_dataset
from transformers import GPT2TokenizerFast

out_dir = sys.argv[1]
n_train = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
n_val = int(sys.argv[3]) if len(sys.argv) > 3 else 400

tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", use_fast=True)
tokenizer.pad_token = tokenizer.eos_token


def preprocess_function(examples):
    questions = [q.strip() for q in examples["question"]]
    inputs = tokenizer(
        questions,
        examples["context"],
        max_length=384,
        truncation="only_second",
        return_offsets_mapping=True,
        padding="max_length",
    )
    offset_mapping = inputs.pop("offset_mapping")
    answers = examples["answers"]
    start_positions, end_positions = [], []
    for i, offset in enumerate(offset_mapping):
        answer = answers[i]
        start_char = answer["answer_start"][0]
        end_char = answer["answer_start"][0] + len(answer["text"][0])
        sequence_ids = inputs.sequence_ids(i)
        context_start = 0
        while context_start < len(sequence_ids) and sequence_ids[context_start] != 1:
            context_start += 1
        context_end = context_start
        while context_end < len(sequence_ids) and sequence_ids[context_end] == 1:
            context_end += 1
        context_end -= 1
        if offset[context_start][0] > end_char or offset[context_end][1] < start_char:
            start_positions.append(0)
            end_positions.append(0)
        else:
            idx = context_start
            while idx <= context_end and offset[idx][0] <= start_char:
                idx += 1
            start_positions.append(idx - 1)
            idx = context_end
            while idx >= context_start and offset[idx][1] >= end_char:
                idx -= 1
            end_positions.append(idx + 1)
    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs


squad = load_dataset("squad")
os.makedirs(out_dir, exist_ok=True)
for split, n, name in (("train", n_train, "train_gpt2.bin"), ("validation", n_val, "val_gpt2.bin")):
    ds = squad[split].select(range(n), keep_in_memory=True)
    tok = ds.map(preprocess_function, batched=True, remove_columns=ds.column_names, keep_in_memory=True).with_format("torch")
    torch.save(tok, os.path.join(out_dir, name))
    print(f"{split}: {len(tok)} examples -> {os.path.join(out_dir, name)}")
