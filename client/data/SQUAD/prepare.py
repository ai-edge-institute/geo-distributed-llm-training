# saves the openwebtext dataset to a binary file for training. following was helpful:
# https://github.com/HazyResearch/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py

import os
from tqdm import tqdm
import numpy as np
import tiktoken
from datasets import load_dataset  # huggingface datasets
import requests
import datasets
import pdb
from transformers import AutoTokenizer
import torch
from itertools import chain
from functools import partial


class Dataset:
    mixed_set = False
    train_sep = "\n\n"
    generation = False  # whether this is a generation task

    def __init__(self, subtask=None, **kwargs) -> None:
        self.subtask = subtask

    def get_task_name(self):
        return self.subtask

    def load_dataset():
        raise NotImplementedError

    def get_template(self, template_version=0):
        templates = {0: Template}
        return templates[template_version]

    def build_sample(self, example):
        return

    def sample_train_sets(
        self, num_train=32, num_dev=None, num_eval=None, num_train_sets=None, seed=None
    ):
        if seed is not None:
            # one train/demo set using the designated seed
            # looks like they set it for fine-tuning methods to have have 1 train set of 1000 examples
            # we could set here num_train=32 for fine-tuning methods for a fair comparison with ICL
            seeds = [seed]
        elif num_train_sets is not None:
            # num_train_sets train/demo sets
            # could be used for fine-tuning on more data
            seeds = list(range(num_train_sets))
        else:
            # one train/demo set per evaluation sample
            # they use this for ICL method
            assert num_dev is None  # not supported
            len_valid_samples = (
                len(self.samples["valid"]) if num_eval is None else num_eval
            )
            with temp_seed(0):
                seeds = np.random.randint(0, 10000, len_valid_samples)

        train_samples = []
        for i, set_seed in enumerate(seeds):
            if self.mixed_set:
                raise NotImplementedError
                train_samples.append(
                    self.sample_subset(
                        data_split="valid", seed=set_seed, num=num_train, exclude=i
                    )
                )
            else:
                if num_dev is not None:
                    train_samples.append(
                        self.sample_subset(
                            data_split="train", seed=set_seed, num=num_train + num_dev
                        )
                    )  # dev set is included at the end of train set
                    if num_train + num_dev > len(self.samples["train"]):
                        logger.warn("num_train + num_dev > available training examples")
                else:
                    train_samples.append(
                        self.sample_subset(
                            data_split="train", seed=set_seed, num=num_train
                        )
                    )
                if num_dev is not None:
                    logger.info(
                        f"Sample train set {len(train_samples[-1])}/{len(self.samples['train'])}"
                    )
                    logger.info(f"... including dev set {num_dev} samples")
        return train_samples  # list of num_train_sets/num_eval training sets where each training set is a list of num_train samples

    def sample_subset(self, data_split="train", seed=0, num=100, exclude=None):
        with temp_seed(seed):
            samples = self.samples[data_split]
            lens = len(samples)
            index = np.random.permutation(lens).tolist()[
                : num if exclude is None else num + 1
            ]
            if exclude is not None and exclude in index:
                index.remove(exclude)
            else:
                index = index[:num]
            return [samples[i] for i in index]

    @property
    def valid_samples(self):
        return self.samples["valid"]


class SQuADDataset(Dataset):
    metric_name = "f1"
    generation = True

    def __init__(self, subtask=None, **kwargs) -> None:
        self.load_dataset()

    def load_dataset(self):
        dataset = load_dataset("squad")
        train_data = dataset["train"]

        input_values = [
            x + "\n" + y + "\n" + z
            for x, y, z in zip(
                train_data["title"], train_data["context"], train_data["question"]
            )
        ]
        answer_values = [x["text"][0] for x in train_data["answers"]]

        train_data = train_data.add_column("input_ids", input_values)
        train_data = train_data.add_column("target_ids", answer_values)

        val_data = dataset["validation"]

        input_values = [
            x + "\n" + y + "\n" + z
            for x, y, z in zip(
                val_data["title"], val_data["context"], val_data["question"]
            )
        ]
        answer_values = [x["text"][0] for x in val_data["answers"]]

        val_data = val_data.add_column("input_ids", input_values)
        val_data = val_data.add_column("target_ids", answer_values)

        def tokenize_function(
            examples, input_col_name="input_ids", target_col_name="target_ids"
        ):
            tokenizer = AutoTokenizer.from_pretrained("gpt2", padding_side="left")
            tokenizer.pad_token_id = 0
            data = tokenizer(
                examples[input_col_name], padding=True, truncation=True, max_length=512
            )
            target = tokenizer(
                examples[target_col_name], padding=True, truncation=True, max_length=512
            )
            data = {k: torch.tensor(v) for k, v in data.items()}
            data["target_ids"] = {k: torch.tensor(v) for k, v in target.items()}[
                "input_ids"
            ]
            return data

        train_data_tok = train_data.map(
            partial(
                tokenize_function,
                input_col_name="input_ids",
                target_col_name="target_ids",
            ),
            batched=True,
            batch_size=1000,
        )
        val_data_tok = val_data.map(
            partial(
                tokenize_function,
                input_col_name="input_ids",
                target_col_name="target_ids",
            ),
            batched=True,
            batch_size=1000,
        )

        # Determine columns to remove
        columns_to_remove = list(
            set(train_data_tok.column_names) - {"input_ids", "target_ids"}
        )

        # Remove unwanted columns
        train_data_tok = train_data_tok.remove_columns(columns_to_remove)

        train_ids = list(chain(*train_data_tok["input_ids"]))
        # print(f"train has {len(train_ids):,} tokens")

        # print(train_data_tok)
        # # Output: {'name': 'Alice', 'profession': 'Engineer'}

        pdb.set_trace()

        # # export to bin files
        # train_ids = np.array(train_ids, dtype=np.uint16)
        # val_ids = np.array(val_ids, dtype=np.uint16)
        # train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
        # val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))


if __name__ == "__main__":
    dataset = SQuADDataset()
    dataset.load_dataset()
