from transformers import GPT2TokenizerFast, GPT2ForQuestionAnswering
from datasets import load_dataset
import os
import torch

def prepare_squad(model_name):
    # Load SQuAD dataset
    squad = load_dataset("squad")

    if model_name == "gpt2":
        tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", use_fast=True)
        tokenizer.pad_token = tokenizer.eos_token
    else:
        raise ValueError(f"Model {model_name} not supported")
    
    # Tokenize the input text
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
        start_positions = []
        end_positions = []

        for i, offset in enumerate(offset_mapping):
            answer = answers[i]
            start_char = answer["answer_start"][0]
            end_char = answer["answer_start"][0] + len(answer["text"][0])
            sequence_ids = inputs.sequence_ids(i)

            # Find the start and end of the context
            context_start = 0
            while context_start < len(sequence_ids) and sequence_ids[context_start] != 1:
                context_start += 1
            
            context_end = context_start
            while context_end < len(sequence_ids) and sequence_ids[context_end] == 1:
                context_end += 1
            context_end -= 1

            # If the answer is not fully inside the context, label it (0, 0)
            if offset[context_start][0] > end_char or offset[context_end][1] < start_char:
                start_positions.append(0)
                end_positions.append(0)
            else:
                # Otherwise it's the start and end token positions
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
    
    # Prepare the dataset for training
    tokenized_squad = squad.map(preprocess_function, batched=True, remove_columns=squad["train"].column_names)
    train_dataset = tokenized_squad["train"].with_format("torch")
    print("Length of train dataset: ", len(train_dataset))
    validation_dataset = tokenized_squad["validation"].with_format("torch")
    print("Length of validation dataset: ", len(validation_dataset))

    # Save the dataset to bin files
    train_path = os.path.join(os.path.dirname(__file__), f'train_{model_name}.bin')
    val_path = os.path.join(os.path.dirname(__file__), f'val_{model_name}.bin')
    
    torch.save(train_dataset, train_path)
    torch.save(validation_dataset, val_path)

    print(f"Saved train dataset to: {train_path}")
    print(f"Saved validation dataset to: {val_path}")

    return train_dataset, validation_dataset

if __name__ == "__main__":
    train_dataset, validation_dataset = prepare_squad("gpt2")
