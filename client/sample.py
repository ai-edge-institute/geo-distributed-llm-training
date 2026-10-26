"""Sample from a checkpoint written by the client (``python -m client.sample --checkpoint <file or dir>``).

One entry point for every checkpoint of ``client/main.py`` (regular ``<iter>-<epoch>-<loss>.pt``, ``best-*``,
``ckpt.pt``, ``sync-model_version-*``), read with ``torch.load(weights_only=True)`` (``load_checkpoint``). It
dispatches on the ``TrainingConfig`` saved in the checkpoint (``checkpoint['config']``: a plain dict, or the pickled
``TrainingConfig`` of a checkpoint written before format 2; ``--config <yaml>`` supplies one for a checkpoint without
it):

* ``task_type: pretrain``: GPT-2 (shape from the checkpoint's ``model_args`` and embedding tensors) or LLaMA
  (the architecture of ``model.name``), text generation;
* ``task_type: finetune``: the base model of ``finetune_task`` wrapped in the run's adapter (``adaptation``:
  LoRA, hybrid LoRA or RAVAN, built with ``client/tasks/finetune/adapters.py`` as in training), then
  ``text_generation`` (GPT-2 / LLaMA) or ``question_answering`` (``--question`` and ``--context``, or an
  interactive loop). A run that took its method from ``ADAPTATION_METHOD`` (no ``adaptation`` in the YAML) is
  read with that variable when it is set, else as RAVAN when the checkpoint has ``lora_R_`` parameters and as
  LoRA otherwise (hybrid LoRA has the LoRA structure).

The weights all come from the checkpoint; Hugging Face is read for architectures and tokenizers only (offline
with ``HF_HUB_OFFLINE=1`` once they are cached). Text: character-level when
``client/data/<dataset>/meta.pkl`` exists (relative to the current directory, the repository root), else the
model's tokenizer (GPT-2 BPE, the LLaMA tokenizer).
"""

import argparse
import glob
import os
import pickle

import torch

from client.utils.config import HF_MODEL_IDS, AdaptationConfig, AdaptationEnum, FinetuneTaskEnum, ModelTypeEnum, TaskTypeEnum, TrainingConfig, is_llama
from client.utils.training_utils import gpt_args_from_checkpoint, load_checkpoint, load_model_state
from client.utils.utils import print_color


def parse_arguments():
    parser = argparse.ArgumentParser(description="Sample from a client checkpoint (pretraining or finetuning).")
    parser.add_argument("--checkpoint", "--checkpoint_path", "--checkpoint_folder", dest="checkpoint", required=True,
                        help="Checkpoint file, or a directory (its newest *.pt is used)")
    parser.add_argument("--config", help="YAML of the run, for a checkpoint that does not carry its TrainingConfig")
    parser.add_argument("--prompt", default="\n", help="Text prompt (text generation); FILE:<path> reads a file")
    parser.add_argument("--num_samples", type=int, default=1)
    parser.add_argument("--max_new_tokens", "--max_tokens", dest="max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--interactive", action="store_true", help="LLaMA: stream the tokens as they are generated")
    parser.add_argument("--question", help="Question answering: the question (with --context; else interactive)")
    parser.add_argument("--context", help="Question answering: the context paragraph")
    return parser.parse_args()


def resolve_checkpoint(path):
    if os.path.isdir(path):
        files = glob.glob(os.path.join(path, "*.pt"))
        if not files:
            raise ValueError(f"No .pt files found in the directory: {path}")
        path = max(files, key=os.path.getmtime)
    return path


def run_config(checkpoint, yaml_path):
    if yaml_path:
        return TrainingConfig.from_yaml(yaml_path)
    config = checkpoint.get("config")
    if isinstance(config, dict):   # checkpoint format 2: the configuration as a plain dict
        return TrainingConfig.model_validate(config)
    if not isinstance(config, TrainingConfig):
        raise ValueError("The checkpoint carries no TrainingConfig (checkpoint['config']); pass --config <yaml>")
    return config


def hf_id_of(config):
    return getattr(config, "hf_model_id", None) or HF_MODEL_IDS[config.model.name]


def base_model(config, checkpoint):
    """The model of the run before its adapter, with random weights (the checkpoint supplies all of them)."""
    qa = config.task_type == TaskTypeEnum.finetune and config.finetune_task == FinetuneTaskEnum.question_answering
    if qa:
        if is_llama(config):
            from transformers import LlamaConfig, LlamaForQuestionAnswering
            return LlamaForQuestionAnswering(LlamaConfig.from_pretrained(hf_id_of(config)))
        from transformers import GPT2Config, GPT2ForQuestionAnswering
        return GPT2ForQuestionAnswering(GPT2Config.from_pretrained(hf_id_of(config)))
    if is_llama(config):
        from transformers import LlamaConfig
        from client.model.llama import Llama
        return Llama(LlamaConfig.from_pretrained(hf_id_of(config)))
    if config.model.name == ModelTypeEnum.gpt2:
        from client.model.gpt2 import GPT, GPTConfig
        return GPT(GPTConfig(**gpt_args_from_checkpoint(checkpoint, config.model.model_dump())))
    raise ValueError(f"Unknown model type: {config.model.name}")


def build_model(config, checkpoint, device):
    model = base_model(config, checkpoint)
    if config.task_type == TaskTypeEnum.finetune:
        from client.tasks.finetune.adapters import setup_adaptation
        from client.tasks.finetune.task import resolve_adaptation
        if config.adaptation is None and not os.getenv("ADAPTATION_METHOD"):
            # runs that took the method from ADAPTATION_METHOD: tell it from the checkpoint's parameter names
            ravan = any("lora_R_" in k for k in checkpoint["model"])
            config.adaptation = AdaptationConfig(method=AdaptationEnum.ravan if ravan else AdaptationEnum.lora)
        adaptation = resolve_adaptation(config)
        print_color(f"Adaptation of the run: {adaptation.method.value}", "yellow")
        model = setup_adaptation(model, adaptation, config)
    state = checkpoint["model"]
    params = dict(model.state_dict())
    for name, value in state.items():
        # RAVAN scalings are 1-element tensors in checkpoints written under torchrun (FSDP), scalars otherwise
        if name in params and torch.is_tensor(value) and value.shape != params[name].shape \
                and value.numel() == params[name].numel():
            state[name] = value.reshape(params[name].shape)
    load_model_state(model, state)
    return model.to(device).eval()


def text_codec(config, tokenizer_id):
    """(encode, decode): the character table of client/data/<dataset>/meta.pkl if present, else the tokenizer."""
    meta_path = os.path.join("client", "data", config.dataset, "meta.pkl")
    if os.path.exists(meta_path):
        print(f"Loading meta from {meta_path}...")
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        stoi, itos = meta["stoi"], meta["itos"]
        # an id outside the table (a barely trained model with the padded GPT-2 vocabulary) decodes to U+FFFD
        return (lambda s: [stoi[c] for c in s]), (lambda ids: "".join(itos.get(i, "\ufffd") for i in ids)), None
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    return (lambda s: tokenizer.encode(s)), (lambda ids: tokenizer.decode(ids, skip_special_tokens=True)), tokenizer


def generate_text(model, config, args):
    prompt = args.prompt
    if prompt.startswith("FILE:"):
        with open(prompt[5:], "r", encoding="utf-8") as f:
            prompt = f.read()
    llama = is_llama(config)
    encode, decode, tokenizer = text_codec(config, hf_id_of(config) if llama else "gpt2")
    x = torch.tensor(encode(prompt), dtype=torch.long, device=args.device)[None, ...]
    with torch.no_grad():
        for _ in range(args.num_samples):
            if llama:
                kwargs = {}
                if args.interactive and tokenizer is not None:
                    from transformers import TextStreamer
                    kwargs["streamer"] = TextStreamer(tokenizer, skip_special_tokens=True)
                y = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=args.max_new_tokens,
                                   do_sample=True, temperature=args.temperature, top_k=args.top_k,
                                   pad_token_id=getattr(tokenizer, "eos_token_id", None), **kwargs)
            else:
                y = model.generate(x, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
            text = decode(y[0].tolist())
            print_color(text[:len(prompt)], "yellow")
            print(text[len(prompt):])
            print("---------------")


def answer(model, tokenizer, context, question, device):
    inputs = tokenizer(question, context, return_tensors="pt", max_length=1024, truncation=True,
                       padding="max_length")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    start_index = torch.argmax(outputs.start_logits)
    end_index = torch.argmax(outputs.end_logits)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    return tokenizer.convert_tokens_to_string(tokens[start_index:end_index + 1])


def question_answering(model, config, args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(hf_id_of(config))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if args.question and args.context:
        print_color(f"Answer: {answer(model, tokenizer, args.context, args.question, args.device)}", "yellow")
        return
    print_color("Enter your context and questions (type 'quit' to exit):", "cyan")
    while True:
        context = input("\033[93mContext: \033[0m")
        if context.lower() == "quit":
            break
        question = input("\033[93mQuestion: \033[0m")
        if question.lower() == "quit":
            break
        print_color(f"Answer: {answer(model, tokenizer, context, question, args.device)}", "yellow")


def main():
    args = parse_arguments()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    path = resolve_checkpoint(args.checkpoint)
    print_color(f"Loading checkpoint from {path}...", "yellow")
    checkpoint = load_checkpoint(path, map_location="cpu")
    config = run_config(checkpoint, args.config)
    task = config.task_type.value
    if config.task_type == TaskTypeEnum.finetune:
        task += f" / {config.finetune_task.value}"
    print_color(f"Run: {config.run_name} ({task}, {config.model.name.value}, iteration {checkpoint.get('iter_num')})",
                "yellow")
    model = build_model(config, checkpoint, args.device)
    if config.task_type == TaskTypeEnum.finetune and config.finetune_task == FinetuneTaskEnum.question_answering:
        question_answering(model, config, args)
    else:
        generate_text(model, config, args)


if __name__ == "__main__":
    main()
