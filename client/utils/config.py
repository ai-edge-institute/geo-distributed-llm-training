from dataclasses import dataclass
import difflib
import os
from pathlib import Path
import re
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator
import yaml
from typing import List, Literal, Optional, Union
from enum import Enum

RANDOM_SEED = 4096  # Random seed for initializing the model
# Client <-> parameter server transport (client/parameter_client.py; protocol version 2). No call is retried: a client
# whose parameter server goes away exits, or reconnects and joins again with --ps_reconnect.
PROTOCOL_VERSION = 2       # of shared/grpc_parameter_server/parameter_server.proto (NegotiationRequest)
CONNECT_TIMEOUT = 60.0     # seconds connect() waits for the parameter server before it fails
CONTROL_RPC_TIMEOUT = 60.0 # deadline of the join and the acknowledgements (payload calls: --rpc_timeout)
WAIT_LOG_AFTER = 30.0      # a call running this long is logged ...
WAIT_LOG_EVERY = 60.0      # ... and again at this interval
# The gRPC chunk size of the client and the parameter server is shared/config.py:GRPC_CHUNK_SIZE

class ConfigError(ValueError):
    """A configuration error (YAML, command line, environment) found at start-up; the message is one line for the
    user, naming the key or argument and the value."""


def describe_validation_error(error: ValidationError, where: str, *, flags: bool = False, known=()):
    """One line for a pydantic ``ValidationError``: ``<where>: <key>: <message> (got <value>)`` per error, ``; ``-joined.
    ``flags``: the keys are command-line arguments (``--name``). ``known``: valid key names, for the "did you mean"
    of an unknown key."""
    parts = []
    for err in error.errors():
        loc = ".".join(str(x) for x in err.get("loc", ()))
        key = f"--{loc}" if flags else loc
        if err.get("type") == "extra_forbidden":
            close = difflib.get_close_matches(loc.split(".")[-1], list(known), n=1)
            parts.append(f"unknown key {key}" + (f" (did you mean {close[0]}?)" if close else ""))
            continue
        value = repr(err.get("input"))
        value = value if len(value) <= 80 else value[:77] + "..."
        msg = err.get("msg", "invalid").replace("Value error, ", "")
        got = "" if err.get("type") in ("missing", "value_error") else f" (got {value})"
        parts.append(f"{key}: {msg}{got}" if key else f"{msg}{got}")
    return f"{where}: " + "; ".join(parts)


class BackendEnum(str, Enum):
    nccl = "nccl"
    gloo = "gloo"

# Older spellings of init_from: hf, accepted in a YAML (and in the pickled config of an older checkpoint)
INIT_FROM_ALIASES = {"gpt2": "hf", "pretrain": "hf"}


class InitFromEnum(str, Enum):
    """Where the model of a run starts. ``hf``: the Hugging Face weights of ``model.name`` (GPT-2 or LLaMA);
    ``gpt2`` and ``pretrain`` are accepted as older spellings of ``hf`` (``INIT_FROM_ALIASES``)."""
    scratch = "scratch"
    resume = "resume"
    hf = "hf"

    @classmethod
    def _missing_(cls, value):
        alias = INIT_FROM_ALIASES.get(value)
        return cls(alias) if alias else None

class TaskTypeEnum(str, Enum):
    pretrain = "pretrain"
    finetune = "finetune"

class FinetuneTaskEnum(str, Enum):
    """What a finetuning run trains (``finetune_task``)."""
    text_generation = "text_generation"
    question_answering = "question_answering"

class AdaptationEnum(str, Enum):
    """Parameter-efficient adaptation of a finetuning run (``adaptation.method``)."""
    lora = "lora"
    ravan = "ravan"
    hybrid_lora = "hybrid_lora"

class AdaptationConfig(BaseModel):
    """Adapter settings of a finetuning run. The YAML may give the method alone (``adaptation: ravan``).

    The defaults are the values the finetuning branch hard-coded (rank 8, alpha 32, dropout 0.1; RAVAN:
    4 heads, B variance 0, R and A variance 0.02, random-normal initialisation)."""
    model_config = ConfigDict(extra="forbid")
    method: AdaptationEnum = Field(AdaptationEnum.lora, description="lora | ravan | hybrid_lora")
    r: int = Field(8, ge=1, description="Adapter rank")
    lora_alpha: Union[int, float] = Field(32, description="Adapter scaling numerator (scaling = lora_alpha / r)")
    lora_dropout: float = Field(0.1, ge=0.0, lt=1.0, description="Dropout on the adapter input")
    target_modules: Optional[List[str]] = Field(
        None, description="Modules to adapt (full paths or PEFT-style suffixes). Default: by model and task, "
                          "see client/tasks/finetune/adapters.py")
    ravan_num_heads: int = Field(4, ge=1, description="RAVAN: number of heads")
    ravan_b_var: float = Field(0.0, description="RAVAN: initial variance of B")
    ravan_r_var: float = Field(0.02, description="RAVAN: initial variance of R")
    ravan_a_var: float = Field(0.02, description="RAVAN: initial variance of A")
    ravan_init_scheme: str = Field("random_normal", description="RAVAN: initialisation scheme")

class HybridLoraConfig(BaseModel):
    """Hybrid LoRA: alternate between training the LoRA adapters and the backbone."""
    model_config = ConfigDict(extra="forbid")
    lora_phase_iters: int = Field(5, ge=1, description="Big steps of the LoRA phase after every parameter-server sync; the backbone (LLM) phase follows until the next sync")

class ModelTypeEnum(str, Enum):
    gpt2 = "gpt2"
    llama_1b = "llama_1b"
    llama_8b = "llama_8b"

# The LLaMA members of ModelTypeEnum (Hugging Face LlamaForCausalLM models; GPT-2 is the nanoGPT-style GPT)
LLAMA_MODELS = (ModelTypeEnum.llama_1b, ModelTypeEnum.llama_8b)

# Hugging Face model id of every model name: the architecture of a LLaMA built from scratch, and the weights of
# init_from: hf (TrainingConfig.hf_model_id overrides the id of the weights, finetuning only)
HF_MODEL_IDS = {
    ModelTypeEnum.gpt2: "gpt2",
    ModelTypeEnum.llama_1b: "meta-llama/Llama-3.2-1B",
    ModelTypeEnum.llama_8b: "meta-llama/Llama-3.1-8B",
}


def is_llama(spec) -> bool:
    """Whether ``spec`` names a LLaMA model. ``spec`` is a model name (``ModelTypeEnum`` or its string), a
    ``ModelConfig`` or a ``TrainingConfig``."""
    model = getattr(spec, "model", spec)          # TrainingConfig -> ModelConfig
    if isinstance(model, BaseModel):
        model = model.name                        # ModelConfig -> ModelTypeEnum
    return model in LLAMA_MODELS


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: ModelTypeEnum = Field(ModelTypeEnum.gpt2, description="Name of the model")
    n_layer: int = Field(12, ge=1, description="Number of layers in the model")
    n_head: int = Field(12, ge=1, description="Number of attention heads")
    n_embd: int = Field(768, ge=1, description="Size of embeddings")
    block_size: int = Field(1024, ge=1, description="Context window length")
    bias: bool = Field(False, description="Do we use bias inside LayerNorm and Linear layers?")
    vocab_size: Optional[int] = Field(None, ge=1, description="Size of the vocabulary (inferred from the dataset)")
    dropout: float = Field(0.0, ge=0.0, lt=1.0, description="Dropout rate for the model")

# Output-path keys removed from the schema in T1.1b; a YAML that still sets them is refused.
REMOVED_PATH_KEYS_HINT = (
    "Output paths are no longer set in the YAML: they are derived as {runs_root}/{run_name}/{logs,ckpt/rank<N>,artifacts/rank<N>}. "
    "Delete these keys and set `run_name: <name>` instead (default: the config file stem); "
    "the root comes from --runs_root (default `runs`), see 'Run directories' in docs/usage.md."
)


@dataclass(frozen=True)
class RunPaths:
    """Output locations of one client process, computed by resolve_run_paths()."""
    run_dir: str
    log_dir: str
    out_dir: str
    artifacts_dir: str


class TrainingConfig(BaseModel):
    # unknown keys are refused (a misspelt key used to fall back to its default silently)
    model_config = ConfigDict(extra="forbid")
    task_type: TaskTypeEnum = Field(TaskTypeEnum.pretrain, description="Task type: pretrain or finetune")
    # Finetuning (task_type: finetune); ignored by pretraining, which refuses adaptation / hybrid_lora
    finetune_task: FinetuneTaskEnum = Field(
        FinetuneTaskEnum.text_generation,
        validation_alias=AliasChoices("finetune_task", "task"),
        description="Finetuning task: text_generation | question_answering (the old key `task` is accepted)")
    adaptation: Optional[AdaptationConfig] = Field(
        None, description="Finetuning adapter (lora | ravan | hybrid_lora, or a mapping with `method` and settings). "
                          "Unset: the ADAPTATION_METHOD environment variable, else lora")
    hybrid_lora: Optional[HybridLoraConfig] = Field(None, description="Hybrid LoRA phase settings (adaptation hybrid_lora)")
    hf_model_id: Optional[str] = Field(
        None, description="Finetuning, init_from hf: Hugging Face model id or local snapshot directory. Default by "
                          "model.name (gpt2, meta-llama/Llama-3.2-1B, meta-llama/Llama-3.1-8B)")
    init_from: InitFromEnum = Field(
        InitFromEnum.scratch,
        description="Where the model starts: scratch (random weights), resume (the run directory's ckpt.pt), hf (the "
                    "Hugging Face weights of model.name; gpt2 and pretrain are accepted as older spellings of hf)")
    run_name: Optional[str] = Field(
        None,
        description="Filesystem identifier of this logical experiment: the subdirectory under --runs_root. "
                    "If unset, the config file stem is used.")
    eval_interval: int = Field(1000, ge=1, description="Interval for evaluation during training")
    eval_iters: int = Field(200, description="Number of evaluation batches (-1: the whole validation loader)")
    eval_only: bool = Field(False, description="If true, evaluate the model once (validation loss; F1 / EM for question "
                                               "answering) and exit: no training step and no parameter server (the "
                                               "model of init_from: resume, hf or scratch)")
    log_interval: int = Field(1, ge=1, description="Interval for logging output")
    gradient_accumulation_steps: int = Field(1, ge=1, description="Steps for gradient accumulation")
    always_save_checkpoint: bool = Field(True, description="Always save checkpoint flag")
    max_checkpoints: int = Field(10, ge=1, description="Maximum number of checkpoints to save (of each kind: best, regular)")
    max_sync_checkpoints: int = Field(100, ge=1, description="Maximum number of sync checkpoints to save")
    dataset: str = Field("shakespeare_char", description="Dataset name")
    data_shard: Literal["none", "client"] = Field(
        "none",
        description="Split of the training data. none (default): the legacy splits (pretraining: across the FSDP "
        "ranks of one client only, so the clients read the same file and differ by their shuffle seed; finetuning: "
        "across the RPC workers only). client: every process owns the global shard rpc_worker_rank * world_size + "
        "rank of rpc_num_workers * world_size (disjoint across clients and FSDP ranks). Validation data is not affected.",
    )
    batch_size: int = Field(64, ge=1, description="Batch size for training")
    equivalent_batch_size: int = Field(480, ge=1, description="Batch size for the entire system")
    eval_batch_size: int = Field(12, ge=1, description="Batch size for validation set")
    num_epochs: int = Field(1, ge=1, description="Number of epochs to train for")
    
    # Optimizer settings
    learning_rate: float = Field(6e-4, ge=0.0, description="Max learning rate")
    weight_decay: float = Field(1e-1, ge=0.0, description="Weight decay for AdamW optimizer")
    beta1: float = Field(0.9, ge=0.0, lt=1.0, description="Beta1 parameter for Adam optimizer")
    beta2: float = Field(0.95, ge=0.0, lt=1.0, description="Beta2 parameter for Adam optimizer")
    grad_clip: float = Field(1.0, ge=0.0, description="Clip gradients at this value, or disable if == 0.0")
    
    # Learning rate settings
    decay_lr: bool = Field(True, description="Whether to decay the learning rate")
    warmup_iters: int = Field(2000, ge=0, description="How many steps to warm up for")
    lr_decay_iters: int = Field(600000, ge=0, description="Iterations for learning rate decay")
    min_lr: float = Field(6e-5, ge=0.0, description="Minimum learning rate")
    
    # Distributed training settings
    backend: BackendEnum = Field(BackendEnum.nccl, description="Backend for distributed training (options: 'nccl', 'gloo')")
    sharding_strategy: Literal["full_shard", "no_shard"] = Field('full_shard', description="Sharding strategy for distributed training: full_shard | no_shard")
    
    # Device settings
    device: str = Field('cuda', description="Device for training: cpu, cuda or cuda:<index>")
    
    # Model configuration
    model: ModelConfig = Field(..., description="Configuration for the model")

    # Runtime output paths (not YAML fields): set by resolve_run_paths()
    _run_paths: Optional[RunPaths] = PrivateAttr(default=None)

    @field_validator("init_from", mode="before")
    @classmethod
    def _init_from_alias(cls, value):
        # gpt2 / pretrain -> hf
        if isinstance(value, str) and not isinstance(value, InitFromEnum):
            return INIT_FROM_ALIASES.get(value, value)
        return value

    @field_validator("eval_iters")
    @classmethod
    def _eval_iters(cls, value):
        if value != -1 and value < 1:
            raise ValueError(f"must be >= 1, or -1 for the whole validation loader (got {value})")
        return value

    @field_validator("device")
    @classmethod
    def _device_name(cls, value):
        if not re.fullmatch(r"cpu|cuda(:\d+)?", value):
            raise ValueError(f"must be cpu, cuda or cuda:<index> (got {value!r})")
        return value

    @field_validator("adaptation", mode="before")
    @classmethod
    def _adaptation_shorthand(cls, value):
        # `adaptation: ravan` is short for `adaptation: {method: ravan}`
        if isinstance(value, (str, AdaptationEnum)):
            return {"method": value}
        return value

    @model_validator(mode="after")
    def _finetune_keys_need_finetune(self):
        if self.task_type != TaskTypeEnum.finetune:
            given = [k for k in ("adaptation", "hybrid_lora", "hf_model_id") if getattr(self, k) is not None]
            if given:
                raise ValueError(f"{', '.join(given)} need task_type: finetune (got task_type: {self.task_type.value})")
        return self

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_path_keys(cls, data):
        if isinstance(data, dict):
            removed = ["log_dir"] if "log_dir" in data else []
            model = data.get("model")
            if isinstance(model, dict) and "out_dir" in model:
                removed.append("model.out_dir")
            if removed:
                raise ValueError(f"removed config key(s) {', '.join(removed)}. {REMOVED_PATH_KEYS_HINT}")
        return data

    def _paths(self) -> RunPaths:
        if self._run_paths is None:
            raise RuntimeError("run paths are not resolved yet: call resolve_run_paths(config, ...) first")
        return self._run_paths

    @property
    def run_dir(self) -> str:
        """{runs_root}/{run_name}"""
        return self._paths().run_dir

    @property
    def log_dir(self) -> str:
        """{runs_root}/{run_name}/logs (log file names carry the local rank and a timestamp)"""
        return self._paths().log_dir

    @property
    def out_dir(self) -> str:
        """{runs_root}/{run_name}/ckpt/rank{rpc_worker_rank}: checkpoints (ckpt.pt, best-*, sync-*)"""
        return self._paths().out_dir

    @property
    def artifacts_dir(self) -> str:
        """{runs_root}/{run_name}/artifacts/rank{rpc_worker_rank} (created empty; reserved)"""
        return self._paths().artifacts_dir

    @staticmethod
    def from_yaml(yaml_file: str) -> "TrainingConfig":
        """The configuration of a YAML file; ``ConfigError`` (one line) for a missing or empty file, a file that is
        not a mapping, an unknown key, a value out of range or a removed key."""
        if not os.path.isfile(yaml_file):
            raise ConfigError(f"--config {yaml_file}: no such file")
        try:
            with open(yaml_file, 'r') as f:
                config_dict = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ConfigError(f"{yaml_file}: not valid YAML: {' '.join(str(e).split())}") from None
        if not isinstance(config_dict, dict):
            what = "empty" if config_dict is None else f"a {type(config_dict).__name__}, not a mapping of keys"
            raise ConfigError(f"{yaml_file}: the configuration is {what} (at least `model:` is required; see "
                              f"client/config/*.yaml)")
        try:
            return TrainingConfig(**config_dict)
        except ValidationError as e:
            known = set(TrainingConfig.model_fields) | set(ModelConfig.model_fields) | set(AdaptationConfig.model_fields) \
                | set(HybridLoraConfig.model_fields) | {"task"}
            raise ConfigError(describe_validation_error(e, yaml_file, known=known)) from None


def resolve_run_paths(config: TrainingConfig, *, config_path: str, rpc_worker_rank: int,
                      run_name_override: Optional[str] = None, run_name_suffix: Optional[str] = None,
                      runs_root: str = "runs") -> TrainingConfig:
    """Resolve the run name and the output directories of this process onto `config`.

    Run name precedence:
      1. run_name_override (--run_name): used as is, the suffix is ignored
      2. config.run_name (YAML), then the stem of config_path, each followed by `_{run_name_suffix}` if given
    runs_root (--runs_root) is a bare folder name (relative to the current directory) or an absolute path.

    Sets config.run_name and the read-only properties config.run_dir, config.log_dir ({run_dir}/logs),
    config.out_dir ({run_dir}/ckpt/rank{rpc_worker_rank}) and config.artifacts_dir
    ({run_dir}/artifacts/rank{rpc_worker_rank}). Creates no directory.
    """
    if run_name_override:
        run_name = run_name_override
    else:
        base = config.run_name if config.run_name else Path(config_path).stem
        run_name = f"{base}_{run_name_suffix}" if run_name_suffix else base
    run_dir = Path(runs_root) / run_name
    config.run_name = run_name
    config._run_paths = RunPaths(
        run_dir=str(run_dir),
        log_dir=str(run_dir / "logs"),
        out_dir=str(run_dir / "ckpt" / f"rank{rpc_worker_rank}"),
        artifacts_dir=str(run_dir / "artifacts" / f"rank{rpc_worker_rank}"),
    )
    return config
