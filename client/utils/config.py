import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from pydantic import BaseModel, Field, PrivateAttr, model_validator
import yaml
from typing import Optional
from enum import Enum
import torch

RANDOM_SEED = 4096  # Random seed for initializing the model
GRPC_CHUNK_SIZE = 64 * 1024  # 64 KiB, as suggested by grpc documentation
MAX_RETRY_ATTEMPTS = 1  # Maximum number of retry attempts for RPC calls

class BackendEnum(str, Enum):
    nccl = "nccl"
    glue = "gloo"

class InitFromEnum(str, Enum):
    scratch = "scratch"
    resume = "resume"
    pretrain = "pretrain"
    gpt2 = "gpt2"
    llama = "llama"

class TaskTypeEnum(str, Enum):
    pretrain = "pretrain"
    finetune = "finetune"

class ModelTypeEnum(str, Enum):
    gpt2 = "gpt2"
    llama_1b = "llama_1b"
    llama_8b = "llama_8b"

class ModelConfig(BaseModel):
    name: ModelTypeEnum = Field(ModelTypeEnum.gpt2, description="Name of the model")
    n_layer: int = Field(12, description="Number of layers in the model")
    n_head: int = Field(12, description="Number of attention heads")
    n_embd: int = Field(768, description="Size of embeddings")
    block_size: int = Field(1024, description="Context window length")
    bias: bool = Field(False, description="Do we use bias inside LayerNorm and Linear layers?")
    vocab_size: Optional[int] = Field(None, description="Size of the vocabulary (inferred from the dataset)")
    dropout: float = Field(0.0, description="Dropout rate for the model")

# Output-path keys removed from the schema in T1.1b; a YAML that still sets them is refused.
REMOVED_PATH_KEYS_HINT = (
    "Output paths are no longer set in the YAML: they are derived as {runs_root}/{run_name}/{logs,ckpt/rank<N>,artifacts/rank<N>}. "
    "Delete these keys and set `run_name: <name>` instead (default: the config file stem); "
    "the root comes from --runs_root (default `runs`), see 'Run directory layout' in README.md."
)


@dataclass(frozen=True)
class RunPaths:
    """Output locations of one client process, computed by resolve_run_paths()."""
    run_dir: str
    log_dir: str
    out_dir: str
    artifacts_dir: str


class TrainingConfig(BaseModel):
    task_type: TaskTypeEnum = Field(TaskTypeEnum.pretrain, description="Task type: pretrain or finetune")
    init_from: InitFromEnum = Field(InitFromEnum.scratch, description="Where to init from")
    run_name: Optional[str] = Field(
        None,
        description="Filesystem identifier of this logical experiment: the subdirectory under --runs_root. "
                    "If unset, the config file stem is used. Distinct from wandb_run_name.")
    eval_interval: int = Field(1000, description="Interval for evaluation during training")
    eval_iters: int = Field(200, description="Number of evaluation iterations")
    eval_only: bool = Field(False, description="if True, script exits right after the first eval")
    log_interval: int = Field(1, description="Interval for logging output")
    gradient_accumulation_steps: int = Field(1, description="Steps for gradient accumulation")
    always_save_checkpoint: bool = Field(True, description="Always save checkpoint flag")
    max_checkpoints: int = Field(10, description="Maximum number of checkpoints to save")
    max_sync_checkpoints: int = Field(100, description="Maximum number of sync checkpoints to save")
    wandb_log: bool = Field(True, description="Log to Weights & Biases")
    wandb_project: str = Field("shakespeare-char", description="Weights & Biases project name")
    wandb_run_name: str = Field("mini-gpt", description="Weights & Biases run name")
    dataset: str = Field("shakespeare_char", description="Dataset name")
    batch_size: int = Field(64, description="Batch size for training")
    equivalent_batch_size: int = Field(480, description="Batch size for the entire system")
    eval_batch_size: int = Field(12, description="Batch size for validation set")
    num_epochs: int = Field(1, description="Number of epochs to train for")
    
    # Optimizer settings
    learning_rate: float = Field(6e-4, description="Max learning rate")
    weight_decay: float = Field(1e-1, description="Weight decay for AdamW optimizer")
    beta1: float = Field(0.9, description="Beta1 parameter for Adam optimizer")
    beta2: float = Field(0.95, description="Beta2 parameter for Adam optimizer")
    grad_clip: float = Field(1.0, description="Clip gradients at this value, or disable if == 0.0")
    
    # Learning rate settings
    decay_lr: bool = Field(True, description="Whether to decay the learning rate")
    warmup_iters: int = Field(2000, description="How many steps to warm up for")
    lr_decay_iters: int = Field(600000, description="Iterations for learning rate decay")
    min_lr: float = Field(6e-5, description="Minimum learning rate")
    
    # Distributed training settings
    backend: BackendEnum = Field(BackendEnum.nccl, description="Backend for distributed training (options: 'nccl', 'gloo')")
    sharding_strategy: str = Field('full_shard', description="Sharding strategy for distributed training")
    
    # Device settings
    device: str = Field('cuda', description="Device for training: 'cpu', 'cuda', etc.")
    dtype: str = Field('bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16', description="Data type for training")
    
    # Model configuration
    model: ModelConfig = Field(..., description="Configuration for the model")

    # Runtime output paths (not YAML fields): set by resolve_run_paths()
    _run_paths: Optional[RunPaths] = PrivateAttr(default=None)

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
        with open(yaml_file, 'r') as f:
            config_dict = yaml.safe_load(f)
        return TrainingConfig(**config_dict)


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


# learning rate decay scheduler (cosine with warmup), based on nanoGPT
def retrieve_vocab_size(config):
    data_dir = os.path.join('data', config.dataset)
    meta_path = os.path.join(data_dir, 'meta.pkl')
    if os.path.exists(meta_path):
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        meta_vocab_size = meta.get('vocab_size')
        if meta_vocab_size:
            config.vocab_size = meta_vocab_size
            print(f"Found vocab_size = {meta_vocab_size} (inside {meta_path})")
    return config
# Example usage:
# config = TrainingConfig.from_yaml('path/to/config.yaml')
