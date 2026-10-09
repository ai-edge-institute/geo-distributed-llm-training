import os
import pickle
from pydantic import BaseModel, Field
import yaml
from typing import Optional
from enum import Enum
import torch

RANDOM_SEED = 4096  # Random seed for initializing the model
GRPC_CHUNK_SIZE = 64 * 1024  # 64 KiB, as suggested by grpc documentation
MAX_RETRY_ATTEMPTS = 15  # Maximum number of retry attempts for RPC calls

class BackendEnum(str, Enum):
    nccl = "nccl"
    glue = "gloo"

class InitFromEnum(str, Enum):
    scratch = "scratch"
    resume = "resume"
    gpt2 = "gpt2"

class FineTuningTask(Enum):
    QUESTION_ANSWERING = "question_answering"
    TEXT_GENERATION = "text_generation"

class ModelConfig(BaseModel):
    name: str = Field("gpt2", description="Name of the model")
    n_layer: int = Field(12, description="Number of layers in the model")
    n_head: int = Field(12, description="Number of attention heads")
    n_embd: int = Field(768, description="Size of embeddings")
    block_size: int = Field(1024, description="Context window length")
    bias: bool = Field(False, description="Do we use bias inside LayerNorm and Linear layers?")
    vocab_size: Optional[int] = Field(None, description="Size of the vocabulary (inferred from the dataset)")
    dropout: float = Field(0.0, description="Dropout rate for the model")
    out_dir: str = Field(..., description="Output directory for model checkpoints")

class HybridLoraConfig(BaseModel):
    """Hybrid LoRA: alternate between training the LoRA adapters and the backbone."""
    lora_phase_iters: int = Field(5, description="Big steps of the LoRA phase after every parameter-server sync; the backbone (LLM) phase follows until the next sync")

class TrainingConfig(BaseModel):
    init_from: InitFromEnum = Field(InitFromEnum.scratch, description="Where to init from")
    log_dir: str = Field(..., description="Output directory for training logs")
    eval_interval: int = Field(1000, description="Interval for evaluation during training")
    eval_iters: int = Field(200, description="Number of evaluation iterations")
    eval_only: bool = Field(False, description="if True, script exits right after the first eval")
    log_interval: int = Field(1, description="Interval for logging output")
    gradient_accumulation_steps: int = Field(1, description="Steps for gradient accumulation")
    always_save_checkpoint: bool = Field(True, description="Always save checkpoint flag")
    max_checkpoints: int = Field(10, description="Maximum number of checkpoints to save")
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

    # Training Task
    task: FineTuningTask = Field(FineTuningTask.TEXT_GENERATION, description="Training task: 'text_generation', 'question_answering', etc...")

    # Hybrid LoRA settings (used when ADAPTATION_METHOD=hybrid_lora; defaults apply when absent)
    hybrid_lora: Optional[HybridLoraConfig] = Field(None, description="Hybrid LoRA phase settings")

    @staticmethod
    def from_yaml(yaml_file: str) -> "TrainingConfig":
        with open(yaml_file, 'r') as f:
            config_dict = yaml.safe_load(f)
        return TrainingConfig(**config_dict)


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
