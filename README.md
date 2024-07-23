# Decentralized-LLM-Pretraining

This repository contains a script to train a GPT model using PyTorch. The script supports both single-node and distributed training using PyTorch's `DistributedDataParallel` (DDP) module.


## Prepare the data:

Run `prepare.py` in the respective dataset under folder `data`, e.g.,
    
```
    python data/shakespeare_char/prepare.py
```
```
    python data/shakespeare/prepare.py
```
```
    python data/openwebtext/prepare.py
```

## Configuration

The training configuration is managed through a YAML file. The default configuration if no additional file is provided is as follows:

```yaml
"model": "gpt2", # model name, used for logging
"out_dir": 'out',
"eval_interval": 1000,
"log_interval": 1,
"eval_iters": 200,   # number of iterations to evaluate for; -1 means all
"eval_only": False, # if True, script exits right after the first eval
"always_save_checkpoint": True, # if True, always save a checkpoint after each eval
"init_from": 'scratch', # 'scratch' or 'resume' or 'gpt2*'
# wandb logging
"wandb_log": False, # disabled by default
"wandb_project": 'owt',
"wandb_run_name": 'gpt2',   # 'run' + str(time.time())
# data
"dataset": 'openwebtext',
"gradient_accumulation_steps": 20,   # used to simulate larger batch sizes 
                                    # in local device (CPU or GPU)
"batch_size": 12,          # if "gradient_accumulation_steps" is set, this is the per-GPU micro-batch size
"eval_batch_size": 12,     # batch size for validation set; 
                           # This batch size should be the same across all processes
"block_size": 1024, # context length
"vocab_size": None, # DO NOT SET MANUALLY, will be inferred from the dataset
# model
"n_layer": 12,
"n_head": 12,
"n_embd": 768,
"dropout": 0.0, # for pretraining 0 is good, for finetuning try 0.1+
"bias": False,  # do we use bias inside LayerNorm and Linear layers?
# training
"num_epochs": 1,    # number of epochs to train for
# adamw optimizer
"learning_rate": 6e-4,  # max learning rate
"weight_decay": 1e-1,
"beta1": 0.9,
"beta2": 0.95,
"grad_clip": 1.0,   # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
"decay_lr": True,   # whether to decay the learning rate
"warmup_iters": 2000,   # how many steps to warm up for
"lr_decay_iters": None,     # DO NOT SET MANUALLY, will be set automatically;
                           # should be ~= max_iters per Chinchilla
"min_lr": 6e-5, # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# Distributed training settings
"backend": 'nccl',  # 'nccl', 'gloo', etc. 'nccl' for NVLink and 'gloo' for 'PCI-e' communication
"sharding_strategy": 'full_shard',  # 'full_shard': Parameters, gradients, and optimizer states are sharded
                                    # 'no_shard': Reduced to DDP with no sharding
# system
"device": 'cuda',   # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1' etc., or try 'mps' on macbooks. 
                  # Only use for single GPU training. For multi-GPU training, override with DDP. 
"dtype": 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16', # 'float32', 'bfloat16', or 'float16', the latter will auto implement a GradScaler
"compile": False    # use PyTorch 2.0 to compile the model to be faster; 
                  # Disabled for FSDP
```

You can override the default configuration with an additional YAML file. For example, `./config/shakespear_char.yaml`:

```yaml
# train a miniature character-level Shakespeare model
# good for debugging and playing on macbooks and such

out_dir: 'out-shakespeare-char'
eval_interval: 250 # keep frequent because we'll overfit
eval_iters: 200
log_interval: 10 # don't print too too often

# we expect to overfit on this small dataset, so only save when val improves
always_save_checkpoint: False

wandb_log: True # override via command line if you like
wandb_project: 'shakespeare-char'
wandb_run_name: 'mini-gpt'

dataset: 'shakespeare_char'
gradient_accumulation_steps: 1
batch_size: 64
block_size: 256 # context of up to 256 previous characters

# baby GPT model :)
n_layer: 6
n_head: 6
n_embd: 384
dropout: 0.2

learning_rate: 1e-3 # with baby networks can afford to go a bit higher
min_lr: 1e-4 # learning_rate / 10 usually
beta2: 0.99 # make a bit bigger because number of tokens per iter is small

warmup_iters: 100 # not super necessary potentially
```

To use, run:

```bash
python train.py --config config/shakespear_char.yaml
```

## Usage

### Single-node Training

To train the model on CPU or a single GPU, run:

```bash
python train.py --config path/to/config.yaml
```

### Distributed Training

To train the model using multiple GPUs, use the `torchrun` command.

#### Training on a Single Node

To train the model on a single node with multiple GPUs:

```bash
torchrun --standalone \  # Indicates single-node training
         --nproc_per_node=4 \  # Number of GPUs on the current node (4 in this example)
         train.py \  # Training script
         --config path/to/config.yaml  # Path to the configuration file
```

In this example:
- `--standalone` indicates that the training is performed on a single node.
- `--nproc_per_node` specifies the number of GPUs to use on the current node.

#### Training on Multiple Nodes

To train the model on multiple nodes, follow these steps:

1. **Run on the First (Master) Node**:
   
   ```bash
   torchrun --nproc_per_node=8 \  # Number of GPUs per node
            --nnodes=2 \  # Total number of nodes used for training
            --node_rank=0 \  # Rank of the master node
            --master_addr=123.456.123.456 \  # IP address of the master node
            --master_port=1234 \  # Port on the master node
            train.py  # Training script
            --config path/to/config.yaml  # Path to the configuration file
   ```

2. **Run on the Other Worker Nodes**:

   Ensure the worker nodes can access the master node:

   ```bash
   torchrun --nproc_per_node=8 \  # Number of GPUs per node
            --nnodes=2 \  # Total number of nodes used for training
            --node_rank=1 \  # Rank of the worker node
            --master_addr=123.456.123.456 \  # IP address of the master node
            --master_port=1234 \  # Port on the master node
            train.py  # Training script
            --config path/to/config.yaml  # Path to the configuration file
   ```

In this example:
- `--nnodes` indicates the total number of nodes used for training.
- `--node_rank` denotes the unique rank of the node, which should be within the range [0, 1, ..., nnodes-1].
- `--master_addr` and `--master_port` specify the IP address and port of the master node, respectively. All worker nodes should be able to connect to the master node using these details.
