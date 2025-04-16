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

## Create Custom Containers for Colosseum

### Working on a Container Locally For Running on Colosseum SRNs
#### **Download the Base Image from the File Proxy Server to a Local Folder:**  
Note that you need to make sure you've set up the [SSH proxy](https://colosseumneu.freshdesk.com/support/solutions/articles/61000253369-ssh-proxy-setup) and uploaded [SSH public keys](https://colosseumneu.freshdesk.com/support/solutions/articles/61000253402-upload-ssh-public-keys) beforehand.

```bash
rsync -vP -e ssh <user-id>@file-proxy:/share/nas/common/<base-image-name>.tar.gz <local path>
```

In this code, replace: 
- `<user-id>` with your actual user ID.
- `<base-image-name>.tar.gz` with the name of the base image you need. (for example `base-2204.tar.gz`)
- `<local path>` with the path where you want to save the file locally.

One point to keep in mind is that based on my experience, it’s better to use “base-2204" base image for our purposes. (it’s password is “ChangeMe” which the above link also walks you through how to change it later on if you prefer to do so).

#### **Import the LXC Image:**

```bash
lxc image import <local path to .tar.gz>/<base-image-name>.tar.gz --alias <image-name>
```
In this code replace: 
- `<local path to .tar.gz>` with the path on your local system where the `.tar.gz` file is located.
- `<base-image-name>.tar.gz`: Replace this with the actual name of your base image file (e.g., for example `base-2204.tar.gz`).
- `<image-name>` with a short, descriptive name that you want to use to refer to the imported image in future LXC commands.

After importing your LXC image, you can verify that it appears in the list of available images by using the following command:
```bash 
lxc image list
```
Check the output to ensure that your imported image is listed.

---
### Initializing and Running a Container
#### **Initialize a Container**
```bash 
lxc init local:<image-name> <container-name>
```
In this code, replace: 
- `<image-name>` with the name of image created in the last step. 
- `<container-name>` with a name you want to assign to your new container.


#### **Start the Container** 
```bash
lxc start <container-name>
```
You need to replace `<container-name>` with the name of the container you initialized in the previous step. This command starts the container, making it ready for use.

#### **Log into the Container**
To install the necessary packages and clone the repository inside your LXC container, you first need to log into the container’s shell. Use the following command:

```bash 
lxc exec <container-name> /bin/bash
```
Replace `<container-name>` with the name of your running container. 


##### **if the internet connection doesn't work inside the container:**
Start the container like normal: 
```bash
lxc start <container-name>
```
Then run: 
```bash
lxc exec <container-name> -- dhclient
```
Then enter the container as you did before by running: 
```bash 
lxc exec <container-name> /bin/bash
```
Run `nano /etc/resolv.conf` to open the DNS configuration file in the terminal using the nano text editor and add these lines:
```bash 
nameserver 8.8.8.8 
nameserver 8.8.4.4 
```
After saving the changes, run `ping google.com` to verify that the container is connected to the internet.

---
### Installing Applications/Packages on Your Container:
Next Steps Inside the Container:
####  **Update the Package List:**
   ```bash
   apt update
   ```

#### **Install Miniconda:**
   ```bash 
   wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
   bash Miniconda3-latest-Linux-x86_64.sh
   source ~/.bashrc
   ```

#### **Create a Conda Environment:**
   ```bash 
   conda create -n <env-name>
   ```
   Replace `<env-name>` with the name of your environment. 

#### **Activate the Conda Environment:**
   ```bash 
   conda activate <env-name>
   ```

#### **Clone the Repository (this repository!):** 
   ```bash 
   git clone git@github.com:ziyueluocs/Decentralized-LLM-Pretraining.git
   ```

Go to the Decentralized-LLM-Pretraining directory. You can switch to a different branch with:
   ```bash
   git checkout branch_name
   ``` 
   if needed.  Replace `branch_name` with the name of the desired branch. You can list all the available branches with:
   ```bash
   git branch -a
   ```

#### 📦 **Install the Necessary Packages to Run the Code**

The following packages are required or recommended. 

##### **🔧 PyTorch with GPU Support + TQDM**
```bash
# Install PyTorch with GPU support (adjust pytorch-cuda version if needed)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install tqdm from conda-forge
conda install -c conda-forge tqdm

```

##### **📡 gRPC and Protobuf**
```bash 
pip install grpcio==1.66.0
pip install grpcio-tools==1.66.0
pip install protobuf==5.27.2
```

##### **🤗 Transformers + PEFT (LoRA)**
```bash 
pip install peft==0.12.0 transformers==4.44.2
```


##### **Other Dependencies**
```bash 
pip install pyyaml datasets
```

**✅ Verify Installation**
You can run the following commands to confirm that all required packages are installed correctly:
```bash
python -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
python -c "import torchvision; print('torchvision:', torchvision.__version__)"
python -c "import tqdm; print('tqdm:', tqdm.__version__)"
python -c "import grpc; print('grpcio: OK')"  # grpcio-tools shares version
python -c "import google.protobuf; print('protobuf: OK')"
python -c "import transformers; print('transformers:', __import__('transformers').__version__)"
python -c "import peft; print('peft:', peft.__version__)"
python -c "import yaml; print('pyyaml: OK')"
python -c "import datasets; print('datasets:', __import__('datasets').__version__)"
```
   
---
### Preparing the Custom Image for Upload
After customizing your container and ensuring that everything is functioning correctly, you can prepare the custom image for upload by following these steps:

#### **Exit and Stop the Container:**
```bash
exit
lxc stop <container-name>
```
Replace `<container-name>` with the name of your container from the previous steps.


#### **Publish the Modified Container to Your Local Image Store:**
```bash 
lxc publish <container-name> --alias <new-image-name>
```
In this code, replace `<container-name>` with the name of your container and `<new-image-name>` with a new alias for your image. Make sure the alias only includes letters, numbers, and dashes (`-`).

#### **Export the Image to a Local Tarball:**
```bash 
lxc image export <new-image-name> <path to tarball>/<tarball-name>
```

In this code, replace:
- `<new-image-name>` with the alias of your newly published image.
- `<path-to-tarball>` with the directory path where you want to save the tarball
- `<tarball-name>` with the desired name for the tarball (omit `.tar.gz`, as it will be added automatically)

#### **Important Notes:**
- In Colosseum, ensure that image names include only letters, numbers, and dashes. Avoid using special characters or spaces.
- The `.tar.gz` extension is automatically appended when exporting the image, so you don’t need to add it manually.

---
### Uploading the Image to Colosseum File Proxy Server

Customized container images should be uploaded to this path on the File Proxy Server: `/share/nas/<your-team-name>/images`.

Run the following command on your local machine to upload:

```bash
rsync -vP -e ssh <local path to customized image>/<image name> <user-id>@file-proxy:/share/nas/<your-team-name>/images
```

In this code, replace: 
- `<local path to customized image>` with the path where your tarball is located.
- `<image name>` with the name of your tarball.
- `<user-id>` with your username on the File Proxy Server.
- `<your-team-name>` with your team’s designated name. (e.g. llmfinetune)

After uploading, change the permissions for the image on the File Proxy Server to ensure that the SRN controller can import and load the container at reservation time:

```bash 
chmod 755 <image-name>
```
Replace `<image-name>` with the name of your uploaded image.

#### 🐳 **Create Docker Images for GPU Clients on the DGX**

As the next step, you need to create Docker images for the GPU clients on the DGX, using the same steps discussed earlier for building the LXD images.

> **Note**: The DGX is connected to the internet, so you can install the required libraries directly on Colosseum. However, it's easier to make sure everything is installed and tested locally before uploading the image.

After preparing the Docker image, make a reservation on Colosseum. As the architecture below suggests, you need to reserve **(#clients + 1) SRNs** and **#clients GPUs**.

![Model Architecture](images/colosseum_arch.png)


#### 🧪 **Running the Experiment on Colosseum**

##### 🔐 **SSH into the Colosseum Gateway**
```bash
ssh colosseum-gw
```

Open terminal windows, one for each client, server SRN, and GPUs.

---

##### 📡 **Log into the Reserved SRNs**
In each terminal window, connect to a reserved SRN node:

```bash
ssh root@<team-name>-<SRN-ID>
```

Replace:
- `<team-name>` with your team’s name.
- `<SRN-ID>` with the ID of the SRN.

---

##### 🎮 **Log into the Reserved GPUs (DGX Machines)**
Colosseum provides the SSH commands for accessing reserved DGX GPU nodes via the web interface.

---

#### 🔗 **Connect Client SRNs to DGX GPUs**

On **each SRN**, run:
```bash
ifconfig can0
# Use the third part of the can0 IP address as <can0-SRN-ID>

route add default gw 172.18.<can0-SRN-ID>.1
ip r
# Expected output:
# default via 172.18.<can0-SRN-ID>.1 dev can0

ping 10.100.13.153  # Check connectivity to the DGX
```

On the **DGX**, install and run netcat:
```bash
sudo apt update
sudo apt install -y netcat
nc -vw 3 <SRN-ip> 22  # Replace <SRN-ip> with the IP of the client SRN
```

---

#### 🔁 **Enable Port Forwarding (as shown below)**

![Model Architecture](images/colosseum_arch.png)

##### 🔧 **On the Router SRN**
```bash
ssh root@<router-SRN-ID>

# Edit sysctl config
vi /etc/sysctl.conf
# Add or uncomment the line:
net.ipv4.ip_forward=1

# Apply forwarding rules
iptables -t nat -A POSTROUTING -j MASQUERADE
echo 1 > /proc/sys/net/ipv4/conf/all/accept_redirects
```

##### 🛰️ **On the Server SRN**
```bash
ssh root@<server-SRN-ID>
ip route add <GPU-IP>/32 via <col0-IP>
```

---

#### 🚀 **Run the Experiment from the DGX**

From the **GPU client node**, set up port forwarding:

```bash
ssh -fN -L 127.0.0.1:<DGX-port>:localhost:<server-SRN-port> -J root@<router-SRN-can0-ip> root@<server-SRN-col0-ip>
```

> 🔁 Update `rpc_master_port` in your bash or Python config (e.g., in `run_worker0.py`) based on the port used above.  
> If the assigned port is `4243`, use `rpc_master_port = 4243`

Finally, run your client process:
```bash
bash run_worker0.py localhost
```

<!-- 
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
- `--master_addr` and `--master_port` specify the IP address and port of the master node, respectively. All worker nodes should be able to connect to the master node using these details. -->
