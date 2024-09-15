import os
import sys
# Change the current working directory to the parent directory
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
os.chdir(parent_dir)
# Add the parent directory to the system path to access scripts in it
sys.path.append(parent_dir)

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset
from torch.utils.data import DistributedSampler
import time
import math
from utils.utils import print_color


class TextDataset(IterableDataset):
    def __init__(self, file_path, block_size, shuffle=False, base_seed=0):
        self.block_size = block_size
        self.data = np.memmap(file_path, dtype=np.uint16, mode='r')
        self.data_len = len(self.data) - self.block_size
        self.shuffle = shuffle
        self.epoch = 0
        self.base_seed = base_seed

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:  # single-process data loading
            start, end = 0, self.data_len
        else:  # in a worker process
            per_worker = int(math.ceil(self.data_len / float(worker_info.num_workers)))
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = min(start + per_worker, self.data_len)

        indices = list(range(start, end))
        if self.shuffle:
            start_time = time.time()
            # Use a local random number generator to avoid interference
            rng = np.random.default_rng(self.base_seed + self.epoch)
            rng.shuffle(indices)
            end_time = time.time()
            print_color(f"Time taken to shuffle for worker {worker_id}: {end_time - start_time}", color='red')

        self.epoch += 1  # Increment epoch counter

        for idx in indices:
            x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
            y = torch.from_numpy(self.data[idx+1:idx+1+self.block_size].astype(np.int64))
            yield x, y

    def __len__(self):
        return self.data_len

class SimpleTextDataset(IterableDataset):
    def __init__(self, file_path, block_size):
        self.block_size = block_size
        self.data = np.memmap(file_path, dtype=np.uint16, mode='r')
        self.data_len = len(self.data) - self.block_size

    def __iter__(self):
        for idx in range(self.data_len):
            x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
            y = torch.from_numpy(self.data[idx+1:idx+1+self.block_size].astype(np.int64))
            yield x, y

    def __len__(self):
        return self.data_len
    
def init_dataloader(config, dist_training, dataloader_workers=8):
    # TODO: We can make this more general by allowing different process with diff. batch sizes
    data_dir = os.path.join('data', config['dataset'])
    train_file_path = os.path.join(data_dir, 'train.bin')
    val_file_path = os.path.join(data_dir, 'val.bin')

    # Create datasets
    # train_dataset = TextDataset(train_file_path, config['block_size'])
    # val_dataset = TextDataset(val_file_path, config['block_size'])
    train_dataset = SimpleTextDataset(train_file_path, config['block_size'])
    val_dataset = SimpleTextDataset(val_file_path, config['block_size'])

    rank = int(os.environ.get('RANK', -1))
    world_size = int(os.environ.get('WORLD_SIZE', -1))

    # Create samplers
    if dist_training:
        assert rank != -1 and world_size != -1
        # For training, each rank trains on the whole dataset
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        # For validation, the valid dataset is split among the ranks
        val_sampler = DistributedSampler(val_dataset, rank=rank, num_replicas=world_size, shuffle=True)
    else:
        train_sampler, val_sampler = None, None

    # Create data loaders
    device = config['device']
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    if device_type == 'cuda':
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                                pin_memory=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=config['eval_batch_size'],
                                pin_memory=True, num_workers=dataloader_workers, persistent_workers=True)
    else:
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=(train_sampler is None), sampler=train_sampler, 
                                  persistent_workers=True)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=(val_sampler is None), sampler=val_sampler, 
                                persistent_workers=True)

    return train_loader, val_loader

config = {
    'dataset': 'openwebtext',
    'block_size': 512,
    'batch_size': 16,
    'eval_batch_size': 128,
    'device': 'cuda'
}

print("Initializing dataloader")
train_loader, val_loader = init_dataloader(config, dist_training=False)

print("Starting to load data")

start_time = time.time()
for i, (x, y) in enumerate(train_loader):
    print(f"X: {x.flatten()[:5]}")
    print(f"Y: {y.flatten()[:5]}")
    print(f"Time taken: {time.time() - start_time}")
    start_time = time.time()