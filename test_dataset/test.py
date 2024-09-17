import os
import sys
# Change the current working directory to the parent directory
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
os.chdir(parent_dir)
# Add the parent directory to the system path to access scripts in it
sys.path.append(parent_dir)

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset
from torch.utils.data import DistributedSampler
import time
import math
import random
import gc
from utils.utils import print_color


class TextDataset(Dataset):
    def __init__(self, file_path, block_size):
        self.block_size = block_size
        self.data = np.memmap(file_path, dtype=np.uint16, mode='r')

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # Get one block of data
        x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
        y = torch.from_numpy(self.data[idx+1:idx+1+self.block_size].astype(np.int64))
        return x, y

class IterableTextDataset(IterableDataset):
    def __init__(self, file_path, block_size, shuffle=False, base_seed=0):
        self.block_size = block_size
        self.data = np.memmap(file_path, dtype=np.uint16, mode='r')

        self.data_len = len(self.data) - self.block_size
        print(f"Data length: {self.data_len}")
        self.shuffle = shuffle
        self.base_seed = base_seed

        self.rng = np.random.default_rng(self.base_seed)

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:  # single-process data loading
            start, end = 0, self.data_len
        else:  # in a worker process
            per_worker = int(math.ceil(self.data_len / float(worker_info.num_workers)))
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = min(start + per_worker, self.data_len)

        print(f"Worker {worker_id if worker_info else 'main'} loading data from {start} to {end}")

        # Use a generator for indices instead of a list
        def index_generator():
            indices = np.arange(start, end)
            if self.shuffle:
                print_color(f"Shuffling enabled for worker {worker_id if worker_info else 'main'}", color='yellow')
                start_time = time.time()
                self.rng.shuffle(indices)
                end_time = time.time()
                print_color(f"Time taken to shuffle for worker {worker_id}: {end_time - start_time}", color='red')
            for idx in indices:
                yield idx

        indices = index_generator()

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
        print(f"Data length: {self.data_len}")
    def __iter__(self):
        for idx in range(self.data_len):
            x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
            y = torch.from_numpy(self.data[idx+1:idx+1+self.block_size].astype(np.int64))
            yield x, y

    def __len__(self):
        return self.data_len
    
class ShuffleDataset(torch.utils.data.IterableDataset):
  def __init__(self, dataset, buffer_size):
    super().__init__()
    self.dataset = dataset
    self.buffer_size = buffer_size

  def __iter__(self):
    shufbuf = []
    try:
      dataset_iter = iter(self.dataset)
      for i in range(self.buffer_size):
        shufbuf.append(next(dataset_iter))
    except:
      self.buffer_size = len(shufbuf)

    try:
      while True:
        try:
          item = next(dataset_iter)
          evict_idx = random.randint(0, self.buffer_size - 1)
          yield shufbuf[evict_idx]
          shufbuf[evict_idx] = item
        except StopIteration:
          break
      while len(shufbuf) > 0:
        yield shufbuf.pop()
    except GeneratorExit:
      pass

def init_dataloader(config, dist_training, num_workers=4):
    # TODO: We can make this more general by allowing different process with diff. batch sizes
    data_dir = os.path.join('data', config['dataset'])
    train_file_path = os.path.join(data_dir, 'train.bin')
    val_file_path = os.path.join(data_dir, 'val.bin')

    # Create datasets
    train_dataset = IterableTextDataset(train_file_path, config['block_size'], shuffle=True, base_seed=42)
    # train_dataset = SimpleTextDataset(train_file_path, config['block_size'])
    # train_dataset = ShuffleDataset(train_dataset, buffer_size=1000000)

    rank = int(os.environ.get('RANK', -1))
    world_size = int(os.environ.get('WORLD_SIZE', -1))

    # Create data loaders
    device = config['device']
    device_type = 'cuda' if 'cuda' in device else 'cpu'
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'],
                            pin_memory=True, num_workers=num_workers, persistent_workers=True)

    return train_loader

config = {
    'dataset': 'openwebtext',
    'block_size': 512,
    'batch_size': 16,
    'eval_batch_size': 128,
    'device': 'cuda'
}

print("Initializing dataloader")
train_loader = init_dataloader(config, dist_training=False)

print("Starting to load data")

start_time = time.time()
for i, (x, y) in enumerate(train_loader):
    print(f"X: {x.flatten()[:5]}")
    print(f"Y: {y.flatten()[:5]}")
    print(f"Time taken: {time.time() - start_time}")
    start_time = time.time()
    break 