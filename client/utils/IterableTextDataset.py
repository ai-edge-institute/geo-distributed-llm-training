import numpy as np
import math
import time

from client.utils.utils import print_color
from client.utils.config import ModelTypeEnum

import torch

from torch.utils.data import IterableDataset

class IterableTextDataset(IterableDataset):
    def __init__(self, file_path, block_size, dataset_description, logger, model_name, shuffle=False, base_seed=0, rank=-1, world_size=-1):
        self.block_size = block_size
        
        # Determine dtype based on model type
        if model_name == ModelTypeEnum.llama_1b or model_name == ModelTypeEnum.llama_8b:
            # LLaMA models have large vocab size (~128k), need uint32
            dtype = np.uint32
            print_color(f"Using uint32 for LLaMA model: {model_name}", 'yellow')
            logger.info(f"Using uint32 for LLaMA model: {model_name}")
        elif model_name == ModelTypeEnum.gpt2:
            # GPT models have smaller vocab size (~50k), use uint16
            dtype = np.uint16
            print_color(f"Using uint16 for GPT model: {model_name}", 'yellow')
            logger.info(f"Using uint16 for GPT model: {model_name}")
        else:
            raise ValueError(f"Unsupported model type: {model_name}")
        
        self.data = np.memmap(file_path, dtype=dtype, mode='r')
        self.shuffle = shuffle
        self.base_seed = base_seed
        self.rng = np.random.default_rng(self.base_seed)
        self.rank = rank
        self.world_size = world_size
        self.dataset_description = dataset_description
        self.logger = logger

        start_idx = 0
        end_idx = len(self.data) - self.block_size
        if self.rank != -1 and self.world_size != -1:
            # This is a distributed training case. We need to split the data among the workers
            total_length = len(self.data) - self.block_size
            per_rank = total_length // self.world_size
            start_idx = self.rank * per_rank
            end_idx = start_idx + per_rank if self.rank != self.world_size - 1 else total_length

            self.data = self.data[start_idx:end_idx + self.block_size]

        print(f"Dataset: {self.dataset_description} | Rank {self.rank}: Base seed: {self.base_seed}")
        self.logger.info(f"Dataset: {self.dataset_description} | Rank {self.rank}: Base seed: {self.base_seed}")

        self.start_idx = start_idx   # first window start of this shard in the file (data_shard log line)
        self.data_len = len(self.data) - self.block_size
        print(f"Dataset: {self.dataset_description} | Rank {self.rank}: Data length: {self.data_len} from {start_idx} to {end_idx-1}" if self.rank != -1 else f"Main process: Data length: {self.data_len} from {start_idx} to {end_idx-1}")
        self.logger.info(f"Dataset: {self.dataset_description} | Rank {self.rank}: Data length: {self.data_len} from {start_idx} to {end_idx-1}" if self.rank != -1 else f"Main process: Data length: {self.data_len} from {start_idx} to {end_idx-1}")

        if self.shuffle:
            print_color(f"Dataset: {self.dataset_description} | Shuffling enabled for rank {self.rank}", color='yellow')
            self.logger.info(f"Dataset: {self.dataset_description} | Shuffling enabled for rank {self.rank}")
            
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:  # single-process data loading
            start, end = 0, self.data_len
            worker_id = "main"  # used by the shuffle log line below
        else:  # in a worker process
            per_worker = int(math.ceil(self.data_len / float(worker_info.num_workers)))
            worker_id = worker_info.id
            start = worker_id * per_worker
            end = min(start + per_worker, self.data_len)

        self.logger.info(f"Dataset: {self.dataset_description} | Worker {worker_id if worker_info else 'main'} on rank {self.rank} loading data from {start} to {end-1}")

        # Use a generator for indices instead of a list
        def index_generator():
            indices = np.arange(start, end)
            if self.shuffle:
                start_time = time.time()
                self.rng.shuffle(indices)
                end_time = time.time()
                self.logger.info(f"Dataset: {self.dataset_description} | Time taken to shuffle for worker {worker_id} on rank {self.rank}: {end_time - start_time}")
            for idx in indices:
                yield idx

        indices = index_generator()

        for idx in indices:
            x = torch.from_numpy(self.data[idx:idx+self.block_size].astype(np.int64))
            y = torch.from_numpy(self.data[idx+1:idx+1+self.block_size].astype(np.int64))
            yield x, y

    def __len__(self):
        return self.data_len
