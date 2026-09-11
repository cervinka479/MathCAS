import math
import pandas as pd
import torch
import numpy as np
from typing import Any, cast
from torch.utils.data import DataLoader, TensorDataset
from dataclasses import dataclass
from config.schema import DataConfig, FullConfig
from config import load_config
from utils.profiler import nvtx_range



class FastTensorDataLoader:
    def __init__(self, *tensors, batch_size=32, shuffle=False):
        assert all(t.shape[0] == tensors[0].shape[0] for t in tensors)
        self.tensors = tensors
        self.dataset_size = tensors[0].shape[0]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_batches = (self.dataset_size + batch_size - 1) // batch_size

    def __iter__(self):
        if self.shuffle:
            indices = torch.randperm(self.dataset_size, device=self.tensors[0].device)
        else:
            indices = torch.arange(self.dataset_size, device=self.tensors[0].device)
        for i in range(0, self.dataset_size, self.batch_size):
            batch_idx = indices[i:i+self.batch_size]
            yield tuple(t[batch_idx] for t in self.tensors)

    def __len__(self):
        return self.num_batches

@dataclass
class TensorSplit:
    in_train: torch.Tensor
    out_train: torch.Tensor
    in_val: torch.Tensor
    out_val: torch.Tensor


_DATA_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def _build_cache_key(config: DataConfig) -> str:
    in_cols = ",".join(config.in_cols)
    out_cols = ",".join(config.out_cols)
    return f"{config.path_to_data}|{config.num_samples}|{in_cols}|{out_cols}"

def to_tensor(data: np.ndarray, unsqueeze: bool = False) -> torch.Tensor:
    data_f32 = np.asarray(data, dtype=np.float32)
    tensor = torch.from_numpy(data_f32)
    return tensor.unsqueeze(1) if unsqueeze else tensor

def extract_data(config: DataConfig, use_cache: bool = True) -> tuple[np.ndarray, np.ndarray]:
    cache_key = _build_cache_key(config)
    if use_cache and cache_key in _DATA_CACHE:
        return _DATA_CACHE[cache_key]

    dtype_map = {col: "float32" for col in (config.in_cols + config.out_cols)}
    df: pd.DataFrame = pd.read_csv(
        config.path_to_data,
        usecols=config.in_cols + config.out_cols,
        nrows=config.num_samples,
        dtype=cast(Any, dtype_map),
    )

    inputs = df[config.in_cols].to_numpy(dtype=np.float32, copy=False)
    outputs = df[config.out_cols].to_numpy(dtype=np.float32, copy=False)

    if use_cache:
        _DATA_CACHE[cache_key] = (inputs, outputs)

    return inputs, outputs

def split_data(
    inputs: np.ndarray,
    outputs: np.ndarray,
    val_split: float,
    shuffle: bool = True
) -> TensorSplit:
    num_samples = inputs.shape[0]
    val_size = int(num_samples * val_split)
    val_size = max(1, min(val_size, num_samples - 1))

    if shuffle:
        rng = np.random.default_rng(42)
        indices = rng.permutation(num_samples)
        val_idx = indices[:val_size]
        train_idx = indices[val_size:]
        in_train = inputs[train_idx]
        out_train = outputs[train_idx]
        in_val = inputs[val_idx]
        out_val = outputs[val_idx]
    else:
        split_idx = num_samples - val_size
        in_train = inputs[:split_idx]
        out_train = outputs[:split_idx]
        in_val = inputs[split_idx:]
        out_val = outputs[split_idx:]

    return TensorSplit(
        in_train=to_tensor(in_train),
        out_train=to_tensor(out_train),
        in_val=to_tensor(in_val),
        out_val=to_tensor(out_val)
    )

def create_dataloaders(
    in_train: torch.Tensor,
    out_train: torch.Tensor,
    in_val: torch.Tensor,
    out_val: torch.Tensor,
    batch_size: int,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:

    with nvtx_range("Create Dataloaders", color="blue"):
        train_loader = DataLoader(
            TensorDataset(in_train, out_train),
            batch_size=batch_size,
            shuffle=True,
<<<<<<< Updated upstream
            num_workers=0,
            pin_memory=True
=======
            num_workers=num_workers,
            pin_memory=pin_memory,
>>>>>>> Stashed changes
        )
        
        val_loader = DataLoader(
            TensorDataset(in_val, out_val),
            batch_size=batch_size,
            shuffle=False,
<<<<<<< Updated upstream
            num_workers=0,
            pin_memory=True
=======
            num_workers=num_workers,
            pin_memory=pin_memory,
>>>>>>> Stashed changes
        )
    return train_loader, val_loader

def create_fast_dataloaders(
    in_train: torch.Tensor,
    out_train: torch.Tensor,
    in_val: torch.Tensor,
    out_val: torch.Tensor,
    batch_size: int
) -> tuple[FastTensorDataLoader, FastTensorDataLoader]:
    train_loader = FastTensorDataLoader(in_train, out_train, batch_size=batch_size, shuffle=True)
    val_loader = FastTensorDataLoader(in_val, out_val, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader

def prepare_dataloaders(
    data_config: DataConfig,
    epoch: int = 0,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader]:
    from utils.profiler import nvtx_range

    with nvtx_range("Extract Data", color="blue"):
        inputs, outputs = extract_data(data_config, use_cache=True)

    with nvtx_range("Split Data", color="blue"):
        tensor_split = split_data(inputs, outputs, data_config.val_split, data_config.shuffle)

    # Sliding window logic
    sliding_window = data_config.sliding_window
    if sliding_window is not None and sliding_window > 0:
        train_size = tensor_split.in_train.shape[0]
        window_size = sliding_window
        num_windows = math.ceil(train_size / window_size)
        window_idx = epoch % num_windows
        start = window_idx * window_size
        end = min(start + window_size, train_size)
        in_train_window = tensor_split.in_train[start:end]
        out_train_window = tensor_split.out_train[start:end]
    else:
        in_train_window = tensor_split.in_train
        out_train_window = tensor_split.out_train

    train_loader, val_loader = create_dataloaders(
        in_train_window,
        out_train_window,
        tensor_split.in_val,
        tensor_split.out_val,
        batch_size=data_config.batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader