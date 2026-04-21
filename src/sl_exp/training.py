from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn

from .data import build_dataset
from .manifest_loader import ExperimentManifest
from .models import build_model
from .runtime import RuntimeConfig, resolve_runtime_config
from .transcript import dump_transcripts_for_loader


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


_TORCH_RUNTIME_CONFIGURED = False
_RUNTIME_CONFIG: RuntimeConfig | None = None

def configure_torch_runtime() -> RuntimeConfig:
    global _TORCH_RUNTIME_CONFIGURED, _RUNTIME_CONFIG
    if _TORCH_RUNTIME_CONFIGURED:
        assert _RUNTIME_CONFIG is not None
        return _RUNTIME_CONFIG
    config = resolve_runtime_config()
    os.environ['OMP_NUM_THREADS'] = str(config.torch_threads)
    os.environ['MKL_NUM_THREADS'] = str(config.torch_threads)
    torch.set_num_threads(config.torch_threads)
    try:
        torch.set_num_interop_threads(config.interop_threads)
    except RuntimeError:
        pass
    _RUNTIME_CONFIG = config
    _TORCH_RUNTIME_CONFIGURED = True
    return config


class PlainSLTrainer:
    def __init__(
        self,
        manifest: ExperimentManifest,
        dataset_id: str,
        model_id: str,
        seed: int,
        device: str = 'cpu',
        label_pool_fraction: float | None = None,
    ) -> None:
        self.manifest = manifest
        self.dataset_id = dataset_id
        self.model_id = model_id
        self.seed = seed
        self.device = device
        self.runtime_config = configure_torch_runtime()
        set_global_seed(seed)
        self.dataset = build_dataset(dataset_id=dataset_id, seed=seed, label_pool_fraction=label_pool_fraction)
        self.model = build_model(model_id=model_id, input_shape=self.dataset.input_shape, num_classes=self.dataset.num_classes).to(device)
        self.criterion = nn.CrossEntropyLoss(reduction='none')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    def train_and_dump(
        self,
        *,
        epochs: int,
        checkpoints: list[int],
        batch_size: int,
        output_root: str | Path,
        extract_samples: int,
        label_extract_samples: int | None = None,
        label_pool_fraction: float | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
        progress_batch_stride: int = 1,
    ) -> dict[str, object]:
        train_loader = self.dataset.train_loader(batch_size=batch_size, num_workers=self.runtime_config.data_workers)
        label_extract_samples = extract_samples if label_extract_samples is None else max(1, int(label_extract_samples))
        eval_loader = self.dataset.eval_loader(batch_size=min(batch_size, extract_samples), num_workers=self.runtime_config.data_workers)
        label_eval_loader = self.dataset.label_eval_loader(
            batch_size=min(batch_size, label_extract_samples),
            num_workers=self.runtime_config.data_workers,
        )
        batches_per_epoch = len(train_loader)
        checkpoints = sorted(set(checkpoints))
        dump_paths: list[str] = []
        progress_batch_stride = max(1, progress_batch_stride)
        if progress_callback is not None:
            progress_callback({
                'event': 'training_started',
                'dataset_id': self.dataset_id,
                'model_id': self.model_id,
                'seed': self.seed,
                'epochs': epochs,
                'batches_per_epoch': batches_per_epoch,
            })
        for epoch in range(1, epochs + 1):
            self.model.train()
            pending_batch_delta = 0
            for batch_index, (x, y) in enumerate(train_loader, start=1):
                x = x.to(self.device)
                y = y.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                logits = self.model(x)
                loss = self.criterion(logits, y).mean()
                loss.backward()
                self.optimizer.step()
                pending_batch_delta += 1
                if progress_callback is not None and (pending_batch_delta >= progress_batch_stride or batch_index == batches_per_epoch):
                    progress_callback({
                        'event': 'training_progress',
                        'dataset_id': self.dataset_id,
                        'model_id': self.model_id,
                        'seed': self.seed,
                        'epoch': epoch,
                        'epochs': epochs,
                        'batch_index': batch_index,
                        'batches_per_epoch': batches_per_epoch,
                        'batch_delta': pending_batch_delta,
                    })
                    pending_batch_delta = 0
            if epoch in checkpoints:
                paths = dump_transcripts_for_loader(
                    model=self.model,
                    loader=eval_loader,
                    label_loader=label_eval_loader,
                    criterion=self.criterion,
                    dataset_id=self.dataset_id,
                    model_id=self.model_id,
                    checkpoint=epoch,
                    seed=self.seed,
                    output_root=output_root,
                    max_samples=extract_samples,
                    label_max_samples=label_extract_samples,
                    device=self.device,
                )
                dump_paths.extend(str(p) for p in paths)
                if progress_callback is not None:
                    progress_callback({
                        'event': 'checkpoint_dumped',
                        'dataset_id': self.dataset_id,
                        'model_id': self.model_id,
                        'seed': self.seed,
                        'checkpoint': epoch,
                        'epochs': epochs,
                        'path_count': len(paths),
                    })
        if progress_callback is not None:
            progress_callback({
                'event': 'training_completed',
                'dataset_id': self.dataset_id,
                'model_id': self.model_id,
                'seed': self.seed,
                'epochs': epochs,
                'batches_per_epoch': batches_per_epoch,
            })
        return {
            'dataset_id': self.dataset_id,
            'model_id': self.model_id,
            'seed': self.seed,
            'epochs': epochs,
            'checkpoints': checkpoints,
            'batches_per_epoch': batches_per_epoch,
            'runtime_config': {
                'available_cpus': self.runtime_config.available_cpus,
                'torch_threads': self.runtime_config.torch_threads,
                'data_workers': self.runtime_config.data_workers,
                'interop_threads': self.runtime_config.interop_threads,
            },
            'cut_ids': list(self.model.cut_ids),
            'extract_samples': extract_samples,
            'label_extract_samples': label_extract_samples,
            'label_pool_fraction': label_pool_fraction,
            'dump_paths': dump_paths,
        }
