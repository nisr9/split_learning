from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from .models import SplitBackbone


def _flatten_feature(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1).cpu()


def _per_sample_cut_gradients(losses: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return torch.autograd.grad(losses.sum(), z)[0].detach()


def _truncate_payload(payload: dict[str, list[torch.Tensor]], max_samples: int | None) -> dict[str, torch.Tensor]:
    x_tensor = torch.cat(payload['x'], dim=0)
    y_tensor = torch.cat(payload['y'], dim=0)
    z_tensor = torch.cat(payload['z'], dim=0)
    g_tensor = torch.cat(payload['g'], dim=0)
    if max_samples is not None:
        x_tensor = x_tensor[:max_samples]
        y_tensor = y_tensor[:max_samples]
        z_tensor = z_tensor[:max_samples]
        g_tensor = g_tensor[:max_samples]
    return {
        'x': x_tensor,
        'y': y_tensor,
        'z': z_tensor,
        'g': g_tensor,
    }


def _balanced_label_indices(labels: torch.Tensor, max_samples: int, seed: int) -> torch.Tensor:
    labels = labels.reshape(-1).long()
    total = int(labels.numel())
    if max_samples >= total:
        return torch.arange(total, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    per_class: dict[int, torch.Tensor] = {}
    positions: dict[int, int] = {}
    for cls in labels.unique(sorted=True):
        cls_id = int(cls.item())
        cls_idx = torch.nonzero(labels == cls, as_tuple=False).reshape(-1)
        perm = cls_idx[torch.randperm(cls_idx.numel(), generator=generator)]
        per_class[cls_id] = perm
        positions[cls_id] = 0
    selected: list[int] = []
    ordered_classes = sorted(per_class)
    while len(selected) < max_samples:
        progress = False
        for cls_id in ordered_classes:
            pos = positions[cls_id]
            cls_idx = per_class[cls_id]
            if pos >= cls_idx.numel():
                continue
            selected.append(int(cls_idx[pos].item()))
            positions[cls_id] = pos + 1
            progress = True
            if len(selected) >= max_samples:
                break
        if not progress:
            break
    return torch.tensor(sorted(selected), dtype=torch.long)


def _select_label_payload(
    payload: dict[str, torch.Tensor],
    *,
    label_max_samples: int | None,
    seed: int,
) -> tuple[dict[str, torch.Tensor], str]:
    if label_max_samples is None:
        return payload, 'shared'
    labels = payload['y']
    indices = _balanced_label_indices(labels, label_max_samples, seed=seed)
    return {
        key: tensor.index_select(0, indices) for key, tensor in payload.items()
    }, 'class_balanced_round_robin'


def _artifact_metadata(
    *,
    dataset_id: str,
    model_id: str,
    cut_id: str,
    checkpoint: int,
    seed: int,
    tensors: dict[str, torch.Tensor],
    dump_format_version: str,
    sample_role: str,
    sample_strategy: str,
    base_sample_count: int | None = None,
) -> dict[str, Any]:
    x_tensor = tensors['x']
    y_tensor = tensors['y']
    z_tensor = tensors['z']
    g_tensor = tensors['g']
    metadata: dict[str, Any] = {
        'dataset_id': dataset_id,
        'model_id': model_id,
        'cut_id': cut_id,
        'checkpoint': checkpoint,
        'seed': seed,
        'num_samples': int(x_tensor.shape[0]),
        'input_shape': list(x_tensor.shape[1:]),
        'z_shape': list(z_tensor.shape[1:]),
        'g_shape': list(g_tensor.shape[1:]),
        'x_flat_dim': int(_flatten_feature(x_tensor).shape[1]),
        'z_flat_dim': int(_flatten_feature(z_tensor).shape[1]),
        'g_flat_dim': int(_flatten_feature(g_tensor).shape[1]),
        'dump_format_version': dump_format_version,
        'sample_role': sample_role,
        'sample_strategy': sample_strategy,
    }
    if base_sample_count is not None:
        metadata['base_num_samples'] = int(base_sample_count)
    return metadata


def dump_transcripts_for_loader(
    *,
    model: SplitBackbone,
    loader: DataLoader,
    label_loader: DataLoader | None,
    criterion: nn.Module,
    dataset_id: str,
    model_id: str,
    checkpoint: int,
    seed: int,
    output_root: str | Path,
    max_samples: int | None,
    label_max_samples: int | None,
    device: str,
) -> list[Path]:
    model.eval()
    def collect(loader_obj: DataLoader, limit: int | None) -> dict[str, dict[str, list[torch.Tensor]]]:
        bag_local: dict[str, dict[str, list[torch.Tensor]]] = {
            cut_id: {'x': [], 'y': [], 'z': [], 'g': []} for cut_id in model.cut_ids
        }
        seen = 0
        for x, y in loader_obj:
            x = x.to(device)
            y = y.to(device)
            cut_outputs = model.forward_to_all_cuts(x)
            for cut_id, z_raw in cut_outputs.items():
                z = z_raw.detach().requires_grad_(True)
                logits = model.forward_from_cut(cut_id, z)
                losses = criterion(logits, y)
                g = _per_sample_cut_gradients(losses, z)
                bag_local[cut_id]['x'].append(x.detach().cpu())
                bag_local[cut_id]['y'].append(y.detach().cpu())
                bag_local[cut_id]['z'].append(z.detach().cpu())
                bag_local[cut_id]['g'].append(g.cpu())
            seen += x.shape[0]
            if limit is not None and seen >= limit:
                break
        return bag_local

    base_bag = collect(loader, max_samples)
    label_bag = base_bag if label_loader is None else collect(label_loader, label_max_samples)

    out_paths: list[Path] = []
    for cut_id, payload in base_bag.items():
        artifact_dir = Path(output_root) / dataset_id / model_id / cut_id / f'checkpoint_{checkpoint:04d}' / f'seed_{seed:02d}'
        artifact_dir.mkdir(parents=True, exist_ok=True)
        base_tensors = _truncate_payload(payload, max_samples=max_samples)
        label_payload = label_bag[cut_id]
        pooled_tensors = _truncate_payload(label_payload, max_samples=label_max_samples)
        base_metadata = _artifact_metadata(
            dataset_id=dataset_id,
            model_id=model_id,
            cut_id=cut_id,
            checkpoint=checkpoint,
            seed=seed,
            tensors=base_tensors,
            dump_format_version='step2.v2',
            sample_role='shared',
            sample_strategy='prefix',
        )
        label_tensors, label_strategy = _select_label_payload(
            pooled_tensors,
            label_max_samples=label_max_samples,
            seed=(seed * 10_000) + checkpoint,
        )
        label_metadata = _artifact_metadata(
            dataset_id=dataset_id,
            model_id=model_id,
            cut_id=cut_id,
            checkpoint=checkpoint,
            seed=seed,
            tensors=label_tensors,
            dump_format_version='step2.v2',
            sample_role='label',
            sample_strategy=label_strategy,
            base_sample_count=base_metadata['num_samples'],
        )
        base_metadata['label_companion_path'] = 'transcripts_label.pt'
        label_metadata['base_transcript_path'] = 'transcripts.pt'
        torch.save({'metadata': base_metadata, **base_tensors}, artifact_dir / 'transcripts.pt')
        (artifact_dir / 'metadata.json').write_text(json.dumps(base_metadata, indent=2))
        out_paths.append(artifact_dir / 'transcripts.pt')
        if label_max_samples is not None:
            torch.save({'metadata': label_metadata, **label_tensors}, artifact_dir / 'transcripts_label.pt')
            (artifact_dir / 'metadata_label.json').write_text(json.dumps(label_metadata, indent=2))
    return out_paths
