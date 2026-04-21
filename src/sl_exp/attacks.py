from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import os
import warnings
from math import floor
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torch import nn

from .enums import AttackFamily, Channel
from .runtime import resolve_runtime_config
from .schemas import AttackSpec, ExperimentManifest, TrackSpec

_EPS = 1e-8
_SUPPORTED_FAMILIES = {
    AttackFamily.LINEAR_RECON,
    AttackFamily.MLP_RECON,
    AttackFamily.LINEAR_LABEL,
    AttackFamily.MLP_LABEL,
    AttackFamily.SIMILARITY_LABEL,
    AttackFamily.FORA,
    AttackFamily.SDAR,
    AttackFamily.GRAMSSAT,
}
_ATTACK_WORKER_MANIFEST: ExperimentManifest | None = None
_ATTACK_WORKER_ATTACK_ID: str | None = None
_ATTACK_WORKER_TRACK_ID: str | None = None


def _parse_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw in {None, ''}:
        return None
    value = int(raw)
    if value < 0:
        raise ValueError(f'{name} must be non-negative, got {value}.')
    return value


def _parse_float_env(name: str) -> float | None:
    raw = os.environ.get(name)
    if raw in {None, ''}:
        return None
    value = float(raw)
    if value < 0:
        raise ValueError(f'{name} must be non-negative, got {value}.')
    return value


def _reconstruction_privacy_score_name() -> str:
    value = (os.environ.get('SL_RECON_PRIVACY_SCORE') or 'log1p_mse').strip().lower()
    if value not in {'mse', 'log_mse', 'log1p_mse'}:
        raise ValueError(f'SL_RECON_PRIVACY_SCORE must be one of mse, log_mse, log1p_mse; got {value!r}.')
    return value


def _reconstruction_privacy_score(mse: float) -> float:
    mse = max(0.0, float(mse))
    mode = _reconstruction_privacy_score_name()
    if mode == 'mse':
        return mse
    if mode == 'log_mse':
        return math.log(max(mse, _EPS))
    return math.log1p(mse)


def _cgroup_memory_limit_bytes() -> int | None:
    candidates = (
        '/sys/fs/cgroup/memory.max',
        '/sys/fs/cgroup/memory/memory.limit_in_bytes',
    )
    for path in candidates:
        try:
            raw = Path(path).read_text().strip()
        except OSError:
            continue
        if raw in {'', 'max'}:
            continue
        value = int(raw)
        if value <= 0:
            continue
        if value >= (1 << 60):
            continue
        return value
    return None


def _host_available_memory_bytes() -> int:
    page_size = os.sysconf('SC_PAGE_SIZE')
    available_pages = os.sysconf('SC_AVPHYS_PAGES')
    return int(page_size * available_pages)


def _available_memory_gb() -> float:
    env_limit = _parse_float_env('SL_ATTACK_MAX_MEMORY_GB')
    if env_limit is not None:
        return env_limit
    limit_bytes = _cgroup_memory_limit_bytes()
    if limit_bytes is None:
        limit_bytes = _host_available_memory_bytes()
    return max(1.0, limit_bytes / (1024.0 ** 3))


def _configure_attack_torch_runtime(torch_threads: int, interop_threads: int) -> None:
    torch_threads = max(1, int(torch_threads))
    interop_threads = max(1, int(interop_threads))
    os.environ['OMP_NUM_THREADS'] = str(torch_threads)
    os.environ['MKL_NUM_THREADS'] = str(torch_threads)
    torch.set_num_threads(torch_threads)
    try:
        torch.set_num_interop_threads(interop_threads)
    except RuntimeError:
        pass


def _resolve_attack_parallelism(task_count: int, worker_count_override: int | None = None) -> tuple[int, int, int]:
    runtime_config = resolve_runtime_config()
    max_workers = min(max(1, task_count), runtime_config.available_cpus)
    if worker_count_override is None:
        requested_workers = _parse_int_env('SL_ATTACK_WORKERS')
        if requested_workers is None:
            requested_workers = max_workers
        worker_count = max(1, min(requested_workers, max_workers))
    else:
        worker_count = max(1, min(worker_count_override, max_workers))

    estimated_gb_per_worker = _parse_float_env('SL_ATTACK_ESTIMATED_GB_PER_WORKER')
    if estimated_gb_per_worker is None:
        estimated_gb_per_worker = 20.0
    reserve_gb = _parse_float_env('SL_ATTACK_MEMORY_RESERVE_GB')
    if reserve_gb is None:
        reserve_gb = 24.0
    usable_gb = max(1.0, _available_memory_gb() - reserve_gb)
    memory_worker_cap = max(1, floor(usable_gb / max(estimated_gb_per_worker, 0.25)))
    worker_count = min(worker_count, memory_worker_cap)

    requested_threads = _parse_int_env('SL_ATTACK_THREADS_PER_WORKER')
    if requested_threads is None:
        requested_threads = 1
    torch_threads = max(1, min(requested_threads, runtime_config.torch_threads))
    interop_threads = max(1, min(runtime_config.interop_threads, torch_threads))
    return worker_count, torch_threads, interop_threads


def _attack_worker_schedule(initial_worker_count: int) -> list[int]:
    schedule: list[int] = []
    worker_count = max(1, int(initial_worker_count))
    while True:
        if worker_count not in schedule:
            schedule.append(worker_count)
        if worker_count == 1:
            break
        worker_count = max(1, worker_count // 2)
    return schedule


def _attack_max_tasks_per_child() -> int:
    value = _parse_int_env('SL_ATTACK_MAX_TASKS_PER_CHILD')
    if value is None:
        return 1
    return max(1, value)


def _attack_job_count_for_artifact(
    manifest: ExperimentManifest,
    artifact: 'TranscriptArtifact',
    attack_id: str | None,
    track_id: str | None,
) -> int:
    total_units = 0
    for track in manifest.tracks:
        if track_id is not None and track.track_id != track_id:
            continue
        if not _track_matches_artifact(track, artifact):
            continue
        for attack_name in track.attacks:
            if attack_id is not None and attack_name != attack_id:
                continue
            attack = manifest.get_attack(attack_name)
            if attack.family not in _SUPPORTED_FAMILIES:
                continue
            total_units += len(attack.channels)
    return total_units


def _compute_attack_rows_for_artifact(
    artifact: 'TranscriptArtifact',
    manifest: ExperimentManifest,
    attack_id: str | None,
    track_id: str | None,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    completed_units = 0
    artifact_cache: dict[Path, TranscriptArtifact] = {}
    for track in manifest.tracks:
        if track_id is not None and track.track_id != track_id:
            continue
        if not _track_matches_artifact(track, artifact):
            continue
        for attack_name in track.attacks:
            if attack_id is not None and attack_name != attack_id:
                continue
            attack = manifest.get_attack(attack_name)
            if attack.family not in _SUPPORTED_FAMILIES:
                continue
            attack_artifact = _resolve_attack_artifact(artifact, attack, artifact_cache)
            for channel in attack.channels:
                components = compute_attack_components(attack_artifact, attack, channel)
                rows.append(_attack_row(attack_artifact, track, attack, channel, components))
                completed_units += 1
    return rows, completed_units


def _init_attack_worker(
    manifest: ExperimentManifest,
    attack_id: str | None,
    track_id: str | None,
    torch_threads: int,
    interop_threads: int,
) -> None:
    global _ATTACK_WORKER_MANIFEST, _ATTACK_WORKER_ATTACK_ID, _ATTACK_WORKER_TRACK_ID
    _ATTACK_WORKER_MANIFEST = manifest
    _ATTACK_WORKER_ATTACK_ID = attack_id
    _ATTACK_WORKER_TRACK_ID = track_id
    _configure_attack_torch_runtime(torch_threads, interop_threads)


def _compute_attack_rows_for_path(path_str: str) -> dict[str, Any]:
    assert _ATTACK_WORKER_MANIFEST is not None
    artifact = _load_transcript_artifact(Path(path_str))
    rows, completed_units = _compute_attack_rows_for_artifact(
        artifact,
        _ATTACK_WORKER_MANIFEST,
        _ATTACK_WORKER_ATTACK_ID,
        _ATTACK_WORKER_TRACK_ID,
    )
    return {
        'rows': rows,
        'completed_units': completed_units,
        'dataset_id': artifact.dataset_id,
        'model_id': artifact.model_id,
        'seed': artifact.seed,
        'checkpoint': artifact.checkpoint,
        'cut_id': artifact.cut_id,
    }


@dataclass(slots=True)
class TranscriptArtifact:
    path: Path
    dataset_id: str
    model_id: str
    cut_id: str
    checkpoint: int
    seed: int
    metadata: dict[str, Any]
    x: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor
    g: torch.Tensor


@dataclass(slots=True)
class SplitData:
    x_train: torch.Tensor
    x_test: torch.Tensor
    y_train: torch.Tensor
    y_test: torch.Tensor


@dataclass(slots=True)
class LabelAttackMetrics:
    raw_metric_name: str
    raw_metric_value: float
    privacy_score_name: str
    privacy_score: float
    accuracy: float
    balanced_accuracy: float
    macro_f1: float
    ovr_auc: float | None
    train_samples: int
    test_samples: int


@dataclass(slots=True)
class AuxiliaryBundle:
    aux_features: torch.Tensor
    aux_inputs: torch.Tensor
    aux_labels: torch.Tensor
    eval_features: torch.Tensor
    eval_inputs: torch.Tensor
    eval_labels: torch.Tensor
    labeled_support_features: torch.Tensor | None = None
    labeled_support_labels: torch.Tensor | None = None
    unlabeled_aux_features: torch.Tensor | None = None


class _SmallMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 64, activation: str = 'relu') -> None:
        super().__init__()
        act: nn.Module = nn.ReLU() if activation == 'relu' else nn.Tanh()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act,
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DeepMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 64, activation: str = 'relu') -> None:
        super().__init__()
        act1: nn.Module = nn.ReLU() if activation == 'relu' else nn.Tanh()
        act2: nn.Module = nn.ReLU() if activation == 'relu' else nn.Tanh()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            act1,
            nn.Linear(hidden_dim, hidden_dim),
            act2,
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _flatten(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1).float()


def _feature_from_channel(artifact: TranscriptArtifact, channel: Channel) -> torch.Tensor:
    if channel is Channel.Z:
        return _flatten(artifact.z)
    if channel is Channel.G:
        return _flatten(artifact.g)
    if channel is Channel.ZG:
        return torch.cat([_flatten(artifact.z), _flatten(artifact.g)], dim=1)
    raise ValueError(f'Unsupported channel: {channel}')


def _label_companion_path_for_artifact(artifact: TranscriptArtifact) -> Path | None:
    raw_path = str(artifact.metadata.get('label_companion_path', 'transcripts_label.pt'))
    candidate = artifact.path.with_name(raw_path)
    if candidate.exists():
        return candidate
    return None


def _prefer_label_companion_for_attack(attack: AttackSpec) -> bool:
    raw = os.environ.get('SL_LABEL_ATTACK_USE_LABEL_COMPANION')
    if raw in {None, ''}:
        return attack.secret.value == 'label'
    return raw.strip().lower() not in {'0', 'false', 'no'}


def _resolve_attack_artifact(
    artifact: TranscriptArtifact,
    attack: AttackSpec,
    cache: dict[Path, TranscriptArtifact],
) -> TranscriptArtifact:
    if not _prefer_label_companion_for_attack(attack):
        return artifact
    companion_path = _label_companion_path_for_artifact(artifact)
    if companion_path is None:
        return artifact
    cached = cache.get(companion_path)
    if cached is None:
        cached = _load_transcript_artifact(companion_path)
        cache[companion_path] = cached
    return cached


def _iter_transcript_paths(root: Path) -> list[Path]:
    return sorted(root.rglob('transcripts.pt'))


def _load_transcript_artifact(path: Path) -> TranscriptArtifact:
    payload = torch.load(path, map_location='cpu')
    metadata = dict(payload['metadata'])
    return TranscriptArtifact(
        path=path,
        dataset_id=str(metadata['dataset_id']),
        model_id=str(metadata['model_id']),
        cut_id=str(metadata['cut_id']),
        checkpoint=int(metadata['checkpoint']),
        seed=int(metadata['seed']),
        metadata=metadata,
        x=payload['x'],
        y=payload['y'],
        z=payload['z'],
        g=payload['g'],
    )


def _artifact_matches_filters(artifact: TranscriptArtifact, dataset_id: str | None, model_id: str | None, seed: int | None) -> bool:
    if dataset_id is not None and artifact.dataset_id != dataset_id:
        return False
    if model_id is not None and artifact.model_id != model_id:
        return False
    if seed is not None and artifact.seed != seed:
        return False
    return True


def _track_matches_artifact(track: TrackSpec, artifact: TranscriptArtifact) -> bool:
    return artifact.dataset_id in track.datasets and artifact.model_id in track.models and artifact.seed in track.seeds


def _standardize_train_test(train: torch.Tensor, test: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = train.mean(dim=0, keepdim=True)
    std = train.std(dim=0, keepdim=True, unbiased=False).clamp_min(_EPS)
    return (train - mean) / std, (test - mean) / std, mean, std


def _stratified_split_indices(labels: torch.Tensor, train_fraction: float = 0.6) -> tuple[torch.Tensor, torch.Tensor]:
    labels = labels.reshape(-1).long().cpu()
    generator = torch.Generator().manual_seed(0)
    train_parts: list[torch.Tensor] = []
    test_parts: list[torch.Tensor] = []
    for cls in labels.unique(sorted=True):
        idx = torch.nonzero(labels == cls, as_tuple=False).reshape(-1)
        perm = idx[torch.randperm(idx.numel(), generator=generator)]
        if perm.numel() == 1:
            train_parts.append(perm)
            continue
        n_train = int(round(perm.numel() * train_fraction))
        n_train = max(1, min(perm.numel() - 1, n_train))
        train_parts.append(perm[:n_train])
        test_parts.append(perm[n_train:])
    train_idx = torch.cat(train_parts) if train_parts else torch.arange(labels.numel())
    if test_parts:
        test_idx = torch.cat(test_parts)
    else:
        remaining = torch.tensor([i for i in range(labels.numel()) if int(i) not in set(train_idx.tolist())], dtype=torch.long)
        test_idx = remaining if remaining.numel() > 0 else train_idx.clone()
    train_idx = train_idx.sort().values
    test_idx = test_idx.sort().values
    if test_idx.numel() == 0:
        test_idx = train_idx.clone()
    return train_idx, test_idx


def _label_attack_budget(name: str) -> int | None:
    value = _parse_int_env(name)
    if value is None:
        return None
    return max(1, value)


def _class_round_robin_sample(
    by_class: dict[int, torch.Tensor],
    positions: dict[int, int],
    target: int | None,
) -> list[int]:
    if target is None:
        target = sum(max(0, idx.numel() - positions.get(cls_id, 0)) for cls_id, idx in by_class.items())
    selected: list[int] = []
    ordered_classes = sorted(by_class)
    while len(selected) < target:
        progressed = False
        for cls_id in ordered_classes:
            pos = positions.get(cls_id, 0)
            cls_idx = by_class[cls_id]
            if pos >= cls_idx.numel():
                continue
            selected.append(int(cls_idx[pos].item()))
            positions[cls_id] = pos + 1
            progressed = True
            if len(selected) >= target:
                break
        if not progressed:
            break
    return selected


def _label_attack_split_indices(
    labels: torch.Tensor,
    train_budget: int | None,
    test_budget: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    by_class = _deterministic_classwise_indices(labels)
    positions = {cls_id: 0 for cls_id in by_class}
    if train_budget is None:
        train_budget = max(1, int(round(labels.numel() * 0.5))) if labels.numel() > 1 else 1
    train_budget = min(max(1, train_budget), int(labels.numel()))
    train_selected = _class_round_robin_sample(by_class, positions, train_budget)

    remaining = sum(max(0, idx.numel() - positions.get(cls_id, 0)) for cls_id, idx in by_class.items())
    if test_budget is None:
        test_budget = remaining
    test_budget = min(max(1, test_budget), max(1, remaining))
    test_selected = _class_round_robin_sample(by_class, positions, test_budget)

    if not train_selected and test_selected:
        train_selected = test_selected[:1]
    if not test_selected and train_selected:
        test_selected = train_selected[-1:]

    train_idx = torch.tensor(sorted(set(train_selected)), dtype=torch.long)
    test_idx = torch.tensor(sorted(set(test_selected)), dtype=torch.long)
    if test_idx.numel() == 0:
        test_idx = train_idx.clone()
    return train_idx, test_idx


def _make_split(features: torch.Tensor, targets: torch.Tensor) -> SplitData:
    train_idx, test_idx = _stratified_split_indices(targets)
    return SplitData(
        x_train=features[train_idx],
        x_test=features[test_idx],
        y_train=targets[train_idx],
        y_test=targets[test_idx],
    )


def _make_label_attack_split(features: torch.Tensor, targets: torch.Tensor) -> SplitData:
    train_idx, test_idx = _label_attack_split_indices(
        targets,
        _label_attack_budget('SL_LABEL_ATTACK_TRAIN_SAMPLES'),
        _label_attack_budget('SL_LABEL_ATTACK_TEST_SAMPLES'),
    )
    return SplitData(
        x_train=features[train_idx],
        x_test=features[test_idx],
        y_train=targets[train_idx],
        y_test=targets[test_idx],
    )


def _contiguous_split_sizes(n: int, fraction: float = 0.6) -> tuple[int, int]:
    n_train = max(1, min(n - 1, int(round(n * fraction))))
    n_test = n - n_train
    if n_test <= 0:
        n_test = n_train
    return n_train, n_test


def _ridge_reconstruction_mse(features: torch.Tensor, inputs: torch.Tensor) -> float:
    n = features.shape[0]
    n_train, _ = _contiguous_split_sizes(n)
    train_idx = torch.arange(n_train)
    test_idx = torch.arange(n_train, n)
    if test_idx.numel() == 0:
        test_idx = train_idx.clone()
    x_train = features[train_idx]
    x_test = features[test_idx]
    y_train = inputs[train_idx]
    y_test = inputs[test_idx]

    x_train_s, x_test_s, _, _ = _standardize_train_test(x_train, x_test)
    y_train_s, _, y_mean, y_std = _standardize_train_test(y_train, y_test)

    reg = 1e-3
    xtx = x_train_s.T @ x_train_s
    eye = torch.eye(xtx.shape[0], dtype=xtx.dtype)
    w = torch.linalg.solve(xtx + reg * eye, x_train_s.T @ y_train_s)
    pred_s = x_test_s @ w
    pred = pred_s * y_std + y_mean
    mse = (pred - y_test).pow(2).mean()
    return float(mse.item())


def _train_regressor(features: torch.Tensor, inputs: torch.Tensor) -> float:
    n = features.shape[0]
    n_train, _ = _contiguous_split_sizes(n)
    train_idx = torch.arange(n_train)
    test_idx = torch.arange(n_train, n)
    if test_idx.numel() == 0:
        test_idx = train_idx.clone()
    x_train = features[train_idx]
    x_test = features[test_idx]
    y_train = inputs[train_idx]
    y_test = inputs[test_idx]

    x_train_s, x_test_s, _, _ = _standardize_train_test(x_train, x_test)
    y_train_s, _, y_mean, y_std = _standardize_train_test(y_train, y_test)

    torch.manual_seed(0)
    model = _SmallMLP(x_train_s.shape[1], y_train_s.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()
    for _ in range(60):
        optimizer.zero_grad(set_to_none=True)
        pred = model(x_train_s)
        loss = loss_fn(pred, y_train_s)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred_s = model(x_test_s)
        pred = pred_s * y_std + y_mean
        mse = (pred - y_test).pow(2).mean()
    return float(mse.item())


def _label_attack_primary_metric() -> str:
    value = (os.environ.get('SL_LABEL_ATTACK_PRIMARY_METRIC') or 'balanced_accuracy').strip().lower()
    if value not in {'accuracy', 'balanced_accuracy', 'macro_f1', 'ovr_auc'}:
        raise ValueError(
            'SL_LABEL_ATTACK_PRIMARY_METRIC must be one of accuracy, balanced_accuracy, macro_f1, ovr_auc; '
            f'got {value!r}.'
        )
    return value


def _multiclass_ovr_auc(probabilities: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float | None:
    y_true = labels.reshape(-1).cpu().numpy()
    if len(set(int(x) for x in y_true.tolist())) < 2:
        return None
    probs = probabilities.detach().cpu().numpy()
    try:
        return float(
            roc_auc_score(
                y_true,
                probs,
                multi_class='ovr',
                average='macro',
                labels=list(range(num_classes)),
            )
        )
    except ValueError:
        return None


def _label_attack_metrics_from_outputs(
    *,
    split: SplitData,
    probabilities: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int,
) -> LabelAttackMetrics:
    y_test = split.y_test.reshape(-1).long()
    y_true = y_test.cpu().numpy()
    y_pred = predictions.reshape(-1).long().cpu().numpy()
    accuracy = float((predictions.reshape(-1).long() == y_test).float().mean().item())
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        balanced_accuracy = float(balanced_accuracy_score(y_true, y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    ovr_auc = _multiclass_ovr_auc(probabilities, y_test, num_classes)
    primary_metric_name = _label_attack_primary_metric()
    primary_metric_value = {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_accuracy,
        'macro_f1': macro_f1,
        'ovr_auc': accuracy if ovr_auc is None else float(ovr_auc),
    }[primary_metric_name]
    return LabelAttackMetrics(
        raw_metric_name=primary_metric_name,
        raw_metric_value=primary_metric_value,
        privacy_score_name=f'{primary_metric_name}_error',
        privacy_score=max(0.0, 1.0 - primary_metric_value),
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        macro_f1=macro_f1,
        ovr_auc=ovr_auc,
        train_samples=int(split.x_train.shape[0]),
        test_samples=int(split.x_test.shape[0]),
    )


def _train_linear_classifier(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> LabelAttackMetrics:
    split = _make_label_attack_split(features, labels)
    x_train_s, x_test_s, _, _ = _standardize_train_test(split.x_train, split.x_test)
    torch.manual_seed(0)
    model = nn.Linear(x_train_s.shape[1], num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-2)
    loss_fn = nn.CrossEntropyLoss()
    y_train = split.y_train.reshape(-1).long()
    y_test = split.y_test.reshape(-1).long()
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train_s)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = model(x_test_s)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)
    return _label_attack_metrics_from_outputs(
        split=split,
        probabilities=probs,
        predictions=pred,
        num_classes=num_classes,
    )


def _train_mlp_classifier(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> LabelAttackMetrics:
    split = _make_label_attack_split(features, labels)
    x_train_s, x_test_s, _, _ = _standardize_train_test(split.x_train, split.x_test)
    torch.manual_seed(0)
    model = _SmallMLP(x_train_s.shape[1], num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.CrossEntropyLoss()
    y_train = split.y_train.reshape(-1).long()
    y_test = split.y_test.reshape(-1).long()
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train_s)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = model(x_test_s)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)
    return _label_attack_metrics_from_outputs(
        split=split,
        probabilities=probs,
        predictions=pred,
        num_classes=num_classes,
    )


def _similarity_label_accuracy(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> LabelAttackMetrics:
    split = _make_label_attack_split(features, labels)
    x_train_s, x_test_s, _, _ = _standardize_train_test(split.x_train, split.x_test)
    y_train = split.y_train.reshape(-1).long()
    x_train_n = x_train_s / x_train_s.norm(dim=1, keepdim=True).clamp_min(_EPS)
    x_test_n = x_test_s / x_test_s.norm(dim=1, keepdim=True).clamp_min(_EPS)

    classes = y_train.unique(sorted=True)
    prototypes: list[torch.Tensor] = []
    class_ids: list[int] = []
    for cls in classes:
        cls_mask = y_train == cls
        cls_features = x_train_n[cls_mask]
        if cls_features.numel() == 0:
            continue
        proto = cls_features.mean(dim=0)
        proto = proto / proto.norm().clamp_min(_EPS)
        prototypes.append(proto)
        class_ids.append(int(cls.item()))
    if not prototypes:
        return LabelAttackMetrics(
            raw_metric_name=_label_attack_primary_metric(),
            raw_metric_value=0.0,
            privacy_score_name=f'{_label_attack_primary_metric()}_error',
            privacy_score=1.0,
            accuracy=0.0,
            balanced_accuracy=0.0,
            macro_f1=0.0,
            ovr_auc=None,
            train_samples=int(split.x_train.shape[0]),
            test_samples=int(split.x_test.shape[0]),
        )
    prototype_tensor = torch.stack(prototypes, dim=0)
    sims = x_test_n @ prototype_tensor.T
    pred_idx = sims.argmax(dim=1)
    pred = torch.tensor([class_ids[int(i)] for i in pred_idx], dtype=torch.long)
    prototype_probs = torch.softmax(sims, dim=1)
    probabilities = torch.zeros((split.x_test.shape[0], num_classes), dtype=torch.float32)
    for proto_col, class_id in enumerate(class_ids):
        probabilities[:, class_id] = prototype_probs[:, proto_col]
    return _label_attack_metrics_from_outputs(
        split=split,
        probabilities=probabilities,
        predictions=pred,
        num_classes=num_classes,
    )


def _side_information_class(attack: AttackSpec) -> str:
    if attack.family is AttackFamily.SIMILARITY_LABEL:
        return 'same_artifact_minimal_support'
    if attack.family in {AttackFamily.LINEAR_RECON, AttackFamily.MLP_RECON, AttackFamily.LINEAR_LABEL, AttackFamily.MLP_LABEL}:
        return 'same_artifact_supervised_split'
    if attack.family is AttackFamily.FORA:
        return 'same_artifact_auxiliary_decoder'
    if attack.family is AttackFamily.SDAR:
        return 'same_artifact_auxiliary_strong_decoder'
    if attack.family is AttackFamily.GRAMSSAT:
        return 'same_artifact_labeled_auxiliary'
    return 'unsupported'


def _count_rows_for_split(features: torch.Tensor, labels: torch.Tensor, *, label_attack: bool = False) -> tuple[int, int]:
    split = _make_label_attack_split(features, labels) if label_attack else _make_split(features, labels)
    return int(split.x_train.shape[0]), int(split.x_test.shape[0])


def _deterministic_classwise_indices(labels: torch.Tensor) -> dict[int, torch.Tensor]:
    labels_cpu = labels.reshape(-1).long().cpu()
    generator = torch.Generator().manual_seed(0)
    by_class: dict[int, torch.Tensor] = {}
    for cls in labels_cpu.unique(sorted=True):
        idx = torch.nonzero(labels_cpu == cls, as_tuple=False).reshape(-1)
        perm = idx[torch.randperm(idx.numel(), generator=generator)]
        by_class[int(cls.item())] = perm
    return by_class


def _make_auxiliary_bundle(features: torch.Tensor, inputs: torch.Tensor, labels: torch.Tensor, attack: AttackSpec) -> AuxiliaryBundle:
    by_class = _deterministic_classwise_indices(labels)
    aux_parts: list[torch.Tensor] = []
    eval_parts: list[torch.Tensor] = []
    support_parts: list[torch.Tensor] = []
    unlabeled_parts: list[torch.Tensor] = []
    aux_fraction = float(attack.auxiliary_fraction or 0.5)
    requested_train_budget = _label_attack_budget('SL_LABEL_ATTACK_TRAIN_SAMPLES') if attack.secret.value == 'label' else None
    requested_test_budget = _label_attack_budget('SL_LABEL_ATTACK_TEST_SAMPLES') if attack.secret.value == 'label' else None
    support_per_class = int(attack.support_labels_per_class or 0)

    if attack.secret.value == 'label' and (requested_train_budget is not None or requested_test_budget is not None):
        aux_idx, eval_idx = _label_attack_split_indices(labels, requested_train_budget, requested_test_budget)
        aux_idx_set = {int(i) for i in aux_idx.tolist()}
        if support_per_class > 0:
            for cls_id, idx in by_class.items():
                cls_aux = [int(i) for i in idx.tolist() if int(i) in aux_idx_set]
                if not cls_aux:
                    continue
                k = min(len(cls_aux), support_per_class)
                support_parts.append(torch.tensor(cls_aux[:k], dtype=torch.long))
                if len(cls_aux) > k:
                    unlabeled_parts.append(torch.tensor(cls_aux[k:], dtype=torch.long))
        aux_idx = aux_idx.sort().values
        eval_idx = eval_idx.sort().values
        aux_features = features[aux_idx]
        aux_inputs = inputs[aux_idx]
        aux_labels = labels[aux_idx]
        eval_features = features[eval_idx]
        eval_inputs = inputs[eval_idx]
        eval_labels = labels[eval_idx]

        if attack.distribution_mismatch == 'feature_shift':
            generator = torch.Generator().manual_seed(0)
            aux_features = aux_features + 0.05 * torch.randn(aux_features.shape, generator=generator)

        labeled_support_features = labeled_support_labels = unlabeled_aux_features = None
        if support_parts:
            support_idx = torch.cat(support_parts).sort().values
            labeled_support_features = features[support_idx]
            labeled_support_labels = labels[support_idx]
        if unlabeled_parts:
            unlabeled_idx = torch.cat(unlabeled_parts).sort().values
            unlabeled_aux_features = features[unlabeled_idx]
            if attack.distribution_mismatch == 'feature_shift':
                generator = torch.Generator().manual_seed(1)
                unlabeled_aux_features = unlabeled_aux_features + 0.05 * torch.randn(unlabeled_aux_features.shape, generator=generator)

        return AuxiliaryBundle(
            aux_features=aux_features,
            aux_inputs=aux_inputs,
            aux_labels=aux_labels,
            eval_features=eval_features,
            eval_inputs=eval_inputs,
            eval_labels=eval_labels,
            labeled_support_features=labeled_support_features,
            labeled_support_labels=labeled_support_labels,
            unlabeled_aux_features=unlabeled_aux_features,
        )

    if requested_train_budget is not None and labels.numel() > 0:
        aux_fraction = max(1.0 / max(int(labels.numel()), 1), min(1.0, requested_train_budget / max(int(labels.numel()), 1)))

    drop_class = max(by_class) if attack.distribution_mismatch == 'class_drop_last' and by_class else None
    for cls, idx in by_class.items():
        working = idx
        if cls == drop_class:
            eval_parts.append(working)
            continue
        n_aux = int(round(working.numel() * aux_fraction))
        min_aux = 1 if working.numel() > 1 else working.numel()
        if support_per_class > 0:
            min_aux = min(working.numel(), max(min_aux, support_per_class))
        n_aux = max(min_aux, min(working.numel() - 1 if working.numel() > 1 else working.numel(), n_aux))
        if working.numel() == 1:
            n_aux = 1
        aux_idx = working[:n_aux]
        rem_idx = working[n_aux:]
        if requested_test_budget is not None and rem_idx.numel() > 0:
            max_eval_per_class = max(1, int(math.ceil(requested_test_budget / max(len(by_class), 1))))
            rem_idx = rem_idx[:max_eval_per_class]
        if rem_idx.numel() == 0:
            rem_idx = aux_idx.clone()
        aux_parts.append(aux_idx)
        eval_parts.append(rem_idx)
        if support_per_class > 0:
            k = min(aux_idx.numel(), support_per_class)
            support_parts.append(aux_idx[:k])
            if aux_idx.numel() > k:
                unlabeled_parts.append(aux_idx[k:])

    aux_idx = torch.cat(aux_parts).sort().values if aux_parts else torch.arange(features.shape[0])
    eval_idx = torch.cat(eval_parts).sort().values if eval_parts else aux_idx.clone()
    if eval_idx.numel() == 0:
        eval_idx = aux_idx.clone()

    aux_features = features[aux_idx]
    aux_inputs = inputs[aux_idx]
    aux_labels = labels[aux_idx]
    eval_features = features[eval_idx]
    eval_inputs = inputs[eval_idx]
    eval_labels = labels[eval_idx]

    if attack.distribution_mismatch == 'feature_shift':
        generator = torch.Generator().manual_seed(0)
        aux_features = aux_features + 0.05 * torch.randn(aux_features.shape, generator=generator)

    labeled_support_features = labeled_support_labels = unlabeled_aux_features = None
    if support_parts:
        support_idx = torch.cat(support_parts).sort().values
        labeled_support_features = features[support_idx]
        labeled_support_labels = labels[support_idx]
    if unlabeled_parts:
        unlabeled_idx = torch.cat(unlabeled_parts).sort().values
        unlabeled_aux_features = features[unlabeled_idx]
        if attack.distribution_mismatch == 'feature_shift':
            generator = torch.Generator().manual_seed(1)
            unlabeled_aux_features = unlabeled_aux_features + 0.05 * torch.randn(unlabeled_aux_features.shape, generator=generator)

    return AuxiliaryBundle(
        aux_features=aux_features,
        aux_inputs=aux_inputs,
        aux_labels=aux_labels,
        eval_features=eval_features,
        eval_inputs=eval_inputs,
        eval_labels=eval_labels,
        labeled_support_features=labeled_support_features,
        labeled_support_labels=labeled_support_labels,
        unlabeled_aux_features=unlabeled_aux_features,
    )


def _fora_reconstruction_mse(features: torch.Tensor, inputs: torch.Tensor, labels: torch.Tensor, attack: AttackSpec) -> tuple[float, int, int, int, int]:
    bundle = _make_auxiliary_bundle(features, inputs, labels, attack)
    aux_x_s, eval_x_s, _, _ = _standardize_train_test(bundle.aux_features, bundle.eval_features)
    aux_y_s, _, y_mean, y_std = _standardize_train_test(bundle.aux_inputs, bundle.eval_inputs)
    reg = 1e-3
    xtx = aux_x_s.T @ aux_x_s
    eye = torch.eye(xtx.shape[0], dtype=xtx.dtype)
    w = torch.linalg.solve(xtx + reg * eye, aux_x_s.T @ aux_y_s)
    pred_s = eval_x_s @ w
    pred = pred_s * y_std + y_mean
    mse = (pred - bundle.eval_inputs).pow(2).mean()
    labeled_support = 0 if bundle.labeled_support_labels is None else int(bundle.labeled_support_labels.numel())
    return float(mse.item()), int(bundle.aux_features.shape[0]), int(bundle.eval_features.shape[0]), labeled_support, int(bundle.aux_features.shape[0])


def _sdar_reconstruction_mse(features: torch.Tensor, inputs: torch.Tensor, labels: torch.Tensor, attack: AttackSpec) -> tuple[float, int, int, int, int]:
    bundle = _make_auxiliary_bundle(features, inputs, labels, attack)
    aux_x_s, eval_x_s, _, _ = _standardize_train_test(bundle.aux_features, bundle.eval_features)
    aux_y_s, _, y_mean, y_std = _standardize_train_test(bundle.aux_inputs, bundle.eval_inputs)

    activation = 'tanh' if attack.simulator_mismatch == 'different_architecture' else 'relu'
    base_hidden_dim = 48 if attack.simulator_mismatch == 'different_architecture' else 64
    hidden_dim = max(8, int(round(base_hidden_dim * float(attack.simulator_width_multiplier or 1.0))))
    torch.manual_seed(0)
    model = _DeepMLP(aux_x_s.shape[1], aux_y_s.shape[1], hidden_dim=hidden_dim, activation=activation)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.MSELoss()
    for _ in range(80):
        optimizer.zero_grad(set_to_none=True)
        noisy = aux_x_s + 0.01 * torch.randn_like(aux_x_s)
        pred = model(noisy)
        loss = loss_fn(pred, aux_y_s)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        pred_s = model(eval_x_s)
        pred = pred_s * y_std + y_mean
        mse = (pred - bundle.eval_inputs).pow(2).mean()
    labeled_support = 0 if bundle.labeled_support_labels is None else int(bundle.labeled_support_labels.numel())
    return float(mse.item()), int(bundle.aux_features.shape[0]), int(bundle.eval_features.shape[0]), labeled_support, int(bundle.aux_features.shape[0])


def _fit_classifier(model: nn.Module, x_train: torch.Tensor, y_train: torch.Tensor, steps: int = 80, lr: float = 1e-2) -> None:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimizer.step()


def _gramssat_accuracy(features: torch.Tensor, labels: torch.Tensor, num_classes: int, attack: AttackSpec) -> tuple[LabelAttackMetrics, int, int, int, int]:
    bundle = _make_auxiliary_bundle(features, features, labels, attack)
    support_x = bundle.labeled_support_features if bundle.labeled_support_features is not None else bundle.aux_features
    support_y = bundle.labeled_support_labels if bundle.labeled_support_labels is not None else bundle.aux_labels
    unlabeled_x = bundle.unlabeled_aux_features if bundle.unlabeled_aux_features is not None else bundle.aux_features

    support_x_s, eval_x_s, _, _ = _standardize_train_test(support_x, bundle.eval_features)
    if unlabeled_x.numel() > 0:
        unlabeled_x_s, _, _, _ = _standardize_train_test(support_x, unlabeled_x)
    else:
        unlabeled_x_s = unlabeled_x
    support_y = support_y.reshape(-1).long()
    eval_y = bundle.eval_labels.reshape(-1).long()

    activation = 'tanh' if attack.simulator_mismatch == 'different_architecture' else 'relu'
    base_hidden_dim = 32 if attack.simulator_mismatch == 'different_architecture' else 64
    hidden_dim = max(8, int(round(base_hidden_dim * float(attack.simulator_width_multiplier or 1.0))))
    torch.manual_seed(0)
    model = _SmallMLP(support_x_s.shape[1], num_classes, hidden_dim=hidden_dim, activation=activation)
    _fit_classifier(model, support_x_s, support_y, steps=60, lr=1e-2)

    if unlabeled_x_s.numel() > 0:
        with torch.no_grad():
            pseudo = model(unlabeled_x_s).argmax(dim=1)
        train_x = torch.cat([support_x_s, unlabeled_x_s], dim=0)
        train_y = torch.cat([support_y, pseudo], dim=0)
        _fit_classifier(model, train_x, train_y, steps=60, lr=8e-3)

    with torch.no_grad():
        logits = model(eval_x_s)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)
    labeled_support = int(support_y.numel())
    aux_total = int(bundle.aux_features.shape[0])
    split = SplitData(
        x_train=support_x,
        x_test=bundle.eval_features,
        y_train=support_y,
        y_test=eval_y,
    )
    metrics = _label_attack_metrics_from_outputs(
        split=split,
        probabilities=probs,
        predictions=pred,
        num_classes=num_classes,
    )
    return metrics, aux_total, int(bundle.eval_features.shape[0]), labeled_support, int(unlabeled_x.shape[0]) if unlabeled_x.numel() > 0 else 0


def compute_attack_components(artifact: TranscriptArtifact, attack: AttackSpec, channel: Channel) -> dict[str, Any]:
    features = _feature_from_channel(artifact, channel)
    inputs = _flatten(artifact.x)
    labels = artifact.y.reshape(-1).long()
    num_classes = int(labels.max().item()) + 1 if labels.numel() > 0 else int(artifact.metadata.get('num_classes', 2))

    if attack.family is AttackFamily.LINEAR_RECON:
        mse = _ridge_reconstruction_mse(features, inputs)
        train_samples, test_samples = _contiguous_split_sizes(features.shape[0])
        return {
            'raw_metric_name': 'mse',
            'raw_metric_value': mse,
            'privacy_score_name': _reconstruction_privacy_score_name(),
            'privacy_score': _reconstruction_privacy_score(mse),
            'train_samples': train_samples,
            'test_samples': test_samples,
            'auxiliary_samples': 0,
            'labeled_support_samples': 0,
        }
    if attack.family is AttackFamily.MLP_RECON:
        mse = _train_regressor(features, inputs)
        train_samples, test_samples = _contiguous_split_sizes(features.shape[0])
        return {
            'raw_metric_name': 'mse',
            'raw_metric_value': mse,
            'privacy_score_name': _reconstruction_privacy_score_name(),
            'privacy_score': _reconstruction_privacy_score(mse),
            'train_samples': train_samples,
            'test_samples': test_samples,
            'auxiliary_samples': 0,
            'labeled_support_samples': 0,
        }
    if attack.family is AttackFamily.LINEAR_LABEL:
        metrics = _train_linear_classifier(features, labels, num_classes)
        return {
            'raw_metric_name': metrics.raw_metric_name,
            'raw_metric_value': metrics.raw_metric_value,
            'privacy_score_name': metrics.privacy_score_name,
            'privacy_score': metrics.privacy_score,
            'train_samples': metrics.train_samples,
            'test_samples': metrics.test_samples,
            'auxiliary_samples': 0,
            'labeled_support_samples': 0,
            'accuracy': metrics.accuracy,
            'balanced_accuracy': metrics.balanced_accuracy,
            'macro_f1': metrics.macro_f1,
            'ovr_auc': metrics.ovr_auc,
        }
    if attack.family is AttackFamily.MLP_LABEL:
        metrics = _train_mlp_classifier(features, labels, num_classes)
        return {
            'raw_metric_name': metrics.raw_metric_name,
            'raw_metric_value': metrics.raw_metric_value,
            'privacy_score_name': metrics.privacy_score_name,
            'privacy_score': metrics.privacy_score,
            'train_samples': metrics.train_samples,
            'test_samples': metrics.test_samples,
            'auxiliary_samples': 0,
            'labeled_support_samples': 0,
            'accuracy': metrics.accuracy,
            'balanced_accuracy': metrics.balanced_accuracy,
            'macro_f1': metrics.macro_f1,
            'ovr_auc': metrics.ovr_auc,
        }
    if attack.family is AttackFamily.SIMILARITY_LABEL:
        metrics = _similarity_label_accuracy(features, labels, num_classes)
        return {
            'raw_metric_name': metrics.raw_metric_name,
            'raw_metric_value': metrics.raw_metric_value,
            'privacy_score_name': metrics.privacy_score_name,
            'privacy_score': metrics.privacy_score,
            'train_samples': metrics.train_samples,
            'test_samples': metrics.test_samples,
            'auxiliary_samples': 0,
            'labeled_support_samples': 0,
            'accuracy': metrics.accuracy,
            'balanced_accuracy': metrics.balanced_accuracy,
            'macro_f1': metrics.macro_f1,
            'ovr_auc': metrics.ovr_auc,
        }
    if attack.family is AttackFamily.FORA:
        mse, aux_samples, eval_samples, labeled_support, train_samples = _fora_reconstruction_mse(features, inputs, labels, attack)
        return {
            'raw_metric_name': 'mse',
            'raw_metric_value': mse,
            'privacy_score_name': _reconstruction_privacy_score_name(),
            'privacy_score': _reconstruction_privacy_score(mse),
            'train_samples': train_samples,
            'test_samples': eval_samples,
            'auxiliary_samples': aux_samples,
            'labeled_support_samples': labeled_support,
        }
    if attack.family is AttackFamily.SDAR:
        mse, aux_samples, eval_samples, labeled_support, train_samples = _sdar_reconstruction_mse(features, inputs, labels, attack)
        return {
            'raw_metric_name': 'mse',
            'raw_metric_value': mse,
            'privacy_score_name': _reconstruction_privacy_score_name(),
            'privacy_score': _reconstruction_privacy_score(mse),
            'train_samples': train_samples,
            'test_samples': eval_samples,
            'auxiliary_samples': aux_samples,
            'labeled_support_samples': labeled_support,
        }
    if attack.family is AttackFamily.GRAMSSAT:
        metrics, aux_samples, eval_samples, labeled_support, _ = _gramssat_accuracy(features, labels, num_classes, attack)
        return {
            'raw_metric_name': metrics.raw_metric_name,
            'raw_metric_value': metrics.raw_metric_value,
            'privacy_score_name': metrics.privacy_score_name,
            'privacy_score': metrics.privacy_score,
            'train_samples': metrics.train_samples,
            'test_samples': metrics.test_samples,
            'auxiliary_samples': aux_samples,
            'labeled_support_samples': labeled_support,
            'accuracy': metrics.accuracy,
            'balanced_accuracy': metrics.balanced_accuracy,
            'macro_f1': metrics.macro_f1,
            'ovr_auc': metrics.ovr_auc,
        }
    raise ValueError(f'Unsupported step-5 attack family: {attack.family.value}')


def _attack_row(artifact: TranscriptArtifact, track: TrackSpec, attack: AttackSpec, channel: Channel, components: dict[str, Any]) -> dict[str, Any]:
    return {
        'track_id': track.track_id,
        'track': track.track.value,
        'dataset_id': artifact.dataset_id,
        'model_id': artifact.model_id,
        'cut_id': artifact.cut_id,
        'checkpoint': artifact.checkpoint,
        'seed': artifact.seed,
        'attack_id': attack.attack_id,
        'attack_family': attack.family.value,
        'secret': attack.secret.value,
        'channel': channel.value,
        'threat_tier': attack.threat_tier.value,
        'side_information_class': _side_information_class(attack),
        'requires_auxiliary_data': str(attack.requires_auxiliary_data).lower(),
        'auxiliary_fraction': '' if attack.auxiliary_fraction is None else f'{attack.auxiliary_fraction:.4f}',
        'distribution_mismatch': attack.distribution_mismatch,
        'simulator_mismatch': attack.simulator_mismatch,
        'support_labels_per_class': '' if attack.support_labels_per_class is None else attack.support_labels_per_class,
        'simulator_width_multiplier': f'{float(attack.simulator_width_multiplier or 1.0):.4f}',
        'adapter_variant': attack.adapter_variant,
        'raw_metric_name': components['raw_metric_name'],
        'raw_metric_value': f"{components['raw_metric_value']:.12f}",
        'privacy_score_name': components.get('privacy_score_name', 'privacy_score'),
        'privacy_score': f"{components['privacy_score']:.12f}",
        'accuracy': '' if components.get('accuracy') is None else f"{float(components['accuracy']):.12f}",
        'balanced_accuracy': '' if components.get('balanced_accuracy') is None else f"{float(components['balanced_accuracy']):.12f}",
        'macro_f1': '' if components.get('macro_f1') is None else f"{float(components['macro_f1']):.12f}",
        'ovr_auc': '' if components.get('ovr_auc') is None else f"{float(components['ovr_auc']):.12f}",
        'train_samples': components['train_samples'],
        'test_samples': components['test_samples'],
        'auxiliary_samples': components['auxiliary_samples'],
        'labeled_support_samples': components['labeled_support_samples'],
        'num_samples': artifact.metadata['num_samples'],
        'dump_format_version': artifact.metadata['dump_format_version'],
        'source_path': str(artifact.path),
    }


def compute_attack_rows(
    *,
    manifest: ExperimentManifest,
    transcript_root: str | Path,
    dataset_id: str | None = None,
    model_id: str | None = None,
    seed: int | None = None,
    attack_id: str | None = None,
    track_id: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    root = Path(transcript_root)
    artifacts: list[TranscriptArtifact] = []
    for path in _iter_transcript_paths(root):
        artifact = _load_transcript_artifact(path)
        if _artifact_matches_filters(artifact, dataset_id, model_id, seed):
            artifacts.append(artifact)

    artifact_unit_counts = [
        _attack_job_count_for_artifact(manifest, artifact, attack_id, track_id)
        for artifact in artifacts
    ]
    total_units = sum(artifact_unit_counts)
    artifact_paths = [str(artifact.path) for artifact in artifacts]
    initial_worker_count, _, _ = _resolve_attack_parallelism(len(artifact_paths))
    worker_schedule = _attack_worker_schedule(initial_worker_count)
    progress_stride = max(1, max(total_units, 1) // 2000)
    last_error: BrokenProcessPool | None = None

    for attempt_index, attempt_workers in enumerate(worker_schedule, start=1):
        worker_count, worker_threads, interop_threads = _resolve_attack_parallelism(
            len(artifact_paths),
            worker_count_override=attempt_workers,
        )
        max_tasks_per_child = _attack_max_tasks_per_child()
        if progress_callback is not None:
            progress_callback({
                'event': 'stage_started',
                'stage': 'attacks',
                'total_units': max(1, total_units),
                'detail': (
                    f'loaded {len(artifacts)} transcript artifacts '
                    f'with {worker_count} workers x {worker_threads} threads '
                    f'and max_tasks_per_child={max_tasks_per_child} '
                    f'(attempt {attempt_index}/{len(worker_schedule)})'
                ),
            })

        rows: list[dict[str, Any]] = []
        completed_units = 0
        try:
            if artifact_paths and worker_count > 1:
                with ProcessPoolExecutor(
                    max_workers=worker_count,
                    initializer=_init_attack_worker,
                    initargs=(manifest, attack_id, track_id, worker_threads, interop_threads),
                    mp_context=mp.get_context('spawn'),
                    max_tasks_per_child=max_tasks_per_child,
                ) as executor:
                    futures = [executor.submit(_compute_attack_rows_for_path, path_str) for path_str in artifact_paths]
                    for future in as_completed(futures):
                        payload = future.result()
                        rows.extend(payload['rows'])
                        completed_units += int(payload['completed_units'])
                        if progress_callback is not None and (completed_units == total_units or completed_units % progress_stride == 0):
                            progress_callback({
                                'event': 'stage_progress',
                                'stage': 'attacks',
                                'completed_units': completed_units,
                                'total_units': max(1, total_units),
                                'dataset_id': str(payload['dataset_id']),
                                'model_id': str(payload['model_id']),
                                'seed': int(payload['seed']),
                                'checkpoint': int(payload['checkpoint']),
                                'detail': f"computed all attack rows for {payload['cut_id']}",
                            })
            else:
                _configure_attack_torch_runtime(worker_threads, interop_threads)
                for artifact in artifacts:
                    artifact_rows, artifact_completed_units = _compute_attack_rows_for_artifact(
                        artifact,
                        manifest,
                        attack_id,
                        track_id,
                    )
                    rows.extend(artifact_rows)
                    completed_units += artifact_completed_units
                    if progress_callback is not None and (completed_units == total_units or completed_units % progress_stride == 0):
                        progress_callback({
                            'event': 'stage_progress',
                            'stage': 'attacks',
                            'completed_units': completed_units,
                            'total_units': max(1, total_units),
                            'dataset_id': artifact.dataset_id,
                            'model_id': artifact.model_id,
                            'seed': artifact.seed,
                            'checkpoint': artifact.checkpoint,
                            'detail': f'computed all attack rows for {artifact.cut_id}',
                        })
            rows.sort(key=lambda row: (row['track_id'], row['dataset_id'], row['model_id'], row['cut_id'], int(row['checkpoint']), int(row['seed']), row['attack_id'], row['channel']))
            return rows
        except BrokenProcessPool as exc:
            last_error = exc
            if attempt_index == len(worker_schedule):
                break
            if progress_callback is not None:
                next_workers = worker_schedule[attempt_index]
                progress_callback({
                    'event': 'stage_progress',
                    'stage': 'attacks',
                    'completed_units': 0,
                    'total_units': max(1, total_units),
                    'detail': (
                        f'worker pool failed after {completed_units} units; '
                        f'retrying with {next_workers} workers'
                    ),
                    'force_plot': True,
                })

    assert last_error is not None
    raise last_error


def compute_and_write_attack_tables(
    *,
    manifest: ExperimentManifest,
    transcript_root: str | Path,
    output_root: str | Path,
    dataset_id: str | None = None,
    model_id: str | None = None,
    seed: int | None = None,
    attack_id: str | None = None,
    track_id: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    worker_count, worker_threads, interop_threads = _resolve_attack_parallelism(
        max(1, len(list(Path(transcript_root).rglob('transcripts.pt'))))
    )
    max_tasks_per_child = _attack_max_tasks_per_child()
    rows = compute_attack_rows(
        manifest=manifest,
        transcript_root=transcript_root,
        dataset_id=dataset_id,
        model_id=model_id,
        seed=seed,
        attack_id=attack_id,
        track_id=track_id,
        progress_callback=progress_callback,
    )
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_root / 'attack_scores_checkpoint.csv'
    metadata_path = output_root / 'attack_run_metadata.json'
    fields = [
        'track_id', 'track', 'dataset_id', 'model_id', 'cut_id', 'checkpoint', 'seed', 'attack_id', 'attack_family',
        'secret', 'channel', 'threat_tier', 'side_information_class', 'requires_auxiliary_data',
        'auxiliary_fraction', 'distribution_mismatch', 'simulator_mismatch', 'support_labels_per_class', 'simulator_width_multiplier', 'adapter_variant',
        'raw_metric_name', 'raw_metric_value', 'privacy_score_name', 'privacy_score', 'accuracy', 'balanced_accuracy', 'macro_f1', 'ovr_auc',
        'train_samples', 'test_samples', 'auxiliary_samples',
        'labeled_support_samples', 'num_samples', 'dump_format_version', 'source_path',
    ]
    with checkpoint_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        'manifest_version': manifest.version,
        'transcript_root': str(transcript_root),
        'dataset_filter': dataset_id,
        'model_filter': model_id,
        'seed_filter': seed,
        'attack_filter': attack_id,
        'track_filter': track_id,
        'supported_families': sorted(x.value for x in _SUPPORTED_FAMILIES),
        'attack_workers': worker_count,
        'attack_worker_threads': worker_threads,
        'attack_interop_threads': interop_threads,
        'attack_max_tasks_per_child': max_tasks_per_child,
        'attack_estimated_gb_per_worker': _parse_float_env('SL_ATTACK_ESTIMATED_GB_PER_WORKER') or 8.0,
        'attack_memory_reserve_gb': _parse_float_env('SL_ATTACK_MEMORY_RESERVE_GB') or 16.0,
        'attack_available_memory_gb': _available_memory_gb(),
        'reconstruction_privacy_score': _reconstruction_privacy_score_name(),
        'label_attack_use_label_companion': (os.environ.get('SL_LABEL_ATTACK_USE_LABEL_COMPANION') or 'default=true'),
        'label_attack_train_samples': _label_attack_budget('SL_LABEL_ATTACK_TRAIN_SAMPLES'),
        'label_attack_test_samples': _label_attack_budget('SL_LABEL_ATTACK_TEST_SAMPLES'),
        'label_attack_primary_metric': _label_attack_primary_metric(),
        'checkpoint_rows': len(rows),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return {
        'checkpoint_csv': str(checkpoint_path),
        'metadata_json': str(metadata_path),
        'checkpoint_rows': len(rows),
    }
