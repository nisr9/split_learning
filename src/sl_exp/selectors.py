from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch

from .enums import Channel, SecretType, SelectorFamily
from .runtime import resolve_runtime_config
from .schemas import ExperimentManifest, SelectorSpec, TrackSpec

_EPS = 1e-8
_LABEL_REG = 1e-6
_SELECTOR_WORKER_MANIFEST: ExperimentManifest | None = None
_LABEL_METADATA_FIELDS = [
    'original_dim',
    'reduced_dim',
    'effective_num_classes',
    'skipped_num_classes',
    'shrinkage_alpha',
    'covariance_reg',
    'reduction_mode',
    'pairwise_weighting',
    'alias_source',
]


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


def _label_companion_path(path: Path, metadata: dict[str, Any]) -> Path | None:
    raw = str(metadata.get('label_companion_path', '')).strip()
    candidate = path.parent / raw if raw else path.with_name('transcripts_label.pt')
    return candidate if candidate.exists() else None


def _parse_int_env(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw in {None, ''}:
        return None
    value = int(raw)
    if value < 0:
        raise ValueError(f'{name} must be non-negative, got {value}.')
    return value


def _configure_selector_torch_runtime(torch_threads: int, interop_threads: int) -> None:
    torch_threads = max(1, int(torch_threads))
    interop_threads = max(1, int(interop_threads))
    os.environ['OMP_NUM_THREADS'] = str(torch_threads)
    os.environ['MKL_NUM_THREADS'] = str(torch_threads)
    torch.set_num_threads(torch_threads)
    try:
        torch.set_num_interop_threads(interop_threads)
    except RuntimeError:
        pass


def _resolve_selector_parallelism(task_count: int) -> tuple[int, int, int]:
    runtime_config = resolve_runtime_config()
    max_workers = min(max(1, task_count), runtime_config.available_cpus)

    requested_workers = _parse_int_env('SL_SELECTOR_WORKERS')
    if requested_workers is None:
        requested_workers = max(1, min(max_workers, runtime_config.available_cpus))
    worker_count = max(1, min(requested_workers, max_workers))

    requested_threads = _parse_int_env('SL_SELECTOR_THREADS_PER_WORKER')
    if requested_threads is None:
        requested_threads = max(1, runtime_config.torch_threads // max(worker_count, 1))
    torch_threads = max(1, min(requested_threads, runtime_config.torch_threads))
    interop_threads = max(1, min(runtime_config.interop_threads, torch_threads))
    return worker_count, torch_threads, interop_threads


def _flatten(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1).float()


def _center(x: torch.Tensor) -> torch.Tensor:
    if x.shape[0] <= 1:
        return x - x.mean(dim=0, keepdim=True)
    return x - x.mean(dim=0, keepdim=True)


def _standardize(x: torch.Tensor) -> torch.Tensor:
    centered = _center(x)
    denom = centered.std(dim=0, keepdim=True, unbiased=False).clamp_min(_EPS)
    return centered / denom


def _feature_from_channel(artifact: TranscriptArtifact, channel: Channel) -> torch.Tensor:
    if channel is Channel.Z:
        return _flatten(artifact.z)
    if channel is Channel.G:
        return _flatten(artifact.g)
    if channel is Channel.ZG:
        return torch.cat([_flatten(artifact.z), _flatten(artifact.g)], dim=1)
    raise ValueError(f'Unsupported channel: {channel}')


def _cross_cov_fro_sq(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape[0] <= 1:
        return 0.0
    ac = _standardize(a)
    bc = _standardize(b)
    cov = ac.T @ bc / max(a.shape[0] - 1, 1)
    return float((cov * cov).sum().item())


def _sample_space_cross_logdet(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape[0] <= 1:
        return 0.0
    ac = _standardize(a)
    bc = _standardize(b)
    gram_a = ac @ ac.T / max(ac.shape[1], 1)
    gram_b = bc @ bc.T / max(bc.shape[1], 1)
    coupling = gram_a @ gram_b
    gram = coupling @ coupling.T / max(ac.shape[0] - 1, 1)
    eye = torch.eye(gram.shape[0], dtype=gram.dtype)
    sign, logabsdet = torch.linalg.slogdet(eye + gram)
    if sign <= 0:
        raise ValueError('Non-positive selector logdet encountered.')
    return float(logabsdet.item())


def _reduce_features_svd(features: torch.Tensor, rank_cap: int) -> tuple[torch.Tensor, dict[str, Any]]:
    centered = _center(features)
    if centered.ndim != 2:
        raise ValueError(f'Expected a 2D feature matrix, got shape {tuple(centered.shape)!r}.')
    n_samples, original_dim = centered.shape
    reduced_dim = min(max(0, int(rank_cap)), max(0, n_samples - 1), original_dim)
    if n_samples == 0 or original_dim == 0 or reduced_dim == 0:
        return centered[:, :0], {
            'original_dim': int(original_dim),
            'reduced_dim': 0,
            'explained_energy_ratio': 0.0,
        }
    u, s, _ = torch.linalg.svd(centered, full_matrices=False)
    projected = u[:, :reduced_dim] * s[:reduced_dim]
    total_energy = float((s * s).sum().item())
    kept_energy = float((s[:reduced_dim] * s[:reduced_dim]).sum().item())
    explained_energy_ratio = 0.0 if total_energy <= 0.0 else kept_energy / total_energy
    return projected, {
        'original_dim': int(original_dim),
        'reduced_dim': int(reduced_dim),
        'explained_energy_ratio': explained_energy_ratio,
    }


def _compute_multiclass_scatter(features_r: torch.Tensor, labels: torch.Tensor, min_class_count: int) -> dict[str, Any]:
    labels = labels.reshape(-1).long()
    reduced_dim = int(features_r.shape[1]) if features_r.ndim == 2 else 0
    sigma_w = torch.zeros((reduced_dim, reduced_dim), dtype=features_r.dtype)
    sigma_b = torch.zeros((reduced_dim, reduced_dim), dtype=features_r.dtype)
    class_priors: dict[int, float] = {}
    class_means: dict[int, torch.Tensor] = {}
    class_covariances: dict[int, torch.Tensor] = {}
    class_counts: dict[int, int] = {}
    effective_classes: list[int] = []
    skipped_classes: list[int] = []

    for cls in labels.unique(sorted=True):
        cls_id = int(cls.item())
        cls_features = features_r[labels == cls]
        cls_count = int(cls_features.shape[0])
        if cls_count < min_class_count:
            skipped_classes.append(cls_id)
            continue
        effective_classes.append(cls_id)
        class_counts[cls_id] = cls_count
        class_means[cls_id] = cls_features.mean(dim=0)
        centered = cls_features - class_means[cls_id]
        if cls_count <= 1 or reduced_dim == 0:
            class_covariances[cls_id] = torch.zeros((reduced_dim, reduced_dim), dtype=features_r.dtype)
        else:
            class_covariances[cls_id] = centered.T @ centered / float(cls_count)

    if len(effective_classes) < 2 or reduced_dim == 0:
        return {
            'class_priors': class_priors,
            'class_means': class_means,
            'class_covariances': class_covariances,
            'sigma_w': sigma_w,
            'sigma_b': sigma_b,
            'effective_classes': effective_classes,
            'skipped_classes': skipped_classes,
        }

    total_count = float(sum(class_counts.values()))
    global_mean = torch.zeros(reduced_dim, dtype=features_r.dtype)
    for cls_id in effective_classes:
        prior = class_counts[cls_id] / max(total_count, 1.0)
        class_priors[cls_id] = float(prior)
        global_mean = global_mean + prior * class_means[cls_id]

    for cls_id in effective_classes:
        prior = class_priors[cls_id]
        sigma_w = sigma_w + prior * class_covariances[cls_id]
        delta = (class_means[cls_id] - global_mean).reshape(-1, 1)
        sigma_b = sigma_b + prior * (delta @ delta.T)

    return {
        'class_priors': class_priors,
        'class_means': class_means,
        'class_covariances': class_covariances,
        'sigma_w': sigma_w,
        'sigma_b': sigma_b,
        'effective_classes': effective_classes,
        'skipped_classes': skipped_classes,
    }


def _shrink_covariance(sigma_w: torch.Tensor, alpha: float, reg: float) -> torch.Tensor:
    if sigma_w.ndim != 2 or sigma_w.shape[0] != sigma_w.shape[1]:
        raise ValueError(f'Expected a square covariance matrix, got shape {tuple(sigma_w.shape)!r}.')
    dim = sigma_w.shape[0]
    if dim == 0:
        return sigma_w
    trace = float(torch.trace(sigma_w).item())
    scale = max(trace / float(dim), 0.0)
    eye = torch.eye(dim, dtype=sigma_w.dtype)
    return (1.0 - alpha) * sigma_w + alpha * (scale * eye) + reg * eye


def _spd_inverse_and_inverse_sqrt(sigma: torch.Tensor, reg: float) -> tuple[torch.Tensor, torch.Tensor]:
    dim = sigma.shape[0]
    if dim == 0:
        return sigma, sigma
    eye = torch.eye(dim, dtype=sigma.dtype)
    sigma = 0.5 * (sigma + sigma.T)
    try:
        chol = torch.linalg.cholesky(sigma)
        inverse = torch.cholesky_inverse(chol)
        inverse_sqrt = torch.linalg.solve_triangular(chol, eye, upper=False)
        return inverse, inverse_sqrt
    except RuntimeError:
        eigvals, eigvecs = torch.linalg.eigh(sigma)
        floor = max(float(reg), _EPS)
        eigvals = eigvals.clamp_min(floor)
        inverse = eigvecs @ torch.diag(eigvals.reciprocal()) @ eigvecs.T
        inverse_sqrt = eigvecs @ torch.diag(eigvals.rsqrt()) @ eigvecs.T
        return inverse, inverse_sqrt


def _whiten_between(sigma_w_shrunk: torch.Tensor, sigma_b: torch.Tensor, reg: float = _LABEL_REG) -> torch.Tensor:
    if sigma_w_shrunk.numel() == 0 or sigma_b.numel() == 0:
        return sigma_b
    _, inverse_sqrt = _spd_inverse_and_inverse_sqrt(sigma_w_shrunk, reg)
    whitened = inverse_sqrt @ sigma_b @ inverse_sqrt.T
    return 0.5 * (whitened + whitened.T)


def _pairwise_mahalanobis_scores(
    class_priors: dict[int, float],
    class_means: dict[int, torch.Tensor],
    class_covariances: dict[int, torch.Tensor],
    *,
    pairwise_weighting: str = 'prior_product',
    reg: float,
) -> tuple[float, float]:
    if pairwise_weighting != 'prior_product':
        raise ValueError(f'Unsupported pairwise_weighting: {pairwise_weighting}')
    effective_classes = sorted(class_means)
    if len(effective_classes) < 2:
        return 0.0, 0.0
    weighted_sum = 0.0
    hardest_pair = math.inf
    for idx, cls_a in enumerate(effective_classes):
        for cls_b in effective_classes[idx + 1:]:
            pooled_covariance = 0.5 * (class_covariances[cls_a] + class_covariances[cls_b])
            precision, _ = _spd_inverse_and_inverse_sqrt(pooled_covariance, reg)
            diff = (class_means[cls_a] - class_means[cls_b]).reshape(-1, 1)
            delta = float((diff.T @ precision @ diff).reshape(()).item())
            delta = max(delta, 0.0)
            weighted_sum += class_priors[cls_a] * class_priors[cls_b] * delta
            hardest_pair = min(hardest_pair, delta)
    if not math.isfinite(hardest_pair):
        hardest_pair = 0.0
    return weighted_sum, hardest_pair


def _label_selector_components(features: torch.Tensor, labels: torch.Tensor, selector: SelectorSpec) -> dict[str, Any]:
    features = _standardize(features)
    labels = labels.reshape(-1).long()
    reduced_features, reduction_meta = _reduce_features_svd(features, selector.rank_cap)
    scatter = _compute_multiclass_scatter(reduced_features, labels, selector.min_class_count)
    effective_num_classes = len(scatter['effective_classes'])
    skipped_num_classes = len(scatter['skipped_classes'])
    metadata = {
        'original_dim': reduction_meta['original_dim'],
        'reduced_dim': reduction_meta['reduced_dim'],
        'effective_num_classes': effective_num_classes,
        'skipped_num_classes': skipped_num_classes,
        'shrinkage_alpha': selector.shrinkage_alpha,
        'covariance_reg': selector.covariance_reg,
        'reduction_mode': selector.reduction_mode,
        'pairwise_weighting': selector.pairwise_weighting,
        'alias_source': selector.deprecated_alias_of,
    }
    if reduction_meta['reduced_dim'] == 0 or effective_num_classes < 2:
        return {
            'raw_leakage': 0.0,
            'privacy_score': 1.0,
            **metadata,
        }

    sigma_w_shrunk = _shrink_covariance(
        scatter['sigma_w'],
        alpha=selector.shrinkage_alpha,
        reg=selector.covariance_reg,
    )
    whitened_between = _whiten_between(
        sigma_w_shrunk,
        scatter['sigma_b'],
        reg=selector.covariance_reg,
    )
    whitened_between = 0.5 * (whitened_between + whitened_between.T)

    if selector.family in {SelectorFamily.LABEL_WHITENED_TRACE, SelectorFamily.LABEL_SCATTER}:
        raw_leakage = max(float(torch.trace(whitened_between).item()), 0.0)
    elif selector.family is SelectorFamily.LABEL_WHITENED_LOGDET:
        eigvals = torch.linalg.eigvalsh(whitened_between).clamp_min(0.0)
        raw_leakage = float(torch.log1p(eigvals).sum().item())
    elif selector.family is SelectorFamily.LABEL_PAIRWISE_AVG:
        raw_leakage, _ = _pairwise_mahalanobis_scores(
            scatter['class_priors'],
            scatter['class_means'],
            scatter['class_covariances'],
            pairwise_weighting=selector.pairwise_weighting,
            reg=selector.covariance_reg,
        )
    elif selector.family is SelectorFamily.LABEL_HARDEST_PAIR:
        _, raw_leakage = _pairwise_mahalanobis_scores(
            scatter['class_priors'],
            scatter['class_means'],
            scatter['class_covariances'],
            pairwise_weighting=selector.pairwise_weighting,
            reg=selector.covariance_reg,
        )
    else:
        raise ValueError(f'Unsupported label selector family: {selector.family.value}')

    if not math.isfinite(raw_leakage) or raw_leakage < 0.0:
        raw_leakage = 0.0
    return {
        'raw_leakage': raw_leakage,
        'privacy_score': 1.0 / (1.0 + raw_leakage),
        **metadata,
    }


def _label_scatter_score(features: torch.Tensor, labels: torch.Tensor) -> float:
    selector = SelectorSpec(
        selector_id='label_scatter_compat',
        family=SelectorFamily.LABEL_WHITENED_TRACE,
        secret=SecretType.LABEL,
        channel=Channel.ZG,
        training_view='final',
        deprecated_alias_of='label_scatter',
    )
    return float(_label_selector_components(features, labels, selector)['raw_leakage'])


def compute_selector_components(artifact: TranscriptArtifact, selector: SelectorSpec) -> dict[str, Any]:
    x = _flatten(artifact.x)
    if selector.secret is SecretType.INPUT:
        if selector.family is SelectorFamily.FWD_FISHER_TRACE:
            leakage = _cross_cov_fro_sq(x, _flatten(artifact.z))
            privacy = 1.0 / (1.0 + leakage)
            return {'raw_leakage': leakage, 'privacy_score': privacy}
        if selector.family is SelectorFamily.TRANSCRIPT_FISHER_TRACE:
            z_leak = _cross_cov_fro_sq(x, _flatten(artifact.z)) if selector.channel in {Channel.Z, Channel.ZG} else 0.0
            g_leak = _cross_cov_fro_sq(x, _flatten(artifact.g)) if selector.channel in {Channel.G, Channel.ZG} else 0.0
            leakage = z_leak + g_leak
            privacy = 1.0 / (1.0 + leakage)
            return {'raw_leakage': leakage, 'privacy_score': privacy}
        if selector.family is SelectorFamily.TRANSCRIPT_FISHER_LOGDET:
            features = _feature_from_channel(artifact, selector.channel)
            leakage = _sample_space_cross_logdet(x, features)
            privacy = 1.0 / (1.0 + leakage)
            return {'raw_leakage': leakage, 'privacy_score': privacy}
        raise ValueError(f'Unsupported input selector family: {selector.family.value}')

    if selector.secret is SecretType.LABEL:
        features = _feature_from_channel(artifact, selector.channel)
        return _label_selector_components(features, artifact.y.reshape(-1), selector)

    raise ValueError(f'Unsupported secret type: {selector.secret.value}')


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


def _resolve_selector_artifact(artifact: TranscriptArtifact, selector: SelectorSpec) -> TranscriptArtifact:
    if selector.secret is not SecretType.LABEL:
        return artifact
    companion_path = _label_companion_path(artifact.path, artifact.metadata)
    if companion_path is None:
        return artifact
    return _load_transcript_artifact(companion_path)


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


def _selector_job_count_for_artifact(manifest: ExperimentManifest, artifact: TranscriptArtifact) -> int:
    total_units = 0
    for track in manifest.tracks:
        if _track_matches_artifact(track, artifact):
            total_units += len(track.selectors)
    return total_units


def _checkpoint_row(artifact: TranscriptArtifact, track: TrackSpec, selector: SelectorSpec, components: dict[str, Any]) -> dict[str, Any]:
    row = {
        'track_id': track.track_id,
        'track': track.track.value,
        'dataset_id': artifact.dataset_id,
        'model_id': artifact.model_id,
        'cut_id': artifact.cut_id,
        'checkpoint': artifact.checkpoint,
        'seed': artifact.seed,
        'selector_id': selector.selector_id,
        'selector_family': selector.family.value,
        'secret': selector.secret.value,
        'channel': selector.channel.value,
        'training_view': selector.training_view,
        'raw_leakage': f"{components['raw_leakage']:.12f}",
        'privacy_score': f"{components['privacy_score']:.12f}",
        'num_samples': artifact.metadata['num_samples'],
        'dump_format_version': artifact.metadata['dump_format_version'],
        'source_path': str(artifact.path),
    }
    for field in _LABEL_METADATA_FIELDS:
        value = components.get(field, '')
        if isinstance(value, float):
            row[field] = f'{value:.12f}'
        else:
            row[field] = value
    return row


def _compute_selector_rows_for_artifact(
    artifact: TranscriptArtifact,
    manifest: ExperimentManifest,
) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    completed_units = 0
    selector_artifact_cache: dict[str, TranscriptArtifact] = {}
    for track in manifest.tracks:
        if not _track_matches_artifact(track, artifact):
            continue
        for selector_id in track.selectors:
            selector = manifest.get_selector(selector_id)
            selector_artifact = selector_artifact_cache.get(selector_id)
            if selector_artifact is None:
                selector_artifact = _resolve_selector_artifact(artifact, selector)
                selector_artifact_cache[selector_id] = selector_artifact
            components = compute_selector_components(selector_artifact, selector)
            rows.append(_checkpoint_row(selector_artifact, track, selector, components))
            completed_units += 1
    return rows, completed_units


def _init_selector_worker(
    manifest: ExperimentManifest,
    torch_threads: int,
    interop_threads: int,
) -> None:
    global _SELECTOR_WORKER_MANIFEST
    _SELECTOR_WORKER_MANIFEST = manifest
    _configure_selector_torch_runtime(torch_threads, interop_threads)


def _compute_selector_rows_for_path(path_str: str) -> dict[str, Any]:
    assert _SELECTOR_WORKER_MANIFEST is not None
    artifact = _load_transcript_artifact(Path(path_str))
    rows, completed_units = _compute_selector_rows_for_artifact(artifact, _SELECTOR_WORKER_MANIFEST)
    return {
        'rows': rows,
        'completed_units': completed_units,
        'dataset_id': artifact.dataset_id,
        'model_id': artifact.model_id,
        'seed': artifact.seed,
        'checkpoint': artifact.checkpoint,
        'cut_id': artifact.cut_id,
    }


def _summarize_rows(rows: list[dict[str, Any]], selector: SelectorSpec) -> dict[str, Any]:
    sorted_rows = sorted(rows, key=lambda row: int(row['checkpoint']))
    checkpoints = [int(row['checkpoint']) for row in sorted_rows]
    if selector.training_view == 'final':
        chosen = sorted_rows[-1]
        aggregation = 'final'
    elif selector.training_view == 'worst_case_over_training':
        chosen = min(sorted_rows, key=lambda row: float(row['privacy_score']))
        aggregation = 'worst_case_over_training'
    else:
        raise ValueError(f'Unsupported training view: {selector.training_view}')
    privacy_values = [float(row['privacy_score']) for row in sorted_rows]
    leakage_values = [float(row['raw_leakage']) for row in sorted_rows]
    reduced_dim_values = sorted({int(row['reduced_dim']) for row in sorted_rows if str(row.get('reduced_dim', '')).strip()})
    reduced_dim_summary = ''
    if reduced_dim_values:
        reduced_dim_summary = str(reduced_dim_values[0]) if len(reduced_dim_values) == 1 else f'{reduced_dim_values[0]}..{reduced_dim_values[-1]}'
    return {
        'track_id': chosen['track_id'],
        'track': chosen['track'],
        'dataset_id': chosen['dataset_id'],
        'model_id': chosen['model_id'],
        'cut_id': chosen['cut_id'],
        'seed': chosen['seed'],
        'selector_id': chosen['selector_id'],
        'selector_family': chosen['selector_family'],
        'secret': chosen['secret'],
        'channel': chosen['channel'],
        'training_view': selector.training_view,
        'aggregation': aggregation,
        'selected_checkpoint': chosen['checkpoint'],
        'available_checkpoints': '|'.join(str(x) for x in checkpoints),
        'privacy_score': chosen['privacy_score'],
        'raw_leakage': chosen['raw_leakage'],
        'min_privacy_over_checkpoints': f'{min(privacy_values):.12f}',
        'max_privacy_over_checkpoints': f'{max(privacy_values):.12f}',
        'min_leakage_over_checkpoints': f'{min(leakage_values):.12f}',
        'max_leakage_over_checkpoints': f'{max(leakage_values):.12f}',
        'num_samples': chosen['num_samples'],
        'dump_format_version': chosen['dump_format_version'],
        'original_dim': chosen.get('original_dim', ''),
        'reduced_dim': chosen.get('reduced_dim', ''),
        'reduced_dim_summary': reduced_dim_summary,
        'effective_num_classes': chosen.get('effective_num_classes', ''),
        'skipped_num_classes': chosen.get('skipped_num_classes', ''),
        'shrinkage_alpha': chosen.get('shrinkage_alpha', ''),
        'covariance_reg': chosen.get('covariance_reg', ''),
        'reduction_mode': chosen.get('reduction_mode', ''),
        'pairwise_weighting': chosen.get('pairwise_weighting', ''),
        'alias_source': chosen.get('alias_source', ''),
    }


def compute_selector_tables(
    *,
    manifest: ExperimentManifest,
    transcript_root: str | Path,
    dataset_id: str | None = None,
    model_id: str | None = None,
    seed: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = Path(transcript_root)
    artifacts: list[TranscriptArtifact] = []
    for path in _iter_transcript_paths(root):
        artifact = _load_transcript_artifact(path)
        if _artifact_matches_filters(artifact, dataset_id, model_id, seed):
            artifacts.append(artifact)

    artifact_unit_counts = [_selector_job_count_for_artifact(manifest, artifact) for artifact in artifacts]
    total_units = sum(artifact_unit_counts)
    checkpoint_rows: list[dict[str, Any]] = []
    completed_units = 0
    progress_stride = max(1, max(total_units, 1) // 2000)
    artifact_paths = [str(artifact.path) for artifact in artifacts]
    worker_count, worker_threads, interop_threads = _resolve_selector_parallelism(len(artifact_paths))
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_started',
            'stage': 'selectors',
            'total_units': max(1, total_units),
            'detail': (
                f'loaded {len(artifacts)} transcript artifacts '
                f'with {worker_count} workers x {worker_threads} threads'
            ),
        })
    if artifact_paths and worker_count > 1:
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_selector_worker,
            initargs=(manifest, worker_threads, interop_threads),
            mp_context=mp.get_context('spawn'),
        ) as executor:
            futures = [executor.submit(_compute_selector_rows_for_path, path_str) for path_str in artifact_paths]
            for future in as_completed(futures):
                payload = future.result()
                checkpoint_rows.extend(payload['rows'])
                completed_units += int(payload['completed_units'])
                if progress_callback is not None and (completed_units == total_units or completed_units % progress_stride == 0):
                    progress_callback({
                        'event': 'stage_progress',
                        'stage': 'selectors',
                        'completed_units': completed_units,
                        'total_units': max(1, total_units),
                        'dataset_id': str(payload['dataset_id']),
                        'model_id': str(payload['model_id']),
                        'seed': int(payload['seed']),
                        'checkpoint': int(payload['checkpoint']),
                        'detail': f"computed selector rows for {payload['cut_id']}",
                    })
    else:
        _configure_selector_torch_runtime(worker_threads, interop_threads)
        for artifact in artifacts:
            artifact_rows, artifact_completed_units = _compute_selector_rows_for_artifact(artifact, manifest)
            checkpoint_rows.extend(artifact_rows)
            completed_units += artifact_completed_units
            if progress_callback is not None and (completed_units == total_units or completed_units % progress_stride == 0):
                progress_callback({
                    'event': 'stage_progress',
                    'stage': 'selectors',
                    'completed_units': completed_units,
                    'total_units': max(1, total_units),
                    'dataset_id': artifact.dataset_id,
                    'model_id': artifact.model_id,
                    'seed': artifact.seed,
                    'checkpoint': artifact.checkpoint,
                    'detail': f'computed selector rows for {artifact.cut_id}',
                })

    grouped: dict[tuple[str, str, str, str, int, str], list[dict[str, Any]]] = {}
    for row in checkpoint_rows:
        key = (
            row['track_id'],
            row['dataset_id'],
            row['model_id'],
            row['cut_id'],
            int(row['seed']),
            row['selector_id'],
        )
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for key in sorted(grouped):
        rows = grouped[key]
        selector = manifest.get_selector(rows[0]['selector_id'])
        summary_rows.append(_summarize_rows(rows, selector))

    checkpoint_rows.sort(key=lambda row: (row['track_id'], row['dataset_id'], row['model_id'], row['cut_id'], int(row['seed']), row['selector_id'], int(row['checkpoint'])))
    summary_rows.sort(key=lambda row: (row['track_id'], row['dataset_id'], row['model_id'], row['cut_id'], int(row['seed']), row['selector_id']))
    return checkpoint_rows, summary_rows


def compute_and_write_selector_tables(
    *,
    manifest: ExperimentManifest,
    transcript_root: str | Path,
    output_root: str | Path,
    dataset_id: str | None = None,
    model_id: str | None = None,
    seed: int | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    checkpoint_rows, summary_rows = compute_selector_tables(
        manifest=manifest,
        transcript_root=transcript_root,
        dataset_id=dataset_id,
        model_id=model_id,
        seed=seed,
        progress_callback=progress_callback,
    )
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    checkpoint_path = output_root / 'selector_scores_checkpoint.csv'
    summary_path = output_root / 'selector_scores_summary.csv'
    metadata_path = output_root / 'selector_run_metadata.json'

    checkpoint_fields = [
        'track_id', 'track', 'dataset_id', 'model_id', 'cut_id', 'checkpoint', 'seed', 'selector_id',
        'selector_family', 'secret', 'channel', 'training_view', 'raw_leakage', 'privacy_score',
        'num_samples', 'dump_format_version', 'source_path',
        'original_dim', 'reduced_dim', 'effective_num_classes', 'skipped_num_classes',
        'shrinkage_alpha', 'covariance_reg', 'reduction_mode', 'pairwise_weighting', 'alias_source',
    ]
    summary_fields = [
        'track_id', 'track', 'dataset_id', 'model_id', 'cut_id', 'seed', 'selector_id', 'selector_family',
        'secret', 'channel', 'training_view', 'aggregation', 'selected_checkpoint', 'available_checkpoints',
        'privacy_score', 'raw_leakage', 'min_privacy_over_checkpoints', 'max_privacy_over_checkpoints',
        'min_leakage_over_checkpoints', 'max_leakage_over_checkpoints', 'num_samples', 'dump_format_version',
        'original_dim', 'reduced_dim', 'reduced_dim_summary', 'effective_num_classes', 'skipped_num_classes',
        'shrinkage_alpha', 'covariance_reg', 'reduction_mode', 'pairwise_weighting', 'alias_source',
    ]

    with checkpoint_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=checkpoint_fields)
        writer.writeheader()
        writer.writerows(checkpoint_rows)

    with summary_path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    metadata = {
        'manifest_version': manifest.version,
        'transcript_root': str(transcript_root),
        'dataset_filter': dataset_id,
        'model_filter': model_id,
        'seed_filter': seed,
        'manifest_warnings': list(manifest.raw.get('_manifest_warnings', [])),
        'checkpoint_rows': len(checkpoint_rows),
        'summary_rows': len(summary_rows),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return {
        'checkpoint_csv': str(checkpoint_path),
        'summary_csv': str(summary_path),
        'metadata_json': str(metadata_path),
        'checkpoint_rows': len(checkpoint_rows),
        'summary_rows': len(summary_rows),
    }
