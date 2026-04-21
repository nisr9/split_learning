from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

from .attacks import compute_and_write_attack_tables
from .data import build_dataset
from .evaluation import evaluate_selector_usefulness
from .manifest_loader import ExperimentManifest, emit_atomic_run_plan, load_manifest
from .metric_layer import build_metric_layer
from .progress import StudyProgressTracker
from .runtime import resolve_runtime_config
from .selectors import compute_and_write_selector_tables
from .training import PlainSLTrainer

CORE_IMAGE_TRACK_IDS = ('plain_sl_image_main', 'auxiliary_image_main')
CORE_IMAGE_DATASETS = {'cifar10', 'cifar100', 'tiny_imagenet'}


@dataclass(slots=True)
class CoreImageRunSpec:
    dataset_id: str
    model_id: str
    seed: int
    checkpoints: list[int]
    max_epoch: int
    track_ids: tuple[str, ...]


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def _write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _parse_float(text: str | None, default: float = 0.0) -> float:
    if text in {None, ''}:
        return default
    return float(text)


def _fmt(x: float) -> str:
    return f'{x:.12f}'


def parse_csv_list(text: str | None) -> list[str] | None:
    if text is None:
        return None
    values = [x.strip() for x in text.split(',') if x.strip()]
    return values or None


def parse_csv_ints(text: str | None) -> list[int] | None:
    if text is None:
        return None
    values = [int(x.strip()) for x in text.split(',') if x.strip()]
    return values or None


def _core_plan_rows(
    manifest: ExperimentManifest,
    dataset_ids: list[str] | None = None,
    model_ids: list[str] | None = None,
    seeds: list[int] | None = None,
) -> list[dict[str, Any]]:
    rows = emit_atomic_run_plan(manifest)
    out: list[dict[str, Any]] = []
    for row in rows:
        if row['track_id'] not in CORE_IMAGE_TRACK_IDS:
            continue
        if row['dataset_id'] not in CORE_IMAGE_DATASETS:
            continue
        if dataset_ids is not None and row['dataset_id'] not in dataset_ids:
            continue
        if model_ids is not None and row['model_id'] not in model_ids:
            continue
        if seeds is not None and int(row['seed']) not in seeds:
            continue
        out.append(row)
    out.sort(key=lambda r: (
        r['track_id'], r['dataset_id'], r['model_id'], int(r['seed']), int(r['checkpoint']), r['cut_id'], r['selector_id'], r['attack_id']
    ))
    return out


def emit_core_image_plan(
    *,
    manifest_path: str | Path,
    output_path: str | Path,
    dataset_ids: list[str] | None = None,
    model_ids: list[str] | None = None,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    rows = _core_plan_rows(manifest, dataset_ids=dataset_ids, model_ids=model_ids, seeds=seeds)
    _write_csv(output_path, rows)
    return {
        'plan_csv': str(output_path),
        'row_count': len(rows),
        'tracks': sorted({row['track_id'] for row in rows}),
        'datasets': sorted({row['dataset_id'] for row in rows}),
        'models': sorted({row['model_id'] for row in rows}),
        'seeds': sorted({int(row['seed']) for row in rows}),
    }


def build_core_image_run_specs(
    manifest: ExperimentManifest,
    dataset_ids: list[str] | None = None,
    model_ids: list[str] | None = None,
    seeds: list[int] | None = None,
    checkpoints_override: list[int] | None = None,
    epochs_override: int | None = None,
) -> list[CoreImageRunSpec]:
    grouped: dict[tuple[str, str, int], dict[str, Any]] = {}
    for track in manifest.tracks:
        if track.track_id not in CORE_IMAGE_TRACK_IDS:
            continue
        for dataset_id in track.datasets:
            if dataset_id not in CORE_IMAGE_DATASETS:
                continue
            if dataset_ids is not None and dataset_id not in dataset_ids:
                continue
            for model_id in track.models:
                if model_ids is not None and model_id not in model_ids:
                    continue
                for seed in track.seeds:
                    if seeds is not None and seed not in seeds:
                        continue
                    key = (dataset_id, model_id, seed)
                    entry = grouped.setdefault(key, {'track_ids': set(), 'checkpoints': set()})
                    entry['track_ids'].add(track.track_id)
                    entry['checkpoints'].update(track.checkpoints)
    specs: list[CoreImageRunSpec] = []
    for (dataset_id, model_id, seed), payload in sorted(grouped.items()):
        checkpoints = sorted(set(checkpoints_override if checkpoints_override is not None else payload['checkpoints']))
        if not checkpoints:
            raise ValueError(f'No checkpoints resolved for dataset={dataset_id}, model={model_id}, seed={seed}.')
        max_epoch = epochs_override if epochs_override is not None else max(checkpoints)
        specs.append(CoreImageRunSpec(
            dataset_id=dataset_id,
            model_id=model_id,
            seed=seed,
            checkpoints=checkpoints,
            max_epoch=max_epoch,
            track_ids=tuple(sorted(payload['track_ids'])),
        ))
    return specs


def _estimate_total_training_units(run_specs: list[CoreImageRunSpec], batch_size: int) -> int:
    dataset_length_cache: dict[str, int] = {}
    total_units = 0
    for spec in run_specs:
        if spec.dataset_id not in dataset_length_cache:
            dataset = build_dataset(dataset_id=spec.dataset_id, seed=spec.seed)
            dataset_length_cache[spec.dataset_id] = len(dataset.train_dataset)
        batches_per_epoch = math.ceil(dataset_length_cache[spec.dataset_id] / batch_size)
        total_units += batches_per_epoch * spec.max_epoch
    return total_units


def _estimate_postprocess_stage_units(
    manifest: ExperimentManifest,
    run_specs: list[CoreImageRunSpec],
) -> dict[str, int]:
    selector_units = 0
    attack_units = 0
    for spec in run_specs:
        cut_count = len(manifest.get_model(spec.model_id).cut_ids)
        checkpoint_count = len(spec.checkpoints)
        for track_id in spec.track_ids:
            track = manifest.get_track(track_id)
            selector_units += cut_count * checkpoint_count * len(track.selectors)
            for attack_id in track.attacks:
                attack_units += cut_count * checkpoint_count * len(manifest.get_attack(attack_id).channels)
    return {
        'selectors': max(1, selector_units),
        'attacks': max(1, attack_units),
        'metric_layer': 4,
        'evaluation': 5,
        'summary': 1,
    }


def _parse_transcript_path(path: Path) -> tuple[str, str, int] | None:
    try:
        dataset_id = path.parts[-6]
        model_id = path.parts[-5]
        seed = int(path.parts[-2].split('_')[-1])
    except (IndexError, ValueError):
        return None
    return dataset_id, model_id, seed


def _estimate_postprocess_stage_units_from_transcripts(
    manifest: ExperimentManifest,
    transcript_root: str | Path,
    *,
    include_selectors: bool = True,
    include_attacks: bool = True,
) -> dict[str, int]:
    selector_units = 0
    attack_units = 0
    for path in sorted(Path(transcript_root).rglob('transcripts.pt')):
        parsed = _parse_transcript_path(path)
        if parsed is None:
            continue
        dataset_id, model_id, seed = parsed
        for track in manifest.tracks:
            if track.track_id not in CORE_IMAGE_TRACK_IDS:
                continue
            if dataset_id not in track.datasets or model_id not in track.models or seed not in track.seeds:
                continue
            if include_selectors:
                selector_units += len(track.selectors)
            if include_attacks:
                for attack_id in track.attacks:
                    attack_units += len(manifest.get_attack(attack_id).channels)
    out: dict[str, int] = {'metric_layer': 4, 'evaluation': 5, 'summary': 1}
    if include_selectors:
        out['selectors'] = max(1, selector_units)
    if include_attacks:
        out['attacks'] = max(1, attack_units)
    return out


def _run_core_image_postprocess(
    *,
    manifest: ExperimentManifest,
    manifest_path: str | Path,
    output_root: Path,
    transcript_root: Path,
    selector_root: Path,
    attack_root: Path,
    metric_root: Path,
    evaluation_root: Path,
    progress_tracker: StudyProgressTracker,
    skip_selectors: bool = False,
    skip_attacks: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    selector_summary: dict[str, Any]
    if skip_selectors:
        selector_rows = _read_csv(selector_root / 'selector_scores_summary.csv')
        selector_summary = {
            'summary_csv': str(selector_root / 'selector_scores_summary.csv'),
            'summary_rows': len(selector_rows),
        }
        progress_tracker.stage_completed('selectors', f'reused {len(selector_rows)} selector summary rows')
    else:
        selector_summary = compute_and_write_selector_tables(
            manifest=manifest,
            transcript_root=transcript_root,
            output_root=selector_root,
            progress_callback=lambda event, tracker=progress_tracker: _handle_stage_progress_event(tracker, event),
        )
        progress_tracker.stage_completed('selectors', f'wrote {selector_summary["summary_rows"]} selector summary rows')

    attack_summary: dict[str, Any]
    if skip_attacks:
        attack_rows = _read_csv(attack_root / 'attack_scores_checkpoint.csv')
        attack_summary = {
            'checkpoint_csv': str(attack_root / 'attack_scores_checkpoint.csv'),
            'checkpoint_rows': len(attack_rows),
        }
        progress_tracker.stage_completed('attacks', f'reused {len(attack_rows)} attack checkpoint rows')
    else:
        attack_summary = compute_and_write_attack_tables(
            manifest=manifest,
            transcript_root=transcript_root,
            output_root=attack_root,
            progress_callback=lambda event, tracker=progress_tracker: _handle_stage_progress_event(tracker, event),
        )
        progress_tracker.stage_completed('attacks', f'wrote {attack_summary["checkpoint_rows"]} attack checkpoint rows')

    metric_summary = build_metric_layer(
        manifest_path=manifest_path,
        selector_root=selector_root,
        attack_root=attack_root,
        output_root=metric_root,
        progress_callback=lambda event, tracker=progress_tracker: _handle_stage_progress_event(tracker, event),
    )
    progress_tracker.stage_completed('metric_layer', f'wrote {metric_summary["attack_group_rows"]} metric rows')
    evaluation_summary = evaluate_selector_usefulness(
        manifest_path=manifest_path,
        selector_root=selector_root,
        attack_root=attack_root,
        metric_root=metric_root,
        output_root=evaluation_root,
        progress_callback=lambda event, tracker=progress_tracker: _handle_stage_progress_event(tracker, event),
    )
    progress_tracker.stage_completed('evaluation', f'wrote {evaluation_summary["pair_rows"]} evaluation rows')
    progress_tracker.stage_started('summary', 'summarizing core-image outputs', total_units=1)
    summary_tables = summarize_core_image_outputs(output_root=output_root)
    progress_tracker.stage_completed('summary', f'wrote {summary_tables["main_table_rows"]} summary rows')
    return selector_summary, attack_summary, metric_summary, evaluation_summary, summary_tables


def run_core_image_study(
    *,
    manifest_path: str | Path,
    output_root: str | Path,
    dataset_ids: list[str] | None = None,
    model_ids: list[str] | None = None,
    seeds: list[int] | None = None,
    epochs: int | None = None,
    checkpoints: list[int] | None = None,
    batch_size: int = 8,
    extract_samples: int = 8,
    label_extract_samples: int | None = None,
    label_pool_fraction: float | None = None,
    device: str = 'cpu',
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    plan_summary = emit_core_image_plan(
        manifest_path=manifest_path,
        output_path=output_root / 'core_image_execution_plan.csv',
        dataset_ids=dataset_ids,
        model_ids=model_ids,
        seeds=seeds,
    )
    run_specs = build_core_image_run_specs(
        manifest,
        dataset_ids=dataset_ids,
        model_ids=model_ids,
        seeds=seeds,
        checkpoints_override=checkpoints,
        epochs_override=epochs,
    )
    if not run_specs:
        raise ValueError('No core-image runs resolved from the selected filters.')
    runtime_config = resolve_runtime_config()
    total_training_units = _estimate_total_training_units(run_specs, batch_size=batch_size)
    stage_units = _estimate_postprocess_stage_units(manifest, run_specs)
    progress_tracker = StudyProgressTracker(output_root=output_root, total_training_units=total_training_units, total_stage_units=0)
    for stage, total_units in stage_units.items():
        progress_tracker.set_stage_total(stage, total_units)
    progress_batch_stride = max(1, total_training_units // 20_000)

    transcript_root = output_root / 'transcripts'
    selector_root = output_root / 'selectors'
    attack_root = output_root / 'attacks'
    metric_root = output_root / 'metric_layer'
    evaluation_root = output_root / 'evaluation'

    training_summaries: list[dict[str, Any]] = []
    for spec in run_specs:
        trainer = PlainSLTrainer(
            manifest,
            spec.dataset_id,
            spec.model_id,
            spec.seed,
            device=device,
            label_pool_fraction=label_pool_fraction,
        )
        training_summaries.append(
            trainer.train_and_dump(
                epochs=spec.max_epoch,
                checkpoints=spec.checkpoints,
                batch_size=batch_size,
                output_root=transcript_root,
                extract_samples=extract_samples,
                label_extract_samples=label_extract_samples,
                label_pool_fraction=label_pool_fraction,
                progress_callback=lambda event, tracker=progress_tracker: _handle_training_progress_event(tracker, event),
                progress_batch_stride=progress_batch_stride,
            )
        )

    selector_summary, attack_summary, metric_summary, evaluation_summary, summary_tables = _run_core_image_postprocess(
        manifest=manifest,
        manifest_path=manifest_path,
        output_root=output_root,
        transcript_root=transcript_root,
        selector_root=selector_root,
        attack_root=attack_root,
        metric_root=metric_root,
        evaluation_root=evaluation_root,
        progress_tracker=progress_tracker,
    )
    progress_tracker.finalize()

    coverage = {
        'manifest_version': manifest.version,
        'run_count': len(run_specs),
        'track_ids': list(CORE_IMAGE_TRACK_IDS),
        'datasets': sorted({spec.dataset_id for spec in run_specs}),
        'models': sorted({spec.model_id for spec in run_specs}),
        'seeds': sorted({spec.seed for spec in run_specs}),
        'training_summaries': training_summaries,
        'selector_summary_rows': selector_summary['summary_rows'],
        'attack_checkpoint_rows': attack_summary['checkpoint_rows'],
        'metric_group_rows': metric_summary['attack_group_rows'],
        'evaluation_pair_rows': evaluation_summary['pair_rows'],
        'rank_summary_rows': summary_tables['rank_summary_rows'],
        'decision_summary_rows': summary_tables['decision_summary_rows'],
        'best_selector_rows': summary_tables['best_selector_rows'],
        'pareto_summary_rows': summary_tables['pareto_summary_rows'],
        'main_table_rows': summary_tables['main_table_rows'],
    }
    coverage_path = output_root / 'core_image_coverage.json'
    coverage_path.write_text(json.dumps(coverage, indent=2))

    metadata = {
        'manifest_version': manifest.version,
        'dataset_filter': dataset_ids,
        'model_filter': model_ids,
        'seed_filter': seeds,
        'epochs_override': epochs,
        'checkpoints_override': checkpoints,
        'batch_size': batch_size,
        'extract_samples': extract_samples,
        'label_extract_samples': label_extract_samples,
        'label_pool_fraction': label_pool_fraction,
        'device': device,
        'runtime_config': {
            'available_cpus': runtime_config.available_cpus,
            'torch_threads': runtime_config.torch_threads,
            'data_workers': runtime_config.data_workers,
            'interop_threads': runtime_config.interop_threads,
        },
        'progress': {
            'events_csv': str(progress_tracker.events_path),
            'latest_json': str(progress_tracker.latest_path),
            'plot_svg': str(progress_tracker.plot_path),
            'progress_batch_stride': progress_batch_stride,
            'estimated_total_training_units': total_training_units,
            'stage_unit_estimates': stage_units,
        },
        'plan_row_count': plan_summary['row_count'],
        'run_count': len(run_specs),
    }
    metadata_path = output_root / 'core_image_study_metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return {
        'plan_csv': str(output_root / 'core_image_execution_plan.csv'),
        'coverage_json': str(coverage_path),
        'metadata_json': str(metadata_path),
        'progress_events_csv': str(progress_tracker.events_path),
        'progress_latest_json': str(progress_tracker.latest_path),
        'progress_plot_svg': str(progress_tracker.plot_path),
        **summary_tables,
        'run_count': len(run_specs),
    }


def run_core_image_postprocess(
    *,
    manifest_path: str | Path,
    output_root: str | Path,
    transcript_root: str | Path | None = None,
    skip_selectors: bool = False,
    skip_attacks: bool = False,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    transcript_root = Path(transcript_root) if transcript_root is not None else output_root / 'transcripts'
    selector_root = output_root / 'selectors'
    attack_root = output_root / 'attacks'
    metric_root = output_root / 'metric_layer'
    evaluation_root = output_root / 'evaluation'

    stage_units = _estimate_postprocess_stage_units_from_transcripts(
        manifest,
        transcript_root,
        include_selectors=not skip_selectors,
        include_attacks=not skip_attacks,
    )
    progress_tracker = StudyProgressTracker(output_root=output_root, total_training_units=0, total_stage_units=0)
    for stage, total_units in stage_units.items():
        progress_tracker.set_stage_total(stage, total_units)

    selector_summary, attack_summary, metric_summary, evaluation_summary, summary_tables = _run_core_image_postprocess(
        manifest=manifest,
        manifest_path=manifest_path,
        output_root=output_root,
        transcript_root=transcript_root,
        selector_root=selector_root,
        attack_root=attack_root,
        metric_root=metric_root,
        evaluation_root=evaluation_root,
        progress_tracker=progress_tracker,
        skip_selectors=skip_selectors,
        skip_attacks=skip_attacks,
    )
    progress_tracker.finalize('postprocess completed')

    metadata = {
        'manifest_version': manifest.version,
        'transcript_root': str(transcript_root),
        'skip_selectors': skip_selectors,
        'skip_attacks': skip_attacks,
        'progress': {
            'events_csv': str(progress_tracker.events_path),
            'latest_json': str(progress_tracker.latest_path),
            'plot_svg': str(progress_tracker.plot_path),
            'stage_unit_estimates': stage_units,
        },
        'selector_summary_rows': selector_summary['summary_rows'],
        'attack_checkpoint_rows': attack_summary['checkpoint_rows'],
        'metric_group_rows': metric_summary['attack_group_rows'],
        'evaluation_pair_rows': evaluation_summary['pair_rows'],
        'main_table_rows': summary_tables['main_table_rows'],
    }
    metadata_path = output_root / 'core_image_postprocess_metadata.json'
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return {
        'metadata_json': str(metadata_path),
        'progress_events_csv': str(progress_tracker.events_path),
        'progress_latest_json': str(progress_tracker.latest_path),
        'progress_plot_svg': str(progress_tracker.plot_path),
        **summary_tables,
    }


def _handle_training_progress_event(tracker: StudyProgressTracker, event: dict[str, Any]) -> None:
    event_name = str(event.get('event', ''))
    if event_name == 'training_started':
        tracker.training_started(
            dataset_id=str(event['dataset_id']),
            model_id=str(event['model_id']),
            seed=int(event['seed']),
            epochs=int(event['epochs']),
            batches_per_epoch=int(event['batches_per_epoch']),
        )
        return
    if event_name == 'training_progress':
        tracker.training_progress(
            dataset_id=str(event['dataset_id']),
            model_id=str(event['model_id']),
            seed=int(event['seed']),
            epoch=int(event['epoch']),
            max_epoch=int(event['epochs']),
            batch_index=int(event['batch_index']),
            batches_per_epoch=int(event['batches_per_epoch']),
            batch_delta=int(event['batch_delta']),
        )
        return
    if event_name == 'checkpoint_dumped':
        tracker.checkpoint_dumped(
            dataset_id=str(event['dataset_id']),
            model_id=str(event['model_id']),
            seed=int(event['seed']),
            checkpoint=int(event['checkpoint']),
            epochs=int(event['epochs']),
            detail=f"dumped {int(event['path_count'])} transcript files",
        )
        return
    if event_name == 'training_completed':
        tracker.training_completed(
            dataset_id=str(event['dataset_id']),
            model_id=str(event['model_id']),
            seed=int(event['seed']),
            epochs=int(event['epochs']),
            batches_per_epoch=int(event['batches_per_epoch']),
        )


def _handle_stage_progress_event(tracker: StudyProgressTracker, event: dict[str, Any]) -> None:
    event_name = str(event.get('event', ''))
    stage = str(event.get('stage', ''))
    if not stage:
        return
    if event_name == 'stage_started':
        tracker.stage_started(
            stage,
            str(event.get('detail', 'stage started')),
            total_units=int(event.get('total_units', 1)),
        )
        return
    if event_name == 'stage_progress':
        tracker.stage_progress(
            stage,
            completed_units=int(event.get('completed_units', 0)),
            total_units=int(event.get('total_units', tracker.stage_totals.get(stage, 1))),
            detail=str(event.get('detail', 'stage progress')),
            dataset_id=str(event.get('dataset_id', '')),
            model_id=str(event.get('model_id', '')),
            seed=int(event['seed']) if event.get('seed') not in {None, ''} else None,
            checkpoint=int(event['checkpoint']) if event.get('checkpoint') not in {None, ''} else None,
            force_plot=bool(event.get('force_plot', False)),
        )


SUMMARY_GROUP_FIELDS = [
    'track_id', 'track', 'dataset_id', 'model_id', 'secret',
    'selector_id', 'selector_family', 'selector_training_view', 'selector_channel',
    'attack_id', 'attack_family', 'attack_training_view', 'attack_channel',
    'threat_tier', 'side_information_class', 'compatibility_kind',
]


def _group_key(row: dict[str, str], fields: Iterable[str]) -> tuple[str, ...]:
    return tuple(row.get(field, '') for field in fields)


def _summarize_metric_rows(rows: list[dict[str, str]], value_fields: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(_group_key(row, SUMMARY_GROUP_FIELDS), []).append(row)
    out: list[dict[str, Any]] = []
    for key, members in sorted(grouped.items()):
        base = {field: members[0].get(field, '') for field in SUMMARY_GROUP_FIELDS}
        seeds = sorted({row.get('seed', '') for row in members if row.get('seed', '')})
        row_out: dict[str, Any] = {**base, 'num_seed_rows': len(members), 'seed_set': '|'.join(seeds)}
        for field in value_fields:
            values = [_parse_float(row.get(field)) for row in members]
            row_out[f'mean_{field}'] = _fmt(mean(values) if values else 0.0)
            row_out[f'std_{field}'] = _fmt(pstdev(values) if len(values) > 1 else 0.0)
        out.append(row_out)
    return out


def _training_view_for_summary_row(row: dict[str, Any]) -> str:
    selector_view = row.get('selector_training_view', '')
    attack_view = row.get('attack_training_view', '')
    if selector_view and attack_view and selector_view != attack_view:
        return f'{selector_view}|{attack_view}'
    return selector_view or attack_view


def _metric_tuple(row: dict[str, Any]) -> tuple[float, float, float]:
    return (
        _parse_float(row.get('mean_spearman_rho')),
        _parse_float(row.get('mean_top1_hit')),
        _parse_float(row.get('mean_selection_regret'), 1e9),
    )


def _is_metric_tie(left: dict[str, Any], right: dict[str, Any], tol: float = 1e-12) -> bool:
    left_rho, left_top1, left_regret = _metric_tuple(left)
    right_rho, right_top1, right_regret = _metric_tuple(right)
    return (
        abs(left_rho - right_rho) <= tol
        and abs(left_top1 - right_top1) <= tol
        and abs(left_regret - right_regret) <= tol
    )


def _selector_reduction_sort_key(
    row: dict[str, Any],
    *,
    prefer_final: bool = True,
) -> tuple[float, float, float, int, int, str]:
    return (
        -_parse_float(row.get('mean_top1_hit')),
        _parse_float(row.get('mean_selection_regret'), 1e9),
        -_parse_float(row.get('mean_spearman_rho')),
        0 if row.get('compatibility_kind', '') == 'exact_channel' else 1,
        0 if (prefer_final and row.get('selector_training_view', '') == 'final') else 1,
        row.get('selector_id', ''),
    )


def _best_selector_by_attack(rank_rows: list[dict[str, Any]], decision_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decision_index = {tuple(row.get(field, '') for field in SUMMARY_GROUP_FIELDS): row for row in decision_rows}
    attack_group_fields = [
        'track_id', 'track', 'dataset_id', 'model_id', 'secret',
        'attack_id', 'attack_family', 'attack_training_view', 'attack_channel',
        'threat_tier', 'side_information_class',
    ]
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rank_rows:
        grouped.setdefault(tuple(row.get(field, '') for field in attack_group_fields), []).append(row)
    out: list[dict[str, Any]] = []
    for _, members in sorted(grouped.items()):
        enriched: list[dict[str, Any]] = []
        for row in members:
            key = tuple(row.get(field, '') for field in SUMMARY_GROUP_FIELDS)
            decision = decision_index.get(key, {})
            enriched.append({
                **row,
                'mean_top1_hit': decision.get('mean_top1_hit', '0'),
                'mean_top2_hit': decision.get('mean_top2_hit', '0'),
                'mean_selection_regret': decision.get('mean_selection_regret', '0'),
                'mean_selection_regret_normalized': decision.get('mean_selection_regret_normalized', '0'),
            })
        ranked = sorted(enriched, key=lambda row: _selector_reduction_sort_key(row))
        best = dict(ranked[0])
        co_best = [row for row in ranked if _is_metric_tie(row, best)]
        best['training_view'] = _training_view_for_summary_row(best)
        best['num_best_selectors'] = len(co_best)
        best['co_best_selector_ids'] = '|'.join(sorted(row.get('selector_id', '') for row in co_best))
        best['co_best_selector_families'] = '|'.join(sorted({row.get('selector_family', '') for row in co_best}))
        best['co_best_selector_channels'] = '|'.join(sorted({row.get('selector_channel', '') for row in co_best}))
        out.append(best)
    out.sort(key=lambda row: (
        row.get('track_id', ''),
        row.get('dataset_id', ''),
        row.get('model_id', ''),
        row.get('secret', ''),
        row.get('attack_family', ''),
        row.get('attack_channel', ''),
        row.get('attack_training_view', ''),
    ))
    return out


def _main_table_from_best(best_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in best_rows:
        rows.append({
            'track_id': row.get('track_id', ''),
            'dataset_id': row.get('dataset_id', ''),
            'model_id': row.get('model_id', ''),
            'secret': row.get('secret', ''),
            'attack_family': row.get('attack_family', ''),
            'attack_channel': row.get('attack_channel', ''),
            'threat_tier': row.get('threat_tier', ''),
            'training_view': row.get('training_view', _training_view_for_summary_row(row)),
            'best_selector_id': row.get('selector_id', ''),
            'best_selector_family': row.get('selector_family', ''),
            'best_selector_training_view': row.get('selector_training_view', ''),
            'best_selector_channel': row.get('selector_channel', ''),
            'num_best_selectors': row.get('num_best_selectors', '1'),
            'co_best_selector_ids': row.get('co_best_selector_ids', row.get('selector_id', '')),
            'mean_spearman_rho': row.get('mean_spearman_rho', ''),
            'mean_top1_hit': row.get('mean_top1_hit', ''),
            'mean_selection_regret': row.get('mean_selection_regret', ''),
            'mean_selection_regret_normalized': row.get('mean_selection_regret_normalized', ''),
        })
    rows.sort(key=lambda r: (r['track_id'], r['dataset_id'], r['model_id'], r['secret'], r['training_view'], r['attack_family']))
    return rows


def _summarize_pareto_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    group_fields = ['track_id', 'track', 'dataset_id', 'model_id', 'training_view']
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(_group_key(row, group_fields), []).append(row)
    out: list[dict[str, Any]] = []
    for _, members in sorted(grouped.items()):
        seeds = sorted({row.get('seed', '') for row in members if row.get('seed', '')})
        jaccard_values = [_parse_float(row.get('pareto_front_overlap_jaccard')) for row in members]
        exact_values = [_parse_float(row.get('pareto_front_exact_match')) for row in members]
        out.append({
            **{field: members[0].get(field, '') for field in group_fields},
            'num_seed_rows': len(members),
            'seed_set': '|'.join(seeds),
            'mean_pareto_front_overlap_jaccard': _fmt(mean(jaccard_values) if jaccard_values else 0.0),
            'std_pareto_front_overlap_jaccard': _fmt(pstdev(jaccard_values) if len(jaccard_values) > 1 else 0.0),
            'pareto_front_exact_match_rate': _fmt(mean(exact_values) if exact_values else 0.0),
        })
    return out


def summarize_core_image_outputs(*, output_root: str | Path) -> dict[str, Any]:
    output_root = Path(output_root)
    evaluation_root = output_root / 'evaluation'
    summary_root = output_root / 'study_summary'
    summary_root.mkdir(parents=True, exist_ok=True)

    rank_rows = _read_csv(evaluation_root / 'evaluation_rank_metrics.csv')
    decision_rows = _read_csv(evaluation_root / 'evaluation_decision_metrics.csv')
    pareto_rows = _read_csv(evaluation_root / 'evaluation_pareto_overlap.csv')

    rank_summary = _summarize_metric_rows(rank_rows, ['spearman_rho', 'kendall_tau_b'])
    decision_summary = _summarize_metric_rows(
        decision_rows,
        [
            'top1_hit',
            'top2_hit',
            'selection_regret',
            'selection_regret_normalized',
            'worst_case_over_training_regret',
            'worst_case_over_training_regret_normalized',
        ],
    )
    best_selector = _best_selector_by_attack(rank_summary, decision_summary)
    pareto_summary = _summarize_pareto_rows(pareto_rows)
    main_table = _main_table_from_best(best_selector)

    rank_path = summary_root / 'core_image_rank_summary.csv'
    decision_path = summary_root / 'core_image_decision_summary.csv'
    best_path = summary_root / 'core_image_best_selector_by_attack.csv'
    pareto_path = summary_root / 'core_image_pareto_summary.csv'
    main_table_path = summary_root / 'core_image_main_table.csv'

    _write_csv(rank_path, rank_summary)
    _write_csv(decision_path, decision_summary)
    _write_csv(best_path, best_selector)
    _write_csv(pareto_path, pareto_summary)
    _write_csv(main_table_path, main_table)

    return {
        'rank_summary_csv': str(rank_path),
        'decision_summary_csv': str(decision_path),
        'best_selector_csv': str(best_path),
        'pareto_summary_csv': str(pareto_path),
        'main_table_csv': str(main_table_path),
        'rank_summary_rows': len(rank_summary),
        'decision_summary_rows': len(decision_summary),
        'best_selector_rows': len(best_selector),
        'pareto_summary_rows': len(pareto_summary),
        'main_table_rows': len(main_table),
    }


__all__ = [
    'CORE_IMAGE_TRACK_IDS',
    'CORE_IMAGE_DATASETS',
    'CoreImageRunSpec',
    'emit_core_image_plan',
    'build_core_image_run_specs',
    'run_core_image_study',
    'summarize_core_image_outputs',
    'parse_csv_list',
    'parse_csv_ints',
]
