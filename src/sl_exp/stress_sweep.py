from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

import yaml

from .attacks import compute_and_write_attack_tables
from .core_image_study import CORE_IMAGE_DATASETS, CoreImageRunSpec, _parse_float, _read_csv, _write_csv, parse_csv_ints, parse_csv_list
from .evaluation import evaluate_selector_usefulness
from .manifest_loader import emit_atomic_run_plan, load_manifest
from .metric_layer import build_metric_layer
from .selectors import compute_and_write_selector_tables
from .training import PlainSLTrainer
from .schemas import AttackSpec, ExperimentManifest, TrackSpec


@dataclass(slots=True)
class StressSweepConfig:
    base_track_id: str
    sweep_track_id: str
    auxiliary_fractions: list[float]
    distribution_mismatches: list[str]
    simulator_mismatches: list[str]
    support_labels_per_class: list[int]
    simulator_width_multipliers: list[float]


STRESS_SUMMARY_GROUP_FIELDS = [
    'track_id', 'track', 'dataset_id', 'model_id', 'secret',
    'attack_family', 'attack_channel', 'selector_id', 'selector_family', 'selector_training_view', 'selector_channel',
    'threat_tier', 'side_information_class', 'compatibility_kind',
    'auxiliary_fraction', 'distribution_mismatch', 'simulator_mismatch', 'support_labels_per_class', 'simulator_width_multiplier',
]

ROBUSTNESS_GROUP_FIELDS = [
    'track_id', 'track', 'dataset_id', 'model_id', 'secret',
    'attack_family', 'attack_channel', 'selector_id', 'selector_family', 'selector_training_view', 'selector_channel',
    'threat_tier', 'side_information_class', 'compatibility_kind',
]

REGIME_BEST_FIELDS = [
    'track_id', 'track', 'dataset_id', 'model_id', 'secret',
    'attack_family', 'attack_channel', 'threat_tier', 'side_information_class', 'compatibility_kind',
    'auxiliary_fraction', 'distribution_mismatch', 'simulator_mismatch', 'support_labels_per_class', 'simulator_width_multiplier',
]


def _unique_preserve(values: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _sanitize_token(text: str) -> str:
    return ''.join(ch if ch.isalnum() else '_' for ch in text).strip('_')


def _fmt_float_token(x: float) -> str:
    return str(x).replace('.', 'p')


def _default_stress_sweep_config(manifest: ExperimentManifest) -> StressSweepConfig:
    raw = dict(manifest.raw.get('stress_sweep_defaults', {}))
    return StressSweepConfig(
        base_track_id=str(raw.get('base_track_id', 'auxiliary_image_main')),
        sweep_track_id=str(raw.get('sweep_track_id', 'auxiliary_image_stress')),
        auxiliary_fractions=[float(x) for x in raw.get('auxiliary_fractions', [0.1, 0.3, 0.5])],
        distribution_mismatches=[str(x) for x in raw.get('distribution_mismatches', ['matched', 'feature_shift', 'class_drop_last'])],
        simulator_mismatches=[str(x) for x in raw.get('simulator_mismatches', ['same_architecture', 'different_architecture'])],
        support_labels_per_class=[int(x) for x in raw.get('support_labels_per_class', [1, 2, 4])],
        simulator_width_multipliers=[float(x) for x in raw.get('simulator_width_multipliers', [0.5, 1.0])],
    )


def build_stress_sweep_config(
    manifest: ExperimentManifest,
    *,
    auxiliary_fractions: list[float] | None = None,
    distribution_mismatches: list[str] | None = None,
    simulator_mismatches: list[str] | None = None,
    support_labels_per_class: list[int] | None = None,
    simulator_width_multipliers: list[float] | None = None,
) -> StressSweepConfig:
    base = _default_stress_sweep_config(manifest)
    return StressSweepConfig(
        base_track_id=base.base_track_id,
        sweep_track_id=base.sweep_track_id,
        auxiliary_fractions=_unique_preserve([float(x) for x in (auxiliary_fractions if auxiliary_fractions is not None else base.auxiliary_fractions)]),
        distribution_mismatches=_unique_preserve([str(x) for x in (distribution_mismatches if distribution_mismatches is not None else base.distribution_mismatches)]),
        simulator_mismatches=_unique_preserve([str(x) for x in (simulator_mismatches if simulator_mismatches is not None else base.simulator_mismatches)]),
        support_labels_per_class=_unique_preserve([int(x) for x in (support_labels_per_class if support_labels_per_class is not None else base.support_labels_per_class)]),
        simulator_width_multipliers=_unique_preserve([float(x) for x in (simulator_width_multipliers if simulator_width_multipliers is not None else base.simulator_width_multipliers)]),
    )


def _expand_attack_variants(base_attack: AttackSpec, cfg: StressSweepConfig) -> list[AttackSpec]:
    variants: list[AttackSpec] = []
    fractions = cfg.auxiliary_fractions if base_attack.requires_auxiliary_data else [float(base_attack.auxiliary_fraction or 0.0)]
    if base_attack.family.value == 'fora':
        distribution_mismatches = cfg.distribution_mismatches
        simulator_mismatches = [base_attack.simulator_mismatch]
        widths = [1.0]
        support_values = [base_attack.support_labels_per_class]
    elif base_attack.family.value == 'sdar':
        distribution_mismatches = cfg.distribution_mismatches
        simulator_mismatches = cfg.simulator_mismatches
        widths = cfg.simulator_width_multipliers
        support_values = [base_attack.support_labels_per_class]
    elif base_attack.family.value == 'gramssat':
        distribution_mismatches = cfg.distribution_mismatches
        simulator_mismatches = cfg.simulator_mismatches
        widths = cfg.simulator_width_multipliers
        support_values = cfg.support_labels_per_class
    else:
        distribution_mismatches = [base_attack.distribution_mismatch]
        simulator_mismatches = [base_attack.simulator_mismatch]
        widths = [float(base_attack.simulator_width_multiplier)]
        support_values = [base_attack.support_labels_per_class]

    for aux in fractions:
        for dist in distribution_mismatches:
            for sim in simulator_mismatches:
                for support in support_values:
                    for width in widths:
                        parts = [
                            base_attack.attack_id,
                            f'aux{_fmt_float_token(aux)}',
                            _sanitize_token(dist),
                            _sanitize_token(sim),
                            f'sup{0 if support is None else int(support)}',
                            f'width{_fmt_float_token(width)}',
                        ]
                        attack_id = '__'.join(parts)
                        notes = f'{base_attack.notes} [stress variant]'
                        variants.append(replace(
                            base_attack,
                            attack_id=attack_id,
                            auxiliary_fraction=float(aux),
                            distribution_mismatch=dist,
                            simulator_mismatch=sim,
                            support_labels_per_class=support,
                            simulator_width_multiplier=float(width),
                            adapter_variant=f'{base_attack.adapter_variant}|stress_variant',
                            notes=notes,
                        ))
    return variants


def build_stress_manifest(
    manifest: ExperimentManifest,
    cfg: StressSweepConfig,
    *,
    dataset_ids: list[str] | None = None,
    model_ids: list[str] | None = None,
    seeds: list[int] | None = None,
    checkpoints: list[int] | None = None,
) -> ExperimentManifest:
    base_track = manifest.get_track(cfg.base_track_id)
    filtered_datasets = [x for x in base_track.datasets if x in CORE_IMAGE_DATASETS and (dataset_ids is None or x in dataset_ids)]
    filtered_models = [x for x in base_track.models if model_ids is None or x in model_ids]
    filtered_seeds = [x for x in base_track.seeds if seeds is None or x in seeds]
    if not filtered_datasets or not filtered_models or not filtered_seeds:
        raise ValueError('Stress sweep filters removed all dataset/model/seed combinations.')

    base_attacks = [manifest.get_attack(x) for x in base_track.attacks if manifest.get_attack(x).requires_auxiliary_data]
    expanded_attacks: list[AttackSpec] = []
    for attack in base_attacks:
        expanded_attacks.extend(_expand_attack_variants(attack, cfg))

    stress_track = TrackSpec(
        track_id=cfg.sweep_track_id,
        track=base_track.track,
        datasets=filtered_datasets,
        models=filtered_models,
        selectors=list(base_track.selectors),
        attacks=[x.attack_id for x in expanded_attacks],
        checkpoints=list(checkpoints if checkpoints is not None else base_track.checkpoints),
        seeds=filtered_seeds,
        notes='Step-9 auxiliary stress sweep over side-information and simulator contracts.',
    )
    raw = dict(manifest.raw)
    raw['version'] = '0.9.0-step9'
    raw['stress_sweep_defaults'] = {
        'base_track_id': cfg.base_track_id,
        'sweep_track_id': cfg.sweep_track_id,
        'auxiliary_fractions': cfg.auxiliary_fractions,
        'distribution_mismatches': cfg.distribution_mismatches,
        'simulator_mismatches': cfg.simulator_mismatches,
        'support_labels_per_class': cfg.support_labels_per_class,
        'simulator_width_multipliers': cfg.simulator_width_multipliers,
    }
    return ExperimentManifest(
        project_name=manifest.project_name,
        version='0.9.0-step9',
        datasets=list(manifest.datasets),
        models=list(manifest.models),
        selectors=list(manifest.selectors),
        attacks=expanded_attacks,
        tracks=[stress_track],
        raw=raw,
    )


def _manifest_to_raw(manifest: ExperimentManifest) -> dict[str, Any]:
    return {
        'project_name': manifest.project_name,
        'version': manifest.version,
        'datasets': [
            {
                'dataset_id': x.dataset_id,
                'family': x.family,
                'task_type': x.task_type,
                'num_classes': x.num_classes,
                'primary_split': x.primary_split,
                'notes': x.notes,
            }
            for x in manifest.datasets
        ],
        'models': [
            {'model_id': x.model_id, 'family': x.family, 'cut_ids': list(x.cut_ids), 'notes': x.notes}
            for x in manifest.models
        ],
        'selectors': [
            {
                'selector_id': x.selector_id,
                'family': x.family.value,
                'secret': x.secret.value,
                'channel': x.channel.value,
                'training_view': x.training_view,
                'rank_cap': x.rank_cap,
                'shrinkage_alpha': x.shrinkage_alpha,
                'covariance_reg': x.covariance_reg,
                'min_class_count': x.min_class_count,
                'pairwise_weighting': x.pairwise_weighting,
                'reduction_mode': x.reduction_mode,
                'deprecated_alias_of': x.deprecated_alias_of,
                'notes': x.notes,
            }
            for x in manifest.selectors
        ],
        'attacks': [
            {
                'attack_id': x.attack_id,
                'family': x.family.value,
                'secret': x.secret.value,
                'channels': [c.value for c in x.channels],
                'threat_tier': x.threat_tier.value,
                'requires_auxiliary_data': x.requires_auxiliary_data,
                'auxiliary_fraction': x.auxiliary_fraction,
                'distribution_mismatch': x.distribution_mismatch,
                'simulator_mismatch': x.simulator_mismatch,
                'support_labels_per_class': x.support_labels_per_class,
                'simulator_width_multiplier': x.simulator_width_multiplier,
                'adapter_variant': x.adapter_variant,
                'notes': x.notes,
            }
            for x in manifest.attacks
        ],
        'tracks': [
            {
                'track_id': x.track_id,
                'track': x.track.value,
                'datasets': list(x.datasets),
                'models': list(x.models),
                'selectors': list(x.selectors),
                'attacks': list(x.attacks),
                'checkpoints': list(x.checkpoints),
                'seeds': list(x.seeds),
                'notes': x.notes,
            }
            for x in manifest.tracks
        ],
        'stress_sweep_defaults': manifest.raw.get('stress_sweep_defaults', {}),
    }


def write_stress_manifest(manifest: ExperimentManifest, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(_manifest_to_raw(manifest), sort_keys=False))
    return str(path)


def _stress_plan_rows(manifest: ExperimentManifest) -> list[dict[str, Any]]:
    rows = emit_atomic_run_plan(manifest)
    rows.sort(key=lambda r: (
        r['track_id'], r['dataset_id'], r['model_id'], int(r['seed']), int(r['checkpoint']), r['cut_id'], r['selector_id'], r['attack_id']
    ))
    return rows


def emit_stress_sweep_plan(
    *,
    manifest_path: str | Path,
    output_path: str | Path,
    dataset_ids: list[str] | None = None,
    model_ids: list[str] | None = None,
    seeds: list[int] | None = None,
    checkpoints: list[int] | None = None,
    auxiliary_fractions: list[float] | None = None,
    distribution_mismatches: list[str] | None = None,
    simulator_mismatches: list[str] | None = None,
    support_labels_per_class: list[int] | None = None,
    simulator_width_multipliers: list[float] | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    cfg = build_stress_sweep_config(
        manifest,
        auxiliary_fractions=auxiliary_fractions,
        distribution_mismatches=distribution_mismatches,
        simulator_mismatches=simulator_mismatches,
        support_labels_per_class=support_labels_per_class,
        simulator_width_multipliers=simulator_width_multipliers,
    )
    stress_manifest = build_stress_manifest(
        manifest,
        cfg,
        dataset_ids=dataset_ids,
        model_ids=model_ids,
        seeds=seeds,
        checkpoints=checkpoints,
    )
    rows = _stress_plan_rows(stress_manifest)
    _write_csv(output_path, rows)
    return {
        'plan_csv': str(output_path),
        'row_count': len(rows),
        'track_ids': [track.track_id for track in stress_manifest.tracks],
        'attack_variants': len(stress_manifest.attacks),
        'datasets': stress_manifest.tracks[0].datasets,
        'models': stress_manifest.tracks[0].models,
        'seeds': stress_manifest.tracks[0].seeds,
    }


def build_stress_run_specs(
    manifest: ExperimentManifest,
    track_id: str,
    *,
    epochs_override: int | None = None,
) -> list[CoreImageRunSpec]:
    track = manifest.get_track(track_id)
    specs: list[CoreImageRunSpec] = []
    for dataset_id in track.datasets:
        for model_id in track.models:
            for seed in track.seeds:
                checkpoints = sorted(track.checkpoints)
                specs.append(CoreImageRunSpec(
                    dataset_id=dataset_id,
                    model_id=model_id,
                    seed=seed,
                    checkpoints=checkpoints,
                    max_epoch=epochs_override if epochs_override is not None else max(checkpoints),
                    track_ids=(track_id,),
                ))
    return specs


def _group_key(row: dict[str, str], fields: Iterable[str]) -> tuple[str, ...]:
    return tuple(row.get(field, '') for field in fields)


def _summarize_metric_rows(rows: list[dict[str, str]], group_fields: list[str], value_fields: list[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(_group_key(row, group_fields), []).append(row)
    out: list[dict[str, Any]] = []
    for _, members in sorted(grouped.items()):
        base = {field: members[0].get(field, '') for field in group_fields}
        seeds = sorted({row.get('seed', '') for row in members if row.get('seed', '')})
        result: dict[str, Any] = {**base, 'num_seed_rows': len(members), 'seed_set': '|'.join(seeds)}
        for field in value_fields:
            values = [_parse_float(row.get(field)) for row in members]
            result[f'mean_{field}'] = f'{mean(values) if values else 0.0:.12f}'
            result[f'std_{field}'] = f'{pstdev(values) if len(values) > 1 else 0.0:.12f}'
        out.append(result)
    return out


def _best_selector_by_regime(rank_rows: list[dict[str, Any]], decision_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decision_index = {
        tuple(row.get(field, '') for field in STRESS_SUMMARY_GROUP_FIELDS): row
        for row in decision_rows
    }
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in rank_rows:
        grouped.setdefault(tuple(row.get(field, '') for field in REGIME_BEST_FIELDS), []).append(row)
    out: list[dict[str, Any]] = []
    for _, members in sorted(grouped.items()):
        enriched: list[dict[str, Any]] = []
        for row in members:
            key = tuple(row.get(field, '') for field in STRESS_SUMMARY_GROUP_FIELDS)
            dec = decision_index.get(key, {})
            enriched.append({
                **row,
                'mean_top1_hit': dec.get('mean_top1_hit', '0'),
                'mean_top2_hit': dec.get('mean_top2_hit', '0'),
                'mean_selection_regret': dec.get('mean_selection_regret', '0'),
            })
        best = sorted(
            enriched,
            key=lambda r: (
                -_parse_float(r.get('mean_spearman_rho')),
                -_parse_float(r.get('mean_top1_hit')),
                _parse_float(r.get('mean_selection_regret'), 1e9),
                r.get('selector_id', ''),
            ),
        )[0]
        out.append(best)
    return out


def summarize_stress_sweep_outputs(*, output_root: str | Path) -> dict[str, Any]:
    output_root = Path(output_root)
    evaluation_root = output_root / 'evaluation'
    summary_root = output_root / 'stress_summary'
    summary_root.mkdir(parents=True, exist_ok=True)

    rank_rows = _read_csv(evaluation_root / 'evaluation_rank_metrics.csv')
    decision_rows = _read_csv(evaluation_root / 'evaluation_decision_metrics.csv')

    rank_summary = _summarize_metric_rows(rank_rows, STRESS_SUMMARY_GROUP_FIELDS, ['spearman_rho', 'kendall_tau_b'])
    decision_summary = _summarize_metric_rows(decision_rows, STRESS_SUMMARY_GROUP_FIELDS, ['top1_hit', 'top2_hit', 'selection_regret', 'worst_case_over_training_regret'])
    selector_robustness = _summarize_metric_rows(rank_rows, ROBUSTNESS_GROUP_FIELDS, ['spearman_rho', 'kendall_tau_b'])
    decision_robustness = _summarize_metric_rows(decision_rows, ROBUSTNESS_GROUP_FIELDS, ['top1_hit', 'top2_hit', 'selection_regret'])
    best_by_regime = _best_selector_by_regime(rank_summary, decision_summary)

    rank_path = summary_root / 'stress_sweep_rank_summary.csv'
    decision_path = summary_root / 'stress_sweep_decision_summary.csv'
    robustness_path = summary_root / 'stress_sweep_selector_robustness.csv'
    regime_path = summary_root / 'stress_sweep_best_selector_by_regime.csv'

    _write_csv(rank_path, rank_summary)
    _write_csv(decision_path, decision_summary)

    # merge rank and decision robustness by exact shared key
    decision_index = {tuple(row.get(field, '') for field in ROBUSTNESS_GROUP_FIELDS): row for row in decision_robustness}
    robustness_rows: list[dict[str, Any]] = []
    for row in selector_robustness:
        key = tuple(row.get(field, '') for field in ROBUSTNESS_GROUP_FIELDS)
        dec = decision_index.get(key, {})
        merged = dict(row)
        for field, value in dec.items():
            if field in ROBUSTNESS_GROUP_FIELDS or field in {'num_seed_rows', 'seed_set'}:
                continue
            merged[field] = value
        robustness_rows.append(merged)
    _write_csv(robustness_path, robustness_rows)
    _write_csv(regime_path, best_by_regime)

    return {
        'rank_summary_csv': str(rank_path),
        'decision_summary_csv': str(decision_path),
        'selector_robustness_csv': str(robustness_path),
        'best_by_regime_csv': str(regime_path),
        'rank_summary_rows': len(rank_summary),
        'decision_summary_rows': len(decision_summary),
        'selector_robustness_rows': len(robustness_rows),
        'best_by_regime_rows': len(best_by_regime),
    }


def parse_csv_floats(text: str | None) -> list[float] | None:
    if text is None:
        return None
    values = [float(x.strip()) for x in text.split(',') if x.strip()]
    return values or None


def run_stress_sweep(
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
    auxiliary_fractions: list[float] | None = None,
    distribution_mismatches: list[str] | None = None,
    simulator_mismatches: list[str] | None = None,
    support_labels_per_class: list[int] | None = None,
    simulator_width_multipliers: list[float] | None = None,
) -> dict[str, Any]:
    base_manifest = load_manifest(manifest_path)
    cfg = build_stress_sweep_config(
        base_manifest,
        auxiliary_fractions=auxiliary_fractions,
        distribution_mismatches=distribution_mismatches,
        simulator_mismatches=simulator_mismatches,
        support_labels_per_class=support_labels_per_class,
        simulator_width_multipliers=simulator_width_multipliers,
    )
    stress_manifest = build_stress_manifest(
        base_manifest,
        cfg,
        dataset_ids=dataset_ids,
        model_ids=model_ids,
        seeds=seeds,
        checkpoints=checkpoints,
    )

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_out = output_root / 'configs' / 'stress_manifest_expanded.yaml'
    write_stress_manifest(stress_manifest, manifest_out)

    plan_summary = emit_stress_sweep_plan(
        manifest_path=manifest_path,
        output_path=output_root / 'stress_sweep_execution_plan.csv',
        dataset_ids=dataset_ids,
        model_ids=model_ids,
        seeds=seeds,
        checkpoints=checkpoints,
        auxiliary_fractions=auxiliary_fractions,
        distribution_mismatches=distribution_mismatches,
        simulator_mismatches=simulator_mismatches,
        support_labels_per_class=support_labels_per_class,
        simulator_width_multipliers=simulator_width_multipliers,
    )

    transcript_root = output_root / 'transcripts'
    selector_root = output_root / 'selectors'
    attack_root = output_root / 'attacks'
    metric_root = output_root / 'metric_layer'
    evaluation_root = output_root / 'evaluation'

    specs = build_stress_run_specs(stress_manifest, stress_manifest.tracks[0].track_id, epochs_override=epochs)
    training_summaries: list[dict[str, Any]] = []
    for spec in specs:
        trainer = PlainSLTrainer(
            stress_manifest,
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
            )
        )

    selector_summary = compute_and_write_selector_tables(
        manifest=stress_manifest,
        transcript_root=transcript_root,
        output_root=selector_root,
    )
    attack_summary = compute_and_write_attack_tables(
        manifest=stress_manifest,
        transcript_root=transcript_root,
        output_root=attack_root,
        track_id=stress_manifest.tracks[0].track_id,
    )
    metric_summary = build_metric_layer(
        manifest_path=manifest_out,
        selector_root=selector_root,
        attack_root=attack_root,
        output_root=metric_root,
    )
    evaluation_summary = evaluate_selector_usefulness(
        manifest_path=manifest_out,
        selector_root=selector_root,
        attack_root=attack_root,
        metric_root=metric_root,
        output_root=evaluation_root,
    )
    summary_tables = summarize_stress_sweep_outputs(output_root=output_root)

    coverage = {
        'manifest_version': stress_manifest.version,
        'track_id': stress_manifest.tracks[0].track_id,
        'attack_variants': len(stress_manifest.attacks),
        'plan_row_count': plan_summary['row_count'],
        'run_count': len(specs),
        'training_summaries': training_summaries,
        'selector_summary_rows': selector_summary['summary_rows'],
        'attack_checkpoint_rows': attack_summary['checkpoint_rows'],
        'metric_group_rows': metric_summary['attack_group_rows'],
        'evaluation_pair_rows': evaluation_summary['pair_rows'],
        **summary_tables,
    }
    (output_root / 'stress_sweep_coverage.json').write_text(json.dumps(coverage, indent=2))
    metadata = {
        'manifest_version': stress_manifest.version,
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
        'stress_sweep_config': {
            'auxiliary_fractions': cfg.auxiliary_fractions,
            'distribution_mismatches': cfg.distribution_mismatches,
            'simulator_mismatches': cfg.simulator_mismatches,
            'support_labels_per_class': cfg.support_labels_per_class,
            'simulator_width_multipliers': cfg.simulator_width_multipliers,
        },
    }
    (output_root / 'stress_sweep_metadata.json').write_text(json.dumps(metadata, indent=2))
    return {
        'expanded_manifest': str(manifest_out),
        'execution_plan_csv': str(output_root / 'stress_sweep_execution_plan.csv'),
        'coverage_json': str(output_root / 'stress_sweep_coverage.json'),
        'metadata_json': str(output_root / 'stress_sweep_metadata.json'),
        **summary_tables,
    }


__all__ = [
    'StressSweepConfig',
    'build_stress_sweep_config',
    'build_stress_manifest',
    'write_stress_manifest',
    'emit_stress_sweep_plan',
    'build_stress_run_specs',
    'summarize_stress_sweep_outputs',
    'parse_csv_floats',
    'run_stress_sweep',
]
