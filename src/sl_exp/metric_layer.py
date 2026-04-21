from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

from .enums import ThreatTier
from .manifest_loader import load_manifest

_THREAT_ORDER = {
    ThreatTier.TIER0_TRANSCRIPT_ONLY.value: 0,
    ThreatTier.TIER1_MINIMAL_SIDE_INFO.value: 1,
    ThreatTier.TIER2_AUXILIARY_DATA.value: 2,
    ThreatTier.TIER3_STRONG_AUXILIARY.value: 3,
}

_MIN_TIER_BY_SIDE_INFO = {
    'same_artifact_supervised_split': ThreatTier.TIER0_TRANSCRIPT_ONLY.value,
    'same_artifact_minimal_support': ThreatTier.TIER1_MINIMAL_SIDE_INFO.value,
    'same_artifact_auxiliary_decoder': ThreatTier.TIER2_AUXILIARY_DATA.value,
    'same_artifact_auxiliary_strong_decoder': ThreatTier.TIER3_STRONG_AUXILIARY.value,
    'same_artifact_labeled_auxiliary': ThreatTier.TIER3_STRONG_AUXILIARY.value,
}


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def _parse_float(text: str | None, default: float = 0.0) -> float:
    if text is None or text == '':
        return default
    return float(text)


def _parse_int(text: str | None, default: int = 0) -> int:
    if text is None or text == '':
        return default
    return int(text)


def _available_tier_order(text: str) -> int:
    if text not in _THREAT_ORDER:
        raise ValueError(f'Unknown threat tier: {text}')
    return _THREAT_ORDER[text]


def validate_attack_metric_rows(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        attack_family = row.get('attack_family', '')
        secret = row.get('secret', '')
        channel = row.get('channel', '')
        threat_tier = row.get('threat_tier', '')
        side_info = row.get('side_information_class', '')
        requires_aux = row.get('requires_auxiliary_data', '').lower() == 'true'
        auxiliary_fraction = _parse_float(row.get('auxiliary_fraction', ''), default=0.0)

        missing = [k for k in ['attack_family', 'secret', 'channel', 'threat_tier', 'side_information_class'] if not row.get(k)]
        if missing:
            violations.append({
                'row_index': idx,
                'violation_code': 'missing_required_fields',
                'message': f'Missing required attack metric fields: {missing}',
                'attack_family': attack_family,
                'secret': secret,
                'channel': channel,
                'threat_tier': threat_tier,
                'side_information_class': side_info,
            })
            continue

        if threat_tier not in _THREAT_ORDER:
            violations.append({
                'row_index': idx,
                'violation_code': 'unknown_threat_tier',
                'message': f'Unknown threat tier: {threat_tier}',
                'attack_family': attack_family,
                'secret': secret,
                'channel': channel,
                'threat_tier': threat_tier,
                'side_information_class': side_info,
            })
            continue

        if side_info not in _MIN_TIER_BY_SIDE_INFO:
            violations.append({
                'row_index': idx,
                'violation_code': 'unknown_side_information_class',
                'message': f'Unknown side-information class: {side_info}',
                'attack_family': attack_family,
                'secret': secret,
                'channel': channel,
                'threat_tier': threat_tier,
                'side_information_class': side_info,
            })
            continue

        min_tier = _MIN_TIER_BY_SIDE_INFO[side_info]
        if _available_tier_order(threat_tier) < _available_tier_order(min_tier):
            violations.append({
                'row_index': idx,
                'violation_code': 'threat_tier_below_side_information_floor',
                'message': f'Side-information class {side_info} requires tier >= {min_tier} but row reports {threat_tier}.',
                'attack_family': attack_family,
                'secret': secret,
                'channel': channel,
                'threat_tier': threat_tier,
                'side_information_class': side_info,
            })

        if requires_aux and _available_tier_order(threat_tier) < _available_tier_order(ThreatTier.TIER2_AUXILIARY_DATA.value):
            violations.append({
                'row_index': idx,
                'violation_code': 'auxiliary_data_marked_below_tier2',
                'message': f'Auxiliary-data attack {attack_family} cannot be placed below tier2.',
                'attack_family': attack_family,
                'secret': secret,
                'channel': channel,
                'threat_tier': threat_tier,
                'side_information_class': side_info,
            })

        if requires_aux and auxiliary_fraction <= 0.0:
            violations.append({
                'row_index': idx,
                'violation_code': 'missing_positive_auxiliary_fraction',
                'message': f'Auxiliary-data attack {attack_family} must report a positive auxiliary fraction.',
                'attack_family': attack_family,
                'secret': secret,
                'channel': channel,
                'threat_tier': threat_tier,
                'side_information_class': side_info,
            })

        if (not requires_aux) and auxiliary_fraction > 0.0 and _available_tier_order(threat_tier) <= _available_tier_order(ThreatTier.TIER1_MINIMAL_SIDE_INFO.value):
            violations.append({
                'row_index': idx,
                'violation_code': 'transcript_only_row_reports_auxiliary_fraction',
                'message': f'Non-auxiliary attack {attack_family} should not report auxiliary_fraction={auxiliary_fraction}.',
                'attack_family': attack_family,
                'secret': secret,
                'channel': channel,
                'threat_tier': threat_tier,
                'side_information_class': side_info,
            })
    return violations


def _group_key(row: dict[str, str], fields: list[str]) -> tuple[str, ...]:
    return tuple(row.get(field, '') for field in fields)


def _unique_join(values: list[str]) -> str:
    cleaned = sorted({value for value in values if value not in {'', None}})
    return '|'.join(cleaned)


def _reduced_dim_summary(values: list[str]) -> str:
    dims = sorted({int(value) for value in values if value not in {'', None}})
    if not dims:
        return ''
    return str(dims[0]) if len(dims) == 1 else f'{dims[0]}..{dims[-1]}'


def build_attack_threat_groups(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    group_fields = [
        'track_id', 'track', 'dataset_id', 'model_id', 'secret', 'channel', 'attack_family',
        'threat_tier', 'side_information_class', 'requires_auxiliary_data',
        'distribution_mismatch', 'simulator_mismatch', 'simulator_width_multiplier', 'adapter_variant',
    ]
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(_group_key(row, group_fields), []).append(row)

    summaries: list[dict[str, Any]] = []
    for key in sorted(grouped):
        members = grouped[key]
        privacy_scores = [_parse_float(x['privacy_score']) for x in members]
        raw_values = [_parse_float(x['raw_metric_value']) for x in members]
        cuts = sorted({x['cut_id'] for x in members})
        checkpoints = sorted({int(x['checkpoint']) for x in members})
        seeds = sorted({int(x['seed']) for x in members})
        auxiliary_samples = [_parse_int(x.get('auxiliary_samples', ''), 0) for x in members]
        labeled_support_samples = [_parse_int(x.get('labeled_support_samples', ''), 0) for x in members]
        sample = members[0]
        summary = {field: sample.get(field, '') for field in group_fields}
        summary.update({
            'row_count': len(members),
            'num_cuts': len(cuts),
            'num_checkpoints': len(checkpoints),
            'num_seeds': len(seeds),
            'cut_ids': '|'.join(cuts),
            'checkpoint_ids': '|'.join(str(x) for x in checkpoints),
            'seed_ids': '|'.join(str(x) for x in seeds),
            'mean_privacy_score': f'{sum(privacy_scores)/max(len(privacy_scores),1):.12f}',
            'min_privacy_score': f'{min(privacy_scores):.12f}',
            'max_privacy_score': f'{max(privacy_scores):.12f}',
            'mean_raw_metric_value': f'{sum(raw_values)/max(len(raw_values),1):.12f}',
            'mean_auxiliary_samples': f'{sum(auxiliary_samples)/max(len(auxiliary_samples),1):.4f}',
            'mean_labeled_support_samples': f'{sum(labeled_support_samples)/max(len(labeled_support_samples),1):.4f}',
        })
        summaries.append(summary)
    return summaries


def build_selector_threat_groups(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    group_fields = [
        'track_id', 'track', 'dataset_id', 'model_id', 'secret', 'channel',
        'selector_family', 'training_view',
    ]
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(_group_key(row, group_fields), []).append(row)

    summaries: list[dict[str, Any]] = []
    for key in sorted(grouped):
        members = grouped[key]
        privacy_scores = [_parse_float(x['privacy_score']) for x in members]
        raw_values = [_parse_float(x['raw_leakage']) for x in members]
        cuts = sorted({x['cut_id'] for x in members})
        seeds = sorted({int(x['seed']) for x in members})
        selected_checkpoints = sorted({int(x['selected_checkpoint']) for x in members if x.get('selected_checkpoint') not in {'', None}})
        sample = members[0]
        summary = {field: sample.get(field, '') for field in group_fields}
        summary.update({
            'row_count': len(members),
            'num_cuts': len(cuts),
            'num_seeds': len(seeds),
            'cut_ids': '|'.join(cuts),
            'seed_ids': '|'.join(str(x) for x in seeds),
            'selected_checkpoint_ids': '|'.join(str(x) for x in selected_checkpoints),
            'mean_privacy_score': f'{sum(privacy_scores)/max(len(privacy_scores),1):.12f}',
            'min_privacy_score': f'{min(privacy_scores):.12f}',
            'max_privacy_score': f'{max(privacy_scores):.12f}',
            'mean_raw_leakage': f'{sum(raw_values)/max(len(raw_values),1):.12f}',
            'alias_source': _unique_join([x.get('alias_source', '') for x in members]),
            'reduced_dim_summary': _reduced_dim_summary([x.get('reduced_dim', '') for x in members]),
        })
        summaries.append(summary)
    return summaries


def build_selector_attack_index(selector_summary_rows: list[dict[str, str]], attack_checkpoint_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    selector_index: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in selector_summary_rows:
        key = (
            row['track_id'], row['dataset_id'], row['model_id'], row['cut_id'], row['seed'], row['secret'], row['channel'],
        )
        selector_index.setdefault(key, []).append(row)

    joined: list[dict[str, Any]] = []
    for attack in attack_checkpoint_rows:
        key = (
            attack['track_id'], attack['dataset_id'], attack['model_id'], attack['cut_id'], attack['seed'], attack['secret'], attack['channel'],
        )
        matches = selector_index.get(key, [])
        for selector in matches:
            joined.append({
                'track_id': attack['track_id'],
                'track': attack['track'],
                'dataset_id': attack['dataset_id'],
                'model_id': attack['model_id'],
                'cut_id': attack['cut_id'],
                'checkpoint': attack['checkpoint'],
                'seed': attack['seed'],
                'secret': attack['secret'],
                'channel': attack['channel'],
                'selector_id': selector['selector_id'],
                'selector_family': selector['selector_family'],
                'selector_training_view': selector['training_view'],
                'selector_selected_checkpoint': selector['selected_checkpoint'],
                'selector_privacy_score': selector['privacy_score'],
                'selector_raw_leakage': selector['raw_leakage'],
                'selector_alias_source': selector.get('alias_source', ''),
                'selector_reduced_dim': selector.get('reduced_dim', ''),
                'attack_id': attack['attack_id'],
                'attack_family': attack['attack_family'],
                'attack_threat_tier': attack['threat_tier'],
                'side_information_class': attack['side_information_class'],
                'requires_auxiliary_data': attack['requires_auxiliary_data'],
                'auxiliary_fraction': attack['auxiliary_fraction'],
                'distribution_mismatch': attack['distribution_mismatch'],
                'simulator_mismatch': attack['simulator_mismatch'],
                'support_labels_per_class': attack['support_labels_per_class'],
                'simulator_width_multiplier': attack.get('simulator_width_multiplier', ''),
                'adapter_variant': attack['adapter_variant'],
                'attack_metric_name': attack['raw_metric_name'],
                'attack_metric_value': attack['raw_metric_value'],
                'attack_privacy_score': attack['privacy_score'],
            })
    joined.sort(key=lambda row: (
        row['track_id'], row['dataset_id'], row['model_id'], row['cut_id'], int(row['seed']), row['secret'], row['channel'],
        row['selector_id'], row['attack_id'], int(row['checkpoint']),
    ))
    return joined


def build_metric_layer(
    *,
    manifest_path: str | Path,
    selector_root: str | Path,
    attack_root: str | Path,
    output_root: str | Path,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    selector_summary_rows = _read_csv(Path(selector_root) / 'selector_scores_summary.csv')
    attack_checkpoint_rows = _read_csv(Path(attack_root) / 'attack_scores_checkpoint.csv')
    total_units = 4
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_started',
            'stage': 'metric_layer',
            'total_units': total_units,
            'detail': (
                f'loaded {len(selector_summary_rows)} selector summaries and '
                f'{len(attack_checkpoint_rows)} attack rows'
            ),
        })

    violations = validate_attack_metric_rows(attack_checkpoint_rows)
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_progress',
            'stage': 'metric_layer',
            'completed_units': 1,
            'total_units': total_units,
            'detail': f'validated attack rows ({len(violations)} violations)',
        })
    attack_groups = build_attack_threat_groups(attack_checkpoint_rows)
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_progress',
            'stage': 'metric_layer',
            'completed_units': 2,
            'total_units': total_units,
            'detail': f'built {len(attack_groups)} attack threat groups',
        })
    selector_groups = build_selector_threat_groups(selector_summary_rows)
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_progress',
            'stage': 'metric_layer',
            'completed_units': 3,
            'total_units': total_units,
            'detail': f'built {len(selector_groups)} selector threat groups',
        })
    joined_rows = build_selector_attack_index(selector_summary_rows, attack_checkpoint_rows)
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_progress',
            'stage': 'metric_layer',
            'completed_units': 4,
            'total_units': total_units,
            'detail': f'built {len(joined_rows)} selector-attack index rows',
        })

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    attack_group_path = output_root / 'threat_metric_attack_groups.csv'
    selector_group_path = output_root / 'threat_metric_selector_groups.csv'
    joined_path = output_root / 'threat_metric_selector_attack_index.csv'
    checks_path = output_root / 'threat_metric_checks.json'
    metadata_path = output_root / 'threat_metric_run_metadata.json'

    if attack_groups:
        with attack_group_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(attack_groups[0].keys()))
            writer.writeheader()
            writer.writerows(attack_groups)
    else:
        attack_group_path.write_text('')

    if selector_groups:
        with selector_group_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(selector_groups[0].keys()))
            writer.writeheader()
            writer.writerows(selector_groups)
    else:
        selector_group_path.write_text('')

    if joined_rows:
        with joined_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(joined_rows[0].keys()))
            writer.writeheader()
            writer.writerows(joined_rows)
    else:
        joined_path.write_text('')

    checks = {
        'manifest_version': manifest.version,
        'attack_rows_checked': len(attack_checkpoint_rows),
        'violation_count': len(violations),
        'violations': violations,
    }
    checks_path.write_text(json.dumps(checks, indent=2))

    metadata = {
        'manifest_version': manifest.version,
        'selector_root': str(selector_root),
        'attack_root': str(attack_root),
        'selector_summary_rows': len(selector_summary_rows),
        'attack_checkpoint_rows': len(attack_checkpoint_rows),
        'attack_group_rows': len(attack_groups),
        'selector_group_rows': len(selector_groups),
        'selector_attack_index_rows': len(joined_rows),
        'violation_count': len(violations),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return {
        'attack_group_csv': str(attack_group_path),
        'selector_group_csv': str(selector_group_path),
        'selector_attack_index_csv': str(joined_path),
        'checks_json': str(checks_path),
        'metadata_json': str(metadata_path),
        'attack_group_rows': len(attack_groups),
        'selector_group_rows': len(selector_groups),
        'selector_attack_index_rows': len(joined_rows),
        'violation_count': len(violations),
    }
