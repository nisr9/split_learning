from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from .manifest_loader import load_manifest


@dataclass(slots=True)
class AttackAggregateKey:
    track_id: str
    track: str
    dataset_id: str
    model_id: str
    cut_id: str
    seed: str
    attack_id: str
    attack_family: str
    secret: str
    channel: str
    threat_tier: str
    side_information_class: str
    requires_auxiliary_data: str
    auxiliary_fraction: str
    distribution_mismatch: str
    simulator_mismatch: str
    support_labels_per_class: str
    simulator_width_multiplier: str
    adapter_variant: str
    raw_metric_name: str


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def _parse_int(text: str | None, default: int = 0) -> int:
    if text in {None, ''}:
        return default
    return int(text)


def _fmt(x: float) -> str:
    return f'{x:.12f}'


def _group_key(row: dict[str, str], fields: Iterable[str]) -> tuple[str, ...]:
    return tuple(row.get(field, '') for field in fields)


_AGG_KEY_FIELDS = [
    'track_id', 'track', 'dataset_id', 'model_id', 'cut_id', 'seed', 'attack_id', 'attack_family', 'secret', 'channel',
    'threat_tier', 'side_information_class', 'requires_auxiliary_data', 'auxiliary_fraction',
    'distribution_mismatch', 'simulator_mismatch', 'support_labels_per_class', 'simulator_width_multiplier', 'adapter_variant', 'raw_metric_name',
]


def aggregate_attack_rows(attack_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in attack_rows:
        grouped.setdefault(_group_key(row, _AGG_KEY_FIELDS), []).append(row)

    out: list[dict[str, Any]] = []
    for key in sorted(grouped):
        members = grouped[key]
        members_sorted = sorted(members, key=lambda r: _parse_int(r.get('checkpoint', '0')))
        available = [_parse_int(r.get('checkpoint', '0')) for r in members_sorted]
        final_row = members_sorted[-1]
        worst_row = min(members_sorted, key=lambda r: (_parse_float(r.get('privacy_score')), _parse_int(r.get('checkpoint', '0'))))
        for training_view, chosen in [('final', final_row), ('worst_case_over_training', worst_row)]:
            out.append({
                **{field: chosen.get(field, '') for field in _AGG_KEY_FIELDS},
                'training_view': training_view,
                'selected_checkpoint': chosen.get('checkpoint', ''),
                'available_checkpoints': '|'.join(str(x) for x in available),
                'attack_privacy_score': chosen.get('privacy_score', ''),
                'attack_raw_metric_value': chosen.get('raw_metric_value', ''),
            })
    return out


def _channel_compatibility(selector_channel: str, attack_channel: str) -> str:
    if selector_channel == attack_channel:
        return 'exact_channel'
    if selector_channel == 'zg' and attack_channel in {'z', 'g'}:
        return 'selector_superset_channel'
    if attack_channel == 'zg' and selector_channel in {'z', 'g'}:
        return 'attack_superset_channel'
    return ''


_SELECTOR_PAIR_FIELDS = [
    'track_id', 'track', 'dataset_id', 'model_id', 'cut_id', 'seed', 'secret',
    'selector_id', 'selector_family', 'selector_training_view', 'selector_channel', 'selector_privacy_score', 'selector_raw_leakage',
    'attack_id', 'attack_family', 'attack_training_view', 'attack_channel', 'attack_privacy_score', 'attack_raw_metric_value',
    'threat_tier', 'side_information_class', 'requires_auxiliary_data', 'auxiliary_fraction',
    'distribution_mismatch', 'simulator_mismatch', 'support_labels_per_class', 'simulator_width_multiplier', 'adapter_variant', 'compatibility_kind',
]


def build_selector_attack_pairs(
    selector_summary_rows: list[dict[str, str]],
    attack_aggregate_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_core: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for s in selector_summary_rows:
        key = (s.get('track_id', ''), s.get('dataset_id', ''), s.get('model_id', ''), s.get('cut_id', ''), s.get('seed', ''), s.get('secret', ''), s.get('training_view', ''))
        by_core.setdefault(key, []).append(s)

    out: list[dict[str, Any]] = []
    for a in attack_aggregate_rows:
        key = (a.get('track_id', ''), a.get('dataset_id', ''), a.get('model_id', ''), a.get('cut_id', ''), a.get('seed', ''), a.get('secret', ''), a.get('training_view', ''))
        candidates = by_core.get(key, [])
        for s in candidates:
            compatibility = _channel_compatibility(s.get('channel', ''), a.get('channel', ''))
            if not compatibility:
                continue
            out.append({
                'track_id': a.get('track_id', ''),
                'track': a.get('track', ''),
                'dataset_id': a.get('dataset_id', ''),
                'model_id': a.get('model_id', ''),
                'cut_id': a.get('cut_id', ''),
                'seed': a.get('seed', ''),
                'secret': a.get('secret', ''),
                'selector_id': s.get('selector_id', ''),
                'selector_family': s.get('selector_family', ''),
                'selector_training_view': s.get('training_view', ''),
                'selector_channel': s.get('channel', ''),
                'selector_privacy_score': s.get('privacy_score', ''),
                'selector_raw_leakage': s.get('raw_leakage', ''),
                'attack_id': a.get('attack_id', ''),
                'attack_family': a.get('attack_family', ''),
                'attack_training_view': a.get('training_view', ''),
                'attack_channel': a.get('channel', ''),
                'attack_privacy_score': a.get('attack_privacy_score', ''),
                'attack_raw_metric_value': a.get('attack_raw_metric_value', ''),
                'threat_tier': a.get('threat_tier', ''),
                'side_information_class': a.get('side_information_class', ''),
                'requires_auxiliary_data': a.get('requires_auxiliary_data', ''),
                'auxiliary_fraction': a.get('auxiliary_fraction', ''),
                'distribution_mismatch': a.get('distribution_mismatch', ''),
                'simulator_mismatch': a.get('simulator_mismatch', ''),
                'support_labels_per_class': a.get('support_labels_per_class', ''),
                'simulator_width_multiplier': a.get('simulator_width_multiplier', ''),
                'adapter_variant': a.get('adapter_variant', ''),
                'compatibility_kind': compatibility,
            })
    out.sort(key=lambda r: (
        r['track_id'], r['dataset_id'], r['model_id'], r['secret'], r['selector_id'], r['attack_id'],
        r['selector_training_view'], r['compatibility_kind'], _parse_int(r['seed']), r['cut_id'],
    ))
    return out


_RANK_GROUP_FIELDS = [
    'track_id', 'track', 'dataset_id', 'model_id', 'seed', 'secret', 'selector_id', 'selector_family',
    'selector_training_view', 'selector_channel', 'attack_id', 'attack_family', 'attack_training_view', 'attack_channel',
    'threat_tier', 'side_information_class', 'requires_auxiliary_data', 'auxiliary_fraction',
    'distribution_mismatch', 'simulator_mismatch', 'support_labels_per_class', 'simulator_width_multiplier', 'adapter_variant', 'compatibility_kind',
]


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _pearson(x: list[float], y: list[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    denx = sum((a - mx) ** 2 for a in x) ** 0.5
    deny = sum((b - my) ** 2 for b in y) ** 0.5
    if denx == 0.0 or deny == 0.0:
        return 0.0
    return num / (denx * deny)


def _spearman(values_x: list[float], values_y: list[float]) -> float:
    return _pearson(_average_ranks(values_x), _average_ranks(values_y))


def _kendall_tau_b(values_x: list[float], values_y: list[float]) -> float:
    n = len(values_x)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = 0 if values_x[i] == values_x[j] else (1 if values_x[i] > values_x[j] else -1)
            dy = 0 if values_y[i] == values_y[j] else (1 if values_y[i] > values_y[j] else -1)
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
                continue
            if dy == 0:
                ties_y += 1
                continue
            if dx == dy:
                concordant += 1
            else:
                discordant += 1
    denom_left = concordant + discordant + ties_x
    denom_right = concordant + discordant + ties_y
    denom = (denom_left * denom_right) ** 0.5
    if denom == 0.0:
        return 0.0
    return (concordant - discordant) / denom


def compute_rank_metrics(pair_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in pair_rows:
        grouped.setdefault(_group_key(row, _RANK_GROUP_FIELDS), []).append(row)

    out: list[dict[str, Any]] = []
    for key in sorted(grouped):
        members = grouped[key]
        members = sorted(members, key=lambda r: r['cut_id'])
        selector_vals = [_parse_float(r['selector_privacy_score']) for r in members]
        attack_vals = [_parse_float(r['attack_privacy_score']) for r in members]
        cuts = [r['cut_id'] for r in members]
        out.append({
            **{field: members[0].get(field, '') for field in _RANK_GROUP_FIELDS},
            'num_cuts': len(cuts),
            'cut_ids': '|'.join(cuts),
            'spearman_rho': _fmt(_spearman(selector_vals, attack_vals)),
            'kendall_tau_b': _fmt(_kendall_tau_b(selector_vals, attack_vals)),
            'selector_privacy_min': _fmt(min(selector_vals) if selector_vals else 0.0),
            'selector_privacy_max': _fmt(max(selector_vals) if selector_vals else 0.0),
            'attack_privacy_min': _fmt(min(attack_vals) if attack_vals else 0.0),
            'attack_privacy_max': _fmt(max(attack_vals) if attack_vals else 0.0),
        })
    return out


def _top_k_cuts(rows: list[dict[str, Any]], score_field: str, k: int) -> list[str]:
    if not rows or k <= 0:
        return []
    scored_rows = [
        (_parse_float(row.get(score_field)), row.get('cut_id', ''))
        for row in rows
    ]
    scored_rows.sort(key=lambda item: (-item[0], item[1]))
    kth_index = min(k, len(scored_rows)) - 1
    kth_score = scored_rows[kth_index][0]
    score_scale = max(1.0, max(abs(score) for score, _ in scored_rows))
    tie_tol = 1e-9 * score_scale
    return [
        cut_id
        for score, cut_id in scored_rows
        if score >= kth_score - tie_tol
    ]


def compute_decision_metrics(pair_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in pair_rows:
        grouped.setdefault(_group_key(row, _RANK_GROUP_FIELDS), []).append(row)

    out: list[dict[str, Any]] = []
    for key in sorted(grouped):
        members = grouped[key]
        selector_best_cuts = sorted(_top_k_cuts(members, 'selector_privacy_score', 1))
        selector_best = selector_best_cuts[0] if selector_best_cuts else ''
        empirical_top1 = set(_top_k_cuts(members, 'attack_privacy_score', 1))
        empirical_top2 = set(_top_k_cuts(members, 'attack_privacy_score', 2))
        attack_scores_by_cut = {
            row.get('cut_id', ''): _parse_float(row.get('attack_privacy_score'))
            for row in members
        }
        attack_best = max(attack_scores_by_cut.values(), default=0.0)
        attack_worst = min(attack_scores_by_cut.values(), default=0.0)
        attack_at_selector = max(
            (attack_scores_by_cut[cut_id] for cut_id in selector_best_cuts if cut_id in attack_scores_by_cut),
            default=0.0,
        )
        selection_regret = max(0.0, attack_best - attack_at_selector)
        attack_range = max(0.0, attack_best - attack_worst)
        normalized_regret = 0.0 if attack_range <= 0.0 else selection_regret / attack_range
        out.append({
            **{field: members[0].get(field, '') for field in _RANK_GROUP_FIELDS},
            'num_cuts': len(members),
            'selector_selected_cut': selector_best,
            'selector_selected_cuts': '|'.join(selector_best_cuts),
            'num_selector_selected_cuts': len(selector_best_cuts),
            'empirical_top1_cuts': '|'.join(sorted(empirical_top1)),
            'empirical_top2_cuts': '|'.join(sorted(empirical_top2)),
            'top1_hit': 1 if set(selector_best_cuts) & empirical_top1 else 0,
            'top2_hit': 1 if set(selector_best_cuts) & empirical_top2 else 0,
            'attack_privacy_at_selected_cut': _fmt(attack_at_selector),
            'best_attack_privacy': _fmt(attack_best),
            'worst_attack_privacy': _fmt(attack_worst),
            'attack_privacy_range': _fmt(attack_range),
            'selection_regret': _fmt(selection_regret),
            'selection_regret_normalized': _fmt(normalized_regret),
            'worst_case_over_training_regret': _fmt(selection_regret) if members[0].get('selector_training_view') == 'worst_case_over_training' else '',
            'worst_case_over_training_regret_normalized': _fmt(normalized_regret) if members[0].get('selector_training_view') == 'worst_case_over_training' else '',
        })
    return out


_PARETO_FIELDS = ['track_id', 'track', 'dataset_id', 'model_id', 'seed', 'training_view']


def _pareto_front(cut_to_input: dict[str, float], cut_to_label: dict[str, float]) -> list[str]:
    cuts = sorted(set(cut_to_input) & set(cut_to_label))
    front: list[str] = []
    for cut in cuts:
        dominated = False
        for other in cuts:
            if other == cut:
                continue
            better_or_equal = cut_to_input[other] >= cut_to_input[cut] and cut_to_label[other] >= cut_to_label[cut]
            strictly_better = cut_to_input[other] > cut_to_input[cut] or cut_to_label[other] > cut_to_label[cut]
            if better_or_equal and strictly_better:
                dominated = True
                break
        if not dominated:
            front.append(cut)
    return sorted(front)


def compute_pareto_overlap(pair_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_group: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in pair_rows:
        key = (row['track_id'], row['track'], row['dataset_id'], row['model_id'], row['seed'], row['selector_training_view'])
        by_group.setdefault(key, []).append(row)

    out: list[dict[str, Any]] = []
    for key in sorted(by_group):
        members = by_group[key]
        input_selectors = sorted({r['selector_id'] for r in members if r['secret'] == 'input'})
        label_selectors = sorted({r['selector_id'] for r in members if r['secret'] == 'label'})
        input_attacks = sorted({r['attack_id'] for r in members if r['secret'] == 'input'})
        label_attacks = sorted({r['attack_id'] for r in members if r['secret'] == 'label'})
        for s_in in input_selectors:
            for s_lab in label_selectors:
                for a_in in input_attacks:
                    for a_lab in label_attacks:
                        sel_in_rows = [r for r in members if r['secret'] == 'input' and r['selector_id'] == s_in and r['attack_id'] == a_in]
                        sel_lab_rows = [r for r in members if r['secret'] == 'label' and r['selector_id'] == s_lab and r['attack_id'] == a_lab]
                        if not sel_in_rows or not sel_lab_rows:
                            continue
                        selector_input = {r['cut_id']: _parse_float(r['selector_privacy_score']) for r in sel_in_rows}
                        selector_label = {r['cut_id']: _parse_float(r['selector_privacy_score']) for r in sel_lab_rows}
                        attack_input = {r['cut_id']: _parse_float(r['attack_privacy_score']) for r in sel_in_rows}
                        attack_label = {r['cut_id']: _parse_float(r['attack_privacy_score']) for r in sel_lab_rows}
                        common_cuts = sorted(set(selector_input) & set(selector_label) & set(attack_input) & set(attack_label))
                        if not common_cuts:
                            continue
                        selector_front = _pareto_front(selector_input, selector_label)
                        attack_front = _pareto_front(attack_input, attack_label)
                        inter = sorted(set(selector_front) & set(attack_front))
                        union = sorted(set(selector_front) | set(attack_front))
                        jaccard = len(inter) / len(union) if union else 0.0
                        out.append({
                            'track_id': key[0],
                            'track': key[1],
                            'dataset_id': key[2],
                            'model_id': key[3],
                            'seed': key[4],
                            'training_view': key[5],
                            'input_selector_id': s_in,
                            'label_selector_id': s_lab,
                            'input_attack_id': a_in,
                            'label_attack_id': a_lab,
                            'num_common_cuts': len(common_cuts),
                            'common_cut_ids': '|'.join(common_cuts),
                            'selector_pareto_front': '|'.join(selector_front),
                            'attack_pareto_front': '|'.join(attack_front),
                            'pareto_intersection': '|'.join(inter),
                            'pareto_union': '|'.join(union),
                            'pareto_front_exact_match': 1 if selector_front == attack_front else 0,
                            'pareto_front_overlap_jaccard': _fmt(jaccard),
                        })
    return out


def evaluate_selector_usefulness(
    *,
    manifest_path: str | Path,
    selector_root: str | Path,
    attack_root: str | Path,
    metric_root: str | Path,
    output_root: str | Path,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(manifest_path)
    selector_summary_rows = _read_csv(Path(selector_root) / 'selector_scores_summary.csv')
    attack_checkpoint_rows = _read_csv(Path(attack_root) / 'attack_scores_checkpoint.csv')
    metric_index_rows = _read_csv(Path(metric_root) / 'threat_metric_selector_attack_index.csv')
    total_units = 5
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_started',
            'stage': 'evaluation',
            'total_units': total_units,
            'detail': (
                f'loaded {len(selector_summary_rows)} selectors, '
                f'{len(attack_checkpoint_rows)} attacks, '
                f'{len(metric_index_rows)} metric index rows'
            ),
        })

    attack_aggregate_rows = aggregate_attack_rows(attack_checkpoint_rows)
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_progress',
            'stage': 'evaluation',
            'completed_units': 1,
            'total_units': total_units,
            'detail': f'aggregated {len(attack_aggregate_rows)} attack rows',
        })
    pair_rows = build_selector_attack_pairs(selector_summary_rows, attack_aggregate_rows)
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_progress',
            'stage': 'evaluation',
            'completed_units': 2,
            'total_units': total_units,
            'detail': f'paired {len(pair_rows)} selector/attack rows',
        })
    rank_rows = compute_rank_metrics(pair_rows)
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_progress',
            'stage': 'evaluation',
            'completed_units': 3,
            'total_units': total_units,
            'detail': f'computed {len(rank_rows)} rank-metric rows',
        })
    decision_rows = compute_decision_metrics(pair_rows)
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_progress',
            'stage': 'evaluation',
            'completed_units': 4,
            'total_units': total_units,
            'detail': f'computed {len(decision_rows)} decision-metric rows',
        })
    pareto_rows = compute_pareto_overlap(pair_rows)
    if progress_callback is not None:
        progress_callback({
            'event': 'stage_progress',
            'stage': 'evaluation',
            'completed_units': 5,
            'total_units': total_units,
            'detail': f'computed {len(pareto_rows)} pareto-overlap rows',
        })

    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    aggregate_path = output_root / 'attack_scores_aggregated.csv'
    pair_path = output_root / 'selector_attack_pairs.csv'
    rank_path = output_root / 'evaluation_rank_metrics.csv'
    decision_path = output_root / 'evaluation_decision_metrics.csv'
    pareto_path = output_root / 'evaluation_pareto_overlap.csv'
    metadata_path = output_root / 'evaluation_run_metadata.json'

    _write_csv(aggregate_path, attack_aggregate_rows)
    _write_csv(pair_path, pair_rows)
    _write_csv(rank_path, rank_rows)
    _write_csv(decision_path, decision_rows)
    _write_csv(pareto_path, pareto_rows)

    metadata = {
        'manifest_version': manifest.version,
        'selector_summary_rows': len(selector_summary_rows),
        'attack_checkpoint_rows': len(attack_checkpoint_rows),
        'metric_index_rows': len(metric_index_rows),
        'attack_aggregate_rows': len(attack_aggregate_rows),
        'selector_attack_pair_rows': len(pair_rows),
        'rank_metric_rows': len(rank_rows),
        'decision_metric_rows': len(decision_rows),
        'pareto_overlap_rows': len(pareto_rows),
        'compatibility_kinds_present': sorted({r['compatibility_kind'] for r in pair_rows}),
        'training_views_present': sorted({r['selector_training_view'] for r in pair_rows}),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return {
        'attack_aggregate_csv': str(aggregate_path),
        'selector_attack_pairs_csv': str(pair_path),
        'rank_metrics_csv': str(rank_path),
        'decision_metrics_csv': str(decision_path),
        'pareto_overlap_csv': str(pareto_path),
        'metadata_json': str(metadata_path),
        'pair_rows': len(pair_rows),
        'rank_rows': len(rank_rows),
        'decision_rows': len(decision_rows),
        'pareto_rows': len(pareto_rows),
    }
