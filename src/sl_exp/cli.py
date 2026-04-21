from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from .attacks import compute_and_write_attack_tables
from .core_image_study import (
    emit_core_image_plan,
    parse_csv_ints,
    parse_csv_list,
    run_core_image_postprocess,
    run_core_image_study,
    summarize_core_image_outputs,
)
from .stress_sweep import emit_stress_sweep_plan, parse_csv_floats, run_stress_sweep, summarize_stress_sweep_outputs
from .evaluation import evaluate_selector_usefulness
from .manifest_loader import emit_atomic_run_plan, load_manifest
from .metric_layer import build_metric_layer
from .selectors import compute_and_write_selector_tables
from .training import PlainSLTrainer


def _parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(',') if x.strip()]


def _apply_label_attack_settings(args: argparse.Namespace) -> None:
    settings = {
        'SL_LABEL_ATTACK_TRAIN_SAMPLES': getattr(args, 'label_attack_train_samples', None),
        'SL_LABEL_ATTACK_TEST_SAMPLES': getattr(args, 'label_attack_test_samples', None),
        'SL_LABEL_ATTACK_PRIMARY_METRIC': getattr(args, 'label_attack_primary_metric', None),
        'SL_LABEL_ATTACK_USE_LABEL_COMPANION': getattr(args, 'label_attack_use_label_companion', None),
    }
    for env_name, value in settings.items():
        if value in {None, ''}:
            continue
        os.environ[env_name] = str(value)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Threat-model indexed split-learning experiment scaffold CLI.')
    subparsers = parser.add_subparsers(dest='command', required=True)

    validate_parser = subparsers.add_parser('validate-manifest')
    validate_parser.add_argument('manifest', type=Path)

    emit_parser = subparsers.add_parser('emit-run-plan')
    emit_parser.add_argument('manifest', type=Path)
    emit_parser.add_argument('--output', type=Path, required=True)

    train_parser = subparsers.add_parser('train-and-dump')
    train_parser.add_argument('manifest', type=Path)
    train_parser.add_argument('--dataset-id', required=True)
    train_parser.add_argument('--model-id', required=True)
    train_parser.add_argument('--seed', type=int, default=0)
    train_parser.add_argument('--epochs', type=int, required=True)
    train_parser.add_argument('--checkpoints', required=True)
    train_parser.add_argument('--batch-size', type=int, default=8)
    train_parser.add_argument('--extract-samples', type=int, default=8)
    train_parser.add_argument('--label-extract-samples', type=int, default=None)
    train_parser.add_argument('--label-pool-fraction', type=float, default=None)
    train_parser.add_argument('--output-root', type=Path, required=True)
    train_parser.add_argument('--device', default='cpu')

    selector_parser = subparsers.add_parser('compute-selectors')
    selector_parser.add_argument('manifest', type=Path)
    selector_parser.add_argument('--transcript-root', type=Path, required=True)
    selector_parser.add_argument('--output-root', type=Path, required=True)
    selector_parser.add_argument('--dataset-id', default=None)
    selector_parser.add_argument('--model-id', default=None)
    selector_parser.add_argument('--seed', type=int, default=None)


    core_plan_parser = subparsers.add_parser('emit-core-image-plan')
    core_plan_parser.add_argument('manifest', type=Path)
    core_plan_parser.add_argument('--output', type=Path, required=True)
    core_plan_parser.add_argument('--dataset-ids', default=None)
    core_plan_parser.add_argument('--model-ids', default=None)
    core_plan_parser.add_argument('--seeds', default=None)

    core_run_parser = subparsers.add_parser('run-core-image-study')
    core_run_parser.add_argument('manifest', type=Path)
    core_run_parser.add_argument('--output-root', type=Path, required=True)
    core_run_parser.add_argument('--dataset-ids', default=None)
    core_run_parser.add_argument('--model-ids', default=None)
    core_run_parser.add_argument('--seeds', default=None)
    core_run_parser.add_argument('--epochs', type=int, default=None)
    core_run_parser.add_argument('--checkpoints', default=None)
    core_run_parser.add_argument('--batch-size', type=int, default=8)
    core_run_parser.add_argument('--extract-samples', type=int, default=8)
    core_run_parser.add_argument('--label-extract-samples', type=int, default=None)
    core_run_parser.add_argument('--label-pool-fraction', type=float, default=None)
    core_run_parser.add_argument('--label-attack-train-samples', type=int, default=None)
    core_run_parser.add_argument('--label-attack-test-samples', type=int, default=None)
    core_run_parser.add_argument('--label-attack-primary-metric', default=None)
    core_run_parser.add_argument('--label-attack-use-label-companion', default=None)
    core_run_parser.add_argument('--device', default='cpu')

    core_summary_parser = subparsers.add_parser('summarize-core-image-study')
    core_summary_parser.add_argument('--output-root', type=Path, required=True)

    core_post_parser = subparsers.add_parser('run-core-image-postprocess')
    core_post_parser.add_argument('manifest', type=Path)
    core_post_parser.add_argument('--output-root', type=Path, required=True)
    core_post_parser.add_argument('--transcript-root', type=Path, default=None)
    core_post_parser.add_argument('--skip-selectors', action='store_true')
    core_post_parser.add_argument('--skip-attacks', action='store_true')
    core_post_parser.add_argument('--label-attack-train-samples', type=int, default=None)
    core_post_parser.add_argument('--label-attack-test-samples', type=int, default=None)
    core_post_parser.add_argument('--label-attack-primary-metric', default=None)
    core_post_parser.add_argument('--label-attack-use-label-companion', default=None)

    stress_plan_parser = subparsers.add_parser('emit-stress-sweep-plan')
    stress_plan_parser.add_argument('manifest', type=Path)
    stress_plan_parser.add_argument('--output', type=Path, required=True)
    stress_plan_parser.add_argument('--dataset-ids', default=None)
    stress_plan_parser.add_argument('--model-ids', default=None)
    stress_plan_parser.add_argument('--seeds', default=None)
    stress_plan_parser.add_argument('--checkpoints', default=None)
    stress_plan_parser.add_argument('--auxiliary-fractions', default=None)
    stress_plan_parser.add_argument('--distribution-mismatches', default=None)
    stress_plan_parser.add_argument('--simulator-mismatches', default=None)
    stress_plan_parser.add_argument('--support-labels-per-class', default=None)
    stress_plan_parser.add_argument('--simulator-width-multipliers', default=None)

    stress_run_parser = subparsers.add_parser('run-stress-sweep')
    stress_run_parser.add_argument('manifest', type=Path)
    stress_run_parser.add_argument('--output-root', type=Path, required=True)
    stress_run_parser.add_argument('--dataset-ids', default=None)
    stress_run_parser.add_argument('--model-ids', default=None)
    stress_run_parser.add_argument('--seeds', default=None)
    stress_run_parser.add_argument('--epochs', type=int, default=None)
    stress_run_parser.add_argument('--checkpoints', default=None)
    stress_run_parser.add_argument('--batch-size', type=int, default=8)
    stress_run_parser.add_argument('--extract-samples', type=int, default=8)
    stress_run_parser.add_argument('--label-extract-samples', type=int, default=None)
    stress_run_parser.add_argument('--label-pool-fraction', type=float, default=None)
    stress_run_parser.add_argument('--label-attack-train-samples', type=int, default=None)
    stress_run_parser.add_argument('--label-attack-test-samples', type=int, default=None)
    stress_run_parser.add_argument('--label-attack-primary-metric', default=None)
    stress_run_parser.add_argument('--label-attack-use-label-companion', default=None)
    stress_run_parser.add_argument('--device', default='cpu')
    stress_run_parser.add_argument('--auxiliary-fractions', default=None)
    stress_run_parser.add_argument('--distribution-mismatches', default=None)
    stress_run_parser.add_argument('--simulator-mismatches', default=None)
    stress_run_parser.add_argument('--support-labels-per-class', default=None)
    stress_run_parser.add_argument('--simulator-width-multipliers', default=None)

    stress_summary_parser = subparsers.add_parser('summarize-stress-sweep')
    stress_summary_parser.add_argument('--output-root', type=Path, required=True)

    metric_parser = subparsers.add_parser('build-metric-layer')
    metric_parser.add_argument('manifest', type=Path)
    metric_parser.add_argument('--selector-root', type=Path, required=True)
    metric_parser.add_argument('--attack-root', type=Path, required=True)
    metric_parser.add_argument('--output-root', type=Path, required=True)

    evaluation_parser = subparsers.add_parser('evaluate-selectors')
    evaluation_parser.add_argument('manifest', type=Path)
    evaluation_parser.add_argument('--selector-root', type=Path, required=True)
    evaluation_parser.add_argument('--attack-root', type=Path, required=True)
    evaluation_parser.add_argument('--metric-root', type=Path, required=True)
    evaluation_parser.add_argument('--output-root', type=Path, required=True)

    attack_parser = subparsers.add_parser('run-attacks')
    attack_parser.add_argument('manifest', type=Path)
    attack_parser.add_argument('--transcript-root', type=Path, required=True)
    attack_parser.add_argument('--output-root', type=Path, required=True)
    attack_parser.add_argument('--dataset-id', default=None)
    attack_parser.add_argument('--model-id', default=None)
    attack_parser.add_argument('--seed', type=int, default=None)
    attack_parser.add_argument('--attack-id', default=None)
    attack_parser.add_argument('--track-id', default=None)
    attack_parser.add_argument('--label-attack-train-samples', type=int, default=None)
    attack_parser.add_argument('--label-attack-test-samples', type=int, default=None)
    attack_parser.add_argument('--label-attack-primary-metric', default=None)
    attack_parser.add_argument('--label-attack-use-label-companion', default=None)
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == 'validate-manifest':
        manifest = load_manifest(args.manifest)
        print(json.dumps({'project_name': manifest.project_name, 'version': manifest.version, 'datasets': len(manifest.datasets), 'models': len(manifest.models), 'selectors': len(manifest.selectors), 'attacks': len(manifest.attacks), 'tracks': len(manifest.tracks)}, indent=2))
        return
    if args.command == 'emit-run-plan':
        manifest = load_manifest(args.manifest)
        rows = emit_atomic_run_plan(manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['track_id', 'track', 'dataset_id', 'model_id', 'cut_id', 'selector_id', 'attack_id', 'checkpoint', 'seed'])
            writer.writeheader()
            writer.writerows(rows)
        print(f'Wrote {len(rows)} rows to {args.output}')
        return
    if args.command == 'train-and-dump':
        manifest = load_manifest(args.manifest)
        trainer = PlainSLTrainer(
            manifest=manifest,
            dataset_id=args.dataset_id,
            model_id=args.model_id,
            seed=args.seed,
            device=args.device,
            label_pool_fraction=args.label_pool_fraction,
        )
        summary = trainer.train_and_dump(
            epochs=args.epochs,
            checkpoints=_parse_int_list(args.checkpoints),
            batch_size=args.batch_size,
            output_root=args.output_root,
            extract_samples=args.extract_samples,
            label_extract_samples=args.label_extract_samples,
            label_pool_fraction=args.label_pool_fraction,
        )
        print(json.dumps(summary, indent=2))
        return
    if args.command == 'compute-selectors':
        manifest = load_manifest(args.manifest)
        summary = compute_and_write_selector_tables(
            manifest=manifest,
            transcript_root=args.transcript_root,
            output_root=args.output_root,
            dataset_id=args.dataset_id,
            model_id=args.model_id,
            seed=args.seed,
        )
        print(json.dumps(summary, indent=2))
        return
    if args.command == 'emit-core-image-plan':
        summary = emit_core_image_plan(
            manifest_path=args.manifest,
            output_path=args.output,
            dataset_ids=parse_csv_list(args.dataset_ids),
            model_ids=parse_csv_list(args.model_ids),
            seeds=parse_csv_ints(args.seeds),
        )
        print(json.dumps(summary, indent=2))
        return
    if args.command == 'run-core-image-study':
        _apply_label_attack_settings(args)
        summary = run_core_image_study(
            manifest_path=args.manifest,
            output_root=args.output_root,
            dataset_ids=parse_csv_list(args.dataset_ids),
            model_ids=parse_csv_list(args.model_ids),
            seeds=parse_csv_ints(args.seeds),
            epochs=args.epochs,
            checkpoints=_parse_int_list(args.checkpoints) if args.checkpoints else None,
            batch_size=args.batch_size,
            extract_samples=args.extract_samples,
            label_extract_samples=args.label_extract_samples,
            label_pool_fraction=args.label_pool_fraction,
            device=args.device,
        )
        print(json.dumps(summary, indent=2))
        return
    if args.command == 'summarize-core-image-study':
        summary = summarize_core_image_outputs(output_root=args.output_root)
        print(json.dumps(summary, indent=2))
        return
    if args.command == 'run-core-image-postprocess':
        _apply_label_attack_settings(args)
        summary = run_core_image_postprocess(
            manifest_path=args.manifest,
            output_root=args.output_root,
            transcript_root=args.transcript_root,
            skip_selectors=args.skip_selectors,
            skip_attacks=args.skip_attacks,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.command == 'emit-stress-sweep-plan':
        summary = emit_stress_sweep_plan(
            manifest_path=args.manifest,
            output_path=args.output,
            dataset_ids=parse_csv_list(args.dataset_ids),
            model_ids=parse_csv_list(args.model_ids),
            seeds=parse_csv_ints(args.seeds),
            checkpoints=_parse_int_list(args.checkpoints) if args.checkpoints else None,
            auxiliary_fractions=parse_csv_floats(args.auxiliary_fractions),
            distribution_mismatches=parse_csv_list(args.distribution_mismatches),
            simulator_mismatches=parse_csv_list(args.simulator_mismatches),
            support_labels_per_class=parse_csv_ints(args.support_labels_per_class),
            simulator_width_multipliers=parse_csv_floats(args.simulator_width_multipliers),
        )
        print(json.dumps(summary, indent=2))
        return
    if args.command == 'run-stress-sweep':
        _apply_label_attack_settings(args)
        summary = run_stress_sweep(
            manifest_path=args.manifest,
            output_root=args.output_root,
            dataset_ids=parse_csv_list(args.dataset_ids),
            model_ids=parse_csv_list(args.model_ids),
            seeds=parse_csv_ints(args.seeds),
            epochs=args.epochs,
            checkpoints=_parse_int_list(args.checkpoints) if args.checkpoints else None,
            batch_size=args.batch_size,
            extract_samples=args.extract_samples,
            label_extract_samples=args.label_extract_samples,
            label_pool_fraction=args.label_pool_fraction,
            device=args.device,
            auxiliary_fractions=parse_csv_floats(args.auxiliary_fractions),
            distribution_mismatches=parse_csv_list(args.distribution_mismatches),
            simulator_mismatches=parse_csv_list(args.simulator_mismatches),
            support_labels_per_class=parse_csv_ints(args.support_labels_per_class),
            simulator_width_multipliers=parse_csv_floats(args.simulator_width_multipliers),
        )
        print(json.dumps(summary, indent=2))
        return
    if args.command == 'summarize-stress-sweep':
        summary = summarize_stress_sweep_outputs(output_root=args.output_root)
        print(json.dumps(summary, indent=2))
        return

    if args.command == 'build-metric-layer':
        summary = build_metric_layer(
            manifest_path=args.manifest,
            selector_root=args.selector_root,
            attack_root=args.attack_root,
            output_root=args.output_root,
        )
        print(json.dumps(summary, indent=2))
        return
    if args.command == 'evaluate-selectors':
        summary = evaluate_selector_usefulness(
            manifest_path=args.manifest,
            selector_root=args.selector_root,
            attack_root=args.attack_root,
            metric_root=args.metric_root,
            output_root=args.output_root,
        )
        print(json.dumps(summary, indent=2))
        return
    if args.command == 'run-attacks':
        _apply_label_attack_settings(args)
        manifest = load_manifest(args.manifest)
        summary = compute_and_write_attack_tables(
            manifest=manifest,
            transcript_root=args.transcript_root,
            output_root=args.output_root,
            dataset_id=args.dataset_id,
            model_id=args.model_id,
            seed=args.seed,
            attack_id=args.attack_id,
            track_id=args.track_id,
        )
        print(json.dumps(summary, indent=2))
        return
    parser.error(f'Unknown command {args.command}')


if __name__ == '__main__':
    main()
