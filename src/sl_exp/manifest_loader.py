from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .enums import AttackFamily, Channel, SecretType, SelectorFamily, ThreatTier, Track
from .schemas import AttackSpec, DatasetSpec, ExperimentManifest, ModelSpec, SelectorSpec, TrackSpec


def _ensure_unique(values: list[str], label: str) -> None:
    duplicates = sorted({x for x in values if values.count(x) > 1})
    if duplicates:
        raise ValueError(f"Duplicate {label} entries: {duplicates}")


def _load_selector_spec(item: dict[str, Any], warnings: list[str]) -> SelectorSpec:
    raw_family = str(item["family"])
    deprecated_alias_of = str(item.get("deprecated_alias_of", ""))
    family = SelectorFamily(raw_family)
    if family is SelectorFamily.LABEL_SCATTER:
        family = SelectorFamily.LABEL_WHITENED_TRACE
        deprecated_alias_of = "label_scatter"
        warnings.append(
            f"Selector {item['selector_id']} uses deprecated family 'label_scatter'; "
            "mapped internally to 'label_whitened_trace'."
        )
    return SelectorSpec(
        selector_id=item["selector_id"],
        family=family,
        secret=SecretType(item["secret"]),
        channel=Channel(item["channel"]),
        training_view=item["training_view"],
        rank_cap=int(item.get("rank_cap", 256)),
        shrinkage_alpha=float(item.get("shrinkage_alpha", 0.10)),
        covariance_reg=float(item.get("covariance_reg", 1e-5)),
        min_class_count=int(item.get("min_class_count", 2)),
        pairwise_weighting=str(item.get("pairwise_weighting", "prior_product")),
        reduction_mode=str(item.get("reduction_mode", "svd")),
        deprecated_alias_of=deprecated_alias_of,
        notes=item.get("notes", ""),
    )


def load_manifest(path: str | Path) -> ExperimentManifest:
    path = Path(path)
    raw: dict[str, Any] = yaml.safe_load(path.read_text())
    warnings: list[str] = []
    manifest = ExperimentManifest(
        project_name=raw["project_name"],
        version=str(raw["version"]),
        datasets=[DatasetSpec(**item) for item in raw.get("datasets", [])],
        models=[ModelSpec(**item) for item in raw.get("models", [])],
        selectors=[_load_selector_spec(item, warnings) for item in raw.get("selectors", [])],
        attacks=[
            AttackSpec(
                attack_id=item["attack_id"],
                family=AttackFamily(item["family"]),
                secret=SecretType(item["secret"]),
                channels=[Channel(x) for x in item["channels"]],
                threat_tier=ThreatTier(item["threat_tier"]),
                requires_auxiliary_data=bool(item["requires_auxiliary_data"]),
                auxiliary_fraction=(None if item.get("auxiliary_fraction") is None else float(item.get("auxiliary_fraction"))),
                distribution_mismatch=str(item.get("distribution_mismatch", "none")),
                simulator_mismatch=str(item.get("simulator_mismatch", "none")),
                support_labels_per_class=(None if item.get("support_labels_per_class") is None else int(item.get("support_labels_per_class"))),
                simulator_width_multiplier=float(item.get("simulator_width_multiplier", 1.0)),
                adapter_variant=str(item.get("adapter_variant", "")),
                notes=item.get("notes", ""),
            )
            for item in raw.get("attacks", [])
        ],
        tracks=[
            TrackSpec(
                track_id=item["track_id"],
                track=Track(item["track"]),
                datasets=list(item["datasets"]),
                models=list(item["models"]),
                selectors=list(item["selectors"]),
                attacks=list(item["attacks"]),
                checkpoints=list(item["checkpoints"]),
                seeds=list(item["seeds"]),
                notes=item.get("notes", ""),
            )
            for item in raw.get("tracks", [])
        ],
        raw={**raw, "_manifest_warnings": warnings},
    )
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: ExperimentManifest) -> None:
    _ensure_unique([x.dataset_id for x in manifest.datasets], "dataset_id")
    _ensure_unique([x.model_id for x in manifest.models], "model_id")
    _ensure_unique([x.selector_id for x in manifest.selectors], "selector_id")
    _ensure_unique([x.attack_id for x in manifest.attacks], "attack_id")
    _ensure_unique([x.track_id for x in manifest.tracks], "track_id")

    dataset_ids = manifest.dataset_ids()
    model_ids = manifest.model_ids()
    selector_ids = manifest.selector_ids()
    attack_ids = manifest.attack_ids()

    if not dataset_ids:
        raise ValueError("Manifest must declare at least one dataset.")
    if not model_ids:
        raise ValueError("Manifest must declare at least one model.")
    if not selector_ids:
        raise ValueError("Manifest must declare at least one selector.")
    if not attack_ids:
        raise ValueError("Manifest must declare at least one attack.")

    for model in manifest.models:
        if len(model.cut_ids) < 4 and model.family in {"resnet", "plainnet"}:
            raise ValueError(
                f"Model {model.model_id} should expose at least 4 cuts for the revised study."
            )

    for selector in manifest.selectors:
        if selector.secret is SecretType.LABEL:
            if selector.pairwise_weighting != "prior_product":
                raise ValueError(
                    f"Label selector {selector.selector_id} only supports pairwise_weighting='prior_product'."
                )
            if selector.reduction_mode != "svd":
                raise ValueError(
                    f"Label selector {selector.selector_id} only supports reduction_mode='svd'."
                )
            if selector.rank_cap <= 0:
                raise ValueError(f"Label selector {selector.selector_id} must have positive rank_cap.")
            if not (0.0 <= selector.shrinkage_alpha <= 1.0):
                raise ValueError(
                    f"Label selector {selector.selector_id} must have shrinkage_alpha in [0, 1]."
                )
            if selector.covariance_reg < 0.0:
                raise ValueError(
                    f"Label selector {selector.selector_id} must have non-negative covariance_reg."
                )
            if selector.min_class_count < 1:
                raise ValueError(
                    f"Label selector {selector.selector_id} must have min_class_count >= 1."
                )

    for attack in manifest.attacks:
        if attack.requires_auxiliary_data:
            if attack.auxiliary_fraction is None or not (0.0 < attack.auxiliary_fraction <= 1.0):
                raise ValueError(f"Auxiliary-data attack {attack.attack_id} must declare auxiliary_fraction in (0, 1].")
            if attack.distribution_mismatch == "none":
                raise ValueError(f"Auxiliary-data attack {attack.attack_id} must declare a distribution_mismatch contract.")
            if attack.simulator_mismatch == "none":
                raise ValueError(f"Auxiliary-data attack {attack.attack_id} must declare a simulator_mismatch contract.")
        else:
            if attack.auxiliary_fraction not in {None, 0.0}:
                raise ValueError(f"Transcript-only attack {attack.attack_id} cannot declare positive auxiliary_fraction.")
        if attack.family is AttackFamily.GRAMSSAT and attack.support_labels_per_class is None:
            raise ValueError("GRAMSSAT adapter requires support_labels_per_class.")

    for track in manifest.tracks:
        missing = {
            "datasets": sorted(set(track.datasets) - dataset_ids),
            "models": sorted(set(track.models) - model_ids),
            "selectors": sorted(set(track.selectors) - selector_ids),
            "attacks": sorted(set(track.attacks) - attack_ids),
        }
        missing = {k: v for k, v in missing.items() if v}
        if missing:
            raise ValueError(f"Track {track.track_id} references unknown ids: {missing}")
        if not track.checkpoints:
            raise ValueError(f"Track {track.track_id} must declare checkpoints.")
        if not track.seeds:
            raise ValueError(f"Track {track.track_id} must declare seeds.")

        if track.track is Track.PLAIN_SL:
            for attack_id in track.attacks:
                attack = manifest.get_attack(attack_id)
                if attack.threat_tier in {
                    ThreatTier.TIER2_AUXILIARY_DATA,
                    ThreatTier.TIER3_STRONG_AUXILIARY,
                }:
                    raise ValueError(
                        f"Plain-SL track {track.track_id} cannot include auxiliary-data attack {attack_id}."
                    )

        if track.track is Track.AUXILIARY_ATTACKS:
            for attack_id in track.attacks:
                attack = manifest.get_attack(attack_id)
                if attack.threat_tier in {
                    ThreatTier.TIER0_TRANSCRIPT_ONLY,
                    ThreatTier.TIER1_MINIMAL_SIDE_INFO,
                }:
                    raise ValueError(
                        f"Auxiliary-attack track {track.track_id} must use strong attacker families, got {attack_id}."
                    )


def emit_atomic_run_plan(manifest: ExperimentManifest) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for track in manifest.tracks:
        for dataset_id in track.datasets:
            for model_id in track.models:
                model = manifest.get_model(model_id)
                for cut_id in model.cut_ids:
                    for selector_id in track.selectors:
                        for attack_id in track.attacks:
                            for checkpoint in track.checkpoints:
                                for seed in track.seeds:
                                    rows.append(
                                        {
                                            "track_id": track.track_id,
                                            "track": track.track.value,
                                            "dataset_id": dataset_id,
                                            "model_id": model_id,
                                            "cut_id": cut_id,
                                            "selector_id": selector_id,
                                            "attack_id": attack_id,
                                            "checkpoint": checkpoint,
                                            "seed": seed,
                                        }
                                    )
    return rows
