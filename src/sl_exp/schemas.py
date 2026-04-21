from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .enums import AttackFamily, Channel, SecretType, SelectorFamily, ThreatTier, Track


@dataclass(slots=True)
class DatasetSpec:
    dataset_id: str
    family: str
    task_type: str
    num_classes: int
    primary_split: str
    notes: str = ""


@dataclass(slots=True)
class ModelSpec:
    model_id: str
    family: str
    cut_ids: list[str]
    notes: str = ""


@dataclass(slots=True)
class SelectorSpec:
    selector_id: str
    family: SelectorFamily
    secret: SecretType
    channel: Channel
    training_view: str
    rank_cap: int = 256
    shrinkage_alpha: float = 0.10
    covariance_reg: float = 1e-5
    min_class_count: int = 2
    pairwise_weighting: str = "prior_product"
    reduction_mode: str = "svd"
    deprecated_alias_of: str = ""
    notes: str = ""


@dataclass(slots=True)
class AttackSpec:
    attack_id: str
    family: AttackFamily
    secret: SecretType
    channels: list[Channel]
    threat_tier: ThreatTier
    requires_auxiliary_data: bool
    auxiliary_fraction: float | None = None
    distribution_mismatch: str = "none"
    simulator_mismatch: str = "none"
    support_labels_per_class: int | None = None
    simulator_width_multiplier: float = 1.0
    adapter_variant: str = ""
    notes: str = ""


@dataclass(slots=True)
class TrackSpec:
    track_id: str
    track: Track
    datasets: list[str]
    models: list[str]
    selectors: list[str]
    attacks: list[str]
    checkpoints: list[int]
    seeds: list[int]
    notes: str = ""


@dataclass(slots=True)
class ExperimentManifest:
    project_name: str
    version: str
    datasets: list[DatasetSpec] = field(default_factory=list)
    models: list[ModelSpec] = field(default_factory=list)
    selectors: list[SelectorSpec] = field(default_factory=list)
    attacks: list[AttackSpec] = field(default_factory=list)
    tracks: list[TrackSpec] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def dataset_ids(self) -> set[str]:
        return {x.dataset_id for x in self.datasets}

    def model_ids(self) -> set[str]:
        return {x.model_id for x in self.models}

    def selector_ids(self) -> set[str]:
        return {x.selector_id for x in self.selectors}

    def attack_ids(self) -> set[str]:
        return {x.attack_id for x in self.attacks}

    def get_model(self, model_id: str) -> ModelSpec:
        return next(x for x in self.models if x.model_id == model_id)

    def get_selector(self, selector_id: str) -> SelectorSpec:
        return next(x for x in self.selectors if x.selector_id == selector_id)

    def get_track(self, track_id: str) -> TrackSpec:
        return next(x for x in self.tracks if x.track_id == track_id)

    def get_attack(self, attack_id: str) -> AttackSpec:
        return next(x for x in self.attacks if x.attack_id == attack_id)
