from __future__ import annotations

from .enums import AttackFamily, SelectorFamily

DATASET_REGISTRY = {
    "cifar10": "Primary anchor dataset across selector, passive attack, and label attack tracks.",
    "cifar100": "Harder multiclass image dataset for scaling the selector story.",
    "tiny_imagenet": "Harder image benchmark for strong passive attacks.",
    "breast_cancer": "Binary appendix dataset for label-AUC-style analysis.",
}

MODEL_REGISTRY = {
    "resnet20_split": "Main image backbone with 4-7 cuts.",
    "plainnet20_split": "Alternative image backbone for architecture diversity.",
    "mlp6_split": "Appendix-only tabular backbone with six cut points.",
}

SELECTOR_REGISTRY = {
    SelectorFamily.FWD_FISHER_TRACE.value: "Forward-only Fisher trace selector.",
    SelectorFamily.TRANSCRIPT_FISHER_TRACE.value: "Transcript-aware Fisher trace selector.",
    SelectorFamily.TRANSCRIPT_FISHER_LOGDET.value: "Spectrum-aware transcript selector.",
    SelectorFamily.LABEL_SCATTER.value: "Label-oriented discriminability proxy.",
}

ATTACK_REGISTRY = {
    AttackFamily.LINEAR_RECON.value: "Transcript-only linear reconstruction probe.",
    AttackFamily.MLP_RECON.value: "Transcript-only nonlinear reconstruction probe.",
    AttackFamily.LINEAR_LABEL.value: "Transcript-only linear label probe.",
    AttackFamily.MLP_LABEL.value: "Transcript-only nonlinear label probe.",
    AttackFamily.SIMILARITY_LABEL.value: "Strong plain-SL label attack.",
    AttackFamily.FORA.value: "Passive reconstruction attack with auxiliary public data.",
    AttackFamily.SDAR.value: "Strong passive feature inference attack with auxiliary data.",
    AttackFamily.GRAMSSAT.value: "Label inference attack with surrogate model and auxiliary labels.",
}
