from __future__ import annotations

from enum import Enum


class SecretType(str, Enum):
    INPUT = "input"
    LABEL = "label"


class Channel(str, Enum):
    Z = "z"
    G = "g"
    ZG = "zg"


class ThreatTier(str, Enum):
    TIER0_TRANSCRIPT_ONLY = "tier0_transcript_only"
    TIER1_MINIMAL_SIDE_INFO = "tier1_minimal_side_info"
    TIER2_AUXILIARY_DATA = "tier2_auxiliary_data"
    TIER3_STRONG_AUXILIARY = "tier3_strong_auxiliary"


class Track(str, Enum):
    PLAIN_SL = "plain_sl"
    AUXILIARY_ATTACKS = "auxiliary_attacks"


class SelectorFamily(str, Enum):
    FWD_FISHER_TRACE = "fwd_fisher_trace"
    TRANSCRIPT_FISHER_TRACE = "transcript_fisher_trace"
    TRANSCRIPT_FISHER_LOGDET = "transcript_fisher_logdet"
    LABEL_WHITENED_TRACE = "label_whitened_trace"
    LABEL_WHITENED_LOGDET = "label_whitened_logdet"
    LABEL_PAIRWISE_AVG = "label_pairwise_avg"
    LABEL_HARDEST_PAIR = "label_hardest_pair"
    LABEL_SCATTER = "label_scatter"


class AttackFamily(str, Enum):
    LINEAR_RECON = "linear_recon"
    MLP_RECON = "mlp_recon"
    LINEAR_LABEL = "linear_label"
    MLP_LABEL = "mlp_label"
    SIMILARITY_LABEL = "similarity_label"
    FORA = "fora"
    SDAR = "sdar"
    GRAMSSAT = "gramssat"
