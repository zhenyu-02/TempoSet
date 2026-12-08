"""TempoSet: Compact Observed-Only Temporal-Set Networks with Pairwise Log-Ratio Attention."""

from temposet.features import FeatureBuilder, STAT_NAMES
from temposet.model import (
    DropPath,
    MaskedTemporalBlock,
    PairwiseRelationLayer,
    PairwiseSetEncoderBlock,
    TempoSet,
    TempoSetJEPA,
    observed_softmax,
)
from temposet.losses import (
    blackout,
    jepa_loss,
    objective,
    sample_blackout_channels,
    top_pairwise_pr_loss,
    update_ema,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "FeatureBuilder",
    "STAT_NAMES",
    "DropPath",
    "MaskedTemporalBlock",
    "PairwiseRelationLayer",
    "PairwiseSetEncoderBlock",
    "TempoSet",
    "TempoSetJEPA",
    "observed_softmax",
    "sample_blackout_channels",
    "blackout",
    "update_ema",
    "top_pairwise_pr_loss",
    "jepa_loss",
    "objective",
]
