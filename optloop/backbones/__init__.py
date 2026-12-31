"""Backbone adapters for OptLoop profiling and scheduled inference."""

from .looped_dit import (
    measure_looped_dit_latencies,
    profile_looped_dit,
    sample_looped_dit,
)
from .sdxsv3 import (
    measure_sdxsv3_latencies,
    profile_sdxsv3,
    sample_sdxsv3,
)
from .surjo import (
    measure_surjo_latencies,
    profile_surjo,
    sample_surjo,
)

__all__ = [
    "measure_looped_dit_latencies",
    "measure_sdxsv3_latencies",
    "measure_surjo_latencies",
    "profile_looped_dit",
    "profile_sdxsv3",
    "profile_surjo",
    "sample_looped_dit",
    "sample_sdxsv3",
    "sample_surjo",
]
