"""Inference config retaining the exact Pi0 training parameter structure."""

import flax.nnx as nnx

from openpi.models.pi0_config import Pi0Config
from openpi.shared import array_typing as at


class Pi0RTCConfig(Pi0Config):
    def create(self, rng: at.KeyArrayLike):
        from openpi.models.pi0_rtc import Pi0RTC

        return Pi0RTC(self, rngs=nnx.Rngs(rng))
