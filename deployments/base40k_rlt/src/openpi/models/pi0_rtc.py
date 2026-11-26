"""Pi0 with parameter-identical, inference-only RTC action sampling."""

from typing_extensions import override

from openpi.models import model as _model
from openpi.models.pi0 import Pi0
from openpi.rtc import sampler as rtc_sampler
from openpi.shared import array_typing as at


class Pi0RTC(Pi0):
    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        **kwargs,
    ) -> _model.Actions:
        return rtc_sampler.sample_actions(self, rng, observation, **kwargs)
