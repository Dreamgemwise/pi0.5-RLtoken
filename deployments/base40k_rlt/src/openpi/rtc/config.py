import dataclasses
import math


@dataclasses.dataclass(frozen=True)
class RTCConfig:
    """tea_mem sampling defaults, with the FR3's eight physical action dimensions."""

    enabled: bool = True
    execute_horizon: int = 15
    prefix_attention_schedule: str = "exp"
    max_guidance_weight: float = 0.3
    mask_prefix_delay: bool = False
    num_steps: int = 10
    action_dims: int = 8

    def __post_init__(self) -> None:
        if self.execute_horizon < 1 or self.num_steps < 1 or self.action_dims < 1:
            raise ValueError("RTC horizon, sampling steps and physical action dimensions must be positive")
        if self.prefix_attention_schedule not in {"ones", "zeros", "linear", "exp"}:
            raise ValueError(f"Unsupported prefix schedule: {self.prefix_attention_schedule}")
        if not math.isfinite(self.max_guidance_weight) or not 0 <= self.max_guidance_weight <= 1:
            raise ValueError("RTC guidance weight must be finite and in [0,1]")

    def sample_kwargs(self) -> dict:
        return {
            "enable_rtc": self.enabled,
            "execute_horizon": self.execute_horizon,
            "prefix_attention_schedule": self.prefix_attention_schedule,
            "max_guidance_weight": self.max_guidance_weight,
            "mask_prefix_delay": self.mask_prefix_delay,
            "num_steps": self.num_steps,
            "rtc_action_dims": self.action_dims,
        }
