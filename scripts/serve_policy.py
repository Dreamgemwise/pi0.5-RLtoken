import dataclasses
import enum
import logging
import socket
import time
import traceback

import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.models.rtc_config import Pi0RTCConfig
from openpi.rtc.config import RTCConfig
from openpi.serving import websocket_policy_server
from openpi.serving.diagnostic_log import DiagnosticLog
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False
    # Write loading, per-request timings, numeric observations and full actions to JSONL.
    diagnostic_log: str | None = None
    # Runtime-only guided sampling. Used only by an explicit RTC config.
    rtc: RTCConfig = dataclasses.field(default_factory=RTCConfig)

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            config = _config.get_config(args.policy.config)
            is_rtc = isinstance(config.model, Pi0RTCConfig)
            metadata = config.policy_metadata or {}
            if is_rtc:
                if metadata.get("action_space") != "joint_position":
                    raise ValueError("Local FR3 RTC is configured only for absolute joint-position policies")
                if args.rtc.action_dims != metadata.get("action_dim", 8):
                    raise ValueError("RTC physical dimensions must agree with checkpoint action metadata")
                if args.rtc.execute_horizon > config.model.action_horizon:
                    raise ValueError("RTC execute_horizon exceeds model action_horizon")
            policy = _policy_config.create_trained_policy(
                config,
                args.policy.dir,
                default_prompt=args.default_prompt,
                sample_kwargs=args.rtc.sample_kwargs() if is_rtc else None,
            )
            if metadata.get("action_space") == "joint_position":
                policy.metadata.update(
                    action_horizon=config.model.action_horizon,
                    action_dim=metadata.get("action_dim", 8),
                    policy_dt=metadata.get("policy_dt", 1.0 / 15.0),
                    rtc_enabled=is_rtc and args.rtc.enabled,
                )
                if is_rtc:
                    policy.metadata["rtc"] = dataclasses.asdict(args.rtc)
            return policy
        case Default():
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def main(args: Args) -> None:
    diagnostics = DiagnosticLog(args.diagnostic_log) if args.diagnostic_log else None
    load_start = time.monotonic()
    if diagnostics:
        diagnostics.event("model_load_begin", args=dataclasses.asdict(args))
    logging.info("Loading policy: %s", args.policy)
    try:
        policy = create_policy(args)
    except BaseException:
        if diagnostics:
            diagnostics.event("model_load_error", traceback=traceback.format_exc())
            diagnostics.close()
        raise
    logging.info("Policy loaded in %.3fs", time.monotonic() - load_start)
    if diagnostics:
        diagnostics.event("model_load_complete", elapsed_ms=(time.monotonic() - load_start) * 1000)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
        diagnostics=diagnostics,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Policy server interrupted by user")
        if diagnostics:
            diagnostics.event("server_interrupted")
    except BaseException:
        if diagnostics:
            diagnostics.event("server_error", traceback=traceback.format_exc())
        raise
    finally:
        if diagnostics:
            diagnostics.event("server_exit")
            diagnostics.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", force=True)
    main(tyro.cli(Args))
