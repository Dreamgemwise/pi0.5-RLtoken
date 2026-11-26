"""Separate RLT feature service, leaving original successful policy entry untouched."""
from __future__ import annotations
import argparse
import logging
from pathlib import Path
import socket
from examples.fr3_rlt_base40k.feature_policy import DEFAULT_CHECKPOINT, DEFAULT_DATASET, load_feature_policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--token-checkpoint", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8024)
    parser.add_argument("--shared-prefix-inference", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True,
                        help="Compile on recorded episode 109 before opening the service port; no hardware")
    args = parser.parse_args()
    if args.port != 8024:
        parser.error("Base40k RLT feature endpoint is fixed at port 8024")
    logging.basicConfig(level=logging.INFO)
    # Fail before allocating model memory if this endpoint is already owned.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((args.host, args.port))
    policy = load_feature_policy(args.checkpoint, args.dataset, args.token_checkpoint,
                                 shared_prefix_inference=args.shared_prefix_inference)
    if args.warmup:
        from examples.fr3_rlt_base40k.contract import recorded_observation
        import numpy as np
        obs, _ = recorded_observation(args.dataset, 109, 0)
        policy.infer(obs, noise=np.zeros((50, 32), dtype=np.float32))
        # Ordinary WebSocket requests omit noise. Its compiled signature and
        # random-draw path differ from the fixed-noise parity check above.
        policy.infer(obs)
        logging.info("Recorded-image warmup complete; no robot/camera accessed")
    logging.info("Frozen Base40k H50 ready; trained RLT features=%s", policy.metadata["rlt_features_ready"])
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    main()
