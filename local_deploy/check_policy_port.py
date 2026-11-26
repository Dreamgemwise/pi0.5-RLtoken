"""Fail before GPU model loading if the requested policy port is occupied."""

import argparse
import errno
import socket
import sys


def check_bindable(host: str, port: int) -> None:
    if not 1 <= port <= 65535:
        raise ValueError("Policy port must be between 1 and 65535")
    # Match the IPv4 policy server's bind/reuse behavior. This is an early
    # check, not a reservation: the real server must still handle bind errors.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind((host, port))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    try:
        check_bindable(args.host, args.port)
    except ValueError as exc:
        parser.error(str(exc))
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            print(
                f"策略端口 {args.port} 已被占用，本次未加载模型。\n"
                "如果已有策略服务的模型和RTC配置一致，直接运行终端4即可。\n"
                "需要重启时，在原终端3按 Ctrl+C 后再启动；请先核对占用进程。",
                file=sys.stderr,
            )
        else:
            print(f"Policy port preflight failed for {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
