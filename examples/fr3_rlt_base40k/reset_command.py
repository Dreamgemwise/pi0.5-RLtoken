"""Ask the already-running Base rollout to reset; never connects to FCI/ZMQ."""
import argparse
import json
from pathlib import Path
from examples.fr3_rlt_base40k.reset_control import local_command

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("command", choices=["reset", "cancel", "status"], nargs="?", default="reset")
    args = parser.parse_args()
    try:
        result = local_command(ROOT / "run/control.sock", args.command)
    except OSError as error:
        raise SystemExit(f"无法联系本部署的终端4，请先启动新版start_rollout.sh：{error}") from error
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("accepted"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
