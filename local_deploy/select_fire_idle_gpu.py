"""Wait for one unused GPU before the FIRe training pipeline initializes JAX."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time


def snapshot() -> list[dict]:
    cards = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits",
    ], text=True)
    apps = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits",
    ], text=True)
    occupied = {line.split(",", 1)[0].strip() for line in apps.splitlines() if line.strip()}
    result = []
    for line in cards.splitlines():
        index, uuid, memory, utilization = [part.strip() for part in line.split(",")]
        result.append(dict(index=int(index), uuid=uuid, memory_used_mib=int(memory),
                           utilization_percent=int(utilization), compute_process_present=uuid in occupied))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--indices", default="0,1")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--idle-checks", type=int, default=3)
    args = parser.parse_args()
    allowed = [int(value) for value in args.indices.split(",")]
    if not allowed or min(allowed) < 0 or args.poll_seconds <= 0 or args.idle_checks < 1:
        parser.error("Invalid GPU indices or polling parameters")
    counts = {index: 0 for index in allowed}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    while True:
        cards = snapshot()
        by_index = {card["index"]: card for card in cards}
        if not set(allowed).issubset(by_index):
            raise ValueError("Selected GPU index is absent from this server")
        for index in allowed:
            card = by_index[index]
            idle = (not card["compute_process_present"] and card["memory_used_mib"] < 1024
                    and card["utilization_percent"] < 10)
            counts[index] = counts[index] + 1 if idle else 0
        selected = next((by_index[index] for index in allowed if counts[index] >= args.idle_checks), None)
        record = dict(status="selected" if selected else "waiting_for_idle_gpu",
                      checked_at_utc=datetime.now(timezone.utc).isoformat(), cards=cards,
                      consecutive_idle_checks=counts, selected=selected,
                      reservation="cooperative check, no exclusive scheduler reservation")
        temporary = args.report.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(args.report)
        if selected:
            # stdout is consumed by the pipeline as CUDA_VISIBLE_DEVICES.
            print(selected["uuid"], flush=True)
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
