"""Check the Git source tree without importing models or opening devices."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "github_credential": re.compile(rb"(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{30,})"),
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"),
    "cloud_access_key": re.compile(rb"(?:AKIA|ASIA)[A-Z0-9]{16}"),
    "credential_url": re.compile(rb"https?://[^\s/@:]+:[^\s/@]+@"),
}
BLOCKED = {"control_runtime", "checkpoints", "checkpoints_lora", "datasets", "logs",
           "archives", "releases", "exports", "__pycache__", ".codex", ".aws", "run"}


def main():
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    checked = total = 0
    errors = []
    for name in filter(None, names):
        path = ROOT/name
        if path.is_symlink() or not path.is_file():
            errors.append(f"{name}: missing file or link"); continue
        if BLOCKED.intersection(path.relative_to(ROOT).parts):
            errors.append(f"{name}: runtime artifact in source tree")
        parts = path.relative_to(ROOT).parts
        if "runtime" in parts and not ("openpi_client" in parts and parts[parts.index("runtime")-1] == "openpi_client"):
            errors.append(f"{name}: installed runtime in source tree")
        data = path.read_bytes()
        checked += 1; total += len(data)
        if len(data) > 10*1024*1024:
            errors.append(f"{name}: exceeds 10 MiB source limit")
        for kind, pattern in PATTERNS.items():
            if pattern.search(data): errors.append(f"{name}: potential {kind}")
        if path.suffix == ".py":
            try: ast.parse(data, filename=name)
            except SyntaxError as error: errors.append(f"{name}: syntax at line {error.lineno}")
    expected = "a9c407e36d0c2c42f96257e051417d2092364a94b1dd210a914436b60d11dfc3"
    for base in [ROOT, ROOT/"deployments/base40k_rlt"]:
        network = base/"examples/fr3_rlt_chunk/upstream_networks.py"
        if hashlib.sha256(network.read_bytes()).hexdigest() != expected:
            errors.append(str(network.relative_to(ROOT))+": upstream network provenance mismatch")
    result = dict(source_files=checked, bytes=total, findings=errors,
                  robot_connected=False, model_loaded=False)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors: raise SystemExit(1)


if __name__ == "__main__": main()
