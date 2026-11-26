"""Remove inherited editable imports and relocate old absolute ELF search paths."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import struct


def relocate_elf(path: Path, old_prefix: Path, prefix: Path):
    # Only copied ELF64 little-endian binaries with inherited RPATH/RUNPATH.
    with path.open("rb") as f:
        header = f.read(64)
    if header[:6] != b"\x7fELF\x02\x01":
        return []
    data = bytearray(path.read_bytes())
    section_offset = struct.unpack_from("<Q", data, 40)[0]
    entry_size, count = struct.unpack_from("<HH", data, 58)
    if not section_offset or not count or entry_size < 64:
        return []
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, section_offset + i * entry_size) for i in range(count)]
    changed = []
    for sec in sections:
        if sec[1] != 6:  # SHT_DYNAMIC
            continue
        strings = sections[sec[6]]
        for loc in range(sec[4], sec[4] + sec[5], sec[9] or 16):
            tag, value = struct.unpack_from("<qQ", data, loc)
            if tag not in [15, 29]:
                continue
            start = strings[4] + value
            end = data.index(0, start)
            old = bytes(data[start:end]).decode()
            if str(old_prefix) not in old:
                continue
            entries = []
            for entry in old.split(":"):
                if entry.startswith(str(old_prefix)):
                    target = prefix / entry[len(str(old_prefix)):].lstrip("/")
                    relative = os.path.relpath(target, path.parent)
                    entry = "$ORIGIN" + ("/" + relative if relative != "." else "")
                entries.append(entry)
            new = ":".join(entries).encode()
            if len(new) > end-start:
                raise RuntimeError(f"Relocated search path too long: {path}: {new!r}")
            data[start:end] = new + b"\0" * (end-start-len(new))
            changed.append({"old": old, "new": new.decode()})
    if changed:
        if path.stat().st_nlink > 1:
            raise RuntimeError(f"Refusing to edit a shared hardlinked library: {path}")
        path.write_bytes(data)
    return changed


def main(bundle: Path):
    bundle = bundle.resolve()
    changed = {}
    for env, old in [("runtime", "/home/mscape/miniforge3/envs/openpi-dev"),
                     ("control_runtime", "/home/mscape/miniforge3/envs/fr3-realtime-libfranka")]:
        prefix = bundle / env
        if not (prefix / "conda-meta/history").exists():
            raise RuntimeError(f"Conda clone is incomplete: {prefix}")
        for p in prefix.glob("lib/python*/site-packages/_editable_impl_openpi*.pth"):
            p.unlink()
        # Control libraries have a manually installed libfranka whose original
        # absolute RPATH is not rewritten by conda's package relocation.
        if env == "control_runtime":
            seen = set()
            for parent in [prefix / "lib", prefix / "bin"]:
                for p in parent.iterdir():
                    if not p.is_file() or p.is_symlink():
                        continue
                    key = p.stat().st_ino
                    if key in seen:
                        continue
                    seen.add(key)
                    result = relocate_elf(p, Path(old), prefix)
                    if result:
                        changed[str(p.relative_to(bundle))] = result
    (bundle / "runtime_relocation.json").write_text(json.dumps({"changed": changed,
        "editable_import_fallback_removed": True}, indent=2))
    print(json.dumps({"bundle": str(bundle), "relocated_elfs": len(changed)}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    main(p.parse_args().bundle)
