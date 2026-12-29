"""Verify v1.7 release files before reading or installing their contents."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
STUDIES = ("idg_v15", "idg_v16", "idg_v16_recovery", "idg_v17_cloud")
PACKS = json.loads((ROOT / "assets.json").read_text(encoding="utf8"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verified(path, group):
    """Read a pinned ZIP once, validate all members, and return their bytes."""
    spec = PACKS[group]
    path = Path(path)
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Unexpected size for {group} archive")
    data = path.read_bytes()
    if sha(data) != spec["sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {group} archive")
    with ZipFile(io.BytesIO(data)) as z:
        rows = z.read("SHA256SUMS").decode("ascii").splitlines()
        index = {f: h for h, f in (line.split("  ", 1) for line in rows)}
        if (set(z.namelist()) != set(index) | {"SHA256SUMS"}
                or len(z.namelist()) != len(index) + 1):
            raise ValueError("Inconsistent archive index")
        payload = {}
        for name, expected in index.items():
            value = z.read(name)
            if sha(value) != expected:
                raise ValueError(f"Digest mismatch for {name}")
            if name == "NOTICE.txt":
                continue
            p = PurePosixPath(name)
            if (p.is_absolute() or ".." in p.parts or p.parts[0] not in STUDIES
                    or chr(92) in name or ":" in name):
                raise ValueError(f"Invalid member {name}")
            payload[name] = value
    if len(payload) != spec["files"]:
        raise ValueError(f"Unexpected member count for {group}")
    return payload


def stage(dest, archives):
    """Create a disposable run directory without changing the published tables."""
    dest = Path(dest).resolve()
    if any(dest.is_relative_to(ROOT / s) for s in STUDIES):
        raise ValueError("Choose a destination outside the study trees")
    dest.mkdir(parents=True, exist_ok=False)
    for name in STUDIES:
        shutil.copytree(ROOT / name, dest / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pkl"))
    for group, path in archives.items():
        for member, block in verified(path, group).items():
            output = dest / member
            if output.is_file():
                if output.read_bytes() != block:
                    raise ValueError(f"Archive conflicts with {member}")
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(block)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing release ZIPs")
    parser.add_argument("groups", nargs="+", choices=sorted(PACKS))
    parser.add_argument("--stage", type=Path, help="Create a fresh working copy at this path")
    args = parser.parse_args()
    files = {k: args.directory / PACKS[k]["archive"] for k in args.groups}
    if args.stage:
        print(stage(args.stage, files))
    else:
        for group, path in files.items():
            items = verified(path, group)
            print(f"{group}  {len(items)} verified files, {sum(p.endswith('.pkl') for p in items)} pickles")


if __name__ == "__main__":
    main()
