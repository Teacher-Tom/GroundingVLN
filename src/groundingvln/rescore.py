"""Audit coverage and recompute metrics from saved episode records."""

import argparse
import json
from pathlib import Path

from groundingvln.evaluation.metrics import summarize


def rescore(*folders):
    """Require complete, non-overlapping shards for the same run settings."""
    settings = None
    shards = set()
    records = []
    expected = []
    for folder in folders:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        indices = manifest.pop("indices")
        shard = manifest.pop("shard_index")
        manifest.pop("workers", None)
        if settings is not None and settings != manifest:
            raise ValueError("Shards have incompatible settings or episode selections")
        settings = manifest
        if shard in shards:
            raise ValueError(f"Duplicate shard {shard}")
        shards.add(shard)
        paths = set(folder.glob("episode-*.json"))
        if not indices or paths != {folder / f"episode-{i}.json" for i in indices}:
            raise ValueError(f"Missing or unexpected episode files in {folder}")
        expected.extend(indices)
        for i in indices:
            path = folder / f"episode-{i}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["index"] != i or record["executor"] != manifest["executor"]:
                raise ValueError(f"Episode metadata mismatch in {path}")
            for field in ("decisions", "planner", "odometry", "instruction"):
                record.pop(field, None)
            records.append(record)
    if settings is None or shards != set(range(settings["shard_count"])):
        raise ValueError("Supply one folder for each evaluation shard")
    return summarize(records, expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    result = rescore(*parser.parse_args(argv).folders)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
