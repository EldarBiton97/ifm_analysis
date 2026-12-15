"""Render comparable process medians from JSON lines."""

import json
from pathlib import Path
from statistics import median


def report(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    print(
        "Events/file | Stack | Metadata ms | Image ms | Selection ms | Count ms | Occupancy s | Join ms | Warm µs | Peak MiB"
    )
    print("---:|---|---:|---:|---:|---:|---:|---:|---:|---:")
    for n in sorted({r["events"] for r in rows}):
        group = [r for r in rows if r["events"] == n]
        assert len({r["digest"] for r in group}) == 1
        for version in ["original", "studio"]:
            subset = [r for r in group if r["version"] == version]
            assert len(subset) == 2
            print(f"{n:,} | {version}", end="")
            for k, scale in zip(
                [
                    "metadata",
                    "image",
                    "selection",
                    "port_counts",
                    "occupancy",
                    "timeline",
                    "cached",
                    "peak_MiB",
                ],
                [1000, 1000, 1000, 1000, 1, 1000, 1e6, 1],
            ):
                print(f" | {median(r[k] for r in subset)*scale:.3f}", end="")
            print()
    return rows


if __name__ == "__main__":
    for name in ["measurements", "measurements-final"]:
        print("## " + name + "\n")
        report(Path("docs") / (name + ".jsonl"))
        print()
