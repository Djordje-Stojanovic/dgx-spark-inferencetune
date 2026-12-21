"""Report storage dtypes and byte counts directly from safetensors headers."""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path


def inventory(folder):
    index = json.loads((folder / "consolidated.safetensors.index.json").read_bytes())["weight_map"]
    counts, sizes = Counter(), Counter()
    seen = set()
    for shard in sorted(set(index.values())):
        if not re.fullmatch(r"consolidated-\d{5}-of-\d{5}\.safetensors", shard):
            raise ValueError(f"Unexpected shard name {shard}")
        path = folder / shard
        with path.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            if not 0 < length < 32_000_000:
                raise ValueError("Invalid header size")
            header = json.loads(f.read(length))
        end = path.stat().st_size - length - 8
        header.pop("__metadata__", None)
        for name, info in header.items():
            start, stop = info["data_offsets"]
            if name in seen or index.get(name) != shard or not 0 <= start < stop <= end:
                raise ValueError(f"Invalid index entry {name}")
            seen.add(name)
            group = re.sub(r"(?<=\.)\d+(?=\.)", "*", name)
            key = group, info["dtype"]
            counts[key] += 1
            sizes[key] += stop - start
    if seen != set(index):
        raise ValueError("Incomplete checkpoint")
    return [(g, d, counts[g, d], sizes[g, d]) for g, d in sorted(counts)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    rows = inventory(args.folder)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["tensor_group", "storage_dtype", "tensor_count", "payload_bytes"])
    writer.writerows(rows)
