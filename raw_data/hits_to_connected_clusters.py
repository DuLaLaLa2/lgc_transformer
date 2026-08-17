"""Build strict connected homology clusters from MMseqs2 all-vs-all hit TSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


class UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, first: str, second: str) -> None:
        first_root, second_root = self.find(first), self.find(second)
        if first_root != second_root:
            self.parent[second_root] = first_root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--hits", required=True, type=Path, help="MMseqs all-vs-all TSV")
    parser.add_argument("--output", required=True, type=Path, help="Cluster TSV for split_rna_clusters.py")
    args = parser.parse_args()

    with args.manifest.open(encoding="utf-8", newline="") as handle:
        keys = [row["record_key"] for row in csv.DictReader(handle, delimiter="\t")]
    known = set(keys)
    components = UnionFind(keys)
    edge_count = 0
    with args.hits.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            query, target = line.rstrip("\n").split("\t")[:2]
            if query not in known or target not in known:
                raise ValueError(f"Unknown record key in hit file: {query!r}, {target!r}")
            if query != target:
                components.union(query, target)
                edge_count += 1

    groups: dict[str, list[str]] = {}
    for record_key in keys:
        groups.setdefault(components.find(record_key), []).append(record_key)
    ordered_groups = [sorted(members) for members in groups.values()]
    ordered_groups.sort(key=lambda members: members[0])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as handle:
        for members in ordered_groups:
            representative = members[0]
            for member in members:
                handle.write(f"{representative}\t{member}\n")
    multi_member = sum(1 for members in ordered_groups if len(members) > 1)
    largest = max(map(len, ordered_groups), default=0)
    print(f"records={len(keys)}")
    print(f"nonself_hit_rows={edge_count}")
    print(f"connected_clusters={len(ordered_groups)}")
    print(f"multi_member_clusters={multi_member}")
    print(f"largest_cluster_size={largest}")
    print(f"output={args.output.resolve()}")


if __name__ == "__main__":
    main()
