"""Assign MMseqs2 protein clusters to train/validation/test with provenance."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def split_raw_records(path: Path) -> list[list[str]]:
    records: list[list[str]] = []
    current: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if line.startswith(">"):
            if current:
                records.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        records.append(current)
    return records


def key(token: str) -> str:
    return token.strip().split()[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path, help="Original RNA_1346_New.txt")
    parser.add_argument("--manifest", required=True, type=Path, help="Manifest from prepare_rna_protein_fasta.py")
    parser.add_argument("--cluster-tsv", required=True, type=Path, help="MMseqs2 *_cluster.tsv")
    parser.add_argument("--output-dir", default="split_output", type=Path)
    parser.add_argument("--seed", default=20260810, type=int)
    parser.add_argument("--train", default=0.80, type=float)
    parser.add_argument("--valid", default=0.10, type=float)
    parser.add_argument("--test", default=0.10, type=float)
    args = parser.parse_args()
    if abs(args.train + args.valid + args.test - 1.0) > 1e-9:
        raise ValueError("train + valid + test must equal 1")

    manifest_rows = read_tsv(args.manifest)
    by_key = {row["record_key"]: row for row in manifest_rows}
    if len(by_key) != len(manifest_rows):
        raise ValueError("Duplicate record keys in manifest")

    groups: dict[str, set[str]] = defaultdict(set)
    member_representative: dict[str, str] = {}
    with args.cluster_tsv.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            representative, member = (key(value) for value in line.rstrip("\n").split("\t")[:2])
            if representative not in by_key or member not in by_key:
                raise ValueError(f"Unexpected MMseqs key: {representative!r}, {member!r}")
            previous = member_representative.get(member)
            if previous is not None and previous != representative:
                raise ValueError(f"Member {member} appears in more than one cluster")
            member_representative[member] = representative
            groups[representative].update((representative, member))

    # MMseqs normally emits every member.  Retain any omitted singleton safely.
    assigned_keys = set().union(*groups.values()) if groups else set()
    for record_key in by_key:
        if record_key not in assigned_keys:
            groups[record_key].add(record_key)

    cluster_rows = []
    for representative, members in groups.items():
        members = sorted(members)
        positives = sum(int(by_key[member]["union_positive_residue_count"]) for member in members)
        cluster_rows.append(
            {
                "representative": representative,
                "members": members,
                "record_count": len(members),
                "positive_count": positives,
            }
        )
    if sum(row["record_count"] for row in cluster_rows) != len(by_key):
        raise RuntimeError("Clusters do not partition manifest records")

    rng = random.Random(args.seed)
    rng.shuffle(cluster_rows)
    # Largest / most label-rich clusters are assigned first so label totals can
    # be balanced while every cluster remains intact.
    cluster_rows.sort(key=lambda row: (row["record_count"], row["positive_count"]), reverse=True)
    split_names = ("train", "valid", "test")
    ratios = {"train": args.train, "valid": args.valid, "test": args.test}
    total_records = len(by_key)
    total_positives = sum(int(row["union_positive_residue_count"]) for row in manifest_rows)
    positive_targets = {name: total_positives * ratios[name] for name in split_names}
    # Largest-remainder rounding gives exact integer record quotas that sum to
    # the input size, rather than merely an approximate record ratio.
    exact_record_targets = {name: total_records * ratios[name] for name in split_names}
    record_targets = {name: int(exact_record_targets[name]) for name in split_names}
    remaining = total_records - sum(record_targets.values())
    for name in sorted(split_names, key=lambda item: (exact_record_targets[item] - record_targets[item], -split_names.index(item)), reverse=True)[:remaining]:
        record_targets[name] += 1
    current = {name: [0, 0, 0] for name in split_names}  # records, positives, clusters

    for cluster in cluster_rows:
        candidates = [
            name for name in split_names
            if current[name][0] + cluster["record_count"] <= record_targets[name]
        ]
        if not candidates:
            raise RuntimeError("Cluster sizes cannot satisfy the requested record quotas")
        # Give the next label-rich cluster to the split furthest below its
        # positive-residue target.  Remaining capacity breaks initial ties.
        chosen = max(
            candidates,
            key=lambda name: (
                (positive_targets[name] - current[name][1]) / max(positive_targets[name], 1),
                (record_targets[name] - current[name][0]) / max(record_targets[name], 1),
            ),
        )
        cluster["split"] = chosen
        current[chosen][0] += cluster["record_count"]
        current[chosen][1] += cluster["positive_count"]
        current[chosen][2] += 1

    if any(current[name][0] != record_targets[name] for name in split_names):
        raise RuntimeError("Final record counts do not match the requested split quotas")

    assignments: dict[str, dict[str, str | int]] = {}
    for number, cluster in enumerate(sorted(cluster_rows, key=lambda row: row["representative"]), start=1):
        cluster_id = f"C{number:05d}"
        for member in cluster["members"]:
            assignments[member] = {
                "cluster_id": cluster_id,
                "cluster_representative": cluster["representative"],
                "cluster_size": cluster["record_count"],
                "split": cluster["split"],
            }
        cluster["cluster_id"] = cluster_id

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_records = split_raw_records(args.input)
    if len(raw_records) != len(manifest_rows):
        raise RuntimeError("Input record count does not match manifest")
    split_handles = {
        "train": (args.output_dir / "RNA_Train.txt").open("w", encoding="utf-8", newline=""),
        "valid": (args.output_dir / "RNA_Valid.txt").open("w", encoding="utf-8", newline=""),
        "test": (args.output_dir / "RNA_Test.txt").open("w", encoding="utf-8", newline=""),
    }
    try:
        for index, raw in enumerate(raw_records, start=1):
            record_key = f"R{index:06d}"
            split_handles[str(assignments[record_key]["split"])].writelines(raw)
    finally:
        for handle in split_handles.values():
            handle.close()

    provenance_fields = [
        "record_key", "original_header", "protein_length_aa", "sequence_sha256", "label_line_count",
        "union_positive_residue_count", "union_positive_residue_fraction", "cluster_id",
        "cluster_representative", "cluster_size", "split",
    ]
    with (args.output_dir / "protein_provenance.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=provenance_fields, delimiter="\t")
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow({**row, **assignments[row["record_key"]]})

    with (args.output_dir / "cluster_members.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["cluster_id", "cluster_representative", "split", "record_key"], delimiter="\t")
        writer.writeheader()
        for cluster in sorted(cluster_rows, key=lambda row: row["cluster_id"]):
            for member in cluster["members"]:
                writer.writerow({
                    "cluster_id": cluster["cluster_id"],
                    "cluster_representative": cluster["representative"],
                    "split": cluster["split"],
                    "record_key": member,
                })

    with (args.output_dir / "split_summary.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "record_count", "cluster_count", "positive_residue_count", "target_fraction"], delimiter="\t")
        writer.writeheader()
        for name in split_names:
            writer.writerow({
                "split": name,
                "record_count": current[name][0],
                "cluster_count": current[name][2],
                "positive_residue_count": current[name][1],
                "target_fraction": ratios[name],
            })
    print(f"records={total_records}, clusters={len(cluster_rows)}, seed={args.seed}")
    for name in split_names:
        print(f"{name}: records={current[name][0]}, clusters={current[name][2]}, positives={current[name][1]}")
    print(f"output_dir={args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
