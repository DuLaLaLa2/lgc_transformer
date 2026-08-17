"""Extract protein FASTA and an auditable record manifest from RNA dataset text."""

from __future__ import annotations

import argparse
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path


AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYBXZJUO")


@dataclass
class Record:
    key: str
    header: str
    sequence: str
    label_line_count: int
    union_positive_count: int


def split_records(path: Path) -> list[list[str]]:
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


def parse_record(raw: list[str], index: int) -> Record:
    protein_parts: list[str] = []
    label_lines: list[str] = []
    for raw_line in raw[1:]:
        line = raw_line.strip()
        if line and set(line) <= AMINO_ACIDS:
            protein_parts.append(line)
        elif line and set(line) <= {"0", "1"}:
            label_lines.append(line)
    sequence = "".join(protein_parts)
    if not sequence:
        raise ValueError(f"No amino-acid sequence found in {raw[0].strip()}")

    # Some records have one label line per RNA-contact annotation.  Store the
    # residue-wise union, so each protein has a single positive-residue count.
    union = [False] * len(sequence)
    valid_label_count = 0
    for label in label_lines:
        if len(label) != len(sequence):
            continue
        valid_label_count += 1
        for position, value in enumerate(label):
            union[position] |= value == "1"
    return Record(
        key=f"R{index:06d}",
        header=raw[0][1:].strip(),
        sequence=sequence,
        label_line_count=valid_label_count,
        union_positive_count=sum(union),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="RNA dataset text file")
    parser.add_argument("--fasta", type=Path, default=Path("proteins.fasta"))
    parser.add_argument("--manifest", type=Path, default=Path("protein_manifest.tsv"))
    args = parser.parse_args()

    records = [parse_record(raw, index) for index, raw in enumerate(split_records(args.input), start=1)]
    if not records:
        raise ValueError("Input contains no records")

    with args.fasta.open("w", encoding="utf-8", newline="\n") as fasta:
        for record in records:
            fasta.write(f">{record.key}\n{record.sequence}\n")

    fields = [
        "record_key",
        "original_header",
        "protein_length_aa",
        "sequence_sha256",
        "label_line_count",
        "union_positive_residue_count",
        "union_positive_residue_fraction",
    ]
    with args.manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "record_key": record.key,
                    "original_header": record.header,
                    "protein_length_aa": len(record.sequence),
                    "sequence_sha256": hashlib.sha256(record.sequence.encode("ascii")).hexdigest(),
                    "label_line_count": record.label_line_count,
                    "union_positive_residue_count": record.union_positive_count,
                    "union_positive_residue_fraction": f"{record.union_positive_count / len(record.sequence):.8f}",
                }
            )
    print(f"records={len(records)}")
    print(f"fasta={args.fasta.resolve()}")
    print(f"manifest={args.manifest.resolve()}")


if __name__ == "__main__":
    main()
