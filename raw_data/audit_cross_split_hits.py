"""Report MMseqs2 hits above the clustering threshold that cross split boundaries.
做全体蛋白两两检索，确认不同集合之间没有达到“30% 一致性且双向覆盖 ≥80%”的序列对。

cross_split_hits=2
report=/myproj/rna_split/split_output/cross_split_leakage.tsv






23:21






耗时 49秒



这 2 个命中说明原始 easy-cluster 的代表簇不足以保证全局无泄漏。我们现在用已完成的全对全检索结果构建“连通同源簇”：只要两个蛋白满足阈值，或通过其他满足阈值的蛋白间接连通，就强制归入同一簇。
先上传这个新脚本：
[hits_to_connected_clusters.py](/C:\\Users\\21558\\WPSDrive\\653611948\\WPS云盘\\JCU\\数据\\raw_data\\hits_to_connected_clusters.py)
然后执行以下命令：
conda activate rna-split
cd /myproj/rna_split

python3 /myproj/raw_data/hits_to_connected_clusters.py \
  --manifest work/protein_manifest.tsv \
  --hits work/all_vs_all_30.tsv \
  --output work/strict_connected_clusters.tsv

"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hits", required=True, type=Path, help="MMseqs easy-search TSV: query,target,pident,qcov,tcov")
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--output", default="cross_split_leakage.tsv", type=Path)
    args = parser.parse_args()

    with args.provenance.open(encoding="utf-8", newline="") as handle:
        split_by_key = {row["record_key"]: row["split"] for row in csv.DictReader(handle, delimiter="\t")}
    findings = []
    seen_pairs = set()
    with args.hits.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            query, target, identity, query_coverage, target_coverage = line.rstrip("\n").split("\t")[:5]
            if query == target or split_by_key[query] == split_by_key[target]:
                continue
            pair = tuple(sorted((query, target)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            findings.append({
                "query": query,
                "query_split": split_by_key[query],
                "target": target,
                "target_split": split_by_key[target],
                "sequence_identity": identity,
                "query_coverage": query_coverage,
                "target_coverage": target_coverage,
            })
    fields = ["query", "query_split", "target", "target_split", "sequence_identity", "query_coverage", "target_coverage"]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(findings)
    print(f"cross_split_hits={len(findings)}")
    print(f"report={args.output.resolve()}")
    if findings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
