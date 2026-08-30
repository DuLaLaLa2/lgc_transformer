import csv
import shutil
from pathlib import Path

import torch
from tqdm import tqdm


# =====================================================
# 0. 手动配置区域
# =====================================================

PROJECT_DIR = Path("/root/autodl-tmp")

DATASETS = [
    # "RNA_Train",
    # "RNA_Valid",
    # "RNA_Test",

    # "RNA-216-RNAdetector_Train",
    # "RNA-105-RNAdetector_Valid",
    # "RNA-432-RNAdetector_Train",
    # "RNA-210-RNAdetector_Valid",
    # "RNA-412-RNAdetector_Test",

    # "RNA-495_Train",
    # "RNA-117_Test",

    # "RNA-545_Train",
    # "RNA-161_Test",

    # "RNA-663_Train",
    "RNA-157_Test",
]

ESM2_BASE_DIR = PROJECT_DIR / "features" / "esm2_3b"
ESM3_BASE_DIR = PROJECT_DIR / "features" / "esm3_coords"

MERGED_BASE_DIR = PROJECT_DIR / "features" / "merged"

# 是否清空旧合并结果
CLEAR_OLD_OUTPUT = False

# 合并后的文件是否保存 atom37
# False：推荐，节省空间，只保存 ca_coords
# True ：保存完整 atom37: [L, 37, 3]，文件更大
SAVE_ATOM37_IN_MERGED = False


# =====================================================
# 1. 工具函数
# =====================================================

def write_manifest(manifest_path, rows):
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file_name",
                "id",
                "length",
                "positive_label_count",
                "esm2_shape",
                "ca_coords_shape",
                "atom37_saved",
                "status",
                "message",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def check_shapes(file_name, esm2_data, esm3_data):
    problems = []

    seq2 = esm2_data["sequence"]
    seq3 = esm3_data["sequence"]

    if seq2 != seq3:
        problems.append("sequence mismatch")

    L = len(seq2)

    label = esm2_data["label"]
    esm2 = esm2_data["esm2_embedding"]
    ca = esm3_data["ca_coords"]
    coord_mask = esm3_data["coord_mask"]

    if label.shape != (L,):
        problems.append(f"label shape error: {label.shape}, expected=({L},)")

    if esm2.shape != (L, 2560):
        problems.append(f"esm2 shape error: {esm2.shape}, expected=({L}, 2560)")

    if ca.shape != (L, 3):
        problems.append(f"ca_coords shape error: {ca.shape}, expected=({L}, 3)")

    if coord_mask.shape != (L,):
        problems.append(f"coord_mask shape error: {coord_mask.shape}, expected=({L},)")

    if torch.isnan(esm2.float()).any():
        problems.append("esm2_embedding contains NaN")

    if torch.isnan(ca.float()).any():
        problems.append("ca_coords contains NaN")

    if torch.isinf(esm2.float()).any():
        problems.append("esm2_embedding contains Inf")

    if torch.isinf(ca.float()).any():
        problems.append("ca_coords contains Inf")

    if SAVE_ATOM37_IN_MERGED:
        atom37 = esm3_data["atom37"]
        if atom37.shape != (L, 37, 3):
            problems.append(f"atom37 shape error: {atom37.shape}, expected=({L}, 37, 3)")

    return problems


# =====================================================
# 2. 单个数据集合并
# =====================================================

def merge_one_dataset(dataset_name):
    esm2_dir = ESM2_BASE_DIR / dataset_name
    esm3_dir = ESM3_BASE_DIR / dataset_name
    merged_dir = MERGED_BASE_DIR / dataset_name

    print("=" * 80)
    print(f"Merging dataset: {dataset_name}")
    print("=" * 80)
    print(f"ESM2 dir   : {esm2_dir}")
    print(f"ESM3 dir   : {esm3_dir}")
    print(f"Merged dir : {merged_dir}")
    print("=" * 80)

    if not esm2_dir.exists():
        raise FileNotFoundError(f"ESM2 dir not found: {esm2_dir}")

    if not esm3_dir.exists():
        raise FileNotFoundError(f"ESM3 dir not found: {esm3_dir}")

    if CLEAR_OLD_OUTPUT and merged_dir.exists():
        print(f"Clearing old merged dir: {merged_dir}")
        shutil.rmtree(merged_dir)

    merged_dir.mkdir(parents=True, exist_ok=True)

    esm2_files = sorted(esm2_dir.glob("*.pt"))
    esm3_files = sorted(esm3_dir.glob("*.pt"))

    esm3_map = {p.name: p for p in esm3_files}

    print(f"ESM2 files: {len(esm2_files)}")
    print(f"ESM3 files: {len(esm3_files)}")

    manifest_rows = []

    saved_count = 0
    exists_count = 0
    skipped_count = 0

    for esm2_path in tqdm(esm2_files, desc=f"Merging {dataset_name}"):
        file_name = esm2_path.name
        esm3_path = esm3_map.get(file_name, None)
        out_path = merged_dir / file_name

        if esm3_path is None:
            skipped_count += 1
            manifest_rows.append(
                {
                    "file_name": file_name,
                    "id": "",
                    "length": "",
                    "positive_label_count": "",
                    "esm2_shape": "",
                    "ca_coords_shape": "",
                    "atom37_saved": SAVE_ATOM37_IN_MERGED,
                    "status": "skipped",
                    "message": "missing ESM3 coordinate file",
                }
            )
            continue

        if out_path.exists():
            exists_count += 1
            continue

        try:
            esm2_data = torch.load(esm2_path, map_location="cpu")
            esm3_data = torch.load(esm3_path, map_location="cpu")

            problems = check_shapes(file_name, esm2_data, esm3_data)

            seq = esm2_data["sequence"]
            L = len(seq)

            label = esm2_data["label"]
            positive_label_count = int(label.sum().item())

            if problems:
                skipped_count += 1
                manifest_rows.append(
                    {
                        "file_name": file_name,
                        "id": esm2_data.get("id", ""),
                        "length": L,
                        "positive_label_count": positive_label_count,
                        "esm2_shape": str(tuple(esm2_data["esm2_embedding"].shape)),
                        "ca_coords_shape": str(tuple(esm3_data["ca_coords"].shape)),
                        "atom37_saved": SAVE_ATOM37_IN_MERGED,
                        "status": "skipped",
                        "message": "; ".join(problems),
                    }
                )
                continue

            merged_data = {
                # 基本信息
                "id": esm2_data["id"],
                "original_id": esm2_data.get("original_id", esm2_data["id"]),
                "file_index": esm2_data.get("file_index", None),
                "file_name": file_name,
                "dataset_name": dataset_name,

                # 序列与标签
                "sequence": seq,
                "length": L,
                "label": label,                         # [L]
                "raw_label": esm2_data.get("raw_label"), # str

                # ESM2 残基语义特征
                "esm2_embedding": esm2_data["esm2_embedding"],  # [L, 2560]

                # ESM3 坐标特征
                "ca_coords": esm3_data["ca_coords"],            # [L, 3]
                "coord_mask": esm3_data["coord_mask"],          # [L]

                # 来源信息
                "esm2_model": esm2_data.get("model", None),
                "esm3_model": esm3_data.get("esm3_model", None),
                "source_esm2_file": str(esm2_path),
                "source_esm3_file": str(esm3_path),
            }

            if SAVE_ATOM37_IN_MERGED:
                merged_data["atom37"] = esm3_data["atom37"]    # [L, 37, 3]

            torch.save(merged_data, out_path)
            saved_count += 1

            manifest_rows.append(
                {
                    "file_name": file_name,
                    "id": esm2_data["id"],
                    "length": L,
                    "positive_label_count": positive_label_count,
                    "esm2_shape": str(tuple(esm2_data["esm2_embedding"].shape)),
                    "ca_coords_shape": str(tuple(esm3_data["ca_coords"].shape)),
                    "atom37_saved": SAVE_ATOM37_IN_MERGED,
                    "status": "saved",
                    "message": "ok",
                }
            )

        except Exception as e:
            skipped_count += 1
            manifest_rows.append(
                {
                    "file_name": file_name,
                    "id": "",
                    "length": "",
                    "positive_label_count": "",
                    "esm2_shape": "",
                    "ca_coords_shape": "",
                    "atom37_saved": SAVE_ATOM37_IN_MERGED,
                    "status": "skipped",
                    "message": f"Error: {str(e)[:300]}",
                }
            )

    manifest_path = merged_dir / "manifest.csv"
    write_manifest(manifest_path, manifest_rows)

    print("=" * 80)
    print(f"Finished merging: {dataset_name}")
    print("=" * 80)
    print(f"Saved files   : {saved_count}")
    print(f"Existing files: {exists_count}")
    print(f"Skipped files : {skipped_count}")
    print(f"Merged dir    : {merged_dir}")
    print(f"Manifest      : {manifest_path}")
    print("=" * 80)

    return saved_count, exists_count, skipped_count


# =====================================================
# 3. 主函数
# =====================================================

def main():
    total_saved = 0
    total_exists = 0
    total_skipped = 0

    for dataset_name in DATASETS:
        saved, exists, skipped = merge_one_dataset(dataset_name)
        total_saved += saved
        total_exists += exists
        total_skipped += skipped

    print("=" * 80)
    print("All datasets merged")
    print("=" * 80)
    print(f"Total saved   : {total_saved}")
    print(f"Total exists  : {total_exists}")
    print(f"Total skipped : {total_skipped}")
    print(f"Merged base   : {MERGED_BASE_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()