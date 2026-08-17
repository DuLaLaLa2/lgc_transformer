from pathlib import Path
import torch

'''
================================================================================
Check ESM3 coordinate outputs
================================================================================
Dataset : RNA-495_Train
ESM2 dir: /root/autodl-tmp/myproject_3D-SRPE/features/esm2_3b/RNA-495_Train
ESM3 dir: /root/autodl-tmp/myproject_3D-SRPE/features/esm3_coords/RNA-495_Train
ESM2 files: 495
ESM3 files: 495
================================================================================
Checked files: 495
Bad files    : 0

All ESM3 coordinate files are valid.
================================================================================

================================================================================
Check ESM3 coordinate outputs
================================================================================
Dataset : RNA-117_Test
ESM2 dir: /root/autodl-tmp/myproject_3D-SRPE/features/esm2_3b/RNA-117_Test
ESM3 dir: /root/autodl-tmp/myproject_3D-SRPE/features/esm3_coords/RNA-117_Test
ESM2 files: 117
ESM3 files: 117
================================================================================
Checked files: 117
Bad files    : 0

All ESM3 coordinate files are valid.
================================================================================

'''

# =====================================================
# 手动配置
# =====================================================
DATASET_NAME = "RNA-495_Train"

PROJECT_DIR = Path("/root/autodl-tmp/myproject_3D-SRPE")

ESM2_DIR = PROJECT_DIR / "features" / "esm2_3b" / DATASET_NAME
ESM3_DIR = PROJECT_DIR / "features" / "esm3_coords" / DATASET_NAME


def main():
    esm2_files = sorted(ESM2_DIR.glob("*.pt"))
    esm3_files = sorted(ESM3_DIR.glob("*.pt"))

    print("=" * 80)
    print("Check ESM3 coordinate outputs")
    print("=" * 80)
    print(f"Dataset : {DATASET_NAME}")
    print(f"ESM2 dir: {ESM2_DIR}")
    print(f"ESM3 dir: {ESM3_DIR}")
    print(f"ESM2 files: {len(esm2_files)}")
    print(f"ESM3 files: {len(esm3_files)}")
    print("=" * 80)

    esm2_map = {p.name: p for p in esm2_files}
    esm3_map = {p.name: p for p in esm3_files}

    bad_files = []

    for file_name, esm2_path in esm2_map.items():
        if file_name not in esm3_map:
            bad_files.append((file_name, "missing ESM3 coord file"))
            continue

        esm3_path = esm3_map[file_name]

        try:
            esm2_data = torch.load(esm2_path, map_location="cpu")
            esm3_data = torch.load(esm3_path, map_location="cpu")

            seq2 = esm2_data["sequence"]
            seq3 = esm3_data["sequence"]

            label = esm2_data["label"]
            esm2_emb = esm2_data["esm2_embedding"]

            ca_coords = esm3_data["ca_coords"]
            atom37 = esm3_data["atom37"]
            coord_mask = esm3_data["coord_mask"]

            problems = []

            if seq2 != seq3:
                problems.append("sequence mismatch")

            L = len(seq2)

            if esm2_emb.shape != (L, 2560):
                problems.append(f"bad esm2 shape: {esm2_emb.shape}, expected=({L}, 2560)")

            if label.shape[0] != L:
                problems.append(f"bad label shape: {label.shape}, expected=({L},)")

            if ca_coords.shape != (L, 3):
                problems.append(f"bad ca_coords shape: {ca_coords.shape}, expected=({L}, 3)")

            if atom37.shape != (L, 37, 3):
                problems.append(f"bad atom37 shape: {atom37.shape}, expected=({L}, 37, 3)")

            if coord_mask.shape[0] != L:
                problems.append(f"bad coord_mask shape: {coord_mask.shape}, expected=({L},)")

            if torch.isnan(ca_coords).any():
                problems.append("ca_coords contains NaN")

            if torch.isinf(ca_coords).any():
                problems.append("ca_coords contains Inf")

            if problems:
                bad_files.append((file_name, "; ".join(problems)))

        except Exception as e:
            bad_files.append((file_name, f"load/check error: {e}"))

    print(f"Checked files: {len(esm2_files)}")
    print(f"Bad files    : {len(bad_files)}")

    if bad_files:
        print("\nBad file details:")
        for name, msg in bad_files[:30]:
            print(name, "=>", msg)
    else:
        print("\nAll ESM3 coordinate files are valid.")

    print("=" * 80)


if __name__ == "__main__":
    main()