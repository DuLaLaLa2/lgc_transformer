from pathlib import Path
import torch

'''
================================================================================
RNA-495_Train
================================================================================
ESM2 files : 495
ESM3 files : 495
Bad files  : 0
All files are valid.
================================================================================
RNA-117_Test
================================================================================
ESM2 files : 117
ESM3 files : 117
Bad files  : 0
All files are valid.
================================================================================
Final summary
================================================================================
Total bad files: 0
All ESM2 features and ESM3 coordinates are complete and valid.
'''

PROJECT_DIR = Path("/root/autodl-tmp/myproject_3D-SRPE")

DATASETS = ["RNA-495_Train", "RNA-117_Test"]

ESM2_BASE = PROJECT_DIR / "features" / "esm2_3b"
ESM3_BASE = PROJECT_DIR / "features" / "esm3_coords"


def check_dataset(dataset_name):
    esm2_dir = ESM2_BASE / dataset_name
    esm3_dir = ESM3_BASE / dataset_name

    esm2_files = sorted(esm2_dir.glob("*.pt"))
    esm3_files = sorted(esm3_dir.glob("*.pt"))

    esm2_map = {p.name: p for p in esm2_files}
    esm3_map = {p.name: p for p in esm3_files}

    bad = []

    for file_name, esm2_path in esm2_map.items():
        if file_name not in esm3_map:
            bad.append((file_name, "missing ESM3 file"))
            continue

        esm3_path = esm3_map[file_name]

        try:
            d2 = torch.load(esm2_path, map_location="cpu")
            d3 = torch.load(esm3_path, map_location="cpu")

            seq2 = d2["sequence"]
            seq3 = d3["sequence"]

            label = d2["label"]
            esm2 = d2["esm2_embedding"]
            ca = d3["ca_coords"]
            atom37 = d3["atom37"]

            L = len(seq2)

            problems = []

            if seq2 != seq3:
                problems.append("sequence mismatch")

            if label.shape[0] != L:
                problems.append(f"label shape error: {label.shape}, L={L}")

            if esm2.shape != (L, 2560):
                problems.append(f"esm2 shape error: {esm2.shape}, expected=({L}, 2560)")

            if ca.shape != (L, 3):
                problems.append(f"ca_coords shape error: {ca.shape}, expected=({L}, 3)")

            if atom37.shape != (L, 37, 3):
                problems.append(f"atom37 shape error: {atom37.shape}, expected=({L}, 37, 3)")

            if torch.isnan(esm2.float()).any():
                problems.append("esm2 contains NaN")

            if torch.isnan(ca.float()).any():
                problems.append("ca_coords contains NaN")

            if torch.isinf(esm2.float()).any():
                problems.append("esm2 contains Inf")

            if torch.isinf(ca.float()).any():
                problems.append("ca_coords contains Inf")

            if problems:
                bad.append((file_name, "; ".join(problems)))

        except Exception as e:
            bad.append((file_name, f"load/check error: {e}"))

    extra_esm3 = sorted(set(esm3_map.keys()) - set(esm2_map.keys()))
    for file_name in extra_esm3:
        bad.append((file_name, "extra ESM3 file without ESM2 file"))

    print("=" * 80)
    print(dataset_name)
    print("=" * 80)
    print(f"ESM2 files : {len(esm2_files)}")
    print(f"ESM3 files : {len(esm3_files)}")
    print(f"Bad files  : {len(bad)}")

    if bad:
        print("\nBad file examples:")
        for name, msg in bad[:30]:
            print(name, "=>", msg)
    else:
        print("All files are valid.")

    return bad


def main():
    all_bad = []

    for dataset in DATASETS:
        bad = check_dataset(dataset)
        all_bad.extend([(dataset, name, msg) for name, msg in bad])

    print("=" * 80)
    print("Final summary")
    print("=" * 80)
    print(f"Total bad files: {len(all_bad)}")

    if not all_bad:
        print("All ESM2 features and ESM3 coordinates are complete and valid.")
    else:
        for dataset, name, msg in all_bad[:50]:
            print(dataset, name, "=>", msg)


if __name__ == "__main__":
    main()