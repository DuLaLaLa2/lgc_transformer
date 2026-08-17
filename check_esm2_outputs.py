from pathlib import Path
import torch
'''
================================================================================
Check ESM2 output files
================================================================================
Feature dir : /root/autodl-tmp/myproject_3D-SRPE/features/esm2_3b/RNA-495_Train
PT files    : 495
================================================================================
Total checked : 495
Bad files     : 0
Min length    : 35
Max length    : 1964
Num > 1022    : 10

All files are valid.
================================================================================

================================================================================
Check ESM2 output files
================================================================================
Feature dir : /root/autodl-tmp/myproject_3D-SRPE/features/esm2_3b/RNA-117_Test
PT files    : 117
================================================================================
Total checked : 117
Bad files     : 0
Min length    : 56
Max length    : 992
Num > 1022    : 0

All files are valid.
================================================================================

'''

# =====================================================
# 手动配置
# =====================================================
FEATURE_DIR = Path(
    "/root/autodl-tmp/myproject_3D-SRPE/features/esm2_3b/RNA-117_Test"
)

EXPECTED_DIM = 2560


def main():
    pt_files = sorted(FEATURE_DIR.glob("*.pt"))

    print("=" * 80)
    print("Check ESM2 output files")
    print("=" * 80)
    print(f"Feature dir : {FEATURE_DIR}")
    print(f"PT files    : {len(pt_files)}")
    print("=" * 80)

    bad_files = []
    lengths = []

    for pt_path in pt_files:
        try:
            data = torch.load(pt_path, map_location="cpu")

            seq = data["sequence"]
            label = data["label"]
            emb = data["esm2_embedding"]

            seq_len = len(seq)
            label_len = label.shape[0]
            emb_len = emb.shape[0]
            emb_dim = emb.shape[1]

            lengths.append(seq_len)

            problems = []

            if seq_len != label_len:
                problems.append(f"seq_len != label_len: {seq_len} vs {label_len}")

            if seq_len != emb_len:
                problems.append(f"seq_len != emb_len: {seq_len} vs {emb_len}")

            if emb_dim != EXPECTED_DIM:
                problems.append(f"emb_dim != {EXPECTED_DIM}: {emb_dim}")

            if torch.isnan(emb.float()).any():
                problems.append("embedding contains NaN")

            if torch.isinf(emb.float()).any():
                problems.append("embedding contains Inf")

            if problems:
                bad_files.append((pt_path.name, problems))

        except Exception as e:
            bad_files.append((pt_path.name, [f"load error: {e}"]))

    print(f"Total checked : {len(pt_files)}")
    print(f"Bad files     : {len(bad_files)}")

    if lengths:
        print(f"Min length    : {min(lengths)}")
        print(f"Max length    : {max(lengths)}")
        print(f"Num > 1022    : {sum(x > 1022 for x in lengths)}")

    if bad_files:
        print("\nBad file details:")
        for name, problems in bad_files[:30]:
            print(name, "=>", "; ".join(problems))
    else:
        print("\nAll files are valid.")

    print("=" * 80)


if __name__ == "__main__":
    main()