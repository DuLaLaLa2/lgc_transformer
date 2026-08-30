import os
import csv
import shutil
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig


# =====================================================
# 0. 手动配置区域：主要改这里
# =====================================================

# 建议先跑 RNA-117_Test，确认没问题后再改成 RNA-495_Train
# 可选：
#   "RNA-495_Train"
#   "RNA-117_Test"

#   "RNA-545_Train"
#   "RNA-161_Test"

#   "RNA-663_Train"
#   "RNA-157_Test"

#   "RNA_Train"
#   "RNA_Valid"
#   "RNA_Test"

#   "RNA-216-RNAdetector_Train"
#   "RNA-105-RNAdetector_Valid"
#   "RNA-432-RNAdetector_Train"
#   "RNA-210-RNAdetector_Valid"
#   "RNA-412-RNAdetector_Test"

DATASET_NAME = "RNA-157_Test"  # <-- 修改这里选择数据集

# 项目根目录
PROJECT_DIR = Path("/root/autodl-tmp")

# ESM3 本地模型目录
ESM3_MODEL_PATH = Path("/root/autodl-tmp/models/esm3-sm-open-v1")

# ESM2 特征目录：从这里读取 sequence 和 id
ESM2_FEATURE_DIR = PROJECT_DIR / "features" / "esm2_3b" / DATASET_NAME

# ESM3 坐标输出目录
ESM3_COORD_OUT_DIR = PROJECT_DIR / "features" / "esm3_coords" / DATASET_NAME

# PDB 输出目录
ESM3_PDB_OUT_DIR = PROJECT_DIR / "features" / "esm3_pdb" / DATASET_NAME

# 是否保存 PDB
SAVE_PDB = True

# 是否清空旧输出目录
# 第一次正式跑可以设为 True；
# 后续断点续跑建议设为 False。
CLEAR_OLD_OUTPUT = False

# 是否强制离线
FORCE_OFFLINE = True

# ESM3 结构生成步数
# 先用 8，速度快，能跑通。
# 后续如果想提高结构质量，可以尝试 16 或 32。
NUM_STEPS = 8 # ESM3 生成结构时的迭代次数

# 如果你担心超长序列显存爆，可以设置上限，例如 2048。
# 如果不想限制，设为 None。
MAX_LEN_FOR_ESM3 = None  # ESM3 处理的最大序列长度，None 表示不限制


# =====================================================
# 1. ESM3 本地加载 patch
# =====================================================

def patch_esm3_snapshot_download():
    """
    ESM3 SDK 内部会调用 snapshot_download("biohub/esm3-sm-open-v1")。
    由于服务器不能访问 Hugging Face，这里把它改成直接返回本地 ESM3 模型目录。
    """
    import esm.utils.constants.esm3 as C

    def local_snapshot_download(repo_id, *args, **kwargs):
        print(f"[Patch] snapshot_download({repo_id}) -> {ESM3_MODEL_PATH}")
        return str(ESM3_MODEL_PATH)

    C.snapshot_download = local_snapshot_download


def load_esm3_model(device):
    if not ESM3_MODEL_PATH.exists():
        raise FileNotFoundError(f"ESM3 model path not found: {ESM3_MODEL_PATH}")

    if not (ESM3_MODEL_PATH / "data").exists():
        raise FileNotFoundError(f"Missing data directory: {ESM3_MODEL_PATH / 'data'}")

    print(f"Using local ESM3 directory: {ESM3_MODEL_PATH}")
    print("Patching ESM3 snapshot_download...")
    patch_esm3_snapshot_download()

    print("Loading ESM3 with registry name: esm3-sm-open-v1")
    model = ESM3.from_pretrained("esm3-sm-open-v1")
    model = model.to(device)
    model.eval()

    print("Loaded ESM3 successfully.")
    return model


# =====================================================
# 2. 工具函数
# =====================================================

def write_manifest(manifest_path, manifest_rows):
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file_name",
                "original_id",
                "sequence_length",
                "coord_file",
                "pdb_file",
                "status",
                "message",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)


def clean_sequence(seq):
    valid = set("ACDEFGHIKLMNPQRSTVWYX")
    seq = seq.replace(" ", "").replace("\n", "").upper()
    seq = "".join([aa if aa in valid else "X" for aa in seq])
    return seq


@torch.inference_mode()
def predict_structure_with_esm3(model, sequence):
    sequence = clean_sequence(sequence)

    protein = ESMProtein(sequence=sequence)

    folded_protein = model.generate(
        protein,
        GenerationConfig(
            track="structure",
            num_steps=NUM_STEPS,
            temperature=0.0,
        ),
    )

    chain = folded_protein.to_protein_chain()

    atom37 = np.asarray(chain.atom37_positions)  # [L, 37, 3]
    ca_coords = atom37[:, 1, :]                  # [L, 3]
    pdb_string = chain.to_pdb_string()

    return atom37, ca_coords, pdb_string


# =====================================================
# 3. 主函数
# =====================================================

def main():
    if FORCE_OFFLINE:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    print("=" * 80)
    print("Batch ESM3 Coordinate Prediction")
    print("=" * 80)
    print(f"Dataset name       : {DATASET_NAME}")
    print(f"ESM2 feature dir   : {ESM2_FEATURE_DIR}")
    print(f"ESM3 model path    : {ESM3_MODEL_PATH}")
    print(f"Coord output dir   : {ESM3_COORD_OUT_DIR}")
    print(f"PDB output dir     : {ESM3_PDB_OUT_DIR}")
    print(f"NUM_STEPS          : {NUM_STEPS}")
    print(f"MAX_LEN_FOR_ESM3   : {MAX_LEN_FOR_ESM3}")
    print("=" * 80)

    if not ESM2_FEATURE_DIR.exists():
        raise FileNotFoundError(f"ESM2 feature dir not found: {ESM2_FEATURE_DIR}")

    if CLEAR_OLD_OUTPUT:
        if ESM3_COORD_OUT_DIR.exists():
            print(f"Clearing old coord output: {ESM3_COORD_OUT_DIR}")
            shutil.rmtree(ESM3_COORD_OUT_DIR)

        if ESM3_PDB_OUT_DIR.exists():
            print(f"Clearing old pdb output: {ESM3_PDB_OUT_DIR}")
            shutil.rmtree(ESM3_PDB_OUT_DIR)

    ESM3_COORD_OUT_DIR.mkdir(parents=True, exist_ok=True)
    ESM3_PDB_OUT_DIR.mkdir(parents=True, exist_ok=True)

    esm2_files = sorted(ESM2_FEATURE_DIR.glob("*.pt"))
    print(f"Found ESM2 feature files: {len(esm2_files)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = load_esm3_model(device)

    manifest_rows = []
    saved_count = 0
    exists_count = 0
    skipped_count = 0

    for esm2_path in tqdm(esm2_files, desc="Predicting ESM3 coords"):
        file_name = esm2_path.name
        stem = esm2_path.stem

        coord_path = ESM3_COORD_OUT_DIR / f"{stem}.pt"
        pdb_path = ESM3_PDB_OUT_DIR / f"{stem}.pdb"

        try:
            esm2_data = torch.load(esm2_path, map_location="cpu")

            seq_id = esm2_data.get("id", stem)
            sequence = esm2_data["sequence"]
            sequence = clean_sequence(sequence)
            seq_len = len(sequence)

            base_row = {
                "file_name": file_name,
                "original_id": seq_id,
                "sequence_length": seq_len,
                "coord_file": coord_path.name,
                "pdb_file": pdb_path.name if SAVE_PDB else "",
            }

            # 断点续跑
            if coord_path.exists():
                exists_count += 1
                manifest_rows.append(
                    {
                        **base_row,
                        "status": "exists",
                        "message": "coord file already exists",
                    }
                )
                continue

            if MAX_LEN_FOR_ESM3 is not None and seq_len > MAX_LEN_FOR_ESM3:
                msg = f"too long for ESM3 batch setting: {seq_len} > {MAX_LEN_FOR_ESM3}"
                skipped_count += 1
                manifest_rows.append(
                    {
                        **base_row,
                        "status": "skipped",
                        "message": msg,
                    }
                )
                continue

            print(f"\n[ESM3] Predicting {seq_id}, length={seq_len}")

            atom37, ca_coords, pdb_string = predict_structure_with_esm3(
                model=model,
                sequence=sequence,
            )

            if atom37.shape[0] != seq_len:
                raise ValueError(
                    f"atom37 length mismatch: seq={seq_len}, atom37={atom37.shape[0]}"
                )

            if ca_coords.shape[0] != seq_len:
                raise ValueError(
                    f"ca_coords length mismatch: seq={seq_len}, ca={ca_coords.shape[0]}"
                )

            ca_tensor = torch.tensor(ca_coords, dtype=torch.float32)
            atom37_tensor = torch.tensor(atom37, dtype=torch.float32)

            coord_mask = torch.isfinite(ca_tensor).all(dim=-1)

            save_data = {
                # ID 信息
                "id": seq_id,
                "original_id": esm2_data.get("original_id", seq_id),
                "file_index": esm2_data.get("file_index", None),
                "file_name": file_name,

                # 序列
                "sequence": sequence,
                "length": seq_len,

                # ESM3 坐标
                "ca_coords": ca_tensor,        # [L, 3]
                "atom37": atom37_tensor,       # [L, 37, 3]
                "coord_mask": coord_mask,      # [L]

                # 保留标签，方便后续合并或直接训练
                "label": esm2_data.get("label", None),
                "raw_label": esm2_data.get("raw_label", None),

                # 元信息
                "esm3_model": str(ESM3_MODEL_PATH),
                "num_steps": NUM_STEPS,
                "source_esm2_file": str(esm2_path),
                "dataset_name": DATASET_NAME,
            }

            torch.save(save_data, coord_path)

            if SAVE_PDB:
                with open(pdb_path, "w", encoding="utf-8") as f:
                    f.write(pdb_string)

            saved_count += 1

            manifest_rows.append(
                {
                    **base_row,
                    "status": "saved",
                    "message": "ok",
                }
            )

        except RuntimeError as e:
            skipped_count += 1
            msg = f"RuntimeError: {str(e)[:300]}"

            manifest_rows.append(
                {
                    "file_name": file_name,
                    "original_id": stem,
                    "sequence_length": "",
                    "coord_file": coord_path.name,
                    "pdb_file": pdb_path.name if SAVE_PDB else "",
                    "status": "skipped",
                    "message": msg,
                }
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            skipped_count += 1
            msg = f"Error: {str(e)[:300]}"

            manifest_rows.append(
                {
                    "file_name": file_name,
                    "original_id": stem,
                    "sequence_length": "",
                    "coord_file": coord_path.name,
                    "pdb_file": pdb_path.name if SAVE_PDB else "",
                    "status": "skipped",
                    "message": msg,
                }
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    manifest_path = ESM3_COORD_OUT_DIR / "manifest.csv"
    write_manifest(manifest_path, manifest_rows)

    print("=" * 80)
    print("Finished")
    print("=" * 80)
    print(f"Dataset        : {DATASET_NAME}")
    print(f"Saved files    : {saved_count}")
    print(f"Existing files : {exists_count}")
    print(f"Skipped files  : {skipped_count}")
    print(f"Coord out dir  : {ESM3_COORD_OUT_DIR}")
    print(f"PDB out dir    : {ESM3_PDB_OUT_DIR}")
    print(f"Manifest       : {manifest_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()