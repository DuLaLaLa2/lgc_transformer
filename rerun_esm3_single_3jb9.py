import os

# 必须放在 import torch 之前
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import gc
from pathlib import Path

import numpy as np
import torch

from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig


# =====================================================
# 0. 手动配置
# =====================================================

ESM3_MODEL_PATH = Path("/root/autodl-tmp/models/esm3-sm-open-v1")

ESM2_PT_PATH = Path(
    "/myproj/features/esm2_3b/RNA-161_Test/0121_Q8JUX6.pt"
)

COORD_OUT_PATH = Path(
    "/myproj/features/esm3_coords/RNA-161_Test/0121_Q8JUX6.pt"
)

PDB_OUT_PATH = Path(
    "/myproj/features/esm3_pdb/RNA-161_Test/0121_Q8JUX6.pdb"
)

# 先用 4，若还 OOM 改成 2 或 1
NUM_STEPS = 4

# 如果 GPU 仍然 OOM，可以改 True 用 CPU 跑，但会很慢
FORCE_CPU = True

SAVE_PDB = True


# =====================================================
# 1. ESM3 本地加载 patch
# =====================================================

def patch_esm3_snapshot_download():
    import esm.utils.constants.esm3 as C

    def local_snapshot_download(repo_id, *args, **kwargs):
        print(f"[Patch] snapshot_download({repo_id}) -> {ESM3_MODEL_PATH}")
        return str(ESM3_MODEL_PATH)

    C.snapshot_download = local_snapshot_download


# def load_esm3_model(device):
#     if not ESM3_MODEL_PATH.exists():
#         raise FileNotFoundError(f"ESM3 model path not found: {ESM3_MODEL_PATH}")

#     if not (ESM3_MODEL_PATH / "data").exists():
#         raise FileNotFoundError(f"Missing data directory: {ESM3_MODEL_PATH / 'data'}")

#     patch_esm3_snapshot_download()

#     print("Loading ESM3...")
#     print(f"Target device: {device}")
#     # 关键修改：
#     # 直接告诉 ESM3 从一开始就加载到目标设备，
#     # 不要让 from_pretrained() 自己判断 CUDA。
#     model = ESM3.from_pretrained(
#         "esm3-sm-open-v1",
#         device=device,
#     )

#     # CPU 推理时统一使用 FP32。
#     # 防止权重仍然残留 BF16。
#     if device.type == "cpu":
#         model = model.float()

#     model.eval()

#     first_param = next(model.parameters())

#     print("Loaded ESM3 successfully.")
#     print(f"Model device: {first_param.device}")
#     print(f"Model dtype : {first_param.dtype}")

#     return model

def load_esm3_model(device):
    if not ESM3_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"ESM3 model path not found: {ESM3_MODEL_PATH}"
        )

    if not (ESM3_MODEL_PATH / "data").exists():
        raise FileNotFoundError(
            f"Missing data directory: {ESM3_MODEL_PATH / 'data'}"
        )

    patch_esm3_snapshot_download()

    # =====================================================
    # 关键：字符串 -> torch.device
    # =====================================================
    target_device = torch.device(device)

    print("Loading ESM3...")
    print(f"Target device: {target_device}")
    print(f"Device type  : {type(target_device)}")

    # =====================================================
    # 明确传入 torch.device，而不是字符串
    # =====================================================
    model = ESM3.from_pretrained(
        "esm3-sm-open-v1",
        device=target_device,
    )

    # =====================================================
    # CPU 推理统一使用 FP32
    # 避免 Float32 / BFloat16 dtype 冲突
    # =====================================================
    if target_device.type == "cpu":
        print("Converting ESM3 model to FP32 for CPU inference...")
        model = model.float()

    model.eval()

    first_param = next(model.parameters())

    print("Loaded ESM3 successfully.")
    print(f"Model device: {first_param.device}")
    print(f"Model dtype : {first_param.dtype}")

    return model

def clean_sequence(seq):
    valid = set("ACDEFGHIKLMNPQRSTVWYX")
    seq = seq.replace(" ", "").replace("\n", "").upper()
    seq = "".join([aa if aa in valid else "X" for aa in seq])
    return seq


@torch.inference_mode()
def predict_structure(model, sequence):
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


def main():
    print("=" * 80)
    print("Rerun ESM3 for single long sequence: 3jb9_A")
    print("=" * 80)
    print(f"ESM2 PT path    : {ESM2_PT_PATH}")
    print(f"Coord out path  : {COORD_OUT_PATH}")
    print(f"PDB out path    : {PDB_OUT_PATH}")
    print(f"NUM_STEPS       : {NUM_STEPS}")
    print("=" * 80)

    if not ESM2_PT_PATH.exists():
        raise FileNotFoundError(f"ESM2 feature file not found: {ESM2_PT_PATH}")

    COORD_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PDB_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    device = "cpu" if FORCE_CPU else ("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        torch.cuda.empty_cache()

    gc.collect()

    esm2_data = torch.load(ESM2_PT_PATH, map_location="cpu")

    seq_id = esm2_data.get("id", "3jb9_A")
    sequence = clean_sequence(esm2_data["sequence"])
    seq_len = len(sequence)

    print(f"Sequence ID     : {seq_id}")
    print(f"Sequence length : {seq_len}")

    model = load_esm3_model(device)

    if device == "cuda":
        torch.cuda.empty_cache()

    gc.collect()

    print("Predicting ESM3 structure...")

    atom37, ca_coords, pdb_string = predict_structure(
        model=model,
        sequence=sequence,
    )

    print("atom37 shape:", atom37.shape)
    print("ca_coords shape:", ca_coords.shape)

    if atom37.shape[0] != seq_len:
        raise ValueError(f"atom37 length mismatch: {atom37.shape[0]} vs {seq_len}")

    if ca_coords.shape[0] != seq_len:
        raise ValueError(f"ca_coords length mismatch: {ca_coords.shape[0]} vs {seq_len}")

    ca_tensor = torch.tensor(ca_coords, dtype=torch.float32)
    atom37_tensor = torch.tensor(atom37, dtype=torch.float32)
    coord_mask = torch.isfinite(ca_tensor).all(dim=-1)

    save_data = {
        "id": seq_id,
        "original_id": esm2_data.get("original_id", seq_id),
        "file_index": esm2_data.get("file_index", "0092"),
        "file_name": ESM2_PT_PATH.name,

        "sequence": sequence,
        "length": seq_len,

        "ca_coords": ca_tensor,       # [L, 3]
        "atom37": atom37_tensor,      # [L, 37, 3]
        "coord_mask": coord_mask,     # [L]

        "label": esm2_data.get("label", None),
        "raw_label": esm2_data.get("raw_label", None),

        "esm3_model": str(ESM3_MODEL_PATH),
        "num_steps": NUM_STEPS,
        "source_esm2_file": str(ESM2_PT_PATH),
        "dataset_name": "RNA-161_Test",
        "rerun_reason": "previous CUDA OOM",
    }

    torch.save(save_data, COORD_OUT_PATH)

    if SAVE_PDB:
        with open(PDB_OUT_PATH, "w", encoding="utf-8") as f:
            f.write(pdb_string)

    print("=" * 80)
    print("Saved successfully")
    print("=" * 80)
    print(f"Coord PT: {COORD_OUT_PATH}")
    print(f"PDB     : {PDB_OUT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()