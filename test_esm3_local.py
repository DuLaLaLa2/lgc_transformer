import os
from pathlib import Path

import numpy as np
import torch

from esm.models.esm3 import ESM3
from esm.sdk.api import ESMProtein, GenerationConfig


# =====================================================
# 0. 手动配置区域
# =====================================================

# ESM3 本地模型路径
ESM3_MODEL_PATH = Path("/root/autodl-tmp/models/esm3-sm-open-v1")

# 输出目录
OUT_DIR = Path("/root/autodl-tmp/myproject_3D-SRPE/features/esm3_test")

# 测试序列
TEST_ID = "test_protein"

TEST_SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"

# 结构生成步数
# 先用 8 测试能不能跑通。
# 后续正式跑批量时再根据速度和效果调整。
NUM_STEPS = 8

# 是否强制离线
FORCE_OFFLINE = True


# =====================================================
# 1. 工具函数
# =====================================================

def clean_sequence(seq):
    valid = set("ACDEFGHIKLMNPQRSTVWYX")
    seq = seq.replace(" ", "").replace("\n", "").upper()
    seq = "".join([aa if aa in valid else "X" for aa in seq])
    return seq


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
    """
    注意：
    ESM3 SDK 不接受普通本地目录路径：
        ESM3.from_pretrained("/xxx/esm3-sm-open-v1")

    正确做法：
        1. patch snapshot_download
        2. 仍然使用注册名 esm3-sm-open-v1
    """
    if not ESM3_MODEL_PATH.exists():
        raise FileNotFoundError(f"ESM3 model path not found: {ESM3_MODEL_PATH}")

    data_dir = ESM3_MODEL_PATH / "data"
    if not data_dir.exists():
        raise FileNotFoundError(
            f"ESM3 local model directory seems incomplete. "
            f"Missing data directory: {data_dir}"
        )

    print(f"Using local ESM3 directory: {ESM3_MODEL_PATH}")
    print("Patching ESM3 snapshot_download...")

    patch_esm3_snapshot_download()

    print("Loading ESM3 with registry name: esm3-sm-open-v1")

    patch_esm3_snapshot_download()
    model = ESM3.from_pretrained("esm3-sm-open-v1")
    model = model.to(device)
    model.eval()

    print("Loaded ESM3 successfully.")

    return model


@torch.inference_mode()
def predict_structure_with_esm3(model, sequence, device):
    sequence = clean_sequence(sequence)

    protein = ESMProtein(sequence=sequence)

    print(f"Input sequence length: {len(sequence)}")
    print("Generating structure with ESM3...")

    folded_protein = model.generate(
        protein,
        GenerationConfig(
            track="structure",
            num_steps=NUM_STEPS,
            temperature=0.0,
        ),
    )

    print("Converting prediction to ProteinChain...")

    chain = folded_protein.to_protein_chain()

    atom37 = np.asarray(chain.atom37_positions)  # [L, 37, 3]
    ca_coords = atom37[:, 1, :]                  # [L, 3], C-alpha

    pdb_string = chain.to_pdb_string()

    return {
        "sequence": sequence,
        "atom37": atom37,
        "ca_coords": ca_coords,
        "pdb_string": pdb_string,
    }


def main():
    if FORCE_OFFLINE:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 80)
    print("ESM3 Local Structure Prediction Test")
    print("=" * 80)
    print(f"Device          : {device}")
    print(f"ESM3 model path : {ESM3_MODEL_PATH}")
    print(f"Output dir      : {OUT_DIR}")
    print(f"Test ID         : {TEST_ID}")
    print(f"Test seq length : {len(TEST_SEQUENCE)}")
    print("=" * 80)

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = load_esm3_model(device)

    result = predict_structure_with_esm3(
        model=model,
        sequence=TEST_SEQUENCE,
        device=device,
    )

    sequence = result["sequence"]
    atom37 = result["atom37"]
    ca_coords = result["ca_coords"]
    pdb_string = result["pdb_string"]

    print("atom37 shape:", atom37.shape)
    print("C-alpha coords shape:", ca_coords.shape)

    if atom37.shape[0] != len(sequence):
        raise ValueError(
            f"Length mismatch: sequence={len(sequence)}, atom37={atom37.shape[0]}"
        )

    if ca_coords.shape[0] != len(sequence):
        raise ValueError(
            f"Length mismatch: sequence={len(sequence)}, ca_coords={ca_coords.shape[0]}"
        )

    ca_tensor = torch.tensor(ca_coords, dtype=torch.float32)
    atom37_tensor = torch.tensor(atom37, dtype=torch.float32)

    coord_mask = torch.isfinite(ca_tensor).all(dim=-1)

    save_data = {
        "id": TEST_ID,
        "sequence": sequence,
        "length": len(sequence),
        "atom37": atom37_tensor,       # [L, 37, 3]
        "ca_coords": ca_tensor,        # [L, 3]
        "coord_mask": coord_mask,      # [L]
        "model": str(ESM3_MODEL_PATH),
        "num_steps": NUM_STEPS,
    }

    pt_path = OUT_DIR / f"{TEST_ID}_esm3_coords.pt"
    pdb_path = OUT_DIR / f"{TEST_ID}.pdb"

    torch.save(save_data, pt_path)

    with open(pdb_path, "w", encoding="utf-8") as f:
        f.write(pdb_string)

    print("=" * 80)
    print("Saved files")
    print("=" * 80)
    print(f"PT  : {pt_path}")
    print(f"PDB : {pdb_path}")
    print("=" * 80)

    print("ESM3 test finished successfully.")


if __name__ == "__main__":
    main()