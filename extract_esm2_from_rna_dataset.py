import os
import re
import csv
import shutil
from pathlib import Path

import torch
from tqdm import tqdm
# from transformers import AutoTokenizer, AutoModel
from transformers import EsmTokenizer, EsmModel

# =====================================================
# 0. 手动配置区域：你主要改这里
# =====================================================

# 选择当前要处理的数据集：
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
PROJECT_DIR = Path("/myproj")
DATA_DIR  = Path("/root/autodl-tmp")
# ESM2 3B 本地模型路径
ESM2_MODEL_PATH = Path("/root/autodl-tmp/models/esm2_t36_3B_UR50D")

# 原始数据路径
DATASET_CONFIG = {
    "RNA-495_Train": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA-495_Train.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA-495_Train",
    },
    "RNA-117_Test": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA-117_Test.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA-117_Test",
    },
    "RNA-161_Test": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA-161_Test.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA-161_Test",
    },
    "RNA-157_Test": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA-157_Test.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA-157_Test",
    },
    "RNA_Train": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA_Train.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA_Train",
    },
    "RNA_Valid": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA_Valid.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA_Valid",
    },
    "RNA_Test": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA_Test.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA_Test",
    },
    "RNA-216-RNAdetector_Train": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA-216-RNAdetector_Train.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA-216-RNAdetector_Train",
    },
    "RNA-105-RNAdetector_Valid": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA-105-RNAdetector_Valid.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA-105-RNAdetector_Valid",
    },
    "RNA-432-RNAdetector_Train": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA-432-RNAdetector_Train.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA-432-RNAdetector_Train",
    },
    "RNA-210-RNAdetector_Valid": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA-210-RNAdetector_Valid.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA-210-RNAdetector_Valid",
    },
    "RNA-412-RNAdetector_Test": {
        "input_file": PROJECT_DIR / "raw_data" / "RNA-412-RNAdetector_Test.txt",
        "out_dir": DATA_DIR / "features" / "esm2_3b" / "RNA-412-RNAdetector_Test",
    }

}

# ESM2 最大序列长度
MAX_LEN = 1022
WINDOW_STRIDE = 900

# 是否清空旧输出目录
# 第一次正式跑建议 True；
# 后续断点续跑建议 False。
CLEAR_OLD_OUTPUT = False

# 是否强制离线加载
FORCE_OFFLINE = True


# =====================================================
# 1. 工具函数
# =====================================================

def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def clean_sequence(seq):
    """
    保留标准氨基酸和 X。
    其他字符统一替换为 X。
    """
    valid = set("ACDEFGHIKLMNPQRSTVWYX")
    seq = seq.replace(" ", "").replace("\n", "").upper()
    seq = "".join([aa if aa in valid else "X" for aa in seq])
    return seq


def read_rna_binding_dataset(txt_path):
    """
    适配你的数据格式：

    训练集：
        >3pla_L
        ASYVK...
        000...   <-- 只保存这一行，也就是第三行 label
        000...   <-- 不保存

    测试集：
        >5dv7_C
        MNAL...
        010...   <-- 只保存这一行，也就是第三行 label

    返回：
        records = [
            {
                "id": str,
                "sequence": str,
                "label": str,
                "num_label_lines": int
            }
        ]
    """
    txt_path = Path(txt_path)

    if not txt_path.exists():
        raise FileNotFoundError(f"Input file not found: {txt_path}")

    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    records = []
    i = 0

    while i < len(lines):
        if not lines[i].startswith(">"):
            raise ValueError(
                f"Expected header line starting with '>', but got: {lines[i]}"
            )

        seq_id = lines[i][1:].split()[0]
        i += 1

        if i >= len(lines):
            raise ValueError(f"Missing sequence after header: {seq_id}")

        sequence = lines[i].strip().upper()
        i += 1

        label_lines = []
        while i < len(lines) and not lines[i].startswith(">"):
            label_lines.append(lines[i].strip())
            i += 1

        if len(label_lines) == 0:
            raise ValueError(f"No label found for sequence: {seq_id}")

        # 只保存第三行 label，也就是序列下面的第一行标签
        primary_label = label_lines[0]

        records.append(
            {
                "id": seq_id,
                "sequence": sequence,
                "label": primary_label,
                "num_label_lines": len(label_lines),
            }
        )

    return records


def validate_record(record):
    seq = record["sequence"]
    label = record["label"]

    problems = []

    if len(seq) == 0:
        problems.append("empty sequence")

    if len(label) != len(seq):
        problems.append(
            f"label length mismatch: seq={len(seq)}, label={len(label)}"
        )

    invalid_chars = set(label) - set("01")
    if invalid_chars:
        problems.append(
            f"label contains invalid chars: {invalid_chars}"
        )

    return problems


@torch.inference_mode()
def extract_esm2_feature_single_window(model, tokenizer, sequence, device):
    """
    提取单个窗口的 ESM2 特征。
    sequence 长度必须 <= MAX_LEN。
    返回:
        residue_features: Tensor[L, 2560]
    """
    inputs = tokenizer(
        sequence,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=False,
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    if device == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(**inputs)
    else:
        outputs = model(**inputs)

    hidden = outputs.last_hidden_state[0]

    residue_features = hidden[1: 1 + len(sequence), :].detach().cpu()

    if residue_features.shape[0] != len(sequence):
        raise ValueError(
            f"Length mismatch: sequence={len(sequence)}, "
            f"feature={residue_features.shape[0]}"
        )

    return residue_features


@torch.inference_mode()
def extract_esm2_feature_sliding_window(
    model,
    tokenizer,
    sequence,
    device,
    max_len=1022,
    stride=900,
):
    """
    对长序列使用滑动窗口提取 ESM2 特征。

    参数：
        max_len: 每个窗口最大长度
        stride : 滑动步长，建议小于 max_len，让窗口之间有重叠

    返回：
        final_features: Tensor[L, 2560]
    """
    seq_len = len(sequence)

    # 短序列直接提取
    if seq_len <= max_len:
        return extract_esm2_feature_single_window(
            model=model,
            tokenizer=tokenizer,
            sequence=sequence,
            device=device,
        )

    hidden_size = model.config.hidden_size

    feature_sum = torch.zeros(seq_len, hidden_size, dtype=torch.float32)
    feature_count = torch.zeros(seq_len, 1, dtype=torch.float32)

    start = 0
    window_id = 0

    while start < seq_len:
        end = min(start + max_len, seq_len)
        window_seq = sequence[start:end]

        print(
            f"  Long sequence window {window_id}: "
            f"start={start}, end={end}, length={len(window_seq)}"
        )

        window_feature = extract_esm2_feature_single_window(
            model=model,
            tokenizer=tokenizer,
            sequence=window_seq,
            device=device,
        ).float()

        feature_sum[start:end] += window_feature
        feature_count[start:end] += 1.0

        if end == seq_len:
            break

        start += stride
        window_id += 1

    if torch.any(feature_count == 0):
        raise RuntimeError("Some residues were not covered by sliding windows.")

    final_features = feature_sum / feature_count

    return final_features


def write_manifest(manifest_path, manifest_rows):
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file_index",
                "original_id",
                "file_name",
                "sequence_length",
                "num_label_lines_in_source",
                "status",
                "message",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)


# =====================================================
# 2. 主函数
# =====================================================

def main():
    if DATASET_NAME not in DATASET_CONFIG:
        raise ValueError(
            f"Unknown DATASET_NAME: {DATASET_NAME}. "
            f"Available: {list(DATASET_CONFIG.keys())}"
        )

    input_file = DATASET_CONFIG[DATASET_NAME]["input_file"]
    out_dir = DATASET_CONFIG[DATASET_NAME]["out_dir"]

    print("=" * 80)
    print("ESM2 3B Residue Feature Extraction")
    print("=" * 80)
    print(f"Dataset name : {DATASET_NAME}")
    print(f"Input file   : {input_file}")
    print(f"Model path   : {ESM2_MODEL_PATH}")
    print(f"Output dir   : {out_dir}")
    print(f"Max length   : {MAX_LEN}")
    print("=" * 80)

    if FORCE_OFFLINE:
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"

    if not ESM2_MODEL_PATH.exists():
        raise FileNotFoundError(f"ESM2 model path not found: {ESM2_MODEL_PATH}")

    if CLEAR_OLD_OUTPUT and out_dir.exists():
        print(f"Clearing old output directory: {out_dir}")
        shutil.rmtree(out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"Reading dataset: {input_file}")
    records = read_rna_binding_dataset(input_file)
    print(f"Loaded records: {len(records)}")

    print("Checking data format...")
    bad_records = {}

    for record in records:
        problems = validate_record(record)
        if problems:
            bad_records[record["id"]] = problems

    if bad_records:
        bad_path = out_dir / "bad_records.txt"
        with open(bad_path, "w", encoding="utf-8") as f:
            for sid, problems in bad_records.items():
                f.write(f"{sid}\t{'; '.join(problems)}\n")

        print(f"Found bad records: {len(bad_records)}")
        print(f"Bad records saved to: {bad_path}")
        print("Bad records will be skipped.")

    # print("Loading tokenizer...")
    # tokenizer = AutoTokenizer.from_pretrained(
    #     str(ESM2_MODEL_PATH),
    #     local_files_only=True,
    # )

    # print("Loading ESM2 3B model...")
    # model = AutoModel.from_pretrained(
    #     str(ESM2_MODEL_PATH),
    #     local_files_only=True,
    #     torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    #     low_cpu_mem_usage=True,
    # )

    # model = model.to(device)
    # model.eval()

    print("Loading tokenizer...")
    tokenizer = EsmTokenizer.from_pretrained(
        str(ESM2_MODEL_PATH),
        local_files_only=True,
    )
    print("Tokenizer OK")

    print("Loading ESM2 3B model...")
    model = EsmModel.from_pretrained(
        str(ESM2_MODEL_PATH),
        local_files_only=True,
        low_cpu_mem_usage=False,
        add_pooling_layer=False,
    )

    print("Model loaded")

    # =====================================================
    # 检查是否存在 meta tensor
    # =====================================================

    meta_params = [
        name
        for name, param in model.named_parameters()
        if param.device.type == "meta"
    ]

    print(f"Meta parameter count: {len(meta_params)}")

    if meta_params:
        print("Found meta parameters:")

        for name in meta_params[:20]:
            print(f"  {name}")

        raise RuntimeError(
            "ESM2 model still contains meta parameters; "
            "checkpoint was not fully materialized."
        )

    print("No meta parameters found.")

# =====================================================
# 移动到 GPU
# =====================================================

    print(f"Moving model to: {device}")

    model = model.to(device)
    model.eval()

    print(
        f"Model device: "
        f"{next(model.parameters()).device}"
    )


    skipped = []
    saved_count = 0
    exists_count = 0

    for idx, record in enumerate(tqdm(records, desc="Extracting ESM2 features"), start=1):
        seq_id = record["id"]
        seq_id_safe = safe_name(seq_id)

        # 文件名前加序号，避免 Windows 大小写不敏感导致冲突
        file_prefix = f"{idx:04d}"
        file_name = f"{file_prefix}_{seq_id_safe}.pt"
        save_path = out_dir / file_name

        sequence = clean_sequence(record["sequence"])
        label = record["label"]

        base_manifest = {
            "file_index": file_prefix,
            "original_id": seq_id,
            "file_name": file_name,
            "sequence_length": len(sequence),
            "num_label_lines_in_source": record["num_label_lines"],
        }

        if seq_id in bad_records:
            msg = "; ".join(bad_records[seq_id])
            skipped.append((seq_id, msg))

            manifest_rows.append(
                {
                    **base_manifest,
                    "status": "skipped",
                    "message": msg,
                }
            )
            continue

        if len(sequence) > MAX_LEN:
            print(
                f"[Long sequence] {seq_id}: length={len(sequence)}, "
                f"use sliding window."
            )

        # 支持断点续跑
        if save_path.exists():
            exists_count += 1

            manifest_rows.append(
                {
                    **base_manifest,
                    "status": "exists",
                    "message": "file already exists",
                }
            )
            continue

        try:
            residue_features = extract_esm2_feature_sliding_window(
                model=model,
                tokenizer=tokenizer,
                sequence=sequence,
                device=device,
                max_len=MAX_LEN,
                stride=WINDOW_STRIDE,
                )

            label_tensor = torch.tensor(
                [int(x) for x in label],
                dtype=torch.long,
            )

            save_data = {
                # ID 信息
                "file_index": file_prefix,
                "id": seq_id,
                "original_id": seq_id,
                "file_name": file_name,

                # 序列
                "sequence": sequence,
                "length": len(sequence),

                # ESM2 残基特征
                "esm2_embedding": residue_features.half(),  # [L, 2560]
                "embedding_shape": tuple(residue_features.shape),

                # 只保存第三行 label
                "label": label_tensor,       # [L]
                "raw_label": label,          # str, length = L
                "label_source": "third_line_after_header",

                # 元信息
                "model": str(ESM2_MODEL_PATH),
                "source_file": str(input_file),
                "dataset_name": DATASET_NAME,
                "num_label_lines_in_source": record["num_label_lines"],
            }

            torch.save(save_data, save_path)
            saved_count += 1

            manifest_rows.append(
                {
                    **base_manifest,
                    "status": "saved",
                    "message": "ok",
                }
            )

        except RuntimeError as e:
            msg = f"RuntimeError: {str(e)[:300]}"
            skipped.append((seq_id, msg))

            manifest_rows.append(
                {
                    **base_manifest,
                    "status": "skipped",
                    "message": msg,
                }
            )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as e:
            msg = f"Error: {str(e)[:300]}"
            skipped.append((seq_id, msg))

            manifest_rows.append(
                {
                    **base_manifest,
                    "status": "skipped",
                    "message": msg,
                }
            )

    if skipped:
        skipped_path = out_dir / "skipped_esm2.txt"
        with open(skipped_path, "w", encoding="utf-8") as f:
            for sid, reason in skipped:
                f.write(f"{sid}\t{reason}\n")

        print(f"Skipped records saved to: {skipped_path}")

    manifest_path = out_dir / "manifest.csv"
    write_manifest(manifest_path, manifest_rows)

    print("=" * 80)
    print("Finished")
    print("=" * 80)
    print(f"Dataset       : {DATASET_NAME}")
    print(f"Saved files   : {saved_count}")
    print(f"Existing files: {exists_count}")
    print(f"Skipped files : {len(skipped)}")
    print(f"Output dir    : {out_dir}")
    print(f"Manifest      : {manifest_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()