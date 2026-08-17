import os
import torch
from transformers import AutoTokenizer, AutoModel

# =====================================================
# 1. 本地 ESM2 3B 模型路径
# =====================================================
ESM2_MODEL_PATH = "/root/autodl-tmp/models/esm2_t36_3B_UR50D"
# models/esm2_t36_3B_UR50D
# /root/autodl-tmp/models/esm2_t36_3B_UR50D

# 如果你的服务器不能访问 Hugging Face，强制离线加载
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

# =====================================================
# 2. 测试序列
# =====================================================
sequence = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"

# =====================================================
# 3. 设备设置
# =====================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# =====================================================
# 4. 加载 tokenizer 和模型
# =====================================================
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(
    ESM2_MODEL_PATH,
    local_files_only=True,
)

print("Loading ESM2 3B model...")
model = AutoModel.from_pretrained(
    ESM2_MODEL_PATH,
    local_files_only=True,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    low_cpu_mem_usage=True,
)

model = model.to(device)
model.eval()

# =====================================================
# 5. 编码序列
# =====================================================
inputs = tokenizer(
    sequence,
    return_tensors="pt",
    add_special_tokens=True,
    truncation=False,
)

inputs = {k: v.to(device) for k, v in inputs.items()}

print("Input token shape:", inputs["input_ids"].shape)

# =====================================================
# 6. 前向推理，提取残基级特征
# =====================================================
with torch.inference_mode():
    if device == "cuda":
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(**inputs)
    else:
        outputs = model(**inputs)

# outputs.last_hidden_state: [1, L + special_tokens, 2560]
hidden = outputs.last_hidden_state[0]

# 去掉特殊 token，只保留氨基酸残基位置
residue_features = hidden[1: 1 + len(sequence), :].detach().cpu()

print("Sequence length:", len(sequence))
print("Residue feature shape:", residue_features.shape)

# =====================================================
# 7. 保存测试结果
# =====================================================
save_data = {
    "sequence": sequence,
    "esm2_embedding": residue_features.half(),
    "model": ESM2_MODEL_PATH,
}

torch.save(save_data, "myproject_3D-SRPE/test_esm2_feature.pt")

print("Saved to test_esm2_feature.pt")