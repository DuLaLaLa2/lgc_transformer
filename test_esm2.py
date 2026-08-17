import torch
import transformers

from transformers import EsmModel, EsmTokenizer


# =====================================================
# 1. 修改为你的本地 ESM2 模型路径
# =====================================================

MODEL_PATH = r"/root/autodl-tmp/models/esm2_t36_3B_UR50D"


# =====================================================
# 2. 环境信息
# =====================================================

print("=" * 60)
print("Environment")
print("=" * 60)

print("PyTorch:", torch.__version__)
print("Transformers:", transformers.__version__)
print("CUDA version:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =====================================================
# 3. 加载 tokenizer
# =====================================================

print("\nLoading tokenizer...")

tokenizer = EsmTokenizer.from_pretrained(
    MODEL_PATH
)

print("Tokenizer OK")


# =====================================================
# 4. 加载模型
#
# 关键：
# 不使用 device_map
# 不使用 low_cpu_mem_usage=True
# =====================================================

print("\nLoading ESM model...")

model = EsmModel.from_pretrained(
    MODEL_PATH,
    low_cpu_mem_usage=False,
)

print("Model loaded")


# =====================================================
# 5. 检查 meta tensor
# =====================================================

meta_params = []

for name, param in model.named_parameters():
    if param.device.type == "meta":
        meta_params.append(
            (name, tuple(param.shape))
        )

print("\nMeta parameter count:", len(meta_params))

if meta_params:
    print("\nFound meta parameters:")

    for name, shape in meta_params[:30]:
        print(name, shape)

    raise RuntimeError(
        "Model still contains meta parameters. "
        "The pretrained checkpoint may not have been loaded correctly."
    )

print("No meta parameters found.")


# =====================================================
# 6. 移动到 GPU
# =====================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nMoving model to:", device)

model = model.to(device)

model.eval()

print(
    "Model device:",
    next(model.parameters()).device
)


# =====================================================
# 7. 简单测试
# =====================================================

sequence = "MKTAYIAKQRQISFVKSHFSRQDILD"

inputs = tokenizer(
    sequence,
    return_tensors="pt",
    add_special_tokens=True
)

inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}


with torch.inference_mode():

    outputs = model(**inputs)

    hidden = outputs.last_hidden_state


print("\nOutput shape:", hidden.shape)

# 去掉 BOS/EOS
residue_features = hidden[
    0,
    1:1 + len(sequence)
]

print(
    "Residue feature shape:",
    residue_features.shape
)

print(
    "Finite:",
    torch.isfinite(residue_features).all().item()
)

print("\nESM test successful.")