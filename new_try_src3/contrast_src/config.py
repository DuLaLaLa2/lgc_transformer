from pathlib import Path


# ============================================================
# 数据路径：默认适配 AutoDL 已划分好的 merged 特征目录
# ============================================================
DATA_ROOT = Path("/root/autodl-tmp/features/merged")
TRAIN_DIR = DATA_ROOT / "RNA_Train"
VALID_DIR = DATA_ROOT / "RNA_Valid"
TEST_DIR = DATA_ROOT / "RNA_Test"

# ============================================================
# 输出与缓存
# ============================================================
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results"
CACHE_DIR = Path(__file__).resolve().parents[1] / "cache"

# ============================================================
# Baseline backbone 参数，保持 ESM2 + LGC + Transformer 不变
# ============================================================
INPUT_DIM = 2560
HIDDEN_DIM = 512
NUM_LAYERS = 4
NUM_HEADS = 8
FFN_DIM = 2048
DROPOUT = 0.1
SDE_DIM = 16
CUTOFF = 30.0
K_NEIGHBORS = 16

# ============================================================
# 训练参数：延续 baseline 训练策略
# ============================================================
SEED = 42
EPOCHS = 80
PATIENCE = 15
BATCH_SIZE = 2
ACCUM_STEPS = 4
LR = 1e-4
WEIGHT_DECAY = 1e-2
MAX_GRAD_NORM = 1.0
USE_AMP = True
NUM_WORKERS = 2
VAL_RATIO = 0.1

# ============================================================
# RNA-binding-specific contrastive learning
# ============================================================
CONTRASTIVE_MODE = "hardneg"
# 可选：
# "none"    : 完全关闭对比学习，等价于原始 baseline
# "supcon"  : 普通 RNA-binding supervised contrastive learning
# "hardneg" : 加入结构 hard-negative sampling

CONTRAST_WEIGHT = 0.1
CONTRAST_TEMPERATURE = 0.1

# Projection head 只用于训练期对比学习，不替代 classifier 输入 h
PROJECTION_HIDDEN_DIM = 128
PROJECTION_DIM = 64
PROJECTION_DROPOUT = 0.1

# 只对采样后的 residue 子集计算相似度矩阵，避免长序列显存爆炸
MAX_POSITIVE_SAMPLES = 128
MAX_NEGATIVE_SAMPLES = 256
MAX_CONTRASTIVE_SAMPLES = 384

# Hard negative：非结合残基到最近结合残基 Cα 距离不超过 10 Å
HARD_NEGATIVE_DISTANCE = 10.0
HARD_NEGATIVE_RATIO = 0.5

