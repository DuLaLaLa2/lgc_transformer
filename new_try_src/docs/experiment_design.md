# 实验流程与位置编码设计

## 问题与公平比较范围

目标是蛋白质一侧、残基级 RNA 结合位点二分类。输入是冻结的 ESM2
残基嵌入和**不应来自同一 RNA 复合物结合态的**蛋白质坐标；输出是每个
可标注残基的结合概率。`new_try_src` 不使用 RNA 坐标、蛋白–RNA 距离、
接触图或复合物界面特征。

目前特征 `.pt` 文件包含 `esm2_embedding`、`ca_coords`、`coord_mask` 和
`label`，没有 pLDDT/RSA。代码会显式传入 `confidence_mask=0`，而不是以
零值伪装已知低置信度。因此当前版本只能验证关系注意力和坐标可用性门控；
pLDDT/RSA 残基 gate 是获得相应特征后的下一步 M2 实验。

## 实现的改进

原始 LGC + Transformer：`ESM2 -> 距离 RBF LGC -> 无相对位置的 Transformer`。
新模型：`ESM2 -> 相同类型 LGC -> 关系解耦 Transformer -> 可选残基 gate`。

对每层、每个 head，内容得分为

\[
c^h_{ij}=q_i^\top k_j/\sqrt{d_h}.
\]

序列偏置与几何偏置为

\[
b^{h}_{seq}(i,j)=E^h_{seq}[\operatorname{bucket}(j-i)],\qquad
b^{h}_{geo}(i,j)=\operatorname{MLP}_{geo}(r^{geo}_{ij})_h.
\]

在主模型 M1 中，每个 head 学习层内的二元软门控：

\[
[\alpha_h,\beta_h]=\operatorname{softmax}(u_h),\quad
s^h_{ij}=c^h_{ij}+\alpha_hb^h_{seq}(i,j)+\beta_hb^h_{geo}(i,j).
\]

这使“是否偏好沿链关系或折叠后的邻域关系”成为可检查参数，而不是把
head 硬编码为某一类别。所有 head 初始化为 50/50，避免人为预设结果。

### 序列位置编码

这里刻意不再使用把绝对正弦编码加到 ESM2 embedding 上的方式。ESM2
已经含有上下文位置，而全局残基交互还需要回答“两个残基沿主链相距多远、
相对方向是什么”。因此使用有符号相对 offset 的 bias：近程 offset 逐一
保留，远程 offset 进行对数分桶，分别学习上游和下游方向。默认 32 个 bucket、
最大精细距离 128；它能同时表示 motif 内局部关系和远距离跨结构域关系，且
不依赖固定蛋白长度。

### 连续几何位置编码

几何 bias 的输入 `r_geo` 为：

1. C-alpha 距离的 16 个高斯 RBF；
2. 在残基 i、j 各自局部 C-alpha frame 中表达的相对方向（各 3 维）；
3. 两个局部 frame 的相对朝向矩阵（9 维）；
4. 两个 frame 是否有效的显式标记。

局部 frame 由相邻 C-alpha 的前向/后向切向与叉积法向构造。点积和相对
旋转在整体刚体旋转、平移后不变；当相邻坐标缺失或近共线导致 frame 不稳定时，
该方向/朝向特征置零并由标记指出不可用。坐标有效但距离超过 30 Å 的 pair
不获得几何 bias，仍可由序列偏置和内容注意力通信。这避免把无效坐标误视为
“距离为零”。

LGC 仍只用距离 RBF 的 kNN=16 消息传递。故若新模型有增益，可通过 E1
（移除方向/朝向）区分“距离信息”与“连续方向几何”的贡献。

## 建议的运行矩阵

| ID | `run_from_vscode.py` 中的设置 | 检验对象 |
|---|---|---|
| 旧 LGC | 现有 `train_stage2_baseline.py` | 距离 LGC + 普通 Transformer |
| B4 | `mode="mixed", no_residue_gate=True` | 不解耦地将两种 bias 相加 |
| M1 | `mode="soft_specialized", no_residue_gate=True` | 软 head 关系专门化 |
| M2* | `mode="soft_specialized"` | M1 + LGC/全局表征的残基自适应融合 |
| E1 | `distance_only=True` | 仅距离、不用方向/朝向 |
| E2 | `mode="no_sequence"` | 移除 sequence bias |
| E3 | `no_residue_gate=True` | 移除残基 gate |

`M2*` 的 confidence 只在数据实际提供 pLDDT/RSA 后才可解读为文档定义的
“结构质量自适应 gate”；在当前数据上它只是坐标可用性的稳健融合版本。

## 正式实验顺序

1. 冻结接触阈值、残基 mask、Apo/predicted 或 complex 坐标来源，并生成样本
   manifest；不得混用两类结构来源。
2. 在 `run_from_vscode.py` 的 `RUN_CONFIG` 填写 `train_dir`、`val_dir`、
   `test_dir`。用 MMseqs2/CD-HIT 30%（并记录 40% 敏感性）确认三者为
   protein-family/group split；同 PDB、UniProt、复合物和高相似结构域不可
   跨 split。若只有一个训练目录，可使用 `split_manifest` 产生 train/val，
   但不能同时填写 `val_dir`。
3. 做泄漏审计：每 split 的蛋白/残基/阳性数、长度和阳性率、跨 split 最大序列
   identity、重复 PDB/UniProt、缺失坐标率与结构来源。
4. 在完全相同的输入、split、参数量量级、训练预算下跑旧 LGC、B4、M1、E1、E2、E3。
   以 validation AUPRC 选 checkpoint；MCC 阈值也只从 validation 冻结。
5. 每个方案至少 3 个固定种子；对冻结 test 每蛋白做 paired bootstrap 1,000 次，
   报告 AUPRC 主指标及 AUROC、MCC、F1、P@L/10、校准指标和 95% CI。
6. 只有当 M1/M2 相对 B4 在 family split 上跨 seed 同向、对应消融造成同向下降、
   且 head gate 不全部塌缩时，才可认为关系解耦得到支持。

当前仓库的 495/117 目录没有 family-cluster manifest；默认随机 validation 的
训练入口只用于确认代码、接口与初步趋势，不能支撑泛化结论。
