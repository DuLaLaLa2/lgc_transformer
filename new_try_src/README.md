# Relation-disentangled LGC Transformer

This is an isolated experiment for testing the specification against the existing
`LGC + Transformer` baseline. It does not import or modify the project's `src/`
package.

## What changes relative to `train_stage2_baseline.py`

The old model injects distance-only local geometric context (LGC), then applies
a standard Transformer without explicit relative sequence position. This project
keeps a comparable LGC front end but adds relation-disentangled attention:

- signed, clipped/log-bucketed relative sequence offsets per attention head;
- C-alpha RBF distance plus rotation-invariant local-frame direction/orientation;
- learned two-way sequence/geometry gate per attention head;
- optional residue gate between LGC-local and global relation-attention features.

## 在 VS Code 中直接运行

在 VS Code 打开 `new_try_src` 文件夹，并选择已有的 `dpl_py310` Python
解释器。打开 [run_from_vscode.py](run_from_vscode.py)，点击右上角的
“Run Python File”三角按钮；也可以按 `F5` 并选择
`Run relation-disentangled LGC experiment`。不需要输入命令行参数。

所有实验设置都集中在 `run_from_vscode.py` 顶部的 `RUN_CONFIG`：

- `train_dir`、`val_dir`、`test_dir`：分别填写训练、验证、测试特征目录；
- `val_dir` 必填，程序不再自动从训练集随机切出验证集；
- `mode="soft_specialized"`：主模型 M1/M2；
- `mode="mixed"`：B4 混合关系对照；
- `mode="no_sequence"`：E2 去 sequence bias；
- `distance_only=True`：E1 去方向/朝向；
- `no_residue_gate=True`：M1/E3 去残基 gate。

默认配置已针对显存压力调整为 AMP、`batch_size=1`、`hidden_dim=256`、
`ffn_dim=1024` 和几何 bias 分块。若 GPU 被其他进程占用，仍需先释放显存；
代码无法回收其他进程已经占用的显存。

默认预填了 `RNA-495_Train` 与 `RNA-117_Test`，但 `val_dir=None`；请自行
填写独立验证集目录后再启动。三个目录独立并不自动证明不存在同源泄漏；
正式 family-held-out 实验仍需分群和 leakage audit。若暂时没有单独的验证
目录，可改用 `split_manifest`（CSV 含 `file`、`split=train/val`），但不能与
`val_dir` 同时填写。

详见 [docs/experiment_design.md](docs/experiment_design.md)。
