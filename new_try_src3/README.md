# RNA-Binding-Specific Contrastive Representation

This branch is isolated in `new_try_src3`. Original baseline files modified:
`NO`.

## Methodological Motivation

This experiment tests whether the existing `ESM2 + LGC + Transformer` backbone
already contains useful residue information, but the final representation is not
trained to be sufficiently RNA-binding-specific.

The design is inspired by residue-level binding representation learning ideas
from MucLiPred and CLAPE, and by the binding-interface view emphasized by
GeoBind. The hard-negative definition here is this branch's own experimental
strategy: C-alpha spatially close non-binding residues are treated as difficult
negative samples. This does not claim GeoBind used the same hard-negative
contrastive loss.

## Modes

```text
none    : ESM2 + LGC + Transformer baseline
supcon  : baseline + RNA-binding supervised contrastive loss
hardneg : baseline + SupCon with 50% hard / 50% easy negative sampling
```

Backbone and classifier stay unchanged:

```text
H = Transformer(LGC(ESM2))
y_hat_i = Classifier(h_i)
z_i = Normalize(Projection(h_i))
Loss = baseline_classification_loss + lambda_c * contrastive_loss
```

The projection head is only used for training-time contrastive loss. Validation
and test only use `ESM2 -> LGC -> Transformer -> Classifier`.

## Run

Default data paths:

```text
/root/autodl-tmp/features/merged/RNA_Train
/root/autodl-tmp/features/merged/RNA_Valid
/root/autodl-tmp/features/merged/RNA_Test
```

Baseline:

```bash
python new_try_src3/train.py --contrastive-mode none
```

RNA-SupCon:

```bash
python new_try_src3/train.py --contrastive-mode supcon --contrast-weight 0.1
```

HardNeg-RNA-Contrast:

```bash
python new_try_src3/train.py --contrastive-mode hardneg --contrast-weight 0.1
```

Run all three:

```bash
python new_try_src3/run_contrastive_experiments.py --modes none supcon hardneg
```

## Outputs

Each run writes:

```text
new_try_src3/results/<run>/
  metrics.csv
  metrics.json
  training_log.txt
  config.json
  representation_stats.csv
  best_model.pt
  hard_negative_statistics.csv   # hardneg mode only
```

Aggregate metrics are appended to `new_try_src3/results/metrics.csv`.

## Hard Negative

For each training protein independently:

```text
hard negative = y_j == 0 and min distance from residue j to any positive residue <= 10 A
```

Validation/test labels are not used for training-time hard-negative mining.
Caches are stored under `new_try_src3/cache/` and never overwrite original
feature files.

