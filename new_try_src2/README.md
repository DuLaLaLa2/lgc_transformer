# ESM2 + LGC + Transformer + LapPE

This is an independent branch experiment. It does not modify the original
`src/` baseline files.

## Hypothesis

`ESM2` supplies residue semantic representations, `LGC` models local 3D
geometry, low-frequency normalized-Laplacian eigenvectors supply each residue's
global structural position, and the original Transformer performs global
contextual modeling.

The only intended variable against `ESM2 + LGC + Transformer` is:

```text
LapPE before the standard Transformer input
```

## Data Flow

```text
esm2_embedding -> input projection -> LGC -> h_lgc
ca_coords -> spatial kNN graph -> A -> I - D^-1/2 A D^-1/2
          -> torch.linalg.eigh -> lowest non-zero K eigenvectors
          -> LapPEEncoder -> lap_pe
h_input = h_lgc + alpha * lap_pe
h_input -> original nn.TransformerEncoder -> residue classifier
```

Raw eigenvectors are cached under `new_try_src2/cache/lappe/`. The cache stores
fixed structural eigenvectors, not the trainable MLP output.

## Run

Main LapPE-k16 experiment:

```powershell
python new_try_src2/train.py --use-lap-pe --lap-k 16
```

With an explicit validation feature directory:

```powershell
python new_try_src2/train.py --use-lap-pe --lap-k 16 `
  --train-dir "D:\your_data\RNA_Train" `
  --val-dir "D:\your_data\RNA_Val" `
  --test-dir "D:\your_data\RNA_Test"
```

Baseline control inside this branch:

```powershell
python new_try_src2/train.py --no-use-lap-pe
```

Alpha-zero sanity check:

```powershell
python new_try_src2/train.py --use-lap-pe --lap-k 16 --lap-alpha-init 0
```

K ablation:

```powershell
python new_try_src2/run_lappe_ablation.py --ks 8 16 32
```

Results are written to `new_try_src2/results/metrics.csv`, and each run also
gets its own `metrics.csv`, `metrics.json`, `training_log.txt`, `config.json`,
`best_model.pt`, and `lap_pe_statistics.csv`.

## Notes

Eigenvectors are selected by sorting eigenvalues ascending, dropping
`lambda <= eig_eps`, and taking the first `K` non-trivial modes. If fewer than
`K` are available, the remaining columns are zero padded and marked invalid.

During training only, each selected eigenvector column is independently
multiplied by `+1` or `-1` before the LapPE encoder. Validation and test do not
apply random sign flips.
