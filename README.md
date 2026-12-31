# DyeEnvNet

PyTorch and full-rank kernel ridge regression implementation of **DyeEnvNet:
Photophysical Property Prediction via Non-Additive Dye--Environment
Interactions**.

DyeEnvNet models non-additive chromophore--medium coupling across absorption
wavelength, emission wavelength, photoluminescence quantum yield (PLQY), and
emission full width at half maximum (FWHM) by combining within-record neural
feature interaction with cross-record empirical double-centered product-kernel
similarity reasoning.

## Architecture

```text
Stage 1: Unlabeled ChEMBL 29 corpus (19,990 zero-overlap molecules)
  -> 4-layer width-256 GINE encoder + mean/max dual pooling (512-d)
  -> joint reconstruction of 28 2D descriptors + 423 Morgan/MACCS bits

Stage 2: Dye-medium-phase record (d, s, p)
  |-- Within-record Neural Interaction Branch (fine-tuned GINE)
  |     -> baseline prediction z_0 from pooled graph + medium base features
  |     -> 384-d dye & medium projections -> [h_d, h_s, h_d * h_s] (1,152-d)
  |     -> residual correction Delta z (with bounded medium gate on FWHM)
  |
  |-- Cross-record Product-Interaction Kernel Branch (frozen GINE)
  |     -> 2D chemical kernel K_2D + ridge-residualized GINE kernel K_H -> K_D
  |     -> PSD 3-phase solvent/environment kernel K_env
  |     -> empirical double-centered product kernel K_int = D * U * M^rec
  |     -> 5-d linear physical prior + full-rank FP64 Cholesky KRR solver
  |
  -> Inner-validation-calibrated convex domain fusion (energy or native scale)
```

Two evaluation configurations are supported:

- **`DyeEnvNet` (`--mode full`)**: incorporates five empirical solvent constants
  ($\varepsilon$, $n_D$, $\mu$, $\alpha_{\mathrm{HBD}}$, $\beta_{\mathrm{HBA}}$,
  excluding $E_{\mathrm T}(30)$) with train-only ridge imputation, calibrates
  fusion weight $\alpha$ on a held-out 10% inner validation split, and refits
  both branches on 100% of the outer training records.
- **`DyeEnvNet-SMILES` (`--mode smiles_only`)**: uses downstream molecular
  SMILES inputs only (144-d structure-derived medium vector) and predicts
  directly from the shared 90% inner fitting split for matched-input,
  matched-budget baseline comparison.

## Datasets and Bundled Reproduction Assets

- **Upstream public benchmarks**: Five public datasets (`Deep4Chem`, `BODIPYs`,
  `JCIM_Abs`, `ChemFluor`, `SMFluo1`; 11 single-task benchmarks, 60 outer
  splits) are obtained from He's public Zenodo archive (`SC-FH.zip`):
  [https://doi.org/10.5281/zenodo.22042307](https://doi.org/10.5281/zenodo.22042307).
- **Bundled in this repository**:
  - `checkpoints/pretrained/gine_chembl29_seed{101,202,303}.pt`: three
    independent Stage 1 unlabeled GINE checkpoints trained on the 19,990
    zero-overlap ChEMBL 29 molecules.
  - `data/chembl29_dedup_19990.smi`: deduplicated 19,990-molecule ChEMBL 29
    SMILES corpus after exact canonical-SMILES exclusion against all downstream
    benchmark records.
  - `data/solvent_constants.csv`: curated five-constant empirical table for 49
    common organic solvents.
  - `data/splits/`: exact outer split sample counts, the three zero-nm
    placeholder row indices in `JCIM_Abs`, and all 180 inner 10% validation row
    sets (`validation_rows.csv.gz`). See [data/README.md](data/README.md) for
    file formats and provenance.
- **Permanent Zenodo archive**: The bundled pretrained GINE checkpoints,
  deduplicated ChEMBL 29 SMILES corpus, 49-solvent five-constant table, and
  validation split indices (`DyeEnvNet_Reproduction_Assets_v1.1.zip`) are also
  permanently archived on Zenodo at
  [https://doi.org/10.5281/zenodo.25826435](https://doi.org/10.5281/zenodo.25826435).

## Installation

Requires Python 3.10+, PyTorch 2.2+, NumPy, SciPy, and RDKit. No compiled
`torch-scatter` or `torch-geometric` C++ extension is required.

```bash
git clone https://github.com/AdeCaspeer/DyeEnvNet.git
cd DyeEnvNet
python -m pip install -e ".[eval]"
```

For unit tests:

```bash
python -m pip install -e ".[test]"
pytest
```

## Quick Start

```python
import torch
from dyeenvnet import (
    DyeEnvNeuralBranch,
    batch_graphs,
    extract_dye_representations,
    load_pretrained_gine_checkpoint,
)

model = DyeEnvNeuralBranch(prop="emi", smiles_only=False).eval()
receipt = load_pretrained_gine_checkpoint(
    model.enc, "checkpoints/pretrained/gine_chembl29_seed101.pt"
)
assert receipt["missing_keys"] == []
assert receipt["unexpected_keys"] == []

graphs = [
    extract_dye_representations("O=c1ccc2cc(O)ccc2o1")["graph"],
    extract_dye_representations("CN(C)c1ccc(C=O)cc1")["graph"],
]
with torch.inference_mode():
    output = model(
        batch_graphs(graphs),
        torch.zeros(2, 2105),
        torch.zeros(2, 1028),
        torch.zeros(2, 23),
        return_diagnostics=True,
    )

print(output["z"].shape)    # torch.Size([2])
print(output["h_d"].shape)  # torch.Size([2, 384])
```

Run the self-contained dual-branch inference example:

```bash
python example.py
```

## Unlabeled GINE Pretraining

To reproduce Stage 1 self-supervised pretraining from the bundled deduplicated
ChEMBL 29 SMILES corpus:

```bash
python pretrain.py \
  --smiles data/chembl29_dedup_19990.smi \
  --output-dir checkpoints/pretrained \
  --seeds 101 202 303
```

## Benchmark Training

Point `--raw-source` directly to the downloaded `SC-FH.zip` archive (or its
extracted `SC-FH/data/raw` folder):

```bash
# Full DyeEnvNet (2D + 5 empirical solvent constants, Fit100 refit)
python train.py \
  --raw-source /path/to/SC-FH.zip \
  --benchmark d4cemi \
  --mode full \
  --seeds 101 202 303 \
  --output-dir outputs

# Fair structure-only comparator DyeEnvNet-SMILES (Fit90)
python train.py \
  --raw-source /path/to/SC-FH.zip \
  --benchmark d4cemi \
  --mode smiles_only \
  --seeds 101 202 303 \
  --output-dir outputs
```

Add `--no-interaction-kernel` ($w_x = 0$) or `--no-pretraining` to run the two
targeted component ablations. Add `--device cpu` to run on CPU.

## Evaluation

Verify the bundled pretrained checkpoints (SHA-256 and exact key match),
ChEMBL 29 pretraining corpus, solvent constant table, and split indices:

```bash
python evaluate.py --verify-bundled
```

Evaluate single-point metrics (`R2`, `MAE`, `RMSE`, Pearson `r`) on predictions
generated by `train.py`:

```bash
python evaluate.py \
  --predictions outputs/d4cemi_full/predictions.csv \
  --prop emi
```

For multi-solvent `Deep4Chem` benchmarks (`d4cabs`, `d4cemi`, `d4cplqy`), pass
`--raw-source` to also compute paired cross-solvent shift MAEs and orthogonal
per-dye MSE decompositions ($T_d = B_d + R_d$):

```bash
python evaluate.py \
  --predictions outputs/d4cemi_full/predictions.csv \
  --prop emi \
  --raw-source /path/to/SC-FH.zip
```

## Terminology and Claim Boundaries

- **Pretraining scope**: `DyeEnvNet` and `DyeEnvNet-SMILES` use unlabeled 2D
  structural self-supervision on 19,990 zero-overlap ChEMBL 29 molecules; no
  external fluorescence experimental labels or quantum-chemical features are
  used.
- **Empirical double-centering**: Dye and environment Gram matrices are
  centered and trace-normalized using fitting-set multiplicities to remove mean
  level offsets; under unbalanced dye--solvent observation matrices, centering
  does not enforce strict functional ANOVA orthogonality.
- **Single-point vs. cross-solvent accuracy**: Orthogonal per-dye MSE
  decomposition ($T_d = B_d + R_d$) separates cross-solvent mean bias from
  relative solvent-response error. Because shared per-dye level offsets cancel
  under pairwise differencing, lower single-point RMSE does not automatically
  imply lower cross-solvent shift error.

## Files

```text
dyeenvnet.py                     Complete model, features, kernel solver, and metrics
pretrain.py                      Unlabeled ChEMBL 29 self-supervised GINE pretraining
train.py                         Two-stage benchmark trainer and ablation runner
evaluate.py                      Bundled asset verifier and standalone benchmark evaluator
example.py                       Minimal dual-branch inference example
checkpoints/pretrained/          Three pretrained ChEMBL 29 GINE checkpoints (seeds 101, 202, 303)
data/chembl29_dedup_19990.smi    Deduplicated 19,990-molecule ChEMBL 29 pretraining SMILES corpus
data/solvent_constants.csv       Five empirical constants for 49 common solvents
data/splits/                     Outer split counts, invalid rows, and 180 inner validation splits
tests/test_dyeenvnet.py          Standalone unit test suite
pyproject.toml                   Installable package metadata
```

## License

The software is released under the [MIT License](LICENSE). Third-party
benchmark datasets (`SC-FH.zip`, DOI `10.5281/zenodo.22042307`) and ChEMBL 29
structures remain subject to their respective upstream licenses and terms of
use.
