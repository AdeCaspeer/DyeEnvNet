# Benchmark Splits, Pretraining Corpus, and Solvent Constants

This directory contains the deduplicated 19,990-molecule ChEMBL 29 pretraining
corpus, the curated 49-solvent empirical constant table, and exact outer/inner
split indices for all 11 photophysical regression benchmarks evaluated in the
DyeEnvNet study.

## Upstream Raw Benchmark Data

Download `SC-FH.zip` from He's Zenodo archive:

- **Upstream Raw Benchmark DOI**: [10.5281/zenodo.22042307](https://doi.org/10.5281/zenodo.22042307)
- **DyeEnvNet Reproduction Assets DOI**: [10.5281/zenodo.25826435](https://doi.org/10.5281/zenodo.25826435) — permanent Zenodo archive of the pretrained GINE checkpoints, deduplicated 19,990-molecule ChEMBL 29 pretraining corpus, 49-solvent five-constant table, and validation split indices (`DyeEnvNet_Reproduction_Assets_v1.1.zip`).

Each raw tab-separated file under `SC-FH/data/raw/` is zero-indexed after
removing empty lines:

| Benchmark key | Dataset | Property | Raw file | Raw rows | Outer protocol | Scored test rows |
|---|---|---|---|---:|---|---:|
| `d4cabs` | Deep4Chem | Absorption (nm) | `deep4chem_absorption.txt` | 17,295 | Sequential 80:20 | 3,459 |
| `d4cemi` | Deep4Chem | Emission (nm) | `deep4chem_emission.txt` | 18,142 | Sequential 80:20 | 3,629 |
| `d4cplqy` | Deep4Chem | PLQY (0--1) | `deep4chem_plqy.txt` | 13,837 | Sequential 80:20 | 2,768 |
| `d4cfwhm` | Deep4Chem | FWHM (nm) | `deep4chem_fwhm.txt` | 7,198 | 10-fold CV (seed 10) | 7,198 |
| `d4ccp` | Deep4Chem (CP) | Absorption (nm) | `chemsci.txt` | 16,585 | Sequential 90:10 (reconstructed) | 1,659 |
| `bodipy` | BODIPYs | Absorption (nm) | `bodipy_absorption.txt` | 13,287 | 5-fold CV (seed 10) | 13,287 |
| `jcimabs` | JCIM_Abs | Absorption (nm) | `jcim_total_abs.txt` | 26,372 | 10-fold CV (seed 10, 3 zero-nm rows removed after fold assignment) | 26,369 |
| `cfabs` | ChemFluor | Absorption (nm) | `jcim_absorption.txt` | 4,251 | 10-fold CV (seed 10) | 4,251 |
| `cfemi` | ChemFluor | Emission (nm) | `jcim_emission.txt` | 4,385 | 10-fold CV (seed 10) | 4,385 |
| `cfplqy` | ChemFluor | PLQY (0--1) | `jcim_plqy.txt` | 3,090 | 10-fold CV (seed 10) | 3,090 |
| `smfluo` | SMFluo1 | Absorption (nm) | `smf_absorption.txt` | 1,181 | Sequential 80:20 | 237 |

## Deduplicated ChEMBL 29 Pretraining Corpus (`chembl29_dedup_19990.smi`)

`chembl29_dedup_19990.smi` contains the 19,990 valid neutral organic SMILES
retained from the upstream 20,000-molecule ChEMBL 29 subset after RDKit parsing
and exact canonical-SMILES deduplication against all 11 downstream benchmarks
(10 overlapping molecules excluded; zero benchmark overlap).

## Five Empirical Solvent Constants (`solvent_constants.csv`)

`solvent_constants.csv` compiles static dielectric constant
(`dielectric_constant`), refractive index (`refractive_index`), dipole moment
(`dipole_moment`), and Catalán empirical solvent acidity/basicity
(`hbond_donor_SA`, `hbond_acceptor_SB`) for 49 common organic solvents
(Reichardt, *Chem. Rev.*, 1994; Catalán, *J. Phys. Chem. B*, 2009).
$E_{\mathrm T}(30)$ is excluded to avoid encoding Reichardt's betaine dye
target. For `N-Methylformamide` and `Tert-pentanol`, homologue acidity/basicity
values (`N,N-Dimethylformamide` and `Tert-butanol`, respectively) are marked in
the `note` column (`homologue_SA_SB_proxy`). Missing constants for media outside
the 49-solvent table are imputed strictly within each fitting split by ridge
regression.

## Split Metadata (`splits/`)

- `split_counts.csv`: outer training, 90% inner fitting, 10% inner validation,
  and outer test record counts across all 60 outer splits.
- `invalid_rows.csv`: zero-based indices (`6341`, `11996`, `16665`) of the
  three `0.0 nm` placeholder records removed from `JCIM_Abs` after fold
  assignment.
- `validation_rows.csv.gz`: exact zero-based row indices of all 180 inner 10%
  validation splits (`60 outer splits x 3 seeds`).

## Integrity Verification

Run from the repository root:

```bash
python evaluate.py --verify-bundled
```
