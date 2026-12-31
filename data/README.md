# Benchmark Splits, Solvent Constants, and Summary Tables

This directory contains the curated 49-solvent empirical constant table, exact
outer/inner split metadata, and summary tables for all 11 photophysical
regression benchmarks evaluated in the DyeEnvNet study.

## Upstream Raw Data

Download `SC-FH.zip` from He's Zenodo archive:

- **Upstream Raw Benchmark DOI**: [10.5281/zenodo.22042307](https://doi.org/10.5281/zenodo.22042307)
- **DyeEnvNet Companion Supplementary Data DOI**: [10.5281/zenodo.25825371](https://doi.org/10.5281/zenodo.25825371) ([https://zenodo.org/records/25825371](https://zenodo.org/records/25825371)) — hosts `outer_predictions.csv.gz` (210,996 outer-test prediction rows), `chembl29_dedup_19990.smi`, and `DyeEnvNet_results.xlsx`.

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
regression (`Eq. S1`).

## Verification

Run from the repository root:

```bash
python evaluate.py --verify-bundled
```
