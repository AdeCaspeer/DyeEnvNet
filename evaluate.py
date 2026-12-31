"""Standalone evaluator and bundled reproduction-asset verifier for DyeEnvNet."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem

from dyeenvnet import (
    BENCHMARK_SPECS,
    GINEEncoder,
    classify_phase,
    compute_metrics,
    load_pretrained_gine_checkpoint,
    load_solvent_constant_table,
)

REPO_ROOT = Path(__file__).resolve().parent
CHEMBL29_DEDUP_SHA256 = "6998b8c2d29f4e3fc447da942b720e59bb323a108ad91a735300dd4070129850"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=None)
def canonical_neutral_solvent(smiles: str) -> str | None:
    if "." in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or Chem.GetFormalCharge(mol) != 0:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def verify_bundled_artifacts(repo_root: Path = REPO_ROOT) -> dict:
    """Verify bundled pretrained checkpoints, ChEMBL 29 corpus, solvent table, and split indices."""
    ckpt_dir = repo_root / "checkpoints/pretrained"
    manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    enc = GINEEncoder()
    for fname, meta in manifest.items():
        fpath = ckpt_dir / fname
        assert fpath.is_file(), f"Missing pretrained checkpoint: {fpath}"
        assert sha256_file(fpath) == meta["sha256"], f"SHA-256 mismatch for {fname}"
        receipt = load_pretrained_gine_checkpoint(enc, fpath)
        assert receipt["missing_keys"] == [] and receipt["unexpected_keys"] == [], receipt

    smi_path = repo_root / "data/chembl29_dedup_19990.smi"
    assert smi_path.is_file(), f"Missing deduplicated ChEMBL 29 SMILES corpus: {smi_path}"
    assert sha256_file(smi_path) == CHEMBL29_DEDUP_SHA256, "SHA-256 mismatch for chembl29_dedup_19990.smi"
    n_smi = sum(1 for line in smi_path.read_text(encoding="utf-8").splitlines() if line.strip())
    assert n_smi == 19990, f"Expected 19,990 pretraining SMILES, found {n_smi}"

    solv_table = load_solvent_constant_table(repo_root / "data/solvent_constants.csv")
    assert len(solv_table) == 49, f"Expected 49 solvents, found {len(solv_table)}"

    split_counts = pd.read_csv(repo_root / "data/splits/split_counts.csv")
    invalid_rows = pd.read_csv(repo_root / "data/splits/invalid_rows.csv")
    val_rows = pd.read_csv(repo_root / "data/splits/validation_rows.csv.gz")
    assert len(split_counts) == 60
    assert len(invalid_rows) == 3
    assert val_rows.groupby(["bench", "fold", "seed"]).ngroups == 180

    report = {
        "pretrained_checkpoints_verified": len(manifest),
        "pretraining_corpus_molecules": n_smi,
        "empirical_solvents": len(solv_table),
        "outer_splits": int(len(split_counts)),
        "invalid_placeholder_rows": int(len(invalid_rows)),
        "inner_validation_splits": 180,
    }
    print(json.dumps(report, indent=2))
    return report


def evaluate_prediction_csv(pred_csv: Path, prop: str) -> dict:
    """Compute fold-averaged per-seed mean and SD metrics from a train.py predictions.csv."""
    df = pd.read_csv(pred_csv)
    fold_rows = []
    for (fold, seed), grp in df.groupby(["fold", "seed"]):
        m = compute_metrics(grp["y"].to_numpy(), grp["pred"].to_numpy(), prop=prop)
        m.update({"fold": int(fold), "seed": int(seed)})
        fold_rows.append(m)
    fdf = pd.DataFrame(fold_rows)
    by_seed = fdf.groupby("seed")[["r2", "mae", "rmse", "pearson"]].mean()
    out = {
        "n_rows": int(len(df)),
        "n_folds": int(df["fold"].nunique()),
        "n_seeds": int(df["seed"].nunique()),
        "mean": by_seed.mean(axis=0).to_dict(),
        "sd": by_seed.std(axis=0, ddof=1).to_dict() if len(by_seed) > 1 else {k: 0.0 for k in by_seed.columns},
    }
    print(json.dumps(out, indent=2))
    return out


def evaluate_paired_solvents(pred_csv: Path, raw_source: Path, bench: str | None = None) -> dict:
    """Compute paired cross-solvent shift MAE and orthogonal MSE decomposition (T_d = B_d + R_d)."""
    tasks = {"d4cabs": "absorption", "d4cemi": "emission", "d4cplqy": "plqy"}
    df = pd.read_csv(pred_csv)
    bench_key = bench or str(df["bench"].iloc[0])
    if bench_key not in tasks:
        raise ValueError(f"Paired cross-solvent analysis applies to {sorted(tasks)}, got {bench_key!r}")

    fname = f"deep4chem_{tasks[bench_key]}.txt"
    if raw_source.is_dir():
        src_obj = raw_source / fname if (raw_source / fname).is_file() else (raw_source / "SC-FH/data/raw" / fname)
    else:
        with ZipFile(raw_source) as zf:
            src_obj = BytesIO(zf.read(f"SC-FH/data/raw/{fname}"))

    raw = pd.read_csv(src_obj, sep="\t", names=["dye", "medium", "obs"], quoting=3, keep_default_na=False)
    raw["solvent"] = raw["medium"].map(canonical_neutral_solvent)
    raw["phase"] = [classify_phase(d, m)[0] for d, m in zip(raw["dye"], raw["medium"])]
    cut = int(0.8 * len(raw))
    ids = pd.MultiIndex.from_frame(raw[["dye", "solvent"]])
    raw["duplicate"] = ids.isin(ids[:cut])

    pred_cols = [c for c in ("pred", "net", "ker") if c in df.columns]
    sub = df[df["bench"] == bench_key].join(raw[["dye", "solvent", "phase", "duplicate"]], on="row", validate="many_to_one")
    if bench_key == "d4cplqy":
        for col in pred_cols:
            sub[col] = sub[col].clip(0.0, 1.0)

    elig = sub[(sub["phase"] == 0) & sub["solvent"].notna() & (~sub["duplicate"])]
    means = elig.groupby(["dye", "seed", "solvent"])[["y", *pred_cols]].mean()
    errs = means[pred_cols].sub(means["y"], axis=0)

    records = []
    for (dye, seed), frame in errs.groupby(level=[0, 1]):
        if len(frame) < 2:
            continue
        arr = frame.to_numpy()
        i, j = np.triu_indices(len(frame), 1)
        stats = np.stack([np.abs(arr[i] - arr[j]).mean(0), arr.mean(0) ** 2, arr.var(0), (arr ** 2).mean(0)], axis=1)
        records.append((dye, seed, stats))

    n_dyes = len({r[0] for r in records})
    n_seeds = len({r[1] for r in records})
    arr_scores = np.stack([r[2] for r in records]).reshape(n_dyes, n_seeds, len(pred_cols), 4).mean(axis=1)

    summary = {"benchmark": bench_key, "paired_dyes": n_dyes, "models": {}}
    for idx_m, col in enumerate(pred_cols):
        vals = arr_scores[:, idx_m].mean(axis=0)
        summary["models"][col] = {
            "shift_mae": float(vals[0]),
            "mean_term_B": float(vals[1]),
            "response_term_R": float(vals[2]),
            "total_mse_T": float(vals[3]),
        }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-bundled", action="store_true", help="Verify bundled checkpoints, ChEMBL 29 corpus, solvent table, and splits")
    parser.add_argument("--predictions", type=Path, default=None, help="Evaluate a predictions.csv produced by train.py")
    parser.add_argument("--prop", type=str, default="emi", choices=["abs", "emi", "plqy", "fwhm"])
    parser.add_argument("--raw-source", type=Path, default=None, help="Optional SC-FH.zip or raw folder for paired cross-solvent analysis")
    args = parser.parse_args()

    if args.verify_bundled or args.predictions is None:
        verify_bundled_artifacts()
    if args.predictions is not None:
        evaluate_prediction_csv(args.predictions, prop=args.prop)
        if args.raw_source is not None:
            evaluate_paired_solvents(args.predictions, args.raw_source)


if __name__ == "__main__":
    main()
