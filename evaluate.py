"""Standalone evaluator and summary/paired-solvent verifier for DyeEnvNet."""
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

from dyeenvnet import BENCHMARK_SPECS, GINEEncoder, compute_metrics, load_pretrained_gine_checkpoint

REPO_ROOT = Path(__file__).resolve().parent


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
    """Verify pretrained GINE checkpoints, split counts, and benchmark summary tables."""
    ckpt_dir = repo_root / "checkpoints/pretrained"
    manifest = json.loads((ckpt_dir / "manifest.json").read_text(encoding="utf-8"))
    enc = GINEEncoder()
    for fname, meta in manifest.items():
        fpath = ckpt_dir / fname
        assert fpath.is_file(), f"Missing pretrained checkpoint: {fpath}"
        assert sha256_file(fpath) == meta["sha256"], f"SHA-256 mismatch for {fname}"
        receipt = load_pretrained_gine_checkpoint(enc, fpath)
        assert receipt["missing_keys"] == [] and receipt["unexpected_keys"] == [], receipt

    sum_dir = repo_root / "data/summary"
    scores = pd.read_csv(sum_dir / "scores.csv").set_index(["bench", "model"])
    seed_scores = pd.read_csv(sum_dir / "seed_scores.csv")
    fold_scores = pd.read_csv(sum_dir / "fold_scores.csv")
    split_counts = pd.read_csv(repo_root / "data/splits/split_counts.csv")
    val_rows = pd.read_csv(repo_root / "data/splits/validation_rows.csv.gz")

    assert len(split_counts) == 60
    assert val_rows.groupby(["bench", "fold", "seed"]).ngroups == 180
    recomputed_seed = fold_scores.groupby(["bench", "model", "seed"])[["r2", "mae", "rmse", "r"]].mean()
    ref_seed = seed_scores.set_index(["bench", "model", "seed"]).sort_index()[["r2", "mae", "rmse", "r"]]
    np.testing.assert_allclose(recomputed_seed.sort_index().to_numpy(), ref_seed.to_numpy(), rtol=1e-9, atol=1e-8)

    for (bench, model), grp in recomputed_seed.groupby(["bench", "model"]):
        np.testing.assert_allclose(grp.mean(axis=0).to_numpy(), scores.loc[(bench, model), ["r2", "mae", "rmse", "r"]].to_numpy(), rtol=1e-9, atol=1e-8)

    t2_macro = seed_scores[seed_scores["model"] == "t2"].groupby("seed")["r2"].mean()
    decomp = pd.read_csv(sum_dir / "decomposition.csv")
    np.testing.assert_allclose(decomp["total"].to_numpy(), (decomp["level"] + decomp["within"]).to_numpy(), rtol=1e-9, atol=1e-8)

    report = {
        "pretrained_checkpoints_verified": len(manifest),
        "outer_splits": int(len(split_counts)),
        "inner_validation_splits": 180,
        "dyeenvnet_macro_r2_mean": round(float(t2_macro.mean()), 4),
        "dyeenvnet_macro_r2_sd": round(float(t2_macro.std(ddof=1)), 4),
    }
    print(json.dumps(report, indent=2))
    return report


def evaluate_prediction_csv(pred_csv: Path, prop: str) -> dict:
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


def verify_paired_solvents(raw_source: Path, outer_predictions_gz: Path, repo_root: Path = REPO_ROOT) -> None:
    """Reproduce Tables 5, 6, and S10 paired cross-solvent shift MAEs & orthogonal MSE decompositions."""
    tasks = {"d4cabs": "absorption", "d4cemi": "emission", "d4cplqy": "plqy"}
    sum_dir = repo_root / "data/summary"
    table = pd.read_csv(sum_dir / "decomposition.csv")
    shifts = pd.read_csv(sum_dir / "paired.csv")
    pred = pd.read_csv(
        outer_predictions_gz,
        usecols=["bench", "fold", "seed", "row", "inchikey14", "phase", "y", "NoInter_100", "t2", "net", "ker"],
    )
    pred = pred[pred["bench"].isin(tasks)]

    for bench, task in tasks.items():
        fname = f"deep4chem_{task}.txt"
        if raw_source.is_dir():
            cand = raw_source / fname if (raw_source / fname).is_file() else (raw_source / "SC-FH/data/raw" / fname)
            src_obj = cand
        else:
            with ZipFile(raw_source) as zf:
                src_obj = BytesIO(zf.read(f"SC-FH/data/raw/{fname}"))
        raw = pd.read_csv(src_obj, sep="\t", names=["dye", "medium", "obs"], quoting=3, keep_default_na=False)
        raw["solvent"] = raw["medium"].map(canonical_neutral_solvent)
        cut = int(0.8 * len(raw))
        ids = pd.MultiIndex.from_frame(raw[["dye", "solvent"]])
        raw["duplicate"] = ids.isin(ids[:cut])
        sub = pred[pred["bench"] == bench].join(raw, on="row", validate="many_to_one")
        if task == "plqy":
            for col in ("NoInter_100", "t2", "net", "ker"):
                sub[col] = sub[col].clip(0.0, 1.0)
        elig = sub[(sub["phase"] == 0) & sub["solvent"].notna() & (~sub["duplicate"])]
        means = elig.groupby(["dye", "seed", "solvent"])[["y", "NoInter_100", "t2", "net", "ker"]].mean()
        errs = means[["NoInter_100", "t2", "net", "ker"]].sub(means["y"], axis=0)
        records = []
        for (dye, seed), frame in errs.groupby(level=[0, 1]):
            if len(frame) < 2:
                continue
            arr = frame.to_numpy()
            i, j = np.triu_indices(len(frame), 1)
            records.append((dye, seed, np.stack([np.abs(arr[i] - arr[j]).mean(0), arr.mean(0) ** 2, arr.var(0), (arr ** 2).mean(0)], axis=1)))
        by = pd.DataFrame(records, columns=["dye", "seed", "stats"])
        n_dyes = by["dye"].nunique()
        arr_scores = np.stack(by["stats"]).reshape(n_dyes, 3, 4, 4).mean(axis=1)
        for idx_m, tag in enumerate(("no_inter", "t2", "net", "ker")):
            exp_dec = table[(table["bench"] == bench) & (table["model"] == tag)][["level", "within", "total"]].mean().to_numpy()
            exp_shift = shifts[(shifts["bench"] == bench) & (shifts["subset"] == "all") & (shifts["model"] == tag)]["shift_mae"].item()
            np.testing.assert_allclose(arr_scores[:, idx_m].mean(axis=0), [exp_shift, *exp_dec], atol=1e-7, rtol=0)
        print(f"[{bench}] verified {n_dyes} paired dyes across 4 model configurations.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-bundled", action="store_true", help="Verify bundled checkpoints, splits, and summary tables")
    parser.add_argument("--predictions", type=Path, default=None, help="Evaluate a predictions.csv produced by train.py")
    parser.add_argument("--prop", type=str, default="emi", choices=["abs", "emi", "plqy", "fwhm"])
    parser.add_argument("--raw-source", type=Path, default=None, help="SC-FH.zip or raw folder for paired-solvent verification")
    parser.add_argument("--outer-predictions-gz", type=Path, default=None, help="Path to outer_predictions.csv.gz from Zenodo archive")
    args = parser.parse_args()

    if args.verify_bundled or (args.predictions is None and args.raw_source is None):
        verify_bundled_artifacts()
    if args.predictions is not None:
        evaluate_prediction_csv(args.predictions, prop=args.prop)
    if args.raw_source is not None and args.outer_predictions_gz is not None:
        verify_paired_solvents(args.raw_source, args.outer_predictions_gz)


if __name__ == "__main__":
    main()
