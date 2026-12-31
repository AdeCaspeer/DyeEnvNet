"""Stage 2 benchmark training for DyeEnvNet, DyeEnvNet-SMILES, and component ablations."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from dyeenvnet import (
    BENCHMARK_SPECS,
    DEFAULT_SEEDS,
    HC_EV_NM,
    DyeEnvKernelBranch,
    DyeEnvNeuralBranch,
    GINEEncoder,
    batch_graphs,
    blend_predictions,
    calibrate_fusion_alpha,
    canonical_smiles,
    classify_phase,
    compute_metrics,
    decode_neural_prediction,
    extract_dye_representations,
    extract_medium_representations,
    get_outer_split_indices,
    impute_and_transform_media,
    load_pretrained_gine_checkpoint,
    load_solvent_constant_table,
    lookup_solvent_constants,
    neural_task_loss,
)

REPO_ROOT = Path(__file__).resolve().parent


def load_benchmark_records(raw_source: Path, bench: str) -> Tuple[List[str], List[str], np.ndarray]:
    fname = BENCHMARK_SPECS[bench]["file"]
    if raw_source.is_dir():
        cand = raw_source / fname
        if not cand.is_file():
            cand = raw_source / "SC-FH/data/raw" / fname
        text = cand.read_text(encoding="utf-8-sig")
    else:
        with ZipFile(raw_source) as zf:
            text = zf.read(f"SC-FH/data/raw/{fname}").decode("utf-8-sig")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    assert len(lines) == BENCHMARK_SPECS[bench]["raw_n"]
    dyes, media, ys = [], [], []
    for ln in lines:
        d, s, y = ln.split("\t")[:3]
        dyes.append(d.strip())
        media.append(s.strip())
        ys.append(float(y.strip()))
    return dyes, media, np.asarray(ys, dtype=np.float64)


def get_inner_split(
    bench: str,
    outer_tr: np.ndarray,
    fold: int,
    seed: int,
    validation_table: Optional[pd.DataFrame] = None,
    val_frac: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    if validation_table is not None:
        sub = validation_table[
            (validation_table["bench"] == bench)
            & (validation_table["fold"] == fold)
            & (validation_table["seed"] == seed)
        ]
        if len(sub) > 0:
            val_idx = np.sort(sub["row"].to_numpy(dtype=np.int64))
            fit_idx = np.setdiff1d(outer_tr, val_idx)
            assert len(fit_idx) + len(val_idx) == len(outer_tr)
            return fit_idx, val_idx
    n_tr = len(outer_tr)
    h_seed = int(hashlib.sha256(f"INNER|{bench}|f{fold}|s{seed}".encode("utf-8")).hexdigest()[:8], 16)
    perm = np.random.default_rng(h_seed).permutation(n_tr)
    n_val = max(25, int(round(n_tr * val_frac))) if n_tr >= 50 else max(1, int(round(n_tr * val_frac)))
    val_idx = np.sort(outer_tr[perm[:n_val]])
    fit_idx = np.sort(outer_tr[perm[n_val:]])
    return fit_idx, val_idx


def build_feature_tables(
    dyes: Sequence[str],
    media: Sequence[str],
    solvent_constants: Dict[str, np.ndarray],
    pretrained_ckpt: Optional[Path],
    device: torch.device,
) -> Tuple[dict, dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    u_dyes = sorted(set(dyes))
    u_media = sorted(set(media))
    d_map = {s: i for i, s in enumerate(u_dyes)}
    s_map = {s: i for i, s in enumerate(u_media)}

    d_reps = [extract_dye_representations(s) for s in u_dyes]
    m_reps = [extract_medium_representations(s, lookup_solvent_constants(s, solvent_constants)) for s in u_media]

    dye_table = {
        "smiles": u_dyes,
        "graphs": [r["graph"] for r in d_reps],
        "d12": np.stack([r["d12"] for r in d_reps], axis=0),
        "phys57": np.stack([r["phys57"] for r in d_reps], axis=0),
        "cm2048": np.stack([r["cm2048"] for r in d_reps], axis=0),
        "chiral_log_counts": [r["chiral_log_counts"] for r in d_reps],
        "inchikey14": [r["inchikey14"] for r in d_reps],
        "scaffold": [r["scaffold"] for r in d_reps],
    }
    medium_table = {
        "smiles": u_media,
        "s12": np.stack([r["s12"] for r in m_reps], axis=0),
        "rd15": np.stack([r["rd15"] for r in m_reps], axis=0),
        "mg128": np.stack([r["mg128"] for r in m_reps], axis=0),
        "base1028": np.stack([r["base1028"] for r in m_reps], axis=0),
        "k_fp2048": np.stack([r["k_fp2048"] for r in m_reps], axis=0),
        "protic": np.asarray([r["protic"] for r in m_reps], dtype=np.float32),
        "emp5": np.stack([r["emp5"] for r in m_reps], axis=0),
    }

    did = np.asarray([d_map[s] for s in dyes], dtype=np.int64)
    sid = np.asarray([s_map[s] for s in media], dtype=np.int64)
    phases, neat_solids = zip(*(classify_phase(d, s) for d, s in zip(dyes, media)))

    gine_emb = None
    if pretrained_ckpt is not None and pretrained_ckpt.is_file():
        enc = GINEEncoder().to(device)
        receipt = load_pretrained_gine_checkpoint(enc, pretrained_ckpt)
        assert receipt["missing_keys"] == [] and receipt["unexpected_keys"] == [], receipt
        enc.eval()
        chunks = []
        with torch.no_grad():
            for st in range(0, len(u_dyes), 256):
                bg = batch_graphs(dye_table["graphs"][st : st + 256], device=device)
                gm, gx = enc(bg)
                chunks.append(torch.cat([gm, gx], dim=-1).cpu().numpy())
        gine_emb = np.concatenate(chunks, axis=0)

    return (
        dye_table,
        medium_table,
        did,
        sid,
        np.asarray(phases, dtype=np.int64),
        np.asarray(neat_solids, dtype=np.float64),
        gine_emb,
    )


@torch.no_grad()
def refresh_gine_bn(model: DyeEnvNeuralBranch, graphs: Sequence, fit_did: np.ndarray, device: torch.device) -> None:
    """Recompute exact fitting-record-weighted BatchNorm statistics after EMA copy (SI S3)."""
    model.eval()
    u_d, mult = np.unique(fit_did, return_counts=True)
    hid = model.enc.norms[0].num_features
    for layer_idx in range(len(model.enc.norms)):
        s_acc = torch.zeros(hid, dtype=torch.float64, device=device)
        sq_acc = torch.zeros(hid, dtype=torch.float64, device=device)
        cnt = 0.0
        for st in range(0, len(u_d), 512):
            sub_d = u_d[st : st + 512]
            sub_m = mult[st : st + 512]
            sub_graphs = [graphs[i] for i in sub_d]
            bg = batch_graphs(sub_graphs, device=device)
            node_counts = [g.x.size(0) for g in sub_graphs]
            w_node = torch.as_tensor(np.repeat(sub_m, node_counts), dtype=torch.float64, device=device).unsqueeze(1)
            h = model.enc.inp(bg.x)
            for l_id in range(layer_idx + 1):
                v = model.enc.convs[l_id](h, bg.edge_index, bg.edge_attr)
                if l_id < layer_idx:
                    h = h + F.relu(model.enc.norms[l_id](v))
                else:
                    vf = v.to(torch.float64)
                    s_acc += (vf * w_node).sum(dim=0)
                    sq_acc += (vf.square() * w_node).sum(dim=0)
                    cnt += float(w_node.sum().item())
        mean = s_acc / max(cnt, 1.0)
        var = ((sq_acc - cnt * mean.square()) / max(cnt - 1.0, 1.0)).clamp_min(0.0)
        model.enc.norms[layer_idx].running_mean.copy_(mean.to(torch.float32))
        model.enc.norms[layer_idx].running_var.copy_(var.to(torch.float32))


def fit_and_predict_neural(
    prop: str,
    smiles_only: bool,
    dye_table: dict,
    medium_table: dict,
    did: np.ndarray,
    sid: np.ndarray,
    y_all: np.ndarray,
    fit_rows: np.ndarray,
    query_rows: np.ndarray,
    seed: int,
    pretrained_ckpt: Optional[Path],
    epochs: int = 80,
    batch_size: int = 128,
    ema_start: int = 15,
    ema_decay: float = 0.992,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, DyeEnvNeuralBranch, dict]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = DyeEnvNeuralBranch(prop=prop, smiles_only=smiles_only).to(device)
    if pretrained_ckpt is not None and pretrained_ckpt.is_file():
        receipt = load_pretrained_gine_checkpoint(model.enc, pretrained_ckpt)
        assert receipt["missing_keys"] == [] and receipt["unexpected_keys"] == [], receipt

    # Fit-set-only feature standardization
    u_d_fit = np.unique(did[fit_rows])
    p57_m = dye_table["phys57"][u_d_fit].mean(0)
    p57_s = dye_table["phys57"][u_d_fit].std(0) + 1e-6
    p57_sc = (5.0 * np.tanh(((dye_table["phys57"] - p57_m) / p57_s) / 5.0)).astype(np.float32)
    u2105 = torch.as_tensor(np.concatenate([dye_table["cm2048"], p57_sc], axis=1), dtype=torch.float32, device=device)

    med_tf = impute_and_transform_media(
        medium_table["rd15"], medium_table["mg128"], medium_table["protic"], medium_table["emp5"], sid[fit_rows]
    )
    med_base = torch.as_tensor(medium_table["base1028"], dtype=torch.float32, device=device)
    med_aux = torch.as_tensor(med_tf["neural144" if smiles_only else "neural23"], dtype=torch.float32, device=device)

    y_fit = y_all[fit_rows]
    t_fit = (HC_EV_NM / y_fit) if prop in ("abs", "emi") else y_fit
    t_mean = float(t_fit.mean())
    t_std = max(float(t_fit.std()), 1e-6)
    nm_std = max(float(y_fit.std()), 1e-6)

    base_ids = {id(p) for p in model.enc.parameters()} | {id(p) for p in model.senc.parameters()} | {id(p) for p in model.base_head.parameters()}
    base_params = [p for p in model.parameters() if id(p) in base_ids and p.requires_grad]
    new_params = [p for p in model.parameters() if id(p) not in base_ids and p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 1e-3, "weight_decay": 1e-5},
            {"params": new_params, "lr": 1e-3, "weight_decay": 1e-4},
        ]
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    ema_shadow = [p.detach().clone() for p in trainable]
    ema_alpha = 1.0 - ema_decay
    ema_ep = min(ema_start, max(epochs - 1, 0))
    rng = np.random.RandomState(seed)

    for ep in range(epochs):
        model.train()
        lr_ep = 0.5 * 1e-3 * (1.0 + math.cos(math.pi * ep / float(max(epochs, 1))))
        for grp in opt.param_groups:
            grp["lr"] = lr_ep
        if ep == ema_ep:
            with torch.no_grad():
                for sh, p in zip(ema_shadow, trainable):
                    sh.copy_(p.detach())

        perm = fit_rows[rng.permutation(len(fit_rows))]
        for st in range(0, len(perm), batch_size):
            rows_b = perm[st : st + batch_size]
            if len(rows_b) < 2:
                continue
            d_b = did[rows_b]
            s_b = sid[rows_b]
            bg = batch_graphs([dye_table["graphs"][i] for i in d_b], device=device)
            out = model(
                bg,
                u2105.index_select(0, torch.as_tensor(d_b, dtype=torch.long, device=device)),
                med_base.index_select(0, torch.as_tensor(s_b, dtype=torch.long, device=device)),
                med_aux.index_select(0, torch.as_tensor(s_b, dtype=torch.long, device=device)),
            )
            yb = torch.as_tensor(y_all[rows_b], dtype=torch.float32, device=device)
            loss = neural_task_loss(prop, out["z"], out["log_var"], yb, t_mean, t_std, wavelength_std=nm_std)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, max_norm=5.0)
            opt.step()
            with torch.no_grad():
                for sh, p in zip(ema_shadow, trainable):
                    sh.lerp_(p.detach(), ema_alpha)

    with torch.no_grad():
        for p, sh in zip(trainable, ema_shadow):
            p.copy_(sh)
    refresh_gine_bn(model, dye_table["graphs"], did[fit_rows], device=device)

    model.eval()
    preds = []
    with torch.no_grad():
        for st in range(0, len(query_rows), 512):
            sub = query_rows[st : st + 512]
            d_b = did[sub]
            s_b = sid[sub]
            bg = batch_graphs([dye_table["graphs"][i] for i in d_b], device=device)
            out = model(
                bg,
                u2105.index_select(0, torch.as_tensor(d_b, dtype=torch.long, device=device)),
                med_base.index_select(0, torch.as_tensor(s_b, dtype=torch.long, device=device)),
                med_aux.index_select(0, torch.as_tensor(s_b, dtype=torch.long, device=device)),
            )
            preds.append(decode_neural_prediction(prop, out["z"], t_mean, t_std).cpu().numpy())

    return np.concatenate(preds, axis=0).astype(np.float64), model, {"target_mean": t_mean, "target_std": t_std}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-source", type=Path, required=True, help="Path to SC-FH.zip or extracted raw directory")
    parser.add_argument("--benchmark", type=str, required=True, choices=sorted(BENCHMARK_SPECS))
    parser.add_argument("--mode", type=str, default="full", choices=["full", "smiles_only"])
    parser.add_argument("--no-interaction-kernel", action="store_true", help="Set w_x = 0 in kernel branch")
    parser.add_argument("--no-pretraining", action="store_true", help="Disable ChEMBL 29 GINE pretraining")
    parser.add_argument("--pretrained-dir", type=Path, default=REPO_ROOT / "checkpoints/pretrained")
    parser.add_argument("--solvent-constants", type=Path, default=REPO_ROOT / "data/solvent_constants.csv")
    parser.add_argument("--validation-rows", type=Path, default=REPO_ROOT / "data/splits/validation_rows.csv.gz")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--folds", type=int, nargs="*", default=None, help="Optional subset of fold indices")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    spec = BENCHMARK_SPECS[args.benchmark]
    prop = spec["prop"]
    smiles_only = args.mode == "smiles_only"
    dyes, media, y_all = load_benchmark_records(args.raw_source, args.benchmark)
    solv_table = {} if smiles_only else load_solvent_constant_table(args.solvent_constants)
    val_df = pd.read_csv(args.validation_rows) if args.validation_rows.is_file() else None

    folds = args.folds if args.folds else list(range(spec["nfold"]))
    out_dir = args.output_dir / f"{args.benchmark}_{args.mode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    fold_metrics = []
    for seed in args.seeds:
        ckpt = None if args.no_pretraining else (args.pretrained_dir / f"gine_chembl29_seed{seed}.pt")
        dye_tab, med_tab, did, sid, phase, neat_solid, gine_emb = build_feature_tables(
            dyes, media, solv_table, ckpt, device=device
        )
        kernel_model = DyeEnvKernelBranch(
            prop=prop,
            smiles_only=smiles_only,
            use_interaction_kernel=not args.no_interaction_kernel,
            use_pretrained_gine=not args.no_pretraining,
        )

        for fold in folds:
            outer_tr, outer_te = get_outer_split_indices(args.benchmark, len(y_all), y_all, fold=fold)
            fit_idx, val_idx = get_inner_split(args.benchmark, outer_tr, fold=fold, seed=seed, validation_table=val_df)
            q_inner = np.concatenate([val_idx, outer_te])

            p_net_in, _, _ = fit_and_predict_neural(
                prop, smiles_only, dye_tab, med_tab, did, sid, y_all,
                fit_idx, q_inner, seed=seed, pretrained_ckpt=ckpt, epochs=args.epochs, device=device,
            )
            idx_in = np.concatenate([fit_idx, q_inner])
            p_ker_in, _ = kernel_model.fit_predict(
                dye_tab, med_tab, did[idx_in], sid[idx_in], phase[idx_in], neat_solid[idx_in],
                y_all[fit_idx], n_fit=len(fit_idx), gine_embeddings=gine_emb, device=device,
            )

            n_val = len(val_idx)
            alpha = calibrate_fusion_alpha(prop, y_all[val_idx], p_net_in[:n_val], p_ker_in[:n_val])

            if smiles_only:
                p_net_te = p_net_in[n_val:]
                p_ker_te = p_ker_in[n_val:]
            else:
                p_net_te, net_full, net_meta = fit_and_predict_neural(
                    prop, False, dye_tab, med_tab, did, sid, y_all,
                    outer_tr, outer_te, seed=seed, pretrained_ckpt=ckpt, epochs=args.epochs, device=device,
                )
                idx_out = np.concatenate([outer_tr, outer_te])
                p_ker_te, ker_meta = kernel_model.fit_predict(
                    dye_tab, med_tab, did[idx_out], sid[idx_out], phase[idx_out], neat_solid[idx_out],
                    y_all[outer_tr], n_fit=len(outer_tr), gine_embeddings=gine_emb, device=device,
                )
                torch.save(
                    {"model": net_full.state_dict(), "alpha": alpha, "neural": net_meta, "kernel": ker_meta},
                    out_dir / f"checkpoint_f{fold}_s{seed}.pt",
                )

            p_blend = blend_predictions(prop, p_net_te, p_ker_te, alpha)
            m = compute_metrics(y_all[outer_te], p_blend, prop=prop)
            m.update({"benchmark": args.benchmark, "fold": fold, "seed": seed, "alpha": alpha})
            fold_metrics.append(m)
            print(f"[{args.benchmark} f={fold} s={seed}] alpha={alpha:.2f} R2={m['r2']:.4f} MAE={m['mae']:.4f} RMSE={m['rmse']:.4f}")

            for r_id, yn, pn, pk, pb in zip(outer_te, y_all[outer_te], p_net_te, p_ker_te, p_blend):
                all_rows.append(
                    {"bench": args.benchmark, "fold": fold, "seed": seed, "row": int(r_id),
                     "y": float(yn), "alpha": alpha, "net": float(pn), "ker": float(pk), "pred": float(pb)}
                )

    pd.DataFrame(all_rows).to_csv(out_dir / "predictions.csv", index=False)
    df_m = pd.DataFrame(fold_metrics)
    df_m.to_csv(out_dir / "fold_metrics.csv", index=False)
    by_seed = df_m.groupby("seed")[["r2", "mae", "rmse", "pearson"]].mean()
    summary = {
        "benchmark": args.benchmark,
        "mode": args.mode,
        "seeds": args.seeds,
        "mean": by_seed.mean(axis=0).to_dict(),
        "sd": by_seed.std(axis=0, ddof=1).to_dict() if len(by_seed) > 1 else {k: 0.0 for k in by_seed.columns},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
