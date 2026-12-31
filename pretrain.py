"""Stage 1 unlabeled 2D self-supervised GINE pretraining on deduplicated ChEMBL 29."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dyeenvnet import (
    DEFAULT_SEEDS,
    GINEEncoder,
    MolecularGraph,
    batch_graphs,
    compute_pretraining_targets,
    featurize_molecular_graph,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_pretraining(
    smiles_path: Path,
    output_dir: Path,
    seeds: List[int],
    epochs: int = 30,
    batch_size: int = 128,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    device = torch.device(device_str)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_smiles = [ln.strip().split()[0] for ln in smiles_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    graphs: List[MolecularGraph] = []
    cont_list: List[np.ndarray] = []
    bits_list: List[np.ndarray] = []
    for smi in raw_smiles:
        targets = compute_pretraining_targets(smi)
        if targets is None:
            continue
        cont, bits = targets
        graphs.append(featurize_molecular_graph(smi))
        cont_list.append(cont)
        bits_list.append(bits)

    n_mol = len(graphs)
    if n_mol < 10:
        raise ValueError(f"Expected at least 10 valid molecules, got {n_mol}")

    cont_arr = np.stack(cont_list, axis=0).astype(np.float64)
    bits_arr = np.stack(bits_list, axis=0).astype(np.float32)

    perm = np.random.RandomState(0).permutation(n_mol)
    n_val = max(1, min(int(0.05 * n_mol), n_mol // 5)) if n_mol < 10000 else max(500, int(0.05 * n_mol))
    val_idx = np.sort(perm[:n_val])
    tr_idx = np.sort(perm[n_val:])

    mu = cont_arr[tr_idx].mean(axis=0)
    sd = np.where(cont_arr[tr_idx].std(axis=0) < 1e-6, 1.0, cont_arr[tr_idx].std(axis=0))
    cont_z = np.clip((cont_arr - mu) / sd, -5.0, 5.0).astype(np.float32)

    Y_cont = torch.as_tensor(cont_z, dtype=torch.float32, device=device)
    Y_bits = torch.as_tensor(bits_arr, dtype=torch.float32, device=device)

    manifest = {}
    for seed in seeds:
        t0 = time.time()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        enc = GINEEncoder().to(device)
        head_cont = nn.Sequential(nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 28)).to(device)
        head_bits = nn.Sequential(nn.Linear(512, 256), nn.SiLU(), nn.Linear(256, 423)).to(device)
        params = list(enc.parameters()) + list(head_cont.parameters()) + list(head_bits.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for ep in range(epochs):
            enc.train()
            head_cont.train()
            head_bits.train()
            order = np.random.RandomState(seed * 100 + ep).permutation(tr_idx)
            for st in range(0, len(order), batch_size):
                sub = order[st : st + batch_size]
                if len(sub) < 2:
                    continue
                bg = batch_graphs([graphs[i] for i in sub], device=device)
                gm, gx = enc(bg)
                g_mol = torch.cat([gm, gx], dim=-1)
                idx_th = torch.as_tensor(sub, dtype=torch.long, device=device)
                loss = (
                    F.smooth_l1_loss(head_cont(g_mol), Y_cont.index_select(0, idx_th), beta=0.5)
                    + F.binary_cross_entropy_with_logits(head_bits(g_mol), Y_bits.index_select(0, idx_th))
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
            sched.step()

        enc.eval()
        head_cont.eval()
        head_bits.eval()
        val_cont, val_bce = [], []
        with torch.no_grad():
            for st in range(0, len(val_idx), 256):
                sub = val_idx[st : st + 256]
                bg = batch_graphs([graphs[i] for i in sub], device=device)
                gm, gx = enc(bg)
                g_mol = torch.cat([gm, gx], dim=-1)
                idx_th = torch.as_tensor(sub, dtype=torch.long, device=device)
                val_cont.append(float(F.smooth_l1_loss(head_cont(g_mol), Y_cont.index_select(0, idx_th), beta=0.5).item()))
                val_bce.append(float(F.binary_cross_entropy_with_logits(head_bits(g_mol), Y_bits.index_select(0, idx_th)).item()))

        ckpt_path = output_dir / f"gine_chembl29_seed{seed}.pt"
        torch.save(
            {
                "enc": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
                "mode": "unlabeled_chembl29_2d_selfsup",
                "pt_seed": int(seed),
            },
            ckpt_path,
        )
        manifest[ckpt_path.name] = {
            "seed": int(seed),
            "n_molecules": int(n_mol),
            "n_train": int(len(tr_idx)),
            "n_val": int(len(val_idx)),
            "val_desc_smoothl1": round(float(np.mean(val_cont)), 5),
            "val_fp_bce": round(float(np.mean(val_bce)), 5),
            "sha256": sha256_file(ckpt_path),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        print(f"[seed={seed}] saved {ckpt_path.name} (val_desc={manifest[ckpt_path.name]['val_desc_smoothl1']:.4f}, val_fp={manifest[ckpt_path.name]['val_fp_bce']:.4f})")

    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smiles",
        type=Path,
        default=Path(__file__).resolve().parent / "data/chembl29_dedup_19990.smi",
        help="Path to deduplicated ChEMBL 29 SMILES file",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/pretrained"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    run_pretraining(args.smiles, args.output_dir, args.seeds, epochs=args.epochs, batch_size=args.batch_size, device_str=args.device)


if __name__ == "__main__":
    main()
