"""Minimal DyeEnvNet inference and dual-branch feature/kernel demonstration."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from dyeenvnet import (
    DyeEnvKernelBranch,
    DyeEnvNeuralBranch,
    batch_graphs,
    blend_predictions,
    canonical_smiles,
    classify_phase,
    decode_neural_prediction,
    extract_dye_representations,
    extract_medium_representations,
    impute_and_transform_media,
    load_pretrained_gine_checkpoint,
    load_solvent_constant_table,
)

REPO_ROOT = Path(__file__).resolve().parent


def main() -> None:
    torch.manual_seed(101)
    solv_table = load_solvent_constant_table(REPO_ROOT / "data/solvent_constants.csv")

    # Four chromophores (including Coumarin 7, Nile Red, CHPPhI, and 1,2,3-triphenylbenzanthrone)
    # paired with acetonitrile (CC#N) and methanol (CO).
    records = [
        ("CCN(CC)c1ccc2c(c1)oc(=O)c(-c1nc3ccccc3[nH]1)c2", "CC#N", 495.0),
        ("CCN(CC)c1ccc2c(c1)oc(=O)c(-c1nc3ccccc3[nH]1)c2", "CO", 506.0),
        ("CCN(CC)c1ccc2cc3ccc(=O)cc3oc2c1", "CC#N", 620.0),
        ("CCN(CC)c1ccc2cc3ccc(=O)cc3oc2c1", "CO", 636.0),
        ("Oc1c(-c2nc3c4ccc(-c5ccccc5)cc4c4cc(-c5ccccc5)ccc4c3[nH]2)ccc2c1c1ccccc1n2-c1ccccc1", "CC#N", 498.0),
        ("O=C1c2ccccc2-c2c(-c3ccccc3)c(-c3ccccc3)c(-c3ccccc3)c3cccc1c23", "CC#N", 498.0),
        # Query records in methanol:
        ("Oc1c(-c2nc3c4ccc(-c5ccccc5)cc4c4cc(-c5ccccc5)ccc4c3[nH]2)ccc2c1c1ccccc1n2-c1ccccc1", "CO", 484.0),
        ("O=C1c2ccccc2-c2c(-c3ccccc3)c(-c3ccccc3)c(-c3ccccc3)c3cccc1c23", "CO", 521.0),
    ]

    dyes = [r[0] for r in records]
    media = [r[1] for r in records]
    y = np.asarray([r[2] for r in records], dtype=np.float64)
    n_fit = 6

    u_dyes = list(dict.fromkeys(dyes))
    u_media = list(dict.fromkeys(media + ["c1ccccc1"]))
    did = np.asarray([u_dyes.index(d) for d in dyes], dtype=np.int64)
    sid = np.asarray([u_media.index(s) for s in media], dtype=np.int64)
    phases, neat_solids = zip(*(classify_phase(d, s) for d, s in zip(dyes, media)))

    d_reps = [extract_dye_representations(s) for s in u_dyes]
    m_reps = [extract_medium_representations(s, solv_table.get(canonical_smiles(s))) for s in u_media]

    model = DyeEnvNeuralBranch(prop="emi", smiles_only=False).eval()
    ckpt = REPO_ROOT / "checkpoints/pretrained/gine_chembl29_seed101.pt"
    if ckpt.is_file():
        receipt = load_pretrained_gine_checkpoint(model.enc, ckpt)
        assert receipt["missing_keys"] == [] and receipt["unexpected_keys"] == []

    with torch.inference_mode():
        g_chunks = [
            torch.cat(model.enc(batch_graphs([r["graph"] for r in d_reps])), dim=-1).numpy()
        ]
    gine_emb = g_chunks[0]

    med_tf = impute_and_transform_media(
        np.stack([r["rd15"] for r in m_reps]),
        np.stack([r["mg128"] for r in m_reps]),
        np.asarray([r["protic"] for r in m_reps]),
        np.stack([r["emp5"] for r in m_reps]),
        sid[:n_fit],
    )

    u2105 = torch.as_tensor(
        np.concatenate([np.stack([r["cm2048"] for r in d_reps]), np.stack([r["phys57"] for r in d_reps])], axis=1),
        dtype=torch.float32,
    )
    med_base = torch.as_tensor(np.stack([r["base1028"] for r in m_reps]), dtype=torch.float32)
    med_aux = torch.as_tensor(med_tf["neural23"], dtype=torch.float32)

    q_did = did[n_fit:]
    q_sid = sid[n_fit:]
    with torch.inference_mode():
        out = model(
            batch_graphs([d_reps[i]["graph"] for i in q_did]),
            u2105.index_select(0, torch.as_tensor(q_did)),
            med_base.index_select(0, torch.as_tensor(q_sid)),
            med_aux.index_select(0, torch.as_tensor(q_sid)),
            return_diagnostics=True,
        )
        p_net = decode_neural_prediction("emi", out["z"], target_mean=2.45, target_std=0.25).numpy()

    kernel = DyeEnvKernelBranch(prop="emi", smiles_only=False)
    p_ker, k_meta = kernel.fit_predict(
        {
            "d12": np.stack([r["d12"] for r in d_reps]),
            "phys57": np.stack([r["phys57"] for r in d_reps]),
            "chiral_log_counts": [r["chiral_log_counts"] for r in d_reps],
            "inchikey14": [r["inchikey14"] for r in d_reps],
        },
        {
            "s12": np.stack([r["s12"] for r in m_reps]),
            "rd15": np.stack([r["rd15"] for r in m_reps]),
            "mg128": np.stack([r["mg128"] for r in m_reps]),
            "k_fp2048": np.stack([r["k_fp2048"] for r in m_reps]),
            "protic": np.asarray([r["protic"] for r in m_reps]),
            "emp5": np.stack([r["emp5"] for r in m_reps]),
        },
        did,
        sid,
        np.asarray(phases, dtype=np.int64),
        np.asarray(neat_solids, dtype=np.float64),
        y[:n_fit],
        n_fit=n_fit,
        gine_embeddings=gine_emb,
    )
    p_fused = blend_predictions("emi", p_net, p_ker, alpha=0.40)

    print(f"Neural branch trainable parameters (emi): {model.trainable_parameter_count():,}")
    print("Interaction embedding h_d shape:", tuple(out["h_d"].shape))
    print("Kernel CV selection:", k_meta)
    print("Demo blended emission wavelengths (nm):", np.round(p_fused, 2).tolist())


if __name__ == "__main__":
    main()
