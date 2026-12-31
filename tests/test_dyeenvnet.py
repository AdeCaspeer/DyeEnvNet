"""Standalone unit tests for DyeEnvNet."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from dyeenvnet import (
    DyeEnvKernelBranch,
    DyeEnvNeuralBranch,
    GINEEncoder,
    batch_graphs,
    blend_predictions,
    calibrate_fusion_alpha,
    center_unique_by_train_weights,
    classify_phase,
    compute_pretraining_targets,
    decode_neural_prediction,
    extract_dye_representations,
    extract_medium_representations,
    impute_and_transform_media,
    load_pretrained_gine_checkpoint,
    load_solvent_constant_table,
    log_count_tanimoto_matrix,
    make_psd_phase_matrices,
    neural_task_loss,
    paired_solvent_decomposition,
    rbf_cosine_kernel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_descriptor_dimensions_and_phase_rules() -> None:
    dye = "O=c1ccc2cc(O)ccc2o1"
    targets = compute_pretraining_targets(dye)
    assert targets is not None
    cont, bits = targets
    assert cont.shape == (28,)
    assert bits.shape == (423,)

    d_rep = extract_dye_representations(dye)
    assert d_rep["d12"].shape == (12,)
    assert d_rep["phys57"].shape == (57,)
    assert d_rep["cm2048"].shape == (2048,)
    assert d_rep["graph"].x.shape[1] == 22
    assert d_rep["graph"].edge_attr.shape[1] == 6

    m_rep = extract_medium_representations("CC#N", [35.94, 1.3441, 3.92, 0.044, 0.286])
    assert m_rep["base1028"].shape == (1028,)
    assert m_rep["rd15"].shape == (15,)
    assert m_rep["mg128"].shape == (128,)
    assert m_rep["k_fp2048"].shape == (2048,)

    assert classify_phase(dye, "CC#N") == (0, 0.0)
    assert classify_phase(dye, dye) == (1, 1.0)
    host_poly = "CCCCCCCCCCCCCCCCCCCCCCCCC"
    assert classify_phase(dye, host_poly) == (2, 0.0)


def test_weighted_minmax_count_tanimoto_and_no_inter_grid() -> None:
    import math

    # Exact step-expanded MinMax check: single bit with counts 1 vs 2 -> log(2) / log(3)
    sim_12 = log_count_tanimoto_matrix([{1: math.log1p(1)}, {1: math.log1p(2)}])
    assert sim_12.shape == (2, 2)
    assert sim_12[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert sim_12[1, 1] == pytest.approx(1.0, abs=1e-12)
    assert sim_12[0, 1] == pytest.approx(math.log(2.0) / math.log(3.0), abs=1e-12)

    # Representative reversed-shift emitter pair (CHPPhI vs 1,2,3-triphenylbenzanthrone)
    chpphi = extract_dye_representations("Oc1c(-c2nc3c4ccc(-c5ccccc5)cc4c4cc(-c5ccccc5)ccc4c3[nH]2)ccc2c1c1ccccc1n2-c1ccccc1")["chiral_log_counts"]
    tpba = extract_dye_representations("O=C1c2ccccc2-c2c(-c3ccccc3)c(-c3ccccc3)c(-c3ccccc3)c3cccc1c23")["chiral_log_counts"]
    sim_pair = log_count_tanimoto_matrix([chpphi, tpba])
    common = sum(min(chpphi[k], tpba[k]) for k in chpphi.keys() & tpba.keys())
    union = sum(chpphi.values()) + sum(tpba.values()) - common
    assert sim_pair[0, 1] == pytest.approx(common / union, abs=1e-12)
    assert sim_pair[0, 1] == pytest.approx(0.2941626, abs=1e-6)

    # Verify w_x = 0 ablation preserves the original (w_s, w_sol) grid with and without neat-solid kernel S
    solv_tab = load_solvent_constant_table(REPO_ROOT / "data/solvent_constants.csv")
    dyes = [
        "O=c1ccc2cc(O)ccc2o1",
        "CN(C)c1ccc(C=O)cc1",
        "CCN(CC)c1ccc2cc3ccc(=O)cc3oc2c1",
        "c1ccc2c(c1)ccc1ccccc12",
        "Oc1ccc2c(c1)-c1nc3c4ccccc4c4ccccc4c3n1-c1ccccc1-2",
    ]
    media = ["CC#N", "CO", *dyes]
    d_reps = [extract_dye_representations(s) for s in dyes]
    m_reps = [extract_medium_representations(s, solv_tab.get(s)) for s in media]
    d_tab = {
        "d12": np.stack([r["d12"] for r in d_reps]),
        "phys57": np.stack([r["phys57"] for r in d_reps]),
        "chiral_log_counts": [r["chiral_log_counts"] for r in d_reps],
        "inchikey14": [r["inchikey14"] for r in d_reps],
    }
    m_tab = {
        "s12": np.stack([r["s12"] for r in m_reps]),
        "rd15": np.stack([r["rd15"] for r in m_reps]),
        "mg128": np.stack([r["mg128"] for r in m_reps]),
        "k_fp2048": np.stack([r["k_fp2048"] for r in m_reps]),
        "protic": np.asarray([r["protic"] for r in m_reps]),
        "emp5": np.stack([r["emp5"] for r in m_reps]),
    }

    # Case A: Solution-only (< 5 neat-solid fit records) -> w_x == 0, w_s in {0.15, 0.25, 0.50}, w_sol == 0
    kb_no_inter = DyeEnvKernelBranch(prop="emi", smiles_only=False, use_interaction_kernel=False, use_pretrained_gine=False)
    did_sol = np.array([0, 0, 1, 1, 2, 2, 3, 4])
    sid_sol = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    y_sol = np.array([440.0, 455.0, 410.0, 425.0, 620.0, 636.0, 380.0, 484.0])
    _, meta_sol = kb_no_inter.fit_predict(
        d_tab, m_tab, did_sol, sid_sol,
        np.zeros(len(did_sol), dtype=np.int64), np.zeros(len(did_sol), dtype=np.float64),
        y_sol[:6], n_fit=6,
    )
    assert meta_sol["w_x"] == 0.0
    assert (meta_sol["w_s"], meta_sol["w_sol"]) in {(0.25, 0.0), (0.15, 0.0), (0.50, 0.0)}

    # Case B: >= 5 neat-solid fit records -> w_x == 0, (w_s, w_sol) in {(0.25, 0.40), (0.15, 0.60), (0.50, 0.20)}
    did_mix = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
    sid_mix = np.array([2, 3, 4, 5, 6, 0, 1, 0, 1, 0])
    ph_mix = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int64)
    ns_mix = (ph_mix == 1).astype(np.float64)
    y_mix = np.array([470.0, 435.0, 650.0, 395.0, 510.0, 440.0, 410.0, 620.0, 380.0, 498.0])
    _, meta_mix = kb_no_inter.fit_predict(
        d_tab, m_tab, did_mix, sid_mix, ph_mix, ns_mix, y_mix[:8], n_fit=8
    )
    assert meta_mix["w_x"] == 0.0
    assert (meta_mix["w_s"], meta_mix["w_sol"]) in {(0.25, 0.40), (0.15, 0.60), (0.50, 0.20)}


def test_train_only_ridge_imputation_invariance() -> None:
    media = ["O", "CC#N", "CO", "CCO"]
    emp = np.array(
        [
            [78.36, 1.333, 1.85, 1.062, 0.025],
            [35.94, 1.344, 3.92, 0.044, 0.286],
            [32.66, 1.328, 1.70, 0.605, 0.545],
            [np.nan, 1.361, 1.69, np.nan, 0.658],
        ],
        dtype=np.float64,
    )
    reps = [extract_medium_representations(s, e) for s, e in zip(media, emp)]
    rd15 = np.stack([r["rd15"] for r in reps])
    mg128 = np.stack([r["mg128"] for r in reps])
    prot = np.asarray([r["protic"] for r in reps])

    # Media index 3 (CCO) is held out from fit_medium_indices; changing its duplicate frequency in fit rows
    # must affect frequency-weighted neural inputs while leaving unique-weighted kernel inputs identical.
    tf_a = impute_and_transform_media(rd15, mg128, prot, emp, np.array([0, 1, 1, 1, 2]))
    tf_b = impute_and_transform_media(rd15, mg128, prot, emp, np.array([0, 1, 2]))
    assert tf_a["neural23"].shape == (4, 23)
    assert tf_a["neural144"].shape == (4, 144)
    assert np.isfinite(tf_a["imputed_emp5"]).all()
    np.testing.assert_allclose(tf_a["imputed_emp5"], tf_b["imputed_emp5"])
    np.testing.assert_allclose(tf_a["kernel23"], tf_b["kernel23"])
    assert not np.allclose(tf_a["neural23"], tf_b["neural23"])


def test_psd_phase_and_centered_product_kernel() -> None:
    m_mult, m_add, m_comp = make_psd_phase_matrices(rho=0.15, same_w=0.50)
    for mat in (m_mult, m_add, m_comp):
        eigs = np.linalg.eigvalsh(mat)
        assert float(eigs.min()) >= -1e-12

    rng = np.random.default_rng(7)
    x_d = rng.normal(size=(6, 10))
    x_s = rng.normal(size=(4, 8))
    kd, _ = rbf_cosine_kernel(x_d, np.arange(5))
    ks, _ = rbf_cosine_kernel(x_s, np.arange(3))
    did = np.array([0, 1, 2, 3, 4, 0, 1, 5])
    sid = np.array([0, 1, 2, 0, 1, 2, 0, 3])
    ph = np.array([0, 0, 0, 1, 2, 0, 0, 0])
    D_u = center_unique_by_train_weights(kd, did, n_tr=6)
    sp = sid * 3 + ph
    sg = np.arange(12) // 3
    pg = np.arange(12) % 3
    ke = ks[np.ix_(sg, sg)] * m_mult[np.ix_(pg, pg)] + m_add[np.ix_(pg, pg)]
    U_u = center_unique_by_train_weights(ke, sp, n_tr=6)
    K_int = D_u[np.ix_(did, did)] * U_u[np.ix_(sp, sp)] * m_comp[np.ix_(ph, ph)]
    assert float(np.linalg.eigvalsh(K_int).min()) >= -1e-10


@pytest.mark.parametrize("seed", [101, 202, 303])
def test_pretrained_gine_checkpoint_loading(seed: int) -> None:
    ckpt = REPO_ROOT / f"checkpoints/pretrained/gine_chembl29_seed{seed}.pt"
    assert ckpt.is_file()
    enc = GINEEncoder()
    receipt = load_pretrained_gine_checkpoint(enc, ckpt)
    assert receipt["missing_keys"] == []
    assert receipt["unexpected_keys"] == []


@pytest.mark.parametrize(
    ("prop", "y_vals"),
    [
        ("abs", [410.0, 520.0, 615.0]),
        ("emi", [480.0, 540.0, 650.0]),
        ("plqy", [0.08, 0.45, 0.91]),
        ("fwhm", [28.0, 55.0, 92.0]),
    ],
)
def test_neural_branch_forward_and_backward(prop: str, y_vals: list[float]) -> None:
    dyes = ["O=c1ccc2cc(O)ccc2o1", "CN(C)c1ccc(C=O)cc1", "c1ccc2c(c1)ccc1ccccc12"]
    graphs = [extract_dye_representations(s)["graph"] for s in dyes]
    bg = batch_graphs(graphs)
    u2105 = torch.randn(3, 2105)
    m1028 = torch.randn(3, 1028)
    m23 = torch.randn(3, 23)

    net = DyeEnvNeuralBranch(prop=prop, smiles_only=False)
    out = net(bg, u2105, m1028, m23, return_diagnostics=True)
    y = torch.tensor(y_vals, dtype=torch.float32)
    t = (1239.84193 / y) if prop in ("abs", "emi") else y
    loss = neural_task_loss(prop, out["z"], out["log_var"], y, float(t.mean()), float(t.std()) + 0.1, wavelength_std=50.0)
    assert torch.isfinite(loss)
    loss.backward()
    pred = decode_neural_prediction(prop, out["z"].detach(), float(t.mean()), float(t.std()) + 0.1)
    assert pred.shape == (3,)
    if prop == "plqy":
        assert bool(((pred >= 0.0) & (pred <= 1.0)).all())


def test_kernel_branch_and_orthogonal_mse_identity() -> None:
    solv_tab = load_solvent_constant_table(REPO_ROOT / "data/solvent_constants.csv")
    assert len(solv_tab) == 49

    dyes = [
        "O=c1ccc2cc(O)ccc2o1",
        "CN(C)c1ccc(C=O)cc1",
        "CCN(CC)c1ccc2cc3ccc(=O)cc3oc2c1",
        "c1ccc2c(c1)ccc1ccccc12",
    ]
    media = ["CC#N", "CO", "CCCCCC"]
    rows = [(0, 0, 440.0), (0, 1, 455.0), (1, 0, 410.0), (1, 2, 385.0), (2, 0, 620.0), (2, 1, 636.0), (3, 0, 375.0), (2, 2, 580.0)]
    d_reps = [extract_dye_representations(s) for s in dyes]
    m_reps = [extract_medium_representations(s, solv_tab[s]) for s in media]
    did = np.array([r[0] for r in rows])
    sid = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows])

    kb = DyeEnvKernelBranch(prop="emi", smiles_only=False, use_pretrained_gine=False)
    preds, meta = kb.fit_predict(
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
        np.zeros(len(rows), dtype=np.int64),
        np.zeros(len(rows), dtype=np.float64),
        y[:6],
        n_fit=6,
    )
    assert preds.shape == (2,) and np.isfinite(preds).all()
    assert meta["w_x"] > 0.0

    alpha = calibrate_fusion_alpha("emi", np.array([450.0, 620.0, 510.0]), np.array([455.0, 628.0, 502.0]), np.array([449.0, 619.0, 511.0]))
    blended = blend_predictions("emi", np.array([455.0, 628.0, 502.0]), np.array([449.0, 619.0, 511.0]), alpha)
    assert 0.0 <= alpha <= 1.0 and blended.shape == (3,)

    # Verify exact algebraic identity (Eq. 14 & Eq. S6): T_d = B_d + R_d and pair_mse = 2*n/(n-1)*R_d
    dec = paired_solvent_decomposition([498.0, 484.0, 475.0, 505.0], [501.0, 481.0, 479.0, 510.0])
    assert dec["total_mse"] == pytest.approx(dec["mean_term"] + dec["response_term"], abs=1e-12)
    assert dec["pair_mse"] == pytest.approx((2.0 * 4.0 / 3.0) * dec["response_term"], abs=1e-12)


def test_bundled_reproduction_assets() -> None:
    from evaluate import verify_bundled_artifacts

    report = verify_bundled_artifacts(REPO_ROOT)
    assert report["pretrained_checkpoints_verified"] == 3
    assert report["pretraining_corpus_molecules"] == 19990
    assert report["empirical_solvents"] == 49
    assert report["outer_splits"] == 60
    assert report["inner_validation_splits"] == 180
