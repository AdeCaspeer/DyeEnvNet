"""DyeEnvNet: Dual-branch non-additive dye-environment interaction framework.

Self-contained PyTorch + full-rank kernel ridge regression implementation of:
  - DyeEnvNet (2D molecular graphs/descriptors + 5 empirical solvent constants, Fit100)
  - DyeEnvNet-SMILES (pure SMILES structure-only comparator, Fit90)

Includes molecular graph/descriptor extraction, train-only missing-constant ridge
imputation, unlabeled 4-layer GINE encoder & checkpoint loader, within-record
neural interaction branch, cross-record centered product-interaction kernel
branch, validation-calibrated domain blending, and orthogonal cross-solvent
MSE decomposition. Requires only PyTorch, NumPy, SciPy, and RDKit (no C++
torch-scatter / torch-geometric extension required).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, GraphDescriptors, MACCSkeys
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import sparse
import torch
import torch.nn as nn
import torch.nn.functional as F

RDLogger.DisableLog("rdApp.*")

HC_EV_NM: float = 1239.84193
DEFAULT_SEEDS: Tuple[int, int, int] = (101, 202, 303)

BENCHMARK_SPECS: Dict[str, dict] = {
    "d4cabs":  {"dataset": "Deep4Chem",            "prop": "abs",  "file": "deep4chem_absorption.txt", "nfold": 1,  "seq_frac": 0.80, "raw_n": 17295, "scored_n": 3459},
    "d4cemi":  {"dataset": "Deep4Chem",            "prop": "emi",  "file": "deep4chem_emission.txt",   "nfold": 1,  "seq_frac": 0.80, "raw_n": 18142, "scored_n": 3629},
    "d4cplqy": {"dataset": "Deep4Chem",            "prop": "plqy", "file": "deep4chem_plqy.txt",       "nfold": 1,  "seq_frac": 0.80, "raw_n": 13837, "scored_n": 2768},
    "d4cfwhm": {"dataset": "Deep4Chem",            "prop": "fwhm", "file": "deep4chem_fwhm.txt",       "nfold": 10, "seq_frac": 0.00, "raw_n": 7198,  "scored_n": 7198},
    "d4ccp":   {"dataset": "Deep4Chem (Chemprop)", "prop": "abs",  "file": "chemsci.txt",              "nfold": 1,  "seq_frac": 0.90, "raw_n": 16585, "scored_n": 1659},
    "bodipy":  {"dataset": "BODIPYs",              "prop": "abs",  "file": "bodipy_absorption.txt",    "nfold": 5,  "seq_frac": 0.00, "raw_n": 13287, "scored_n": 13287},
    "jcimabs": {"dataset": "JCIM_Abs",             "prop": "abs",  "file": "jcim_total_abs.txt",       "nfold": 10, "seq_frac": 0.00, "raw_n": 26372, "scored_n": 26369},
    "cfabs":   {"dataset": "ChemFluor",            "prop": "abs",  "file": "jcim_absorption.txt",      "nfold": 10, "seq_frac": 0.00, "raw_n": 4251,  "scored_n": 4251},
    "cfemi":   {"dataset": "ChemFluor",            "prop": "emi",  "file": "jcim_emission.txt",        "nfold": 10, "seq_frac": 0.00, "raw_n": 4385,  "scored_n": 4385},
    "cfplqy":  {"dataset": "ChemFluor",            "prop": "plqy", "file": "jcim_plqy.txt",            "nfold": 10, "seq_frac": 0.00, "raw_n": 3090,  "scored_n": 3090},
    "smfluo":  {"dataset": "SMFluo1",              "prop": "abs",  "file": "smf_absorption.txt",       "nfold": 1,  "seq_frac": 0.80, "raw_n": 1181,  "scored_n": 237},
}

ATOMS = [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 34, 35, 53]
HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3]
BT = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
KERNEL_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
PROTIC_PAT = Chem.MolFromSmarts("[#7,#8;!H0]")

SMARTS_DEFS: Dict[str, str] = {
    "dialkyl_amino": "[NX3;H0;!$(NC=O);!$(NS=O)]([#6])[#6]",
    "aryl_amino": "[NX3;!$(NC=O)](c)[#6,H]",
    "locked_amino_ring": "[NX3;R]([#6;R])[#6;R]",
    "free_rot_donor_aryl": "[NX3;H0;!R]-!@[c]",
    "biaryl_rotor": "[c]-!@[c]",
    "vinyl_bridge": "[c,C]=[CH]-[CH]=[c,C]",
    "carbonyl_acc": "[CX3]=[OX1]",
    "cyano_acc": "[CX2]#[NX1]",
    "nitro_acc": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "sulfonyl_acc": "[SX4](=O)(=O)",
    "bodipy_like": "[BX4]([F,O,C])([F,O,C])",
    "coumarin_like": "c1ccc2oc(=O)ccc2c1",
    "xanthene_like": "c1ccc2Cc3ccccc3Oc2c1",
    "hetero_N_acc": "[nX2]",
    "phenolic_OH": "[OX2H]c",
    "nh_donor": "[NX3;H1,H2]",
}
SMARTS_PATS = {k: Chem.MolFromSmarts(v) for k, v in SMARTS_DEFS.items()}


# =============================================================================
# 1. Pure-PyTorch Scatter Primitives (Zero C++ Extension Required)
# =============================================================================

def _broadcast_index(index: torch.Tensor, src: torch.Tensor, dim: int) -> torch.Tensor:
    if dim < 0:
        dim = src.dim() + dim
    view = [1] * src.dim()
    view[dim] = index.numel()
    return index.view(view).expand_as(src)


def scatter_add(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: Optional[int] = None) -> torch.Tensor:
    if dim < 0:
        dim = src.dim() + dim
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    out = src.new_zeros(shape)
    if src.numel() == 0:
        return out
    return out.scatter_add_(dim, _broadcast_index(index, src, dim), src)


def scatter_mean(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: Optional[int] = None) -> torch.Tensor:
    if dim < 0:
        dim = src.dim() + dim
    summed = scatter_add(src, index, dim=dim, dim_size=dim_size)
    ones = torch.ones_like(index, dtype=src.dtype)
    cnt_shape = [1] * src.dim()
    cnt_shape[dim] = summed.size(dim)
    cnt = src.new_zeros(summed.size(dim)).scatter_add_(0, index, ones).clamp_min_(1.0)
    return summed / cnt.view(cnt_shape)


def scatter_max(src: torch.Tensor, index: torch.Tensor, dim: int = 0, dim_size: Optional[int] = None) -> torch.Tensor:
    if dim < 0:
        dim = src.dim() + dim
    if dim_size is None:
        dim_size = int(index.max().item()) + 1 if index.numel() > 0 else 0
    shape = list(src.shape)
    shape[dim] = dim_size
    out = src.new_zeros(shape)
    if src.numel() == 0:
        return out
    out.scatter_reduce_(dim, _broadcast_index(index, src, dim), src, reduce="amax", include_self=False)
    return out


# =============================================================================
# 2. Molecular Graph, Multi-Scale Descriptors & Medium Imputation
# =============================================================================

@dataclass
class MolecularGraph:
    x: torch.Tensor           # [N, 22]
    edge_index: torch.Tensor  # [2, 2E]
    edge_attr: torch.Tensor   # [2E, 6]


@dataclass
class BatchedGraph:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    batch: torch.Tensor
    num_graphs: int


def parse_mol_compat(smiles: str) -> Tuple[Chem.Mol, bool]:
    s = str(smiles).strip()
    mol = Chem.MolFromSmiles(s)
    if mol is not None and mol.GetNumAtoms() > 0:
        return mol, True
    mol = Chem.MolFromSmiles(s, sanitize=False)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Cannot parse SMILES: {smiles!r}")
    Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    mol.UpdatePropertyCache(strict=False)
    return mol, False


def canonical_smiles(smiles: str) -> str:
    mol, _ = parse_mol_compat(smiles)
    return Chem.MolToSmiles(mol, canonical=True)


def largest_fragment_inchikey14(smiles: str) -> str:
    s = str(smiles).strip()
    mol = Chem.MolFromSmiles(s)
    if mol is not None:
        try:
            lfc = rdMolStandardize.LargestFragmentChooser()
            unch = rdMolStandardize.Uncharger()
            clean = unch.uncharge(lfc.choose(mol))
            ik = Chem.MolToInchiKey(clean)[:14]
            if ik:
                return ik
        except Exception:
            pass
    mol2, _ = parse_mol_compat(s)
    frags = Chem.GetMolFrags(mol2, asMols=True, sanitizeFrags=False)
    best = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
    best.UpdatePropertyCache(strict=False)
    try:
        ik = Chem.MolToInchiKey(best)[:14]
        if ik:
            return ik
    except Exception:
        pass
    return hashlib.sha1(Chem.MolToSmiles(best, canonical=True).encode("utf-8")).hexdigest()[:14].upper()


def bemis_murcko_scaffold(smiles: str) -> str:
    mol, _ = parse_mol_compat(smiles)
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    best = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), m.GetNumAtoms()))
    best = Chem.Mol(best)
    Chem.RemoveStereochemistry(best)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=best, includeChirality=False)
        return scaf if scaf else f"acyclic:{largest_fragment_inchikey14(smiles)}"
    except Exception:
        return f"acyclic:{largest_fragment_inchikey14(smiles)}"


def classify_phase(dye_smiles: str, medium_smiles: str) -> Tuple[int, float]:
    """Return phase index (0: solution, 1: neat solid, 2: host matrix) and neat-solid indicator."""
    dc = canonical_smiles(dye_smiles)
    mc = canonical_smiles(medium_smiles)
    if dc == mc:
        return 1, 1.0
    mmol, _ = parse_mol_compat(medium_smiles)
    frags = Chem.GetMolFrags(mmol, asMols=True, sanitizeFrags=False)
    max_heavy = max(f.GetNumHeavyAtoms() for f in frags) if frags else mmol.GetNumHeavyAtoms()
    if max_heavy > 20:
        return 2, 0.0
    return 0, 0.0


def atom_features(atom: Chem.Atom) -> List[float]:
    z = atom.GetAtomicNum()
    feat = [float(z == t) for t in ATOMS] + [float(z not in ATOMS)]
    feat += [float(atom.GetHybridization() == h) for h in HYB]
    feat += [
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
        atom.GetFormalCharge() / 2.0,
        atom.GetTotalNumHs() / 3.0,
        atom.GetDegree() / 4.0,
    ]
    return feat


def bond_features(bond: Chem.Bond) -> List[float]:
    return [float(bond.GetBondType() == t) for t in BT] + [
        float(bond.GetIsConjugated()),
        float(bond.IsInRing()),
    ]


def featurize_molecular_graph(smiles: str) -> MolecularGraph:
    mol, _ = parse_mol_compat(smiles)
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float32)
    ei: List[List[int]] = []
    ea: List[List[float]] = []
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b)
        ei += [[u, v], [v, u]]
        ea += [bf, bf]
    if not ei:
        ei, ea = [[0, 0]], [[0.0] * 6]
    return MolecularGraph(
        x=x,
        edge_index=torch.tensor(ei, dtype=torch.long).t().contiguous(),
        edge_attr=torch.tensor(ea, dtype=torch.float32),
    )


def batch_graphs(graphs: Sequence[MolecularGraph], device: torch.device = torch.device("cpu")) -> BatchedGraph:
    xs, eis, eas, batches = [], [], [], []
    offset = 0
    for idx, g in enumerate(graphs):
        n = g.x.size(0)
        xs.append(g.x)
        eis.append(g.edge_index + offset)
        eas.append(g.edge_attr)
        batches.append(torch.full((n,), idx, dtype=torch.long))
        offset += n
    return BatchedGraph(
        x=torch.cat(xs, dim=0).to(device),
        edge_index=torch.cat(eis, dim=1).to(device),
        edge_attr=torch.cat(eas, dim=0).to(device),
        batch=torch.cat(batches, dim=0).to(device),
        num_graphs=len(graphs),
    )


def descriptors12_safe(mol: Chem.Mol, is_sanitized: bool = True) -> List[float]:
    R = rdMolDescriptors
    if is_sanitized:
        return [
            float(Descriptors.MolWt(mol)),
            float(Crippen.MolLogP(mol)),
            float(Crippen.MolMR(mol)),
            float(R.CalcTPSA(mol)),
            float(R.CalcNumHBD(mol)),
            float(R.CalcNumHBA(mol)),
            float(R.CalcNumRotatableBonds(mol)),
            float(R.CalcNumRings(mol)),
            float(R.CalcNumAromaticRings(mol)),
            float(R.CalcFractionCSP3(mol)),
            float(mol.GetNumHeavyAtoms()),
            float(Chem.GetFormalCharge(mol)),
        ]
    vals: List[float] = []
    for fn, default in [
        (Descriptors.MolWt, mol.GetNumHeavyAtoms() * 13.5),
        (Crippen.MolLogP, 2.5),
        (Crippen.MolMR, mol.GetNumHeavyAtoms() * 3.5),
        (R.CalcTPSA, 20.0),
        (R.CalcNumHBD, 0.0),
        (R.CalcNumHBA, 2.0),
        (R.CalcNumRotatableBonds, 2.0),
        (lambda x: x.GetRingInfo().NumRings(), 2.0),
        (R.CalcNumAromaticRings, 1.0),
        (R.CalcFractionCSP3, 0.25),
        (lambda x: x.GetNumHeavyAtoms(), float(mol.GetNumAtoms())),
        (Chem.GetFormalCharge, 0.0),
    ]:
        try:
            v = float(fn(mol))
            vals.append(v if np.isfinite(v) else float(default))
        except Exception:
            vals.append(float(default))
    return vals


def _largest_conjugated_span(mol: Chem.Mol) -> Tuple[int, int, float, int]:
    adj = {i: [] for i in range(mol.GetNumAtoms())}
    conj_atoms = set()
    conj_ring_bonds = 0
    conj_rot_bonds = 0
    for b in mol.GetBonds():
        if b.GetIsConjugated() or b.GetIsAromatic():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            adj[u].append(v)
            adj[v].append(u)
            conj_atoms.add(u)
            conj_atoms.add(v)
            if b.IsInRing():
                conj_ring_bonds += 1
            elif b.GetBondType() == Chem.BondType.SINGLE:
                conj_rot_bonds += 1
    visited = set()
    max_comp = 0
    for a in conj_atoms:
        if a not in visited:
            stack = [a]
            comp = 0
            visited.add(a)
            while stack:
                cur = stack.pop()
                comp += 1
                for nb in adj[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        stack.append(nb)
            max_comp = max(max_comp, comp)
    tot_conj_b = max(conj_ring_bonds + conj_rot_bonds, 1)
    return max_comp, len(conj_atoms), conj_ring_bonds / float(tot_conj_b), conj_rot_bonds


def _ortho_steric_rotor_stats(mol: Chem.Mol) -> Tuple[float, float, float, float]:
    n_unhind_biaryl = 0.0
    n_hind_biaryl = 0.0
    ortho_crowds: List[float] = []
    n_unhind_donor_n = 0.0
    for b in mol.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtom(), b.GetEndAtom()
        uid, vid = u.GetIdx(), v.GetIdx()
        if u.GetIsAromatic() and v.GetIsAromatic():
            ortho_subs = 0
            for end_a, other_id in ((u, vid), (v, uid)):
                for o_nb in end_a.GetNeighbors():
                    if o_nb.GetIdx() == other_id:
                        continue
                    ex_subs = sum(
                        1 for nb2 in o_nb.GetNeighbors()
                        if nb2.GetIdx() != end_a.GetIdx() and (not nb2.GetIsAromatic() or not o_nb.IsInRing())
                    )
                    ring_ex = sum(
                        1 for nb2 in o_nb.GetNeighbors()
                        if nb2.GetIdx() != end_a.GetIdx()
                        and not mol.GetBondBetweenAtoms(o_nb.GetIdx(), nb2.GetIdx()).IsInRing()
                    )
                    ortho_subs += max(ex_subs, ring_ex)
            ortho_crowds.append(float(ortho_subs))
            if ortho_subs >= 2:
                n_hind_biaryl += 1.0
            else:
                n_unhind_biaryl += 1.0
        if (u.GetAtomicNum() == 7 and v.GetIsAromatic() and not u.IsInRing()) or (
            v.GetAtomicNum() == 7 and u.GetIsAromatic() and not v.IsInRing()
        ):
            n_atom = u if u.GetAtomicNum() == 7 else v
            if n_atom.GetTotalNumHs() == 0 and n_atom.GetDegree() == 3:
                n_unhind_donor_n += 1.0
    mean_crowd = float(np.mean(ortho_crowds)) if ortho_crowds else 0.0
    return n_unhind_biaryl, n_hind_biaryl, mean_crowd, n_unhind_donor_n


def compute_dye_phys57(mol: Chem.Mol) -> np.ndarray:
    R = rdMolDescriptors
    n_heavy = max(mol.GetNumHeavyAtoms(), 1)
    max_pi, tot_pi, pi_rigidity, pi_rot_single = _largest_conjugated_span(mol)
    charges = []
    for a in mol.GetAtoms():
        try:
            q = float(a.GetProp("_GasteigerCharge"))
            if math.isfinite(q):
                charges.append(q)
        except Exception:
            pass
    q_arr = np.asarray(charges, dtype=np.float32) if charges else np.zeros(1, dtype=np.float32)
    q_min, q_max = float(q_arr.min()), float(q_arr.max())
    q_std, q_span = float(q_arr.std()), float(q_max - q_min)

    smarts_cnts = [len(mol.GetSubstructMatches(SMARTS_PATS[k], uniquify=True, maxMatches=16)) for k in SMARTS_DEFS]
    n_rot = R.CalcNumRotatableBonds(mol)
    n_rings = R.CalcNumRings(mol)
    n_arom = R.CalcNumAromaticRings(mol)
    n_aliph_rings = R.CalcNumAliphaticRings(mol)
    n_hetero_rings = R.CalcNumHeterocycles(mol)
    n_bridge = R.CalcNumBridgeheadAtoms(mol)
    n_spiro = R.CalcNumSpiroAtoms(mol)
    f_csp3 = R.CalcFractionCSP3(mol)
    tpsa = R.CalcTPSA(mol)
    hbd = R.CalcNumHBD(mol)
    hba = R.CalcNumHBA(mol)
    mw = Descriptors.MolWt(mol)
    logp, mr = Crippen.MolLogP(mol), Crippen.MolMR(mol)
    formal_q = Chem.GetFormalCharge(mol)

    atom_nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
    n_F, n_Cl, n_Br, n_I = atom_nums.count(9), atom_nums.count(17), atom_nums.count(35), atom_nums.count(53)
    n_S, n_B, n_N, n_O = atom_nums.count(16), atom_nums.count(5), atom_nums.count(7), atom_nums.count(8)

    rotor_access = (smarts_cnts[3] + 0.5 * smarts_cnts[4] + 0.7 * smarts_cnts[5]) / (1.0 + smarts_cnts[2])
    n_unhind_bi, n_hind_bi, ortho_crowd, n_unhind_dn = _ortho_steric_rotor_stats(mol)
    donor_strength = float(smarts_cnts[0] + smarts_cnts[1] + smarts_cnts[2])
    acc_strength = float(smarts_cnts[6] + smarts_cnts[7] + smarts_cnts[8] + smarts_cnts[9] + 0.5 * smarts_cnts[13])
    push_pull = math.log1p(donor_strength * acc_strength)
    protic_sites = float(smarts_cnts[14] + smarts_cnts[15] + 0.5 * smarts_cnts[6] + 0.5 * smarts_cnts[0])

    phys57 = np.asarray(
        [
            math.log1p(mw), math.log1p(n_heavy), max_pi, max_pi / n_heavy, tot_pi / n_heavy,
            pi_rigidity, pi_rot_single, n_rot, n_rot / n_heavy, n_rings,
            n_arom, n_aliph_rings, n_hetero_rings, n_bridge, n_spiro,
            f_csp3, math.log1p(tpsa), hbd, hba, logp,
            math.log1p(max(mr, 0.0)), formal_q, q_min, q_max, q_std,
            q_span, n_N, n_O, n_S, n_B,
            n_F, n_Cl, n_Br, n_I, rotor_access,
            *smarts_cnts,
            n_unhind_bi, n_hind_bi, ortho_crowd, n_unhind_dn, push_pull, protic_sites,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(phys57, nan=0.0, posinf=10.0, neginf=-10.0)


def compute_pretraining_targets(smiles: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return 28 self-supervised continuous descriptors and 423 binary fingerprint bits (256 Morgan + 167 MACCS)."""
    R = rdMolDescriptors
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    d12 = descriptors12_safe(mol, True)
    extra = [
        float(R.CalcLabuteASA(mol)),
        float(GraphDescriptors.BalabanJ(mol)),
        float(GraphDescriptors.BertzCT(mol)),
        float(GraphDescriptors.HallKierAlpha(mol)),
        float(GraphDescriptors.Kappa1(mol)),
        float(GraphDescriptors.Kappa2(mol)),
        float(GraphDescriptors.Kappa3(mol)),
        float(GraphDescriptors.Chi0v(mol)),
        float(GraphDescriptors.Chi1v(mol)),
        float(R.CalcNumAliphaticRings(mol)),
        float(R.CalcNumSaturatedRings(mol)),
        float(R.CalcNumHeteroatoms(mol)),
        float(R.CalcNumBridgeheadAtoms(mol)),
        float(R.CalcNumSpiroAtoms(mol)),
        float(R.CalcNumAmideBonds(mol)),
        float(Descriptors.NumValenceElectrons(mol)),
    ]
    cont = np.asarray(d12 + extra, dtype=np.float32)
    cont = np.where(np.isfinite(cont), cont, 0.0)

    fp_m = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=256)
    bits_m = np.zeros(256, dtype=np.float32)
    for b in fp_m.GetOnBits():
        bits_m[b] = 1.0
    fp_k = MACCSkeys.GenMACCSKeys(mol)
    bits_k = np.zeros(167, dtype=np.float32)
    for b in fp_k.GetOnBits():
        if b < 167:
            bits_k[b] = 1.0
    return cont, np.concatenate([bits_m, bits_k], axis=0)


def extract_dye_representations(smiles: str) -> dict:
    mol, is_san = parse_mol_compat(smiles)
    if is_san:
        try:
            AllChem.ComputeGasteigerCharges(mol, nIter=6)
        except Exception:
            pass
    d12 = np.asarray(descriptors12_safe(mol, is_san), dtype=np.float64)
    phys57 = compute_dye_phys57(mol)
    cm2048 = np.zeros(2048, dtype=np.float32)
    for bit, cnt in AllChem.GetHashedMorganFingerprint(mol, 2, nBits=2048).GetNonzeroElements().items():
        cm2048[bit] = math.log1p(cnt)
    chiral_counts = {int(k): math.log1p(int(v)) for k, v in KERNEL_FP.GetCountFingerprint(mol).GetNonzeroElements().items()}
    return {
        "graph": featurize_molecular_graph(smiles),
        "d12": d12,
        "phys57": phys57,
        "cm2048": cm2048,
        "chiral_log_counts": chiral_counts,
        "inchikey14": largest_fragment_inchikey14(smiles),
        "scaffold": bemis_murcko_scaffold(smiles),
    }


def extract_medium_representations(smiles: str, empirical_constants: Optional[Sequence[float]] = None) -> dict:
    mol, is_san = parse_mol_compat(smiles)
    s12 = np.asarray(descriptors12_safe(mol, is_san), dtype=np.float64)
    mw, lp, mr, tpsa, hbd, hba, rot, rings, arom, sp3, heavy, _ = s12
    atoms = [a.GetAtomicNum() for a in mol.GetAtoms()]
    rd15 = np.asarray(
        [
            math.log1p(max(mw, 0.0)), lp, math.log1p(max(mr, 0.0)), math.log1p(max(tpsa, 0.0)),
            hbd, hba, rot, rings, arom, sp3, tpsa / max(heavy, 1.0),
            *(float(atoms.count(z)) for z in (8, 7, 17, 16)),
        ],
        dtype=np.float32,
    )
    rd15 = np.nan_to_num(rd15, nan=0.0, posinf=10.0, neginf=-10.0)
    mg128 = np.zeros(128, dtype=np.float32)
    bits128 = np.zeros(128, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=128), bits128)
    mg128[:] = bits128.astype(np.float32)

    base1028 = np.zeros(1028, dtype=np.float32)
    for k, c in AllChem.GetHashedMorganFingerprint(mol, 2, nBits=1024).GetNonzeroElements().items():
        base1028[k] = min(c, 8) / 4.0
    base1028[1024:] = [mw / 200.0, lp / 3.0, tpsa / 50.0, hbd / 2.0]

    k_fp2048 = KERNEL_FP.GetFingerprintAsNumPy(mol).astype(np.float32)
    protic = float(mol.HasSubstructMatch(PROTIC_PAT)) if PROTIC_PAT is not None else 0.0
    emp5 = (
        np.asarray(empirical_constants, dtype=np.float64)
        if empirical_constants is not None
        else np.full(5, np.nan, dtype=np.float64)
    )
    return {
        "s12": s12,
        "rd15": rd15,
        "mg128": mg128,
        "base1028": base1028,
        "k_fp2048": k_fp2048,
        "protic": protic,
        "emp5": emp5,
    }


def load_solvent_constant_table(csv_path: Path) -> Dict[str, np.ndarray]:
    """Load canonical_solvent_smiles -> [epsilon, n_D, mu, SA, SB] from data/solvent_constants.csv."""
    import csv

    req = ["dielectric_constant", "refractive_index", "dipole_moment", "hbond_donor_SA", "hbond_acceptor_SB"]
    table: Dict[str, np.ndarray] = {}
    with Path(csv_path).open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            mol, _ = parse_mol_compat(row["canonical_solvent_smiles"])
            vals = np.asarray([float(row[c]) for c in req], dtype=np.float64)
            table[Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)] = vals
            table.setdefault(Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True), vals)
    return table


def lookup_solvent_constants(smiles: str, solvent_table: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    """Match medium SMILES against empirical solvent constants (isomeric first, then plain canonical)."""
    if not solvent_table:
        return None
    mol, _ = parse_mol_compat(smiles)
    iso = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    if iso in solvent_table:
        return solvent_table[iso]
    plain = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)
    return solvent_table.get(plain)


def impute_and_transform_media(
    rd15: np.ndarray,
    mg128: np.ndarray,
    protic: np.ndarray,
    emp5_raw: np.ndarray,
    fit_medium_indices: np.ndarray,
) -> dict:
    """Train-only ridge imputation (Eq. S1) and frequency- vs unique-weighted medium transforms."""
    idx = np.asarray(fit_medium_indices, dtype=np.int64)
    unique_fit = np.unique(idx)
    x = np.hstack([rd15, mg128]).astype(np.float64)
    x_sc = (x - x[unique_fit].mean(axis=0)) / (x[unique_fit].std(axis=0) + 1e-6)

    emp = np.array(emp5_raw, dtype=np.float64, copy=True)
    for j in range(5):
        valid_tr = unique_fit[np.isfinite(emp[unique_fit, j])]
        miss = ~np.isfinite(emp[:, j])
        if len(valid_tr) >= 3 and miss.any():
            A = x_sc[valid_tr]
            yv = emp[valid_tr, j]
            ym = float(yv.mean())
            G = A.T @ A
            G[np.diag_indices_from(G)] += 10.0
            emp[miss, j] = ym + (x_sc @ np.linalg.solve(G, A.T @ (yv - ym)))[miss]
        elif len(valid_tr) > 0 and miss.any():
            emp[miss, j] = float(np.nanmean(emp[valid_tr, j]))
        elif miss.any():
            emp[miss, j] = 0.0

    eps = np.clip(emp[:, 0], 1.0, 200.0)
    nd = np.clip(emp[:, 1], 1.1, 2.5)
    dip = np.clip(emp[:, 2], 0.0, 10.0)
    hbd = np.clip(emp[:, 3], 0.0, 2.0)
    hba = np.clip(emp[:, 4], 0.0, 2.0)
    f_eps = (eps - 1.0) / (2.0 * eps + 1.0)
    f_n2 = (nd * nd - 1.0) / (2.0 * nd * nd + 1.0)
    delta_f = f_eps - f_n2

    raw23 = np.column_stack([
        f_eps, f_n2, delta_f, np.log1p(eps), nd, dip, hbd, hba,
        protic.reshape(-1).astype(np.float64), rd15[:, :14].astype(np.float64),
    ])
    raw144 = np.column_stack([rd15, protic.reshape(-1), mg128]).astype(np.float64)

    def _squash(arr: np.ndarray, ref_rows: np.ndarray) -> np.ndarray:
        z = (arr - arr[ref_rows].mean(axis=0)) / (arr[ref_rows].std(axis=0) + 1e-6)
        return 5.0 * np.tanh(z / 5.0)

    return {
        "neural23": _squash(raw23, idx).astype(np.float32),
        "neural144": _squash(raw144, idx).astype(np.float32),
        "kernel23": _squash(raw23, unique_fit).astype(np.float64),
        "delta_f": delta_f.astype(np.float64),
        "imputed_emp5": emp,
    }


# =============================================================================
# 3. Pure-PyTorch 4-Layer GINE Encoder & Within-Record Neural Interaction Branch
# =============================================================================

class PureGINEConv(nn.Module):
    """Exact state_dict-compatible GINEConv layer (`eps`, `nn`, `lin`) without torch_geometric."""

    def __init__(self, hid: int = 256, edge_dim: int = 6):
        super().__init__()
        self.register_buffer("eps", torch.zeros(1))
        self.nn = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid))
        self.lin = nn.Linear(edge_dim, hid)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        msg = F.relu(x.index_select(0, src) + self.lin(edge_attr))
        agg = scatter_add(msg, dst, dim=0, dim_size=x.size(0))
        return self.nn(agg + (1.0 + self.eps) * x)


class GINEEncoder(nn.Module):
    """4-layer width-256 GINE molecular graph encoder (Eq. 1)."""

    def __init__(self, in_dim: int = 22, edge_dim: int = 6, hid: int = 256, layers: int = 4):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid)
        self.convs = nn.ModuleList([PureGINEConv(hid=hid, edge_dim=edge_dim) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hid) for _ in range(layers)])

    def forward_nodes(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for conv, norm in zip(self.convs, self.norms):
            h = h + F.relu(norm(conv(h, edge_index, edge_attr)))
        return h

    def forward(self, batch: BatchedGraph) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.forward_nodes(batch.x, batch.edge_index, batch.edge_attr)
        g_mean = scatter_mean(h, batch.batch, dim=0, dim_size=batch.num_graphs)
        g_max = scatter_max(h, batch.batch, dim=0, dim_size=batch.num_graphs)
        return g_mean, g_max


def load_pretrained_gine_checkpoint(encoder: GINEEncoder, checkpoint_path: Path | str) -> Dict[str, List[str]]:
    """Load an unlabeled ChEMBL 29 GINE checkpoint into `encoder` and return key-match receipt."""
    payload = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
    state = payload["enc"] if isinstance(payload, dict) and "enc" in payload else payload
    incompatible = encoder.load_state_dict(state, strict=False)
    return {
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


class BaselineHead(nn.Module):
    def __init__(self, in_dim: int = 1024, hid: int = 256, bias: float = 0.0):
        super().__init__()
        self.res = nn.Sequential(nn.Linear(in_dim, hid), nn.ReLU(), nn.Linear(hid, 1))
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)
        self.d = nn.Parameter(torch.tensor(float(bias)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.d + self.res(z).squeeze(-1)


class DyeEnvNeuralBranch(nn.Module):
    """Within-record neural interaction branch (Section 2.4, Eqs. 3-5 & SI S4)."""

    def __init__(
        self,
        prop: str = "emi",
        smiles_only: bool = False,
        atom_dim: int = 22,
        edge_dim: int = 6,
        medium_base_dim: int = 1028,
    ):
        super().__init__()
        if prop not in ("abs", "emi", "plqy", "fwhm"):
            raise ValueError(f"Unsupported property {prop!r}; expected one of abs, emi, plqy, fwhm")
        self.prop = prop
        self.smiles_only = smiles_only
        self.is_spec = prop in ("abs", "emi")
        self.is_hetero = prop == "plqy"
        self.is_cal_readout = prop in ("plqy", "fwhm")

        self.enc = GINEEncoder(in_dim=atom_dim, edge_dim=edge_dim, hid=256, layers=4)
        self.senc = nn.Sequential(nn.Linear(medium_base_dim, 256), nn.ReLU(), nn.Linear(256, 256))
        self.base_head = BaselineHead(in_dim=1024, hid=256)

        self.solute_2d_proj = nn.Sequential(
            nn.LayerNorm(2105),
            nn.Dropout(0.25),
            nn.Linear(2105, 256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
        )
        self.dye_fuse = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, 384),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
        )

        aux_dim = 144 if smiles_only else 23
        self.solv_phys_proj = nn.Sequential(
            nn.LayerNorm(aux_dim),
            nn.Linear(aux_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
        )
        self.solv_fuse = nn.Sequential(
            nn.LayerNorm(384),
            nn.Linear(384, 384),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(384, 384),
            nn.LayerNorm(384),
        )

        if prop == "fwhm":
            self.jac_gate: Optional[nn.Module] = nn.Sequential(nn.Linear(aux_dim, 32), nn.SiLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.jac_gate[-1].weight)
            nn.init.zeros_(self.jac_gate[-1].bias)
        else:
            self.jac_gate = None

        inter_h1 = 423 if prop == "plqy" else (410 if prop == "fwhm" else 384)
        self.inter_trunk = nn.Sequential(
            nn.LayerNorm(1152),
            nn.Linear(1152, inter_h1),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(inter_h1, 192),
            nn.SiLU(),
        )
        self.inter_out = nn.Linear(192, 1)
        nn.init.zeros_(self.inter_out.weight)
        nn.init.zeros_(self.inter_out.bias)

        self.msd_drops: Optional[nn.ModuleList] = (
            nn.ModuleList([nn.Dropout(0.10 + 0.05 * k) for k in range(5)]) if self.is_cal_readout else None
        )
        if self.is_hetero:
            self.var_head: Optional[nn.Module] = nn.Sequential(nn.Linear(192, 64), nn.SiLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.var_head[-1].weight)
            nn.init.zeros_(self.var_head[-1].bias)
        else:
            self.var_head = None

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        dye_batch: BatchedGraph,
        dye_u2105: torch.Tensor,
        medium_base1028: torch.Tensor,
        medium_aux: torch.Tensor,
        return_diagnostics: bool = False,
    ) -> dict:
        g_mean, g_max = self.enc(dye_batch)
        s_base = self.senc(medium_base1028)
        zero_slot = torch.zeros((g_mean.size(0), 256), dtype=g_mean.dtype, device=g_mean.device)

        z0 = self.base_head(torch.cat([g_mean, g_max, s_base, zero_slot], dim=-1))
        u_d = self.solute_2d_proj(dye_u2105)
        h_d = self.dye_fuse(torch.cat([g_mean, g_max, zero_slot, u_d], dim=-1))
        h_s = self.solv_fuse(torch.cat([s_base, self.solv_phys_proj(medium_aux)], dim=-1))

        v_inter = torch.cat([h_d, h_s, h_d * h_s], dim=-1)
        h_inter = self.inter_trunk(v_inter)
        if self.training and self.msd_drops is not None:
            dz = sum(self.inter_out(dp(h_inter)).squeeze(-1) for dp in self.msd_drops) / 5.0
        else:
            dz = self.inter_out(h_inter).squeeze(-1)

        if self.jac_gate is not None:
            gate = 1.0 + 0.30 * torch.tanh(self.jac_gate(medium_aux).squeeze(-1))
            z = z0 + gate * dz
        else:
            gate = torch.ones_like(z0)
            z = z0 + dz

        log_var = self.var_head(h_inter).squeeze(-1).clamp(-3.0, 2.2) if self.var_head is not None else None
        out = {"z": z, "z0": z0, "dz": dz, "log_var": log_var}
        if return_diagnostics:
            out.update({"g_mean": g_mean, "g_max": g_max, "h_d": h_d, "h_s": h_s, "gate": gate})
        return out


def decode_neural_prediction(prop: str, z: torch.Tensor, target_mean: float, target_std: float) -> torch.Tensor:
    if prop == "plqy":
        mu_clamped = min(max(float(target_mean), 1e-4), 1.0 - 1e-4)
        logit = z * 1.35 + math.log(mu_clamped / (1.0 - mu_clamped))
        eps_b = 0.028
        return ((1.0 + 2.0 * eps_b) * torch.sigmoid(logit) - eps_b).clamp(0.0, 1.0)
    if prop in ("abs", "emi"):
        e_raw = z * target_std + target_mean
        e_hat = 0.8 + F.softplus(e_raw - 0.8, beta=4.0) - F.softplus(e_raw - 6.5, beta=4.0)
        return HC_EV_NM / e_hat.clamp(0.5, 10.0)
    return (z * target_std + target_mean).clamp_min(0.0)


def neural_task_loss(
    prop: str,
    z: torch.Tensor,
    log_var: Optional[torch.Tensor],
    y_raw: torch.Tensor,
    target_mean: float,
    target_std: float,
    wavelength_std: Optional[float] = None,
) -> torch.Tensor:
    t_raw = (HC_EV_NM / y_raw) if prop in ("abs", "emi") else y_raw
    z_star = (t_raw - target_mean) / max(target_std, 1e-6)
    if prop == "plqy":
        assert log_var is not None
        mu_clamped = min(max(float(target_mean), 1e-4), 1.0 - 1e-4)
        logit = z * 1.35 + math.log(mu_clamped / (1.0 - mu_clamped))
        var = torch.exp(log_var)
        eps_b = 0.028
        p_raw = (1.0 + 2.0 * eps_b) * torch.sigmoid(logit) - eps_b
        p_cl = p_raw.clamp(0.0, 1.0)
        p_hat = p_cl + 0.05 * (p_raw - p_cl)
        l1_term = F.smooth_l1_loss(p_hat, y_raw, reduction="none", beta=0.012) / max(target_std, 1e-6)
        bce_term = F.binary_cross_entropy_with_logits(logit, y_raw.clamp(0.0, 1.0), reduction="none")
        ez = (p_hat - y_raw) / max(target_std, 1e-6)
        nll = var.detach().sqrt() * (0.5 * (ez.square() / var + log_var))
        return (nll + 0.38 * l1_term + 0.08 * bce_term).mean()

    if prop in ("abs", "emi"):
        e_raw = z * target_std + target_mean
        e_hat = 0.8 + F.softplus(e_raw - 0.8, beta=4.0) - F.softplus(e_raw - 6.5, beta=4.0)
        lam_hat = HC_EV_NM / e_hat
        nm_sd = max(float(wavelength_std or 1.0), 1e-6)
        err_nm = (lam_hat - y_raw) / nm_sd
        l_nm = (
            0.80 * F.smooth_l1_loss(err_nm, torch.zeros_like(err_nm), reduction="none", beta=0.08)
            + 0.20 * F.smooth_l1_loss(err_nm, torch.zeros_like(err_nm), reduction="none", beta=1.0)
        )
        return (l_nm + 0.10 * F.smooth_l1_loss(z, z_star, reduction="none", beta=0.5)).mean()

    err = z - z_star
    return (0.50 * F.smooth_l1_loss(err / 0.50, torch.zeros_like(err), reduction="none", beta=1.0)).mean()


# =============================================================================
# 4. Cross-Record Product-Interaction Kernel Branch (Exact Full-Rank FP64 KRR)
# =============================================================================

def make_psd_phase_matrices(rho: float = 0.15, same_w: float = 0.50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 3x3 PSD phase Gram matrices (M_mult, M_add, M) ordered as (solution, neat solid, host matrix)."""
    B = np.array([[1.0, 0.0], [0.0, 0.0], [rho, math.sqrt(1.0 - rho * rho)]], dtype=np.float64)
    m_mult = B @ B.T
    m_add = np.diag([same_w, same_w, same_w]).astype(np.float64)
    m_comp = (1.0 - rho) * np.eye(3, dtype=np.float64) + rho * np.ones((3, 3), dtype=np.float64)
    return m_mult, m_add, m_comp


def center_unique_by_train_weights(k_u: np.ndarray, code_all: np.ndarray, n_tr: int) -> np.ndarray:
    """Empirical double-centering and trace normalization weighted by fitting-set multiplicities (Eq. 8)."""
    m_u = k_u.shape[0]
    w = np.bincount(code_all[:n_tr], minlength=m_u).astype(np.float64) / float(n_tr)
    k64 = k_u.astype(np.float64)
    kw = k64 @ w
    g_mean = float(w @ kw)
    kc = k64 - kw[:, None] - kw[None, :] + g_mean
    scale = float(w @ np.diag(kc))
    if scale < 1e-10:
        return np.zeros_like(kc)
    return kc / scale


def rbf_cosine_kernel(feat: np.ndarray, u_tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gaussian-cosine base kernel F(u, v) on unique molecules standardized on `u_tr` (Eq. 6)."""
    x = feat.astype(np.float64)
    if len(u_tr) < 3:
        return np.eye(len(x), dtype=np.float64), np.zeros_like(x)
    mu = x[u_tr].mean(axis=0)
    sd = x[u_tr].std(axis=0)
    z = 5.0 * np.tanh(((x - mu) / np.where(sd < 1e-7, 1.0, sd)) / 5.0)
    n2 = np.sum(z * z, axis=1, keepdims=True)
    d2 = np.maximum(n2 + n2.T - 2.0 * (z @ z.T), 0.0)
    np.fill_diagonal(d2, 0.0)
    bw = max(float(d2[np.ix_(u_tr, u_tr)].mean()), 1e-8)
    k_rbf = np.exp(-d2 / bw)
    zn = z / np.maximum(np.sqrt(n2), 1e-8)
    k_cos = 0.5 * (np.clip(zn @ zn.T, -1.0, 1.0) + 1.0)
    return 0.5 * (k_rbf + k_cos), z


def log_count_tanimoto_matrix(count_dicts: Sequence[Dict[int, float]]) -> np.ndarray:
    """Weighted MinMax Tanimoto kernel on log-count dictionaries w_{dm} = log(1 + c_{dm})."""
    n = len(count_dicts)
    if n == 0:
        return np.empty((0, 0), dtype=np.float64)
    levels_by_bit: Dict[int, set] = {}
    for d in count_dicts:
        for k, v in d.items():
            fv = float(v)
            if fv > 0.0:
                levels_by_bit.setdefault(int(k), set()).add(fv)
    if not levels_by_bit:
        return np.eye(n, dtype=np.float64)
    bit_ladders: Dict[int, Tuple[List[float], List[int], List[float]]] = {}
    n_cols = 0
    for k, lv_set in levels_by_bit.items():
        lvs = sorted(lv_set)
        col_ids = list(range(n_cols, n_cols + len(lvs)))
        n_cols += len(lvs)
        prev = 0.0
        sq_diffs: List[float] = []
        for lv in lvs:
            sq_diffs.append(float(np.sqrt(max(lv - prev, 0.0))))
            prev = lv
        bit_ladders[k] = (lvs, col_ids, sq_diffs)
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for i, d in enumerate(count_dicts):
        for k, v in d.items():
            fv = float(v)
            if fv <= 0.0:
                continue
            lvs, col_ids, sq_diffs = bit_ladders[int(k)]
            for lv, cid, sq in zip(lvs, col_ids, sq_diffs):
                if lv <= fv:
                    rows.append(i)
                    cols.append(cid)
                    vals.append(sq)
                else:
                    break
    mat = sparse.csr_matrix((vals, (rows, cols)), shape=(n, max(n_cols, 1)), dtype=np.float64)
    dot = (mat @ mat.T).toarray()
    diag = np.asarray(mat.multiply(mat).sum(axis=1)).reshape(-1)
    den = diag[:, None] + diag[None, :] - dot
    out = np.where(den > 1e-12, dot / np.maximum(den, 1e-12), 1.0)
    np.fill_diagonal(out, 1.0)
    return out


def binary_tanimoto_matrix(fp_mat: np.ndarray) -> np.ndarray:
    x = fp_mat.astype(np.float64)
    dot = x @ x.T
    diag = np.diag(dot)
    den = diag[:, None] + diag[None, :] - dot
    return np.where(den > 1e-12, dot / np.maximum(den, 1e-12), 1.0)


def cholesky_solve_fp64(mat: torch.Tensor, rhs: torch.Tensor, ridge: float, block_thresh: int = 14000) -> torch.Tensor:
    """Full-rank FP64 Cholesky linear solver with mathematically identical 2x2 Schur blocking for N > 14,000."""
    n = int(mat.size(0))
    A = mat.clone()
    A.diagonal().add_(float(ridge))
    if n <= block_thresh:
        L, info = torch.linalg.cholesky_ex(A)
        if int(info.item()) != 0:
            A.diagonal().add_(max(float(ridge), 1e-4))
            L = torch.linalg.cholesky(A)
    else:
        m = n // 2
        L11 = torch.linalg.cholesky(A[:m, :m])
        L21_T = torch.linalg.solve_triangular(L11, A[:m, m:], upper=False)
        S = A[m:, m:] - L21_T.T @ L21_T
        L22 = torch.linalg.cholesky(S)
        L = torch.zeros_like(A)
        L[:m, :m] = L11
        L[m:, :m] = L21_T.T
        L[m:, m:] = L22
    z = torch.linalg.solve_triangular(L, rhs.unsqueeze(-1), upper=False)
    return torch.linalg.solve_triangular(L.T, z, upper=True).squeeze(-1)


class DyeEnvKernelBranch:
    """Cross-record product-interaction kernel ridge regression branch (Section 2.5, Eqs. 6-11)."""

    ETA_GRID: Tuple[Tuple[float, float], ...] = ((0.0, 0.0), (0.35, 0.15), (0.70, 0.30), (0.20, 0.45), (1.00, 0.50))
    WEIGHT_GRID: Tuple[Tuple[float, float, float], ...] = ((0.25, 0.75, 0.40), (0.15, 1.10, 0.60), (0.50, 0.50, 0.20))
    RIDGE_GRID: Tuple[float, ...] = (0.025, 0.05, 0.10, 0.20, 0.40, 0.80)

    def __init__(
        self,
        prop: str = "emi",
        smiles_only: bool = False,
        use_interaction_kernel: bool = True,
        use_pretrained_gine: bool = True,
    ):
        self.prop = prop
        self.is_spec = prop in ("abs", "emi")
        self.smiles_only = smiles_only
        self.use_interaction_kernel = use_interaction_kernel
        self.use_pretrained_gine = use_pretrained_gine

    def fit_predict(
        self,
        dye_table: dict,
        medium_table: dict,
        dye_idx: np.ndarray,
        medium_idx: np.ndarray,
        phase: np.ndarray,
        neat_solid: np.ndarray,
        y_fit: np.ndarray,
        n_fit: int,
        gine_embeddings: Optional[np.ndarray] = None,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[np.ndarray, dict]:
        """Fit on the first `n_fit` records and predict on the remaining query records."""
        n_all = len(dye_idx)
        assert 3 <= n_fit < n_all and len(y_fit) == n_fit
        did = np.asarray(dye_idx, dtype=np.int64)
        sid = np.asarray(medium_idx, dtype=np.int64)
        ph = np.asarray(phase, dtype=np.int64)
        ns = np.asarray(neat_solid, dtype=np.float64)
        u_d_tr = np.unique(did[:n_fit])
        u_s_tr = np.unique(sid[:n_fit])

        # 1. Dye 2D chemical kernel K_2D (Eq. 6)
        d12 = dye_table["d12"]
        sd_d = d12[u_d_tr].std(axis=0)
        z12_d = (d12 - d12[u_d_tr].mean(axis=0)) / np.where(sd_d < 1e-8, 1.0, sd_d)
        n2_d = np.sum(z12_d * z12_d, axis=1, keepdims=True)
        d2_d = np.maximum(n2_d + n2_d.T - 2.0 * (z12_d @ z12_d.T), 0.0)
        np.fill_diagonal(d2_d, 0.0)
        bw_d = max(float(d2_d[np.ix_(u_d_tr, u_d_tr)].mean()), 1e-8)
        t_cnt = log_count_tanimoto_matrix(dye_table["chiral_log_counts"])
        k_d0 = np.exp(-d2_d / bw_d) * np.exp(t_cnt - 1.0)
        x69 = np.hstack([d12, dye_table["phys57"].astype(np.float64)])
        k_f69, z69 = rbf_cosine_kernel(x69, u_d_tr)
        kd_2d = 0.70 * k_d0 + 0.30 * k_f69

        # Conditional GINE residualization K_H (Eq. 7)
        if self.use_pretrained_gine and gine_embeddings is not None and len(u_d_tr) >= 3:
            n_lm = min(160, len(u_d_tr))
            lm_idx = u_d_tr[np.linspace(0, len(u_d_tr) - 1, n_lm, dtype=np.int64)]
            k_mm = kd_2d[np.ix_(lm_idx, lm_idx)]
            k_mm_c = k_mm - k_mm.mean(0, keepdims=True) - k_mm.mean(1, keepdims=True) + k_mm.mean()
            evals, evecs = np.linalg.eigh(k_mm_c)
            top_k = min(40, max(1, min(8, len(u_d_tr) - 1) if n_lm < 24 else n_lm // 3))
            pos_idx = np.argsort(evals)[::-1][:top_k]
            pos_ev = np.maximum(evals[pos_idx], 1e-6)
            k_nm = kd_2d[:, lm_idx] - k_mm.mean(0, keepdims=True) - kd_2d[:, lm_idx].mean(1, keepdims=True) + k_mm.mean()
            kpca = (k_nm @ evecs[:, pos_idx]) / np.sqrt(pos_ev[None, :])
            p_raw = np.hstack([z69, kpca])
            p_mu, p_sd = p_raw[u_d_tr].mean(0), p_raw[u_d_tr].std(0)
            P = (p_raw - p_mu) / np.where(p_sd < 1e-7, 1.0, p_sd)

            h = gine_embeddings.astype(np.float64)
            hz = (h - h[u_d_tr].mean(0)) / np.where(h[u_d_tr].std(0) < 1e-7, 1.0, h[u_d_tr].std(0))
            k_raw, _ = rbf_cosine_kernel(hz, u_d_tr)
            Ptr = P[u_d_tr]
            G_r = Ptr.T @ Ptr + (0.20 * float(len(u_d_tr))) * np.eye(P.shape[1])
            R = hz - P @ np.linalg.solve(G_r, Ptr.T @ hz[u_d_tr])
            k_res, _ = rbf_cosine_kernel(R, u_d_tr)
            k_h = 0.50 * k_raw + 0.50 * k_res
            eta_grid = self.ETA_GRID
        else:
            k_h = None
            eta_grid = ((0.0, 0.0),)

        # 2. Solvent & PSD phase-environment kernel K_env (Eq. 8)
        s12 = medium_table["s12"]
        sd_s = s12[u_s_tr].std(axis=0)
        z12_s = (s12 - s12[u_s_tr].mean(axis=0)) / np.where(sd_s < 1e-8, 1.0, sd_s)
        n2_s = np.sum(z12_s * z12_s, axis=1, keepdims=True)
        d2_s = np.maximum(n2_s + n2_s.T - 2.0 * (z12_s @ z12_s.T), 0.0)
        np.fill_diagonal(d2_s, 0.0)
        bw_s = max(float(d2_s[np.ix_(u_s_tr, u_s_tr)].mean()), 1e-8)
        s0 = 0.50 * (np.exp(-d2_s / bw_s) + binary_tanimoto_matrix(medium_table["k_fp2048"]))

        med_tf = impute_and_transform_media(
            medium_table["rd15"], medium_table["mg128"], medium_table["protic"], medium_table["emp5"], sid[:n_fit]
        )
        if self.smiles_only:
            sm16 = np.column_stack([medium_table["rd15"].astype(np.float64), medium_table["protic"].reshape(-1)])
            f16, _ = rbf_cosine_kernel(sm16, u_s_tr)
            ks = 0.50 * s0 + 0.50 * f16
            sol_polar_col = s12[sid, 3] * (ph == 0).astype(np.float64)
        else:
            f23, _ = rbf_cosine_kernel(med_tf["kernel23"], u_s_tr)
            ks = 0.40 * s0 + 0.60 * f23
            sol_polar_col = med_tf["delta_f"][sid] * (ph == 0).astype(np.float64)

        m_mult, m_add, m_comp = make_psd_phase_matrices(rho=0.15, same_w=0.50)
        m_s = len(s12)
        sp_code = sid * 3 + ph
        s_grid = np.arange(m_s * 3) // 3
        p_grid = np.arange(m_s * 3) % 3
        k_env_raw = ks[np.ix_(s_grid, s_grid)] * m_mult[np.ix_(p_grid, p_grid)] + m_add[np.ix_(p_grid, p_grid)]
        u_centered = center_unique_by_train_weights(k_env_raw, sp_code, n_fit)

        m_d = len(d12)
        if float(ns[:n_fit].sum()) >= 5.0:
            solid_feat = np.hstack([d12[:, [0, 3, 6, 7, 8, 9]], dye_table["phys57"][:, :20].astype(np.float64)])
            k_sol_u, _ = rbf_cosine_kernel(solid_feat, u_d_tr)
            k_sol_ext = np.zeros((m_d + 1, m_d + 1), dtype=np.float64)
            k_sol_ext[:m_d, :m_d] = k_sol_u
            sol_code = np.where(ph == 1, did, m_d)
            s_centered = center_unique_by_train_weights(k_sol_ext, sol_code, n_fit)
        else:
            sol_code = np.zeros(n_all, dtype=np.int64)
            s_centered = None

        # 5-dim linear physical prior Z (Eq. 11)
        z_raw = np.column_stack([d12[did, 0], d12[did, 3], d12[did, 8], sol_polar_col, ns])
        z_mu, z_sd = z_raw[:n_fit].mean(0), z_raw[:n_fit].std(0)
        Z = np.clip((z_raw - z_mu) / np.where(z_sd < 1e-7, 1.0, z_sd), -5.0, 5.0)
        prior_gamma = 0.60 if self.is_spec else 0.20

        # 3. Grouped + index 3-fold CV hyperparameter selection (SI S3)
        y_work = (HC_EV_NM / y_fit) if self.is_spec else y_fit.astype(np.float64).copy()
        tune_idx = np.linspace(0, n_fit - 1, min(9000, n_fit), dtype=np.int64)
        ik_fit = [dye_table["inchikey14"][i] for i in did[tune_idx]]
        g_fold = np.array([int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % 3 for k in ik_fit])
        r_fold = np.arange(len(tune_idx)) % 3
        gloo_w = 0.75 if self.is_spec else 0.65

        weight_candidates = [
            (ws, (wx if self.use_interaction_kernel else 0.0), (0.0 if s_centered is None else wsol))
            for ws, wx, wsol in self.WEIGHT_GRID
        ]

        U_all = u_centered[np.ix_(sp_code, sp_code)]
        M_rec = m_comp[np.ix_(ph, ph)]
        S_all = s_centered[np.ix_(sol_code, sol_code)] if s_centered is not None else None
        Z_prior = (prior_gamma / 5.0) * (Z @ Z.T) + 64.0

        best_score = float("inf")
        best_cfg = (eta_grid[0][0], eta_grid[0][1], weight_candidates[0][0], weight_candidates[0][1], weight_candidates[0][2], 0.10)

        y_tune_th = torch.as_tensor(y_work[tune_idx], dtype=torch.float64, device=device)
        d_candidates = []
        for em, ea in eta_grid:
            kd_mod = kd_2d if k_h is None else (kd_2d * (1.0 + em * k_h) + ea * k_h) / (1.0 + em + ea)
            D_u = center_unique_by_train_weights(kd_mod, did, n_fit)
            d_candidates.append((em, ea, D_u[np.ix_(did, did)]))

        for ws, wx, wsol in weight_candidates:
            for em, ea, D_all in d_candidates:
                K0_tr = D_all[:n_fit, :n_fit] + ws * U_all[:n_fit, :n_fit]
                if wx > 0.0:
                    K0_tr = K0_tr + wx * (D_all[:n_fit, :n_fit] * U_all[:n_fit, :n_fit] * M_rec[:n_fit, :n_fit])
                if wsol > 0.0 and S_all is not None:
                    K0_tr = K0_tr + wsol * S_all[:n_fit, :n_fit]
                r_tr = K0_tr.mean(axis=1)
                gm = float(r_tr.mean())
                sc = float((np.diag(K0_tr) - 2.0 * r_tr + gm).mean())
                K_tr = ((K0_tr - r_tr[:, None] - r_tr[None, :] + gm) / sc if sc > 1e-10 else np.zeros_like(K0_tr)) + Z_prior[:n_fit, :n_fit]
                K_tune = torch.as_tensor(K_tr[np.ix_(tune_idx, tune_idx)], dtype=torch.float64, device=device)

                for lam in self.RIDGE_GRID:
                    errs = []
                    for folds, w_f in ((g_fold, gloo_w), (r_fold, 1.0 - gloo_w)):
                        e_vec = torch.zeros_like(y_tune_th)
                        for f_id in range(3):
                            ti = np.flatnonzero(folds != f_id)
                            vi = np.flatnonzero(folds == f_id)
                            if len(ti) == 0 or len(vi) == 0:
                                continue
                            ti_th = torch.as_tensor(ti, dtype=torch.long, device=device)
                            vi_th = torch.as_tensor(vi, dtype=torch.long, device=device)
                            beta = cholesky_solve_fp64(
                                K_tune.index_select(0, ti_th).index_select(1, ti_th),
                                y_tune_th.index_select(0, ti_th),
                                ridge=lam,
                            )
                            pred_f = K_tune.index_select(0, vi_th).index_select(1, ti_th) @ beta
                            e_vec[vi_th] = y_tune_th.index_select(0, vi_th) - pred_f
                        errs.append(w_f * float(torch.sqrt(torch.mean(e_vec.square())).item()))
                    tot_sc = sum(errs)
                    if tot_sc < best_score:
                        best_score = tot_sc
                        best_cfg = (em, ea, ws, wx, wsol, lam)

        em_b, ea_b, ws_b, wx_b, wsol_b, lam_b = best_cfg
        kd_best = kd_2d if k_h is None else (kd_2d * (1.0 + em_b * k_h) + ea_b * k_h) / (1.0 + em_b + ea_b)
        D_u = center_unique_by_train_weights(kd_best, did, n_fit)
        D_all = D_u[np.ix_(did, did)]

        K0 = D_all + ws_b * U_all
        if wx_b > 0.0:
            K0 = K0 + wx_b * (D_all * U_all * M_rec)
        if wsol_b > 0.0 and S_all is not None:
            K0 = K0 + wsol_b * S_all

        K0_tr = K0[:n_fit, :n_fit]
        r_tr = K0_tr.mean(axis=1)
        gm = float(r_tr.mean())
        sc = float((np.diag(K0_tr) - 2.0 * r_tr + gm).mean())
        inv_sc = (1.0 / sc) if sc > 1e-10 else 0.0

        K_tr = (K0_tr - r_tr[:, None] - r_tr[None, :] + gm) * inv_sc + Z_prior[:n_fit, :n_fit]
        beta = cholesky_solve_fp64(
            torch.as_tensor(K_tr, dtype=torch.float64, device=device),
            torch.as_tensor(y_work, dtype=torch.float64, device=device),
            ridge=lam_b,
        ).cpu().numpy()

        K0_va = K0[n_fit:, :n_fit]
        r_va = K0_va.mean(axis=1, keepdims=True)
        K_va = (K0_va - r_va - r_tr[None, :] + gm) * inv_sc + Z_prior[n_fit:, :n_fit]
        pred_work = K_va @ beta

        if self.prop == "plqy":
            pred_out = np.clip(pred_work, 0.0, 1.0)
        elif self.is_spec:
            pred_out = HC_EV_NM / np.clip(pred_work, 0.85, 7.5)
        else:
            pred_out = np.clip(pred_work, 1.0, 400.0)

        return pred_out.astype(np.float64), {
            "eta_m": em_b,
            "eta_a": ea_b,
            "w_s": ws_b,
            "w_x": wx_b,
            "w_sol": wsol_b,
            "ridge": lam_b,
            "cv_score": best_score,
        }


# =============================================================================
# 5. Domain Blending, Alpha Calibration, Splits & Cross-Solvent Decomposition
# =============================================================================

def blend_predictions(prop: str, pred_neural: np.ndarray, pred_kernel: np.ndarray, alpha: float) -> np.ndarray:
    """Convex domain fusion (Eq. 12): energy domain for peak wavelengths, original domain for PLQY & FWHM."""
    pn = np.asarray(pred_neural, dtype=np.float64)
    pk = np.asarray(pred_kernel, dtype=np.float64)
    if alpha <= 0.0:
        return np.clip(pn, 0.0, 1.0) if prop == "plqy" else pn.copy()
    if alpha >= 1.0:
        return np.clip(pk, 0.0, 1.0) if prop == "plqy" else pk.copy()
    if prop in ("abs", "emi"):
        e_n = HC_EV_NM / np.clip(pn, 150.0, 2500.0)
        e_k = HC_EV_NM / np.clip(pk, 150.0, 2500.0)
        return HC_EV_NM / np.clip((1.0 - alpha) * e_n + alpha * e_k, 0.70, 8.0)
    if prop == "plqy":
        return np.clip((1.0 - alpha) * pn + alpha * pk, 0.0, 1.0)
    return np.clip((1.0 - alpha) * pn + alpha * pk, 1.0, 400.0)


def calibrate_fusion_alpha(
    prop: str,
    y_val: np.ndarray,
    pred_neural_val: np.ndarray,
    pred_kernel_val: np.ndarray,
    mae_guard: float = 1.003,
) -> float:
    """Select alpha in {0.00, 0.01, ..., 1.00} minimizing validation RMSE subject to MAE guard (SI S3)."""
    y = np.asarray(y_val, dtype=np.float64)
    pn = np.clip(pred_neural_val, 0.0, 1.0) if prop == "plqy" else np.asarray(pred_neural_val, dtype=np.float64)
    pk = np.clip(pred_kernel_val, 0.0, 1.0) if prop == "plqy" else np.asarray(pred_kernel_val, dtype=np.float64)
    base_mae = float(np.mean(np.abs(pn - y)))
    best_a = 0.0
    best_rmse = float(np.sqrt(np.mean(np.square(pn - y))))
    for a in np.linspace(0.0, 1.0, 101):
        af = round(float(a), 2)
        eff_max_mae = (mae_guard if af <= 0.55 else 1.000) * base_mae
        cand = blend_predictions(prop, pn, pk, af)
        if float(np.mean(np.abs(cand - y))) <= eff_max_mae + 1e-12:
            rm = float(np.sqrt(np.mean(np.square(cand - y))))
            if rm < best_rmse - 1e-12:
                best_rmse = rm
                best_a = af
    return best_a


def get_outer_split_indices(bench: str, n_rows: int, y_all: np.ndarray, fold: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    spec = BENCHMARK_SPECS[bench]
    assert n_rows == spec["raw_n"], f"{bench}: expected {spec['raw_n']} rows, got {n_rows}"
    prop, nfold, seq_frac = spec["prop"], spec["nfold"], spec["seq_frac"]
    if nfold > 1:
        idx = list(range(n_rows))
        random.Random(10).shuffle(idx)
        te_raw = np.sort(np.array_split(idx, nfold)[fold])
    else:
        te_raw = np.arange(int(seq_frac * n_rows), n_rows, dtype=np.int64)
    tr_raw = np.setdiff1d(np.arange(n_rows, dtype=np.int64), te_raw)
    valid = (np.isfinite(y_all) & (y_all > 0.0)) if prop in ("abs", "emi") else np.isfinite(y_all)
    return tr_raw[valid[tr_raw]].astype(np.int64), te_raw[valid[te_raw]].astype(np.int64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, prop: str = "emi") -> Dict[str, float]:
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if prop == "plqy":
        p = np.clip(p, 0.0, 1.0)
    diff = p - y
    ss_res = float(np.sum(diff * diff))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    pearson = float(np.corrcoef(y, p)[0, 1]) if len(y) > 2 and np.std(p) > 1e-12 else 0.0
    return {"r2": r2, "mae": mae, "rmse": rmse, "pearson": pearson}


def paired_solvent_decomposition(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    """Compute per-dye pairwise shift MAE A_d (Eq. 13) and orthogonal MSE decomposition T_d = B_d + R_d (Eq. 14)."""
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = len(y)
    if n < 2 or len(p) != n:
        raise ValueError("Paired solvent decomposition requires n >= 2 matched solvent measurements.")
    e = p - y
    i, j = np.triu_indices(n, 1)
    pair_mae = float(np.mean(np.abs(e[j] - e[i])))
    pair_mse = float(np.mean(np.square(e[j] - e[i])))
    mean_term = float(np.mean(e) ** 2)
    response_term = float(np.mean(np.square(e - np.mean(e))))
    total_mse = float(np.mean(e * e))
    return {
        "n_solvents": float(n),
        "n_pairs": float(len(i)),
        "pair_mae": pair_mae,
        "pair_mse": pair_mse,
        "total_mse": total_mse,
        "mean_term": mean_term,
        "response_term": response_term,
    }
