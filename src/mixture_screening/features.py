"""Fingerprints, descriptors and the feature matrices of formulations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from scipy import sparse

from mixture_screening.data import PAD, Table

DESCRIPTORS = ("MolLogP", "TPSA", "MolWt", "NumHDonors", "NumHAcceptors")

RDLogger.DisableLog("rdApp.*")


def compound_tables(
    smiles: list[str], radius: int = 2, n_bits: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
    """Morgan count fingerprints and the five descriptors of each SMILES string."""
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fingerprints = np.zeros((len(smiles), n_bits), dtype=np.float32)
    descriptors = np.zeros((len(smiles), len(DESCRIPTORS)), dtype=np.float32)
    for row, text in enumerate(smiles):
        molecule = Chem.MolFromSmiles(text)
        if molecule is None:
            raise ValueError(f"RDKit cannot read {text!r}")
        fingerprints[row] = generator.GetCountFingerprintAsNumPy(molecule)
        descriptors[row] = [
            getattr(Descriptors, name)(molecule) for name in DESCRIPTORS
        ]
    return fingerprints, descriptors


@dataclass(frozen=True)
class Compounds:
    """Fingerprints and descriptors, one row per compound id."""

    ids: np.ndarray
    fingerprint: np.ndarray
    descriptor: np.ndarray

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, radius: int = 2, n_bits: int = 1024):
        fingerprint, descriptor = compound_tables(list(frame["smiles"]), radius, n_bits)
        return cls(
            frame["compound_id"].to_numpy(dtype=np.int64), fingerprint, descriptor
        )

    def position(self, compound_ids) -> np.ndarray:
        """Row of each compound id in the arrays; unknown ids raise KeyError."""
        wanted = np.asarray(compound_ids)
        order = np.argsort(self.ids)
        found = np.searchsorted(self.ids[order], wanted).clip(0, len(self.ids) - 1)
        positions = order[found]
        if not np.array_equal(self.ids[positions], wanted):
            raise KeyError("unknown compound id")
        return positions


@dataclass(frozen=True)
class FeatureSpace:
    """Compounds and the bits kept for each role, fitted on training rows."""

    compounds: Compounds
    keep_drug_bits: np.ndarray
    keep_solvent_bits: np.ndarray


def used_solvents(table: Table, rows: np.ndarray) -> np.ndarray:
    """Ids of the solvents that have a positive fraction in the given rows."""
    solvent, fraction = table.solvent[rows], table.fraction[rows]
    return np.unique(solvent[(solvent != PAD) & (fraction > 0)])


def fit_feature_space(
    table: Table, compounds: Compounds, rows: np.ndarray, min_support: int
) -> FeatureSpace:
    """Keep the bits set in at least min_support training compounds of each role."""
    drugs = compounds.position(np.unique(table.drug[rows]))
    solvents = compounds.position(used_solvents(table, rows))

    def keep(positions: np.ndarray) -> np.ndarray:
        return (compounds.fingerprint[positions] > 0).sum(axis=0) >= min_support

    return FeatureSpace(compounds, keep(drugs), keep(solvents))


def mixture_weights(
    table: Table, compounds: Compounds, rows: np.ndarray
) -> sparse.csr_matrix:
    """Mole fractions as a sparse matrix: formulations by compounds."""
    solvent, fraction = table.solvent[rows], table.fraction[rows]
    used = (solvent != PAD) & (fraction > 0)
    row_index = np.nonzero(used)[0]
    column = compounds.position(solvent[used])
    shape = (len(rows), len(compounds.ids))
    return sparse.csr_matrix((fraction[used], (row_index, column)), shape=shape)


def row_features(table: Table, space: FeatureSpace, rows: np.ndarray) -> np.ndarray:
    """Drug bits, mixture bits, drug and mixture descriptors, temperature, solvents."""
    compounds = space.compounds
    weights = mixture_weights(table, compounds, rows)
    drug = compounds.position(table.drug[rows])
    solvent_count = (table.fraction[rows] > 0).sum(axis=1)
    parts = [
        compounds.fingerprint[drug][:, space.keep_drug_bits],
        weights @ compounds.fingerprint[:, space.keep_solvent_bits],
        compounds.descriptor[drug],
        weights @ compounds.descriptor,
        table.temperature[rows][:, None],
        solvent_count[:, None],
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


def component_matrix(space: FeatureSpace, role: str) -> np.ndarray:
    """Per-compound encoder inputs: log1p counts of kept bits, then descriptors."""
    keep = space.keep_drug_bits if role == "drug" else space.keep_solvent_bits
    compounds = space.compounds
    counts = np.log1p(compounds.fingerprint[:, keep])
    return np.concatenate([counts, compounds.descriptor], axis=1).astype(np.float32)
