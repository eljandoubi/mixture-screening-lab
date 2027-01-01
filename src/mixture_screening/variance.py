"""E0: the law of total variance over drug, solvent system, composition and repeat."""

from __future__ import annotations

import numpy as np

PARTS = (
    "between_drugs",
    "between_systems",
    "between_compositions",
    "within_formulation",
)


def _means(values: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and row count of each group, in the order of np.unique(groups)."""
    inverse = np.unique(groups, return_inverse=True)[1]
    count = np.bincount(inverse).astype(float)
    return np.bincount(inverse, weights=values) / count, count


def _parent(child: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """Parent label of every child group, in the order of np.unique(child)."""
    labels, first = np.unique(child, return_index=True)
    pairs = set(zip(child.tolist(), parent.tolist(), strict=True))
    if len(pairs) != len(labels):
        raise ValueError("groups are not nested: a group has two parents")
    return parent[first]


def variance_parts(
    y: np.ndarray, drug: np.ndarray, system: np.ndarray, composition: np.ndarray
) -> dict:
    """Split Var(y) into four parts; system nests in drug and composition in system."""
    y = np.asarray(y, dtype=float)
    mean_drug, n_drug = _means(y, drug)
    mean_system, n_system = _means(y, system)
    mean_comp, n_comp = _means(y, composition)
    drug_of_system = np.searchsorted(np.unique(drug), _parent(system, drug))
    system_of_comp = np.searchsorted(np.unique(system), _parent(composition, system))
    _, comp_index = np.unique(composition, return_inverse=True)
    n = len(y)
    parts = {
        "between_drugs": float((n_drug * (mean_drug - y.mean()) ** 2).sum() / n),
        "between_systems": float(
            (n_system * (mean_system - mean_drug[drug_of_system]) ** 2).sum() / n
        ),
        "between_compositions": float(
            (n_comp * (mean_comp - mean_system[system_of_comp]) ** 2).sum() / n
        ),
        "within_formulation": float(((y - mean_comp[comp_index]) ** 2).mean()),
    }
    total = float(y.var())
    result = {"total": total, **parts}
    result.update({f"fraction_{name}": parts[name] / total for name in PARTS})
    return result
