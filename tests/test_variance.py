import numpy as np
import pytest

from mixture_screening.variance import variance_parts

# Rows: drug, system, composition, label.
#   drug A, system s1, compositions c1 (1, 3) and c2 (5, 7)
#   drug A, system s2, composition c3 (9, 11)
#   drug B, system s3, composition c4 (20, 20)
Y = np.array([1, 3, 5, 7, 9, 11, 20, 20], dtype=float)
DRUG = np.array([0, 0, 0, 0, 0, 0, 1, 1])
SYSTEM = np.array([0, 0, 0, 0, 1, 1, 2, 2])
COMPOSITION = np.array([0, 0, 1, 1, 2, 2, 3, 3])


def test_parts_of_a_hand_made_table():
    # Overall mean 9.5 and Var(y) = 364 / 8 = 45.5. Means: drugs A 6, B 20;
    # systems 4, 10, 20; compositions 2, 6, 10, 20.
    # Between drugs: (6 * 3.5**2 + 2 * 10.5**2) / 8 = 294 / 8.
    # Between systems of a drug: (4 * 2**2 + 2 * 4**2 + 0) / 8 = 48 / 8.
    # Between compositions of a system: (2 * 2**2 + 2 * 2**2) / 8 = 16 / 8.
    # Within a formulation: (2 + 2 + 2 + 0) / 8.
    parts = variance_parts(Y, DRUG, SYSTEM, COMPOSITION)
    assert parts["total"] == pytest.approx(45.5)
    assert parts["between_drugs"] == pytest.approx(36.75)
    assert parts["between_systems"] == pytest.approx(6.0)
    assert parts["between_compositions"] == pytest.approx(2.0)
    assert parts["within_formulation"] == pytest.approx(0.75)
    assert parts["fraction_between_drugs"] == pytest.approx(36.75 / 45.5)


def test_fractions_add_up_to_one_on_random_nested_data():
    rng = np.random.default_rng(0)
    drug = rng.integers(0, 5, size=300)
    system = drug * 3 + rng.integers(0, 3, size=300)
    composition = system * 4 + rng.integers(0, 4, size=300)
    y = rng.standard_normal(300) + drug
    parts = variance_parts(y, drug, system, composition)
    fractions = [
        parts[f"fraction_{name}"]
        for name in (
            "between_drugs",
            "between_systems",
            "between_compositions",
            "within_formulation",
        )
    ]
    assert sum(fractions) == pytest.approx(1.0)
    assert parts["total"] == pytest.approx(y.var())


def test_groups_that_are_not_nested_are_rejected():
    with pytest.raises(ValueError, match="nested"):
        variance_parts(Y, DRUG, SYSTEM, np.array([0, 0, 1, 1, 2, 2, 0, 0]))
