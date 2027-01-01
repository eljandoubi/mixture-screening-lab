import numpy as np
import pandas as pd
import pytest

from mixture_screening.data import PAD, Table
from mixture_screening.features import (
    Compounds,
    component_matrix,
    compound_tables,
    fit_feature_space,
    row_features,
)


def tiny_compounds(ids=(0, 1, 2)):
    fingerprint = np.array([[2, 0, 1, 0], [0, 4, 0, 0], [1, 0, 0, 2]], dtype=np.float32)
    descriptor = np.array(
        [[1, 2, 3, 4, 5], [10, 20, 30, 40, 50], [0, 0, 0, 0, 10]], dtype=np.float32
    )
    return Compounds(np.array(ids), fingerprint, descriptor)


def tiny_table(solvent, fraction, drug=(0,), temperature=(300.0,)):
    n = len(drug)
    frame = pd.DataFrame({"compound_id": [0, 1, 2]})
    return Table(
        y=np.zeros(n),
        temperature=np.asarray(temperature, dtype=float),
        drug=np.asarray(drug, dtype=np.int64),
        solvent=np.asarray(solvent, dtype=np.int64),
        fraction=np.asarray(fraction, dtype=float),
        compounds=frame,
    )


def test_two_solvent_example_computed_by_hand():
    # Mixture fingerprint = 0.25 * [0, 4, 0, 0] + 0.75 * [1, 0, 0, 2]
    #                     = [0.75, 1.0, 0.0, 1.5].
    # Mixture descriptors = 0.25 * [10, 20, 30, 40, 50] + 0.75 * [0, 0, 0, 0, 10]
    #                     = [2.5, 5.0, 7.5, 10.0, 20.0].
    table = tiny_table([[1, 2]], [[0.25, 0.75]])
    compounds = tiny_compounds()
    space = fit_feature_space(table, compounds, np.array([0]), min_support=0)
    x = row_features(table, space, np.array([0]))
    expected = [
        [2, 0, 1, 0],
        [0.75, 1.0, 0.0, 1.5],
        [1, 2, 3, 4, 5],
        [2.5, 5.0, 7.5, 10.0, 20.0],
        [300.0],
        [2],
    ]
    assert x.shape == (1, 20)
    assert x[0].tolist() == [v for part in expected for v in part]


def test_features_do_not_depend_on_the_order_of_the_solvents():
    compounds = tiny_compounds()
    a = tiny_table([[1, 2]], [[0.25, 0.75]])
    b = tiny_table([[2, 1]], [[0.75, 0.25]])
    space = fit_feature_space(a, compounds, np.array([0]), min_support=0)
    rows = np.array([0])
    assert np.array_equal(row_features(a, space, rows), row_features(b, space, rows))


def test_a_solvent_with_zero_fraction_and_padding_change_nothing():
    compounds = tiny_compounds()
    pure = tiny_table([[1, PAD]], [[1.0, 0.0]])
    listed = tiny_table([[1, 2]], [[1.0, 0.0]])
    space = fit_feature_space(pure, compounds, np.array([0]), min_support=0)
    rows = np.array([0])
    assert np.array_equal(
        row_features(pure, space, rows), row_features(listed, space, rows)
    )
    assert row_features(pure, space, rows)[0, -1] == 1  # one solvent counted


def test_bits_need_support_among_training_compounds_only():
    fingerprint = np.array(
        [
            [1, 0, 1, 0],  # drug 0 (training)
            [1, 1, 0, 0],  # drug 3 (training)
            [1, 0, 0, 1],  # drug 4 (test only)
            [0, 1, 0, 0],  # solvent 1
            [0, 1, 1, 0],  # solvent 2
        ],
        dtype=np.float32,
    )
    compounds = Compounds(
        np.array([0, 3, 4, 1, 2]), fingerprint, np.zeros((5, 5), dtype=np.float32)
    )
    table = Table(
        y=np.zeros(3),
        temperature=np.full(3, 300.0),
        drug=np.array([0, 3, 4]),
        solvent=np.array([[1, 2], [1, 2], [1, 2]]),
        fraction=np.full((3, 2), 0.5),
        compounds=pd.DataFrame({"compound_id": [0, 3, 4, 1, 2]}),
    )
    space = fit_feature_space(table, compounds, np.array([0, 1]), min_support=2)
    # Drug bits set in both training drugs: bit 0 only. Solvent bits set in both
    # training solvents: bit 1 only. Bit 3 of the test drug is never kept.
    assert space.keep_drug_bits.tolist() == [True, False, False, False]
    assert space.keep_solvent_bits.tolist() == [False, True, False, False]
    x = row_features(table, space, np.array([0, 1, 2]))
    assert x.shape[1] == 1 + 1 + 5 + 5 + 1 + 1


def test_component_matrix_holds_log_counts_and_descriptors_of_the_kept_bits():
    compounds = tiny_compounds()
    table = tiny_table([[1, 2]], [[0.25, 0.75]])
    space = fit_feature_space(table, compounds, np.array([0]), min_support=0)
    drugs = component_matrix(space, "drug")
    assert drugs.shape == (3, 4 + 5)
    # log1p of the count 2 of compound 0 in bit 0.
    assert drugs[0, 0] == pytest.approx(np.log(3.0))
    assert drugs[0, 4:].tolist() == [1, 2, 3, 4, 5]


def test_position_maps_ids_to_rows_and_rejects_unknown_ids():
    compounds = tiny_compounds(ids=(7, 3, 5))
    assert compounds.position(np.array([3, 7, 5, 3])).tolist() == [1, 0, 2, 1]
    with pytest.raises(KeyError):
        compounds.position(np.array([4]))


def test_morgan_count_fingerprint_counts_repeated_environments():
    fingerprint, descriptor = compound_tables(["C", "CC", "CCO", "OCC"])
    assert fingerprint.shape == (4, 1024)
    # Methane has one atom environment; ethane has two identical CH3 atoms.
    assert fingerprint[0].sum() == 1
    assert fingerprint[1].max() == 2
    # The fingerprint does not depend on the atom order of the SMILES string.
    assert np.array_equal(fingerprint[2], fingerprint[3])


def test_descriptors_of_ethanol():
    _, descriptor = compound_tables(["CCO"])
    log_p, tpsa, weight, donors, acceptors = descriptor[0]
    assert tpsa == pytest.approx(20.23, abs=0.01)  # one hydroxyl group
    assert weight == pytest.approx(2 * 12.011 + 6 * 1.008 + 15.999, abs=0.01)
    assert (donors, acceptors) == (1, 1)
    assert np.isfinite(log_p)
