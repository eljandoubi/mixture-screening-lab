import numpy as np
import pytest
import torch

from mixture_screening.deepsets import (
    Ensemble,
    SetData,
    predict_members,
    train_ensemble,
)


def test_forward_pass_computed_by_hand():
    # One member, one input feature, hidden and embedding size one, and every
    # weight equal to one with zero biases: each encoder returns relu(input) and
    # the head returns relu(sum of its inputs). Solvent embedding
    # 0.25 * 1 + 0.75 * 3 = 2.5, drug embedding 2, extras 0.5 and -1, so the
    # head sees 2.5 + 2 + 0.5 - 1 = 4 and returns 4.
    net = Ensemble(members=1, drug_dim=1, solvent_dim=1, hidden=1, embedding=1, seed=0)
    with torch.no_grad():
        for weight in net.weights:
            weight.fill_(1.0)
        for bias in net.biases:
            bias.zero_()
    out = net(
        torch.tensor([[2.0]]),
        torch.tensor([[1.0], [3.0]]),
        torch.tensor([[0]]),
        torch.tensor([[[0, 1]]]),
        torch.tensor([[[0.25, 0.75]]]),
        torch.tensor([[[0.5, -1.0]]]),
    )
    assert out.shape == (1, 1)
    assert out.item() == pytest.approx(4.0)


def synthetic(n_drugs=6, n_solvents=4, rows=240, seed=0):
    rng = np.random.default_rng(seed)
    drug_effect = rng.standard_normal(n_drugs)
    solvent_effect = rng.standard_normal(n_solvents)
    drug_table = np.eye(n_drugs, dtype=np.float32)
    solvent_table = np.eye(n_solvents, dtype=np.float32)
    drug = rng.integers(0, n_drugs, rows)
    solvent = np.stack([rng.integers(0, n_solvents, rows) for _ in range(2)], axis=1)
    first = rng.uniform(0.1, 0.9, rows)
    weight = np.stack([first, 1 - first], axis=1).astype(np.float32)
    extra = rng.standard_normal((rows, 2)).astype(np.float32)
    y = (
        drug_effect[drug]
        + (weight * solvent_effect[solvent]).sum(1)
        + 0.3 * extra[:, 0]
    )
    data = SetData(drug, solvent, weight, extra)
    return (
        drug_table,
        solvent_table,
        data,
        ((y - y.mean()) / y.std()).astype(np.float32),
    )


def test_outputs_do_not_depend_on_the_order_of_the_solvents():
    drug_table, solvent_table, data, _ = synthetic()
    net = Ensemble(3, drug_table.shape[1], solvent_table.shape[1], 8, 4, seed=1)
    swapped = SetData(
        data.drug_index,
        data.solvent_index[:, ::-1].copy(),
        data.weight[:, ::-1].copy(),
        data.extra,
    )
    a = predict_members(net, drug_table, solvent_table, data)
    b = predict_members(net, drug_table, solvent_table, swapped)
    assert a.shape == (3, 240)
    assert np.allclose(a, b, atol=1e-6)


def test_members_start_from_different_weights():
    drug_table, solvent_table, data, _ = synthetic()
    net = Ensemble(3, drug_table.shape[1], solvent_table.shape[1], 8, 4, seed=1)
    out = predict_members(net, drug_table, solvent_table, data)
    assert not np.allclose(out[0], out[1])


def test_training_fits_a_simple_additive_problem():
    drug_table, solvent_table, data, y = synthetic(rows=600)
    history = train_ensemble(
        drug_table,
        solvent_table,
        data,
        y,
        members=2,
        hidden=16,
        embedding=8,
        epochs=40,
        batch_size=128,
        learning_rate=0.01,
        weight_decay=0.0,
        seed=0,
        watch={"same": data},
    )
    prediction = history.predictions["same"]
    assert prediction.shape == (40, 2, 600)
    rmse = np.sqrt(((prediction[-1].mean(axis=0) - y) ** 2).mean())
    assert rmse < 0.25  # the labels have unit variance
    assert rmse < np.sqrt(((prediction[0].mean(axis=0) - y) ** 2).mean())


def test_training_is_reproducible_for_a_seed():
    drug_table, solvent_table, data, y = synthetic(rows=200)
    kwargs = dict(
        members=2,
        hidden=8,
        embedding=4,
        epochs=5,
        batch_size=64,
        learning_rate=0.01,
        weight_decay=1e-4,
        seed=7,
        watch={"w": data},
    )
    a = train_ensemble(drug_table, solvent_table, data, y, **kwargs)
    b = train_ensemble(drug_table, solvent_table, data, y, **kwargs)
    assert np.allclose(a.predictions["w"], b.predictions["w"], atol=1e-5)
