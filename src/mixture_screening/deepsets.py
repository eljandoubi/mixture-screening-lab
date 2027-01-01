"""A batched ensemble of Deep Sets networks for drug in solvent mixture rows."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class SetData:
    """Rows as indices into the drug and solvent tables plus row level inputs."""

    drug_index: np.ndarray
    solvent_index: np.ndarray
    weight: np.ndarray
    extra: np.ndarray

    def __len__(self) -> int:
        return len(self.drug_index)

    def take(self, rows: np.ndarray) -> "SetData":
        return SetData(
            self.drug_index[rows],
            self.solvent_index[rows],
            self.weight[rows],
            self.extra[rows],
        )


@dataclass
class History:
    """The trained ensemble and its predictions after every epoch."""

    net: "Ensemble"
    predictions: dict[str, np.ndarray]


class Ensemble(nn.Module):
    """Independent Deep Sets networks stacked along the first dimension."""

    def __init__(
        self,
        members: int,
        drug_dim: int,
        solvent_dim: int,
        hidden: int,
        embedding: int,
        seed: int,
    ):
        super().__init__()
        self.members = members
        generator = torch.Generator().manual_seed(seed)
        sizes = [
            (solvent_dim, hidden),
            (hidden, embedding),
            (drug_dim, hidden),
            (hidden, embedding),
            (2 * embedding + 2, hidden),
            (hidden, 1),
        ]
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for fan_in, fan_out in sizes:
            bound = 1.0 / np.sqrt(fan_in)
            uniform = torch.rand(members, fan_in, fan_out, generator=generator)
            self.weights.append(nn.Parameter((2.0 * uniform - 1.0) * bound))
            self.biases.append(nn.Parameter(torch.zeros(members, 1, fan_out)))

    def _encode(self, table: torch.Tensor, first: int, second: int) -> torch.Tensor:
        x = table.unsqueeze(0).expand(self.members, -1, -1)
        hidden = torch.relu(torch.baddbmm(self.biases[first], x, self.weights[first]))
        return torch.baddbmm(self.biases[second], hidden, self.weights[second])

    def forward(
        self,
        drug_table: torch.Tensor,
        solvent_table: torch.Tensor,
        drug_index: torch.Tensor,
        solvent_index: torch.Tensor,
        weight: torch.Tensor,
        extra: torch.Tensor,
    ) -> torch.Tensor:
        """Predictions of shape [members, rows] for one batch per member."""
        members, rows, slots = solvent_index.shape
        solvent = self._encode(solvent_table, 0, 1)
        drug = self._encode(drug_table, 2, 3)
        size = solvent.shape[-1]
        flat = solvent_index.reshape(members, rows * slots, 1).expand(-1, -1, size)
        picked = torch.gather(solvent, 1, flat).reshape(members, rows, slots, size)
        mixture = (picked * weight.unsqueeze(-1)).sum(dim=2)
        own = torch.gather(drug, 1, drug_index.unsqueeze(-1).expand(-1, -1, size))
        joined = torch.cat([mixture, own, extra], dim=2)
        hidden = torch.relu(torch.baddbmm(self.biases[4], joined, self.weights[4]))
        return torch.baddbmm(self.biases[5], hidden, self.weights[5]).squeeze(2)


def _tensors(data: SetData) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(np.ascontiguousarray(data.drug_index, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(data.solvent_index, dtype=np.int64)),
        torch.from_numpy(np.ascontiguousarray(data.weight, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(data.extra, dtype=np.float32)),
    )


def predict_members(
    net: Ensemble,
    drug_table: np.ndarray,
    solvent_table: np.ndarray,
    data: SetData,
    chunk: int = 8192,
) -> np.ndarray:
    """Predictions of every member for every row, shape [members, rows]."""
    tables = (torch.from_numpy(drug_table), torch.from_numpy(solvent_table))
    drug, solvent, weight, extra = _tensors(data)
    out = np.empty((net.members, len(data)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(data), chunk):
            part = slice(start, start + chunk)
            batch = [
                drug[part].unsqueeze(0).expand(net.members, -1),
                solvent[part].unsqueeze(0).expand(net.members, -1, -1),
                weight[part].unsqueeze(0).expand(net.members, -1, -1),
                extra[part].unsqueeze(0).expand(net.members, -1, -1),
            ]
            out[:, part] = net(*tables, *batch).numpy()
    return out


def train_ensemble(
    drug_table: np.ndarray,
    solvent_table: np.ndarray,
    data: SetData,
    y: np.ndarray,
    *,
    members: int,
    hidden: int,
    embedding: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
    watch: dict[str, SetData],
) -> History:
    """Train all members with Adam; record the watch predictions each epoch."""
    net = Ensemble(
        members, drug_table.shape[1], solvent_table.shape[1], hidden, embedding, seed
    )
    optimizer = torch.optim.Adam(
        net.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    tables = (torch.from_numpy(drug_table), torch.from_numpy(solvent_table))
    drug, solvent, weight, extra = _tensors(data)
    target = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    shuffler = torch.Generator().manual_seed(seed + 1)
    n = len(data)
    predictions = {
        name: np.empty((epochs, members, len(rows)), dtype=np.float32)
        for name, rows in watch.items()
    }
    for epoch in range(epochs):
        net.train()
        order = torch.stack(
            [torch.randperm(n, generator=shuffler) for _ in range(members)]
        )
        for start in range(0, n, batch_size):
            rows = order[:, start : start + batch_size]
            out = net(*tables, drug[rows], solvent[rows], weight[rows], extra[rows])
            loss = ((out - target[rows]) ** 2).mean(dim=1).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        net.eval()
        for name, rows in watch.items():
            predictions[name][epoch] = predict_members(
                net, drug_table, solvent_table, rows
            )
    return History(net, predictions)
