"""Torch sequence models over layer tokens: a BiLSTM and a small Transformer.

These exist to answer one question, not to win a leaderboard: does the *order and
shape* of the layer sequence carry anything the aggregate features do not? The
learning curve in ``docs/benchmark-dataset.md`` already says more data will not help,
so a sequence model has to earn its place here or not at all.

Both models score one (circuit, device) pair, and are trained with the same listwise
softmax objective as ``ListwiseSoftmaxRanker``: the softmax runs over the candidates
of one circuit, against the tie-aware relevance. Torch is optional - importing this
module never requires it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def _require_torch():
    if not torch_available():
        raise ModuleNotFoundError("torch is required; install it with `pip install torch`")
    import torch

    return torch


def _pad_batch(sequences, torch):
    lengths = [len(sequence) for sequence in sequences]
    width = max(lengths)
    features = len(sequences[0][0])
    batch = torch.zeros(len(sequences), width, features)
    mask = torch.zeros(len(sequences), width, dtype=torch.bool)
    for index, sequence in enumerate(sequences):
        tensor = torch.as_tensor(np.asarray(sequence, dtype=np.float32))
        batch[index, : len(sequence)] = tensor
        mask[index, : len(sequence)] = True
    return batch, mask


def _build_network(kind: str, n_features: int, hidden: int, layers: int, heads: int,
                   dropout: float):
    torch = _require_torch()
    nn = torch.nn

    class LSTMNet(nn.Module):
        """BiLSTM + masked attention pooling."""

        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(n_features)
            self.recurrent = nn.LSTM(n_features, hidden, num_layers=layers,
                                     batch_first=True, bidirectional=True,
                                     dropout=dropout if layers > 1 else 0.0)
            self.attention = nn.Linear(2 * hidden, 1)
            self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(),
                                      nn.Linear(hidden, 1))

        def forward(self, batch, mask):
            hidden, _ = self.recurrent(self.norm(batch))
            logits = self.attention(hidden).squeeze(-1).masked_fill(~mask, -1e9)
            weights = torch.softmax(logits, dim=1).unsqueeze(-1)
            pooled = (hidden * weights).sum(dim=1)
            return self.head(pooled).squeeze(-1)

    class TransformerNet(nn.Module):
        """Small transformer encoder with a learned CLS token."""

        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(n_features)
            self.project = nn.Linear(n_features, hidden)
            self.cls = nn.Parameter(torch.zeros(1, 1, hidden))
            self.position = nn.Parameter(torch.zeros(1, 64, hidden))
            encoder_layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=heads,
                                                       dim_feedforward=2 * hidden,
                                                       dropout=dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
            self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))

        def forward(self, batch, mask):
            projected = self.project(self.norm(batch))
            width = projected.shape[1]
            projected = projected + self.position[:, 1:width + 1]
            cls = self.cls.expand(projected.shape[0], -1, -1) + self.position[:, :1]
            tokens = torch.cat([cls, projected], dim=1)
            padding = torch.cat([torch.zeros(mask.shape[0], 1, dtype=torch.bool,
                                             device=mask.device), mask], dim=1)
            encoded = self.encoder(tokens, src_key_padding_mask=~padding)
            return self.head(encoded[:, 0]).squeeze(-1)

    if kind == "lstm":
        return LSTMNet()
    if kind == "transformer":
        return TransformerNet()
    raise ValueError(f"Unknown sequence model: {kind}")


def _group_targets(relevance: np.ndarray, temperature: float) -> np.ndarray:
    weights = np.exp((relevance - relevance.max()) / temperature)
    return weights / weights.sum()


def fit_out_of_fold(kind: str, sequences, labels: pd.DataFrame, fold_of: dict,
                    epochs: int = 120, patience: int = 15, learning_rate: float = 3e-3,
                    hidden: int = 32, layers: int = 2, heads: int = 4, dropout: float = 0.1,
                    weight_decay: float = 1e-4, temperature: float = 0.3,
                    val_fraction: float = 0.25, seed: int = 0,
                    label_column: str = "ground_truth_relevance") -> np.ndarray:
    """Grouped cross-validation with early stopping on a slice of the training circuits."""
    torch = _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)

    groups = labels["circuit_id"].to_numpy()
    relevance = labels[label_column].to_numpy(dtype=float)
    missing = sorted(set(groups) - set(fold_of))
    if missing:
        raise ValueError(f"Fold assignment missing for circuits: {missing[:5]}")
    folds = np.array([fold_of[circuit] for circuit in groups])
    features = len(sequences[0][0])
    scores = np.full(len(labels), np.nan)
    generator = np.random.default_rng(seed)

    for fold in np.unique(folds):
        test_index = np.flatnonzero(folds == fold)
        train_index = np.flatnonzero(folds != fold)
        if not len(train_index) or not len(test_index):
            continue

        circuits = sorted(set(groups[train_index]))
        generator.shuffle(circuits)
        holdout = set(circuits[: max(1, int(len(circuits) * val_fraction))])
        validation = np.array([index for index in train_index if groups[index] in holdout])
        fitting = np.array([index for index in train_index if groups[index] not in holdout])
        if not len(fitting):
            fitting, validation = train_index, train_index

        network = _build_network(kind, features, hidden, layers, heads, dropout)
        optimiser = torch.optim.Adam(network.parameters(), lr=learning_rate,
                                     weight_decay=weight_decay)

        def loss_on(indices):
            total, count = 0.0, 0
            for circuit in sorted(set(groups[indices])):
                rows = indices[groups[indices] == circuit]
                batch, mask = _pad_batch([sequences[i] for i in rows], torch)
                logits = network(batch, mask)
                target = torch.as_tensor(_group_targets(relevance[rows], temperature),
                                         dtype=logits.dtype)
                total = total + torch.nn.functional.cross_entropy(logits.unsqueeze(0),
                                                                  target.unsqueeze(0))
                count += 1
            return total / max(count, 1)

        best_loss, best_state, stale = float("inf"), None, 0
        for _ in range(epochs):
            network.train()
            optimiser.zero_grad()
            loss = loss_on(fitting)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimiser.step()
            network.eval()
            with torch.no_grad():
                current = float(loss_on(validation))
            if current < best_loss - 1e-5:
                best_loss, stale = current, 0
                best_state = {key: value.detach().clone() for key, value in network.state_dict().items()}
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is not None:
            network.load_state_dict(best_state)

        network.eval()
        with torch.no_grad():
            batch, mask = _pad_batch([sequences[i] for i in test_index], torch)
            scores[test_index] = network(batch, mask).numpy()

    if np.isnan(scores).any():
        raise ValueError("Some pairs were never predicted; check the fold assignment")
    return scores


def fit_on_sequences(kind: str, train_sequences, train_labels: pd.DataFrame,
                     test_sequences, epochs: int = 120, patience: int = 15,
                     learning_rate: float = 3e-3, hidden: int = 32, layers: int = 2,
                     heads: int = 4, dropout: float = 0.1, weight_decay: float = 1e-4,
                     temperature: float = 0.3, val_fraction: float = 0.2,
                     seed: int = 0, label_column: str = "ground_truth_relevance") -> np.ndarray:
    """Train on one set of circuits and score another (used for the unseen-device test)."""
    torch = _require_torch()
    torch.manual_seed(seed)
    np.random.seed(seed)
    groups = train_labels["circuit_id"].to_numpy()
    relevance = train_labels[label_column].to_numpy(dtype=float)
    generator = np.random.default_rng(seed)
    circuits = sorted(set(groups))
    generator.shuffle(circuits)
    holdout = set(circuits[: max(1, int(len(circuits) * val_fraction))])
    validation = np.array([i for i, circuit in enumerate(groups) if circuit in holdout])
    fitting = np.array([i for i, circuit in enumerate(groups) if circuit not in holdout])

    network = _build_network(kind, len(train_sequences[0][0]), hidden, layers, heads, dropout)
    optimiser = torch.optim.Adam(network.parameters(), lr=learning_rate, weight_decay=weight_decay)

    def loss_on(indices):
        total, count = 0.0, 0
        for circuit in sorted(set(groups[indices])):
            rows = indices[groups[indices] == circuit]
            batch, mask = _pad_batch([train_sequences[i] for i in rows], torch)
            logits = network(batch, mask)
            target = torch.as_tensor(_group_targets(relevance[rows], temperature), dtype=logits.dtype)
            total = total + torch.nn.functional.cross_entropy(logits.unsqueeze(0), target.unsqueeze(0))
            count += 1
        return total / max(count, 1)

    best_loss, best_state, stale = float("inf"), None, 0
    for _ in range(epochs):
        network.train()
        optimiser.zero_grad()
        loss_on(fitting).backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimiser.step()
        network.eval()
        with torch.no_grad():
            current = float(loss_on(validation))
        if current < best_loss - 1e-5:
            best_loss, stale = current, 0
            best_state = {k: v.detach().clone() for k, v in network.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        network.load_state_dict(best_state)

    network.eval()
    with torch.no_grad():
        batch, mask = _pad_batch(test_sequences, torch)
        return network(batch, mask).numpy()
