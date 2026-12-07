"""Custom PyTorch MLP classifier compatible with scikit-learn pipelines and CV."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from torch.utils.data import DataLoader, TensorDataset


class PoseMLPNet(nn.Module):
    """Multi-Layer Perceptron for tabular joint-angle statistics."""

    def __init__(self, in_features: int, hidden_sizes: tuple[int, ...], num_classes: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = in_features
        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn wrapper around PoseMLPNet for Pipeline and GridSearchCV."""

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 40,
        batch_size: int = 32,
        random_state: int = 42,
    ):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> PyTorchMLPClassifier:
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)

        self.classes_ = np.unique(y_arr)
        y_idx = np.searchsorted(self.classes_, y_arr)

        torch.manual_seed(self.random_state)
        self.net_ = PoseMLPNet(
            in_features=X_arr.shape[1],
            hidden_sizes=self.hidden_sizes,
            num_classes=len(self.classes_),
            dropout=self.dropout,
        )

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        # BatchNorm1d requires at least 2 samples in a batch during training
        drop_last = len(X_arr) > self.batch_size and (len(X_arr) % self.batch_size == 1)
        dataset = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_idx))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=drop_last)

        self.loss_history_: list[float] = []
        self.net_.train()
        for _ in range(self.epochs):
            epoch_loss = 0.0
            total = 0
            for batch_x, batch_y in loader:
                optimizer.zero_grad()
                logits = self.net_(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item() * len(batch_y)
                total += len(batch_y)
            self.loss_history_.append(epoch_loss / max(total, 1))

        self.net_.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.net_.eval()
        X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            logits = self.net_(X_tensor)
            probs = torch.softmax(logits, dim=1).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        best_idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[best_idx]