from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler


class HallucinationProbe(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._scaler = StandardScaler()
        self._pca = PCA(n_components=128)
        self._clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="lbfgs")
        self._threshold: float = 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _preprocess(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            X = self._scaler.fit_transform(X)
            X = self._pca.fit_transform(X)
        else:
            X = self._scaler.transform(X)
            X = self._pca.transform(X)
        return X

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        X_p = self._preprocess(X, fit=True)
        self._clf.fit(X_p, y)
        return self

    def fit_hyperparameters(self, X_val: np.ndarray, y_val: np.ndarray) -> "HallucinationProbe":
        probs = self.predict_proba(X_val)[:, 1]
        candidates = np.unique(np.concatenate([probs, np.linspace(0.0, 1.0, 101)]))
        best_threshold, best_f1 = 0.5, -1.0
        for t in candidates:
            score = f1_score(y_val, (probs >= t).astype(int), zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = float(t)
        self._threshold = best_threshold
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self._threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(self._preprocess(X))
