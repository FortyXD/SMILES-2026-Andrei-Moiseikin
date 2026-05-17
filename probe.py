"""
probe.py — Hallucination probe classifier (student-implemented).

Implements ``HallucinationProbe``, a binary MLP that classifies feature
vectors as truthful (0) or hallucinated (1).  Called from ``solution.py``
via ``evaluate.run_evaluation``.  All four public methods (``fit``,
``fit_hyperparameters``, ``predict``, ``predict_proba``) must be implemented
and their signatures must not change.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class HallucinationProbe(nn.Module):
    """Binary classifier that detects hallucinations from hidden-state features.

    Extends ``torch.nn.Module``; the default architecture is a single
    hidden-layer MLP with ``StandardScaler`` pre-processing.  The network is
    built lazily in ``fit()`` once the feature dimension is known.
    """

    def __init__(self) -> None:
        super().__init__()
        self._net: nn.Sequential | None = None
        self._models = []
        self._threshold: float = 0.5

    # ------------------------------------------------------------------
    # STUDENT: Replace or extend the network definition below.
    # ------------------------------------------------------------------
    def _build_network(self, input_dim: int) -> None:
        """Instantiate the network layers.

        Called once at the start of ``fit()`` when ``input_dim`` is known.

        Args:
            input_dim: Feature vector dimensionality.
        """
        self._net = nn.Sequential(nn.Linear(input_dim, 1))

    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass — returns raw logits of shape ``(n_samples,)``.

        Args:
            x: Float tensor of shape ``(n_samples, feature_dim)``.

        Returns:
            1-D tensor of raw (pre-sigmoid) logits.
        """
        p = self.predict_proba(x.detach().cpu().numpy())[:, 1]
        logits = np.log(p / (1.0 - p))
        return torch.from_numpy(logits).to(device=x.device, dtype=x.dtype)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HallucinationProbe":
        """Train the probe on labelled feature vectors.

        Scales features with ``StandardScaler``, builds the network if needed,
        and optimises with Adam + ``BCEWithLogitsLoss``.

        Args:
            X: Feature matrix of shape ``(n_samples, feature_dim)``.
            y: Integer label vector of shape ``(n_samples,)``; 0 = truthful,
               1 = hallucinated.

        Returns:
            ``self`` (for method chaining).
        """
        x = np.asarray(X, dtype=np.float32)
        y = y.astype(int)
        self._build_network(x.shape[1])
        self._models = self._make_models(x.shape[1])

        for model in self._models:
            model.fit(x, y)

        self._threshold = self._fit_cv_threshold(x, y)
        return self

    def fit_hyperparameters(
        self, X_val: np.ndarray, y_val: np.ndarray
    ) -> "HallucinationProbe":
        """Tune the decision threshold on a validation set to maximise F1.

        The chosen threshold is stored in ``self._threshold`` and used by
        subsequent ``predict`` calls.  Call this after ``fit`` and before
        ``predict``.

        Args:
            X_val: Validation feature matrix of shape
                   ``(n_val_samples, feature_dim)``.
            y_val: Integer label vector of shape ``(n_val_samples,)``;
                   0 = truthful, 1 = hallucinated.

        Returns:
            ``self`` (for method chaining).
        """
        p = self.predict_proba(X_val)[:, 1]

        # Candidate thresholds: unique predicted probabilities plus a coarse grid.
        cuts = np.unique(np.concatenate([p, np.linspace(0.0, 1.0, 101)]))

        best_cut = 0.5
        best = (-1.0, -1.0, -1.0)
        for cut in cuts:
            pred = (p >= cut).astype(int)
            score = (
                f1_score(y_val, pred, zero_division=0),
                accuracy_score(y_val, pred),
                float(cut),
            )
            if score > best:
                best = score
                best_cut = float(cut)

        self._threshold = best_cut
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary labels for feature vectors.

        Uses the decision threshold in ``self._threshold`` (default ``0.5``;
        updated by ``fit_hyperparameters``).

        Args:
            X: Feature matrix of shape ``(n_samples, feature_dim)``.

        Returns:
            Integer array of shape ``(n_samples,)`` with values in ``{0, 1}``.
        """
        return (self.predict_proba(X)[:, 1] >= self._threshold).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability estimates.

        Args:
            X: Feature matrix of shape ``(n_samples, feature_dim)``.

        Returns:
            Array of shape ``(n_samples, 2)`` where column 1 contains the
            estimated probability of the hallucinated class (label 1).
            Used to compute AUROC.
        """
        x = np.asarray(X, dtype=np.float32)
        probs = []
        for model in self._models:
            probs.append(model.predict_proba(x)[:, 1])
        p = np.mean(probs, axis=0)
        return np.stack([1.0 - p, p], axis=1)

    @staticmethod
    def _threshold_candidates(p: np.ndarray) -> np.ndarray:
        grid = np.linspace(0.05, 0.95, 181)
        qs = np.quantile(p, np.linspace(0.02, 0.98, 97))
        return np.unique(np.concatenate([grid, qs, p]))

    def _make_models(self, dim: int):
        k = min(128, dim)

        return [
            make_pipeline(
                StandardScaler(),
                SelectKBest(f_classif, k=k),
                LogisticRegression(
                    C=0.01,
                    class_weight=None,
                    max_iter=3000,
                    random_state=11,
                    solver="liblinear",
                ),
            ),
        ]

    def _fit_cv_threshold(self, x: np.ndarray, y: np.ndarray) -> float:
        folds = 5

        cv_p = np.zeros(len(y), dtype=np.float32)
        split = StratifiedKFold(n_splits=folds, shuffle=True, random_state=23)
        for tr, val in split.split(x, y):
            fold_models = [clone(model) for model in self._make_models(x.shape[1])]
            for model in fold_models:
                model.fit(x[tr], y[tr])
            fold_p = [model.predict_proba(x[val])[:, 1] for model in fold_models]
            cv_p[val] = np.mean(fold_p, axis=0)

        best_cut = 0.5
        best = (-1.0, -1.0)
        for cut in self._threshold_candidates(cv_p):
            pred = (cv_p >= cut).astype(int)
            score = (
                accuracy_score(y, pred),
                f1_score(y, pred, zero_division=0),
            )
            if score > best:
                best = score
                best_cut = float(cut)
        return best_cut
