"""Pool-based active learning with three uncertainty strategies.

A Pool holds feature vectors and their (unknown) labels. Each round you pick k
rows to label, then measure how much of the pool you still need to label to
reach a target accuracy on a held-out test set.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _softmax_rows(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(scores)
    return e / e.sum(axis=1, keepdims=True)


class Pool:
    """Binary or multiclass logistic regression trained on a growing label set."""

    def __init__(self, X_pool, y_pool, X_test, y_test, seed: int = 0,
                 lr: float = 0.5, epochs: int = 300, l2: float = 1e-3):
        self.X_pool = np.asarray(X_pool, dtype=float)
        self.y_pool = np.asarray(y_pool)
        self.X_test = np.asarray(X_test, dtype=float)
        self.y_test = np.asarray(y_test)
        self.classes = np.unique(self.y_pool)
        self.seed = seed
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.rng = np.random.default_rng(seed)
        self.labeled: list[int] = []
        self.W = None
        self.b = None

    # ---------- model ----------
    def _design(self, X):
        return np.hstack([X, np.ones((len(X), 1))])

    def fit(self):
        X = self._design(self.X_pool[self.labeled])
        y = self.y_pool[self.labeled]
        n, d = X.shape
        k = len(self.classes)
        Y = np.zeros((n, k))
        Y[np.arange(n), np.searchsorted(self.classes, y)] = 1.0
        W = np.zeros((d, k))
        for _ in range(self.epochs):
            P = _softmax_rows(X @ W)
            G = X.T @ (P - Y) / n + self.l2 * W
            W -= self.lr * G
        self.W = W
        return self

    def predict_proba(self, X):
        if self.W is None:
            raise RuntimeError("call fit() first")
        return _softmax_rows(self._design(np.asarray(X, dtype=float)) @ self.W)

    def accuracy(self):
        return float((self.classes[self.predict_proba(self.X_test).argmax(axis=1)] == self.y_test).mean())

    # ---------- loop ----------
    def start(self, n_initial: int = 10):
        idx = self.rng.choice(len(self.X_pool), size=n_initial, replace=False)
        self.labeled = sorted(int(i) for i in idx)
        return self.fit()

    def query(self, strategy, k: int = 10):
        """Pick k unlabeled rows with the strategy and add them to the label set."""
        unlabeled = np.array([i for i in range(len(self.X_pool)) if i not in set(self.labeled)])
        if len(unlabeled) == 0:
            return []
        scores = strategy(self.predict_proba(self.X_pool[unlabeled]))
        pick = unlabeled[np.argsort(-scores)[:k]]
        self.labeled = sorted(set(self.labeled) | {int(i) for i in pick})
        return [int(i) for i in pick]

    def run(self, strategy, batch_size: int = 10, rounds: int = 30, target: float = 0.9,
            n_initial: int = 10):
        """Return the number of labels used at each round and when the target was hit."""
        self.start(n_initial)
        history = [(len(self.labeled), self.accuracy())]
        hit_at = None
        for _ in range(rounds):
            if history[-1][1] >= target:
                hit_at = history[-1][0]
                break
            if not self.query(strategy, batch_size):
                break
            self.fit()
            history.append((len(self.labeled), self.accuracy()))
        if hit_at is None and history[-1][1] >= target:
            hit_at = history[-1][0]
        return history, hit_at


# ---------- strategies: higher score = more worth labeling ----------
def least_confidence(proba):
    return 1.0 - proba.max(axis=1)


def margin(proba):
    if proba.shape[1] < 2:
        return np.zeros(len(proba))
    part = np.sort(proba, axis=1)[:, -2:]
    return -(part[:, 1] - part[:, 0])


def entropy(proba):
    p = np.clip(proba, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def random_sampling(proba):
    return np.random.default_rng(0).random(len(proba))
