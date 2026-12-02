"""Conformal set-valued geolocation: "within this region, with 90% coverage".

A point estimate is the wrong output for an ambiguous scene. Following the plan's
calibration rung, we calibrate on validation probabilities and emit a *set* of candidate
cities whose empirical coverage on test is >= 1 - alpha (split-conformal, Sadinle-style
class-set construction).

The guarantee is marginal over exchangeable calibration and test points, and it is **not**
automatic in this pipeline: the same validation split also picks the checkpoint, which makes
its probabilities slightly optimistic, and under a city-grouped split the calibration units
are whole cities -- a handful of them -- so the quantile itself is noisy. Compute the sets,
then quote the empirical coverage you actually got next to the mean set size.
"""

from __future__ import annotations

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _cumulative_rank_scores(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """For each sample: mass that must be included before the true class is covered."""
    order = np.argsort(-probs, axis=1)
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_probs, axis=1)
    pos = (order == y[:, None]).argmax(axis=1)
    return cum[np.arange(len(y)), pos]


def calibrate(logits_val: np.ndarray, y_val: np.ndarray, alpha: float = 0.1) -> float:
    probs = _softmax(logits_val)
    scores = _cumulative_rank_scores(probs, y_val)
    n = len(scores)
    k = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, k, method="higher"))


def predict_sets(logits: np.ndarray, q: float) -> list[list[int]]:
    probs = _softmax(logits)
    order = np.argsort(-probs, axis=1)
    sorted_probs = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_probs, axis=1)
    sets = []
    for row_order, row_cum in zip(order, cum):
        k = int(np.searchsorted(row_cum, q, side="left")) + 1
        sets.append(row_order[: min(k, row_cum.size)].tolist())
    return sets


def evaluate(logits_val, y_val, logits_test, y_test, alpha: float = 0.1) -> dict:
    q = calibrate(logits_val, y_val, alpha)
    sets = predict_sets(logits_test, q)
    covered = [int(y in s) for y, s in zip(y_test.tolist(), sets)]
    sizes = np.array([len(s) for s in sets])
    return {
        "alpha": alpha,
        "target_coverage": 1 - alpha,
        "quantile": q,
        "coverage": float(np.mean(covered)),
        "mean_set_size": float(sizes.mean()),
        "median_set_size": float(np.median(sizes)),
        "singleton_rate": float((sizes == 1).mean()),
        "note": "coverage is empirical on the test split; report it next to set size, "
                "because coverage alone is trivial to inflate with huge sets",
    }
