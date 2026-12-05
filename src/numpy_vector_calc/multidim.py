"""Vectorised multi-dimensional array operations commonly used in ML pipelines."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, as_float_array, require_same_shape

_EPS = 1e-12


def batch_dot(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Row-wise dot products of two ``(n, d)`` matrices -> ``(n,)``."""
    ma, mb = as_float_array(a, "a", 2), as_float_array(b, "b", 2)
    require_same_shape(ma, mb)
    return np.einsum("ij,ij->i", ma, mb)


def batch_matmul(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Batched matrix product: ``(B, n, m) @ (B, m, p) -> (B, n, p)``."""
    ta, tb = as_float_array(a, "a", 3), as_float_array(b, "b", 3)
    if ta.shape[0] != tb.shape[0] or ta.shape[2] != tb.shape[1]:
        raise ValueError(f"Incompatible batch shapes {ta.shape} and {tb.shape}")
    return np.matmul(ta, tb)


def pairwise_euclidean(x: ArrayLike, y: ArrayLike | None = None) -> FloatArray:
    """All-pairs Euclidean distances via broadcasting: ``(n, d), (m, d) -> (n, m)``."""
    mx = as_float_array(x, "x", 2)
    my = mx if y is None else as_float_array(y, "y", 2)
    if mx.shape[1] != my.shape[1]:
        raise ValueError("x and y must have the same number of features")
    sq = (mx**2).sum(1)[:, None] + (my**2).sum(1)[None, :] - 2.0 * (mx @ my.T)
    return np.sqrt(np.maximum(sq, 0.0))


def pairwise_cosine_similarity(x: ArrayLike, y: ArrayLike | None = None) -> FloatArray:
    """All-pairs cosine similarity: ``(n, d), (m, d) -> (n, m)``."""
    mx = as_float_array(x, "x", 2)
    my = mx if y is None else as_float_array(y, "y", 2)
    if mx.shape[1] != my.shape[1]:
        raise ValueError("x and y must have the same number of features")
    nx, ny = np.linalg.norm(mx, axis=1, keepdims=True), np.linalg.norm(my, axis=1, keepdims=True)
    if (nx < _EPS).any() or (ny < _EPS).any():
        raise ValueError("Cosine similarity is undefined for zero rows")
    return np.clip((mx / nx) @ (my / ny).T, -1.0, 1.0)


def standardize(x: ArrayLike, axis: int = 0) -> FloatArray:
    """Z-score normalise along ``axis`` (constant features map to 0)."""
    m = as_float_array(x, "x")
    mean = m.mean(axis=axis, keepdims=True)
    std = m.std(axis=axis, keepdims=True)
    return (m - mean) / np.where(std < _EPS, 1.0, std)


def softmax(x: ArrayLike, axis: int = -1) -> FloatArray:
    """Numerically stable softmax."""
    m = as_float_array(x, "x")
    shifted = m - m.max(axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=axis, keepdims=True)


def attention_scores(q: ArrayLike, k: ArrayLike) -> FloatArray:
    """Scaled dot-product attention weights ``softmax(Q K^T / sqrt(d))``."""
    mq, mk = as_float_array(q, "q", 2), as_float_array(k, "k", 2)
    if mq.shape[1] != mk.shape[1]:
        raise ValueError("q and k must share the same feature dimension")
    return softmax(mq @ mk.T / np.sqrt(mq.shape[1]), axis=-1)


def pca(x: ArrayLike, n_components: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """PCA via SVD. Returns ``(projected, components, explained_variance_ratio)``."""
    m = as_float_array(x, "x", 2)
    n, d = m.shape
    if not 1 <= n_components <= min(n, d):
        raise ValueError(f"n_components must be in [1, {min(n, d)}]")
    centered = m - m.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    var = s**2 / max(n - 1, 1)
    total = var.sum()
    ratio = var / total if total > _EPS else np.zeros_like(var)
    components = vt[:n_components]
    return centered @ components.T, components, ratio[:n_components]
