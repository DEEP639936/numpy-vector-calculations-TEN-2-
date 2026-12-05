"""Core vector operations: dot products, norms, angles, projections."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, as_float_array, require_same_shape

_EPS = 1e-12


def dot_product(a: ArrayLike, b: ArrayLike) -> float:
    """Return the inner product ``sum(a_i * b_i)`` of two 1-D vectors."""
    va, vb = as_float_array(a, "a", 1), as_float_array(b, "b", 1)
    require_same_shape(va, vb)
    return float(np.dot(va, vb))


def norm(v: ArrayLike, order: float = 2) -> float:
    """Return the vector p-norm (default Euclidean / L2)."""
    return float(np.linalg.norm(as_float_array(v, "v", 1), ord=order))


def normalize(v: ArrayLike) -> FloatArray:
    """Return the unit vector in the direction of ``v``."""
    vec = as_float_array(v, "v", 1)
    length = np.linalg.norm(vec)
    if length < _EPS:
        raise ValueError("Cannot normalize a zero vector")
    return vec / length


def distance(a: ArrayLike, b: ArrayLike) -> float:
    """Euclidean distance between two vectors."""
    va, vb = as_float_array(a, "a", 1), as_float_array(b, "b", 1)
    require_same_shape(va, vb)
    return float(np.linalg.norm(va - vb))


def cosine_similarity(a: ArrayLike, b: ArrayLike) -> float:
    """Cosine of the angle between ``a`` and ``b`` (range ``[-1, 1]``)."""
    va, vb = as_float_array(a, "a", 1), as_float_array(b, "b", 1)
    require_same_shape(va, vb)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na < _EPS or nb < _EPS:
        raise ValueError("Cosine similarity is undefined for zero vectors")
    return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))


def angle_between(a: ArrayLike, b: ArrayLike, degrees: bool = True) -> float:
    """Angle between two vectors, in degrees (default) or radians."""
    theta = float(np.arccos(cosine_similarity(a, b)))
    return float(np.degrees(theta)) if degrees else theta


def project(a: ArrayLike, onto: ArrayLike) -> FloatArray:
    """Orthogonal projection of ``a`` onto ``onto``."""
    va, vb = as_float_array(a, "a", 1), as_float_array(onto, "onto", 1)
    require_same_shape(va, vb, ("a", "onto"))
    denom = float(np.dot(vb, vb))
    if denom < _EPS:
        raise ValueError("Cannot project onto a zero vector")
    return (np.dot(va, vb) / denom) * vb


def cross_product(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """3-D cross product."""
    va, vb = as_float_array(a, "a", 1), as_float_array(b, "b", 1)
    if va.shape != (3,) or vb.shape != (3,):
        raise ValueError("cross_product requires two 3-element vectors")
    return np.cross(va, vb)
