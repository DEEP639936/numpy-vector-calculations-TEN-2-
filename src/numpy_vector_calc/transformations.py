"""Linear-algebra transformations: rotation, scaling, shear, reflection, solving."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ._validation import FloatArray, as_float_array, require_square

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _to_radians(angle: float, degrees: bool) -> float:
    return float(np.radians(angle)) if degrees else float(angle)


def rotation_matrix_2d(angle: float, degrees: bool = False) -> FloatArray:
    """Counter-clockwise 2-D rotation matrix."""
    t = _to_radians(angle, degrees)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def rotation_matrix_3d(axis: str | ArrayLike, angle: float, degrees: bool = False) -> FloatArray:
    """3-D rotation about ``'x'``, ``'y'``, ``'z'`` or an arbitrary axis (Rodrigues' formula)."""
    if isinstance(axis, str):
        key = axis.lower()
        if key not in _AXES:
            raise ValueError("axis must be 'x', 'y', 'z' or a 3-element vector")
        k = np.array(_AXES[key])
    else:
        k = as_float_array(axis, "axis", 1)
        if k.shape != (3,):
            raise ValueError("axis vector must have 3 elements")
        length = np.linalg.norm(k)
        if length < 1e-12:
            raise ValueError("axis vector must be non-zero")
        k = k / length
    t = _to_radians(angle, degrees)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * kx + (1 - np.cos(t)) * (kx @ kx)


def scaling_matrix(factors: Sequence[float]) -> FloatArray:
    """Diagonal scaling matrix."""
    f = as_float_array(factors, "factors", 1)
    return np.diag(f)


def shear_matrix_2d(kx: float = 0.0, ky: float = 0.0) -> FloatArray:
    """2-D shear: ``x' = x + kx*y``, ``y' = y + ky*x``."""
    return np.array([[1.0, kx], [ky, 1.0]], dtype=np.float64)


def reflection_matrix_2d(line_angle: float, degrees: bool = False) -> FloatArray:
    """Reflection across a line through the origin at ``line_angle``."""
    t = _to_radians(line_angle, degrees)
    return np.array(
        [[np.cos(2 * t), np.sin(2 * t)], [np.sin(2 * t), -np.cos(2 * t)]], dtype=np.float64
    )


def apply_transform(matrix: ArrayLike, points: ArrayLike) -> FloatArray:
    """Apply ``matrix`` to one point ``(d,)`` or many points ``(n, d)``."""
    m = as_float_array(matrix, "matrix", 2)
    p = as_float_array(points, "points")
    if p.ndim not in (1, 2):
        raise ValueError("points must be 1-D (single point) or 2-D (n, d)")
    if p.shape[-1] != m.shape[1]:
        raise ValueError(
            f"Dimension mismatch: matrix expects {m.shape[1]}-D points, got {p.shape[-1]}"
        )
    return p @ m.T


def compose(*matrices: ArrayLike) -> FloatArray:
    """Combine transforms; the first argument is applied first."""
    if not matrices:
        raise ValueError("compose requires at least one matrix")
    result = as_float_array(matrices[0], "matrices[0]", 2)
    for i, m in enumerate(matrices[1:], start=1):
        nxt = as_float_array(m, f"matrices[{i}]", 2)
        if nxt.shape[1] != result.shape[0]:
            raise ValueError(f"Incompatible shapes {result.shape} and {nxt.shape}")
        result = nxt @ result
    return result


def determinant(matrix: ArrayLike) -> float:
    m = as_float_array(matrix, "matrix", 2)
    require_square(m)
    return float(np.linalg.det(m))


def inverse(matrix: ArrayLike) -> FloatArray:
    m = as_float_array(matrix, "matrix", 2)
    require_square(m)
    try:
        return np.linalg.inv(m)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Matrix is singular and cannot be inverted") from exc


def solve_linear_system(a: ArrayLike, b: ArrayLike) -> FloatArray:
    """Solve ``A x = b`` (preferred over computing ``inv(A) @ b``)."""
    am = as_float_array(a, "A", 2)
    require_square(am, "A")
    bv = as_float_array(b, "b")
    if bv.shape[0] != am.shape[0]:
        raise ValueError("A and b have incompatible shapes")
    try:
        return np.linalg.solve(am, bv)
    except np.linalg.LinAlgError as exc:
        raise ValueError("System is singular; no unique solution") from exc


def is_orthogonal(matrix: ArrayLike, atol: float = 1e-8) -> bool:
    """True if ``M^T M == I`` within tolerance."""
    m = as_float_array(matrix, "matrix", 2)
    require_square(m)
    return bool(np.allclose(m.T @ m, np.eye(m.shape[0]), atol=atol))
