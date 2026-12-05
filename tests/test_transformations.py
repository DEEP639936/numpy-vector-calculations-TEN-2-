import numpy as np
import pytest

from numpy_vector_calc import (
    apply_transform,
    compose,
    determinant,
    inverse,
    is_orthogonal,
    reflection_matrix_2d,
    rotation_matrix_2d,
    rotation_matrix_3d,
    scaling_matrix,
    shear_matrix_2d,
    solve_linear_system,
)


def test_rotation_2d():
    r = rotation_matrix_2d(90, degrees=True)
    np.testing.assert_allclose(apply_transform(r, [1, 0]), [0, 1], atol=1e-12)
    assert is_orthogonal(r)
    assert np.isclose(determinant(r), 1.0)


def test_rotation_3d_axis_forms_agree():
    np.testing.assert_allclose(
        rotation_matrix_3d("z", 45, degrees=True),
        rotation_matrix_3d([0, 0, 5], 45, degrees=True),
        atol=1e-12,
    )
    assert is_orthogonal(rotation_matrix_3d([1, 1, 1], 0.7))
    with pytest.raises(ValueError):
        rotation_matrix_3d("w", 1)
    with pytest.raises(ValueError):
        rotation_matrix_3d([0, 0, 0], 1)


def test_scaling_shear_reflection():
    np.testing.assert_allclose(apply_transform(scaling_matrix([2, 3]), [1, 1]), [2, 3])
    np.testing.assert_allclose(apply_transform(shear_matrix_2d(kx=1), [0, 1]), [1, 1])
    refl = reflection_matrix_2d(0)  # across x-axis
    np.testing.assert_allclose(apply_transform(refl, [1, 2]), [1, -2], atol=1e-12)
    assert np.isclose(determinant(refl), -1.0)


def test_apply_transform_batch_and_mismatch():
    pts = np.array([[1, 0], [0, 1]])
    out = apply_transform(rotation_matrix_2d(180, degrees=True), pts)
    np.testing.assert_allclose(out, -pts, atol=1e-12)
    with pytest.raises(ValueError):
        apply_transform(np.eye(3), pts)


def test_compose_order():
    # scale first, then rotate: result differs from the reverse for non-uniform scale
    s, r = scaling_matrix([2, 1]), rotation_matrix_2d(90, degrees=True)
    np.testing.assert_allclose(apply_transform(compose(s, r), [1, 0]), [0, 2], atol=1e-12)
    np.testing.assert_allclose(apply_transform(compose(r, s), [1, 0]), [0, 1], atol=1e-12)
    with pytest.raises(ValueError):
        compose()


def test_inverse_and_solve():
    a = np.array([[3.0, 1.0], [1.0, 2.0]])
    np.testing.assert_allclose(a @ inverse(a), np.eye(2), atol=1e-12)
    np.testing.assert_allclose(solve_linear_system(a, [9, 8]), [2, 3])
    with pytest.raises(ValueError):
        inverse([[1, 2], [2, 4]])
    with pytest.raises(ValueError):
        solve_linear_system([[1, 2], [2, 4]], [1, 2])
