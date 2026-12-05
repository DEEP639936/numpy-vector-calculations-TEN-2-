import numpy as np
import pytest

from numpy_vector_calc import (
    angle_between,
    cosine_similarity,
    cross_product,
    distance,
    dot_product,
    norm,
    normalize,
    project,
)


def test_dot_product():
    assert dot_product([1, 2, 3], [4, 5, 6]) == 32.0


def test_dot_product_shape_mismatch():
    with pytest.raises(ValueError):
        dot_product([1, 2], [1, 2, 3])


def test_rejects_nan_and_non_numeric():
    with pytest.raises(ValueError):
        dot_product([1, np.nan], [1, 2])
    with pytest.raises(TypeError):
        dot_product(["a", "b"], [1, 2])


def test_norm_and_normalize():
    assert norm([3, 4]) == 5.0
    assert np.isclose(np.linalg.norm(normalize([3, 4])), 1.0)
    with pytest.raises(ValueError):
        normalize([0, 0])


def test_distance():
    assert distance([0, 0], [3, 4]) == 5.0


def test_cosine_and_angle():
    assert np.isclose(cosine_similarity([1, 0], [0, 1]), 0.0)
    assert np.isclose(angle_between([1, 0], [0, 1]), 90.0)
    assert np.isclose(angle_between([1, 0], [-1, 0]), 180.0)
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 1])


def test_project():
    np.testing.assert_allclose(project([2, 3], [1, 0]), [2, 0])
    with pytest.raises(ValueError):
        project([1, 1], [0, 0])


def test_cross_product():
    np.testing.assert_allclose(cross_product([1, 0, 0], [0, 1, 0]), [0, 0, 1])
    with pytest.raises(ValueError):
        cross_product([1, 2], [3, 4])
