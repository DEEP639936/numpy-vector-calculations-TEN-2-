import numpy as np
import pytest

from numpy_vector_calc import (
    attention_scores,
    batch_dot,
    batch_matmul,
    pairwise_cosine_similarity,
    pairwise_euclidean,
    pca,
    softmax,
    standardize,
)

RNG = np.random.default_rng(0)


def test_batch_dot_matches_loop():
    a, b = RNG.normal(size=(6, 4)), RNG.normal(size=(6, 4))
    np.testing.assert_allclose(batch_dot(a, b), [np.dot(x, y) for x, y in zip(a, b, strict=True)])


def test_batch_matmul():
    a, b = RNG.normal(size=(3, 2, 4)), RNG.normal(size=(3, 4, 5))
    assert batch_matmul(a, b).shape == (3, 2, 5)
    with pytest.raises(ValueError):
        batch_matmul(a, a)


def test_pairwise_euclidean_matches_naive():
    x, y = RNG.normal(size=(5, 3)), RNG.normal(size=(4, 3))
    naive = np.array([[np.linalg.norm(i - j) for j in y] for i in x])
    np.testing.assert_allclose(pairwise_euclidean(x, y), naive, atol=1e-10)
    assert np.allclose(np.diag(pairwise_euclidean(x)), 0.0, atol=1e-7)


def test_pairwise_cosine():
    x = np.array([[1.0, 0.0], [0.0, 1.0]])
    np.testing.assert_allclose(pairwise_cosine_similarity(x), np.eye(2), atol=1e-12)
    with pytest.raises(ValueError):
        pairwise_cosine_similarity([[0, 0], [1, 1]])


def test_standardize():
    z = standardize(RNG.normal(5, 3, size=(200, 3)))
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-10)
    np.testing.assert_allclose(z.std(0), 1, atol=1e-10)
    np.testing.assert_allclose(standardize([[1, 5], [1, 7]])[:, 0], [0, 0])


def test_softmax_stable_and_normalised():
    out = softmax([[1000.0, 1001.0, 1002.0]])
    assert np.isfinite(out).all()
    assert np.isclose(out.sum(), 1.0)


def test_attention_scores_rows_sum_to_one():
    w = attention_scores(RNG.normal(size=(4, 8)), RNG.normal(size=(6, 8)))
    assert w.shape == (4, 6)
    np.testing.assert_allclose(w.sum(1), 1.0)


def test_pca_shapes_and_variance():
    x = RNG.normal(size=(50, 4)) @ np.diag([5, 2, 1, 0.1])
    proj, comps, ratio = pca(x, 2)
    assert proj.shape == (50, 2) and comps.shape == (2, 4)
    assert ratio[0] > ratio[1] and ratio.sum() <= 1.0
    with pytest.raises(ValueError):
        pca(x, 10)
