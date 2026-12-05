"""numpy-vector-calc: production-grade NumPy vector & linear-algebra utilities."""

from .multidim import (
    attention_scores,
    batch_dot,
    batch_matmul,
    pairwise_cosine_similarity,
    pairwise_euclidean,
    pca,
    softmax,
    standardize,
)
from .transformations import (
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
from .vectors import (
    angle_between,
    cosine_similarity,
    cross_product,
    distance,
    dot_product,
    norm,
    normalize,
    project,
)

__version__ = "1.0.0"

__all__ = [
    "angle_between",
    "apply_transform",
    "attention_scores",
    "batch_dot",
    "batch_matmul",
    "compose",
    "cosine_similarity",
    "cross_product",
    "determinant",
    "distance",
    "dot_product",
    "inverse",
    "is_orthogonal",
    "norm",
    "normalize",
    "pairwise_cosine_similarity",
    "pairwise_euclidean",
    "pca",
    "project",
    "reflection_matrix_2d",
    "rotation_matrix_2d",
    "rotation_matrix_3d",
    "scaling_matrix",
    "shear_matrix_2d",
    "softmax",
    "solve_linear_system",
    "standardize",
]
