"""Run ``python -m numpy_vector_calc`` for a quick demonstration."""

from __future__ import annotations

import numpy as np

import numpy_vector_calc as nvc


def main() -> None:
    np.set_printoptions(precision=4, suppress=True)
    a, b = [1, 2, 3], [4, 5, 6]
    print(f"Dot product            : {nvc.dot_product(a, b)}")
    print(f"Cosine similarity      : {nvc.cosine_similarity(a, b):.4f}")
    print(f"Angle (deg)            : {nvc.angle_between(a, b):.2f}")
    print(f"Projection of a onto b : {nvc.project(a, b)}")

    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    m = nvc.compose(nvc.scaling_matrix([2, 2]), nvc.rotation_matrix_2d(90, degrees=True))
    print("\nSquare scaled x2 then rotated 90 deg:")
    print(nvc.apply_transform(m, square))

    print("\nSolve [[3,1],[1,2]] x = [9,8]:", nvc.solve_linear_system([[3, 1], [1, 2]], [9, 8]))

    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 5))
    _, _, ratio = nvc.pca(x, 2)
    print("PCA explained variance ratio (top 2):", ratio)


if __name__ == "__main__":
    main()
