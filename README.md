# numpy-vector-calc

> **Day 1 · Task 2 — NumPy Vector Calculations**
> Linear-algebra transformations, dot products and multi-dimensional array operations, implemented as a
> typed, tested, installable Python package.

![CI](https://github.com/<your-username>/numpy-vector-calculations/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Features

| Module | Capabilities |
|---|---|
| `vectors` | dot product, norms, normalisation, distance, cosine similarity, angle, projection, cross product |
| `transformations` | 2-D/3-D rotation (incl. Rodrigues arbitrary axis), scaling, shear, reflection, composition, determinant, inverse, linear solver, orthogonality check |
| `multidim` | batched dot / matmul, pairwise Euclidean & cosine matrices, standardisation, stable softmax, scaled dot-product attention, PCA via SVD |

Engineering highlights: full type hints (`py.typed`, `mypy --strict`), input validation with clear errors,
vectorised code (no Python loops), 22 unit tests verified against naive reference implementations,
ruff linting, GitHub Actions CI on Python 3.10–3.12.

## Project structure

```
numpy-vector-calculations/
├── src/numpy_vector_calc/   # package (src layout)
│   ├── vectors.py
│   ├── transformations.py
│   ├── multidim.py
│   └── _validation.py
├── tests/                   # pytest suite
├── examples/demo.py         # worked examples
├── docs/CONCEPTS.md         # theory + interview Q&A
├── .github/workflows/ci.yml
├── pyproject.toml
└── Makefile
```

## Installation

```bash
git clone https://github.com/<your-username>/numpy-vector-calculations.git
cd numpy-vector-calculations
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Usage

```python
import numpy as np
import numpy_vector_calc as nvc

nvc.dot_product([1, 2, 3], [4, 5, 6])            # 32.0
nvc.angle_between([1, 0], [0, 1])                # 90.0

# Scale x2, then rotate 90°, applied to a batch of points (n, d)
M = nvc.compose(nvc.scaling_matrix([2, 2]), nvc.rotation_matrix_2d(90, degrees=True))
nvc.apply_transform(M, np.array([[1, 0], [0, 1]]))

# Embedding-style similarity search
nvc.pairwise_cosine_similarity(query, corpus)

# Transformer attention weights
nvc.attention_scores(Q, K)
```

Run the demo: `python -m numpy_vector_calc` or `python examples/demo.py`.

## Development

```bash
make test       # pytest + coverage
make lint       # ruff
make typecheck  # mypy --strict
```

## Design decisions

- **Row-vector convention for batches**: points are `(n, d)` and transformed as `P @ M.T`, matching ML data layout.
- **`compose(A, B)` applies A first**, then B (result is `B @ A`) — documented and tested.
- **`solve` over `inv`**: `solve_linear_system` uses `np.linalg.solve` for better numerical stability.
- **Stable numerics**: softmax subtracts the max; pairwise distances clamp tiny negatives from floating-point error.
- **Fail fast**: NaN/inf, shape mismatches and zero-vector edge cases raise `ValueError` with descriptive messages.

See [`docs/CONCEPTS.md`](docs/CONCEPTS.md) for theory and interview questions.

## License

MIT — see [LICENSE](LICENSE).
