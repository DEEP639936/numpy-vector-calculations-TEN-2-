# Concepts, Technology & Interview Q&A

## 1. Task introduction
**Goal:** use NumPy to perform linear-algebra transformations, dot products and multi-dimensional array
operations. These are the mathematical primitives behind nearly all of machine learning: a neural-network layer
is `y = XW + b`, embeddings are compared with dot products, and PCA is an SVD.

## 2. Technology
- **Python 3.10+** – language.
- **NumPy** – N-dimensional arrays (`ndarray`) with C-speed vectorised ops, broadcasting, `linalg`, `einsum`.
- **pytest / pytest-cov** – testing and coverage.
- **ruff** – linting/formatting. **mypy** – static typing.
- **GitHub Actions** – CI. **pyproject.toml + src layout** – modern packaging.

## 3. Key concepts
| Concept | Meaning | ML usage |
|---|---|---|
| Vector | 1-D array of numbers | feature vector, embedding |
| Dot product | `Σ aᵢbᵢ = ‖a‖‖b‖cosθ` | similarity, linear layer, attention |
| Norm | length of a vector | regularisation (L1/L2), normalisation |
| Matrix transform | `y = Ax` maps vectors linearly | layers, rotations, PCA |
| Determinant | volume scale factor; 0 ⇒ singular | invertibility checks |
| Orthogonal matrix | `QᵀQ = I`, preserves lengths | rotations, stable init |
| Broadcasting | automatic shape expansion | batch ops without loops |
| Einsum | index-notation tensor contraction | attention, batched ops |

## 4. Questions & answers

**Q1. Why NumPy instead of Python lists?**
Contiguous typed memory and compiled C loops make it 10–100× faster and enable vectorisation/broadcasting.

**Q2. `*` vs `@` vs `np.dot`?**
`*` is element-wise; `@` (`np.matmul`) is matrix multiplication and broadcasts over batch dimensions; `np.dot`
behaves like matmul for 1-D/2-D but differs for N-D.

**Q3. What is broadcasting?**
Shapes are aligned from the trailing dimension; dimensions of size 1 (or missing) are stretched.
E.g. `(n,1) + (1,m) → (n,m)`, used in `pairwise_euclidean`.

**Q4. Geometric meaning of the dot product?**
Projection of one vector onto another scaled by length; zero ⇒ orthogonal; sign tells if they point the same way.

**Q5. Cosine similarity vs Euclidean distance?**
Cosine compares direction (ignores magnitude) – ideal for text embeddings. Euclidean compares absolute position.
For unit vectors they are monotonically related.

**Q6. Why is matrix multiplication not commutative, and why does transform order matter?**
`AB ≠ BA` in general. Rotating then scaling non-uniformly differs from scaling then rotating (tested in
`test_compose_order`).

**Q7. Why use `solve(A, b)` instead of `inv(A) @ b`?**
Cheaper and numerically more stable; explicit inverses amplify rounding error.

**Q8. When is a matrix not invertible?**
When determinant is 0 / rank-deficient / has dependent columns. Near-singular matrices have a huge condition number.

**Q9. Properties of a rotation matrix?**
Orthogonal (`RᵀR = I`), `det = +1`, preserves lengths and angles. A reflection has `det = −1`.

**Q10. What is `einsum` and why use it?**
Expresses contractions by index labels, e.g. `'ij,ij->i'` = row-wise dot product with no temp arrays.

**Q11. Why subtract the max in softmax?**
`exp(1000)` overflows; softmax is shift-invariant, so `exp(x − max)` is identical and safe.

**Q12. Explain scaled dot-product attention.**
`softmax(QKᵀ/√d)V`. The `√d` factor keeps dot-product variance ≈ 1 so softmax doesn't saturate.

**Q13. How does PCA relate to linear algebra?**
Centre the data; SVD `X = UΣVᵀ`; rows of `Vᵀ` are principal axes; variance = `σ²/(n−1)`.

**Q14. `view` vs `copy`?**
Slicing/reshape usually returns views (shared memory); fancy indexing copies. Mutating a view changes the original.

**Q15. How do you test numeric code?**
Use `np.testing.assert_allclose` with tolerances (never `==` on floats), compare with naive reference
implementations, and test edge cases (zero vectors, NaN, shape mismatch).

**Q16. What does "production-ready" mean here?**
Input validation, type hints, tests + CI, packaging, docs, deterministic behaviour (seeded RNG), no hidden state.

## 5. Further practice
Implement SVD from eigen-decomposition, add homogeneous-coordinate translation, benchmark loops vs vectorised,
write property-based tests with `hypothesis`.
