"""Worked examples: run with ``python examples/demo.py``."""

import numpy as np

import numpy_vector_calc as nvc

# 1. Similarity search with pairwise cosine similarity (embedding-style retrieval)
corpus = np.array([[1.0, 0.1, 0.0], [0.9, 0.2, 0.1], [0.0, 1.0, 0.9]])
query = np.array([[1.0, 0.0, 0.0]])
scores = nvc.pairwise_cosine_similarity(query, corpus)[0]
print("Nearest document index:", int(scores.argmax()), "scores:", np.round(scores, 3))

# 2. Geometric transform pipeline
triangle = np.array([[0, 0], [2, 0], [1, 2]])
pipeline = nvc.compose(nvc.shear_matrix_2d(kx=0.5), nvc.rotation_matrix_2d(45, degrees=True))
print("Transformed triangle:\n", np.round(nvc.apply_transform(pipeline, triangle), 3))

# 3. Attention weights, as in transformers
rng = np.random.default_rng(7)
print(
    "Attention weights:\n",
    np.round(nvc.attention_scores(rng.normal(size=(3, 4)), rng.normal(size=(3, 4))), 3),
)
