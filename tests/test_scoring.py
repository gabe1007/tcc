"""
Tests of the anomaly score math (tcc.scoring).

Two groups: the memory bank and the nearest-neighbor distance, and the
image score (mean of the top 1% patches). They use small random tensors:
no model and no dataset.
"""

import numpy as np
import pytest
import torch

from tcc.scoring import (
    build_memory_bank,
    image_score,
    nearest_neighbor_distances,
)

def brute_force_cosine_distance(queries, bank):
    """
    Reference answer in plain NumPy: cosine distance of each query to its
    nearest bank vector, with no chunking. Written independently of the
    code under test.
    """
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    b = bank / np.linalg.norm(bank, axis=1, keepdims=True)
    return 1 - (q @ b.T).max(axis=1)


def test_memory_bank_flattens_and_normalizes():
    """
    The bank stacks the patches of all reference images into one matrix
    (3 images x 10 patches -> 30 rows) and every row has norm 1.

    Norm 1 is what makes the dot product equal to the cosine similarity.
    """
    features = torch.randn(3, 10, 8)  # 3 images, 10 patches, dim 8
    bank = build_memory_bank(features)
    assert bank.shape == (30, 8)
    assert torch.allclose(bank.norm(dim=1), torch.ones(30))


def test_distances_match_brute_force_across_chunks():
    """
    The nearest-neighbor distance equals the brute-force NumPy answer.

    The bank has 300 rows and chunk_size is 64, so the search runs over 5
    chunks: catches a best match being lost between chunks, a missing
    normalization of the queries or similarity returned as distance.
    """
    rng = np.random.default_rng(0)
    queries = rng.normal(size=(50, 16)).astype(np.float32)
    bank = rng.normal(size=(300, 16)).astype(np.float32)
    expected = brute_force_cosine_distance(queries, bank)

    normalized = build_memory_bank(torch.from_numpy(bank))
    distances = nearest_neighbor_distances(
        torch.from_numpy(queries), normalized, chunk_size=64
    )
    np.testing.assert_allclose(distances.numpy(), expected, atol=1e-5)


def test_patch_in_bank_has_zero_distance():
    """
    A patch that is in the bank has distance 0 to it, even when scaled by 3.

    Cosine distance ignores the length of the vector. This is also why
    leave-one-out is needed: an image scored against a bank that contains
    it looks perfectly normal.
    """
    bank = build_memory_bank(torch.randn(100, 16))
    distances = nearest_neighbor_distances(bank[:5] * 3.0, bank)
    assert torch.allclose(distances, torch.zeros(5), atol=1e-5)


def test_image_score_is_mean_of_top_one_percent():
    """
    The image score is the mean of the 1% largest patch distances.

    With distances 0..999, the top 1% are the 10 values 990..999, whose
    mean is 994.5. Catches another percentage or the smallest values being
    taken instead of the largest.
    """
    distances = torch.arange(1000, dtype=torch.float32)  # top 10: 990..999
    assert image_score(distances) == pytest.approx(994.5)


def test_image_score_falls_back_to_max_below_100_patches():
    """
    With fewer than 100 patches, 1% rounds down to zero patches, and the
    score is the largest distance instead of an empty mean.
    """
    distances = torch.tensor([0.1, 0.7, 0.3])
    assert image_score(distances) == pytest.approx(0.7)
