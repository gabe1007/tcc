import numpy as np
import pytest
import torch

from tcc.scoring import (
    build_memory_bank,
    image_score,
    nearest_neighbor_distances,
)


def brute_force_cosine_distance(queries, bank):
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    b = bank / np.linalg.norm(bank, axis=1, keepdims=True)
    return 1 - (q @ b.T).max(axis=1)


def test_memory_bank_flattens_and_normalizes():
    features = torch.randn(3, 10, 8)  # 3 images, 10 patches, dim 8
    bank = build_memory_bank(features)
    assert bank.shape == (30, 8)
    assert torch.allclose(bank.norm(dim=1), torch.ones(30))


def test_distances_match_brute_force_across_chunks():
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
    bank = build_memory_bank(torch.randn(100, 16))
    distances = nearest_neighbor_distances(bank[:5] * 3.0, bank)
    assert torch.allclose(distances, torch.zeros(5), atol=1e-5)


def test_image_score_is_mean_of_top_one_percent():
    distances = torch.arange(1000, dtype=torch.float32)  # top 10: 990..999
    assert image_score(distances) == pytest.approx(994.5)


def test_image_score_falls_back_to_max_below_100_patches():
    distances = torch.tensor([0.1, 0.7, 0.3])
    assert image_score(distances) == pytest.approx(0.7)
