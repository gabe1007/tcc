"""
Tests of the anomaly score math (tcc.scoring).

Three groups: the memory bank and the nearest-neighbor distance, the
per-reference distance table used for random draws and leave-one-out, and
the image score (mean of the top 1% patches). They use small random
tensors: no model and no dataset.
"""

import numpy as np
import pytest
import torch

from tcc.scoring import (
    build_memory_bank,
    image_score,
    nearest_neighbor_distances,
    pairwise_patch_distances,
    subset_distances,
)

CPU = torch.device("cpu")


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


def test_subset_distances_match_bank_of_the_subset():
    """
    The shortcut gives the same distances as building the bank for real.

    pairwise_patch_distances computes, once, the distance of every query
    patch to each reference image alone. For any subset of references,
    the minimum over their columns must equal a search in the bank made of
    exactly those references. Checked for 4 subsets, from one reference to
    all six. chunk_size=7 forces the queries to be split in chunks, and
    the references come from an iterator, as in real use.
    """
    # 4 query images, 6 references with 3 views (rotations) each,
    # 20 patches per image, dim 8
    torch.manual_seed(0)
    queries = torch.randn(4, 20, 8)
    references = [torch.randn(3, 20, 8) for _ in range(6)]
    pairwise = pairwise_patch_distances(
        queries, iter(references), CPU, chunk_size=7
    )
    assert pairwise.shape == (4, 6, 20)

    for subset in ([0], [1, 4], [0, 2, 3, 5], list(range(6))):
        bank = build_memory_bank(torch.cat([references[j] for j in subset]))
        expected = nearest_neighbor_distances(queries.reshape(-1, 8), bank)
        np.testing.assert_allclose(
            subset_distances(pairwise, subset).numpy(),
            expected.reshape(4, 20).numpy(),
            atol=1e-6,
        )


def test_leaving_a_reference_out_removes_all_its_views():
    """
    Leave-one-out has no leak: dropping a reference drops all its rotations.

    The query is one rotated view of reference 2. With reference 2 in the
    subset, every patch has distance 0 (it finds itself). With reference 2
    left out, every distance is positive: no view of it stayed in the bank.
    """
    torch.manual_seed(0)
    references = [torch.randn(3, 20, 8) for _ in range(4)]
    queries = references[2][1:2]  # one rotated view of reference 2
    pairwise = pairwise_patch_distances(queries, references, CPU)

    with_itself = subset_distances(pairwise, [0, 1, 2, 3])
    left_out = subset_distances(pairwise, [0, 1, 3])
    assert torch.allclose(with_itself, torch.zeros(1, 20), atol=1e-5)
    assert (left_out > 1e-3).all()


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
