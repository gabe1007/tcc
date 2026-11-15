"""
Tests of the per-reference distance tables (tcc.distances).

The fast tests run on a tiny synthetic category (random-noise images
written to a temporary folder) with the fake backbone of test_features:
no DINOv2 and no dataset. They check the layout of the table, which the
experiment trusts blindly: which row is which image, which column is which
reference, and that defective images never become references.

The slow test reads the real tables, when they have been computed, and
checks them against the reproduction run (D006).
"""

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from test_features import FakeBackbone

from tcc.data import index_mvtec_ad
from tcc.distances import distance_table
from tcc.reproduce import REPO_ROOT
from tcc.scoring import image_score, subset_distances

CONFIG = {"resolution": 56, "rotation": "all", "masking": []}
TOY_FILES = [
    "toy/train/good/000.png",
    "toy/train/good/001.png",
    "toy/train/good/002.png",
    "toy/train/good/003.png",
    "toy/test/crack/000.png",
    "toy/test/crack/001.png",
    "toy/test/good/000.png",
]


@pytest.fixture
def toy_index(tmp_path):
    """
    Index of a toy category with 4 normal training images and 3 test images
    (2 defective, 1 normal), each 56 x 56 random noise: a 4 x 4 patch grid
    with the fake backbone. The rows of the index are shuffled, so the
    table must sort the images itself.
    """
    rng = np.random.default_rng(0)
    for name in TOY_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        image = rng.integers(0, 256, size=(56, 56, 3), dtype=np.uint8)
        cv2.imwrite(str(path), image)
    return index_mvtec_ad(tmp_path).sample(frac=1, random_state=0)


def test_queries_are_train_then_test_and_references_are_train(toy_index):
    """
    Rows are the 4 training images in sorted order, then the 3 test images
    in sorted order; columns are the 4 training images.

    The experiment reads row i < n_references as reference i, and the
    labels of the rows from `splits` and `defects`. A wrong order here
    would silently pair scores with the wrong images. Also checks that no
    defective or test image is among the references (no leakage).
    """
    table = distance_table(FakeBackbone(), "toy", toy_index, CONFIG)
    assert table["images"] == TOY_FILES
    assert table["splits"] == ["train"] * 4 + ["test"] * 3
    assert table["defects"] == ["good"] * 4 + ["crack", "crack", "good"]
    assert table["n_references"] == 4
    assert table["distances"].shape == (7, 4, 16)
    assert table["grid"] == (4, 4)
    assert table["masks"] is None


def test_each_training_query_finds_itself_in_its_own_column(toy_index):
    """
    Row i and column i are the same image for i < n_references.

    A training image compared with itself (the 0 degree view is the image
    unchanged) has distance 0 on every patch, and only in its own column.
    Test images are in no column, so none of their columns is all zeros.
    Catches rows and columns sorted differently, and test images entering
    the references.
    """
    distances = distance_table(
        FakeBackbone(), "toy", toy_index, CONFIG
    )["distances"]
    zero_columns = (distances.abs() < 1e-6).all(dim=2)
    assert torch.equal(zero_columns[:4], torch.eye(4, dtype=torch.bool))
    assert not zero_columns[4:].any()


def test_masks_cover_every_query_when_the_category_is_masked(toy_index):
    """
    With masking on for the category, there is one boolean mask per query
    (training images included) and per patch: (7, 16).
    """
    config = {**CONFIG, "masking": ["toy"]}
    table = distance_table(FakeBackbone(), "toy", toy_index, config)
    assert table["masks"].shape == (7, 16)
    assert table["masks"].dtype == torch.bool


TABLES_DIR = REPO_ROOT / "outputs/distances/vits14_672_agnostic"
REPRODUCTION = REPO_ROOT / "outputs/reproduction/20261025-160652/scores.csv"


@pytest.mark.slow
@pytest.mark.parametrize("category", ["bottle", "screw"])
def test_saved_table_reproduces_the_reproduction_scores(category):
    """
    The saved table gives back the scores of the reproduction run.

    Takes the test rows and the reference blocks of the paper protocol
    (seed s uses training images s*N to (s+1)*N - 1, N = 1 to 16, seeds 0
    to 2), applies the mask, and compares every score with the run that
    matched the paper. Catches a table saved with rows or columns out of
    order, the wrong mask, or a different detector setting. Skipped while
    the table has not been computed.
    """
    path = TABLES_DIR / f"{category}.pt"
    if not path.exists() or not REPRODUCTION.exists():
        pytest.skip(f"{path} or the reproduction run is missing")
    table = torch.load(path, weights_only=True)
    expected = pd.read_csv(REPRODUCTION).set_index(["shot", "seed", "image"])

    test_rows = [i for i, s in enumerate(table["splits"]) if s == "test"]
    distances = table["distances"][test_rows]
    for shot in [1, 2, 4, 8, 16]:
        for seed in [0, 1, 2]:
            subset = list(range(seed * shot, (seed + 1) * shot))
            patch_distances = subset_distances(distances, subset)
            if table["masks"] is not None:
                patch_distances[~table["masks"][test_rows]] = 0
            for row, d in zip(test_rows, patch_distances):
                score = expected.loc[(shot, seed, table["images"][row]), "score"]
                assert image_score(d) == pytest.approx(score, abs=1e-5)
