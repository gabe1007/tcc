"""
Regression of the whole chain (image -> features -> scores -> AUROC).

Runs the real DINOv2 on the bottle category and compares with the numbers
of the reproduction run that matched the paper
(outputs/reproduction/20261025-160652, D006). If any step of the chain
changes behavior (preprocessing, rotation, kNN, image score, choice of
references), the numbers move and these tests fail.

Slow (~15 s: loads DINOv2 and extracts the features of the 83 test images
of bottle), so it is left out of the default run. Skipped when the dataset
is not downloaded. Run with: uv run pytest -m slow
"""

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from tcc.data import MVTEC_AD_ROOT, index_mvtec_ad
from tcc.features import load_model, select_device
from tcc.reproduce import score_category

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not MVTEC_AD_ROOT.exists(), reason="MVTec AD not downloaded"
    ),
]

# Same setting as configs/reproduce_anomalydino.yaml, cut down to 1 shot and
# 2 seeds. bottle is not in the official masking list, so no mask is used.
CONFIG = {
    "resolution": 672,
    "shots": [1],
    "seeds": [0, 1],
    "rotation": "all",
    "masking": [],
}
EXPECTED_AUROC = {0: 100.0, 1: 99.6825}
EXPECTED_SCORES = {  # (seed, image): score
    (0, "bottle/test/good/000.png"): 0.134816,
    (0, "bottle/test/broken_large/000.png"): 0.393509,
    (0, "bottle/test/contamination/005.png"): 0.566961,
    (1, "bottle/test/good/000.png"): 0.131885,
    (1, "bottle/test/broken_large/000.png"): 0.392839,
    (1, "bottle/test/contamination/005.png"): 0.570489,
}


@pytest.fixture(scope="module")
def scores():
    """
    Scores of every bottle test image for N = 1 and seeds 0 and 1, computed
    once and shared by the two tests below.
    """
    model = load_model("dinov2_vits14", select_device())
    records = score_category(model, "bottle", index_mvtec_ad(), CONFIG)
    return pd.DataFrame(records)


def test_bottle_one_shot_auroc_matches_reproduction(scores):
    """
    The image AUROC of bottle with one reference image is the one of the
    reproduction run: 100.0 for seed 0 and 99.68 for seed 1.

    The two seeds have different values, so this also checks that each seed
    takes its own reference image. Catches large breaks: inverted labels,
    no rotation of the references, wrong reference block.
    """
    for seed, expected in EXPECTED_AUROC.items():
        group = scores[scores["seed"] == seed]
        auroc = 100 * roc_auc_score(group["label"], group["score"])
        assert auroc == pytest.approx(expected, abs=0.05)


def test_bottle_one_shot_scores_match_reproduction(scores):
    """
    The scores of three images (one normal, two defects) match the
    reproduction run to 0.001, for both seeds.

    More sensitive than the AUROC, which only depends on the order of the
    scores: a small change in the preprocessing moves the scores before it
    changes the ranking. The expected values were computed on MPS; on CPU
    the tolerance may need to be relaxed.
    """
    by_image = scores.set_index(["seed", "image"])["score"]
    for key, expected in EXPECTED_SCORES.items():
        assert by_image[key] == pytest.approx(expected, abs=1e-3)
