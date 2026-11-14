"""
Tests of the MVTec AD file index (tcc.data).

They read the real dataset in data/mvtec_ad and are skipped when it is not
downloaded. They guard the protocol: wrong counts or a defect image in the
training split would invalidate every result built on the index.
"""

import pytest

from tcc.data import MVTEC_AD_ROOT, index_mvtec_ad

pytestmark = pytest.mark.skipif(
    not MVTEC_AD_ROOT.exists(), reason="MVTec AD not downloaded"
)


@pytest.fixture(scope="module")
def index():
    """
    The index of the whole dataset, built once for all tests of this file.
    """
    return index_mvtec_ad()


def test_counts_match_official_split(index):
    """
    The index has the numbers of the dataset paper: 15 categories, 3,629
    training normals, 467 test normals and 1,258 test defects.

    Catches an incomplete download, a file counted twice or the masks of
    ground_truth/ being indexed as images.
    """
    assert index["category"].nunique() == 15
    assert (index["split"] == "train").sum() == 3629
    test = index[index["split"] == "test"]
    assert (test["defect"] == "good").sum() == 467
    assert (test["defect"] != "good").sum() == 1258


def test_train_has_only_normals(index):
    """
    Every training image is normal ("good").

    The memory bank and the threshold calibration draw from the training
    split, so a defect there would be a leak (protocol: no leakage).
    """
    assert (index.loc[index["split"] == "train", "defect"] == "good").all()


def test_every_defect_has_a_mask_and_normals_have_none(index):
    """
    Each defect image points to a mask file that exists on disk, and normal
    images have no mask.

    Catches a wrong mask path (the mask is <name>_mask.png inside
    ground_truth/<defect>/).
    """
    defects = index[index["defect"] != "good"]
    assert defects["mask"].map(lambda m: m.exists()).all()
    assert index.loc[index["defect"] == "good", "mask"].isna().all()
