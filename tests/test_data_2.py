"""
Tests of the MVTec AD 2 file index (tcc.data.index_mvtec_ad_2).

They read the downloaded scenarios in data/mvtec_ad_2 and are skipped when
vial is not there. Like the MVTec AD tests, they guard the protocol: the
lighting experiment trusts that train and validation are normal images under
the regular lighting, and that each test object appears under every lighting.
"""

import pytest

from tcc.data import MVTEC_AD_2_ROOT, index_mvtec_ad_2

pytestmark = pytest.mark.skipif(
    not (MVTEC_AD_2_ROOT / "vial").exists(), reason="vial not downloaded"
)

LIGHTINGS = {"regular", "overexposed", "underexposed",
             "shift_1", "shift_2", "shift_3", "shift_4"}


@pytest.fixture(scope="module")
def vial():
    index = index_mvtec_ad_2()
    return index[index["category"] == "vial"]


def test_vial_counts(vial):
    """
    291 training and 41 validation normals; in test_public, 5 normal and 15
    defective objects, each under the 7 lightings (35 and 105 images). The
    private test splits, without labels, are not indexed.
    """
    counts = vial.groupby(["split", "defect"]).size().to_dict()
    assert counts == {
        ("train", "good"): 291,
        ("validation", "good"): 41,
        ("test_public", "good"): 35,
        ("test_public", "bad"): 105,
    }


def test_train_and_validation_are_regular_normals(vial):
    """
    No defect and no other lighting in the splits that feed the bank and
    the calibration (protocol: no leakage, and the shift is only at test).
    """
    reference = vial[vial["split"].isin(["train", "validation"])]
    assert (reference["defect"] == "good").all()
    assert (reference["lighting"] == "regular").all()


def test_each_test_object_appears_under_every_lighting(vial):
    """
    The design is paired: every test object has exactly one image per
    lighting. The comparison between lightings relies on it.
    """
    test = vial[vial["split"] == "test_public"]
    for _, images in test.groupby(["defect", "object"]):
        assert sorted(images["lighting"]) == sorted(LIGHTINGS)


def test_private_splits_are_unlabeled_and_only_on_request(vial):
    """
    By default the private test splits are left out. On request they come
    in with defect "unknown" (never "good": they may hold defects) and no
    mask: 276 regular-lighting images and 276 mixed-lighting ones.
    """
    assert not vial["split"].str.startswith("test_private").any()
    index = index_mvtec_ad_2(include_private=True)
    private = index[(index["category"] == "vial")
                    & index["split"].str.startswith("test_private")]
    assert private.groupby(["split", "lighting"]).size().to_dict() == {
        ("test_private", "regular"): 276,
        ("test_private_mixed", "mixed"): 276,
    }
    assert (private["defect"] == "unknown").all()
    assert private["mask"].isna().all()


def test_every_defect_has_a_mask_and_normals_have_none(vial):
    """
    Each defective image points to an existing mask named
    <object>_<lighting>_mask.png in test_public/ground_truth/bad.
    """
    defects = vial[vial["defect"] == "bad"]
    assert defects["mask"].map(lambda m: m.exists()).all()
    assert vial.loc[vial["defect"] == "good", "mask"].isna().all()
