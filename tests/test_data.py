import pytest

from tcc.data import MVTEC_AD_ROOT, index_mvtec_ad

pytestmark = pytest.mark.skipif(
    not MVTEC_AD_ROOT.exists(), reason="MVTec AD not downloaded"
)


@pytest.fixture(scope="module")
def index():
    return index_mvtec_ad()


def test_counts_match_official_split(index):
    assert index["category"].nunique() == 15
    assert (index["split"] == "train").sum() == 3629
    test = index[index["split"] == "test"]
    assert (test["defect"] == "good").sum() == 467
    assert (test["defect"] != "good").sum() == 1258


def test_train_has_only_normals(index):
    assert (index.loc[index["split"] == "train", "defect"] == "good").all()


def test_every_defect_has_a_mask_and_normals_have_none(index):
    defects = index[index["defect"] != "good"]
    assert defects["mask"].map(lambda m: m.exists()).all()
    assert index.loc[index["defect"] == "good", "mask"].isna().all()
