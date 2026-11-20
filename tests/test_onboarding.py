"""
Tests of the product onboarding (tcc.onboarding).

The fast tests run on toy folders of random-noise images with the fake
backbone of test_features: no DINOv2 and no dataset. They check what the
factory relies on: that bad images are rejected with the right reason and
good ones are kept, that the calibration scores are leave-one-out, that the
thresholds and warnings follow their rules, and that each enrollment
becomes a new version in the MLflow registry.

The slow tests read the dataset: the training normals pass the validation,
and an enrollment gives the same calibration scores as the experiment on
the same images (the distance tables).
"""

import json
import shutil
from pathlib import Path

import cv2
import mlflow
import numpy as np
import pytest
import torch
from test_features import FakeBackbone

from tcc.calibration import draw_scores
from tcc.features import (
    ROTATION_ANGLES,
    extract_features,
    load_model,
    rotate,
    select_device,
)
from tcc.onboarding import (
    criteria_warnings,
    onboard,
    register,
    review_thresholds,
    select_images,
    sharpness,
    validate_images,
)
from tcc.reproduce import REPO_ROOT
from tcc.scoring import (
    build_memory_bank,
    image_score,
    nearest_neighbor_distances,
)

CONFIG = {
    "model": "fake",
    "resolution": 56,
    "duplicate_difference": 1.0,
    "blur_ratio": 0.5,
    "target_far": 0.1,
    "foreground_range": [0.1, 0.9],
}


def write(path, image):
    """
    Save an RGB image as PNG, creating the folder.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


@pytest.fixture
def toy_folder(tmp_path):
    """
    Folder with 5 good images (a to e, 56 x 56 random noise) and one of
    each problem:
    - f.png: not an image;
    - g.png: 70 x 70, another size;
    - h.png: byte copy of a.png;
    - i.png: b.png with a 4 x 4 block replaced by its mean, a near
      duplicate slightly less sharp than b.png;
    - j.png: c.png blurred;
    - notes.txt: not an image file, ignored.
    """
    rng = np.random.default_rng(0)
    good = {}
    for name in "abcde":
        good[name] = rng.integers(0, 256, size=(56, 56, 3), dtype=np.uint8)
        write(tmp_path / f"{name}.png", good[name])
    (tmp_path / "f.png").write_bytes(b"not an image")
    write(tmp_path / "g.png",
          rng.integers(0, 256, size=(70, 70, 3), dtype=np.uint8))
    shutil.copy(tmp_path / "a.png", tmp_path / "h.png")
    near = good["b"].copy()
    near[20:24, 20:24] = near[20:24, 20:24].mean(axis=(0, 1))
    write(tmp_path / "i.png", near)
    write(tmp_path / "j.png", cv2.GaussianBlur(good["c"], (5, 5), 0))
    (tmp_path / "notes.txt").write_text("not an image")
    return tmp_path


def test_select_images_is_the_draw_of_the_experiments(toy_folder):
    """
    Without a sample, every image file of the folder in sorted order (the
    .txt is left out). With a sample of N and a seed, the first N of the
    seed's permutation, in that order: the draw tcc.fewshot makes over the
    sorted train/good, so that an enrollment can be compared with an
    experiment draw.
    """
    paths = select_images(toy_folder)
    assert [p.name for p in paths] == [f"{c}.png" for c in "abcdefghij"]
    permutation = np.random.default_rng(3).permutation(10)
    sample = select_images(toy_folder, sample=4, seed=3)
    assert sample == [paths[i] for i in permutation[:4]]


def test_validation_rejects_each_problem_with_its_reason(toy_folder):
    """
    The 5 good images are accepted, in order, and each bad one is rejected
    with its own reason: unreadable, other size, duplicate of the image it
    copies (exact or nearly), and blurred. Rejections come in file order.

    The images returned must be the accepted ones, in the same order as
    their records: the bank is built from them and the report names them.
    """
    images, accepted, rejected, _ = validate_images(
        select_images(toy_folder), CONFIG
    )
    assert [r["image"] for r in accepted] == [f"{c}.png" for c in "abcde"]
    reasons = {r["image"]: r["reason"] for r in rejected}
    assert reasons["f.png"] == "unreadable"
    assert reasons["g.png"].startswith("size 70x70 differs from 56x56")
    assert reasons["h.png"].startswith("duplicate of a.png (difference 0.00")
    assert reasons["i.png"].startswith("duplicate of b.png")
    assert reasons["j.png"].startswith("blurred")
    assert list(reasons) == [f"{c}.png" for c in "fghij"]
    first = cv2.cvtColor(cv2.imread(str(toy_folder / "a.png")),
                         cv2.COLOR_BGR2RGB)
    assert len(images) == 5 and np.array_equal(images[0], first)
    assert all(len(r["sha256"]) == 64 for r in accepted)


@pytest.fixture
def copies_folder(tmp_path):
    """
    Three distinct 256 x 256 images (smooth color fields under a fine
    checkerboard texture) and two copies whose thumbnails match the
    original, as with real photos:
    - 0_blurred.png: a.png blurred, which removes the texture (almost no
      sharpness left);
    - 0_softened.png: b.png blurred in one 32 x 32 corner only, a near
      duplicate that is slightly less sharp but not blurred.
    Both copies sort before their originals.
    """
    rng = np.random.default_rng(0)
    texture = (np.indices((256, 256)).sum(0) % 2 * 40 - 20)[..., None]
    images = {}
    for name in "abc":
        field = rng.uniform(40, 215, (8, 8, 3)).astype(np.float32)
        field = cv2.resize(field, (256, 256), interpolation=cv2.INTER_CUBIC)
        images[name] = np.clip(field + texture, 0, 255).astype(np.uint8)
        write(tmp_path / f"{name}.png", images[name])
    write(tmp_path / "0_blurred.png", cv2.GaussianBlur(images["a"], (7, 7), 0))
    softened = images["b"].copy()
    corner = cv2.GaussianBlur(images["b"], (7, 7), 0)
    softened[100:132, 100:132] = corner[100:132, 100:132]
    write(tmp_path / "0_softened.png", softened)
    return tmp_path


@pytest.mark.parametrize("reverse", [False, True])
def test_validation_keeps_the_sharpest_copy_in_any_order(copies_folder,
                                                         reverse):
    """
    The originals a, b and c are kept whatever the order of the files.

    The blurred copy of a.png is also a near duplicate of it. Checking
    duplicates first, in file order, would keep the blurred copy, reject
    a.png as its duplicate, and then reject the copy for blur, losing a
    good image (review of D018). The softened copy of b.png is not blurred
    enough to be rejected for it: of the two near duplicates, the sharper
    one stays. The accepted images keep the file order.
    """
    paths = select_images(copies_folder)
    if reverse:
        paths = paths[::-1]
    _, accepted, rejected, _ = validate_images(paths, CONFIG)
    names = [r["image"] for r in accepted]
    assert names == (["c.png", "b.png", "a.png"] if reverse
                     else ["a.png", "b.png", "c.png"])
    reasons = {r["image"]: r["reason"] for r in rejected}
    assert reasons["0_blurred.png"].startswith("blurred")
    assert reasons["0_softened.png"].startswith("duplicate of b.png")


def test_validation_reports_the_blur_cutoff_it_applied(tmp_path):
    """
    Three noise images with contrast 100, 80 and 75 around gray 128
    (sharpness about 1 : 0.64 : 0.56), plus two byte copies of the
    sharpest. The median is taken before duplicates leave, so it is the
    sharpness of the sharpest image (3 of 5 values), and the cutoff is
    half of it: the 0.56 image passes. The median of the 3 accepted images
    would be the 0.64 one, so serving could not rebuild the cutoff from
    the report without it (D019).
    """
    rng = np.random.default_rng(0)
    for name, contrast in [("a", 100), ("b", 80), ("c", 75)]:
        noise = rng.uniform(-contrast, contrast, (56, 56, 3))
        write(tmp_path / f"{name}.png", (128 + noise).astype(np.uint8))
    for copy in ("d", "e"):
        shutil.copy(tmp_path / "a.png", tmp_path / f"{copy}.png")
    _, accepted, rejected, cuts = validate_images(select_images(tmp_path),
                                                  CONFIG)
    assert [r["image"] for r in accepted] == ["a.png", "b.png", "c.png"]
    assert [r["image"] for r in rejected] == ["d.png", "e.png"]
    first = sharpness(cv2.cvtColor(cv2.imread(str(tmp_path / "a.png")),
                                   cv2.COLOR_BGR2RGB))
    assert cuts["sharpness_median"] == pytest.approx(first)
    assert cuts["blur_cutoff"] == pytest.approx(0.5 * first)
    from_accepted = np.median([r["sharpness"] for r in accepted])
    assert from_accepted < 0.7 * cuts["sharpness_median"]


def test_validation_rejects_images_under_the_resolution(toy_folder):
    """
    With a model resolution above the image size (56 px), every image is
    rejected for its smaller edge: upscaling would invent detail the camera
    did not capture.
    """
    images, _, rejected, _ = validate_images(
        select_images(toy_folder), {**CONFIG, "resolution": 57}
    )
    assert images == []
    edge = [r for r in rejected if r["reason"].startswith("smaller edge 56")]
    assert len(edge) == 8  # all but the unreadable and the 70 x 70 one


def test_calibration_scores_are_leave_one_out(toy_folder):
    """
    The calibration score of each image equals its score against a bank
    built from scratch with the other images and all their rotations, the
    way tcc.reproduce scores (no distance table, no subset minimum).

    Catches an image scored with itself in the bank (score near 0), a bank
    missing rotations, or scores attached to the wrong image.
    """
    report, bank, grid = onboard(
        FakeBackbone(), select_images(toy_folder), "toy",
        rotation=True, masking=False, config=CONFIG,
    )
    names = [r["image"] for r in report["images"]]
    assert names == [f"{c}.png" for c in "abcde"]
    assert bank.shape == (5, len(ROTATION_ANGLES), 16, 3)
    assert grid == (4, 4)
    images, _, _, _ = validate_images(select_images(toy_folder), CONFIG)
    queries, _ = extract_features(FakeBackbone(), images, 56)
    for i, record in enumerate(report["images"]):
        views = [
            extract_features(
                FakeBackbone(), [rotate(images[j], a) for a in ROTATION_ANGLES],
                56)[0]
            for j in range(5) if j != i
        ]
        others = build_memory_bank(torch.cat(views))
        distances = nearest_neighbor_distances(queries[i], others)
        assert record["calibration_score"] == pytest.approx(
            image_score(distances), rel=1e-5)
        assert record["calibration_score"] > 0


def test_report_thresholds_and_rejections(toy_folder):
    """
    The report carries the thresholds of review_thresholds on the
    calibration scores, the guarantee 1 / (N + 1) for the 5 accepted
    images with its condition, the rejected ones, and the warning of 16.7%
    above 10%.
    """
    report, _, _ = onboard(
        FakeBackbone(), select_images(toy_folder), "toy",
        rotation=False, masking=False, config=CONFIG,
    )
    scores = np.array([r["calibration_score"] for r in report["images"]])
    assert report["thresholds"] == {"low": scores.max(),
                                    "high": 2 * scores.max() - scores.min()}
    assert report["validation"]["blur_ratio"] == 0.5
    assert report["validation"]["blur_cutoff"] > 0
    assert report["guaranteed_far"] == pytest.approx(1 / 6)
    # The bound is never shown without its condition (D018, review)
    assert "average over enrollments" in report["guarantee_condition"]
    assert "exchangeable" in report["guarantee_condition"]
    assert len(report["rejected"]) == 5
    assert report["warnings"] == [
        "guaranteed false alarm rate 16.7% above the target 10.0%: "
        "enroll at least 9 images"
    ]
    assert report["settings"]["rotation"] is False


def test_review_thresholds_are_max_and_max_plus_range():
    """
    Low: the largest calibration score (max rule). High: the low one plus
    the range of the scores. The example is asymmetric (the min is not the
    first score and the range is not the max), so a swapped min and max or
    an index instead of a value would show.
    """
    low, high = review_thresholds(np.array([0.4, 0.2, 0.7, 0.3]))
    assert low == pytest.approx(0.7)
    assert high == pytest.approx(1.2)


@pytest.mark.parametrize("n_images, warned", [(5, True), (8, True), (9, False)])
def test_guarantee_warning_from_the_target(n_images, warned):
    """
    With a target false alarm rate of 10%, 1 / (N + 1) is above it up to
    N = 8 and meets it from N = 9, the number the warning asks for.
    """
    warnings = criteria_warnings(n_images, None, CONFIG)
    assert bool(warnings) == warned
    if warned:
        assert "enroll at least 9 images" in warnings[0]


def test_mask_warning_counts_the_images_outside_the_range():
    """
    Three masks over 20 patches with 5%, 50% and 95% foreground: two are
    outside 10%-90% (an empty mask and one that took the background), so
    the warning names 2 of 3 images. N = 9 keeps the guarantee warning out.
    """
    masks = torch.zeros(3, 20, dtype=torch.bool)
    masks[0, :1] = True
    masks[1, :10] = True
    masks[2, :19] = True
    warnings = criteria_warnings(9, masks, CONFIG)
    assert warnings == [
        "mask foreground outside 10%-90% in 2 of 9 images: "
        "check the masking choice"
    ]


def test_onboarding_refuses_fewer_than_two_images(tmp_path):
    """
    An image and its copy leave one accepted image: leave-one-out has no
    bank to score it, so there is no threshold and the enrollment fails
    instead of registering a product without calibration.
    """
    image = np.random.default_rng(0).integers(0, 256, (56, 56, 3), np.uint8)
    write(tmp_path / "a.png", image)
    write(tmp_path / "b.png", image)
    with pytest.raises(ValueError, match="1 image"):
        onboard(FakeBackbone(), select_images(tmp_path), "toy",
                rotation=False, masking=False, config=CONFIG)


@pytest.fixture
def mlflow_config(tmp_path):
    """
    Registry under a temporary folder; the tracking URI is put back after
    the test, so that no other test writes there.
    """
    original = mlflow.get_tracking_uri()
    yield {"mlflow_dir": str(tmp_path / "mlflow"),
           "mlflow_experiment": "onboarding"}
    mlflow.set_tracking_uri(original)


def test_each_enrollment_is_a_new_version_in_production(tmp_path,
                                                        mlflow_config):
    """
    Two enrollments of the same product become versions 1 and 2, the alias
    "production" points to the latest, and its artifacts hold the report
    and the bank of that enrollment, so serving loads the right one.
    """
    versions = []
    for low in (0.2, 0.3):
        report = {
            "product": "toy", "n_images": 5, "rejected": [], "warnings": [],
            "thresholds": {"low": low, "high": 2 * low},
            "guaranteed_far": 1 / 6,
            "settings": {"model": "fake", "resolution": 56},
            "git_commit": "abc", "git_dirty": False,
        }
        run_dir = tmp_path / f"run{low}"
        run_dir.mkdir()
        (run_dir / "report.json").write_text(json.dumps(report))
        torch.save({"features": torch.zeros(1)}, run_dir / "bank.pt")
        versions.append(register(run_dir, report, mlflow_config))

    assert versions == [1, 2]
    client = mlflow.MlflowClient()
    production = client.get_model_version_by_alias("toy", "production")
    assert int(production.version) == 2
    folder = Path(mlflow.artifacts.download_artifacts(
        "models:/toy@production", dst_path=str(tmp_path / "download")))
    saved = json.loads((folder / "report.json").read_text())
    assert saved["thresholds"]["low"] == 0.3
    assert (folder / "bank.pt").exists()


TRAIN_FOLDERS = {
    "bottle": "data/mvtec_ad/bottle/train/good",
    "screw": "data/mvtec_ad/screw/train/good",
    "vial": "data/mvtec_ad_2/vial/train/good",
}


@pytest.mark.slow
@pytest.mark.parametrize("category", TRAIN_FOLDERS)
def test_validation_accepts_every_training_normal(category):
    """
    No training normal of bottle, screw or vial is rejected when all of
    them are validated together: the duplicate and blur limits of the
    config were set so (D018), and this guards them.
    """
    folder = REPO_ROOT / TRAIN_FOLDERS[category]
    if not folder.exists():
        pytest.skip(f"{folder} is missing")
    config = {**CONFIG, "resolution": 672}
    _, accepted, rejected, _ = validate_images(select_images(folder), config)
    assert rejected == []
    assert len(accepted) == len(select_images(folder))


TABLES = {
    "bottle": ("vits14_672_agnostic", True, False),
    "screw": ("vits14_672_agnostic", True, True),
    "vial": ("vits14_672_lighting", False, True),
}


@pytest.mark.slow
@pytest.mark.parametrize("category", TABLES)
def test_enrollment_matches_the_experiment(category):
    """
    Enrolling the 5 images of seed 0 gives the same calibration scores as
    that draw in the experiment (draw_scores on the distance table), with
    the rotation and mask of each category.

    Ties the production code to the Stage 3 results: an enrollment
    calibrates exactly like the 500 draws whose false alarm rates were
    measured. Skipped while the table has not been computed.
    """
    name, rotation, masking = TABLES[category]
    path = REPO_ROOT / "outputs/distances" / name / f"{category}.pt"
    if not path.exists():
        pytest.skip(f"{path} is missing")
    table = torch.load(path, weights_only=True, mmap=True)
    draw = [int(i) for i in
            np.random.default_rng(0).permutation(table["n_references"])[:5]]
    expected, _ = draw_scores(table["distances"], table["masks"], draw)

    paths = select_images(REPO_ROOT / TRAIN_FOLDERS[category], 5, seed=0)
    assert [p.name for p in paths] == [
        table["images"][i].rsplit("/", 1)[1] for i in draw]
    model = load_model("dinov2_vits14", select_device())
    report, _, _ = onboard(model, paths, category, rotation, masking,
                           {**CONFIG, "model": "dinov2_vits14",
                            "resolution": 672})
    scores = [r["calibration_score"] for r in report["images"]]
    assert scores == pytest.approx(expected, rel=1e-5)
