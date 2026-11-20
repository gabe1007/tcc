"""
Tests of the few-shot experiment (tcc.fewshot).

They run the experiment on a small synthetic distance table (12 training
images, 4 normal and 4 defective test images) and check the protocol
rather than the math, which test_calibration covers: nested draws, the
role of each image, no leakage of defective images into the thresholds,
and metrics that agree with the saved scores.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from tcc.fewshot import (
    check_table,
    query_groups,
    run_category,
    summary_metrics,
)

N_TRAIN, N_GOOD, N_DEFECT = 12, 4, 4
# alpha = 0.25: k = ceil((N + 1) * 0.75) is 3 > 2 for N = 2 (no conformal
# threshold), and N for N = 3 and 5 (the max)
CONFIG = {"shots": [1, 2, 3, 5], "n_seeds": 4, "n_std": 3, "alpha": 0.25}


def synthetic_table(defect_shift=0.5):
    """
    Distance table of a toy category. Each training image has distance 0 to
    itself (its own column). Defective test images are `defect_shift`
    farther from every reference than normal ones, so they score higher.
    """
    generator = torch.Generator().manual_seed(0)
    n_queries = N_TRAIN + N_GOOD + N_DEFECT
    distances = 0.5 * torch.rand(n_queries, N_TRAIN, 200, generator=generator)
    for i in range(N_TRAIN):
        distances[i, i] = 0
    distances[N_TRAIN + N_GOOD:] += defect_shift
    images = (
        [f"toy/train/good/{i:03d}.png" for i in range(N_TRAIN)]
        + [f"toy/test/good/{i:03d}.png" for i in range(N_GOOD)]
        + [f"toy/test/crack/{i:03d}.png" for i in range(N_DEFECT)]
    )
    return {
        "distances": distances,
        "masks": None,
        "grid": (10, 20),
        "images": images,
        "splits": ["train"] * N_TRAIN + ["test"] * (N_GOOD + N_DEFECT),
        "defects": ["good"] * (N_TRAIN + N_GOOD) + ["crack"] * N_DEFECT,
        "n_references": N_TRAIN,
        "metadata": {"category": "toy", "model": "dinov2_vits14",
                     "resolution": 672, "rotation": True, "masking": False},
    }


@pytest.fixture(scope="module")
def results():
    return run_category(synthetic_table(), CONFIG)


def drawn_images(scores, shot, seed):
    rows = scores[(scores["shot"] == shot) & (scores["seed"] == seed)]
    return set(rows.loc[rows["group"] == "calibration", "image"])


def test_draws_are_nested_in_n_and_differ_across_seeds(results):
    """
    For one seed, the images drawn with N = 2 are among those drawn with
    N = 3, which are among those with N = 5 (one permutation, first N).
    Different seeds draw different images.
    """
    scores = results[0]
    for seed in range(CONFIG["n_seeds"]):
        sets = [drawn_images(scores, shot, seed) for shot in CONFIG["shots"]]
        assert [len(s) for s in sets] == CONFIG["shots"]
        assert sets[0] <= sets[1] <= sets[2] <= sets[3]
    assert drawn_images(scores, 5, 0) != drawn_images(scores, 5, 1)


def test_every_image_once_per_draw_and_only_train_is_drawn(results):
    """
    Each draw scores every image exactly once. Only training images are
    drawn (calibration); test images keep their group, so a defective or
    test image never enters a bank or a threshold.
    """
    scores = results[0]
    for (shot, seed), rows in scores.groupby(["shot", "seed"]):
        assert sorted(rows["image"]) == sorted(synthetic_table()["images"])
        drawn = rows[rows["group"] == "calibration"]
        assert drawn["image"].str.contains("/train/").all()
        test = rows[rows["image"].str.contains("/test/")]
        expected = np.where(test["defect"] == "good", "test_good",
                            "test_defect")
        assert (test["group"] == expected).all()


def test_one_image_draw_has_scores_but_no_threshold(results):
    """
    N = 1: no metrics row (no calibration score, D010). The drawn image has
    no score; every other image is scored, for the FAR x miss curve.
    """
    scores, metrics, _ = results
    assert 1 not in set(metrics["shot"])
    one = scores[scores["shot"] == 1]
    assert one.loc[one["group"] == "calibration", "score"].isna().all()
    assert one.loc[one["group"] != "calibration", "score"].notna().all()


def test_metrics_agree_with_the_saved_scores(results):
    """
    Recomputes the max and mean + 3 std thresholds and the rates from the
    scores table alone, for every draw with N >= 2: same values as the
    metrics table. Catches the rates being measured on the wrong group
    (calibration images counted as held-out normals, test normals left out
    of the pooled FAR, miss computed on normals).
    """
    scores, metrics, _ = results
    metrics = metrics.set_index(["shot", "seed", "rule"])
    for (shot, seed), rows in scores[scores["shot"] > 1].groupby(
        ["shot", "seed"]
    ):
        by_group = {g: r["score"].to_numpy() for g, r in rows.groupby("group")}
        calibration = by_group["calibration"]
        expected_thresholds = {
            "max": calibration.max(),
            "mean_std": calibration.mean() + 3 * calibration.std(ddof=1),
        }
        normals = np.concatenate(
            [by_group["train_heldout"], by_group["test_good"]]
        )
        for rule, threshold in expected_thresholds.items():
            row = metrics.loc[(shot, seed, rule)]
            assert row["threshold"] == pytest.approx(threshold)
            assert row["far_train"] == pytest.approx(
                np.mean(by_group["train_heldout"] > threshold))
            assert row["far_test"] == pytest.approx(
                np.mean(by_group["test_good"] > threshold))
            assert row["far"] == pytest.approx(np.mean(normals > threshold))
            assert row["miss"] == pytest.approx(
                np.mean(by_group["test_defect"] <= threshold))


def test_conformal_without_threshold_is_nan(results):
    """
    With alpha = 0.25, N = 2 cannot guarantee the level: the conformal row
    exists with NaN threshold and rates. With N = 3 and 5 it is the max.
    """
    metrics = results[1].set_index(["shot", "seed", "rule"])
    rates = ["threshold", "far_train", "far_test", "far", "miss"]
    for seed in range(CONFIG["n_seeds"]):
        assert metrics.loc[(2, seed, "conformal"), rates].isna().all()
        for shot in (3, 5):
            assert metrics.loc[(shot, seed, "conformal"), "threshold"] == (
                metrics.loc[(shot, seed, "max"), "threshold"])


def test_defective_images_never_change_the_thresholds(results):
    """
    No leakage: moving the defective test images much farther changes the
    miss rate, but not a single threshold nor any false alarm rate.
    """
    _, metrics, _ = results
    _, shifted, _ = run_category(synthetic_table(defect_shift=5.0), CONFIG)
    columns = ["threshold", "far_train", "far_test", "far"]
    pd.testing.assert_frame_equal(metrics[columns], shifted[columns])
    assert (shifted["miss"].dropna() == 0).all()


def test_auroc_ranks_defects_above_normals(results):
    """
    The AUROC takes the defective images as the positive class: here they
    all score higher, so it is 100 for every draw.
    """
    auroc = results[2]
    assert len(auroc) == len(CONFIG["shots"]) * CONFIG["n_seeds"]
    assert (auroc["auroc"] == 100).all()


def test_summary_metrics_are_means_over_seeds(results):
    """
    The MLflow summary of (category, rule, N) is the mean and std over the
    seeds of the metrics table. Rules without a threshold are left out.
    """
    _, metrics, auroc = results
    summary = summary_metrics(metrics, auroc)
    max_5 = metrics[(metrics["rule"] == "max") & (metrics["shot"] == 5)]
    assert summary["toy/max/N5/far_mean"] == pytest.approx(max_5["far"].mean())
    assert summary["toy/max/N5/miss_std"] == pytest.approx(max_5["miss"].std())
    assert "toy/conformal/N2/far_mean" not in summary
    assert summary["toy/auroc/N1"] == 100


@pytest.mark.parametrize(
    "key, value",
    [("resolution", 448), ("model", "dinov2_vitb14"), ("masking", True),
     ("include_private", True)],
)
def test_check_table_refuses_another_detector_setting(key, value):
    """
    A table computed with another resolution, backbone, masking or set of
    queries (private sets included or not) than the config is refused,
    instead of silently mixing settings or leaving the analysis of the
    private sets empty.
    """
    config = {"model": "dinov2_vits14", "resolution": 672,
              "rotation": "all", "masking": []}
    table = synthetic_table()
    check_table(table, config, "toy")
    table["metadata"][key] = value
    with pytest.raises(AssertionError):
        check_table(table, config, "toy")


def test_check_table_refuses_a_table_without_the_private_sets():
    """
    A config that asks for the private sets refuses a table saved without
    them, including the MVTec AD tables, which predate the key: the
    analysis of the unlabeled stream would otherwise be silently empty.
    """
    config = {"model": "dinov2_vits14", "resolution": 672,
              "rotation": "all", "masking": [], "include_private": True}
    with pytest.raises(AssertionError):
        check_table(synthetic_table(), config, "toy")


def test_mvtec_ad_tables_keep_their_columns(results):
    """
    MVTec AD tables have no validation split and no lighting: the outputs
    keep the columns of the runs already in the monograph.
    """
    scores, metrics, _ = results
    assert "lighting" not in scores and "object" not in scores
    assert "far_validation" not in metrics


# MVTec AD 2 layout: (split, defect, lighting, object) of each query row
LIGHTING_ROWS = (
    [("train", "good", "regular", i) for i in range(8)]
    + [("validation", "good", "regular", i) for i in range(3)]
    + [("test_public", d, light, n) for d in ("bad", "good")
       for n in range(2) for light in ("regular", "shift_1")]
    + [("test_private", "unknown", "regular", i) for i in range(2)]
    + [("test_private_mixed", "unknown", "mixed", i) for i in range(2)]
)
SHIFTED = [i for i, r in enumerate(LIGHTING_ROWS)
           if r[2] != "regular" or r[1] == "unknown"]


def lighting_table(shift=0.0, validation_shift=0.0):
    """
    Distance table in the MVTec AD 2 layout. Defective images are 0.5
    farther from every reference; `shift` moves the images under other
    lightings and the unlabeled ones even farther, and `validation_shift`
    the validation normals.
    """
    generator = torch.Generator().manual_seed(0)
    distances = 0.5 * torch.rand(len(LIGHTING_ROWS), 8, 200,
                                 generator=generator)
    for i in range(8):
        distances[i, i] = 0
    for i, (_, defect, _, _) in enumerate(LIGHTING_ROWS):
        if defect == "bad":
            distances[i] += 0.5
    distances[SHIFTED] += shift
    distances[8:11] += validation_shift
    splits, defects, lightings, objects = map(list, zip(*LIGHTING_ROWS))
    return {
        "distances": distances, "masks": None, "grid": (10, 20),
        "images": [f"toy/{s}/{d}/{n:03d}_{l}.png"
                   for s, d, l, n in LIGHTING_ROWS],
        "splits": splits, "defects": defects, "lightings": lightings,
        "objects": objects, "n_references": 8,
        "metadata": {"category": "toy"},
    }


def test_query_groups_of_the_lighting_experiment():
    """
    Validation normals, test images under the regular lighting, test images
    under other lightings and the unlabeled private images each get their
    own group; the unlabeled ones never become "good".
    """
    groups = list(query_groups(lighting_table()))
    assert groups == (
        ["train_heldout"] * 8 + ["validation_good"] * 3
        + ["test_defect", "shifted_defect"] * 2
        + ["test_good", "shifted_good"] * 2
        + ["unlabeled_regular"] * 2 + ["unlabeled_mixed"] * 2
    )


def test_lighting_metrics_use_only_the_training_lighting():
    """
    The metrics and the AUROC only see images under the training lighting:
    moving the other lightings and the unlabeled images far away changes
    their scores but no threshold, rate or AUROC. The pooled false alarm
    rate includes the validation normals, and the scores keep the lighting
    and object of each image (here the validation normals are moved up so
    that they all raise an alarm and count in the pooled rate).
    """
    config = {"shots": [2, 5], "n_seeds": 3, "n_std": 3, "alpha": 0.25}
    scores, metrics, auroc = run_category(
        lighting_table(validation_shift=1.0), config)
    moved_scores, moved_metrics, moved_auroc = run_category(
        lighting_table(shift=5.0, validation_shift=1.0), config)

    pd.testing.assert_frame_equal(metrics, moved_metrics)
    pd.testing.assert_frame_equal(auroc, moved_auroc)
    shifted = scores["group"].str.startswith(("shifted", "unlabeled"))
    assert (moved_scores.loc[shifted, "score"]
            > scores.loc[shifted, "score"] + 4).all()

    row = metrics[(metrics["rule"] == "max")].iloc[0]
    draw = scores[(scores["shot"] == row["shot"])
                  & (scores["seed"] == row["seed"])]
    normal = draw["group"].isin(["train_heldout", "validation_good",
                                 "test_good"])
    assert row["far"] == pytest.approx(
        np.mean(draw.loc[normal, "score"] > row["threshold"]))
    assert row["far_validation"] == 1.0
    assert {"lighting", "object"} <= set(scores.columns)
    assert set(scores.loc[shifted, "lighting"]) == {"shift_1", "regular",
                                                    "mixed"}
