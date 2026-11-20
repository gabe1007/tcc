"""
Tests of the FAR x miss curve (tcc.results).

The curve is built from hand-made scores whose best threshold for each
false alarm rate can be worked out on paper. The summaries built on it (by
defect type, rule against the ideal threshold) and the check of the
background mask against the ground truth use small worked examples too.
"""

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

from tcc.results import (
    auroc,
    auroc_by_lighting,
    by_defect_type,
    defect_share_in_foreground,
    lighting_alarms,
    mean_miss_curve,
    miss_at_far,
    paired_shift,
    review_bands,
    rule_against_ideal,
)

NORMAL = np.arange(1.0, 11.0)  # 1..10
DEFECT = np.array([5.5, 8.5, 20.0])


@pytest.mark.parametrize(
    "far, expected",
    [
        (0.0, 2 / 3),  # no alarm allowed: threshold 10, misses 5.5 and 8.5
        (0.1, 2 / 3),  # 1 alarm (the 10): threshold 9, same misses
        (0.2, 1 / 3),  # 2 alarms: threshold 8, misses only 5.5
        (0.5, 0.0),  # 5 alarms: threshold 5, catches all three
        (1.0, 0.0),  # every normal may alarm: no threshold, nothing missed
    ],
)
def test_miss_at_far_on_a_worked_example(far, expected):
    """
    Normal scores 1..10 and defects 5.5, 8.5 and 20. A false alarm rate f
    allows floor(10 f) normals above the threshold; the lowest such
    threshold is the next normal score. Defects at or below it are missed.
    """
    miss = miss_at_far(NORMAL, DEFECT, np.array([far]))
    assert miss[0] == pytest.approx(expected)


def test_miss_at_far_never_exceeds_the_false_alarm_rate():
    """
    At the threshold behind each point, the observed false alarm rate is at
    most the target, also with tied scores and rates like 0.29 * 100 that
    float arithmetic puts just below an integer.
    """
    rng = np.random.default_rng(0)
    normal = np.round(rng.random(100), 2)  # many ties
    far_grid = np.linspace(0, 1, 101)
    allowed = np.floor(far_grid * 100 + 1e-9).astype(int)
    assert allowed[29] == 29
    for far, k in zip(far_grid, allowed):
        miss = miss_at_far(normal, normal + 10, np.array([far]))[0]
        threshold = np.sort(normal)[::-1][k] if k < 100 else -np.inf
        assert np.mean(normal > threshold) <= far + 1e-12
        assert miss == 0.0  # the defects are all far above


def test_miss_at_far_lowest_threshold_is_used():
    """
    With 0.29 allowed on 100 normals (29 alarms), the threshold is the 30th
    largest normal score, not the 29th: one lower and the 30th would alarm.
    """
    normal = np.arange(1.0, 101.0)  # 30th largest is 71
    defect = np.array([71.0, 71.5])
    assert miss_at_far(normal, defect, np.array([0.29]))[0] == 0.5


def test_mean_miss_curve_averages_draws_and_ignores_calibration():
    """
    The curve of one (category, N) is the mean over seeds. Both held-out
    normal groups count (the test normal sets the threshold here), and
    calibration images do not: a huge calibration score would otherwise
    take the only allowed alarm.
    """
    rows = []
    for seed, defect_score in [(0, 0.95), (1, 2.0)]:
        for score, group in [(0.9, "train_heldout"), (1.0, "test_good"),
                             (99.0, "calibration"),
                             (defect_score, "test_defect")]:
            rows.append({"category": "toy", "shot": 2, "seed": seed,
                         "group": group, "score": score})
    curve = mean_miss_curve(pd.DataFrame(rows), np.array([0.0]))
    # FAR 0: threshold 1.0 (the test normal). Seed 0 misses its defect
    # (0.95), seed 1 catches it (2.0)
    assert curve["miss"].tolist() == [0.5]


def test_auroc_matches_sklearn_with_ties():
    """
    The rank-based AUROC equals sklearn's on scores rounded to one decimal,
    so that many defect scores tie with normal ones (a tie counts half).
    """
    rng = np.random.default_rng(0)
    normal = np.round(rng.random(200), 1)
    defect = np.round(rng.random(50) + 0.3, 1)
    expected = roc_auc_score(
        np.r_[np.zeros(200), np.ones(50)], np.r_[normal, defect]
    )
    assert auroc(normal, defect) == pytest.approx(expected)
    assert auroc(np.array([1.0, 2.0]), np.array([3.0])) == 1.0
    assert auroc(np.array([1.0, 2.0]), np.array([0.0])) == 0.0


def draw_rows(seed, defects, shot=2, category="toy"):
    """
    One draw with the normal scores 1..10 (half train_heldout, half
    test_good), a calibration image with a huge score, and the given
    (defect type, score) pairs.
    """
    rows = [(float(v), "train_heldout" if v % 2 else "test_good", "good")
            for v in range(1, 11)]
    rows.append((99.0, "calibration", "good"))
    rows += [(score, "test_defect", defect) for defect, score in defects]
    return [{"category": category, "shot": shot, "seed": seed, "group": group,
             "defect": defect, "score": score}
            for score, group, defect in rows]


def test_by_defect_type_on_a_worked_example():
    """
    Normals 1..10, FAR 0.2: two alarms allowed, threshold 8. In seed 0 the
    crack (8.5) is caught and the dent (5.5) is missed; in seed 1 both are
    missed. Means over the two draws: crack 0.5, dent 1.0, all 0.75.
    AUROC of the crack: above 8 of 10 normals in seed 0, 7 in seed 1.
    """
    scores = pd.DataFrame(
        draw_rows(0, [("crack", 8.5), ("dent", 5.5)])
        + draw_rows(1, [("crack", 7.5), ("dent", 5.5)])
    )
    table = by_defect_type(scores, far=0.2).set_index("defect")
    assert table["miss"].to_dict() == {"all": 0.75, "crack": 0.5, "dent": 1.0}
    assert table.loc["crack", "auroc"] == pytest.approx(0.75)
    assert table.loc["dent", "auroc"] == pytest.approx(0.5)
    assert (table["shot"] == 2).all()


def test_by_defect_type_refuses_two_categories():
    scores = pd.DataFrame(draw_rows(0, [("crack", 8.5)])
                          + draw_rows(0, [("crack", 8.5)], category="other"))
    with pytest.raises(AssertionError):
        by_defect_type(scores, far=0.2)


def test_rule_against_ideal_separates_threshold_and_spread():
    """
    Normals 1..10 in both draws. Defects 9.2, 9.5, 9.7 and 20 in seed 0;
    7.5, 9.5, 9.7 and 20 in seed 1. Ideal curves (miss at FAR 0, 0.1, 0.2):
    seed 0: 0.75, 0, 0; seed 1: 0.75, 0.25, 0.25; mean: 0.75, 0.125, 0.125.

    Rule "a": threshold 10.5 in seed 0 (FAR 0, miss 0.75) and 8 in seed 1
    (FAR 0.2, miss 0.25). Each is on the curve of its own draw, so the
    threshold loses nothing; but the mean (FAR 0.1, miss 0.5) is 0.375
    above the mean curve at FAR 0.1, from the spread between draws. Of
    that, the mean curve at the FAR of each draw (0.75 and 0.125, mean
    0.4375) gives 0.3125 for the bend of the mean curve, and 0.0625 comes
    from the draws: seed 1, at FAR 0.2, is harder than the mean (0.25
    against 0.125).

    Rule "b": threshold 9.6 in both draws (FAR 0.1, miss 0.5). The ideal
    threshold with that FAR is 9 (miss 0 and 0.25): the threshold itself
    loses 0.375, and there is no spread. A rule without threshold (NaN) is
    left out.
    """
    tail = [("crack", 9.5), ("crack", 9.7), ("crack", 20.0)]
    scores = pd.DataFrame(draw_rows(0, [("crack", 9.2), *tail])
                          + draw_rows(1, [("crack", 7.5), *tail]))
    metrics = pd.DataFrame(
        [("a", 0, 10.5, 0.0, 0.75), ("a", 1, 8.0, 0.2, 0.25),
         ("b", 0, 9.6, 0.1, 0.5), ("b", 1, 9.6, 0.1, 0.5),
         ("c", 0, np.nan, np.nan, np.nan), ("c", 1, np.nan, np.nan, np.nan)],
        columns=["rule", "seed", "threshold", "far", "miss"],
    ).assign(category="toy", shot=2)
    curve = mean_miss_curve(scores, np.array([0.0, 0.1, 0.2]))
    assert curve["miss"].tolist() == [0.75, 0.125, 0.125]

    table = rule_against_ideal(scores, metrics, curve).set_index("rule")
    assert list(table.index) == ["a", "b"]
    assert table.loc["a"].drop(["category", "shot"]).to_dict() == pytest.approx(
        {"far": 0.1, "miss": 0.5, "ideal_same_draw": 0.5,
         "mean_curve_at_draw_far": 0.4375, "ideal_at_mean_far": 0.125})
    assert table.loc["b"].drop(["category", "shot"]).to_dict() == pytest.approx(
        {"far": 0.1, "miss": 0.5, "ideal_same_draw": 0.125,
         "mean_curve_at_draw_far": 0.125, "ideal_at_mean_far": 0.125})


def test_defect_share_in_foreground(tmp_path):
    """
    Three defective images on a 2 x 4 grid (rows x columns) whose defect
    covers the left half of the image. With the foreground on the left
    half, the whole defect is kept (1); on the right half, none of it (0);
    on the top row, half of it (0.5). The normal image is left out.
    """
    truth = np.zeros((28, 56), dtype=np.uint8)
    truth[:, :28] = 255
    folder = tmp_path / "toy" / "ground_truth" / "crack"
    folder.mkdir(parents=True)
    for name in ("000", "001", "002"):
        cv2.imwrite(str(folder / f"{name}_mask.png"), truth)

    left = np.zeros((2, 4), dtype=bool)
    left[:, :2] = True
    top = np.zeros((2, 4), dtype=bool)
    top[0] = True
    masks = np.stack([left, left, ~left, top]).reshape(4, 8)
    table = {
        "grid": (2, 4),
        "images": ["toy/test/good/000.png"]
        + [f"toy/test/crack/00{i}.png" for i in range(3)],
        "defects": ["good", "crack", "crack", "crack"],
        "masks": torch.from_numpy(masks),
    }
    shares = defect_share_in_foreground(table, root=tmp_path)
    assert shares["image"].tolist() == table["images"][1:]
    assert shares["share"].tolist() == pytest.approx([1.0, 0.0, 0.5])


def lighting_scores(rows):
    """
    Scores of the lighting experiment from (seed, group, lighting, object,
    score) tuples, all with category toy and N = 2.
    """
    return pd.DataFrame(
        [{"category": "toy", "shot": 2, "seed": seed, "group": group,
          "lighting": lighting, "object": number, "score": score}
         for seed, group, lighting, number, score in rows])


def test_lighting_alarms_per_image_and_lighting():
    """
    Thresholds of the max rule: 1.0 in seed 0 and 2.0 in seed 1. Another
    rule is ignored, and so is seed 2, which has no threshold: counting it
    would lower the shift_1 probability to 2/3. The normal object 0 alarms
    in both draws under shift_1 (1.5 > 1.0, 2.5 > 2.0) and in none under
    the regular lighting; the defect alarms in seed 0 only (in seed 1 its
    score equals the threshold, which is not an alarm); the unlabeled image
    in seed 1 only.
    """
    scores = lighting_scores([
        (0, "test_good", "regular", 0, 0.5), (1, "test_good", "regular", 0, 1.5),
        (0, "shifted_good", "shift_1", 0, 1.5),
        (1, "shifted_good", "shift_1", 0, 2.5),
        (0, "test_defect", "regular", 0, 1.2),
        (1, "test_defect", "regular", 0, 2.0),
        (0, "unlabeled_mixed", "mixed", 7, 0.9),
        (1, "unlabeled_mixed", "mixed", 7, 2.1),
        (0, "calibration", "regular", 3, 9.0),
        (2, "shifted_good", "shift_1", 0, 0.1),
    ])
    metrics = pd.DataFrame(
        [("max", 0, 1.0), ("max", 1, 2.0), ("max", 2, np.nan),
         ("mean_std", 0, 99.0)],
        columns=["rule", "seed", "threshold"],
    ).assign(category="toy", shot=2)
    table = lighting_alarms(scores, metrics, "max").set_index(
        ["kind", "lighting", "object"])["alarm_probability"]
    assert table.to_dict() == {
        ("defect", "regular", 0): 0.5,
        ("good", "regular", 0): 0.0,
        ("good", "shift_1", 0): 1.0,
        ("unlabeled", "mixed", 7): 0.5,
    }


def test_paired_shift_compares_the_same_object_in_the_same_draw():
    """
    Normal object 0: 1.0 -> 1.5 in seed 0 and 2.0 -> 2.0 in seed 1, so a
    mean shift of 0.25 and a mean relative shift of 0.25. Defective object 0
    (another object, despite the same number): 4.0 -> 2.0, so -2.0 and
    -0.5. The regular lighting is not a row of its own.
    """
    scores = lighting_scores([
        (0, "test_good", "regular", 0, 1.0), (0, "shifted_good", "shift_1", 0, 1.5),
        (1, "test_good", "regular", 0, 2.0), (1, "shifted_good", "shift_1", 0, 2.0),
        (0, "test_defect", "regular", 0, 4.0),
        (0, "shifted_defect", "shift_1", 0, 2.0),
    ])
    table = paired_shift(scores).set_index(["kind", "object", "lighting"])
    assert table.loc[("good", 0, "shift_1"), "shift"] == pytest.approx(0.25)
    assert table.loc[("good", 0, "shift_1"), "relative"] == pytest.approx(0.25)
    assert table.loc[("defect", 0, "shift_1"), "shift"] == pytest.approx(-2.0)
    assert table.loc[("defect", 0, "shift_1"), "relative"] == pytest.approx(-0.5)
    assert len(table) == 2


def test_auroc_by_lighting_within_each_lighting_and_draw():
    """
    Under the regular lighting, the defect (2.0) is above the normal (1.0)
    in seed 0 and below it (0.5 < 1.0) in seed 1: AUROC 0.5. Under shift_1
    every score rises, but the defect stays above the normal of its own
    draw: AUROC 1. Pooling the draws would compare the defect of seed 0
    (4.0) with the normal of seed 1 (5.0) and give 0.75. Unlabeled and
    calibration images do not count.
    """
    scores = lighting_scores([
        (0, "test_good", "regular", 0, 1.0), (0, "test_defect", "regular", 0, 2.0),
        (1, "test_good", "regular", 0, 1.0), (1, "test_defect", "regular", 0, 0.5),
        (0, "shifted_good", "shift_1", 0, 3.0),
        (0, "shifted_defect", "shift_1", 0, 4.0),
        (1, "shifted_good", "shift_1", 0, 5.0),
        (1, "shifted_defect", "shift_1", 0, 5.5),
        (0, "unlabeled_mixed", "regular", 7, 0.1),
        (0, "calibration", "regular", 3, 9.0),
    ])
    table = auroc_by_lighting(scores).set_index("lighting")["auroc"]
    assert table.to_dict() == {"regular": 0.5, "shift_1": 1.0}


def test_review_bands_use_the_thresholds_of_each_draw():
    """
    Seed 0 calibrates on 1 and 3: low 3, high 5. Seed 1 on 2 and 2.5: low
    2.5, high 3. A score equal to a threshold stays below it (3.0 is ok in
    seed 0, review in seed 1; 5.0 is review in seed 0). The same score 4.0
    is review in seed 0 and defect in seed 1: pooling the draws, or taking
    the thresholds of another seed, would give the same band to both. The
    N = 1 draw has no threshold and is left out, and calibration rows are
    not banded.
    """
    rows = [(2, 0, "calibration", 1.0), (2, 0, "calibration", 3.0),
            (2, 0, "test_good", 3.0), (2, 0, "test_defect", 4.0),
            (2, 0, "test_defect", 5.0), (2, 0, "test_defect", 5.1),
            (2, 1, "calibration", 2.0), (2, 1, "calibration", 2.5),
            (2, 1, "train_heldout", 2.5), (2, 1, "test_good", 3.0),
            (2, 1, "test_defect", 4.0),
            (1, 0, "calibration", np.nan), (1, 0, "test_good", 0.1)]
    scores = pd.DataFrame(rows, columns=["shot", "seed", "group", "score"])
    bands = review_bands(scores.assign(category="toy"))
    assert list(zip(bands["seed"], bands["score"], bands["band"])) == [
        (0, 3.0, "ok"), (0, 4.0, "review"), (0, 5.0, "review"),
        (0, 5.1, "defect"),
        (1, 2.5, "ok"), (1, 3.0, "review"), (1, 4.0, "defect"),
    ]
    assert bands.groupby("seed")["high"].first().to_dict() == {0: 5.0, 1: 3.0}
