"""
Tests of the FAR x miss curve (tcc.results).

The curve is built from hand-made scores whose best threshold for each
false alarm rate can be worked out on paper.
"""

import numpy as np
import pandas as pd
import pytest

from tcc.results import mean_miss_curve, miss_at_far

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
