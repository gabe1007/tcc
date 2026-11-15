"""
Tests of the threshold calibration (tcc.calibration).

Three groups: the scores of a draw read from a distance table (leave-one-out
included), the threshold rules, and the alarm rate. They use small
hand-made or random tensors: no model and no dataset. The conformal rule is
also checked by simulation: its false alarm guarantee must hold.
"""

import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tcc.calibration import (
    alarm_rate,
    conformal_rule,
    draw_scores,
    max_rule,
    mean_std_rule,
)
from tcc.scoring import image_score, image_scores, subset_distances


def random_table(n_queries=7, n_references=5, n_patches=200, seed=0):
    """
    Random distance table in which query i is reference i for the first
    n_references rows: its own column is zero, as for a real image
    compared with itself.
    """
    generator = torch.Generator().manual_seed(seed)
    distances = torch.rand(n_queries, n_references, n_patches,
                           generator=generator)
    for i in range(n_references):
        distances[i, i] = 0
    return distances


def test_image_scores_match_image_score_row_by_row():
    """
    The batched score equals the single-image score on every row, with 200
    patches (top 2) and with 50 (under 100 patches: the max).
    """
    for n_patches in (200, 50):
        distances = torch.rand(6, n_patches)
        expected = [image_score(row) for row in distances]
        np.testing.assert_allclose(image_scores(distances).numpy(), expected,
                                   rtol=1e-6)


@pytest.mark.parametrize("draw", [[3, 0, 4], [1, 4]])
def test_calibration_scores_leave_each_drawn_image_out(draw):
    """
    The calibration score of drawn image i is its score with the bank of the
    other drawn images, never with its own column.

    Row i has distance 0 in column i, so any use of its own column would
    give a score of 0. Compared with the bank built by subset_distances.
    N = 2, the smallest draw with a calibration, leaves a bank of one image.
    """
    distances = random_table()
    calibration, _ = draw_scores(distances, None, draw)
    assert calibration.shape == (len(draw),)
    for position, i in enumerate(draw):
        others = [j for j in draw if j != i]
        expected = image_score(subset_distances(distances[[i]], others)[0])
        assert calibration[position] == pytest.approx(expected)
    assert (calibration > 0.5).all()


def test_scores_use_the_whole_draw_and_hide_the_drawn_rows():
    """
    Every query outside the draw (training images not drawn and test
    images) is scored with the bank of the whole draw. The drawn rows are
    NaN: they are in the bank, so their score would be 0 and must not be
    used as a normal score by mistake.
    """
    distances = random_table()
    draw = [1, 2]
    _, scores = draw_scores(distances, None, draw)
    assert np.isnan(scores[draw]).all()
    for i in [0, 3, 4, 5, 6]:
        expected = image_score(subset_distances(distances[[i]], draw)[0])
        assert scores[i] == pytest.approx(expected)


def test_one_image_draw_has_no_calibration_score():
    """
    With N = 1 the leave-one-out bank is empty: no calibration score, and no
    threshold can be calibrated (D010). Other queries are still scored.
    """
    calibration, scores = draw_scores(random_table(), None, [2])
    assert calibration.shape == (0,)
    assert np.isfinite(np.delete(scores, 2)).all()


def test_background_patches_do_not_count():
    """
    Patches outside the mask get distance 0, in the calibration scores and
    in the other scores. A background patch with a huge distance must not
    raise the score.
    """
    distances = random_table(n_patches=100)
    distances[:, :, 0] = 50.0  # patch 0 is far from everything
    masks = torch.ones(7, 100, dtype=torch.bool)
    masks[:, 0] = False  # ... but it is background
    calibration, scores = draw_scores(distances, masks, [0, 1, 2])
    assert (calibration < 1).all()
    assert (np.delete(scores, [0, 1, 2]) < 1).all()


def test_draw_cannot_repeat_an_image():
    """
    A draw with the same image twice would put it in its own leave-one-out
    bank, so it is refused.
    """
    with pytest.raises(AssertionError):
        draw_scores(random_table(), None, [1, 1, 2])


def test_max_and_mean_std_rules():
    """
    max of [1, 2, 3] is 3. mean + 3 std with the sample std (ddof=1): the
    mean is 2 and the std is 1, so 5. With the population std (ddof=0) it
    would be 4.45.
    """
    calibration = np.array([3.0, 1.0, 2.0])
    assert max_rule(calibration) == 3.0
    assert mean_std_rule(calibration) == pytest.approx(5.0)


def test_mean_std_rule_needs_two_scores():
    with pytest.raises(AssertionError):
        mean_std_rule(np.array([1.0]))


@pytest.mark.parametrize(
    "n, alpha, expected",
    [
        (10, 0.1, 10),  # k = ceil(9.9) = 10: the max
        (9, 0.1, 9),  # k = ceil(9.0) = 9: smallest N for alpha = 0.1
        (20, 0.1, 19),  # k = ceil(18.9) = 19: second largest
        (19, 0.05, 19),  # k = ceil(19.0) = 19
        (4, 0.2, 4),  # k = ceil(4.0) = 4
        (8, 0.1, None),  # k = ceil(8.1) = 9 > 8: impossible
        (5, 0.1, None),  # k = 6 > 5: impossible
    ],
)
def test_conformal_rule_takes_the_kth_smallest(n, alpha, expected):
    """
    The conformal threshold is the k-th smallest score, k = ceil((N+1)(1 -
    alpha)), and None when k > N. Scores are 1..N shuffled, so the k-th
    smallest is k. Catches an off-by-one in k and unsorted scores.
    """
    calibration = np.random.default_rng(0).permutation(np.arange(1.0, n + 1))
    assert conformal_rule(calibration, alpha) == expected


def test_conformal_rank_matches_exact_arithmetic():
    """
    Float error never changes k: same result as exact fractions for the
    usual alpha values and N up to 200.
    """
    for alpha in ("0.01", "0.02", "0.05", "0.1", "0.2", "0.25", "0.3"):
        for n in range(1, 201):
            calibration = np.arange(1.0, n + 1)
            k = math.ceil((n + 1) * (1 - Fraction(alpha)))
            expected = float(k) if k <= n else None
            assert conformal_rule(calibration, float(alpha)) == expected


@pytest.mark.parametrize("n, alpha", [(9, 0.1), (20, 0.1), (19, 0.05)])
def test_conformal_guarantee_holds_by_simulation(n, alpha):
    """
    With exchangeable normal scores, a new normal score exceeds the
    conformal threshold with probability 1 - k/(N+1) <= alpha.

    20,000 simulated calibrations of N uniform scores plus one new score.
    The observed rate must match 1 - k/(N+1) within 4 standard errors.
    Catches a rule that is too low (rate above alpha).
    """
    rng = np.random.default_rng(0)
    trials = 20_000
    samples = rng.random((trials, n + 1))
    alarms = [
        sample[n] > conformal_rule(sample[:n], alpha) for sample in samples
    ]
    k = math.ceil((n + 1) * (1 - alpha))
    assert 1 - Fraction(k, n + 1) <= Fraction(str(alpha))
    expected = 1 - k / (n + 1)
    error = math.sqrt(expected * (1 - expected) / trials)
    assert np.mean(alarms) == pytest.approx(expected, abs=4 * error)


def test_alarm_rate_is_strictly_above_the_threshold():
    """
    A score equal to the threshold is not an alarm: with the max rule, the
    largest calibration score itself must not count as a false alarm.
    """
    scores = np.array([0.1, 0.5, 0.5, 0.9])
    assert alarm_rate(scores, 0.5) == 0.25


def test_alarm_rate_refuses_nan_scores():
    """
    NaN marks the images of the draw (in the bank). Comparisons with NaN are
    False, so they would silently count as "no alarm": refused instead.
    """
    with pytest.raises(AssertionError):
        alarm_rate(np.array([0.1, math.nan]), 0.5)
