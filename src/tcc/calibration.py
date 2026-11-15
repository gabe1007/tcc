"""Threshold calibration from normal images only (Stage 3, D010).

Three steps for one random draw of N normal images:
1. Scores: the leave-one-out score of each drawn image (calibration) and
   the score of every other image with the bank of the whole draw.
2. Threshold rules, which see only the calibration scores: max, mean + 3
   std, and split conformal at level alpha.
3. Alarm rate at the threshold: the false alarm rate on normal images and
   one minus the miss rate on defective ones. An image raises an alarm when
   its score is strictly above the threshold.
"""

import math

import numpy as np
import torch

from tcc.scoring import image_scores, subset_distances


def draw_scores(
    distances: torch.Tensor, masks: torch.Tensor | None, draw: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Scores of one draw of reference images, read from a distance table.

    distances: (n_queries, n_references, n_patches), where query i is
    reference i for i < n_references (tcc.distances). masks: (n_queries,
    n_patches) bool, or None. draw: the indices of the N drawn references.

    Returns (calibration, scores):
    - calibration (N,): leave-one-out score of each drawn image, with the
      bank of the other N - 1 (its own rotations leave with it). Empty for
      N = 1, which has no leave-one-out bank.
    - scores (n_queries,): score of every query with the bank of the whole
      draw. NaN on the rows of the draw, which are in that bank.
    Background patches (mask False) get distance 0, as in the official code.
    """
    n = len(draw)
    assert len(set(draw)) == n, "a draw cannot repeat an image"

    patch_distances = subset_distances(distances, draw)
    within = distances[draw][:, draw]  # (N, N, n_patches), a copy
    within[torch.arange(n), torch.arange(n)] = math.inf  # leave one out
    loo_distances = within.min(dim=1).values
    if masks is not None:
        patch_distances[~masks] = 0
        loo_distances[~masks[draw]] = 0

    scores = image_scores(patch_distances).double()
    scores[draw] = math.nan
    calibration = torch.empty(0, dtype=torch.float64)
    if n > 1:
        calibration = image_scores(loo_distances).double()
    return calibration.numpy(), scores.numpy()


def max_rule(calibration: np.ndarray) -> float:
    """
    Largest calibration score. Same as conformal at the smallest level
    reachable with N scores, alpha = 1 / (N + 1).
    """
    return float(np.max(calibration))


def mean_std_rule(calibration: np.ndarray, n_std: float = 3.0) -> float:
    """
    Mean plus n_std sample standard deviations (ddof=1) of the calibration
    scores: the baseline of MVTec AD 2. No guarantee on the false alarm rate.
    """
    assert len(calibration) >= 2, "the standard deviation needs two scores"
    return float(np.mean(calibration) + n_std * np.std(calibration, ddof=1))


def conformal_rule(calibration: np.ndarray, alpha: float) -> float | None:
    """
    Split conformal threshold: the k-th smallest of the N calibration
    scores, k = ceil((N + 1)(1 - alpha)). If the scores of normal images
    are exchangeable, a new normal image exceeds it with probability at
    most alpha. None when k > N: N scores cannot guarantee that alpha.
    """
    n = len(calibration)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return None
    return float(np.sort(calibration)[k - 1])


def alarm_rate(scores: np.ndarray, threshold: float) -> float:
    """
    Fraction of scores strictly above the threshold. On normal images it is
    the false alarm rate; on defective ones, one minus the miss rate.
    """
    scores = np.asarray(scores)
    assert not np.isnan(scores).any(), "scores of images in the bank"
    return float(np.mean(scores > threshold))
