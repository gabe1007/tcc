"""Summaries and figure style of the few-shot experiment (notebooks 04, 05).

The FAR x miss curve answers "with the best threshold for a given false
alarm rate, how many defects would pass?". That threshold is set by the
scores of the held-out normal images alone, which a factory never has, so
the curve is for evaluation only: it is the reference against which the
calibration rules, which only see the N drawn images, are measured.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tcc.data import MVTEC_AD_ROOT
from tcc.onboarding import review_thresholds
from tcc.reproduce import REPO_ROOT

RUNS_DIR = REPO_ROOT / "outputs" / "fewshot"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"

# Labels in Portuguese: the figures go to the monograph
RULE_LABELS = {
    "max": "Máximo",
    "mean_std": "Média + 3σ",
    "conformal": "Conformal (α = 0,1)",
}
# Categorical slots 1-3 of the dataviz reference palette (validated
# all-pairs for color vision deficiency), plus a marker per rule
RULE_COLORS = {"max": "#2a78d6", "mean_std": "#eb6834", "conformal": "#1baf7a"}
RULE_MARKERS = {"max": "o", "mean_std": "s", "conformal": "D"}
# Ordinal blue ramp for N (validated: monotone, visible steps)
SHOT_COLORS = {1: "#86b6ef", 2: "#3987e5", 5: "#256abf", 10: "#184f95",
               20: "#0d366b"}
INK = {"primary": "#0b0b0b", "secondary": "#52514e", "muted": "#898781",
       "grid": "#e1e0d9", "axis": "#c3c2b7"}


def set_style():
    """
    Thin lines, recessive grid and axes, text in ink colors.
    """
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.edgecolor": INK["axis"],
        "axes.labelcolor": INK["secondary"],
        "axes.titlecolor": INK["primary"],
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": INK["grid"],
        "grid.linewidth": 0.6,
        "xtick.color": INK["muted"],
        "ytick.color": INK["muted"],
        "xtick.labelcolor": INK["secondary"],
        "ytick.labelcolor": INK["secondary"],
        "legend.frameon": False,
        "lines.linewidth": 1.6,
        "lines.markersize": 6,
    })


def miss_at_far(
    normal_scores: np.ndarray, defect_scores: np.ndarray, far_grid: np.ndarray
) -> np.ndarray:
    """
    Miss rate at the lowest threshold whose false alarm rate is at most
    each value of far_grid (alarm: score strictly above the threshold).

    With n normal scores, a rate f allows floor(f * n) alarms, so the
    threshold is the (floor(f * n) + 1)-th largest normal score; any lower
    threshold would raise one more alarm. The threshold depends on the
    normal scores alone, and, since a lower threshold never misses more
    defects, it is also the one with the fewest misses at that rate.
    Evaluation only: it needs the held-out normal images.
    """
    normal = np.sort(normal_scores)[::-1]
    defect = np.sort(defect_scores)
    # The tolerance keeps float error from losing one alarm, e.g.
    # 0.29 * 100 = 28.999999999999996
    allowed = np.floor(np.asarray(far_grid) * len(normal) + 1e-9).astype(int)
    thresholds = np.where(
        allowed < len(normal),
        normal[np.minimum(allowed, len(normal) - 1)],
        -np.inf,
    )
    return np.searchsorted(defect, thresholds, side="right") / len(defect)


def mean_miss_curve(scores: pd.DataFrame, far_grid: np.ndarray) -> pd.DataFrame:
    """
    FAR x miss curve of each (category, N), averaged over the draws: for
    every seed, the miss rate at each false alarm rate of far_grid, with the
    normal images never drawn (train_heldout and test_good) and the
    defective test images. Calibration images are left out.
    """
    frames = []
    for (category, shot), draws in scores.groupby(["category", "shot"]):
        curves = []
        for _, draw in draws.groupby("seed"):
            normal, defects = held_out(draw)
            curves.append(miss_at_far(
                normal, defects["score"].to_numpy(), far_grid
            ))
        frames.append(pd.DataFrame({
            "category": category,
            "shot": shot,
            "far": far_grid,
            "miss": np.mean(curves, axis=0),
        }))
    return pd.concat(frames, ignore_index=True)


def held_out(draw: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    """
    The images of one draw that measure: the scores of the normal images
    never drawn (train_heldout and test_good) and the rows of the defective
    test images. Calibration images are left out.
    """
    normal = draw["group"].isin(["train_heldout", "test_good"])
    defects = draw[draw["group"] == "test_defect"]
    return draw.loc[normal, "score"].to_numpy(), defects


def auroc(normal_scores: np.ndarray, defect_scores: np.ndarray) -> float:
    """
    Probability that a defective image scores above a normal one (a tie
    counts half): the area under the ROC curve, from 0 to 1.
    """
    normal = np.sort(normal_scores)
    below = np.searchsorted(normal, defect_scores, side="left")
    ties = np.searchsorted(normal, defect_scores, side="right") - below
    return float(np.mean(below + ties / 2) / len(normal))


def by_defect_type(scores: pd.DataFrame, far: float) -> pd.DataFrame:
    """
    How each defect type of one category separates from the normal images
    never drawn, averaged over the draws. One row per (shot, defect), with
    "all" for the defects together:
    - miss: miss rate at the lowest threshold with a false alarm rate of at
      most `far` (miss_at_far), so every N is compared at the same rate.
    - auroc: needs no threshold.
    """
    assert scores["category"].nunique() == 1, "one category at a time"
    rows = []
    for (shot, seed), draw in scores.groupby(["shot", "seed"]):
        normal, defects = held_out(draw)
        groups = [("all", defects), *defects.groupby("defect")]
        for defect, group in groups:
            values = group["score"].to_numpy()
            rows.append({
                "shot": shot,
                "defect": defect,
                "miss": miss_at_far(normal, values, np.array([far]))[0],
                "auroc": auroc(normal, values),
            })
    return pd.DataFrame(rows).groupby(["shot", "defect"]).mean().reset_index()


def rule_against_ideal(
    scores: pd.DataFrame, metrics: pd.DataFrame, curve: pd.DataFrame
) -> pd.DataFrame:
    """
    Each rule against the ideal threshold, per (category, rule, shot), as
    means over the draws in which the rule has a threshold:
    - far, miss: of the rule.
    - ideal_same_draw: miss rate of the lowest threshold with the false
      alarm rate the rule got in that same draw (miss_at_far).
    - mean_curve_at_draw_far: the mean curve (mean_miss_curve) read at the
      false alarm rate the rule got in each draw.
    - ideal_at_mean_far: the mean curve read at the mean false alarm rate
      of the rule.

    The distance miss - ideal_at_mean_far splits in three:
    - miss - ideal_same_draw: what the threshold itself loses in a draw. It
      is not zero because the rule may sit above the lowest threshold with
      the same alarms.
    - ideal_same_draw - mean_curve_at_draw_far: each draw has its own
      curve. Nonzero when the false alarm rate of a draw goes with how hard
      that draw is (its curve above or below the mean one).
    - mean_curve_at_draw_far - ideal_at_mean_far: the false alarm rate
      changes from draw to draw, and the mean curve is not a straight line
      (positive where it bends upward).
    """
    draws = {
        key: held_out(draw)
        for key, draw in scores.groupby(["category", "shot", "seed"])
    }
    metrics = metrics.dropna(subset="threshold").copy()
    metrics["ideal_same_draw"] = [
        miss_at_far(
            draws[key][0], draws[key][1]["score"].to_numpy(), np.array([far])
        )[0]
        for key, far in zip(
            zip(metrics["category"], metrics["shot"], metrics["seed"]),
            metrics["far"],
        )
    ]
    lines = {key: line for key, line in curve.groupby(["category", "shot"])}
    metrics["mean_curve_at_draw_far"] = [
        np.interp(far, lines[key]["far"], lines[key]["miss"])
        for key, far in zip(
            zip(metrics["category"], metrics["shot"]), metrics["far"]
        )
    ]
    summary = metrics.groupby(["category", "rule", "shot"])[
        ["far", "miss", "ideal_same_draw", "mean_curve_at_draw_far"]
    ].mean().reset_index()
    summary["ideal_at_mean_far"] = [
        np.interp(far, lines[key]["far"], lines[key]["miss"])
        for key, far in zip(
            zip(summary["category"], summary["shot"]), summary["far"]
        )
    ]
    return summary


def defect_share_in_foreground(
    table: dict, root: Path = MVTEC_AD_ROOT
) -> pd.DataFrame:
    """
    For each defective image of a distance table with background masks
    (tcc.distances): the share of the ground-truth defect area that lies on
    foreground patches. Near 1, the mask keeps the defect; near 0, it
    throws the defect away as background, and the detector cannot see it.

    The ground-truth mask is reduced to the patch grid by averaging each
    block, as in notebook 02 (the whole image is resized, with no crop).
    """
    grid = table["grid"]
    rows = []
    for image, defect, mask in zip(
        table["images"], table["defects"], table["masks"].numpy()
    ):
        if defect == "good":
            continue
        path = Path(root) / image
        truth = path.parents[2] / "ground_truth" / defect
        truth = cv2.imread(
            str(truth / f"{path.stem}_mask.png"), cv2.IMREAD_GRAYSCALE
        )
        coverage = cv2.resize(
            truth.astype(np.float32), (grid[1], grid[0]),
            interpolation=cv2.INTER_AREA,
        ).ravel()
        rows.append({
            "image": image,
            "defect": defect,
            "share": coverage[mask].sum() / coverage.sum(),
        })
    return pd.DataFrame(rows)


# Groups of the lighting experiment (tcc.fewshot.query_groups) whose alarms
# are analyzed per lighting, with their kind of image
LIGHTING_GROUPS = {
    "test_good": "good", "shifted_good": "good",
    "test_defect": "defect", "shifted_defect": "defect",
    "unlabeled_regular": "unlabeled", "unlabeled_mixed": "unlabeled",
}


def lighting_alarms(
    scores: pd.DataFrame, metrics: pd.DataFrame, rule: str
) -> pd.DataFrame:
    """
    Probability that each image of the lighting experiment raises an alarm
    with the threshold of `rule`, over the draws in which the rule has one.
    One row per (shot, kind, lighting, object): kind is good, defect or
    unlabeled. Averaged over objects, it gives the false alarm rate (good),
    one minus the miss rate (defect) and the alarm rate of a production
    stream (unlabeled) under each lighting.
    """
    images = scores[scores["group"].isin(LIGHTING_GROUPS)]
    thresholds = metrics.loc[metrics["rule"] == rule,
                             ["category", "shot", "seed", "threshold"]]
    merged = images.merge(thresholds.dropna(),
                          on=["category", "shot", "seed"])
    merged["kind"] = merged["group"].map(LIGHTING_GROUPS)
    merged["alarm"] = merged["score"] > merged["threshold"]
    return (merged.groupby(["shot", "kind", "lighting", "object"])["alarm"]
            .mean().rename("alarm_probability").reset_index())


def auroc_by_lighting(scores: pd.DataFrame) -> pd.DataFrame:
    """
    AUROC of the test objects within each lighting: normal against
    defective images under the same lighting, in each draw, averaged over
    the draws. One row per (shot, lighting). Needs no threshold, so it
    tells a better separation from a threshold that moved: a lighting that
    raises every score changes the alarms, not this AUROC.
    """
    tests = scores[scores["group"].str.startswith(("test_", "shifted_"))]
    kind = tests["group"].map(LIGHTING_GROUPS)
    rows = []
    for (shot, lighting, _), draw in tests.groupby(
        ["shot", "lighting", "seed"]
    ):
        good = kind[draw.index] == "good"
        rows.append({
            "shot": shot,
            "lighting": lighting,
            "auroc": auroc(draw.loc[good, "score"].to_numpy(),
                           draw.loc[~good, "score"].to_numpy()),
        })
    return pd.DataFrame(rows).groupby(["shot", "lighting"]).mean().reset_index()


def review_bands(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Decision band of every scored image in every draw with N >= 2, with
    the two thresholds the onboarding sets from the calibration scores of
    that draw (tcc.onboarding.review_thresholds, D018): "ok" at or below
    the low one, "review" up to the high one, "defect" above it. Returns
    the rows that are not calibration, with the columns low, high and band.
    Defective images only measure the bands: the thresholds never see them.
    """
    keys = ["category", "shot", "seed"]
    scores = scores[scores["shot"] >= 2]
    calibration = scores[scores["group"] == "calibration"]
    thresholds = pd.DataFrame(
        [(*key, *review_thresholds(draw.to_numpy()))
         for key, draw in calibration.groupby(keys)["score"]],
        columns=keys + ["low", "high"],
    )
    images = scores[scores["group"] != "calibration"].merge(
        thresholds, on=keys, validate="many_to_one")
    images["band"] = np.select(
        [images["score"] <= images["low"], images["score"] <= images["high"]],
        ["ok", "review"], "defect")
    return images


def paired_shift(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Paired change of the score from the regular lighting to each other
    lighting, for the same test object in the same draw, averaged over the
    draws. One row per (shot, kind, object, lighting), kind good or defect:
    shift (score difference) and relative (difference over the regular
    score). The regular lighting itself is left out.
    """
    tests = scores[scores["group"].str.startswith(("test_", "shifted_"))]
    tests = tests.assign(kind=tests["group"].map(LIGHTING_GROUPS))
    keys = ["shot", "seed", "kind", "object"]
    regular = tests.loc[tests["lighting"] == "regular", keys + ["score"]]
    other = tests[tests["lighting"] != "regular"].merge(
        regular, on=keys, suffixes=("", "_regular"), validate="many_to_one")
    other["shift"] = other["score"] - other["score_regular"]
    other["relative"] = other["shift"] / other["score_regular"]
    return (other.groupby(["shot", "kind", "object", "lighting"])
            [["shift", "relative"]].mean().reset_index())
