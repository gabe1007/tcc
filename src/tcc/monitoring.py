"""Monitoring of the inspected images (Stage 5, D022).

The service logs every inspection (tcc.serving). This reads the log in
windows of consecutive inspections of one product version, with no label,
and compares each window with the enrollment of that version, its N normal
images:
1. Decision rates: OK, review, defect and invalid.
2. Scores: are they larger than the leave-one-out scores of the enrollment?
   Defects raise them too, so this signal mixes a change of light with the
   share of defects (D016).
3. Median distance of the patches of the product to the bank: are they
   larger? A change of light raises the distances over the whole product, a
   defect only in a few patches.
4. Embeddings: do the images differ from the enrollment images? MMD with a
   permutation test, exact over all splits for small windows.
A window raises a drift alarm on a signal when its p-value is under alpha.
The tests on 2 and 3 are one-sided: only larger distances degrade the
decision, and the leave-one-out values of the enrollment, each image against
a bank of N - 1, are a little larger than those of a new normal image.

Usage:
    uv run python -m tcc.monitoring configs/monitoring.yaml
"""

import argparse
import itertools
import math
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import ks_2samp

from tcc.features import select_device
from tcc.onboarding import use_registry
from tcc.reproduce import REPO_ROOT, git
from tcc.scoring import image_score, pairwise_patch_distances
from tcc.serving import download, drift_signals, foreground

DECISIONS = ["ok", "review", "defect", "invalid"]
SIGNALS = ["score", "median_distance", "embedding"]


def reference(report: dict, features: torch.Tensor,
              device: torch.device) -> pd.DataFrame:
    """
    The signals of the enrollment images, computed as the service does for
    a new image, each image against the bank of the others (leave-one-out,
    its own rotations leave with it): score (the calibration score of the
    report), median distance and embedding. Raises ValueError if the mask
    finds no product in an enrolled image, whose signals would be undefined
    (the service calls such an image invalid).
    """
    settings = report["settings"]
    queries = features[:, 0]  # the first view is the image, unrotated
    n = len(queries)
    distances = pairwise_patch_distances(queries, features, device)
    distances[torch.arange(n), torch.arange(n)] = math.inf
    rows = []
    for i, (query, patch_distances) in enumerate(
            zip(queries, distances.min(dim=1).values)):
        patches = foreground(query, settings["grid"], settings["masking"])
        if not patches.any():
            raise ValueError(
                f"{report['product']}: the background mask finds no product "
                f"in the enrolled image {report['images'][i]['image']}; "
                f"enroll the product again")
        patch_distances[~patches] = 0
        signals = drift_signals(query, patch_distances, patches)
        rows.append({"score": image_score(patch_distances),
                     "median_distance": signals["median_distance"],
                     "embedding": signals["embedding"].numpy()})
    return pd.DataFrame(rows)


def larger(window: np.ndarray, reference: np.ndarray) -> float:
    """
    p-value of the one-sided two-sample Kolmogorov-Smirnov test against
    window values smaller or equal to the reference: small when they are
    larger.
    """
    # "less": the distribution function of the window lies below
    return float(ks_2samp(window, reference, alternative="less").pvalue)


def mmd_test(x: np.ndarray, y: np.ndarray, permutations: int,
             rng: np.random.Generator, exact_splits: int) -> float:
    """
    p-value of the permutation test of the maximum mean discrepancy between
    two samples of vectors (rows), with a Gaussian kernel whose width is
    the median distance of the pooled sample.

    Exact when the pooled sample splits into the two sizes in at most
    exact_splits ways (3003 for 5 against 10): the share of all splits with
    a discrepancy at least the observed one, which is among them. Otherwise
    from random permutations, counting the observed split among them, so
    never 0. All vectors equal: 1, nothing changed.
    """
    pooled = np.vstack([x, y])
    squared = ((pooled[:, None] - pooled[None]) ** 2).sum(axis=-1)
    if not (squared > 0).any():
        return 1.0
    kernel = np.exp(-squared / (2 * np.median(squared[squared > 0])))
    n, total = len(x), len(pooled)

    def mmd(first):
        # first: the rows that play the window; the others, the reference
        second = np.setdiff1d(np.arange(total), first)
        return (kernel[np.ix_(first, first)].mean()
                + kernel[np.ix_(second, second)].mean()
                - 2 * kernel[np.ix_(first, second)].mean())

    observed = mmd(np.arange(n))
    if math.comb(total, n) <= exact_splits:
        null = [mmd(np.array(split))
                for split in itertools.combinations(range(total), n)]
        return sum(value >= observed for value in null) / len(null)
    null = [mmd(rng.permutation(total)[:n]) for _ in range(permutations)]
    return (1 + sum(value >= observed for value in null)) / (1 + permutations)


def monitor(log: pd.DataFrame, references: dict, config: dict,
            by: tuple[str, ...] = ("product", "version")) -> pd.DataFrame:
    """
    One row per window of config["window"] consecutive inspections of each
    group (by), the last incomplete window left out: decision rates, median
    score, and the p-value and alarm of each signal against the reference
    of the version (references, keyed by (product, version)). Invalid
    images count in the rates but have no signals. The permutations of each
    window have a seed of their own, from the product, the version and the
    window number only: a window keeps its p-value whatever else the log
    holds, and grouping by more columns (tcc.drift) gives the same p-values
    as the service's monitor on the same inspections.
    """
    size, alpha = config["window"], config["alpha"]
    rows = []
    for key, inspections in log.groupby(list(by), sort=False):
        group = dict(zip(by, key))
        product, version = group["product"], group["version"]
        enrolled = references[(product, version)]
        version_seed = zlib.crc32(f"{product}/{version}".encode())
        for start in range(0, len(inspections) - size + 1, size):
            window = inspections.iloc[start:start + size]
            rng = np.random.default_rng([config["seed"], version_seed,
                                         start // size])
            valid = window[window["decision"] != "invalid"]
            rates = window["decision"].value_counts(normalize=True)
            p = dict.fromkeys(SIGNALS, math.nan)  # no image to test
            if len(valid):
                p = {
                    "score": larger(valid["score"], enrolled["score"]),
                    "median_distance": larger(valid["median_distance"],
                                              enrolled["median_distance"]),
                    "embedding": mmd_test(np.stack(valid["embedding"]),
                                          np.stack(enrolled["embedding"]),
                                          config["permutations"], rng,
                                          config["exact_splits"]),
                }
            rows.append({
                **group, "window": start // size, "n": len(window),
                "n_valid": len(valid),
                **{f"{d}_rate": rates.get(d, 0.0) for d in DECISIONS},
                "median_score": valid["score"].median(),
                **{f"p_{s}": p[s] for s in SIGNALS},
                **{f"alarm_{s}": p[s] < alpha for s in SIGNALS},
            })
    return pd.DataFrame(rows)


def read_log(path: Path) -> pd.DataFrame:
    """
    The inspections of the log, in order, the embeddings as arrays.
    """
    log = pd.read_json(path, lines=True)
    log["embedding"] = [None if e is None else np.asarray(e, np.float32)
                        for e in log["embedding"]]
    return log


def references_of(log: pd.DataFrame, device: torch.device) -> dict:
    """
    The reference of every product version in the log, from the registry.
    """
    return {
        (product, version): reference(
            *download(product, version), device)
        for product, version in log[["product", "version"]]
        .drop_duplicates().itertuples(index=False)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    serving = yaml.safe_load((REPO_ROOT / config["serving_config"])
                             .read_text())

    use_registry(serving)
    log = read_log(REPO_ROOT / serving["log"])
    windows = monitor(log, references_of(log, select_device()), config)

    run_dir = REPO_ROOT / config["output_dir"]
    run_dir /= datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    windows.to_csv(run_dir / "windows.csv", index=False)
    meta = {"config": config, "log": serving["log"], "n_inspections": len(log),
            "created": datetime.now().isoformat(timespec="seconds"),
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain"))}
    (run_dir / "run.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(windows.round(3).to_string(index=False))
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
