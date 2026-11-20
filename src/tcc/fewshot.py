"""Few-shot threshold calibration experiment on the distance tables (D011).

For each category, seed and N: draw N normal training images (the first N
of a random permutation, so draws are nested in N), calibrate a threshold
on their leave-one-out scores with each rule, and measure at that threshold
the false alarm rate on normal images never drawn (rest of train/good and
test/good) and the miss rate on the defective test images. Defective
images are only used to measure: thresholds never see them.

With MVTec AD 2 tables (lighting experiment, D016), the same is measured
under the training lighting, and every other image (other lightings,
unlabeled private splits) is scored for the analysis in the notebooks.
The background mask of the table can be turned off (use_masks: false or
--no-masks): it is applied after the search, so the same table serves both.

Results go to outputs/fewshot/<date-time>/ (CSVs, config, metadata) and to
one MLflow run (summary metrics, with that folder as artifacts).

Usage:
    uv run python -m tcc.fewshot configs/fewshot_calibration.yaml
    uv run python -m tcc.fewshot configs/... --categories bottle
    uv run python -m tcc.fewshot configs/lighting_vial.yaml --no-masks
"""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

from tcc.calibration import (
    alarm_rate,
    conformal_rule,
    draw_scores,
    max_rule,
    mean_std_rule,
)
from tcc.reproduce import REPO_ROOT, applies_to, git


def thresholds(calibration: np.ndarray, config: dict) -> dict:
    """
    Threshold of each rule from the calibration scores. Empty for N = 1,
    which has no calibration score (D010). None where the conformal level
    cannot be guaranteed with N scores.
    """
    if len(calibration) == 0:
        return {}
    return {
        "max": max_rule(calibration),
        "mean_std": mean_std_rule(calibration, config["n_std"]),
        "conformal": conformal_rule(calibration, config["alpha"]),
    }


def query_groups(table: dict) -> np.ndarray:
    """
    Role of each query image when it is not drawn:
    - train_heldout: normal training image.
    - validation_good: normal validation image (MVTec AD 2).
    - test_good, test_defect: test image under the training lighting (all
      of MVTec AD; the regular lighting of test_public in MVTec AD 2).
    - shifted_good, shifted_defect: test image under another lighting.
    - unlabeled_regular, unlabeled_mixed: private test images without
      labels (test_private, test_private_mixed); they may hold defects.
    """
    splits = np.array(table["splits"])
    defects = np.array(table["defects"])
    lightings = np.array(table.get("lightings", ["regular"] * len(splits)))
    label = np.where(defects == "good", "good", "defect")
    test = np.isin(splits, ["test", "test_public"])
    group = np.full(len(splits), "", dtype=object)
    group[splits == "train"] = "train_heldout"
    group[splits == "validation"] = "validation_good"
    regular = test & (lightings == "regular")
    group[regular] = np.char.add("test_", label[regular])
    group[test & ~regular] = np.char.add("shifted_", label[test & ~regular])
    group[splits == "test_private"] = "unlabeled_regular"
    group[splits == "test_private_mixed"] = "unlabeled_mixed"
    assert (group != "").all(), f"unknown splits: {set(splits[group == ''])}"
    normal_only = np.isin(splits, ["train", "validation"])
    assert (defects[normal_only] == "good").all()
    return group


def run_category(table: dict, config: dict):
    """
    Every draw of one category. Returns three DataFrames:
    - scores: one row per (shot, seed, image), with its group (query_groups,
      or calibration when drawn: leave-one-out score; the others are scored
      with the bank of the draw), and its lighting and object when the
      table has them (MVTec AD 2).
    - metrics: one row per (shot, seed, rule) with N >= 2: threshold, false
      alarm rate on train_heldout, test_good, validation_good (when there
      is one) and all of them, and miss rate on test_defect. Only images
      under the training lighting: the other lightings and the unlabeled
      images are analyzed from the scores. NaN where the rule has no
      threshold.
    - auroc: one row per (shot, seed), on test_good and test_defect, to
      compare with the literature.
    """
    n_references = table["n_references"]
    splits = np.array(table["splits"])
    defects = np.array(table["defects"])
    assert (splits[:n_references] == "train").all()
    assert (splits[n_references:] != "train").all()
    base_group = query_groups(table)
    extra = {key[:-1]: table[key] for key in ("lightings", "objects")
             if key in table}
    category = table["metadata"]["category"]

    scores_frames, metric_rows, auroc_rows = [], [], []
    for seed in range(config["n_seeds"]):
        permutation = np.random.default_rng(seed).permutation(n_references)
        for shot in config["shots"]:
            draw = [int(i) for i in permutation[:shot]]
            calibration, scores = draw_scores(
                table["distances"], table["masks"], draw
            )
            group = base_group.copy()
            group[draw] = "calibration"
            scores = scores.copy()
            scores[draw] = calibration if shot > 1 else math.nan
            scores_frames.append(pd.DataFrame({
                "category": category,
                "shot": shot,
                "seed": seed,
                "image": table["images"],
                "group": group,
                "defect": defects,
                **extra,
                "score": scores,
            }))

            test = np.isin(group, ["test_good", "test_defect"])
            auroc_rows.append({
                "category": category, "shot": shot, "seed": seed,
                "auroc": 100 * roc_auc_score(
                    group[test] == "test_defect", scores[test]
                ),
            })

            normals = {
                "far_train": scores[group == "train_heldout"],
                "far_test": scores[group == "test_good"],
            }
            if (group == "validation_good").any():
                normals["far_validation"] = scores[group == "validation_good"]
            normals["far"] = np.concatenate(list(normals.values()))
            for rule, threshold in thresholds(calibration, config).items():
                row = {"category": category, "shot": shot, "seed": seed,
                       "rule": rule, "threshold": math.nan}
                row.update({name: math.nan for name in normals})
                row["miss"] = math.nan
                if threshold is not None:
                    row["threshold"] = threshold
                    for name, values in normals.items():
                        row[name] = alarm_rate(values, threshold)
                    row["miss"] = 1 - alarm_rate(
                        scores[group == "test_defect"], threshold
                    )
                metric_rows.append(row)

    return (
        pd.concat(scores_frames, ignore_index=True),
        pd.DataFrame(metric_rows),
        pd.DataFrame(auroc_rows),
    )


def check_table(table: dict, config: dict, category: str):
    """
    Refuse a table computed with another detector setting than the config.
    """
    metadata = table["metadata"]
    assert metadata["category"] == category
    for key in ("model", "resolution"):
        assert metadata[key] == config[key], f"{category}: {key} differs"
    for key in ("rotation", "masking"):
        expected = applies_to(config[key], category)
        assert metadata[key] == expected, f"{category}: {key} differs"
    # Tables of MVTec AD were saved before this key existed: no private sets
    private = metadata.get("include_private", False)
    assert private == config.get("include_private", False), (
        f"{category}: include_private differs")


def summary_metrics(metrics: pd.DataFrame, auroc: pd.DataFrame) -> dict:
    """
    Mean and std over seeds of the false alarm and miss rates of each
    (category, rule, N), and the mean AUROC of each (category, N), named
    like "screw/max/N5/far_mean". Rules without a threshold are left out.
    """
    summary = metrics.groupby(["category", "rule", "shot"])[
        ["far", "miss"]
    ].agg(["mean", "std"])
    values = {}
    for (category, rule, shot), row in summary.iterrows():
        for (metric, stat), value in row.items():
            if not math.isnan(value):
                key = f"{category}/{rule}/N{shot}/{metric}_{stat}"
                values[key] = float(value)
    mean_auroc = auroc.groupby(["category", "shot"])["auroc"].mean()
    for (category, shot), value in mean_auroc.items():
        values[f"{category}/auroc/N{shot}"] = float(value)
    return values


def log_to_mlflow(run_dir: Path, config: dict, metrics: dict, metadata: dict):
    """
    One MLflow run per execution: the config and the code version as
    parameters, the summary metrics, and the run folder as artifacts.
    Tracking store (SQLite) and artifacts under config["mlflow_dir"].
    """
    mlflow_dir = REPO_ROOT / config["mlflow_dir"]
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_dir / 'mlflow.db'}")
    name = config["mlflow_experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(
            name, artifact_location=(mlflow_dir / "artifacts").as_uri()
        )
    mlflow.set_experiment(name)

    keys = ("model", "resolution", "categories", "shots", "n_seeds",
            "n_std", "alpha", "distances_dir", "use_masks")
    with mlflow.start_run(run_name=run_dir.name):
        mlflow.log_params({key: config[key] for key in keys})
        mlflow.log_params({
            "git_commit": metadata["git_commit"],
            "git_dirty": metadata["git_dirty"],
        })
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(run_dir))


def main():
    """
    Run the configured categories on their saved distance tables and save
    scores, metrics, AUROC, config and metadata.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--no-masks", action="store_true",
                        help="ignore the background masks of the tables")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    if args.categories:
        config["categories"] = args.categories
    if args.no_masks:
        config["use_masks"] = False
    config.setdefault("use_masks", True)

    run_dir = REPO_ROOT / config["output_dir"]
    run_dir /= datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))

    start = time.time()
    results, tables_metadata = [], {}
    for category in config["categories"]:
        path = REPO_ROOT / config["distances_dir"] / f"{category}.pt"
        table = torch.load(path, weights_only=True)
        check_table(table, config, category)
        if not config["use_masks"]:
            table["masks"] = None
        tables_metadata[category] = table["metadata"]
        results.append(run_category(table, config))
        print(f"{category}: done in {time.time() - start:.0f} s", flush=True)

    scores, metrics, auroc = (
        pd.concat(frames, ignore_index=True) for frames in zip(*results)
    )
    scores.to_csv(run_dir / "scores.csv.gz", index=False)
    metrics.to_csv(run_dir / "metrics.csv", index=False)
    auroc.to_csv(run_dir / "auroc.csv", index=False)

    metadata = {
        "git_commit": git("rev-parse", "HEAD"),
        # Uncommitted changes mean the commit above is not the code that ran
        "git_dirty": bool(git("status", "--porcelain")),
        "tables": tables_metadata,
        "minutes": round((time.time() - start) / 60, 1),
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    log_to_mlflow(run_dir, config, summary_metrics(metrics, auroc), metadata)

    summary = metrics.groupby(["category", "rule", "shot"])[
        ["far", "miss"]
    ].agg(["mean", "std"])
    print(f"\nFalse alarm and miss rates (mean, std over seeds):\n"
          f"{(100 * summary).round(1)}")
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
