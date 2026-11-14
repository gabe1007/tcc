"""Reproduce the AnomalyDINO few-shot image AUROC on MVTec AD.

Follows the official evaluation: the references of seed s are the s-th block
of `shot` images of train/good in sorted order, and the AUROC is computed on
the whole test split of each category.

Usage:
    uv run python -m tcc.reproduce configs/reproduce_anomalydino.yaml
    uv run python -m tcc.reproduce configs/... --categories bottle
"""

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score

from tcc.data import MVTEC_AD_ROOT, index_mvtec_ad
from tcc.features import (
    DINOV2_REPO,
    ROTATION_ANGLES,
    background_mask,
    extract_features,
    load_image,
    load_model,
    rotate,
    select_device,
)
from tcc.scoring import (
    build_memory_bank,
    image_score,
    nearest_neighbor_distances,
)

REPO_ROOT = MVTEC_AD_ROOT.parents[1]


def applies_to(setting, category: str) -> bool:
    """A config entry is either "all" or a list of categories."""
    return setting == "all" or category in setting


def reference_features(model, paths, rotation: bool, resolution: int):
    """
    Features of each reference image and its rotations, keyed by path.
    """
    features = {}
    for path in paths:
        image = load_image(path)
        views = [image]
        if rotation:
            views = [rotate(image, angle) for angle in ROTATION_ANGLES]
        features[path], _ = extract_features(model, views, resolution)
    return features


def score_category(model, category: str, index: pd.DataFrame, config: dict):
    """
    Score of each test image for every shot and seed of one category.

    Test and reference features are extracted once and reused across shots
    and seeds. Returns one record per (shot, seed, test image).
    """
    device = next(model.parameters()).device
    resolution = config["resolution"]
    rows = index[index["category"] == category]
    train = sorted(rows.loc[rows["split"] == "train", "path"])
    test = rows[rows["split"] == "test"].reset_index(drop=True)

    start = time.time()
    test_images = [load_image(p) for p in test["path"]]
    test_features, grid = extract_features(model, test_images, resolution)
    masks = None
    if applies_to(config["masking"], category):
        masks = [background_mask(f.numpy(), grid) for f in test_features]

    n_needed = max(config["shots"]) * len(config["seeds"])
    rotation = applies_to(config["rotation"], category)
    ref_features = reference_features(
        model, train[:n_needed], rotation, resolution
    )
    extraction_time = time.time() - start

    records = []
    for shot in config["shots"]:
        for seed in config["seeds"]:
            refs = train[seed * shot:(seed + 1) * shot]
            bank = torch.cat([ref_features[p] for p in refs])
            bank = build_memory_bank(bank).to(device)
            for i, row in test.iterrows():
                queries = test_features[i].to(device)
                distances = nearest_neighbor_distances(queries, bank)
                if masks is not None:
                    background = torch.from_numpy(~masks[i]).to(device)
                    distances[background] = 0  # as in the official code
                records.append(
                    {
                        "category": category,
                        "shot": shot,
                        "seed": seed,
                        "image": str(row["path"].relative_to(MVTEC_AD_ROOT)),
                        "defect": row["defect"],
                        "label": int(row["defect"] != "good"),
                        "score": image_score(distances),
                    }
                )
    scoring_time = time.time() - start - extraction_time
    print(
        f"{category}: features {extraction_time:.0f} s, "
        f"scoring {scoring_time:.0f} s",
        flush=True,
    )
    return records


def git(*args: str) -> str:
    """
    Output of a git command run at the repository root.
    """
    result = subprocess.run(
        ["git", *args], capture_output=True, text=True, cwd=REPO_ROOT
    )
    return result.stdout.strip()


def main():
    """
    Run the configured categories and save scores, AUROC and metadata.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--categories", nargs="+")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    if args.categories:
        config["categories"] = args.categories

    run_dir = REPO_ROOT / config["output_dir"]
    run_dir /= datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))

    device = select_device()
    model = load_model(config["model"], device)
    index = index_mvtec_ad()

    start = time.time()
    records = []
    for category in config["categories"]:
        records += score_category(model, category, index, config)
    scores = pd.DataFrame(records)
    scores.to_csv(run_dir / "scores.csv", index=False)

    auroc = scores.groupby(["category", "shot", "seed"]).apply(
        lambda g: 100 * roc_auc_score(g["label"], g["score"]),
        include_groups=False,
    )
    auroc = auroc.rename("auroc").reset_index()
    auroc.to_csv(run_dir / "auroc.csv", index=False)

    metadata = {
        "git_commit": git("rev-parse", "HEAD"),
        # Uncommitted changes mean the commit above is not the code that ran
        "git_dirty": bool(git("status", "--porcelain")),
        "dinov2_repo": DINOV2_REPO,
        "torch": torch.__version__,
        "device": str(device),
        "minutes": round((time.time() - start) / 60, 1),
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    # Paper protocol: mean over categories per seed, then mean ± std over seeds
    per_seed = auroc.groupby(["shot", "seed"])["auroc"].mean()
    summary = per_seed.groupby("shot").agg(["mean", "std"]).round(1)
    per_category = auroc.pivot_table(
        index="category", columns="shot", values="auroc", aggfunc="mean"
    ).round(1)
    print(f"\nPer category (mean over seeds):\n{per_category}")
    print(f"\nMean over categories:\n{summary}")
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
