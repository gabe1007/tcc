"""Per-reference distance tables of the few-shot experiments (D007, D009).

For one category, every query image (all of train/good, then every other
split: test for MVTec AD; validation, test_public and, on request, the
unlabeled private splits for MVTec AD 2) is compared with every reference
image (all of train/good, with its rotations): distances[q, r, p] is the
cosine distance of patch p of query q to its nearest patch in reference r.
The bank of any random draw, and the leave-one-out bank of each calibration
image, is then a min over columns (tcc.scoring.subset_distances), with no
new search.

Usage:
    uv run python -m tcc.distances configs/fewshot_calibration.yaml
    uv run python -m tcc.distances configs/... --categories bottle
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from tcc.data import index_mvtec_ad, index_mvtec_ad_2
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
from tcc.reproduce import REPO_ROOT, applies_to, git
from tcc.scoring import pairwise_patch_distances


def reference_views(model, paths, rotation: bool, resolution: int):
    """
    Features (n_views, n_patches, dim) of each reference image in turn:
    its 8 rotations, or the image alone. A generator, so that only one
    reference is in memory. Prints the progress every 25 references.
    """
    start = time.time()
    for i, path in enumerate(paths, 1):
        image = load_image(path)
        views = [image]
        if rotation:
            views = [rotate(image, angle) for angle in ROTATION_ANGLES]
        yield extract_features(model, views, resolution)[0]
        if i % 25 == 0 or i == len(paths):
            elapsed = time.time() - start
            print(f"  {i}/{len(paths)} references, {elapsed:.0f} s", flush=True)


def features_in_blocks(model, paths, resolution: int, block_size: int = 32):
    """
    Features of many images, loading and extracting block_size images at a
    time: only one block of decoded images is in memory, not all of them.
    """
    blocks, grids = [], set()
    for start in range(0, len(paths), block_size):
        images = [load_image(p) for p in paths[start:start + block_size]]
        features, grid = extract_features(model, images, resolution)
        blocks.append(features)
        grids.add(grid)
    assert len(grids) == 1, f"images with different grids: {grids}"
    return torch.cat(blocks), grids.pop()


def image_name(path: Path, category: str) -> str:
    """
    Path of the image from its category folder on, e.g.
    "vial/test_public/good/000_regular.png" or "bottle/test/good/000.png".
    """
    parts = path.parts
    start = len(parts) - 1 - parts[::-1].index(category)
    return "/".join(parts[start:])


def distance_table(model, category: str, index: pd.DataFrame, config: dict):
    """
    Distance table of one category, with what is needed to read it.

    Queries are train/good in sorted order followed by every other split,
    sorted by split and path. References are train/good in the same order,
    so query i < n_references is reference i, and its leave-one-out bank
    leaves column i out. The other images, normal, defective or unlabeled,
    are only queries: they never enter a bank. The background mask, when the
    category uses it, is computed for every query, as it would be for every
    incoming image in production. Lighting and object number are kept when
    the index has them (MVTec AD 2).
    """
    device = next(model.parameters()).device
    resolution = config["resolution"]
    rows = index[index["category"] == category]
    train = rows[rows["split"] == "train"].sort_values("path")
    others = rows[rows["split"] != "train"].sort_values(["split", "path"])
    assert (train["defect"] == "good").all(), "train must hold normals only"
    queries = pd.concat([train, others], ignore_index=True)

    query_features, grid = features_in_blocks(
        model, list(queries["path"]), resolution
    )
    masks = None
    if applies_to(config["masking"], category):
        masks = torch.from_numpy(np.stack([
            background_mask(f.numpy(), grid) for f in query_features
        ]))

    references = reference_views(
        model,
        list(train["path"]),
        applies_to(config["rotation"], category),
        resolution,
    )
    distances = pairwise_patch_distances(query_features, references, device)
    table = {
        "distances": distances,  # (n_queries, n_references, n_patches)
        "masks": masks,  # (n_queries, n_patches) bool, or None
        "grid": grid,
        "images": [image_name(p, category) for p in queries["path"]],
        "splits": list(queries["split"]),
        "defects": list(queries["defect"]),
        "n_references": len(train),
    }
    if "lighting" in queries:
        table["lightings"] = list(queries["lighting"])
        table["objects"] = [int(n) for n in queries["object"]]
    return table


def main():
    """
    Compute and save the distance table of each configured category.
    Categories whose table is already saved are skipped, so an interrupted
    run resumes where it stopped.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--categories", nargs="+")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    if args.categories:
        config["categories"] = args.categories
    output_dir = REPO_ROOT / config["distances_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    dirty = bool(git("status", "--porcelain"))
    if dirty:
        print("warning: uncommitted changes, git_commit will not match the code")

    device = select_device()
    model = load_model(config["model"], device)
    # MVTec AD by default; MVTec AD 2 with its optional unlabeled splits
    if config.get("dataset", "mvtec_ad") == "mvtec_ad_2":
        index = index_mvtec_ad_2(
            include_private=config.get("include_private", False)
        )
    else:
        index = index_mvtec_ad()

    for category in config["categories"]:
        path = output_dir / f"{category}.pt"
        if path.exists():
            print(f"{category}: {path} exists, skipped")
            continue
        print(f"{category}: computing", flush=True)
        start = time.time()
        table = distance_table(model, category, index, config)
        table["metadata"] = {
            "category": category,
            "model": config["model"],
            "resolution": config["resolution"],
            "rotation": applies_to(config["rotation"], category),
            "masking": applies_to(config["masking"], category),
            "dataset": config.get("dataset", "mvtec_ad"),
            "include_private": config.get("include_private", False),
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": dirty,
            "dinov2_repo": DINOV2_REPO,
            # str(): TorchVersion is refused by torch.load(weights_only=True)
            "torch": str(torch.__version__),
            "device": str(device),
            "minutes": round((time.time() - start) / 60, 1),
        }
        # Write then rename, so that an interrupted save never leaves a
        # partial file that the next run would take as done
        partial = path.with_suffix(".partial")
        torch.save(table, partial)
        partial.rename(path)
        size = path.stat().st_size / 2**30
        print(f"{category}: saved {path} ({size:.1f} GB) "
              f"in {table['metadata']['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
