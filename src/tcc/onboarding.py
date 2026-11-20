"""Product onboarding from N normal images (Stage 4, D018).

A new product is enrolled with no defective image:
1. Validation: an image that cannot be read, has another size than the
   others or a smaller edge under the model resolution, repeats an image
   already accepted, or is much blurrier than the others is rejected, with
   the reason.
2. Memory bank: the patch features of the accepted images, and of their
   rotations for a product that rotates in the image plane.
3. Calibration: the leave-one-out score of each image, computed as in the
   experiments (tcc.calibration), and two thresholds: below the low one an
   image is OK, above the high one it is defective, in between it goes to
   human review.
4. Minimum criterion: warnings, kept with the version, when the false alarm
   rate guaranteed by N images, 1 / (N + 1), is above the target, or when
   the background mask does not look like it found the product.
5. Registry: one MLflow run with the bank, the report and the config, and a
   new version of the product in the MLflow model registry, with the alias
   "production".

Rotation and masking are declared by the operator (D013, D015): rotated
references only for a product that rotates in the image plane, and the mask
only for an object on a background, not for textures or close-ups.

Usage:
    uv run python -m tcc.onboarding configs/onboarding.yaml <folder> \\
        --product bottle --rotation
    uv run python -m tcc.onboarding configs/onboarding.yaml \\
        data/mvtec_ad/screw/train/good --product screw --rotation \\
        --masking --sample 5 --seed 0
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import mlflow
import numpy as np
import torch
import yaml

from tcc.calibration import draw_scores, max_rule
from tcc.features import (
    DINOV2_REPO,
    ROTATION_ANGLES,
    background_mask,
    extract_features,
    load_model,
    rotate,
    select_device,
)
from tcc.reproduce import REPO_ROOT, git
from tcc.scoring import pairwise_patch_distances

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
# Leave-one-out needs a second image to score the first (D010)
MIN_IMAGES = 2
THUMBNAIL_SIZE = 64
# Condition of the 1 / (N + 1) bound (D010), shown with it to the operator
GUARANTEE_CONDITION = (
    "average over enrollments, not a bound for this one; it holds only while "
    "the normal images of the line are exchangeable with the accepted ones "
    "(same camera, lighting, focus and product variation): images the "
    "validation would reject, such as blurred ones, or a change of lighting "
    "break it"
)


def select_images(
    folder: Path, sample: int | None = None, seed: int = 0
) -> list[Path]:
    """
    Image files of the folder in sorted order, or the first `sample` of a
    random permutation of them: on train/good, the same draw as seed `seed`
    of the experiments (tcc.fewshot), in the same order.
    """
    paths = sorted(
        p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    if sample is not None:
        permutation = np.random.default_rng(seed).permutation(len(paths))
        paths = [paths[i] for i in permutation[:sample]]
    return paths


def sharpness(image: np.ndarray) -> float:
    """
    Variance of the Laplacian of the grayscale image: it drops with blur.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def thumbnail(image: np.ndarray) -> np.ndarray:
    """
    64 x 64 grayscale copy, to compare images for near duplicates.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    size = (THUMBNAIL_SIZE, THUMBNAIL_SIZE)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(
        np.float32
    )


def validate_images(
    paths: list[Path], config: dict
) -> tuple[list[np.ndarray], list[dict], list[dict], dict]:
    """
    Split the images into accepted and rejected, keeping the order of paths.

    Checks, in order: the file is readable; its size is the most common one
    among the readable images (the bank needs one patch grid); its smaller
    edge is at least the model resolution; its sharpness is at least
    config["blur_ratio"] times the median of the images left; it is not a
    near duplicate of a sharper image (mean absolute difference of the
    thumbnails under config["duplicate_difference"] gray levels; a byte
    copy gives 0, and a blurred copy of a photo is close too).

    Blur goes before duplicates, and duplicates are resolved from the
    sharpest image down, so the result does not depend on the order of the
    files: of a group of near duplicates, the sharpest stays (D018, review).
    The blur check is relative: it cannot catch a set that is blurred as a
    whole.

    Returns (images RGB, accepted records with name, SHA-256 and sharpness,
    rejected records with name and reason, both in the order of paths, and
    the cuts applied: the sharpness median and the blur cutoff). The median
    includes near duplicates rejected later, so the cutoff cannot be
    rebuilt from the accepted images: it is returned for the report, and
    serving applies the same cutoff to the line (D019).
    """
    readable, rejected = [], []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            rejected.append({"image": path.name, "reason": "unreadable"})
        else:
            readable.append((path, cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
    if not readable:
        return [], [], rejected, {"sharpness_median": None,
                                  "blur_cutoff": None}

    size = Counter(image.shape[:2] for _, image in readable).most_common(1)
    size = size[0][0]
    sized = []
    for path, image in readable:
        if image.shape[:2] != size:
            reason = (f"size {image.shape[1]}x{image.shape[0]} differs from "
                      f"{size[1]}x{size[0]}")
        elif min(size) < config["resolution"]:
            reason = (f"smaller edge {min(size)} px under the resolution "
                      f"{config['resolution']}")
        else:
            sized.append((path, image))
            continue
        rejected.append({"image": path.name, "reason": reason})

    values = [sharpness(image) for _, image in sized]
    median = float(np.median(values)) if values else 0.0
    cutoff = config["blur_ratio"] * median
    sharp = []  # (path, image, sharpness)
    for (path, image), value in zip(sized, values):
        if value < cutoff:
            rejected.append({
                "image": path.name,
                "reason": (f"blurred: sharpness {value:.1f} under "
                           f"{config['blur_ratio']} x the median {median:.1f}"),
            })
        else:
            sharp.append((path, image, value))

    kept = []  # (path, thumbnail), sharpest first
    # sorted() is stable: byte copies (same sharpness) keep the file order
    for path, image, _ in sorted(sharp, key=lambda item: -item[2]):
        thumb = thumbnail(image)
        for other, other_thumb in kept:
            difference = float(np.abs(thumb - other_thumb).mean())
            if difference < config["duplicate_difference"]:
                rejected.append({
                    "image": path.name,
                    "reason": (f"duplicate of {other.name} "
                               f"(difference {difference:.2f})"),
                })
                break
        else:
            kept.append((path, thumb))

    kept_paths = {path for path, _ in kept}
    images, accepted = [], []
    for path, image, value in sharp:
        if path not in kept_paths:
            continue
        images.append(image)
        accepted.append({
            "image": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "sharpness": round(value, 2),
        })
    order = {path.name: i for i, path in enumerate(paths)}
    rejected.sort(key=lambda record: order[record["image"]])
    cuts = {"sharpness_median": median, "blur_cutoff": cutoff}
    return images, accepted, rejected, cuts


def build_product(
    model: torch.nn.Module,
    images: list[np.ndarray],
    rotation: bool,
    masking: bool,
    resolution: int,
):
    """
    Memory bank and leave-one-out calibration scores of the images.

    Same computation as the experiments (tcc.distances, tcc.calibration):
    the distance of each image to each image alone (D007), then the score
    of image i with the bank of all the others and their rotations. The
    background mask, when on, is computed on each image itself.

    Returns (bank (N, n_views, n_patches, dim), masks (N, n_patches) bool or
    None, patch grid, calibration scores (N,)).
    """
    device = next(model.parameters()).device
    queries, grid = extract_features(model, images, resolution)
    masks = None
    if masking:
        masks = torch.from_numpy(np.stack([
            background_mask(f.numpy(), grid) for f in queries
        ]))
    bank = []
    for image in images:
        views = [image]
        if rotation:
            views = [rotate(image, angle) for angle in ROTATION_ANGLES]
        bank.append(extract_features(model, views, resolution)[0])
    bank = torch.stack(bank)
    distances = pairwise_patch_distances(queries, bank, device)
    calibration, _ = draw_scores(distances, masks, list(range(len(images))))
    return bank, masks, grid, calibration


def review_thresholds(calibration: np.ndarray) -> tuple[float, float]:
    """
    Low and high thresholds of the decision (D018).

    Low: the largest leave-one-out score (max rule, D010), whose false
    alarm rate is at most 1 / (N + 1) on average over enrollments. High:
    the low one plus the range of the calibration scores. The high one is a
    heuristic: normal images alone cannot say how far above them a defect
    lies.
    """
    low = max_rule(calibration)
    return low, low + (low - float(np.min(calibration)))


def criteria_warnings(
    n_images: int, masks: torch.Tensor | None, config: dict
) -> list[str]:
    """
    Minimum criterion of the enrollment, as warnings (D018): the false
    alarm rate guaranteed by N images, 1 / (N + 1), above
    config["target_far"]; images whose mask foreground fraction is outside
    config["foreground_range"], a sign that the mask missed the product.
    """
    warnings = []
    guaranteed = 1 / (n_images + 1)
    target = config["target_far"]
    if guaranteed > target:
        needed = math.ceil(1 / target - 1)
        warnings.append(
            f"guaranteed false alarm rate {guaranteed:.1%} above the target "
            f"{target:.1%}: enroll at least {needed} images"
        )
    if masks is not None:
        low, high = config["foreground_range"]
        fractions = masks.float().mean(dim=1)
        outside = int(((fractions < low) | (fractions > high)).sum())
        if outside:
            warnings.append(
                f"mask foreground outside {low:.0%}-{high:.0%} in {outside} "
                f"of {n_images} images: check the masking choice"
            )
    return warnings


def onboard(
    model: torch.nn.Module,
    paths: list[Path],
    product: str,
    rotation: bool,
    masking: bool,
    config: dict,
) -> tuple[dict, torch.Tensor, tuple[int, int]]:
    """
    Validate, build and calibrate one product. Returns the report (images,
    rejections, validation cuts, thresholds, guarantee, warnings,
    settings), the bank and the patch grid. Raises ValueError with fewer
    than two accepted images.
    """
    images, accepted, rejected, cuts = validate_images(paths, config)
    if len(images) < MIN_IMAGES:
        raise ValueError(
            f"{len(images)} image(s) accepted, at least {MIN_IMAGES} needed "
            f"for leave-one-out; rejected: {rejected}"
        )
    bank, masks, grid, calibration = build_product(
        model, images, rotation, masking, config["resolution"]
    )
    for i, record in enumerate(accepted):
        record["calibration_score"] = float(calibration[i])
        if masks is not None:
            record["foreground"] = round(float(masks[i].float().mean()), 4)
    low, high = review_thresholds(calibration)
    report = {
        "product": product,
        "n_images": len(images),
        "images": accepted,
        "rejected": rejected,
        # The cuts applied, for serving to repeat them on the line
        "validation": {**cuts, "blur_ratio": config["blur_ratio"],
                       "duplicate_difference": config["duplicate_difference"]},
        "thresholds": {"low": low, "high": high},
        "guaranteed_far": 1 / (len(images) + 1),
        "guarantee_condition": GUARANTEE_CONDITION,
        "warnings": criteria_warnings(len(images), masks, config),
        "settings": {
            "model": config["model"],
            "resolution": config["resolution"],
            "rotation": rotation,
            "masking": masking,
            "grid": list(grid),
            "dinov2_repo": DINOV2_REPO,
        },
    }
    return report, bank, grid


def use_registry(config: dict) -> Path:
    """
    Point MLflow to the tracking store under config["mlflow_dir"], shared
    by the experiments, the enrollments and serving. Returns the folder.
    """
    mlflow_dir = REPO_ROOT / config["mlflow_dir"]
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_dir / 'mlflow.db'}")
    return mlflow_dir


def register(run_dir: Path, report: dict, config: dict) -> int:
    """
    Log the enrollment as one MLflow run (settings as parameters,
    thresholds and counts as metrics, run_dir as artifacts) and register it
    as a new version of the product, with the alias "production". Tracking
    store and artifacts under config["mlflow_dir"], shared with the
    experiments. Returns the version number.
    """
    mlflow_dir = use_registry(config)
    name = config["mlflow_experiment"]
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(
            name, artifact_location=(mlflow_dir / "artifacts").as_uri()
        )
    mlflow.set_experiment(name)

    product = report["product"]
    with mlflow.start_run(run_name=f"{product}-{run_dir.name}") as run:
        mlflow.log_params({"product": product, **report["settings"],
                           "git_commit": report["git_commit"],
                           "git_dirty": report["git_dirty"]})
        mlflow.log_metrics({
            "threshold_low": report["thresholds"]["low"],
            "threshold_high": report["thresholds"]["high"],
            "guaranteed_far": report["guaranteed_far"],
            "n_images": report["n_images"],
            "n_rejected": len(report["rejected"]),
            "n_warnings": len(report["warnings"]),
        })
        mlflow.log_artifacts(str(run_dir), "product")

    client = mlflow.MlflowClient()
    try:
        client.get_registered_model(product)
    except mlflow.exceptions.MlflowException:
        client.create_registered_model(product)
    version = client.create_model_version(
        product, f"{run.info.artifact_uri}/product", run.info.run_id,
        tags={"n_images": str(report["n_images"]),
              "n_warnings": str(len(report["warnings"]))},
    )
    client.set_registered_model_alias(product, "production", version.version)
    return int(version.version)


def main():
    """
    Enroll one product from a folder of normal images, save the bank and
    the report under config["output_dir"]/<product>/<date-time>/ and
    register them in MLflow.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("folder", type=Path, help="normal images")
    parser.add_argument("--product", required=True)
    parser.add_argument("--rotation", action="store_true",
                        help="the product rotates in the image plane")
    parser.add_argument("--masking", action="store_true",
                        help="object on a background: PCA background mask")
    parser.add_argument("--sample", type=int,
                        help="enroll a random sample of the folder")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text())
    paths = select_images(args.folder, args.sample, args.seed)
    model = load_model(config["model"], select_device())
    report, bank, grid = onboard(
        model, paths, args.product, args.rotation, args.masking, config
    )
    report["source"] = {"folder": str(args.folder), "sample": args.sample,
                        "seed": args.seed}
    report["created"] = datetime.now().isoformat(timespec="seconds")
    report["git_commit"] = git("rev-parse", "HEAD")
    # Uncommitted changes mean the commit above is not the code that ran
    report["git_dirty"] = bool(git("status", "--porcelain"))

    run_dir = REPO_ROOT / config["output_dir"] / args.product
    run_dir /= datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    torch.save({"features": bank, "grid": grid}, run_dir / "bank.pt")
    (run_dir / "report.json").write_text(json.dumps(report, indent=2))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))
    version = register(run_dir, report, config)

    low, high = report["thresholds"].values()
    print(f"{args.product} v{version}: {report['n_images']} images, "
          f"{len(report['rejected'])} rejected")
    for item in report["rejected"]:
        print(f"  rejected {item['image']}: {item['reason']}")
    print(f"  thresholds: OK <= {low:.4f} < review <= {high:.4f} < defect")
    print(f"  guaranteed false alarm rate: {report['guaranteed_far']:.1%} "
          f"({report['guarantee_condition']})")
    for warning in report["warnings"]:
        print(f"  warning: {warning}")
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
