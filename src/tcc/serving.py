"""Inference service for the enrolled products (Stage 5, D020).

Each request sends one image of a product. The service:
1. Loads the version of the product with the alias "production" from the
   MLflow registry (tcc.onboarding), on demand, keeping a few in memory. A
   new enrollment moved to "production" is used from the next request on.
2. Checks the image as the enrollment did, before running the model:
   smaller edge at least the model resolution, the same patch grid as the
   bank (from the image size), and sharpness at least the blur cutoff of
   the enrollment (D019). An image that fails is "invalid",
   with the reason, and gets no score: it has to be taken again.
3. Scores it as the experiments do (tcc.scoring): the distance of each patch
   to its nearest patch in the bank, the background zeroed when the product
   uses the mask, and the mean of the top 1% distances. An image in which
   the mask finds no product is invalid too.
4. Decides with the two thresholds of the enrollment (D018): OK up to the
   low one, human review up to the high one, defect above it. On request,
   a heat map of the patch distances for the reviewer (render_heatmap).
5. Logs the inspection, one JSON line, with the signals the monitoring
   follows (drift_signals, tcc.monitoring).

One process owns the GPU and serves one image at a time; queue and workers
are out of scope (D020).

Usage (another config with TCC_SERVING_CONFIG=<path>):
    uv run uvicorn tcc.serving:create_app --factory
    curl -F file=@image.png "localhost:8000/products/bottle/inspect?heatmap=true"
"""

import base64
import json
import os
import tempfile
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import cv2
import mlflow
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from tcc.features import (
    DINOV2_REPO,
    background_mask,
    extract_features,
    load_model,
    patch_grid,
    select_device,
)
from tcc.onboarding import sharpness, use_registry
from tcc.reproduce import REPO_ROOT
from tcc.scoring import build_memory_bank, image_score, nearest_neighbor_distances

# Bank rows per block of the search (D021). With 65536, the default of the
# experiments, a 48 x 48 query makes a 600 MB similarity block and the MPS
# pool grows from 1.1 to 2.8 GB; with 16384 it stays at 1.1 GB and the search
# of bottle takes 66 instead of 81 ms. The maximum per block is exact, so the
# scores do not change.
SEARCH_CHUNK = 16384
CONFIG_PATH = Path(os.environ.get(
    "TCC_SERVING_CONFIG", REPO_ROOT / "configs" / "serving.yaml"))
# What a client sees of the enrollment, besides the version
REPORT_FIELDS = ("thresholds", "guaranteed_far", "guarantee_condition",
                 "warnings", "settings", "validation", "n_images", "created",
                 "git_commit")


@dataclass
class Product:
    name: str
    version: int
    report: dict
    bank: torch.Tensor  # (n_patches_total, dim), L2-normalized, on device


class Inspection(BaseModel):
    product: str
    version: int
    decision: Literal["ok", "review", "defect", "invalid"]
    score: float | None
    median_distance: float | None = None
    thresholds: dict[str, float]
    sharpness: float
    reason: str | None = None
    heatmap_png: str | None = None  # base64
    timings_ms: dict[str, float]


def download(name: str, version: int) -> tuple[dict, torch.Tensor]:
    """
    Report and features (N, n_views, n_patches, dim) of one registered
    version, the enrolled images with their rotations.
    """
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(mlflow.artifacts.download_artifacts(
            f"models:/{name}/{version}", dst_path=folder))
        report = json.loads((folder / "report.json").read_text())
        saved = torch.load(folder / "bank.pt", weights_only=True)
    return report, saved["features"]


def load_product(name: str, version: int, model_name: str,
                 device: torch.device) -> Product:
    """
    Report and bank of one registered version, the bank on device. Raises
    ValueError if the product was enrolled with another backbone than the
    service runs (its scores and thresholds would not match), or before the
    blur cutoff was recorded (D019), as when the alias goes back to an old
    version.
    """
    report, features = download(name, version)
    settings = report["settings"]
    if (settings["model"], settings["dinov2_repo"]) != (model_name,
                                                         DINOV2_REPO):
        raise ValueError(
            f"{name} v{version} was enrolled with {settings['model']} from "
            f"{settings['dinov2_repo']}; the service runs {model_name} from "
            f"{DINOV2_REPO}"
        )
    if report.get("validation", {}).get("blur_cutoff") is None:
        raise ValueError(
            f"{name} v{version} has no blur cutoff (enrolled before D019): "
            f"enroll the product again"
        )
    bank = build_memory_bank(features).to(device)
    return Product(name, version, report, bank)


class Products:
    """
    The "production" version of each product, loaded on demand. At most
    max_loaded stay in memory; the least recently used leaves first.
    """

    def __init__(self, config: dict, device: torch.device):
        self.alias = config["alias"]
        self.model_name = config["model"]
        self.max_loaded = config["max_loaded"]
        self.device = device
        self.loaded: OrderedDict[str, Product] = OrderedDict()
        self.client = mlflow.MlflowClient()

    def get(self, name: str) -> Product:
        """
        The product in its current "production" version. Raises KeyError
        if the registry has no such product or alias.
        """
        try:
            version = self.client.get_model_version_by_alias(name, self.alias)
        except mlflow.exceptions.MlflowException as error:
            # Unknown product, and known product without the alias
            if error.error_code not in ("RESOURCE_DOES_NOT_EXIST",
                                        "INVALID_PARAMETER_VALUE"):
                raise
            raise KeyError(f"no {self.alias} version of {name}") from error
        version = int(version.version)
        product = self.loaded.pop(name, None)
        if product is None or product.version != version:
            # Make room before loading, so that memory never holds more
            del product
            while len(self.loaded) >= self.max_loaded:
                self.loaded.popitem(last=False)
            product = load_product(name, version, self.model_name,
                                   self.device)
        self.loaded[name] = product  # most recently used last
        return product


def decide(score: float, low: float, high: float) -> str:
    """
    OK up to the low threshold, review up to the high one, defect above.
    """
    if score <= low:
        return "ok"
    return "review" if score <= high else "defect"


def render_heatmap(image: np.ndarray, patch_map: np.ndarray, vmax: float,
                   patch_size: int, resolution: int) -> bytes:
    """
    PNG of the patch distances over the image: warmer colors for larger
    distances, from blue at 0, with the scale saturating at vmax. vmax is
    the high threshold, so that colors mean the same in every image of the
    product; the color does not mark exactly which patches pass it (the
    JET palette is already red at 90% of vmax). The patch grid covers the image resized to
    the model resolution and cropped to whole patches (tcc.features), so it
    is laid from the top-left corner and the crop is left at 0.
    """
    height, width = image.shape[:2]
    scale = min(height, width) / resolution
    rows, cols = patch_map.shape
    covered_w = min(round(cols * patch_size * scale), width)
    covered_h = min(round(rows * patch_size * scale), height)
    full = np.zeros((height, width), np.float32)
    full[:covered_h, :covered_w] = cv2.resize(
        patch_map.astype(np.float32), (covered_w, covered_h),
        interpolation=cv2.INTER_LINEAR)
    level = (np.clip(full / vmax, 0, 1) * 255).astype(np.uint8)
    colors = cv2.applyColorMap(level, cv2.COLORMAP_JET)  # BGR
    blended = cv2.addWeighted(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), 0.5,
                              colors, 0.5, 0)
    return cv2.imencode(".png", blended)[1].tobytes()


def foreground(features: torch.Tensor, grid, masking: bool) -> torch.Tensor:
    """
    The patches of the product, bool (n_patches,): all of them, or the
    foreground of the background mask of the image itself.
    """
    if not masking:
        return torch.ones(len(features), dtype=torch.bool)
    return torch.from_numpy(background_mask(features.numpy(), grid))


def drift_signals(features: torch.Tensor, distances: torch.Tensor,
                  patches: torch.Tensor) -> dict:
    """
    What the monitoring follows besides the score (D022), over the patches
    of the product: the median distance to the bank (the lower middle one),
    which a change of light raises over the whole product and a defect only
    in a few patches, and the embedding of the image, the mean of its
    L2-normalized patch features.
    """
    return {"median_distance": distances[patches].median().item(),
            "embedding": F.normalize(features[patches], dim=1).mean(dim=0)}


def log_inspection(path: Path, image: str | None, result: dict,
                   embedding: torch.Tensor | None):
    """
    Append the inspection to the log as one JSON line, without the heat
    map: what the monitoring reads (tcc.monitoring).
    """
    record = {
        "time": datetime.now().isoformat(timespec="milliseconds"),
        "image": image,
        **{key: value for key, value in result.items()
           if key != "heatmap_png"},
        "embedding": None if embedding is None
        else [round(x, 6) for x in embedding.tolist()],
    }
    with path.open("a") as log:
        log.write(json.dumps(record) + "\n")


class Timer:
    """
    Milliseconds spent in each stage of a request, in order. The GPU stages
    end with a copy to the CPU, which waits for the GPU, so their times are
    complete.
    """

    def __init__(self):
        self.ms: dict[str, float] = {}
        self.start = time.perf_counter()

    def lap(self, stage: str):
        now = time.perf_counter()
        self.ms[stage] = round((now - self.start) * 1000, 2)
        self.start = now


def inspect(model: torch.nn.Module, product: Product, image: np.ndarray,
            heatmap: bool = False, timer: Timer | None = None) -> dict:
    """
    Check, score and decide one RGB image of the product (module docstring),
    with the time of each stage and, unless invalid, the drift signals.
    """
    timer = timer or Timer()
    report, settings = product.report, product.report["settings"]
    low, high = report["thresholds"]["low"], report["thresholds"]["high"]
    value = sharpness(image)
    result = {"product": product.name, "version": product.version,
              "thresholds": report["thresholds"],
              "sharpness": round(value, 2), "score": None,
              "median_distance": None,
              "timings_ms": timer.ms}  # filled as the stages run

    # The checks need no model: an invalid image never occupies the GPU
    resolution = settings["resolution"]
    height, width = image.shape[:2]
    grid = patch_grid(height, width, resolution, model.patch_size)
    cutoff = report["validation"]["blur_cutoff"]
    if min(height, width) < resolution:
        reason = (f"smaller edge {min(height, width)} px under the "
                  f"resolution {resolution}")
    elif list(grid) != settings["grid"]:
        enrolled = "x".join(map(str, settings["grid"]))
        reason = (f"patch grid {grid[0]}x{grid[1]} differs from the "
                  f"enrolled {enrolled}: another image size")
    elif value < cutoff:
        reason = (f"blurred: sharpness {value:.1f} under the cutoff "
                  f"{cutoff:.1f} of the enrollment")
    else:
        reason = None
    timer.lap("checks")
    if reason is not None:
        return {**result, "decision": "invalid", "reason": reason}

    features, grid = extract_features(model, [image], resolution)
    query = features[0]
    timer.lap("features")
    distances = nearest_neighbor_distances(
        query.to(product.bank.device), product.bank, SEARCH_CHUNK).cpu()
    timer.lap("search")
    patches = foreground(query, grid, settings["masking"])
    if settings["masking"]:
        distances[~patches] = 0
        timer.lap("mask")
    if not patches.any():
        # Every distance would be 0, an OK with no product to judge
        return {**result, "decision": "invalid",
                "reason": "the background mask found no product"}
    score = image_score(distances)
    result.update(score=score, decision=decide(score, low, high),
                  **drift_signals(query, distances, patches))
    timer.lap("signals")
    if heatmap:
        png = render_heatmap(image, distances.reshape(grid).numpy(), high,
                             model.patch_size, resolution)
        result["heatmap_png"] = base64.b64encode(png).decode()
        timer.lap("heatmap")
    return result


def create_app(config: dict | None = None,
               model: torch.nn.Module | None = None) -> FastAPI:
    """
    The service, with configs/serving.yaml and DINOv2 by default; tests pass
    their own config and backbone.
    """
    if config is None:
        config = yaml.safe_load(CONFIG_PATH.read_text())
    log_path = REPO_ROOT / config["log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        use_registry(config)
        if model is None:
            app.state.model = load_model(config["model"], select_device())
        else:
            app.state.model = model
        device = next(app.state.model.parameters()).device
        app.state.products = Products(config, device)
        yield

    app = FastAPI(title="Few-shot anomaly inspection", lifespan=lifespan)
    # One image at a time on the GPU; also guards the cache of products
    lock = threading.Lock()

    def get_product(name: str) -> Product:
        try:
            return app.state.products.get(name)
        except KeyError as error:
            raise HTTPException(404, error.args[0]) from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    @app.get("/health")
    def health() -> dict:
        with lock:
            loaded = {name: product.version for name, product
                      in app.state.products.loaded.items()}
        device = next(app.state.model.parameters()).device
        # GPU memory is only visible from inside the process
        memory = None
        if device.type == "mps":
            memory = {
                "allocated_mb": torch.mps.current_allocated_memory() / 2**20,
                "driver_mb": torch.mps.driver_allocated_memory() / 2**20,
            }
        # pid: the load test checks that it measures this process
        return {"status": "ok", "pid": os.getpid(), "device": str(device),
                "loaded": loaded, "gpu_memory": memory}

    @app.get("/products/{name}")
    def describe(name: str) -> dict:
        with lock:
            product = get_product(name)
        return {"product": name, "version": product.version,
                **{field: product.report.get(field)
                   for field in REPORT_FIELDS}}

    @app.post("/products/{name}/inspect")
    def inspect_image(name: str, file: UploadFile,
                      heatmap: bool = False) -> Inspection:
        timer = Timer()
        data = np.frombuffer(file.file.read(), np.uint8)
        # OpenCV raises on an empty buffer instead of returning None
        image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        if image is None:
            raise HTTPException(400, "the file is not a readable image")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        timer.lap("decode")
        with lock:
            timer.lap("wait")  # behind other requests
            product = get_product(name)  # registry lookup, load if needed
            timer.lap("product")
            result = inspect(app.state.model, product, image, heatmap, timer)
            embedding = result.pop("embedding", None)  # for the log only
            # Under the lock, so that lines never interleave
            log_inspection(log_path, file.filename, result, embedding)
        return Inspection(**result)

    return app
