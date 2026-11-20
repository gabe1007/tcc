"""
Tests of the inference service (tcc.serving).

The fast tests enroll toy products of random-noise images with the fake
backbone of test_features into a temporary registry, and call the service
through FastAPI's test client. They check what the line relies on: the
decision bands, the score of an image against an independent computation,
the heat map, the checks that make an image invalid, the errors, that a new
enrollment is served from the next request on, and which products stay in
memory.

The slow test runs DINOv2 on the dataset: the service gives the test images
the same score as the experiment (the distance tables).
"""

import base64
import json

import cv2
import mlflow
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from test_features import FakeBackbone

from tcc.calibration import draw_scores
from tcc.data import MVTEC_AD_ROOT
from tcc.features import extract_features, load_image, load_model, select_device
from tcc.onboarding import onboard, register, select_images, sharpness
from tcc.reproduce import REPO_ROOT
from tcc.scoring import build_memory_bank
from tcc.serving import (
    Product,
    Timer,
    create_app,
    decide,
    inspect,
    render_heatmap,
)

ONBOARDING = {
    "model": "fake",
    "resolution": 56,
    "duplicate_difference": 1.0,
    "blur_ratio": 0.5,
    "target_far": 0.1,
    "foreground_range": [0.1, 0.9],
    "mlflow_experiment": "onboarding",
}


def encode(image: np.ndarray) -> bytes:
    """
    PNG bytes of an RGB image.
    """
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".png", bgr)[1].tobytes()


def noise(seed: int, size=(56, 56)) -> np.ndarray:
    """
    Random-noise RGB image: sharp, and no two alike.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(*size, 3), dtype=np.uint8)


@pytest.fixture
def registry(tmp_path):
    """
    enroll(name, seeds): enroll the noise images of the seeds as a new
    version of the product in a temporary registry, and return the images.
    legacy=True leaves out the validation cuts, as the enrollments made
    before D019. The tracking URI is put back after the test.
    """
    original = mlflow.get_tracking_uri()
    config = {**ONBOARDING, "mlflow_dir": str(tmp_path / "mlflow")}

    def enroll(name: str, seeds: list[int],
               legacy: bool = False) -> list[np.ndarray]:
        run_dir = tmp_path / "runs" / f"{name}-{seeds[0]}"
        folder = run_dir / "images"
        folder.mkdir(parents=True)
        images = [noise(seed) for seed in seeds]
        for seed, image in zip(seeds, images):
            (folder / f"{seed}.png").write_bytes(encode(image))
        report, bank, grid = onboard(FakeBackbone(), select_images(folder),
                                     name, False, False, config)
        report.update(git_commit="abc", git_dirty=False)
        if legacy:
            del report["validation"]
        product_dir = run_dir / "product"
        product_dir.mkdir()
        torch.save({"features": bank, "grid": grid}, product_dir / "bank.pt")
        (product_dir / "report.json").write_text(json.dumps(report))
        register(product_dir, report, config)
        return images

    yield enroll
    mlflow.set_tracking_uri(original)


@pytest.fixture
def serve(tmp_path):
    """
    serve(**overrides): test client of the service on the temporary
    registry, with the fake backbone. Use it in a with block, which starts
    the service.
    """
    def start(**overrides):
        config = {"model": "fake", "mlflow_dir": str(tmp_path / "mlflow"),
                  "alias": "production", "max_loaded": 2,
                  "log": str(tmp_path / "inspections.jsonl"), **overrides}
        return TestClient(create_app(config, FakeBackbone()))
    return start


def post(client, product, image, **params):
    return client.post(f"/products/{product}/inspect", params=params,
                       files={"file": ("image.png", encode(image))})


@pytest.mark.parametrize("score, decision", [
    (0.2, "ok"), (0.2001, "review"), (0.3, "review"), (0.3001, "defect"),
])
def test_decision_bands_include_their_upper_threshold(score, decision):
    assert decide(score, low=0.2, high=0.3) == decision


class CountingBackbone(FakeBackbone):
    """
    The fake backbone, counting the batches it runs.
    """

    calls = 0

    def get_intermediate_layers(self, batch):
        self.calls += 1
        return super().get_intermediate_layers(batch)


def toy_product(model, blur_cutoff: float = 0.0) -> Product:
    """
    Product of 5 noise images of 56 x 56 (grid 4 x 4), built in memory.
    """
    features, _ = extract_features(model, [noise(s) for s in range(5)], 56)
    report = {
        "thresholds": {"low": 0.1, "high": 0.2},
        "validation": {"blur_cutoff": blur_cutoff},
        "settings": {"resolution": 56, "grid": [4, 4], "masking": False},
    }
    return Product("toy", 1, report, build_memory_bank(features))


def test_timer_gives_each_stage_its_own_time(monkeypatch):
    """
    With a clock at 0, 1, 3 and 6 s, the stages take 1, 2 and 3 s: each
    lap counts from the end of the previous one, not from the start.
    """
    clock = iter([0.0, 1.0, 3.0, 6.0])
    monkeypatch.setattr("tcc.serving.time.perf_counter", lambda: next(clock))
    timer = Timer()
    for stage in ("decode", "features", "search"):
        timer.lap(stage)
    assert timer.ms == {"decode": 1000, "features": 2000, "search": 3000}


def test_score_is_the_largest_distance_to_the_bank():
    """
    The score of a new image equals a brute-force computation in NumPy:
    the cosine distance of each patch to its nearest patch among the
    enrolled images and, with 16 patches (under 100), the largest of them.
    """
    model = FakeBackbone()
    product = toy_product(model)
    features = extract_features(model, [noise(s) for s in range(5)], 56)[0]
    query = noise(9)

    result = inspect(model, product, query)

    bank = features.reshape(-1, 3).numpy()
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    patches = extract_features(model, [query], 56)[0][0].numpy()
    patches /= np.linalg.norm(patches, axis=1, keepdims=True)
    expected = (1 - patches @ bank.T).min(axis=1).max()
    assert result["score"] == pytest.approx(float(expected), abs=1e-6)
    assert result["decision"] == decide(result["score"], 0.1, 0.2)


def test_enrolled_image_is_ok_and_a_red_patch_is_a_defect(registry, serve):
    """
    An enrolled image has distance 0 to the bank: OK, with no heat map
    unless asked. The same image with its top-left patch painted red is a
    defect, and the heat map, at the size of the image, is red on that patch
    and blue far from it.
    """
    images = registry("toy", [1, 2, 3, 4, 5])
    painted = images[0].copy()
    painted[:14, :14] = (255, 0, 0)
    with serve() as client:
        ok = post(client, "toy", images[0]).json()
        defect = post(client, "toy", painted, heatmap=True).json()

    assert ok["decision"] == "ok"
    assert ok["score"] == pytest.approx(0, abs=1e-6)
    assert ok["heatmap_png"] is None
    assert list(ok["timings_ms"]) == ["decode", "wait", "product", "checks",
                                      "features", "search", "signals"]
    assert list(defect["timings_ms"])[-1] == "heatmap"
    assert defect["decision"] == "defect"
    assert defect["score"] > defect["thresholds"]["high"]
    png = np.frombuffer(base64.b64decode(defect["heatmap_png"]), np.uint8)
    heatmap = cv2.imdecode(png, cv2.IMREAD_COLOR).astype(int)  # BGR
    assert heatmap.shape == (56, 56, 3)
    red_minus_blue = heatmap[..., 2] - heatmap[..., 0]
    assert red_minus_blue[:7, :7].mean() > 50
    assert red_minus_blue[28:, 28:].mean() < -50


def test_heatmap_lays_the_grid_over_the_resized_and_cropped_image():
    """
    A 60 x 84 image at resolution 30 is resized by 1/2 to 30 x 42 and
    cropped to 2 x 3 patches of 14 px: the grid covers rows 0-55 and every
    column. The hot bottom-right patch is red there; the top-left patch and
    the 4 cropped rows are blue.
    """
    patch_map = np.zeros((2, 3))
    patch_map[1, 2] = 1.0
    image = np.full((60, 84, 3), 128, np.uint8)

    png = render_heatmap(image, patch_map, vmax=1.0, patch_size=14,
                         resolution=30)

    heatmap = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    red_minus_blue = heatmap[..., 2].astype(int) - heatmap[..., 0]
    assert heatmap.shape == (60, 84, 3)
    assert red_minus_blue[42:56, 70:84].min() > 50
    assert red_minus_blue[:14, :14].max() < -50
    assert red_minus_blue[56:].max() < -50


@pytest.mark.parametrize("image, reason", [
    (cv2.GaussianBlur(noise(1), (5, 5), 0), "blurred"),
    (noise(1, size=(42, 42)), "smaller edge 42 px"),
    (noise(1, size=(56, 70)), "patch grid 4x5"),
    (noise(1, size=(56, 2000)), "patch grid 4x142"),
])
def test_image_that_fails_a_check_is_invalid_without_running_the_model(
        image, reason):
    """
    A blurred image (cutoff at half the sharpness of noise), one under the
    resolution, one of another size and a very elongated one are invalid,
    with the reason and no score: the line takes them again. The backbone
    runs only to build the product, never for them.
    """
    model = CountingBackbone()
    product = toy_product(model, blur_cutoff=0.5 * sharpness(noise(1)))
    built = model.calls

    result = inspect(model, product, image)

    assert result["decision"] == "invalid"
    assert reason in result["reason"]
    assert result["score"] is None
    assert list(result["timings_ms"]) == ["checks"]
    assert model.calls == built
    assert inspect(model, product, noise(1))["decision"] != "invalid"
    assert model.calls == built + 1


def test_image_in_which_the_mask_finds_no_product_is_invalid(monkeypatch):
    """
    With the mask on and no foreground patch, every distance would be 0 and
    the image an OK with no product judged: it is invalid instead, with no
    score and no drift signals. With one foreground patch, it is scored.
    """
    model = FakeBackbone()
    product = toy_product(model)
    product.report["settings"]["masking"] = True
    found = np.zeros(16, bool)
    monkeypatch.setattr("tcc.serving.background_mask", lambda *_: found)

    result = inspect(model, product, noise(9))

    assert result["decision"] == "invalid"
    assert "mask found no product" in result["reason"]
    assert result["score"] is None and result["median_distance"] is None
    assert "embedding" not in result
    found[5] = True
    assert inspect(model, product, noise(9))["decision"] != "invalid"


@pytest.mark.parametrize("content", [b"not an image", b""])
def test_errors(registry, serve, content):
    """
    Unknown product: 404. A file that is not an image, or empty: 400. A
    product enrolled with another backbone than the service runs: 409.
    """
    registry("toy", [1, 2, 3, 4, 5])
    with serve() as client:
        assert post(client, "other", noise(1)).status_code == 404
        response = client.post("/products/toy/inspect",
                               files={"file": ("image.png", content)})
        assert response.status_code == 400
    with serve(model="dinov2_vits14") as client:
        assert post(client, "toy", noise(1)).status_code == 409


def test_alias_back_to_a_version_without_blur_cutoff_is_refused(
        registry, serve):
    """
    Version 1 was enrolled before D019, with no blur cutoff. Moving
    "production" back to it gives 409 with the instruction to enroll again,
    not a failure in the middle of an inspection.
    """
    registry("toy", [1, 2, 3, 4, 5], legacy=True)
    registry("toy", [11, 12, 13, 14, 15])
    with serve() as client:
        assert post(client, "toy", noise(9)).json()["version"] == 2
        mlflow.MlflowClient().set_registered_model_alias("toy", "production", 1)
        response = post(client, "toy", noise(9))
    assert response.status_code == 409
    assert "enroll the product again" in response.json()["detail"]


def test_new_enrollment_is_served_from_the_next_request(registry, serve):
    """
    The service keeps version 1 loaded; a second enrollment moves the
    alias "production" to version 2, and the next request is decided with
    the thresholds of version 2.
    """
    registry("toy", [1, 2, 3, 4, 5])
    with serve() as client:
        first = post(client, "toy", noise(9)).json()
        registry("toy", [11, 12, 13, 14, 15, 16, 17])
        second = post(client, "toy", noise(9)).json()
        described = client.get("/products/toy").json()

    assert (first["version"], second["version"]) == (1, 2)
    assert second["thresholds"] != first["thresholds"]
    assert described["version"] == 2
    assert described["thresholds"] == second["thresholds"]
    assert described["n_images"] == 7


def test_least_recently_used_product_leaves_memory(registry, serve):
    """
    With room for two products, p, q, p, r leaves p and r loaded: q is the
    one used least recently when r arrives.
    """
    for name in "pqr":
        registry(name, [1, 2, 3])
    with serve(max_loaded=2) as client:
        for name in "pqpr":
            assert post(client, name, noise(9)).status_code == 200
        loaded = client.get("/health").json()["loaded"]
    assert list(loaded) == ["p", "r"]


TABLES = {
    "bottle": ("vits14_672_agnostic", True, False, MVTEC_AD_ROOT),
    "screw": ("vits14_672_agnostic", True, True, MVTEC_AD_ROOT),
    "vial": ("vits14_672_lighting", False, True,
             REPO_ROOT / "data" / "mvtec_ad_2"),
}


@pytest.fixture(scope="module")
def dinov2():
    return load_model("dinov2_vits14", select_device())


@pytest.mark.slow
@pytest.mark.parametrize("category", TABLES)
def test_service_scores_like_the_experiment(category, dinov2):
    """
    Enroll the 5 images of seed 0 and serve test images, good and
    defective (vial under the regular light): the scores equal those of
    that draw in the experiment (draw_scores on the distance table), with
    the rotation and mask of each category.

    Ties serving to the Stage 3 results: the line is scored like the images
    whose false alarm and miss rates were measured. Skipped while the table
    has not been computed.
    """
    name, rotation, masking, root = TABLES[category]
    path = REPO_ROOT / "outputs/distances" / name / f"{category}.pt"
    if not path.exists():
        pytest.skip(f"{path} is missing")
    table = torch.load(path, weights_only=True, mmap=True)
    draw = [int(i) for i in
            np.random.default_rng(0).permutation(table["n_references"])[:5]]
    _, expected = draw_scores(table["distances"], table["masks"], draw)

    paths = select_images(root / category / "train" / "good", 5, seed=0)
    config = {**ONBOARDING, "model": "dinov2_vits14", "resolution": 672}
    report, bank, _ = onboard(dinov2, paths, category, rotation, masking,
                              config)
    device = next(dinov2.parameters()).device
    product = Product(category, 0, report, build_memory_bank(bank).to(device))

    test = [i for i, image in enumerate(table["images"])
            if "/test/" in image or image.endswith("_regular.png")
            and "/test_public/" in image]
    chosen = test[::len(test) // 4][:4] + test[-2:]
    for i in chosen:
        result = inspect(dinov2, product, load_image(root / table["images"][i]))
        assert result["score"] == pytest.approx(expected[i], rel=1e-5), \
            table["images"][i]
