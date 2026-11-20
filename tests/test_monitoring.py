"""
Tests of the monitoring (tcc.monitoring) and of the log it reads
(tcc.serving).

The fast tests check the log line of each inspection, the reference of an
enrollment (leave-one-out signals equal to the calibration and to a
brute-force computation), the one-sided test, the MMD permutation test and
the windows. The slow test computes the reference of the registered
products: their scores equal the calibration scores of the report.
"""

import json

import mlflow
import numpy as np
import pandas as pd
import pytest
import torch
from test_features import FakeBackbone
from test_serving import ONBOARDING, encode, noise, post, registry, serve  # noqa: F401

from tcc.features import extract_features, select_device
from tcc.monitoring import larger, mmd_test, monitor, reference
from tcc.onboarding import onboard, select_images, use_registry
from tcc.reproduce import REPO_ROOT
from tcc.serving import download, drift_signals


def test_each_inspection_is_one_log_line_with_its_signals(registry, serve,
                                                          tmp_path):
    """
    Two valid inspections and one invalid, in order: the image name, the
    decision, the score and median distance of the response, the
    embedding (one value per feature dimension, mean of normalized
    patches) and no heat map. The invalid one has neither signal.
    """
    registry("toy", [1, 2, 3, 4, 5])
    with serve() as client:
        responses = [post(client, "toy", noise(9), heatmap=True).json(),
                     post(client, "toy", noise(10)).json(),
                     post(client, "toy", noise(1, size=(42, 42))).json()]

    lines = (tmp_path / "inspections.jsonl").read_text().splitlines()
    records = [json.loads(line) for line in lines]
    assert len(records) == 3
    for record, response in zip(records, responses):
        assert record["image"] == "image.png"
        assert "heatmap_png" not in record
        for field in ("version", "decision", "score", "median_distance",
                      "timings_ms"):
            assert record[field] == response[field]
    assert responses[0]["heatmap_png"] is not None
    assert records[0]["median_distance"] < records[0]["score"]
    patches = extract_features(FakeBackbone(), [noise(9)], 56)[0][0].numpy()
    patches /= np.linalg.norm(patches, axis=1, keepdims=True)
    assert records[0]["embedding"] == pytest.approx(patches.mean(axis=0),
                                                    abs=1e-6)
    assert records[2]["decision"] == "invalid"
    assert records[2]["median_distance"] is None
    assert records[2]["embedding"] is None


def test_signals_cover_only_the_patches_of_the_product():
    """
    Five patches, the last two background: the median distance is the
    lower middle of the first three (0.2 of 0.1, 0.2, 0.3), and the
    embedding the mean of their normalized features, (1, 0) and (0, 1) twice,
    whatever the background holds.
    """
    features = torch.tensor([[2.0, 0], [0, 3], [0, 1], [5, 5], [9, 1]])
    distances = torch.tensor([0.3, 0.1, 0.2, 0.9, 0.8])
    patches = torch.tensor([True, True, True, False, False])

    signals = drift_signals(features, distances, patches)

    assert signals["median_distance"] == pytest.approx(0.2)
    assert signals["embedding"].tolist() == pytest.approx([1 / 3, 2 / 3])


def test_reference_is_the_leave_one_out_of_the_enrollment(tmp_path):
    """
    Five noise images enrolled with rotation: the reference scores are the
    calibration scores of the report, and the median distance of image i is
    that of a brute-force search among the patches of the other four
    images and their rotations. The embedding does not depend on the bank.
    """
    model = FakeBackbone()
    for seed in range(5):
        (tmp_path / f"{seed}.png").write_bytes(
            encode(noise(seed)))
    report, bank, _ = onboard(model, select_images(tmp_path), "toy", True,
                              False, ONBOARDING)

    signals = reference(report, bank, torch.device("cpu"))

    calibration = [image["calibration_score"] for image in report["images"]]
    assert signals["score"].tolist() == pytest.approx(calibration, abs=1e-6)
    flat = bank.numpy() / np.linalg.norm(bank.numpy(), axis=-1, keepdims=True)
    for i in range(5):
        others = flat[[j for j in range(5) if j != i]].reshape(-1, 3)
        nearest = (1 - flat[i, 0] @ others.T).min(axis=1)
        assert signals["median_distance"][i] == pytest.approx(
            float(np.sort(nearest)[(len(nearest) - 1) // 2]), abs=1e-6)
        assert signals["embedding"][i] == pytest.approx(
            flat[i, 0].mean(axis=0), abs=1e-6)


def test_reference_with_an_image_without_product_is_refused(tmp_path,
                                                            monkeypatch):
    """
    The mask finds no product in the third enrolled image: its score would
    be 0 and its median and embedding NaN, so the reference is refused,
    naming the image, before any test runs.
    """
    for seed in range(5):
        (tmp_path / f"{seed}.png").write_bytes(encode(noise(seed)))
    report, bank, _ = onboard(FakeBackbone(), select_images(tmp_path), "toy",
                              False, False, ONBOARDING)
    calls = []

    def mask(features, grid, masking):
        calls.append(1)
        return torch.full((len(features),), len(calls) != 3)

    monkeypatch.setattr("tcc.monitoring.foreground", mask)

    with pytest.raises(ValueError, match=report["images"][2]["image"]):
        reference(report, bank, torch.device("cpu"))


def test_one_sided_test_flags_only_larger_values():
    """
    Against 10 reference values: 20 values shifted up give p under 0.01;
    from the same distribution, p above 0.05; shifted down, p near 1.
    """
    rng = np.random.default_rng(0)
    enrolled = rng.normal(0, 1, 10)
    assert larger(rng.normal(3, 1, 20), enrolled) < 0.01
    assert larger(rng.normal(0, 1, 20), enrolled) > 0.05
    assert larger(rng.normal(-3, 1, 20), enrolled) > 0.95


def test_mmd_separates_shifted_vectors_and_its_p_value_is_never_zero():
    """
    Ten reference vectors against 20 shifted along one axis, from random
    permutations (exact_splits 0): every permutation has a smaller
    discrepancy, so p is 1 / (1 + permutations). From the same
    distribution, p is above 0.05. With the same seed, the same p.
    """
    rng = np.random.default_rng(0)
    enrolled = rng.normal(0, 1, (10, 5))
    shifted = rng.normal(0, 1, (20, 5)) + [3, 0, 0, 0, 0]
    same = rng.normal(0, 1, (20, 5))

    def p(x):
        return mmd_test(x, enrolled, 200, np.random.default_rng(1), 0)

    assert p(shifted) == 1 / 201
    assert p(same) > 0.05
    assert p(same) == p(same)


def test_exact_mmd_counts_every_split():
    """
    Two vectors against three: 10 splits. Far apart, only the observed split
    is that extreme, p = 1/10, whatever the generator; mixed, p is a
    multiple of 1/10 and does not depend on the generator either.
    """
    rng = np.random.default_rng(0)
    near = rng.normal(0, 1, (3, 4))
    far = rng.normal(0, 1, (2, 4)) + [10, 0, 0, 0]
    mixed = rng.normal(0, 1, (2, 4))

    def p(x, seed):
        return mmd_test(x, near, 200, np.random.default_rng(seed), 10)

    assert p(far, 0) == p(far, 1) == 0.1
    assert p(mixed, 0) == p(mixed, 1)
    assert round(p(mixed, 0) * 10, 9) == round(p(mixed, 0) * 10)


def test_mmd_of_equal_vectors_is_no_change():
    """
    Every vector the same: the kernel width is undefined, and nothing
    changed, so p is 1, not an alarm.
    """
    ones = np.ones((5, 3))
    assert mmd_test(ones, ones[:3], 200, np.random.default_rng(0), 0) == 1.0
    assert mmd_test(ones, ones[:3], 200, np.random.default_rng(0), 100) == 1.0


def test_a_window_keeps_its_p_value_whatever_else_the_log_holds():
    """
    The windows of toy, alone in the log or after the inspections of
    another product: the same p-values, because each window seeds its own
    permutations.
    """
    rng = np.random.default_rng(0)

    def rows(product, n):
        return pd.DataFrame({
            "product": product, "version": 1, "decision": "ok",
            "score": rng.normal(0, 1, n), "median_distance": rng.normal(0, 1, n),
            "embedding": list(rng.normal(0, 1, (n, 4))),
        })

    toy, other = rows("toy", 40), rows("other", 40)
    references = {("toy", 1): rows("toy", 10), ("other", 1): rows("other", 10)}
    config = {"window": 20, "alpha": 0.01, "permutations": 200, "seed": 0,
              "exact_splits": 0}

    alone = monitor(toy, references, config)
    after = monitor(pd.concat([other, toy], ignore_index=True), references,
                    config)

    assert after[after["product"] == "toy"]["p_embedding"].tolist() == \
        alone["p_embedding"].tolist()

    # Grouped by stream too, as the validation does: the same p-values as
    # the service's monitor on the same inspections
    streams = pd.concat([toy.assign(stream="a"), toy.assign(stream="b")],
                        ignore_index=True)
    by_stream = monitor(streams, references, config,
                        by=("stream", "product", "version"))
    for stream in "ab":
        assert by_stream[by_stream["stream"] == stream]["p_embedding"] \
            .tolist() == alone["p_embedding"].tolist()


def test_windows_of_each_version_against_its_reference():
    """
    Version 1: 45 inspections, two full windows and 5 left out; the first
    like the enrollment, the second with larger scores and median distances
    and shifted embeddings. One invalid image per window counts in the
    rates and not in the tests. Version 2 has its own reference, the
    shifted one, so its window raises no alarm.
    """
    rng = np.random.default_rng(0)

    def signals(n, shift):
        return pd.DataFrame({
            "score": rng.normal(shift, 1, n),
            "median_distance": rng.normal(shift, 1, n),
            "embedding": list(rng.normal(0, 1, (n, 4)) + [shift, 0, 0, 0]),
        })

    def inspections(version, shifts):
        rows = pd.concat([signals(n, shift) for n, shift in shifts],
                         ignore_index=True)
        rows["decision"] = "ok"
        rows.loc[::20, "decision"] = "invalid"
        rows.loc[::20, ["score", "median_distance"]] = np.nan
        rows["product"], rows["version"] = "toy", version
        return rows

    log = pd.concat([inspections(1, [(20, 0), (25, 4)]),
                     inspections(2, [(20, 4)])], ignore_index=True)
    references = {("toy", 1): signals(10, 0), ("toy", 2): signals(10, 4)}
    config = {"window": 20, "alpha": 0.01, "permutations": 200, "seed": 0,
              "exact_splits": 0}

    windows = monitor(log, references, config)

    assert windows[["version", "window"]].values.tolist() == [[1, 0], [1, 1],
                                                              [2, 0]]
    assert windows["n"].tolist() == [20, 20, 20]
    assert windows["n_valid"].tolist() == [19, 19, 19]
    assert windows["invalid_rate"].tolist() == [0.05, 0.05, 0.05]
    assert windows["ok_rate"].tolist() == [0.95, 0.95, 0.95]
    for signal in ("score", "median_distance", "embedding"):
        assert windows[f"alarm_{signal}"].tolist() == [False, True, False]


@pytest.mark.slow
@pytest.mark.parametrize("product", ["bottle", "screw", "vial"])
def test_reference_of_the_registered_products(product):
    """
    The production version of each registered product (rotation in bottle
    and screw, mask in screw and vial): the reference scores equal the
    calibration scores of the enrollment, and every median distance is
    under the score of its image. Skipped without the registry.
    """
    config = {"mlflow_dir": "outputs/mlflow"}
    if not (REPO_ROOT / config["mlflow_dir"] / "mlflow.db").exists():
        pytest.skip("no registry")
    original = mlflow.get_tracking_uri()
    use_registry(config)
    try:
        version = mlflow.MlflowClient().get_model_version_by_alias(
            product, "production").version
        report, features = download(product, int(version))
    finally:
        mlflow.set_tracking_uri(original)

    signals = reference(report, features, select_device())

    calibration = [image["calibration_score"] for image in report["images"]]
    assert signals["score"].tolist() == pytest.approx(calibration, rel=1e-5)
    assert (signals["median_distance"] < signals["score"]).all()
