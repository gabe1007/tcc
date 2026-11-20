"""Validation of the monitoring with real changes of light (Stage 5, D022).

Starts the service (tcc.serving) with a log of its own, sends it streams of
images of the registered products over HTTP and runs the monitoring
(tcc.monitoring) on each stream:
- Stable streams, under the light of the enrollment: normal images not
  enrolled (train and validation), and test images with defects. A drift
  alarm there is a false alarm of the monitor.
- vial under other lights: the unlabeled private set with mixed lights,
  against the private set under the light of the enrollment, and each
  light of the public test set (5 normal and 15 defective vials).
The test sets have about three defective images in four, far more than a
line, and a window with that many defects differs from the enrollment
under any light. So the normal vials of each light (5) also form a window
of their own, and the stable normal stream is also cut in windows of 5, for
the false alarms at that size (D022). Each stream is shuffled with the
seed, so that its windows are alike.

Usage:
    uv run python -m tcc.drift configs/drift.yaml
"""

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import httpx
import mlflow
import numpy as np
import pandas as pd
import yaml

from tcc.features import select_device
from tcc.loadtest import start_service
from tcc.monitoring import (
    DECISIONS,
    SIGNALS,
    mmd_test,
    monitor,
    read_log,
    references_of,
)
from tcc.onboarding import use_registry
from tcc.reproduce import REPO_ROOT, git
from tcc.serving import download


def stream_paths(stream: dict, enrolled: set[str], seed: int) -> list[Path]:
    """
    The images of a stream, in an order drawn with the seed, without the
    enrolled ones (by the hash of the file, as the enrollment records them).
    """
    paths = sorted(path for folder in stream["folders"]
                   for path in (REPO_ROOT / folder).glob(stream["pattern"]))
    paths = [path for path in paths
             if hashlib.sha256(path.read_bytes()).hexdigest() not in enrolled]
    return [paths[i] for i in np.random.default_rng(seed).permutation(
        len(paths))]


def monitor_streams(log: pd.DataFrame, references: dict, streams: dict,
                    monitoring: dict) -> pd.DataFrame:
    """
    The windows of each stream, with each of its window sizes (streams,
    "windows"; the size of the monitoring config by default).
    """
    windows = []
    for name, stream in streams.items():
        for size in stream.get("windows", [monitoring["window"]]):
            rows = monitor(log[log["stream"] == name], references,
                           {**monitoring, "window": size},
                           by=("stream", "product", "version"))
            windows.append(rows.assign(window_size=size))
    return pd.concat(windows, ignore_index=True)


def summarize(windows: pd.DataFrame) -> pd.DataFrame:
    """
    Per stream and window size: windows, share of windows with a drift
    alarm on each signal and on any, and the mean decision rates.
    """
    windows = windows.assign(alarm_any=windows[[f"alarm_{s}" for s in
                                                SIGNALS]].any(axis=1))
    columns = [f"alarm_{s}" for s in SIGNALS] + ["alarm_any"] + [
        f"{d}_rate" for d in DECISIONS]
    groups = windows.groupby(["stream", "window_size"], sort=False)
    summary = groups[columns].mean()
    summary.insert(0, "windows", groups.size())
    return summary.reset_index()


def stream_log(run_dir: Path) -> pd.DataFrame:
    """
    The log of a run, with the stream of each inspection: the streams were
    sent one after the other, in the order and sizes of run.yaml.
    """
    meta = yaml.safe_load((run_dir / "run.yaml").read_text())
    log = read_log(run_dir / "inspections.jsonl")
    log["stream"] = [name for name, n in meta["images"].items()
                     for _ in range(n)]
    return log


def reference_draws(embeddings: np.ndarray, n: int, size: int, draws: int,
                    monitoring: dict) -> np.ndarray:
    """
    False alarm rate of the embedding test over enrollments (D022): in each
    draw, n of the normal embeddings play the enrollment and the others are
    cut in windows of size; the share of those windows with p under alpha.
    Each draw has its own seed.
    """
    rates = []
    for draw in range(draws):
        rng = np.random.default_rng([monitoring["seed"], draw])
        order = rng.permutation(len(embeddings))
        enrolled, rest = embeddings[order[:n]], embeddings[order[n:]]
        p = [mmd_test(rest[start:start + size], enrolled,
                      monitoring["permutations"], rng,
                      monitoring["exact_splits"])
             for start in range(0, len(rest) - size + 1, size)]
        rates.append(np.mean(np.array(p) < monitoring["alpha"]))
    return np.array(rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    serving = yaml.safe_load((REPO_ROOT / config["serving_config"])
                             .read_text())
    monitoring = yaml.safe_load((REPO_ROOT / config["monitoring_config"])
                                .read_text())

    run_dir = REPO_ROOT / config["output_dir"]
    run_dir /= datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    serving = {**serving, "log": str(run_dir / "inspections.jsonl")}
    serving_path = run_dir / "serving.yaml"
    serving_path.write_text(yaml.safe_dump(serving, sort_keys=False))

    use_registry(serving)
    client = mlflow.MlflowClient()
    enrolled = {}
    for product in {stream["product"] for stream in
                    config["streams"].values()}:
        version = int(client.get_model_version_by_alias(
            product, serving["alias"]).version)
        enrolled[product] = {image["sha256"] for image in
                             download(product, version)[0]["images"]}
    streams = {name: stream_paths(stream, enrolled[stream["product"]],
                                  config["seed"])
               for name, stream in config["streams"].items()}

    sent = []
    process = start_service(serving_path, config["port"],
                            run_dir / "service.log")
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{config['port']}",
                          timeout=300) as http:
            for name, paths in streams.items():
                product = config["streams"][name]["product"]
                for path in paths:
                    image = str(path.relative_to(REPO_ROOT))
                    response = http.post(
                        f"/products/{product}/inspect",
                        files={"file": (image, path.read_bytes())})
                    response.raise_for_status()
                    sent.append({"image": image, "stream": name})
                print(f"{name}: {len(paths)} images")
    finally:
        process.terminate()
        process.wait()

    log = read_log(run_dir / "inspections.jsonl")
    assert log["image"].tolist() == [row["image"] for row in sent]
    log["stream"] = [row["stream"] for row in sent]
    windows = monitor_streams(log, references_of(log, select_device()),
                              config["streams"], monitoring)
    summary = summarize(windows)
    windows.to_csv(run_dir / "windows.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)
    meta = {"config": config, "monitoring": monitoring,
            "versions": log.groupby("product")["version"].unique()
            .map(lambda v: [int(x) for x in v]).to_dict(),
            "images": {name: len(paths) for name, paths in streams.items()},
            "created": datetime.now().isoformat(timespec="seconds"),
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain"))}
    (run_dir / "run.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
