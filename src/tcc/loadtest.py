"""Load test of the inference service (Stage 5, D021).

Starts the service (tcc.serving) as its own process, with the registered
products, and sends it test images over HTTP:
1. Cold start: the first request of each product, which loads its bank,
   with the memory of the process after each load.
2. Sequential: one client, product by product, without and with heat map.
3. Concurrent: several clients at once on one product. The service serves
   one image at a time, so this measures the wait behind the lock.
4. Switch: the three products in turn with two in memory, so that every
   request loads a bank: the worst case of loading on demand.
Then, with the service stopped, the time of the registry lookup that every
request makes (the "production" version of the product), and the search of
one image with each block size of the bank (memory and time).

Latency is measured by the client (upload and HTTP included); each response
also carries the time of each stage inside the service (tcc.serving.Timer).

Usage:
    uv run python -m tcc.loadtest configs/loadtest.yaml
"""

import argparse
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import httpx
import mlflow
import numpy as np
import pandas as pd
import torch
import yaml

from tcc.features import extract_features, load_model, select_device
from tcc.onboarding import use_registry
from tcc.reproduce import REPO_ROOT, git
from tcc.scoring import nearest_neighbor_distances
from tcc.serving import load_product

GROUP = ["scenario", "product", "heatmap", "concurrency"]


def draw_images(products: dict, n: int, seed: int) -> dict[str, list[bytes]]:
    """
    The bytes of n test images per product, drawn with the seed.
    """
    images = {}
    for product, source in products.items():
        paths = sorted((REPO_ROOT / source["folder"]).glob(source["pattern"]))
        chosen = np.random.default_rng(seed).permutation(len(paths))[:n]
        images[product] = [paths[i].read_bytes() for i in chosen]
    return images


def start_service(serving_config: Path, port: int, log: Path):
    """
    The service in its own process, once it answers /health. Raises if
    the answer comes from another process on the port, whose memory would
    not be the one measured.
    """
    env = {**os.environ, "MLFLOW_DISABLE_AGENT_HINT": "1",
           "TCC_SERVING_CONFIG": str(serving_config)}
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "tcc.serving:create_app",
         "--factory", "--port", str(port), "--log-level", "warning"],
        cwd=REPO_ROOT, env=env, stdout=log.open("w"),
        stderr=subprocess.STDOUT,
    )
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"the service exited; see {log}")
        try:
            response = httpx.get(f"http://127.0.0.1:{port}/health")
            response.raise_for_status()
        except httpx.HTTPError:
            time.sleep(1)
            continue
        if response.json()["pid"] != process.pid:
            process.terminate()
            raise RuntimeError(f"another service answers on port {port}")
        return process
    process.terminate()
    raise RuntimeError(f"the service did not start; see {log}")


def rss_mb(pid: int) -> float:
    """
    Resident memory of a process, from ps.
    """
    kb = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                        capture_output=True, text=True).stdout
    return int(kb) / 1024


def send(client: httpx.Client, product: str, image: bytes,
         heatmap: bool = False) -> dict:
    """
    One inspection: client latency, version that served it, decision and
    server stage times.
    """
    start = time.perf_counter()
    response = client.post(f"/products/{product}/inspect",
                           params={"heatmap": heatmap},
                           files={"file": ("image.png", image)})
    latency = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    result = response.json()
    return {"target": product, "version": result["version"],
            "heatmap": heatmap, "latency_ms": latency,
            "decision": result["decision"],
            **{f"server_{stage}_ms": ms
               for stage, ms in result["timings_ms"].items()}}


def summarize(requests: pd.DataFrame, walls: dict) -> pd.DataFrame:
    """
    Per group of requests: count, latency percentiles and throughput, the
    requests of the group over its wall time (walls, keyed by the group).
    """
    rows = []
    for key, group in requests.groupby(GROUP, sort=False):
        latency = group["latency_ms"].to_numpy()
        p50, p95, p99 = np.percentile(latency, [50, 95, 99])
        rows.append({
            **dict(zip(GROUP, key)), "n": len(group),
            "mean_ms": latency.mean(), "p50_ms": p50, "p95_ms": p95,
            "p99_ms": p99, "max_ms": latency.max(), "wall_s": walls[key],
            "throughput_per_s": len(group) / walls[key],
            **group.filter(like="server_").median().round(1).to_dict(),
        })
    return pd.DataFrame(rows)


def run(config: dict, client: httpx.Client, pid: int):
    """
    The four scenarios (module docstring). Returns the requests, the wall
    time of each group and the memory snapshots.
    """
    images = draw_images(config["products"], config["images_per_product"],
                         config["seed"])
    rows, walls, memory = [], {}, []

    def snapshot(after: str):
        health = client.get("/health").json()
        memory.append({"after": after, "rss_mb": rss_mb(pid),
                       "loaded": ",".join(health["loaded"]),
                       **(health["gpu_memory"] or {})})

    def timed(scenario, concurrency, heatmap, product, calls):
        # product names the group; "target" in each row is the product sent
        start = time.perf_counter()
        results = calls()
        walls[(scenario, product, heatmap, concurrency)] = \
            time.perf_counter() - start
        rows.extend({"scenario": scenario, "product": product,
                     "concurrency": concurrency, **r} for r in results)

    snapshot("startup")
    for product, data in images.items():
        timed("cold", 1, False, product,
              lambda: [send(client, product, data[0])])
        snapshot(f"cold {product}")

    for product, data in images.items():
        for i in range(config["warmup"]):
            send(client, product, data[i % len(data)])
        for heatmap, n in ((False, config["requests"]),
                           (True, config["heatmap_requests"])):
            timed("sequential", 1, heatmap, product, lambda: [
                send(client, product, data[i % len(data)], heatmap)
                for i in range(n)])
        snapshot(f"sequential {product}")

    product = config["concurrency_product"]
    data = images[product]
    for i in range(config["warmup"]):
        send(client, product, data[i % len(data)])
    for level in config["concurrency"]:
        with ThreadPoolExecutor(level) as pool:
            timed("concurrent", level, False, product, lambda: list(pool.map(
                lambda i: send(client, product, data[i % len(data)]),
                range(config["concurrent_requests"]))))
    snapshot("concurrent")

    # One untimed round first: afterwards the two products in memory are
    # always the last two sent, so every timed request loads its bank
    names = list(images)
    for name in names:
        send(client, name, images[name][0])
    timed("switch", 1, False, "all", lambda: [
        send(client, names[i % len(names)],
             images[names[i % len(names)]][i % config["images_per_product"]])
        for i in range(config["switch_requests"])])
    snapshot("switch")
    return pd.DataFrame(rows), walls, pd.DataFrame(memory)


def registry_lookups(serving: dict, products: list[str], n: int) -> dict:
    """
    Time of the lookup of the "production" version, as the service does on
    every request.
    """
    use_registry(serving)
    client = mlflow.MlflowClient()
    times = []
    for i in range(n):
        start = time.perf_counter()
        client.get_model_version_by_alias(products[i % len(products)],
                                          serving["alias"])
        times.append((time.perf_counter() - start) * 1000)
    p50, p95, p99 = np.percentile(times, [50, 95, 99]).tolist()
    return {"n": n, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99}


def search_chunks(serving: dict, product: str, image: bytes,
                  chunks: list[int], repeats: int) -> pd.DataFrame:
    """
    The search of one image in the "production" bank of the product with
    each block size (D021): median time and MPS pool after it, the pool
    emptied before each size, and the largest difference of the patch
    distances to those of the first size (0: the scores do not change).
    """
    use_registry(serving)
    version = mlflow.MlflowClient().get_model_version_by_alias(
        product, serving["alias"])
    device = select_device()
    loaded = load_product(product, int(version.version), serving["model"],
                          device)
    model = load_model(serving["model"], device)
    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(image, np.uint8),
                                    cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    resolution = loaded.report["settings"]["resolution"]
    query = extract_features(model, [rgb], resolution)[0][0].to(device)

    rows, first = [], None
    for chunk in chunks:
        torch.mps.empty_cache()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            distances = nearest_neighbor_distances(query, loaded.bank,
                                                   chunk).cpu()
            times.append((time.perf_counter() - start) * 1000)
        first = distances if first is None else first
        rows.append({
            "product": product, "version": int(version.version),
            "chunk": chunk, "search_ms": float(np.median(times)),
            "driver_mb": torch.mps.driver_allocated_memory() / 2**20,
            "max_difference": float((distances - first).abs().max()),
        })
    return pd.DataFrame(rows)


def machine() -> dict:
    """
    Where the test ran: the numbers only hold for this machine.
    """
    def sysctl(name):
        return subprocess.run(["sysctl", "-n", name], capture_output=True,
                              text=True).stdout.strip()

    return {
        "platform": platform.platform(),
        "cpu": sysctl("machdep.cpu.brand_string"),
        "memory_gb": int(sysctl("hw.memsize")) / 2**30,
        "torch": str(torch.__version__),  # a str subclass yaml refuses
        "mps": torch.backends.mps.is_available(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    serving_path = REPO_ROOT / config["serving_config"]
    serving = yaml.safe_load(serving_path.read_text())

    run_dir = REPO_ROOT / config["output_dir"]
    run_dir /= datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    process = start_service(serving_path, config["port"],
                            run_dir / "service.log")
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{config['port']}",
                          timeout=300) as client:
            requests, walls, memory = run(config, client, process.pid)
    finally:
        process.terminate()
        process.wait()
    lookups = registry_lookups(serving, list(config["products"]),
                               config["registry_lookups"])
    chunk_product = config["chunk_product"]
    image = draw_images({chunk_product: config["products"][chunk_product]},
                        1, config["seed"])[chunk_product][0]
    chunks = search_chunks(serving, chunk_product, image,
                           config["search_chunks"], config["chunk_repeats"])

    summary = summarize(requests, walls)
    requests.to_csv(run_dir / "requests.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)
    memory.to_csv(run_dir / "memory.csv", index=False)
    chunks.to_csv(run_dir / "chunks.csv", index=False)
    meta = {"config": config, "serving": serving, "registry_lookup": lookups,
            "machine": machine(), "created": datetime.now().isoformat(
                timespec="seconds"), "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain"))}
    (run_dir / "run.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))

    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(summary.round(1).to_string(index=False))
        print(memory.round(1).to_string(index=False))
        print(chunks.round(2).to_string(index=False))
    print(f"registry lookup: {lookups}")
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
