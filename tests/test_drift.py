"""
Tests of the validation of the monitoring (tcc.drift): which images each
stream sends, and the summary whose numbers go to the monograph.
"""

import hashlib

import numpy as np
import pandas as pd
import pytest

from tcc.drift import monitor_streams, stream_paths, summarize


def test_stream_leaves_out_the_enrolled_images_and_is_shuffled(tmp_path):
    """
    Twelve files in two folders, one of them enrolled (same bytes under
    another name elsewhere): eleven sent, in an order fixed by the seed and
    not the sorted one.
    """
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        for i in range(6):
            (tmp_path / folder / f"{i}.png").write_bytes(f"{folder}{i}".encode())
    enrolled = {hashlib.sha256(b"b3").hexdigest()}
    stream = {"folders": [str(tmp_path / "a"), str(tmp_path / "b")],
              "pattern": "*.png"}

    paths = stream_paths(stream, enrolled, seed=0)

    names = [f"{path.parent.name}{path.stem}" for path in paths]
    assert sorted(names) == sorted(f"{f}{i}" for f in "ab" for i in range(6)
                                   if f"{f}{i}" != "b3")
    assert names != sorted(names)
    assert paths == stream_paths(stream, enrolled, seed=0)


def test_each_stream_with_its_window_sizes_and_the_summary():
    """
    Stream s of 20 inspections cut in windows of 20 and of 5; stream t of
    10 with the default size, 20, gives no window. The summary counts the
    windows per size and the share with an alarm; any alarm is the union
    of the signals.
    """
    rng = np.random.default_rng(0)
    log = pd.DataFrame({
        "stream": ["s"] * 20 + ["t"] * 10, "product": "toy", "version": 1,
        "decision": "ok", "score": rng.normal(0, 1, 30),
        "median_distance": rng.normal(0, 1, 30),
        "embedding": list(rng.normal(0, 1, (30, 4))),
    })
    log.loc[15:19, "score"] += 5  # the last window of 5 of s
    references = {("toy", 1): log.iloc[:10][["score", "median_distance",
                                             "embedding"]]}
    monitoring = {"window": 20, "alpha": 0.01, "permutations": 200, "seed": 0,
                  "exact_splits": 0}
    streams = {"s": {"windows": [20, 5]}, "t": {}}

    windows = monitor_streams(log, references, streams, monitoring)
    summary = summarize(windows)

    assert windows[["stream", "window_size"]].values.tolist() == [
        ["s", 20]] + [["s", 5]] * 4
    assert summary[["stream", "window_size", "windows"]].values.tolist() == [
        ["s", 20, 1], ["s", 5, 4]]
    by_size = summary.set_index("window_size")
    assert by_size.loc[5, "alarm_score"] == pytest.approx(0.25)
    assert by_size.loc[5, "alarm_any"] >= by_size.loc[5, "alarm_score"]
    assert by_size.loc[5, "ok_rate"] == 1.0
