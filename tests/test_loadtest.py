"""
Tests of the load test summary (tcc.loadtest): the numbers that go to the
monograph come from it.
"""

import pandas as pd
import pytest

from tcc.loadtest import summarize


def test_summary_per_group_with_throughput_over_the_wall_time():
    """
    Two groups: 1 to 100 ms with one client in 10 s, and 4 requests of
    200 ms with 4 clients in 0.2 s. Percentiles by linear interpolation;
    throughput is requests over wall time, not over the summed latencies
    (which would hide the concurrency). Server stage times by median.
    """
    sequential = pd.DataFrame({
        "scenario": "sequential", "product": "bottle", "heatmap": False,
        "concurrency": 1, "latency_ms": range(1, 101),
        "server_features_ms": [10.0] * 99 + [1000.0],
    })
    concurrent = pd.DataFrame({
        "scenario": "concurrent", "product": "bottle", "heatmap": False,
        "concurrency": 4, "latency_ms": [200.0] * 4,
        "server_features_ms": [20.0] * 4,
    })
    walls = {("sequential", "bottle", False, 1): 10.0,
             ("concurrent", "bottle", False, 4): 0.2}

    summary = summarize(pd.concat([sequential, concurrent]), walls)

    first, second = summary.to_dict("records")
    assert (first["scenario"], first["n"]) == ("sequential", 100)
    assert first["p50_ms"] == pytest.approx(50.5)
    assert first["p95_ms"] == pytest.approx(95.05)
    assert first["p99_ms"] == pytest.approx(99.01)
    assert first["max_ms"] == 100
    assert first["wall_s"] == 10.0
    assert first["throughput_per_s"] == pytest.approx(10.0)
    assert first["server_features_ms"] == 10.0
    assert (second["concurrency"], second["n"]) == (4, 4)
    assert second["throughput_per_s"] == pytest.approx(20.0)
