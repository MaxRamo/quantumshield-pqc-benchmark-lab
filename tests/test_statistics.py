
import pytest

from quantumshield.benchmarks.models import BenchmarkSample
from quantumshield.metrics.statistics import (
    calculate_statistics,
    percentile,
)


def test_percentile_calculations() -> None:
    values = [10, 20, 30, 40, 50]

    assert percentile(values, 0) == 10
    assert percentile(values, 25) == 20
    assert percentile(values, 50) == 30
    assert percentile(values, 95) == 48
    assert percentile(values, 99) == pytest.approx(49.6)
    assert percentile(values, 100) == 50


def test_percentile_rejects_empty_values() -> None:
    with pytest.raises(ValueError):
        percentile([], 95)


@pytest.mark.parametrize("rank", [-1, 101])
def test_percentile_rejects_invalid_rank(rank: float) -> None:
    with pytest.raises(ValueError):
        percentile([10, 20, 30], rank)


def test_calculate_statistics() -> None:
    samples = [
        BenchmarkSample("keygen", "ML-KEM-768", duration)
        for duration in [10, 20, 30, 40, 50]
    ]

    result = calculate_statistics(samples)

    assert result.sample_count == 5
    assert result.minimum_ns == 10
    assert result.maximum_ns == 50
    assert result.mean_ns == 30
    assert result.median_ns == 30
    assert result.p95_ns == 48
    assert result.p99_ns == pytest.approx(49.6)

    assert result.cpu_minimum_ns is None
    assert result.cpu_median_ns is None


def test_calculate_cpu_statistics() -> None:
    samples = [
        BenchmarkSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            duration_ns=duration,
            cpu_duration_ns=cpu_duration,
        )
        for duration, cpu_duration in [
            (100, 80),
            (200, 160),
            (300, 240),
            (400, 320),
            (500, 400),
        ]
    ]

    result = calculate_statistics(samples)

    assert result.sample_count == 5
    assert result.minimum_ns == 100
    assert result.median_ns == 300
    assert result.cpu_minimum_ns == 80
    assert result.cpu_maximum_ns == 400
    assert result.cpu_mean_ns == 240
    assert result.cpu_median_ns == 240
    assert result.cpu_p95_ns == 384
    assert result.cpu_p99_ns == pytest.approx(396.8)


def test_calculate_statistics_rejects_partial_cpu_measurements() -> None:
    samples = [
        BenchmarkSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            duration_ns=100,
            cpu_duration_ns=80,
        ),
        BenchmarkSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            duration_ns=200,
        ),
    ]

    with pytest.raises(ValueError, match="partially measured samples"):
        calculate_statistics(samples)


def test_calculate_statistics_rejects_empty_samples() -> None:
    with pytest.raises(ValueError):
        calculate_statistics([])
