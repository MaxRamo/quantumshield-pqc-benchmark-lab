
import pytest

from quantumshield.benchmarks.models import BatchCpuSample
from quantumshield.metrics.cpu_statistics import (
    calculate_cpu_batch_statistics,
)


def create_sample(
    repetition: int,
    batch_size: int = 1000,
    cpu_duration_ns: int = 100_000,
    wall_duration_ns: int = 120_000,
    algorithm: str = "ML-KEM-768",
    operation: str = "keygen",
) -> BatchCpuSample:
    return BatchCpuSample(
        operation=operation,
        algorithm=algorithm,
        batch_size=batch_size,
        repetition=repetition,
        cpu_duration_ns=cpu_duration_ns,
        wall_duration_ns=wall_duration_ns,
    )


def test_calculate_cpu_batch_statistics() -> None:
    samples = [
        create_sample(1, cpu_duration_ns=100_000, wall_duration_ns=120_000),
        create_sample(2, cpu_duration_ns=200_000, wall_duration_ns=240_000),
        create_sample(3, cpu_duration_ns=300_000, wall_duration_ns=360_000),
        create_sample(4, cpu_duration_ns=400_000, wall_duration_ns=480_000),
        create_sample(5, cpu_duration_ns=500_000, wall_duration_ns=600_000),
    ]

    result = calculate_cpu_batch_statistics(samples)

    assert result.algorithm == "ML-KEM-768"
    assert result.operation == "keygen"
    assert result.sample_count == 5

    assert result.batch_size_minimum == 1000
    assert result.batch_size_maximum == 1000
    assert result.batch_size_mean == 1000

    assert result.cpu_mean_ns_per_operation == 300
    assert result.cpu_median_ns_per_operation == 300
    assert result.cpu_stddev_ns_per_operation == pytest.approx(
        158.113883
    )
    assert result.cpu_p95_ns_per_operation == 480
    assert result.cpu_p99_ns_per_operation == pytest.approx(496)

    assert result.wall_mean_ns_per_operation == 360
    assert result.wall_median_ns_per_operation == 360
    assert result.wall_p95_ns_per_operation == 576
    assert result.wall_p99_ns_per_operation == pytest.approx(595.2)


def test_calculate_cpu_batch_statistics_normalizes_different_batch_sizes():
    samples = [
        create_sample(
            1,
            batch_size=100,
            cpu_duration_ns=100_000,
            wall_duration_ns=120_000,
        ),
        create_sample(
            2,
            batch_size=200,
            cpu_duration_ns=400_000,
            wall_duration_ns=480_000,
        ),
    ]

    result = calculate_cpu_batch_statistics(samples)

    assert result.batch_size_minimum == 100
    assert result.batch_size_maximum == 200
    assert result.batch_size_mean == 150

    assert result.cpu_mean_ns_per_operation == 1500
    assert result.wall_mean_ns_per_operation == 1800


def test_calculate_cpu_batch_statistics_with_one_sample():
    result = calculate_cpu_batch_statistics([create_sample(1)])

    assert result.sample_count == 1
    assert result.cpu_stddev_ns_per_operation == 0.0


def test_calculate_cpu_batch_statistics_rejects_empty_samples():
    with pytest.raises(ValueError, match="without samples"):
        calculate_cpu_batch_statistics([])


def test_calculate_cpu_batch_statistics_rejects_mixed_algorithms():
    samples = [
        create_sample(1, algorithm="ML-KEM-768"),
        create_sample(2, algorithm="ML-KEM-512"),
    ]

    with pytest.raises(ValueError, match="same algorithm"):
        calculate_cpu_batch_statistics(samples)


def test_calculate_cpu_batch_statistics_rejects_mixed_operations():
    samples = [
        create_sample(1, operation="keygen"),
        create_sample(2, operation="encapsulation"),
    ]

    with pytest.raises(ValueError, match="same operation"):
        calculate_cpu_batch_statistics(samples)
