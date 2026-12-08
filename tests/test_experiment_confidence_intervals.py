
import pytest

from quantumshield.benchmarks.experiment import (
    _calculate_confidence_intervals,
)
from quantumshield.benchmarks.models import BenchmarkSample


def build_samples(
    cpu_durations: list[int | None],
) -> list[BenchmarkSample]:
    """Build benchmark samples for confidence interval tests."""

    return [
        BenchmarkSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            duration_ns=(index + 1) * 100,
            cpu_duration_ns=cpu_duration,
        )
        for index, cpu_duration in enumerate(cpu_durations)
    ]


def test_calculates_wall_and_cpu_confidence_intervals() -> None:
    samples = build_samples([10, 20, 30, 40, 50, 60])

    result = _calculate_confidence_intervals(
        {"ML-KEM-768:keygen": samples}
    )

    wall_interval = result["ML-KEM-768:keygen:wall_time_ns"]
    cpu_interval = result["ML-KEM-768:keygen:cpu_time_ns"]

    assert wall_interval.metric == "wall_time_ns"
    assert wall_interval.status == "calculated"
    assert wall_interval.sample_count == 6
    assert wall_interval.lower_bound_ns == 100
    assert wall_interval.upper_bound_ns == 600

    assert cpu_interval.metric == "cpu_time_ns"
    assert cpu_interval.status == "calculated"
    assert cpu_interval.sample_count == 6
    assert cpu_interval.lower_bound_ns == 10
    assert cpu_interval.upper_bound_ns == 60


def test_omits_cpu_interval_when_cpu_measurements_are_unavailable() -> None:
    samples = build_samples([None, None, None, None, None, None])

    result = _calculate_confidence_intervals(
        {"ML-KEM-768:keygen": samples}
    )

    assert "ML-KEM-768:keygen:wall_time_ns" in result
    assert "ML-KEM-768:keygen:cpu_time_ns" not in result


def test_rejects_partially_measured_cpu_samples() -> None:
    samples = build_samples([10, 20, None, 40, 50, 60])

    with pytest.raises(
        ValueError,
        match="partially measured samples",
    ):
        _calculate_confidence_intervals(
            {"ML-KEM-768:keygen": samples}
        )
