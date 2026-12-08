from dataclasses import asdict

from test_integrity import create_valid_report

from quantumshield.benchmarks.integrity import validate_experiment_report
from quantumshield.benchmarks.models import BenchmarkSample
from quantumshield.metrics.confidence_intervals import (
    calculate_median_confidence_interval,
)
from quantumshield.metrics.statistics import calculate_statistics


def add_valid_confidence_intervals(report: dict) -> None:
    """Add correctly calculated confidence intervals to a report."""

    grouped_samples: dict[str, list[dict]] = {}

    for sample in report["samples"]:
        key = f"{sample['algorithm']}:{sample['operation']}"
        grouped_samples.setdefault(key, []).append(sample)

    intervals = {}

    for key, samples in grouped_samples.items():
        first_sample = samples[0]

        wall_interval = calculate_median_confidence_interval(
            [sample["duration_ns"] for sample in samples],
            algorithm=first_sample["algorithm"],
            operation=first_sample["operation"],
            metric="wall_time_ns",
        )

        intervals[f"{key}:wall_time_ns"] = asdict(wall_interval)

        cpu_durations = [
            sample["cpu_duration_ns"]
            for sample in samples
            if sample["cpu_duration_ns"] is not None
        ]

        if cpu_durations and len(cpu_durations) == len(samples):
            cpu_interval = calculate_median_confidence_interval(
                cpu_durations,
                algorithm=first_sample["algorithm"],
                operation=first_sample["operation"],
                metric="cpu_time_ns",
            )

            intervals[f"{key}:cpu_time_ns"] = asdict(cpu_interval)

    report["confidence_intervals"] = intervals


def test_integrity_accepts_valid_confidence_intervals() -> None:
    report = create_valid_report()
    add_valid_confidence_intervals(report)

    result = validate_experiment_report(report)

    assert result.is_valid
    assert result.errors == ()


def test_integrity_accepts_legacy_report_without_confidence_intervals() -> None:
    report = create_valid_report()

    result = validate_experiment_report(report)

    assert result.is_valid
    assert result.errors == ()


def test_integrity_rejects_missing_confidence_interval_group() -> None:
    report = create_valid_report()
    add_valid_confidence_intervals(report)
    report["confidence_intervals"] = {}

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert (
        "Confidence interval groups do not match expected sample metrics"
        in result.errors
    )


def test_integrity_rejects_unexpected_confidence_interval_group() -> None:
    report = create_valid_report()
    add_valid_confidence_intervals(report)

    report["confidence_intervals"]["unexpected:wall_time_ns"] = (
        report["confidence_intervals"]["ML-KEM-768:keygen:wall_time_ns"]
    )

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert (
        "Confidence interval groups do not match expected sample metrics"
        in result.errors
    )


def test_integrity_rejects_modified_confidence_interval_metadata() -> None:
    report = create_valid_report()
    add_valid_confidence_intervals(report)

    report["confidence_intervals"][
        "ML-KEM-768:keygen:wall_time_ns"
    ]["maximum_achievable_confidence"] = 0.6

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert any(
        "maximum_achievable_confidence" in error
        for error in result.errors
    )


def test_integrity_rejects_invalid_confidence_interval_type() -> None:
    report = create_valid_report()
    report["confidence_intervals"] = []

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert "Confidence intervals must be an object" in result.errors


def test_integrity_rejects_missing_confidence_interval_field() -> None:
    report = create_valid_report()
    add_valid_confidence_intervals(report)

    del report["confidence_intervals"][
        "ML-KEM-768:keygen:wall_time_ns"
    ]["method"]

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert any(
        "method" in error
        for error in result.errors
    )


def test_integrity_validates_cpu_confidence_interval_when_available() -> None:
    report = create_valid_report()

    for index, sample in enumerate(report["samples"]):
        sample["cpu_duration_ns"] = (index + 1) * 100

    benchmark_samples = [
        BenchmarkSample(**sample)
        for sample in report["samples"]
    ]

    report["statistics"]["ML-KEM-768:keygen"] = asdict(
        calculate_statistics(benchmark_samples)
    )

    add_valid_confidence_intervals(report)

    result = validate_experiment_report(report)

    assert result.is_valid
    assert "ML-KEM-768:keygen:cpu_time_ns" in report["confidence_intervals"]