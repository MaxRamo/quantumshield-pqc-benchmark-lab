
from dataclasses import asdict

import pytest

from quantumshield.benchmarks.environment import EnvironmentMetadata
from quantumshield.benchmarks.integrity import (
    validate_experiment_report,
)
from quantumshield.benchmarks.models import (
    BatchCpuSample,
    BenchmarkSample,
    ExperimentConfiguration,
)
from quantumshield.metrics.cpu_statistics import (
    calculate_cpu_batch_statistics,
)
from quantumshield.metrics.stability import (
    calculate_stability_statistics,
)
from quantumshield.metrics.statistics import calculate_statistics


def create_valid_report() -> dict:
    """Create a complete and internally consistent experiment report."""

    samples = [
        BenchmarkSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            duration_ns=1_000,
        ),
        BenchmarkSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            duration_ns=1_200,
        ),
    ]

    batch_cpu_samples = [
        BatchCpuSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            batch_size=10,
            repetition=1,
            cpu_duration_ns=1_000_000,
            wall_duration_ns=1_100_000,
        ),
        BatchCpuSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            batch_size=10,
            repetition=2,
            cpu_duration_ns=1_100_000,
            wall_duration_ns=1_200_000,
        ),
    ]

    environment = EnvironmentMetadata(
        quantumshield_version="0.1.0",
        python_version="3.12.10",
        implementation="cpython",
        operating_system="Windows",
        operating_system_release="10",
        machine_architecture="AMD64",
        processor="Test processor",
        cpu_count=2,
        liboqs_version="0.16.0",
    )

    configuration = ExperimentConfiguration(
        warmup_runs=2,
        iterations=2,
        initial_batch_size=10,
        target_batch_duration_ns=1_000_000_000,
        max_batch_size=100_000,
        cpu_batch_repetitions=2,
        cpu_warmup_batches=1,
        wall_clock="time.perf_counter_ns",
        cpu_clock="time.thread_time_ns",
    )

    statistics = {
        "ML-KEM-768:keygen": asdict(
            calculate_statistics(samples)
        )
    }

    cpu_statistics = {
        "ML-KEM-768:keygen": asdict(
            calculate_cpu_batch_statistics(batch_cpu_samples)
        )
    }

    return {
        "experiment_id": "6d2bfa823454451abc73a4b2d8c0d0c9",
        "started_at": "2026-12-08T18:19:02.457863+00:00",
        "completed_at": "2026-12-08T18:20:22.137585+00:00",
        "warmup_runs": 2,
        "iterations": 2,
        "environment": asdict(environment),
        "configuration": asdict(configuration),
        "samples": [asdict(sample) for sample in samples],
        "statistics": statistics,
        "batch_cpu_samples": [
            asdict(sample) for sample in batch_cpu_samples
        ],
        "cpu_statistics": cpu_statistics,
    }


def add_stability_statistics(report: dict) -> None:
    """Add correctly calculated stability statistics to a report."""

    grouped_durations: dict[str, list[int]] = {}

    for sample in report["samples"]:
        key = f"{sample['algorithm']}:{sample['operation']}"
        grouped_durations.setdefault(key, []).append(
            sample["duration_ns"]
        )

    report["stability_statistics"] = {
        key: asdict(calculate_stability_statistics(durations))
        for key, durations in grouped_durations.items()
    }


def test_valid_experiment_report_passes_integrity_validation() -> None:
    report = create_valid_report()

    result = validate_experiment_report(report)

    assert result.is_valid
    assert result.errors == ()
    assert result.warnings == ()


def test_integrity_validation_accepts_legacy_report_without_stability() -> None:
    report = create_valid_report()
    add_stability_statistics(report)

    del report["stability_statistics"]

    result = validate_experiment_report(report)

    assert result.is_valid
    assert result.errors == ()
    assert result.warnings == ()


def test_integrity_validation_accepts_valid_stability_statistics() -> None:
    report = create_valid_report()
    add_stability_statistics(report)

    result = validate_experiment_report(report)

    assert result.is_valid
    assert result.errors == ()


def test_integrity_validation_rejects_inconsistent_stability_statistics(
) -> None:
    report = create_valid_report()
    add_stability_statistics(report)

    report["stability_statistics"][
        "ML-KEM-768:keygen"
    ]["coefficient_variation_percent"] += 1

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert any(
        "coefficient_variation_percent" in error
        for error in result.errors
    )


def test_integrity_validation_rejects_missing_stability_statistics_group(
) -> None:
    report = create_valid_report()
    add_stability_statistics(report)

    report["stability_statistics"] = {}

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert (
        "Stability statistics groups do not match sample groups"
        in result.errors
    )


def test_integrity_validation_rejects_invalid_stability_statistics_type(
) -> None:
    report = create_valid_report()
    report["stability_statistics"] = []

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert "Stability statistics must be an object" in result.errors


def test_integrity_validation_rejects_missing_environment_metadata() -> None:
    report = create_valid_report()
    del report["environment"]["processor"]

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


def test_integrity_validation_rejects_configuration_mismatch() -> None:
    report = create_valid_report()
    report["iterations"] = 100

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


def test_integrity_validation_rejects_invalid_timestamps() -> None:
    report = create_valid_report()
    report["completed_at"] = "invalid-timestamp"

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


def test_integrity_validation_rejects_reversed_timestamps() -> None:
    report = create_valid_report()
    report["started_at"] = "2026-12-08T19:00:00+00:00"
    report["completed_at"] = "2026-12-08T18:00:00+00:00"

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


def test_integrity_validation_rejects_empty_samples() -> None:
    report = create_valid_report()
    report["samples"] = []

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


def test_integrity_validation_rejects_inconsistent_statistics() -> None:
    report = create_valid_report()
    report["statistics"]["ML-KEM-768:keygen"]["mean_ns"] += 100

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


def test_integrity_validation_rejects_missing_statistics_group() -> None:
    report = create_valid_report()
    report["statistics"] = {}

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


def test_integrity_validation_rejects_missing_cpu_repetition() -> None:
    report = create_valid_report()
    report["batch_cpu_samples"].pop()

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


def test_integrity_validation_rejects_inconsistent_cpu_statistics() -> None:
    report = create_valid_report()
    report["cpu_statistics"][
        "ML-KEM-768:keygen"
    ]["cpu_mean_ns_per_operation"] += 100

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


def test_integrity_validation_rejects_missing_cpu_statistics_group() -> None:
    report = create_valid_report()
    report["cpu_statistics"] = {}

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", ""),
        ("experiment_id", "../invalid"),
        ("experiment_id", "invalid identifier"),
    ],
)
def test_integrity_validation_rejects_invalid_experiment_identifier(
    field: str,
    value: str,
) -> None:
    report = create_valid_report()
    report[field] = value

    result = validate_experiment_report(report)

    assert not result.is_valid
    assert result.errors
