
import json
from dataclasses import asdict

import pytest

from quantumshield.benchmarks.comparison import (
    _percentage_change,
    compare_experiments,
)
from quantumshield.benchmarks.environment import EnvironmentMetadata
from quantumshield.benchmarks.models import (
    BatchCpuSample,
    BenchmarkSample,
    ExperimentConfiguration,
)
from quantumshield.metrics.cpu_statistics import (
    calculate_cpu_batch_statistics,
)
from quantumshield.metrics.statistics import calculate_statistics


def _create_report(
    statistics: dict,
    *,
    processor: str = "Test CPU",
    python_version: str = "3.12.10",
    iterations: int = 100,
) -> dict:
    """Create a minimal benchmark report for comparison tests."""

    return {
        "experiment_id": "test-experiment",
        "warmup_runs": 5,
        "iterations": iterations,
        "environment": {
            "liboqs_version": "0.16.0",
            "implementation": "cpython",
            "operating_system": "Windows",
            "operating_system_release": "10",
            "machine_architecture": "AMD64",
            "processor": processor,
            "quantumshield_version": "0.1.0",
            "python_version": python_version,
            "cpu_count": 2,
        },
        "statistics": statistics,
    }


def _create_full_report() -> dict:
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
        processor="Test CPU",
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

    return {
        "experiment_id": "test-experiment",
        "started_at": "2026-12-08T18:19:02.457863+00:00",
        "completed_at": "2026-12-08T18:20:22.137585+00:00",
        "warmup_runs": 2,
        "iterations": 2,
        "environment": asdict(environment),
        "configuration": asdict(configuration),
        "samples": [asdict(sample) for sample in samples],
        "statistics": {
            "ML-KEM-768:keygen": asdict(
                calculate_statistics(samples)
            )
        },
        "batch_cpu_samples": [
            asdict(sample) for sample in batch_cpu_samples
        ],
        "cpu_statistics": {
            "ML-KEM-768:keygen": asdict(
                calculate_cpu_batch_statistics(batch_cpu_samples)
            )
        },
    }


def _write_report(tmp_path, filename: str, report: dict):
    """Write a report to a temporary JSON file."""

    path = tmp_path / filename
    path.write_text(
        json.dumps(report),
        encoding="utf-8",
    )
    return path


def test_comparison_calculates_latency_changes(tmp_path):
    reference = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1000,
                "p95_ns": 1500,
            }
        }
    )

    candidate = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1200,
                "p95_ns": 1800,
            }
        }
    )

    reference_path = _write_report(
        tmp_path,
        "reference.json",
        reference,
    )
    candidate_path = _write_report(
        tmp_path,
        "candidate.json",
        candidate,
    )

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is True
    assert len(result.operations) == 1

    operation = result.operations[0]

    assert operation.operation == "ML-KEM-768:keygen"
    assert operation.reference_median_ns == 1000
    assert operation.candidate_median_ns == 1200
    assert operation.median_change_percent == pytest.approx(20.0)
    assert operation.reference_p95_ns == 1500
    assert operation.candidate_p95_ns == 1800
    assert operation.p95_change_percent == pytest.approx(20.0)


def test_comparison_ignores_legacy_cpu_metrics(tmp_path):
    reference = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1000,
                "p95_ns": 1500,
                "cpu_median_ns": 0,
                "cpu_p95_ns": 15625000,
            }
        }
    )

    candidate = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1100,
                "p95_ns": 1600,
                "cpu_median_ns": 203125000,
                "cpu_p95_ns": 235156250,
            }
        }
    )

    reference_path = _write_report(
        tmp_path,
        "reference.json",
        reference,
    )
    candidate_path = _write_report(
        tmp_path,
        "candidate.json",
        candidate,
    )

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is True
    assert len(result.operations) == 1
    assert result.operations[0].median_change_percent == pytest.approx(10.0)
    assert result.operations[0].p95_change_percent == pytest.approx(
        (100 / 1500) * 100
    )


def test_comparison_handles_reports_without_cpu_metrics(tmp_path):
    reference = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1000,
                "p95_ns": 1500,
            }
        }
    )

    candidate = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 900,
                "p95_ns": 1400,
            }
        }
    )

    reference_path = _write_report(
        tmp_path,
        "reference.json",
        reference,
    )
    candidate_path = _write_report(
        tmp_path,
        "candidate.json",
        candidate,
    )

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is True
    assert len(result.operations) == 1
    assert result.operations[0].median_change_percent == pytest.approx(-10.0)


def test_comparison_rejects_different_operations(tmp_path):
    reference = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1000,
                "p95_ns": 1500,
            }
        }
    )

    candidate = _create_report(
        {
            "ML-DSA-65:sign": {
                "median_ns": 2000,
                "p95_ns": 2500,
            }
        }
    )

    reference_path = _write_report(
        tmp_path,
        "reference.json",
        reference,
    )
    candidate_path = _write_report(
        tmp_path,
        "candidate.json",
        candidate,
    )

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is False
    assert result.operations == ()


def test_comparison_preserves_compatibility_warnings(tmp_path):
    reference = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1000,
                "p95_ns": 1500,
            }
        }
    )

    candidate = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1100,
                "p95_ns": 1600,
            }
        },
        python_version="3.12.11",
        iterations=200,
    )

    reference_path = _write_report(
        tmp_path,
        "reference.json",
        reference,
    )
    candidate_path = _write_report(
        tmp_path,
        "candidate.json",
        candidate,
    )

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is True
    assert len(result.compatibility.warnings) == 2


def test_comparison_blocks_incompatible_environment(tmp_path):
    reference = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1000,
                "p95_ns": 1500,
            }
        }
    )

    candidate = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1100,
                "p95_ns": 1600,
            }
        },
        processor="Different CPU",
    )

    reference_path = _write_report(
        tmp_path,
        "reference.json",
        reference,
    )
    candidate_path = _write_report(
        tmp_path,
        "candidate.json",
        candidate,
    )

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is False
    assert result.operations == ()
    assert any(
        "processor" in issue
        for issue in result.compatibility.blocking_issues
    )


def test_comparison_accepts_two_valid_full_reports(tmp_path):
    reference = _create_full_report()
    candidate = _create_full_report()

    reference_path = _write_report(
        tmp_path,
        "reference.json",
        reference,
    )
    candidate_path = _write_report(
        tmp_path,
        "candidate.json",
        candidate,
    )

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is True
    assert result.compatibility.blocking_issues == ()
    assert len(result.operations) == 1
    assert result.operations[0].operation == "ML-KEM-768:keygen"


def test_comparison_blocks_full_report_with_tampered_statistics(tmp_path):
    reference = _create_full_report()
    candidate = _create_full_report()

    candidate["statistics"]["ML-KEM-768:keygen"]["mean_ns"] += 100

    reference_path = _write_report(
        tmp_path,
        "reference.json",
        reference,
    )
    candidate_path = _write_report(
        tmp_path,
        "candidate.json",
        candidate,
    )

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is False
    assert result.operations == ()
    assert any(
        "Candidate report integrity" in issue
        and "mean_ns" in issue
        for issue in result.compatibility.blocking_issues
    )


def test_comparison_blocks_mixed_legacy_and_full_reports(tmp_path):
    full_report = _create_full_report()

    legacy_report = _create_report(
        {
            "ML-KEM-768:keygen": {
                "median_ns": 1100,
                "p95_ns": 1600,
            }
        },
        processor="Test CPU",
    )

    full_path = _write_report(
        tmp_path,
        "full.json",
        full_report,
    )
    legacy_path = _write_report(
        tmp_path,
        "legacy.json",
        legacy_report,
    )

    result = compare_experiments(
        full_path,
        legacy_path,
    )

    assert result.compatibility.is_comparable is False
    assert result.operations == ()
    assert any(
        "full experiment report with a legacy report" in issue
        for issue in result.compatibility.blocking_issues
    )


def test_percentage_change_rejects_zero_reference():
    with pytest.raises(ValueError):
        _percentage_change(0, 100)
