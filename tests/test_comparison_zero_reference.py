
import json

import pytest

from quantumshield.benchmarks.comparison import compare_experiments


def _create_report(
    median_ns: float,
    p95_ns: float,
) -> dict:
    """Create a minimal legacy experiment report."""

    return {
        "experiment_id": "experiment-001",
        "warmup_runs": 2,
        "iterations": 10,
        "environment": {
            "liboqs_version": "0.16.0",
            "implementation": "CPython",
            "operating_system": "Windows",
            "operating_system_release": "10",
            "machine_architecture": "AMD64",
            "processor": "Test CPU",
        },
        "statistics": {
            "ML-KEM-768:keygen": {
                "median_ns": median_ns,
                "p95_ns": p95_ns,
            }
        },
    }


def _write_report(path, report: dict) -> None:
    """Write a report to a JSON file."""

    path.write_text(
        json.dumps(report),
        encoding="utf-8",
    )


@pytest.mark.parametrize("metric", ("median_ns", "p95_ns"))
def test_comparison_blocks_zero_reference_metrics(
    tmp_path,
    metric: str,
) -> None:
    """Reject percentage comparisons with zero reference metrics."""

    reference_values = {
        "median_ns": 1000,
        "p95_ns": 1500,
    }
    reference_values[metric] = 0

    reference = _create_report(**reference_values)

    candidate = _create_report(
        median_ns=1200,
        p95_ns=1800,
    )

    reference_path = tmp_path / "reference.json"
    candidate_path = tmp_path / "candidate.json"

    _write_report(reference_path, reference)
    _write_report(candidate_path, candidate)

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is False
    assert result.operations == ()
    assert any(
        f"reference {metric} must be greater than zero" in issue
        for issue in result.compatibility.blocking_issues
    )


def test_comparison_accepts_zero_candidate_metrics(
    tmp_path,
) -> None:
    """Allow zero candidate metrics when the reference is positive."""

    reference = _create_report(
        median_ns=1000,
        p95_ns=1500,
    )

    candidate = _create_report(
        median_ns=0,
        p95_ns=0,
    )

    reference_path = tmp_path / "reference.json"
    candidate_path = tmp_path / "candidate.json"

    _write_report(reference_path, reference)
    _write_report(candidate_path, candidate)

    result = compare_experiments(
        reference_path,
        candidate_path,
    )

    assert result.compatibility.is_comparable is True
    assert len(result.operations) == 1
    assert result.operations[0].median_change_percent == -100
    assert result.operations[0].p95_change_percent == -100
