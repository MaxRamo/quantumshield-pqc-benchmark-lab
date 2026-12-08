
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quantumshield.benchmarks.compatibility import (
    CompatibilityReport,
    check_compatibility,
)
from quantumshield.benchmarks.integrity import validate_experiment_report

FULL_REPORT_FIELDS = (
    "started_at",
    "completed_at",
    "configuration",
    "samples",
    "batch_cpu_samples",
    "cpu_statistics",
)


@dataclass(frozen=True, slots=True)
class OperationComparison:
    """Comparison of one benchmark operation across two experiments."""

    operation: str
    reference_median_ns: float
    candidate_median_ns: float
    median_change_percent: float
    reference_p95_ns: float
    candidate_p95_ns: float
    p95_change_percent: float


@dataclass(frozen=True, slots=True)
class ExperimentComparison:
    """Complete comparison result between two benchmark experiments."""

    compatibility: CompatibilityReport
    operations: tuple[OperationComparison, ...]


def _load_report(path: Path) -> dict[str, Any]:
    """Load an experiment report from a JSON file."""

    with path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    if not isinstance(report, dict):
        raise TypeError("Experiment report must be a JSON object")

    return report


def _percentage_change(reference: float, candidate: float) -> float:
    """Calculate percentage change relative to a reference value."""

    if reference <= 0:
        raise ValueError("Reference value must be greater than zero")

    return ((candidate - reference) / reference) * 100


def _is_full_report(report: dict[str, Any]) -> bool:
    """Identify reports that use the complete experiment format."""

    return any(field in report for field in FULL_REPORT_FIELDS)


def _build_integrity_compatibility(
    compatibility: CompatibilityReport,
    reference: dict[str, Any],
    candidate: dict[str, Any],
) -> CompatibilityReport:
    """Combine compatibility and integrity validation results."""

    reference_is_full = _is_full_report(reference)
    candidate_is_full = _is_full_report(candidate)

    blocking_issues = list(compatibility.blocking_issues)

    if reference_is_full != candidate_is_full:
        blocking_issues.append(
            "Cannot compare a full experiment report with a legacy report"
        )

    elif reference_is_full and candidate_is_full:
        reference_integrity = validate_experiment_report(reference)
        candidate_integrity = validate_experiment_report(candidate)

        for error in reference_integrity.errors:
            blocking_issues.append(
                f"Reference report integrity: {error}"
            )

        for error in candidate_integrity.errors:
            blocking_issues.append(
                f"Candidate report integrity: {error}"
            )

    return CompatibilityReport(
        is_comparable=not blocking_issues,
        blocking_issues=tuple(blocking_issues),
        warnings=compatibility.warnings,
    )


def _find_zero_reference_metrics(
    reference_statistics: dict[str, Any],
) -> tuple[str, ...]:
    """Find reference metrics that cannot be used for percentage changes."""

    issues = []

    for operation in sorted(reference_statistics):
        operation_statistics = reference_statistics[operation]

        for metric in ("median_ns", "p95_ns"):
            if operation_statistics[metric] <= 0:
                issues.append(
                    f"Cannot calculate percentage change for {operation}: "
                    f"reference {metric} must be greater than zero"
                )

    return tuple(issues)


def compare_experiments(
    reference_path: Path,
    candidate_path: Path,
) -> ExperimentComparison:
    """Compare two compatible and internally consistent experiments."""

    reference = _load_report(reference_path)
    candidate = _load_report(candidate_path)

    compatibility = check_compatibility(reference, candidate)

    compatibility = _build_integrity_compatibility(
        compatibility,
        reference,
        candidate,
    )

    if not compatibility.is_comparable:
        return ExperimentComparison(
            compatibility=compatibility,
            operations=(),
        )

    reference_statistics = reference["statistics"]
    candidate_statistics = candidate["statistics"]

    zero_reference_issues = _find_zero_reference_metrics(
        reference_statistics
    )

    if zero_reference_issues:
        compatibility = CompatibilityReport(
            is_comparable=False,
            blocking_issues=(
                *compatibility.blocking_issues,
                *zero_reference_issues,
            ),
            warnings=compatibility.warnings,
        )

        return ExperimentComparison(
            compatibility=compatibility,
            operations=(),
        )

    comparisons = []

    for operation in sorted(reference_statistics):
        reference_data = reference_statistics[operation]
        candidate_data = candidate_statistics[operation]

        reference_median = reference_data["median_ns"]
        candidate_median = candidate_data["median_ns"]
        reference_p95 = reference_data["p95_ns"]
        candidate_p95 = candidate_data["p95_ns"]

        comparisons.append(
            OperationComparison(
                operation=operation,
                reference_median_ns=reference_median,
                candidate_median_ns=candidate_median,
                median_change_percent=_percentage_change(
                    reference_median,
                    candidate_median,
                ),
                reference_p95_ns=reference_p95,
                candidate_p95_ns=candidate_p95,
                p95_change_percent=_percentage_change(
                    reference_p95,
                    candidate_p95,
                ),
            )
        )

    return ExperimentComparison(
        compatibility=compatibility,
        operations=tuple(comparisons),
    )
