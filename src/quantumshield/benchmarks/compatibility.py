
from dataclasses import dataclass
from typing import Any

CRITICAL_ENVIRONMENT_FIELDS = (
    "liboqs_version",
    "implementation",
    "operating_system",
    "operating_system_release",
    "machine_architecture",
    "processor",
)

WARNING_ENVIRONMENT_FIELDS = (
    "quantumshield_version",
    "python_version",
    "cpu_count",
)

WARNING_CONFIGURATION_FIELDS = (
    "warmup_runs",
    "iterations",
)


@dataclass(frozen=True, slots=True)
class CompatibilityReport:
    """Describes whether two benchmark experiments are comparable."""

    is_comparable: bool
    blocking_issues: tuple[str, ...]
    warnings: tuple[str, ...]


def check_compatibility(
    reference: dict[str, Any],
    candidate: dict[str, Any],
) -> CompatibilityReport:
    """Check compatibility between two benchmark experiment reports."""

    blocking_issues: list[str] = []
    warnings: list[str] = []

    reference_statistics = reference.get("statistics", {})
    candidate_statistics = candidate.get("statistics", {})

    if reference_statistics.keys() != candidate_statistics.keys():
        blocking_issues.append(
            "Experiments contain different algorithm operations"
        )

    reference_environment = reference.get("environment", {})
    candidate_environment = candidate.get("environment", {})

    for field in CRITICAL_ENVIRONMENT_FIELDS:
        reference_value = reference_environment.get(field)
        candidate_value = candidate_environment.get(field)

        if reference_value is None or candidate_value is None:
            blocking_issues.append(
                f"Missing critical environment metadata: {field}"
            )
        elif reference_value != candidate_value:
            blocking_issues.append(
                f"Critical environment difference: {field}"
            )

    for field in WARNING_ENVIRONMENT_FIELDS:
        reference_value = reference_environment.get(field)
        candidate_value = candidate_environment.get(field)

        if reference_value != candidate_value:
            warnings.append(
                f"Environment difference: {field}"
            )

    for field in WARNING_CONFIGURATION_FIELDS:
        reference_value = reference.get(field)
        candidate_value = candidate.get(field)

        if reference_value != candidate_value:
            warnings.append(
                f"Benchmark configuration difference: {field}"
            )

    return CompatibilityReport(
        is_comparable=not blocking_issues,
        blocking_issues=tuple(blocking_issues),
        warnings=tuple(warnings),
    )
