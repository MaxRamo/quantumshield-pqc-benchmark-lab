import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any

from quantumshield.benchmarks.models import (
    BatchCpuSample,
    BenchmarkSample,
    ExperimentConfiguration,
)
from quantumshield.metrics.confidence_intervals import (
    calculate_median_confidence_interval,
)
from quantumshield.metrics.cpu_statistics import (
    calculate_cpu_batch_statistics,
)
from quantumshield.metrics.stability import (
    calculate_stability_statistics,
)
from quantumshield.metrics.statistics import calculate_statistics


@dataclass(frozen=True, slots=True)
class ExperimentIntegrityReport:
    """Describes the integrity validation result of an experiment."""

    is_valid: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]


def _is_integer(value: Any) -> bool:
    """Check whether a value is an integer but not a boolean."""

    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    """Check whether a value is a finite numeric value."""

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _parse_timestamp(
    value: Any,
    field_name: str,
    errors: list[str],
) -> datetime | None:
    """Parse an ISO 8601 timestamp."""

    if not isinstance(value, str) or not value.strip():
        errors.append(f"{field_name} must be a non-empty ISO 8601 string")
        return None

    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        errors.append(f"{field_name} is not a valid ISO 8601 timestamp")
        return None

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        errors.append(f"{field_name} must include a timezone")
        return None

    return timestamp


def _validate_identity(
    report: dict[str, Any],
    errors: list[str],
) -> None:
    """Validate experiment identity and timestamps."""

    experiment_id = report.get("experiment_id")

    if (
        not isinstance(experiment_id, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_id)
    ):
        errors.append("Experiment identifier is invalid")

    started_at = _parse_timestamp(
        report.get("started_at"),
        "started_at",
        errors,
    )
    completed_at = _parse_timestamp(
        report.get("completed_at"),
        "completed_at",
        errors,
    )

    if (
        started_at is not None
        and completed_at is not None
        and completed_at < started_at
    ):
        errors.append("Completion timestamp precedes start timestamp")


def _validate_configuration(
    report: dict[str, Any],
    errors: list[str],
) -> ExperimentConfiguration | None:
    """Validate experiment configuration and duplicated top-level values."""

    configuration_data = report.get("configuration")

    if not isinstance(configuration_data, dict):
        errors.append("Configuration must be an object")
        return None

    required_fields = (
        "warmup_runs",
        "iterations",
        "initial_batch_size",
        "target_batch_duration_ns",
        "max_batch_size",
        "cpu_batch_repetitions",
        "cpu_warmup_batches",
        "wall_clock",
        "cpu_clock",
    )

    for field_name in required_fields:
        if field_name not in configuration_data:
            errors.append(f"Configuration is missing field: {field_name}")

    integer_fields = (
        "warmup_runs",
        "iterations",
        "initial_batch_size",
        "target_batch_duration_ns",
        "max_batch_size",
        "cpu_batch_repetitions",
        "cpu_warmup_batches",
    )

    for field_name in integer_fields:
        value = configuration_data.get(field_name)

        if not _is_integer(value):
            errors.append(
                f"Configuration field {field_name} must be an integer"
            )

    for field_name in ("wall_clock", "cpu_clock"):
        value = configuration_data.get(field_name)

        if not isinstance(value, str) or not value.strip():
            errors.append(
                f"Configuration field {field_name} must be a non-empty string"
            )

    if any(
        not _is_integer(configuration_data.get(field_name))
        for field_name in integer_fields
    ):
        return None

    if any(
        not isinstance(configuration_data.get(field_name), str)
        or not configuration_data[field_name].strip()
        for field_name in ("wall_clock", "cpu_clock")
    ):
        return None

    try:
        configuration = ExperimentConfiguration(**configuration_data)
    except (TypeError, ValueError):
        errors.append("Experiment configuration is invalid")
        return None

    for field_name in ("warmup_runs", "iterations"):
        top_level_value = report.get(field_name)

        if not _is_integer(top_level_value):
            errors.append(f"Top-level {field_name} must be an integer")
        elif top_level_value != getattr(configuration, field_name):
            errors.append(
                f"Top-level {field_name} does not match configuration"
            )

    return configuration


def _validate_environment(
    report: dict[str, Any],
    errors: list[str],
) -> None:
    """Validate required environment metadata."""

    environment = report.get("environment")

    if not isinstance(environment, dict):
        errors.append("Environment metadata must be an object")
        return

    string_fields = (
        "quantumshield_version",
        "python_version",
        "implementation",
        "operating_system",
        "operating_system_release",
        "machine_architecture",
        "processor",
        "liboqs_version",
    )

    for field_name in string_fields:
        value = environment.get(field_name)

        if not isinstance(value, str) or not value.strip():
            errors.append(
                f"Environment metadata is missing or has an invalid field: "
                f"{field_name}"
            )

    cpu_count = environment.get("cpu_count")

    if not _is_integer(cpu_count) or cpu_count < 1:
        errors.append("Environment cpu_count must be a positive integer")


def _validate_benchmark_samples(
    report: dict[str, Any],
    configuration: ExperimentConfiguration,
    errors: list[str],
) -> dict[str, list[BenchmarkSample]]:
    """Validate individual samples and group them by algorithm and operation."""

    raw_samples = report.get("samples")

    if not isinstance(raw_samples, list) or not raw_samples:
        errors.append("Samples must be a non-empty list")
        return {}

    groups: dict[str, list[BenchmarkSample]] = {}

    for index, item in enumerate(raw_samples):
        if not isinstance(item, dict):
            errors.append(f"Sample {index} must be an object")
            continue

        operation = item.get("operation")
        algorithm = item.get("algorithm")
        duration_ns = item.get("duration_ns")
        cpu_duration_ns = item.get("cpu_duration_ns")

        if not isinstance(operation, str) or not operation.strip():
            errors.append(f"Sample {index} has an invalid operation")
            continue

        if not isinstance(algorithm, str) or not algorithm.strip():
            errors.append(f"Sample {index} has an invalid algorithm")
            continue

        if not _is_integer(duration_ns) or duration_ns < 0:
            errors.append(f"Sample {index} has an invalid duration")
            continue

        if cpu_duration_ns is not None and (
            not _is_integer(cpu_duration_ns) or cpu_duration_ns < 0
        ):
            errors.append(f"Sample {index} has an invalid CPU duration")
            continue

        sample = BenchmarkSample(
            operation=operation,
            algorithm=algorithm,
            duration_ns=duration_ns,
            cpu_duration_ns=cpu_duration_ns,
        )

        key = f"{algorithm}:{operation}"
        groups.setdefault(key, []).append(sample)

    for key, samples in groups.items():
        if len(samples) != configuration.iterations:
            errors.append(
                f"Sample count for {key} does not match configured iterations"
            )

    return groups


def _validate_batch_cpu_samples(
    report: dict[str, Any],
    configuration: ExperimentConfiguration,
    errors: list[str],
) -> dict[str, list[BatchCpuSample]]:
    """Validate CPU batch samples and group them by algorithm and operation."""

    raw_samples = report.get("batch_cpu_samples")

    if not isinstance(raw_samples, list) or not raw_samples:
        errors.append("CPU batch samples must be a non-empty list")
        return {}

    groups: dict[str, list[BatchCpuSample]] = {}

    for index, item in enumerate(raw_samples):
        if not isinstance(item, dict):
            errors.append(f"CPU batch sample {index} must be an object")
            continue

        operation = item.get("operation")
        algorithm = item.get("algorithm")
        batch_size = item.get("batch_size")
        repetition = item.get("repetition")
        cpu_duration_ns = item.get("cpu_duration_ns")
        wall_duration_ns = item.get("wall_duration_ns")

        if not isinstance(operation, str) or not operation.strip():
            errors.append(
                f"CPU batch sample {index} has an invalid operation"
            )
            continue

        if not isinstance(algorithm, str) or not algorithm.strip():
            errors.append(
                f"CPU batch sample {index} has an invalid algorithm"
            )
            continue

        if (
            not _is_integer(batch_size)
            or batch_size < 1
            or batch_size > configuration.max_batch_size
        ):
            errors.append(
                f"CPU batch sample {index} has an invalid batch size"
            )
            continue

        if (
            not _is_integer(repetition)
            or repetition < 1
            or repetition > configuration.cpu_batch_repetitions
        ):
            errors.append(
                f"CPU batch sample {index} has an invalid repetition"
            )
            continue

        if not _is_integer(cpu_duration_ns) or cpu_duration_ns < 0:
            errors.append(
                f"CPU batch sample {index} has an invalid CPU duration"
            )
            continue

        if not _is_integer(wall_duration_ns) or wall_duration_ns < 0:
            errors.append(
                f"CPU batch sample {index} has an invalid wall duration"
            )
            continue

        sample = BatchCpuSample(
            operation=operation,
            algorithm=algorithm,
            batch_size=batch_size,
            repetition=repetition,
            cpu_duration_ns=cpu_duration_ns,
            wall_duration_ns=wall_duration_ns,
        )

        key = f"{algorithm}:{operation}"
        groups.setdefault(key, []).append(sample)

    for key, samples in groups.items():
        repetitions = [sample.repetition for sample in samples]
        expected_repetitions = list(
            range(1, configuration.cpu_batch_repetitions + 1)
        )

        if (
            len(samples) != configuration.cpu_batch_repetitions
            or sorted(repetitions) != expected_repetitions
        ):
            errors.append(
                f"CPU batch repetitions for {key} are inconsistent"
            )

    return groups


def _compare_statistics(
    actual: Any,
    expected: dict[str, Any],
    group_name: str,
    errors: list[str],
) -> None:
    """Compare serialized statistics with recalculated values."""

    if not isinstance(actual, dict):
        errors.append(f"Statistics for {group_name} must be an object")
        return

    for field_name, expected_value in expected.items():
        if field_name not in actual:
            errors.append(
                f"Statistics for {group_name} are missing {field_name}"
            )
            continue

        actual_value = actual[field_name]

        if expected_value is None:
            if actual_value is not None:
                errors.append(
                    f"Statistics for {group_name} have an invalid {field_name}"
                )
            continue

        if isinstance(expected_value, (str, bool)):
            if actual_value != expected_value:
                errors.append(
                    f"Statistics for {group_name} do not match {field_name}"
                )
            continue

        if not _is_finite_number(actual_value):
            errors.append(
                f"Statistics for {group_name} have an invalid {field_name}"
            )
            continue

        if not math.isclose(
            actual_value,
            expected_value,
            rel_tol=1e-9,
            abs_tol=1e-6,
        ):
            errors.append(
                f"Statistics for {group_name} do not match {field_name}"
            )


def _validate_wall_statistics(
    report: dict[str, Any],
    sample_groups: dict[str, list[BenchmarkSample]],
    errors: list[str],
) -> None:
    """Recalculate and validate wall-clock statistics."""

    raw_statistics = report.get("statistics")

    if not isinstance(raw_statistics, dict):
        errors.append("Statistics must be an object")
        return

    if set(raw_statistics) != set(sample_groups):
        errors.append("Statistics groups do not match sample groups")

    for key, samples in sample_groups.items():
        try:
            expected = asdict(calculate_statistics(samples))
        except (TypeError, ValueError):
            errors.append(f"Cannot calculate statistics for {key}")
            continue

        _compare_statistics(
            raw_statistics.get(key),
            expected,
            key,
            errors,
        )


def _validate_cpu_statistics(
    report: dict[str, Any],
    batch_groups: dict[str, list[BatchCpuSample]],
    errors: list[str],
) -> None:
    """Recalculate and validate CPU batch statistics."""

    raw_statistics = report.get("cpu_statistics")

    if not isinstance(raw_statistics, dict):
        errors.append("CPU statistics must be an object")
        return

    if set(raw_statistics) != set(batch_groups):
        errors.append("CPU statistics groups do not match CPU batch groups")

    for key, samples in batch_groups.items():
        try:
            expected = asdict(calculate_cpu_batch_statistics(samples))
        except (TypeError, ValueError):
            errors.append(f"Cannot calculate CPU statistics for {key}")
            continue

        _compare_statistics(
            raw_statistics.get(key),
            expected,
            key,
            errors,
        )


def _validate_stability_statistics(
    report: dict[str, Any],
    sample_groups: dict[str, list[BenchmarkSample]],
    errors: list[str],
) -> None:
    """Recalculate and validate stability statistics when present."""

    if "stability_statistics" not in report:
        return

    raw_statistics = report["stability_statistics"]

    if not isinstance(raw_statistics, dict):
        errors.append("Stability statistics must be an object")
        return

    if set(raw_statistics) != set(sample_groups):
        errors.append(
            "Stability statistics groups do not match sample groups"
        )

    for key, samples in sample_groups.items():
        try:
            expected = asdict(
                calculate_stability_statistics(
                    [sample.duration_ns for sample in samples]
                )
            )
        except (TypeError, ValueError):
            errors.append(f"Cannot calculate stability statistics for {key}")
            continue

        _compare_statistics(
            raw_statistics.get(key),
            expected,
            key,
            errors,
        )


def _compare_confidence_interval(
    actual: Any,
    expected: dict[str, Any],
    interval_key: str,
    errors: list[str],
) -> None:
    """Compare a serialized confidence interval with its recalculated value."""

    if not isinstance(actual, dict):
        errors.append(
            f"Confidence interval for {interval_key} must be an object"
        )
        return

    expected_fields = set(expected)
    actual_fields = set(actual)

    if actual_fields != expected_fields:
        missing_fields = expected_fields - actual_fields
        extra_fields = actual_fields - expected_fields

        if missing_fields:
            errors.append(
                f"Confidence interval for {interval_key} is missing fields: "
                f"{', '.join(sorted(missing_fields))}"
            )

        if extra_fields:
            errors.append(
                f"Confidence interval for {interval_key} has unexpected fields: "
                f"{', '.join(sorted(extra_fields))}"
            )

    for field_name, expected_value in expected.items():
        if field_name not in actual:
            continue

        actual_value = actual[field_name]

        if expected_value is None:
            if actual_value is not None:
                errors.append(
                    f"Confidence interval for {interval_key} has an invalid "
                    f"{field_name}"
                )
            continue

        if isinstance(expected_value, bool):
            if not isinstance(actual_value, bool) or actual_value != expected_value:
                errors.append(
                    f"Confidence interval for {interval_key} does not match "
                    f"{field_name}"
                )
            continue

        if isinstance(expected_value, str):
            if not isinstance(actual_value, str) or actual_value != expected_value:
                errors.append(
                    f"Confidence interval for {interval_key} does not match "
                    f"{field_name}"
                )
            continue

        if isinstance(expected_value, int):
            if not _is_integer(actual_value) or actual_value != expected_value:
                errors.append(
                    f"Confidence interval for {interval_key} does not match "
                    f"{field_name}"
                )
            continue

        if isinstance(expected_value, float):
            if not _is_finite_number(actual_value):
                errors.append(
                    f"Confidence interval for {interval_key} has an invalid "
                    f"{field_name}"
                )
                continue

            if not math.isclose(
                actual_value,
                expected_value,
                rel_tol=1e-12,
                abs_tol=1e-15,
            ):
                errors.append(
                    f"Confidence interval for {interval_key} does not match "
                    f"{field_name}"
                )


def _validate_confidence_intervals(
    report: dict[str, Any],
    sample_groups: dict[str, list[BenchmarkSample]],
    errors: list[str],
) -> None:
    """Recalculate and validate median confidence intervals when present."""

    if "confidence_intervals" not in report:
        return

    raw_intervals = report["confidence_intervals"]

    if not isinstance(raw_intervals, dict):
        errors.append("Confidence intervals must be an object")
        return

    expected_intervals: dict[str, dict[str, Any]] = {}

    for group_key, samples in sample_groups.items():
        algorithm = samples[0].algorithm
        operation = samples[0].operation

        wall_key = f"{group_key}:wall_time_ns"

        try:
            wall_interval = calculate_median_confidence_interval(
                [sample.duration_ns for sample in samples],
                algorithm=algorithm,
                operation=operation,
                metric="wall_time_ns",
            )
            expected_intervals[wall_key] = asdict(wall_interval)
        except (TypeError, ValueError):
            errors.append(
                f"Cannot calculate wall-clock confidence interval for {group_key}"
            )

        cpu_durations = [
            sample.cpu_duration_ns
            for sample in samples
            if sample.cpu_duration_ns is not None
        ]

        if cpu_durations and len(cpu_durations) != len(samples):
            errors.append(
                f"Cannot validate CPU confidence interval for {group_key}: "
                "partially measured samples"
            )
            continue

        if len(cpu_durations) == len(samples):
            cpu_key = f"{group_key}:cpu_time_ns"

            try:
                cpu_interval = calculate_median_confidence_interval(
                    cpu_durations,
                    algorithm=algorithm,
                    operation=operation,
                    metric="cpu_time_ns",
                )
                expected_intervals[cpu_key] = asdict(cpu_interval)
            except (TypeError, ValueError):
                errors.append(
                    f"Cannot calculate CPU confidence interval for {group_key}"
                )

    if set(raw_intervals) != set(expected_intervals):
        errors.append(
            "Confidence interval groups do not match expected sample metrics"
        )

    for key, expected in expected_intervals.items():
        _compare_confidence_interval(
            raw_intervals.get(key),
            expected,
            key,
            errors,
        )


def validate_experiment_report(
    report: dict[str, Any],
) -> ExperimentIntegrityReport:
    """Validate the internal consistency of a serialized experiment report."""

    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(report, dict):
        return ExperimentIntegrityReport(
            is_valid=False,
            errors=("Experiment report must be an object",),
            warnings=(),
        )

    _validate_identity(report, errors)
    _validate_environment(report, errors)

    configuration = _validate_configuration(report, errors)

    if configuration is None:
        return ExperimentIntegrityReport(
            is_valid=False,
            errors=tuple(errors),
            warnings=tuple(warnings),
        )

    sample_groups = _validate_benchmark_samples(
        report,
        configuration,
        errors,
    )

    batch_groups = _validate_batch_cpu_samples(
        report,
        configuration,
        errors,
    )

    if set(sample_groups) != set(batch_groups):
        errors.append(
            "Individual sample groups do not match CPU batch sample groups"
        )

    _validate_wall_statistics(
        report,
        sample_groups,
        errors,
    )

    _validate_cpu_statistics(
        report,
        batch_groups,
        errors,
    )

    _validate_stability_statistics(
        report,
        sample_groups,
        errors,
    )

    _validate_confidence_intervals(
        report,
        sample_groups,
        errors,
    )

    return ExperimentIntegrityReport(
        is_valid=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )