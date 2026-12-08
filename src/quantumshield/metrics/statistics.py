
from dataclasses import dataclass
from statistics import fmean, median

from quantumshield.benchmarks.models import BenchmarkSample


@dataclass(frozen=True, slots=True)
class BenchmarkStatistics:
    """Statistical summary of benchmark measurements."""

    sample_count: int
    minimum_ns: int
    maximum_ns: int
    mean_ns: float
    median_ns: float
    p95_ns: float
    p99_ns: float
    cpu_minimum_ns: int | None = None
    cpu_maximum_ns: int | None = None
    cpu_mean_ns: float | None = None
    cpu_median_ns: float | None = None
    cpu_p95_ns: float | None = None
    cpu_p99_ns: float | None = None


def percentile(values: list[int], percentile_rank: float) -> float:
    """Calculate a percentile using linear interpolation."""

    if not values:
        raise ValueError("Cannot calculate percentile from empty values")

    if not 0 <= percentile_rank <= 100:
        raise ValueError("Percentile rank must be between 0 and 100")

    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_rank / 100

    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)

    fraction = position - lower_index

    return (
        ordered[lower_index]
        + fraction * (ordered[upper_index] - ordered[lower_index])
    )


def calculate_statistics(
    samples: list[BenchmarkSample],
) -> BenchmarkStatistics:
    """Calculate wall-clock and CPU statistics from benchmark samples."""

    if not samples:
        raise ValueError("Cannot calculate statistics without samples")

    durations = [sample.duration_ns for sample in samples]

    cpu_durations = [
        sample.cpu_duration_ns
        for sample in samples
        if sample.cpu_duration_ns is not None
    ]

    if cpu_durations and len(cpu_durations) != len(samples):
        raise ValueError(
            "Cannot calculate CPU statistics from partially measured samples"
        )

    statistics = {
        "sample_count": len(durations),
        "minimum_ns": min(durations),
        "maximum_ns": max(durations),
        "mean_ns": fmean(durations),
        "median_ns": median(durations),
        "p95_ns": percentile(durations, 95),
        "p99_ns": percentile(durations, 99),
    }

    if not cpu_durations:
        return BenchmarkStatistics(**statistics)

    return BenchmarkStatistics(
        **statistics,
        cpu_minimum_ns=min(cpu_durations),
        cpu_maximum_ns=max(cpu_durations),
        cpu_mean_ns=fmean(cpu_durations),
        cpu_median_ns=median(cpu_durations),
        cpu_p95_ns=percentile(cpu_durations, 95),
        cpu_p99_ns=percentile(cpu_durations, 99),
    )
