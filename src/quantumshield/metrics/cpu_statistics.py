
from dataclasses import dataclass
from statistics import fmean, median, stdev

from quantumshield.benchmarks.models import BatchCpuSample
from quantumshield.metrics.statistics import percentile


@dataclass(frozen=True, slots=True)
class CpuBatchStatistics:
    """Statistical summary of normalized CPU batch measurements."""

    algorithm: str
    operation: str
    sample_count: int

    batch_size_minimum: int
    batch_size_maximum: int
    batch_size_mean: float

    cpu_mean_ns_per_operation: float
    cpu_median_ns_per_operation: float
    cpu_stddev_ns_per_operation: float
    cpu_p95_ns_per_operation: float
    cpu_p99_ns_per_operation: float

    wall_mean_ns_per_operation: float
    wall_median_ns_per_operation: float
    wall_p95_ns_per_operation: float
    wall_p99_ns_per_operation: float


def calculate_cpu_batch_statistics(
    samples: list[BatchCpuSample],
) -> CpuBatchStatistics:
    """Calculate normalized CPU and wall-clock statistics for CPU batches."""

    if not samples:
        raise ValueError("Cannot calculate statistics without samples")

    algorithm = samples[0].algorithm
    operation = samples[0].operation

    if any(sample.algorithm != algorithm for sample in samples):
        raise ValueError("All samples must belong to the same algorithm")

    if any(sample.operation != operation for sample in samples):
        raise ValueError("All samples must belong to the same operation")

    cpu_durations = [
        sample.cpu_duration_ns / sample.batch_size
        for sample in samples
    ]

    wall_durations = [
        sample.wall_duration_ns / sample.batch_size
        for sample in samples
    ]

    batch_sizes = [sample.batch_size for sample in samples]

    return CpuBatchStatistics(
        algorithm=algorithm,
        operation=operation,
        sample_count=len(samples),
        batch_size_minimum=min(batch_sizes),
        batch_size_maximum=max(batch_sizes),
        batch_size_mean=fmean(batch_sizes),
        cpu_mean_ns_per_operation=fmean(cpu_durations),
        cpu_median_ns_per_operation=median(cpu_durations),
        cpu_stddev_ns_per_operation=(
            stdev(cpu_durations) if len(cpu_durations) > 1 else 0.0
        ),
        cpu_p95_ns_per_operation=percentile(cpu_durations, 95),
        cpu_p99_ns_per_operation=percentile(cpu_durations, 99),
        wall_mean_ns_per_operation=fmean(wall_durations),
        wall_median_ns_per_operation=median(wall_durations),
        wall_p95_ns_per_operation=percentile(wall_durations, 95),
        wall_p99_ns_per_operation=percentile(wall_durations, 99),
    )
