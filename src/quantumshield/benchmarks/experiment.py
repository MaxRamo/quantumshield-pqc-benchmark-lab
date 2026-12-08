
from datetime import UTC, datetime
from uuid import uuid4

from quantumshield.algorithms.registry import AlgorithmRegistry
from quantumshield.benchmarks.environment import (
    collect_environment_metadata,
)
from quantumshield.benchmarks.models import (
    BatchCpuSample,
    BenchmarkSample,
    ExperimentConfiguration,
)
from quantumshield.benchmarks.report import ExperimentReport
from quantumshield.benchmarks.storage import save_report
from quantumshield.benchmarks.suite import BenchmarkSuite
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

MESSAGE = b"QuantumShield PQC Benchmark Laboratory"

CPU_INITIAL_BATCH_SIZE = 10
CPU_TARGET_BATCH_DURATION_NS = 1_000_000_000
CPU_MAX_BATCH_SIZE = 100_000
CPU_BATCH_REPETITIONS = 5
CPU_WARMUP_BATCHES = 1

WALL_CLOCK = "time.perf_counter_ns"
CPU_CLOCK = "time.thread_time_ns"


def _calculate_confidence_intervals(
    grouped_samples: dict[str, list[BenchmarkSample]],
) -> dict:
    """Calculate median confidence intervals for individual measurements."""

    confidence_intervals = {}

    for key, group in grouped_samples.items():
        algorithm = group[0].algorithm
        operation = group[0].operation

        wall_key = f"{key}:wall_time_ns"

        confidence_intervals[wall_key] = (
            calculate_median_confidence_interval(
                [sample.duration_ns for sample in group],
                algorithm=algorithm,
                operation=operation,
                metric="wall_time_ns",
            )
        )

        cpu_durations = [
            sample.cpu_duration_ns
            for sample in group
            if sample.cpu_duration_ns is not None
        ]

        if cpu_durations and len(cpu_durations) != len(group):
            raise ValueError(
                "Cannot calculate CPU statistics from partially measured samples"
            )

        if len(cpu_durations) == len(group):
            cpu_key = f"{key}:cpu_time_ns"

            confidence_intervals[cpu_key] = (
                calculate_median_confidence_interval(
                    cpu_durations,
                    algorithm=algorithm,
                    operation=operation,
                    metric="cpu_time_ns",
                )
            )

    return confidence_intervals


def run_experiment(
    warmup_runs: int = 2,
    iterations: int = 10,
) -> ExperimentReport:
    """Execute a benchmark experiment and build its report."""

    if warmup_runs < 0:
        raise ValueError("Warmup runs cannot be negative")

    if iterations < 1:
        raise ValueError("Iterations must be at least 1")

    configuration = ExperimentConfiguration(
        warmup_runs=warmup_runs,
        iterations=iterations,
        initial_batch_size=CPU_INITIAL_BATCH_SIZE,
        target_batch_duration_ns=CPU_TARGET_BATCH_DURATION_NS,
        max_batch_size=CPU_MAX_BATCH_SIZE,
        cpu_batch_repetitions=CPU_BATCH_REPETITIONS,
        cpu_warmup_batches=CPU_WARMUP_BATCHES,
        wall_clock=WALL_CLOCK,
        cpu_clock=CPU_CLOCK,
    )

    experiment_id = uuid4().hex
    started_at = datetime.now(UTC).isoformat()
    environment = collect_environment_metadata()

    suite = BenchmarkSuite(
        warmup_runs=configuration.warmup_runs,
        iterations=configuration.iterations,
    )

    samples: list[BenchmarkSample] = []
    batch_cpu_samples: list[BatchCpuSample] = []

    kem_provider = AlgorithmRegistry.get_kem("ML-KEM-768")

    samples.extend(suite.run_kem(kem_provider))

    batch_cpu_samples.extend(
        suite.run_kem_cpu_batches(
            provider=kem_provider,
            batch_size=configuration.initial_batch_size,
            repetitions=configuration.cpu_batch_repetitions,
            warmup_batches=configuration.cpu_warmup_batches,
            target_batch_duration_ns=(
                configuration.target_batch_duration_ns
            ),
            max_batch_size=configuration.max_batch_size,
        )
    )

    mldsa_provider = AlgorithmRegistry.get_signature("ML-DSA-65")

    samples.extend(suite.run_signature(mldsa_provider, MESSAGE))

    batch_cpu_samples.extend(
        suite.run_signature_cpu_batches(
            provider=mldsa_provider,
            message=MESSAGE,
            batch_size=configuration.initial_batch_size,
            repetitions=configuration.cpu_batch_repetitions,
            warmup_batches=configuration.cpu_warmup_batches,
            target_batch_duration_ns=(
                configuration.target_batch_duration_ns
            ),
            max_batch_size=configuration.max_batch_size,
        )
    )

    slhdsa_provider = AlgorithmRegistry.get_signature(
        "SLH_DSA_PURE_SHA2_128S"
    )

    samples.extend(suite.run_signature(slhdsa_provider, MESSAGE))

    batch_cpu_samples.extend(
        suite.run_signature_cpu_batches(
            provider=slhdsa_provider,
            message=MESSAGE,
            batch_size=configuration.initial_batch_size,
            repetitions=configuration.cpu_batch_repetitions,
            warmup_batches=configuration.cpu_warmup_batches,
            target_batch_duration_ns=(
                configuration.target_batch_duration_ns
            ),
            max_batch_size=configuration.max_batch_size,
        )
    )

    grouped_samples: dict[str, list[BenchmarkSample]] = {}

    for sample in samples:
        key = f"{sample.algorithm}:{sample.operation}"
        grouped_samples.setdefault(key, []).append(sample)

    statistics = {
        key: calculate_statistics(group)
        for key, group in grouped_samples.items()
    }

    stability_statistics = {
        key: calculate_stability_statistics(
            [sample.duration_ns for sample in group]
        )
        for key, group in grouped_samples.items()
    }

    confidence_intervals = _calculate_confidence_intervals(
        grouped_samples
    )

    grouped_cpu_samples: dict[str, list[BatchCpuSample]] = {}

    for sample in batch_cpu_samples:
        key = f"{sample.algorithm}:{sample.operation}"
        grouped_cpu_samples.setdefault(key, []).append(sample)

    cpu_statistics = {
        key: calculate_cpu_batch_statistics(group)
        for key, group in grouped_cpu_samples.items()
    }

    completed_at = datetime.now(UTC).isoformat()

    return ExperimentReport(
        experiment_id=experiment_id,
        started_at=started_at,
        completed_at=completed_at,
        warmup_runs=configuration.warmup_runs,
        iterations=configuration.iterations,
        environment=environment,
        configuration=configuration,
        samples=samples,
        statistics=statistics,
        batch_cpu_samples=batch_cpu_samples,
        cpu_statistics=cpu_statistics,
        stability_statistics=stability_statistics,
        confidence_intervals=confidence_intervals,
    )


def run_and_save_experiment(
    warmup_runs: int = 2,
    iterations: int = 10,
) -> tuple[ExperimentReport, str]:
    """Execute an experiment and persist its report."""

    report = run_experiment(
        warmup_runs=warmup_runs,
        iterations=iterations,
    )

    output_path = save_report(report)

    return report, str(output_path)
