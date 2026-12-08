
import math
import time
from collections.abc import Callable

from quantumshield.benchmarks.models import (
    BatchCpuSample,
    BenchmarkSample,
)


class BenchmarkRunner:
    """Executes and measures repeated benchmark operations."""

    def __init__(self, warmup_runs: int = 3, iterations: int = 100) -> None:
        if warmup_runs < 0:
            raise ValueError("Warmup runs cannot be negative")

        if iterations < 1:
            raise ValueError("Iterations must be at least 1")

        self.warmup_runs = warmup_runs
        self.iterations = iterations

    def run(
        self,
        operation: Callable[[], object],
        operation_name: str,
        algorithm_name: str,
    ) -> list[BenchmarkSample]:
        """Execute warmups and collect individual wall-clock measurements."""

        for _ in range(self.warmup_runs):
            operation()

        samples: list[BenchmarkSample] = []

        for _ in range(self.iterations):
            wall_start = time.perf_counter_ns()
            operation()
            wall_duration = time.perf_counter_ns() - wall_start

            samples.append(
                BenchmarkSample(
                    operation=operation_name,
                    algorithm=algorithm_name,
                    duration_ns=wall_duration,
                )
            )

        return samples

    def calibrate_batch_size(
        self,
        operation: Callable[[], object],
        target_duration_ns: int,
        max_batch_size: int = 100_000,
    ) -> int:
        """Estimate a batch size from one pilot execution."""

        if target_duration_ns < 1:
            raise ValueError("Target duration must be at least 1")

        if max_batch_size < 1:
            raise ValueError("Maximum batch size must be at least 1")

        start = time.perf_counter_ns()
        operation()
        duration = time.perf_counter_ns() - start

        if duration <= 0:
            return max_batch_size

        estimated_size = math.ceil(target_duration_ns / duration)

        return max(1, min(estimated_size, max_batch_size))

    def run_batch_cpu(
        self,
        operation: Callable[[], object],
        operation_name: str,
        algorithm_name: str,
        batch_size: int,
        repetitions: int = 5,
        warmup_batches: int = 1,
    ) -> list[BatchCpuSample]:
        """Measure accumulated CPU and wall-clock time for operation batches."""

        if batch_size < 1:
            raise ValueError("Batch size must be at least 1")

        if repetitions < 1:
            raise ValueError("Repetitions must be at least 1")

        if warmup_batches < 0:
            raise ValueError("Warmup batches cannot be negative")

        for _ in range(warmup_batches):
            for _ in range(batch_size):
                operation()

        samples: list[BatchCpuSample] = []

        for repetition in range(1, repetitions + 1):
            wall_start = time.perf_counter_ns()
            cpu_start = time.thread_time_ns()

            for _ in range(batch_size):
                operation()

            cpu_duration = time.thread_time_ns() - cpu_start
            wall_duration = time.perf_counter_ns() - wall_start

            samples.append(
                BatchCpuSample(
                    operation=operation_name,
                    algorithm=algorithm_name,
                    batch_size=batch_size,
                    repetition=repetition,
                    cpu_duration_ns=cpu_duration,
                    wall_duration_ns=wall_duration,
                )
            )

        return samples
