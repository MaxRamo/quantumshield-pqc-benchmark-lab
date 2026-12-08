
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    """Represents a single benchmark measurement."""

    operation: str
    algorithm: str
    duration_ns: int
    cpu_duration_ns: int | None = None

    def __post_init__(self) -> None:
        if not self.operation.strip():
            raise ValueError("Operation cannot be empty")

        if not self.algorithm.strip():
            raise ValueError("Algorithm cannot be empty")

        if self.duration_ns < 0:
            raise ValueError("Duration cannot be negative")

        if (
            self.cpu_duration_ns is not None
            and self.cpu_duration_ns < 0
        ):
            raise ValueError("CPU duration cannot be negative")


@dataclass(frozen=True, slots=True)
class BatchCpuSample:
    """Represents CPU and wall-clock measurements for an operation batch."""

    operation: str
    algorithm: str
    batch_size: int
    repetition: int
    cpu_duration_ns: int
    wall_duration_ns: int

    def __post_init__(self) -> None:
        if not self.operation.strip():
            raise ValueError("Operation cannot be empty")

        if not self.algorithm.strip():
            raise ValueError("Algorithm cannot be empty")

        if self.batch_size < 1:
            raise ValueError("Batch size must be at least 1")

        if self.repetition < 1:
            raise ValueError("Repetition must be at least 1")

        if self.cpu_duration_ns < 0:
            raise ValueError("CPU duration cannot be negative")

        if self.wall_duration_ns < 0:
            raise ValueError("Wall-clock duration cannot be negative")


@dataclass(frozen=True, slots=True)
class ExperimentConfiguration:
    """Describes the parameters used to execute a benchmark experiment."""

    warmup_runs: int
    iterations: int
    initial_batch_size: int
    target_batch_duration_ns: int
    max_batch_size: int
    cpu_batch_repetitions: int
    cpu_warmup_batches: int
    wall_clock: str
    cpu_clock: str

    def __post_init__(self) -> None:
        if self.warmup_runs < 0:
            raise ValueError("Warmup runs cannot be negative")

        if self.iterations < 1:
            raise ValueError("Iterations must be at least 1")

        if self.initial_batch_size < 1:
            raise ValueError("Initial batch size must be at least 1")

        if self.target_batch_duration_ns < 1:
            raise ValueError("Target batch duration must be at least 1")

        if self.max_batch_size < 1:
            raise ValueError("Maximum batch size must be at least 1")

        if self.initial_batch_size > self.max_batch_size:
            raise ValueError(
                "Initial batch size cannot exceed maximum batch size"
            )

        if self.cpu_batch_repetitions < 1:
            raise ValueError("CPU batch repetitions must be at least 1")

        if self.cpu_warmup_batches < 0:
            raise ValueError("CPU warmup batches cannot be negative")

        if not self.wall_clock.strip():
            raise ValueError("Wall clock cannot be empty")

        if not self.cpu_clock.strip():
            raise ValueError("CPU clock cannot be empty")
