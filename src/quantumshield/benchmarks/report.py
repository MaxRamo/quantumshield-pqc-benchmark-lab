
from dataclasses import asdict, dataclass, field

from quantumshield.benchmarks.environment import EnvironmentMetadata
from quantumshield.benchmarks.models import (
    BatchCpuSample,
    BenchmarkSample,
    ExperimentConfiguration,
)
from quantumshield.metrics.confidence_intervals import MedianConfidenceInterval
from quantumshield.metrics.cpu_statistics import CpuBatchStatistics
from quantumshield.metrics.stability import StabilityStatistics
from quantumshield.metrics.statistics import BenchmarkStatistics


@dataclass(frozen=True, slots=True)
class ExperimentReport:
    """Contains the complete results of a benchmark experiment."""

    experiment_id: str
    started_at: str
    completed_at: str
    warmup_runs: int
    iterations: int
    environment: EnvironmentMetadata
    configuration: ExperimentConfiguration
    samples: list[BenchmarkSample]
    statistics: dict[str, BenchmarkStatistics]
    batch_cpu_samples: list[BatchCpuSample] = field(default_factory=list)
    cpu_statistics: dict[str, CpuBatchStatistics] = field(
        default_factory=dict
    )
    stability_statistics: dict[str, StabilityStatistics] = field(
        default_factory=dict
    )
    confidence_intervals: dict[str, MedianConfidenceInterval] = field(
        default_factory=dict
    )

    def to_dict(self) -> dict:
        """Convert the complete experiment report into a dictionary."""

        return asdict(self)
