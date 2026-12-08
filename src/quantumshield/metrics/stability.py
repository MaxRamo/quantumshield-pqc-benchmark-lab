
import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StabilityStatistics:
    """Statistical measures describing benchmark measurement stability."""

    sample_count: int
    mean_ns: float
    standard_deviation_ns: float | None
    coefficient_variation_percent: float | None


def calculate_stability_statistics(
    durations_ns: Sequence[int | float],
) -> StabilityStatistics:
    """Calculate sample variability and relative measurement dispersion."""

    if not durations_ns:
        raise ValueError("At least one duration is required")

    values: list[float] = []

    for duration in durations_ns:
        if isinstance(duration, bool) or not isinstance(
            duration,
            (int, float),
        ):
            raise TypeError("Durations must be numeric values")

        try:
            value = float(duration)
        except OverflowError as error:
            raise ValueError("Durations must be finite numbers") from error

        if not math.isfinite(value):
            raise ValueError("Durations must be finite numbers")

        if value < 0:
            raise ValueError("Durations cannot be negative")

        values.append(value)

    sample_count = len(values)
    mean_ns = math.fsum(values) / sample_count

    if sample_count < 2:
        return StabilityStatistics(
            sample_count=sample_count,
            mean_ns=mean_ns,
            standard_deviation_ns=None,
            coefficient_variation_percent=None,
        )

    squared_deviations = (
        (value - mean_ns) ** 2
        for value in values
    )

    sample_variance = math.fsum(squared_deviations) / (sample_count - 1)
    standard_deviation_ns = math.sqrt(sample_variance)

    coefficient_variation_percent = None

    if mean_ns > 0:
        coefficient_variation_percent = (
            standard_deviation_ns / mean_ns
        ) * 100

    return StabilityStatistics(
        sample_count=sample_count,
        mean_ns=mean_ns,
        standard_deviation_ns=standard_deviation_ns,
        coefficient_variation_percent=coefficient_variation_percent,
    )
