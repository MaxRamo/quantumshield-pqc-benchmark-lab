
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import comb

DEFAULT_CONFIDENCE_LEVEL = 0.95
CONFIDENCE_INTERVAL_METHOD = "exact_nonparametric_order_statistics"


@dataclass(frozen=True, slots=True)
class MedianConfidenceInterval:
    """Exact nonparametric confidence interval for a population median."""

    algorithm: str
    operation: str
    metric: str
    sample_count: int
    confidence_level: float
    achieved_confidence: float | None
    lower_bound_ns: int | None
    upper_bound_ns: int | None
    maximum_achievable_confidence: float
    method: str
    status: str

    def __post_init__(self) -> None:
        if not isinstance(self.algorithm, str) or not self.algorithm.strip():
            raise ValueError("Algorithm cannot be empty")

        if not isinstance(self.operation, str) or not self.operation.strip():
            raise ValueError("Operation cannot be empty")

        if self.metric not in {"wall_time_ns", "cpu_time_ns"}:
            raise ValueError("Unsupported confidence interval metric")

        if (
            isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count < 1
        ):
            raise ValueError("Sample count must be an integer of at least 1")

        if (
            isinstance(self.confidence_level, bool)
            or not isinstance(self.confidence_level, (int, float))
        ):
            raise TypeError("Confidence level must be numeric")

        if not math.isfinite(self.confidence_level):
            raise ValueError("Confidence level must be finite")

        if not 0 < self.confidence_level < 1:
            raise ValueError("Confidence level must be between 0 and 1")

        if (
            isinstance(self.maximum_achievable_confidence, bool)
            or not isinstance(self.maximum_achievable_confidence, (int, float))
        ):
            raise TypeError("Maximum achievable confidence must be numeric")

        if not math.isfinite(self.maximum_achievable_confidence):
            raise ValueError("Maximum achievable confidence must be finite")

        if not 0 <= self.maximum_achievable_confidence <= 1:
            raise ValueError("Maximum achievable confidence must be between 0 and 1")

        if self.method != CONFIDENCE_INTERVAL_METHOD:
            raise ValueError("Unsupported confidence interval method")

        if self.status == "calculated":
            if self.achieved_confidence is None:
                raise ValueError("Calculated intervals require achieved confidence")

            if self.lower_bound_ns is None or self.upper_bound_ns is None:
                raise ValueError("Calculated intervals require both bounds")

            for bound in (self.lower_bound_ns, self.upper_bound_ns):
                if isinstance(bound, bool) or not isinstance(bound, int):
                    raise TypeError("Confidence interval bounds must be integers")

                if bound < 0:
                    raise ValueError("Confidence interval bounds cannot be negative")

            if self.lower_bound_ns > self.upper_bound_ns:
                raise ValueError("Lower bound cannot exceed upper bound")

            if (
                isinstance(self.achieved_confidence, bool)
                or not isinstance(self.achieved_confidence, (int, float))
            ):
                raise TypeError("Achieved confidence must be numeric")

            if not math.isfinite(self.achieved_confidence):
                raise ValueError("Achieved confidence must be finite")

            if not (
                self.confidence_level
                <= self.achieved_confidence
                <= 1
            ):
                raise ValueError("Achieved confidence does not meet the requested level")

            if self.maximum_achievable_confidence < self.achieved_confidence:
                raise ValueError(
                    "Maximum achievable confidence cannot be below achieved confidence"
                )

        elif self.status == "insufficient_sample_size":
            if self.achieved_confidence is not None:
                raise ValueError("Insufficient intervals cannot have achieved confidence")

            if self.lower_bound_ns is not None or self.upper_bound_ns is not None:
                raise ValueError("Insufficient intervals cannot have bounds")

            if self.maximum_achievable_confidence >= self.confidence_level:
                raise ValueError("Sample size is sufficient for the requested confidence")

        else:
            raise ValueError("Unsupported confidence interval status")


def _coverage_fraction(sample_count: int, k: int) -> Fraction:
    """Calculate exact binomial coverage as a rational number."""

    tail_sum = sum(comb(sample_count, index) for index in range(k))
    numerator = (2**sample_count) - (2 * tail_sum)
    denominator = 2**sample_count

    return Fraction(numerator, denominator)


def _select_order_statistic(
    sample_count: int,
    confidence_level: float,
) -> tuple[int | None, float | None, float]:
    """Select the largest valid order-statistic index."""

    maximum_coverage = _coverage_fraction(sample_count, 1)
    requested_coverage = Fraction.from_float(confidence_level)

    selected_k = None
    selected_coverage = None

    for k in range(1, (sample_count // 2) + 1):
        coverage = _coverage_fraction(sample_count, k)

        if coverage >= requested_coverage:
            selected_k = k
            selected_coverage = coverage
        else:
            break

    if selected_k is None or selected_coverage is None:
        return None, None, float(maximum_coverage)

    return (
        selected_k,
        float(selected_coverage),
        float(maximum_coverage),
    )


def calculate_median_confidence_interval(
    durations_ns: Sequence[int],
    *,
    algorithm: str,
    operation: str,
    metric: str = "wall_time_ns",
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
) -> MedianConfidenceInterval:
    """Calculate an exact nonparametric confidence interval for a median."""

    if len(durations_ns) == 0:
        raise ValueError("At least one duration is required")

    if isinstance(confidence_level, bool) or not isinstance(
        confidence_level,
        (int, float),
    ):
        raise TypeError("Confidence level must be numeric")

    confidence_level = float(confidence_level)

    if not math.isfinite(confidence_level):
        raise ValueError("Confidence level must be finite")

    if not 0 < confidence_level < 1:
        raise ValueError("Confidence level must be between 0 and 1")

    values: list[int] = []

    for duration in durations_ns:
        if isinstance(duration, bool) or not isinstance(duration, int):
            raise TypeError("Durations must be integer nanosecond values")

        if duration < 0:
            raise ValueError("Durations cannot be negative")

        values.append(duration)

    ordered = sorted(values)
    sample_count = len(ordered)

    (
        selected_k,
        achieved_coverage,
        maximum_coverage,
    ) = _select_order_statistic(
        sample_count,
        confidence_level,
    )

    if selected_k is None:
        return MedianConfidenceInterval(
            algorithm=algorithm,
            operation=operation,
            metric=metric,
            sample_count=sample_count,
            confidence_level=confidence_level,
            achieved_confidence=None,
            lower_bound_ns=None,
            upper_bound_ns=None,
            maximum_achievable_confidence=maximum_coverage,
            method=CONFIDENCE_INTERVAL_METHOD,
            status="insufficient_sample_size",
        )

    return MedianConfidenceInterval(
        algorithm=algorithm,
        operation=operation,
        metric=metric,
        sample_count=sample_count,
        confidence_level=confidence_level,
        achieved_confidence=achieved_coverage,
        lower_bound_ns=ordered[selected_k - 1],
        upper_bound_ns=ordered[sample_count - selected_k],
        maximum_achievable_confidence=maximum_coverage,
        method=CONFIDENCE_INTERVAL_METHOD,
        status="calculated",
    )
