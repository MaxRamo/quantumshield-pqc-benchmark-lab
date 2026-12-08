
import pytest

from quantumshield.metrics.confidence_intervals import (
    CONFIDENCE_INTERVAL_METHOD,
    calculate_median_confidence_interval,
)


def calculate(durations: list[int]):
    return calculate_median_confidence_interval(
        durations,
        algorithm="ML-KEM-768",
        operation="keygen",
    )


@pytest.mark.parametrize(
    ("sample_count", "expected_coverage"),
    [
        (2, 0.5),
        (3, 0.75),
        (4, 0.875),
        (5, 0.9375),
    ],
)
def test_small_samples_are_insufficient(
    sample_count: int,
    expected_coverage: float,
) -> None:
    result = calculate(list(range(1, sample_count + 1)))

    assert result.status == "insufficient_sample_size"
    assert result.sample_count == sample_count
    assert result.lower_bound_ns is None
    assert result.upper_bound_ns is None
    assert result.achieved_confidence is None
    assert result.maximum_achievable_confidence == expected_coverage


def test_six_samples_produce_minimum_maximum_interval() -> None:
    result = calculate([10, 20, 30, 40, 50, 60])

    assert result.status == "calculated"
    assert result.lower_bound_ns == 10
    assert result.upper_bound_ns == 60
    assert result.achieved_confidence == 0.96875


def test_ten_samples_produce_narrowest_valid_interval() -> None:
    result = calculate(list(range(10, 110, 10)))

    assert result.status == "calculated"
    assert result.lower_bound_ns == 20
    assert result.upper_bound_ns == 90
    assert result.achieved_confidence == pytest.approx(0.978515625)
    assert result.maximum_achievable_confidence == pytest.approx(
        0.998046875
    )


def test_repeated_values_are_preserved() -> None:
    result = calculate([100, 100, 100, 200, 200, 300])

    assert result.status == "calculated"
    assert result.sample_count == 6
    assert result.lower_bound_ns == 100
    assert result.upper_bound_ns == 300


def test_all_equal_values_produce_equal_bounds() -> None:
    result = calculate([100, 100, 100, 100, 100, 100])

    assert result.status == "calculated"
    assert result.lower_bound_ns == 100
    assert result.upper_bound_ns == 100


def test_input_order_does_not_change_result() -> None:
    first = calculate([10, 20, 30, 40, 50, 60])
    second = calculate([60, 30, 10, 50, 20, 40])

    assert first == second


def test_method_identifier_is_stable() -> None:
    result = calculate([10, 20, 30, 40, 50, 60])

    assert result.method == CONFIDENCE_INTERVAL_METHOD


def test_cpu_metric_is_supported() -> None:
    result = calculate_median_confidence_interval(
        [10, 20, 30, 40, 50, 60],
        algorithm="ML-KEM-768",
        operation="keygen",
        metric="cpu_time_ns",
    )

    assert result.metric == "cpu_time_ns"


def test_empty_values_are_rejected() -> None:
    with pytest.raises(ValueError, match="At least one duration"):
        calculate([])


@pytest.mark.parametrize("duration", [-1, -100])
def test_negative_durations_are_rejected(duration: int) -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        calculate([10, 20, 30, 40, 50, duration])


@pytest.mark.parametrize("duration", [True, 10.5, "10"])
def test_invalid_duration_types_are_rejected(duration: object) -> None:
    with pytest.raises(TypeError, match="integer nanosecond"):
        calculate([10, 20, 30, 40, 50, duration])


@pytest.mark.parametrize("confidence_level", [0, 1, -0.1, 1.1])
def test_invalid_confidence_levels_are_rejected(
    confidence_level: float,
) -> None:
    with pytest.raises(ValueError):
        calculate_median_confidence_interval(
            [10, 20, 30, 40, 50, 60],
            algorithm="ML-KEM-768",
            operation="keygen",
            confidence_level=confidence_level,
        )


def test_boolean_confidence_level_is_rejected() -> None:
    with pytest.raises(TypeError):
        calculate_median_confidence_interval(
            [10, 20, 30, 40, 50, 60],
            algorithm="ML-KEM-768",
            operation="keygen",
            confidence_level=True,
        )
