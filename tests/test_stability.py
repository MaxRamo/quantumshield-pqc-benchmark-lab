
import pytest

from quantumshield.metrics.stability import (
    calculate_stability_statistics,
)


def test_stability_statistics_calculates_sample_variability() -> None:
    """Calculate mean, sample standard deviation, and variation."""

    result = calculate_stability_statistics([100, 200, 300])

    assert result.sample_count == 3
    assert result.mean_ns == pytest.approx(200)
    assert result.standard_deviation_ns == pytest.approx(100)
    assert result.coefficient_variation_percent == pytest.approx(50)


def test_stability_statistics_handles_identical_samples() -> None:
    """Return zero variability for identical measurements."""

    result = calculate_stability_statistics([100, 100, 100])

    assert result.mean_ns == pytest.approx(100)
    assert result.standard_deviation_ns == pytest.approx(0)
    assert result.coefficient_variation_percent == pytest.approx(0)


def test_stability_statistics_handles_single_sample() -> None:
    """Leave sample variability undefined with one measurement."""

    result = calculate_stability_statistics([100])

    assert result.sample_count == 1
    assert result.mean_ns == pytest.approx(100)
    assert result.standard_deviation_ns is None
    assert result.coefficient_variation_percent is None


def test_stability_statistics_handles_zero_mean() -> None:
    """Leave relative variation undefined when the mean is zero."""

    result = calculate_stability_statistics([0, 0, 0])

    assert result.mean_ns == 0
    assert result.standard_deviation_ns == 0
    assert result.coefficient_variation_percent is None


def test_stability_statistics_rejects_empty_samples() -> None:
    """Reject an empty collection of measurements."""

    with pytest.raises(ValueError, match="At least one duration"):
        calculate_stability_statistics([])


@pytest.mark.parametrize(
    "durations",
    (
        [-1, 100],
        [100, float("inf")],
        [100, float("nan")],
        [100, float("-inf")],
    ),
)
def test_stability_statistics_rejects_invalid_durations(
    durations: list[float],
) -> None:
    """Reject negative and non-finite measurements."""

    with pytest.raises(ValueError):
        calculate_stability_statistics(durations)


def test_stability_statistics_rejects_boolean_values() -> None:
    """Reject booleans even though Python treats them as integers."""

    with pytest.raises(TypeError, match="numeric values"):
        calculate_stability_statistics([100, True])


def test_stability_statistics_rejects_string_values() -> None:
    """Reject string values."""

    with pytest.raises(TypeError, match="numeric values"):
        calculate_stability_statistics([100, "200"])
