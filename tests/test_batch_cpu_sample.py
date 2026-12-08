
import pytest

from quantumshield.benchmarks.models import BatchCpuSample


def test_batch_cpu_sample_accepts_valid_measurement():
    sample = BatchCpuSample(
        operation="encapsulation",
        algorithm="ML-KEM-768",
        batch_size=1000,
        repetition=1,
        cpu_duration_ns=562500000,
        wall_duration_ns=580000000,
    )

    assert sample.operation == "encapsulation"
    assert sample.algorithm == "ML-KEM-768"
    assert sample.batch_size == 1000
    assert sample.repetition == 1
    assert sample.cpu_duration_ns == 562500000
    assert sample.wall_duration_ns == 580000000


@pytest.mark.parametrize(
    "operation",
    [
        "",
        "   ",
    ],
)
def test_batch_cpu_sample_rejects_empty_operation(operation: str):
    with pytest.raises(ValueError, match="Operation cannot be empty"):
        BatchCpuSample(
            operation=operation,
            algorithm="ML-KEM-768",
            batch_size=1000,
            repetition=1,
            cpu_duration_ns=1000,
            wall_duration_ns=1200,
        )


@pytest.mark.parametrize(
    "algorithm",
    [
        "",
        "   ",
    ],
)
def test_batch_cpu_sample_rejects_empty_algorithm(algorithm: str):
    with pytest.raises(ValueError, match="Algorithm cannot be empty"):
        BatchCpuSample(
            operation="keygen",
            algorithm=algorithm,
            batch_size=1000,
            repetition=1,
            cpu_duration_ns=1000,
            wall_duration_ns=1200,
        )


@pytest.mark.parametrize(
    "batch_size,repetition",
    [
        (0, 1),
        (-1, 1),
        (1000, 0),
        (1000, -1),
    ],
)
def test_batch_cpu_sample_rejects_invalid_batch_configuration(
    batch_size: int,
    repetition: int,
):
    with pytest.raises(ValueError):
        BatchCpuSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            batch_size=batch_size,
            repetition=repetition,
            cpu_duration_ns=1000,
            wall_duration_ns=1200,
        )


@pytest.mark.parametrize(
    "cpu_duration_ns,wall_duration_ns",
    [
        (-1, 1200),
        (1000, -1),
    ],
)
def test_batch_cpu_sample_rejects_negative_durations(
    cpu_duration_ns: int,
    wall_duration_ns: int,
):
    with pytest.raises(ValueError):
        BatchCpuSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            batch_size=1000,
            repetition=1,
            cpu_duration_ns=cpu_duration_ns,
            wall_duration_ns=wall_duration_ns,
        )
