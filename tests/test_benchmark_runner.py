
import pytest

from quantumshield.benchmarks.runner import BenchmarkRunner


def test_runner_collects_expected_samples():
    runner = BenchmarkRunner(warmup_runs=2, iterations=5)
    execution_count = 0

    def operation() -> None:
        nonlocal execution_count
        execution_count += 1

    samples = runner.run(
        operation=operation,
        operation_name="keygen",
        algorithm_name="ML-KEM-768",
    )

    assert len(samples) == 5
    assert execution_count == 7
    assert all(sample.operation == "keygen" for sample in samples)
    assert all(sample.algorithm == "ML-KEM-768" for sample in samples)
    assert all(sample.duration_ns >= 0 for sample in samples)
    assert all(sample.cpu_duration_ns is None for sample in samples)


def test_runner_without_warmup():
    runner = BenchmarkRunner(warmup_runs=0, iterations=3)

    samples = runner.run(
        operation=lambda: None,
        operation_name="verification",
        algorithm_name="ML-DSA-65",
    )

    assert len(samples) == 3


@pytest.mark.parametrize(
    "warmup_runs, iterations",
    [
        (-1, 10),
        (0, 0),
        (0, -1),
    ],
)
def test_runner_rejects_invalid_configuration(
    warmup_runs: int,
    iterations: int,
):
    with pytest.raises(ValueError):
        BenchmarkRunner(
            warmup_runs=warmup_runs,
            iterations=iterations,
        )


def test_runner_collects_batch_cpu_samples():
    runner = BenchmarkRunner()
    execution_count = 0

    def operation() -> None:
        nonlocal execution_count
        execution_count += 1

    samples = runner.run_batch_cpu(
        operation=operation,
        operation_name="encapsulation",
        algorithm_name="ML-KEM-768",
        batch_size=3,
        repetitions=2,
        warmup_batches=2,
    )

    assert len(samples) == 2
    assert execution_count == 12

    for index, sample in enumerate(samples, start=1):
        assert sample.operation == "encapsulation"
        assert sample.algorithm == "ML-KEM-768"
        assert sample.batch_size == 3
        assert sample.repetition == index
        assert sample.cpu_duration_ns >= 0
        assert sample.wall_duration_ns >= 0


def test_runner_batch_cpu_without_warmup():
    runner = BenchmarkRunner()
    execution_count = 0

    def operation() -> None:
        nonlocal execution_count
        execution_count += 1

    samples = runner.run_batch_cpu(
        operation=operation,
        operation_name="keygen",
        algorithm_name="ML-KEM-768",
        batch_size=4,
        repetitions=3,
        warmup_batches=0,
    )

    assert len(samples) == 3
    assert execution_count == 12


@pytest.mark.parametrize(
    "batch_size,repetitions,warmup_batches",
    [
        (0, 5, 1),
        (-1, 5, 1),
        (10, 0, 1),
        (10, -1, 1),
        (10, 5, -1),
    ],
)
def test_runner_batch_cpu_rejects_invalid_configuration(
    batch_size: int,
    repetitions: int,
    warmup_batches: int,
):
    runner = BenchmarkRunner()

    with pytest.raises(ValueError):
        runner.run_batch_cpu(
            operation=lambda: None,
            operation_name="keygen",
            algorithm_name="ML-KEM-768",
            batch_size=batch_size,
            repetitions=repetitions,
            warmup_batches=warmup_batches,
        )
