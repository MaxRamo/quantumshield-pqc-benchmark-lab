
import json

import pytest

from quantumshield.benchmarks.environment import EnvironmentMetadata
from quantumshield.benchmarks.models import (
    BenchmarkSample,
    ExperimentConfiguration,
)
from quantumshield.benchmarks.report import ExperimentReport
from quantumshield.benchmarks.storage import save_report
from quantumshield.metrics.statistics import calculate_statistics


def create_report(experiment_id: str) -> ExperimentReport:
    sample = BenchmarkSample(
        operation="keygen",
        algorithm="ML-KEM-768",
        duration_ns=400_000,
    )

    configuration = ExperimentConfiguration(
        warmup_runs=2,
        iterations=1,
        initial_batch_size=10,
        target_batch_duration_ns=1_000_000_000,
        max_batch_size=100_000,
        cpu_batch_repetitions=5,
        cpu_warmup_batches=1,
        wall_clock="time.perf_counter_ns",
        cpu_clock="time.thread_time_ns",
    )

    return ExperimentReport(
        experiment_id=experiment_id,
        started_at="2026-12-07T10:00:00+00:00",
        completed_at="2026-12-07T10:00:01+00:00",
        warmup_runs=2,
        iterations=1,
        environment=EnvironmentMetadata(
            quantumshield_version="0.1.0",
            python_version="3.12.10",
            implementation="cpython",
            operating_system="Windows",
            operating_system_release="10",
            machine_architecture="AMD64",
            processor="Test processor",
            cpu_count=2,
            liboqs_version="0.16.0",
        ),
        configuration=configuration,
        samples=[sample],
        statistics={
            "ML-KEM-768:keygen": calculate_statistics([sample])
        },
    )


def test_save_report_creates_json_file(tmp_path) -> None:
    report = create_report("test-001")

    output_path = save_report(report, tmp_path)

    assert output_path.exists()
    assert output_path.name == "experiment-test-001.json"

    data = json.loads(output_path.read_text(encoding="utf-8"))

    assert data["experiment_id"] == "test-001"
    assert data["samples"][0]["algorithm"] == "ML-KEM-768"
    assert data["statistics"]["ML-KEM-768:keygen"]["sample_count"] == 1
    assert data["configuration"]["initial_batch_size"] == 10
    assert data["configuration"]["max_batch_size"] == 100_000
    assert data["configuration"]["cpu_batch_repetitions"] == 5


def test_save_report_creates_output_directory(tmp_path) -> None:
    output_directory = tmp_path / "nested" / "results"

    output_path = save_report(
        create_report("test-002"),
        output_directory,
    )

    assert output_path.exists()


def test_save_report_rejects_duplicate_identifier(tmp_path) -> None:
    report = create_report("test-003")

    save_report(report, tmp_path)

    with pytest.raises(FileExistsError):
        save_report(report, tmp_path)


@pytest.mark.parametrize(
    "experiment_id",
    ["", "../invalid", "folder\\invalid"],
)
def test_save_report_rejects_invalid_identifier(
    tmp_path,
    experiment_id: str,
) -> None:
    report = create_report(experiment_id)

    with pytest.raises(ValueError, match="Invalid experiment identifier"):
        save_report(report, tmp_path)
