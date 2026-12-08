
from unittest.mock import MagicMock, patch

import pytest

from quantumshield.benchmarks.experiment import run_experiment
from quantumshield.benchmarks.models import (
    BatchCpuSample,
    BenchmarkSample,
)
from quantumshield.metrics.cpu_statistics import CpuBatchStatistics


@patch("quantumshield.benchmarks.experiment.collect_environment_metadata")
@patch("quantumshield.benchmarks.experiment.BenchmarkSuite")
@patch("quantumshield.benchmarks.experiment.AlgorithmRegistry")
def test_run_experiment_includes_batch_cpu_and_stability_statistics(
    mock_registry: MagicMock,
    mock_suite_class: MagicMock,
    mock_environment: MagicMock,
) -> None:
    environment = MagicMock()
    mock_environment.return_value = environment

    kem_provider = MagicMock()
    mldsa_provider = MagicMock()
    slhdsa_provider = MagicMock()

    mock_registry.get_kem.return_value = kem_provider
    mock_registry.get_signature.side_effect = [
        mldsa_provider,
        slhdsa_provider,
    ]

    suite = mock_suite_class.return_value

    suite.run_kem.return_value = [
        BenchmarkSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            duration_ns=100_000,
        ),
        BenchmarkSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            duration_ns=300_000,
        ),
    ]

    suite.run_signature.side_effect = [
        [
            BenchmarkSample(
                operation="sign",
                algorithm="ML-DSA-65",
                duration_ns=200_000,
            ),
            BenchmarkSample(
                operation="sign",
                algorithm="ML-DSA-65",
                duration_ns=400_000,
            ),
        ],
        [
            BenchmarkSample(
                operation="sign",
                algorithm="SLH_DSA_PURE_SHA2_128S",
                duration_ns=300_000,
            ),
            BenchmarkSample(
                operation="sign",
                algorithm="SLH_DSA_PURE_SHA2_128S",
                duration_ns=500_000,
            ),
        ],
    ]

    suite.run_kem_cpu_batches.return_value = [
        BatchCpuSample(
            operation="keygen",
            algorithm="ML-KEM-768",
            batch_size=10,
            repetition=1,
            cpu_duration_ns=1_000_000,
            wall_duration_ns=1_100_000,
        )
    ]

    suite.run_signature_cpu_batches.side_effect = [
        [
            BatchCpuSample(
                operation="sign",
                algorithm="ML-DSA-65",
                batch_size=10,
                repetition=1,
                cpu_duration_ns=2_000_000,
                wall_duration_ns=2_100_000,
            )
        ],
        [
            BatchCpuSample(
                operation="sign",
                algorithm="SLH_DSA_PURE_SHA2_128S",
                batch_size=10,
                repetition=1,
                cpu_duration_ns=3_000_000,
                wall_duration_ns=3_100_000,
            )
        ],
    ]

    report = run_experiment(warmup_runs=2, iterations=5)

    assert len(report.samples) == 6
    assert len(report.batch_cpu_samples) == 3

    assert len(report.statistics) == 3
    assert len(report.cpu_statistics) == 3
    assert len(report.stability_statistics) == 3

    expected_stability = {
        "ML-KEM-768:keygen": {
            "mean_ns": 200_000,
            "coefficient_variation_percent": 70.7106781187,
        },
        "ML-DSA-65:sign": {
            "mean_ns": 300_000,
            "coefficient_variation_percent": 47.1404520791,
        },
        "SLH_DSA_PURE_SHA2_128S:sign": {
            "mean_ns": 400_000,
            "coefficient_variation_percent": 35.3553390593,
        },
    }

    for key, expected in expected_stability.items():
        stability = report.stability_statistics[key]

        assert stability.sample_count == 2
        assert stability.mean_ns == pytest.approx(expected["mean_ns"])
        assert stability.standard_deviation_ns == pytest.approx(
            141_421.3562373095
        )
        assert stability.coefficient_variation_percent == pytest.approx(
            expected["coefficient_variation_percent"]
        )

    assert report.statistics["ML-KEM-768:keygen"].sample_count == 2

    kem_stats = report.cpu_statistics["ML-KEM-768:keygen"]
    assert isinstance(kem_stats, CpuBatchStatistics)
    assert kem_stats.cpu_mean_ns_per_operation == 100_000
    assert kem_stats.wall_mean_ns_per_operation == 110_000

    mldsa_stats = report.cpu_statistics["ML-DSA-65:sign"]
    assert mldsa_stats.cpu_mean_ns_per_operation == 200_000

    slhdsa_stats = report.cpu_statistics[
        "SLH_DSA_PURE_SHA2_128S:sign"
    ]
    assert slhdsa_stats.cpu_mean_ns_per_operation == 300_000

    report_dict = report.to_dict()

    assert "statistics" in report_dict
    assert "cpu_statistics" in report_dict
    assert "stability_statistics" in report_dict

    for key, expected in expected_stability.items():
        serialized_stability = report_dict["stability_statistics"][key]

        assert serialized_stability["sample_count"] == 2
        assert serialized_stability["standard_deviation_ns"] == pytest.approx(
            141_421.3562373095
        )
        assert serialized_stability["coefficient_variation_percent"] == (
            pytest.approx(expected["coefficient_variation_percent"])
        )

    mock_registry.get_kem.assert_called_once_with("ML-KEM-768")
    assert mock_registry.get_signature.call_count == 2

    suite.run_kem.assert_called_once_with(kem_provider)
    assert suite.run_signature.call_count == 2
    suite.run_kem_cpu_batches.assert_called_once()
    assert suite.run_signature_cpu_batches.call_count == 2


def test_run_experiment_rejects_negative_warmup_runs() -> None:
    with pytest.raises(ValueError, match="Warmup runs cannot be negative"):
        run_experiment(warmup_runs=-1)


def test_run_experiment_rejects_invalid_iterations() -> None:
    with pytest.raises(ValueError, match="Iterations must be at least 1"):
        run_experiment(iterations=0)
