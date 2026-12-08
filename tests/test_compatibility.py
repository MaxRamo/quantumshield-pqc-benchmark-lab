
from quantumshield.benchmarks.compatibility import check_compatibility


def create_report() -> dict:
    """Create a minimal benchmark report for compatibility tests."""

    return {
        "warmup_runs": 2,
        "iterations": 10,
        "environment": {
            "quantumshield_version": "0.1.0",
            "python_version": "3.12.10",
            "implementation": "cpython",
            "operating_system": "Windows",
            "operating_system_release": "10",
            "machine_architecture": "AMD64",
            "processor": "Intel64 Family 6 Model 122 Stepping 8, GenuineIntel",
            "cpu_count": 2,
            "liboqs_version": "0.16.0",
        },
        "statistics": {
            "ML-KEM-768:keygen": {
                "median_ns": 1000,
                "p95_ns": 1200,
            }
        },
    }


def test_identical_experiments_are_compatible() -> None:
    reference = create_report()
    candidate = create_report()

    result = check_compatibility(reference, candidate)

    assert result.is_comparable
    assert result.blocking_issues == ()
    assert result.warnings == ()


def test_different_liboqs_versions_block_comparison() -> None:
    reference = create_report()
    candidate = create_report()
    candidate["environment"]["liboqs_version"] = "0.17.0"

    result = check_compatibility(reference, candidate)

    assert not result.is_comparable
    assert "Critical environment difference: liboqs_version" in (
        result.blocking_issues
    )


def test_different_python_versions_generate_warning() -> None:
    reference = create_report()
    candidate = create_report()
    candidate["environment"]["python_version"] = "3.13.0"

    result = check_compatibility(reference, candidate)

    assert result.is_comparable
    assert "Environment difference: python_version" in result.warnings


def test_different_iterations_generate_warning() -> None:
    reference = create_report()
    candidate = create_report()
    candidate["iterations"] = 100

    result = check_compatibility(reference, candidate)

    assert result.is_comparable
    assert "Benchmark configuration difference: iterations" in (
        result.warnings
    )
