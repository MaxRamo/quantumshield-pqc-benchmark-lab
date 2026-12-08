
from quantumshield.benchmarks.experiment import run_and_save_experiment


def main() -> None:
    """Run the QuantumShield benchmark laboratory."""

    print("=" * 60)
    print("QuantumShield PQC Benchmark Laboratory")
    print("Version: 0.1.0")
    print("=" * 60)

    print("\nStarting benchmark experiment...")

    try:
        report, output_path = run_and_save_experiment(
            warmup_runs=2,
            iterations=10,
        )

        print("\nExperiment completed successfully.")
        print(f"Experiment ID: {report.experiment_id}")
        print(f"Started: {report.started_at}")
        print(f"Completed: {report.completed_at}")
        print(f"Individual samples: {len(report.samples)}")
        print(f"CPU batch samples: {len(report.batch_cpu_samples)}")
        print(f"Algorithms tested: {len({sample.algorithm for sample in report.samples})}")
        print(f"Report saved to: {output_path}")

    except Exception as error:
        print(f"\nExperiment failed: {error}")
        raise


if __name__ == "__main__":
    main()
