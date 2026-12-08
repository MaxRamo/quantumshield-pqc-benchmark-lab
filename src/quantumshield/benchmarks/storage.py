
import json
from pathlib import Path

from quantumshield.benchmarks.report import ExperimentReport


def save_report(
    report: ExperimentReport,
    output_directory: Path = Path("results"),
) -> Path:
    """Save an experiment report as a new JSON file."""

    if (
        not report.experiment_id
        or Path(report.experiment_id).name != report.experiment_id
    ):
        raise ValueError("Invalid experiment identifier")

    output_directory.mkdir(parents=True, exist_ok=True)

    output_path = output_directory / (
        f"experiment-{report.experiment_id}.json"
    )

    with output_path.open("x", encoding="utf-8") as file:
        json.dump(
            report.to_dict(),
            file,
            indent=4,
            ensure_ascii=False,
        )

    return output_path
