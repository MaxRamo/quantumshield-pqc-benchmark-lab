
import os
import platform
import sys
from dataclasses import asdict, dataclass

from quantumshield import __version__
from quantumshield.native import oqs


@dataclass(frozen=True, slots=True)
class EnvironmentMetadata:
    """Describes the environment used for a benchmark experiment."""

    quantumshield_version: str
    python_version: str
    implementation: str
    operating_system: str
    operating_system_release: str
    machine_architecture: str
    processor: str
    cpu_count: int
    liboqs_version: str

    def to_dict(self) -> dict[str, str | int]:
        """Convert environment metadata into a JSON-compatible dictionary."""

        return asdict(self)


def collect_environment_metadata() -> EnvironmentMetadata:
    """Collect system and cryptographic library information."""

    return EnvironmentMetadata(
        quantumshield_version=__version__,
        python_version=platform.python_version(),
        implementation=sys.implementation.name,
        operating_system=platform.system(),
        operating_system_release=platform.release(),
        machine_architecture=platform.machine(),
        processor=platform.processor() or "Unknown",
        cpu_count=os.cpu_count() or 1,
        liboqs_version=oqs.oqs_version(),
    )
