# QuantumShield

**Post-Quantum Cryptography Benchmark Laboratory**

QuantumShield is a Python-based laboratory for benchmarking and analyzing post-quantum cryptographic algorithms through the Open Quantum Safe (OQS) ecosystem.

The project focuses on reproducible measurements, performance statistics, CPU benchmarking, experiment metadata, report integrity, and comparison between benchmark experiments.

> **Project status:** Active research and development — version 0.1.0.

## Current capabilities

### Supported algorithms

The current tested configuration includes:

| Algorithm | Standard | Cryptographic role |
|---|---|---|
| ML-KEM-768 | FIPS 203 | Key encapsulation mechanism |
| ML-DSA-65 | FIPS 204 | Digital signatures |
| SLH-DSA-SHA2-128s | FIPS 205 | Digital signatures |

The registry includes additional parameter sets, but the table above identifies the configurations tested in the current experimental environment.

### Benchmark operations

**ML-KEM**
- Key generation
- Encapsulation
- Decapsulation

**ML-DSA and SLH-DSA**
- Key generation
- Signing
- Verification

### Measurement and analysis

- Individual operation timing in nanoseconds.
- Warm-up runs and configurable benchmark iterations.
- Wall-clock and CPU-time measurements.
- CPU batch benchmarking.
- Descriptive statistics: minimum, maximum, mean, median, P95, and P99.
- Stability analysis using sample standard deviation and coefficient of variation.
- Experiment environment metadata.
- JSON experiment reports.
- Report integrity validation.
- Experiment compatibility checks and performance comparisons.

## Architecture

```text
src/quantumshield/
├── algorithms/
│   ├── interfaces.py
│   ├── kem.py
│   ├── signatures.py
│   └── registry.py
├── benchmarks/
│   ├── comparison.py
│   ├── compatibility.py
│   ├── environment.py
│   ├── experiment.py
│   ├── integrity.py
│   ├── models.py
│   ├── report.py
│   ├── runner.py
│   ├── storage.py
│   └── suite.py
├── metrics/
│   ├── cpu_statistics.py
│   ├── stability.py
│   └── statistics.py
├── native.py
└── main.py

tests/
results/
```

## Requirements

- Python 3.12 or newer.
- [uv](https://docs.astral.sh/uv/).
- Native [liboqs](https://github.com/open-quantum-safe/liboqs).
- A compatible platform and native library configuration supported by `liboqs-python`.

The current Windows development environment uses MSYS2 UCRT64 and the native `liboqs-9.dll` library.

## Installation

Clone the repository:

```powershell
git clone https://github.com/MaxRamo/quantumshield-pqc-benchmark-lab.git
cd quantumshield-pqc-benchmark-lab
```

Synchronize the project environment:

```powershell
uv sync
```

### Native library configuration on Windows

QuantumShield uses `QUANTUMSHIELD_OQS_DLL_DIR` to locate the directory containing `liboqs-9.dll`.

For an MSYS2 UCRT64 installation:

```powershell
$env:QUANTUMSHIELD_OQS_DLL_DIR = "C:\msys64\ucrt64\bin"
```

The loader configures `OQS_INSTALL_PATH` automatically when it is not already defined.

If liboqs is installed elsewhere, set `QUANTUMSHIELD_OQS_DLL_DIR` to the directory containing the native DLL.

## Running a benchmark

Run the application:

```powershell
uv run quantumshield
```

The default command executes a benchmark experiment with two warm-up runs and ten measurement iterations.

Experiment reports are saved as JSON files in the `results/` directory.

## Development and testing

Run the complete test suite:

```powershell
uv run pytest tests -v
```

Run Ruff:

```powershell
uv run ruff check .
```

## Scientific methodology and limitations

QuantumShield is an experimental benchmarking and analysis platform.

Its measurements are influenced by hardware, operating system scheduling, CPU frequency scaling, native library versions, compiler configuration, and background system activity.

For meaningful comparisons, experiments should be performed under controlled and documented conditions.

Statistical stability measurements describe observed dispersion; they do not establish statistical significance or guarantee measurement independence.

Historical reports may have been generated before newer report fields were introduced. Their original contents are preserved rather than retroactively modified.

**QuantumShield is not a cryptographic security certification, formal verification system, or independent security audit.** Benchmark performance does not establish cryptographic security.

## Technology stack

- Python
- liboqs
- liboqs-python
- uv
- pytest
- Ruff

## Project direction

QuantumShield is being developed toward a reproducible research platform for post-quantum cryptography performance evaluation, statistical analysis, and experimental comparison.

Future development will focus on stronger statistical methodology, measurement diagnostics, and expanded benchmarking capabilities.

## License

License information will be added when the project license is established.