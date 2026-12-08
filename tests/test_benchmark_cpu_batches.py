
from unittest.mock import Mock

import pytest

from quantumshield.benchmarks.suite import BenchmarkSuite


def test_kem_cpu_batches_collects_all_operations():
    provider = Mock()
    provider.algorithm_name = "ML-KEM-768"
    provider.generate_keypair.return_value = b"public-key"
    provider.encapsulate.return_value = (b"ciphertext", b"shared-secret")
    provider.decapsulate.return_value = b"shared-secret"

    suite = BenchmarkSuite()

    samples = suite.run_kem_cpu_batches(
        provider=provider,
        batch_size=2,
        repetitions=2,
        warmup_batches=0,
    )

    assert len(samples) == 6
    assert {sample.operation for sample in samples} == {
        "keygen",
        "encapsulation",
        "decapsulation",
    }
    assert all(sample.algorithm == "ML-KEM-768" for sample in samples)
    assert all(sample.batch_size == 2 for sample in samples)
    assert all(sample.cpu_duration_ns >= 0 for sample in samples)
    assert all(sample.wall_duration_ns >= 0 for sample in samples)


def test_kem_cpu_batches_rejects_invalid_functional_check():
    provider = Mock()
    provider.algorithm_name = "ML-KEM-768"
    provider.generate_keypair.return_value = b"public-key"
    provider.encapsulate.return_value = (b"ciphertext", b"expected-secret")
    provider.decapsulate.return_value = b"wrong-secret"

    suite = BenchmarkSuite()

    with pytest.raises(RuntimeError, match="KEM functional check failed"):
        suite.run_kem_cpu_batches(
            provider=provider,
            batch_size=1,
            repetitions=1,
            warmup_batches=0,
        )


def test_signature_cpu_batches_collects_all_operations():
    provider = Mock()
    provider.algorithm_name = "ML-DSA-65"
    provider.generate_keypair.return_value = b"public-key"
    provider.sign.return_value = b"signature"
    provider.verify.return_value = True

    suite = BenchmarkSuite()
    message = b"QuantumShield test message"

    samples = suite.run_signature_cpu_batches(
        provider=provider,
        message=message,
        batch_size=2,
        repetitions=2,
        warmup_batches=0,
    )

    assert len(samples) == 6
    assert {sample.operation for sample in samples} == {
        "keygen",
        "sign",
        "verify",
    }
    assert all(sample.algorithm == "ML-DSA-65" for sample in samples)
    assert all(sample.batch_size == 2 for sample in samples)
    assert all(sample.cpu_duration_ns >= 0 for sample in samples)
    assert all(sample.wall_duration_ns >= 0 for sample in samples)


def test_signature_cpu_batches_rejects_invalid_functional_check():
    provider = Mock()
    provider.algorithm_name = "ML-DSA-65"
    provider.generate_keypair.return_value = b"public-key"
    provider.sign.return_value = b"signature"
    provider.verify.return_value = False

    suite = BenchmarkSuite()

    with pytest.raises(
        RuntimeError,
        match="Signature functional check failed",
    ):
        suite.run_signature_cpu_batches(
            provider=provider,
            message=b"QuantumShield test message",
            batch_size=1,
            repetitions=1,
            warmup_batches=0,
        )
