
import pytest

from quantumshield.benchmarks.suite import BenchmarkSuite


class FakeKemProvider:
    algorithm_name = "FAKE-KEM"

    def generate_keypair(self) -> bytes:
        return b"public-key"

    def encapsulate(self, public_key: bytes) -> tuple[bytes, bytes]:
        assert public_key == b"public-key"
        return b"ciphertext", b"shared-secret"

    def decapsulate(self, ciphertext: bytes) -> bytes:
        assert ciphertext == b"ciphertext"
        return b"shared-secret"


class FakeSignatureProvider:
    algorithm_name = "FAKE-SIGNATURE"

    def generate_keypair(self) -> bytes:
        return b"public-key"

    def sign(self, message: bytes) -> bytes:
        return b"signature:" + message

    def verify(
        self,
        message: bytes,
        signature: bytes,
        public_key: bytes,
    ) -> bool:
        return (
            public_key == b"public-key"
            and signature == b"signature:" + message
        )


class InvalidKemProvider(FakeKemProvider):
    def decapsulate(self, ciphertext: bytes) -> bytes:
        return b"invalid-secret"


class InvalidSignatureProvider(FakeSignatureProvider):
    def verify(
        self,
        message: bytes,
        signature: bytes,
        public_key: bytes,
    ) -> bool:
        return False


def test_kem_suite_collects_all_operations() -> None:
    suite = BenchmarkSuite(warmup_runs=0, iterations=2)

    samples = suite.run_kem(FakeKemProvider())

    assert len(samples) == 6
    assert {sample.operation for sample in samples} == {
        "keygen",
        "encapsulation",
        "decapsulation",
    }
    assert all(sample.algorithm == "FAKE-KEM" for sample in samples)


def test_signature_suite_collects_all_operations() -> None:
    suite = BenchmarkSuite(warmup_runs=0, iterations=2)
    message = b"QuantumShield test message"

    samples = suite.run_signature(FakeSignatureProvider(), message)

    assert len(samples) == 6
    assert {sample.operation for sample in samples} == {
        "keygen",
        "sign",
        "verify",
    }
    assert all(
        sample.algorithm == "FAKE-SIGNATURE"
        for sample in samples
    )


def test_kem_suite_rejects_invalid_shared_secret() -> None:
    suite = BenchmarkSuite(warmup_runs=0, iterations=2)

    with pytest.raises(RuntimeError, match="KEM functional check failed"):
        suite.run_kem(InvalidKemProvider())


def test_signature_suite_rejects_invalid_signature() -> None:
    suite = BenchmarkSuite(warmup_runs=0, iterations=2)

    with pytest.raises(
        RuntimeError,
        match="Signature functional check failed",
    ):
        suite.run_signature(
            InvalidSignatureProvider(),
            b"QuantumShield test message",
        )
