
from quantumshield.algorithms.interfaces import KemProvider, SignatureProvider
from quantumshield.benchmarks.models import BatchCpuSample, BenchmarkSample
from quantumshield.benchmarks.runner import BenchmarkRunner


class BenchmarkSuite:
    """Coordinates benchmark operations for post-quantum algorithms."""

    def __init__(
        self,
        warmup_runs: int = 3,
        iterations: int = 100,
    ) -> None:
        self.runner = BenchmarkRunner(
            warmup_runs=warmup_runs,
            iterations=iterations,
        )

    def run_kem(self, provider: KemProvider) -> list[BenchmarkSample]:
        """Benchmark key generation, encapsulation, and decapsulation."""

        algorithm = provider.algorithm_name

        samples = self.runner.run(
            provider.generate_keypair,
            "keygen",
            algorithm,
        )

        public_key = provider.generate_keypair()
        ciphertext, expected_secret = provider.encapsulate(public_key)
        recovered_secret = provider.decapsulate(ciphertext)

        if recovered_secret != expected_secret:
            raise RuntimeError(
                f"KEM functional check failed for {algorithm}"
            )

        samples.extend(
            self.runner.run(
                lambda: provider.encapsulate(public_key),
                "encapsulation",
                algorithm,
            )
        )

        samples.extend(
            self.runner.run(
                lambda: provider.decapsulate(ciphertext),
                "decapsulation",
                algorithm,
            )
        )

        return samples

    def run_signature(
        self,
        provider: SignatureProvider,
        message: bytes,
    ) -> list[BenchmarkSample]:
        """Benchmark key generation, signing, and verification."""

        algorithm = provider.algorithm_name

        samples = self.runner.run(
            provider.generate_keypair,
            "keygen",
            algorithm,
        )

        public_key = provider.generate_keypair()
        signature = provider.sign(message)

        if not provider.verify(message, signature, public_key):
            raise RuntimeError(
                f"Signature functional check failed for {algorithm}"
            )

        samples.extend(
            self.runner.run(
                lambda: provider.sign(message),
                "sign",
                algorithm,
            )
        )

        samples.extend(
            self.runner.run(
                lambda: provider.verify(message, signature, public_key),
                "verify",
                algorithm,
            )
        )

        return samples

    def _resolve_batch_size(
        self,
        operation,
        batch_size: int,
        target_batch_duration_ns: int | None,
        max_batch_size: int,
    ) -> int:
        """Return a fixed or calibrated batch size."""

        if target_batch_duration_ns is None:
            return batch_size

        return self.runner.calibrate_batch_size(
            operation=operation,
            target_duration_ns=target_batch_duration_ns,
            max_batch_size=max_batch_size,
        )

    def run_kem_cpu_batches(
        self,
        provider: KemProvider,
        batch_size: int,
        repetitions: int = 5,
        warmup_batches: int = 1,
        target_batch_duration_ns: int | None = None,
        max_batch_size: int = 100_000,
    ) -> list[BatchCpuSample]:
        """Measure accumulated CPU and wall-clock time for KEM operations."""

        algorithm = provider.algorithm_name

        keygen_size = self._resolve_batch_size(
            provider.generate_keypair,
            batch_size,
            target_batch_duration_ns,
            max_batch_size,
        )

        samples = self.runner.run_batch_cpu(
            provider.generate_keypair,
            "keygen",
            algorithm,
            keygen_size,
            repetitions,
            warmup_batches,
        )

        public_key = provider.generate_keypair()
        ciphertext, expected_secret = provider.encapsulate(public_key)
        recovered_secret = provider.decapsulate(ciphertext)

        if recovered_secret != expected_secret:
            raise RuntimeError(
                f"KEM functional check failed for {algorithm}"
            )

        encapsulation_operation = lambda: provider.encapsulate(public_key)
        encapsulation_size = self._resolve_batch_size(
            encapsulation_operation,
            batch_size,
            target_batch_duration_ns,
            max_batch_size,
        )

        samples.extend(
            self.runner.run_batch_cpu(
                encapsulation_operation,
                "encapsulation",
                algorithm,
                encapsulation_size,
                repetitions,
                warmup_batches,
            )
        )

        decapsulation_operation = lambda: provider.decapsulate(ciphertext)
        decapsulation_size = self._resolve_batch_size(
            decapsulation_operation,
            batch_size,
            target_batch_duration_ns,
            max_batch_size,
        )

        samples.extend(
            self.runner.run_batch_cpu(
                decapsulation_operation,
                "decapsulation",
                algorithm,
                decapsulation_size,
                repetitions,
                warmup_batches,
            )
        )

        return samples

    def run_signature_cpu_batches(
        self,
        provider: SignatureProvider,
        message: bytes,
        batch_size: int,
        repetitions: int = 5,
        warmup_batches: int = 1,
        target_batch_duration_ns: int | None = None,
        max_batch_size: int = 100_000,
    ) -> list[BatchCpuSample]:
        """Measure accumulated CPU and wall-clock time for signature operations."""

        algorithm = provider.algorithm_name

        keygen_size = self._resolve_batch_size(
            provider.generate_keypair,
            batch_size,
            target_batch_duration_ns,
            max_batch_size,
        )

        samples = self.runner.run_batch_cpu(
            provider.generate_keypair,
            "keygen",
            algorithm,
            keygen_size,
            repetitions,
            warmup_batches,
        )

        public_key = provider.generate_keypair()
        signature = provider.sign(message)

        if not provider.verify(message, signature, public_key):
            raise RuntimeError(
                f"Signature functional check failed for {algorithm}"
            )

        sign_operation = lambda: provider.sign(message)
        sign_size = self._resolve_batch_size(
            sign_operation,
            batch_size,
            target_batch_duration_ns,
            max_batch_size,
        )

        samples.extend(
            self.runner.run_batch_cpu(
                sign_operation,
                "sign",
                algorithm,
                sign_size,
                repetitions,
                warmup_batches,
            )
        )

        verify_operation = lambda: provider.verify(
            message,
            signature,
            public_key,
        )
        verify_size = self._resolve_batch_size(
            verify_operation,
            batch_size,
            target_batch_duration_ns,
            max_batch_size,
        )

        samples.extend(
            self.runner.run_batch_cpu(
                verify_operation,
                "verify",
                algorithm,
                verify_size,
                repetitions,
                warmup_batches,
            )
        )

        return samples
