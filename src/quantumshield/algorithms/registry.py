
from quantumshield.algorithms.interfaces import KemProvider, SignatureProvider
from quantumshield.algorithms.kem import LiboqsKemProvider
from quantumshield.algorithms.signatures import LiboqsSignatureProvider


class AlgorithmRegistry:
    """Central registry for supported post-quantum algorithms."""

    KEM_ALGORITHMS = (
        "ML-KEM-512",
        "ML-KEM-768",
        "ML-KEM-1024",
    )

    SIGNATURE_ALGORITHMS = (
        "ML-DSA-44",
        "ML-DSA-65",
        "ML-DSA-87",
        "SLH_DSA_PURE_SHA2_128S",
    )

    @classmethod
    def get_kem(cls, algorithm_name: str) -> KemProvider:
        if algorithm_name not in cls.KEM_ALGORITHMS:
            raise ValueError(f"Unsupported KEM algorithm: {algorithm_name}")

        return LiboqsKemProvider(algorithm_name)

    @classmethod
    def get_signature(cls, algorithm_name: str) -> SignatureProvider:
        if algorithm_name not in cls.SIGNATURE_ALGORITHMS:
            raise ValueError(
                f"Unsupported signature algorithm: {algorithm_name}"
            )

        return LiboqsSignatureProvider(algorithm_name)
