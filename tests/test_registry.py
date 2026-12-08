
import pytest

from quantumshield.algorithms.kem import LiboqsKemProvider
from quantumshield.algorithms.registry import AlgorithmRegistry
from quantumshield.algorithms.signatures import LiboqsSignatureProvider


def test_registry_returns_kem_provider():
    provider = AlgorithmRegistry.get_kem("ML-KEM-768")

    assert isinstance(provider, LiboqsKemProvider)
    assert provider.algorithm_name == "ML-KEM-768"


def test_registry_returns_signature_provider():
    provider = AlgorithmRegistry.get_signature("ML-DSA-65")

    assert isinstance(provider, LiboqsSignatureProvider)
    assert provider.algorithm_name == "ML-DSA-65"


def test_registry_rejects_unsupported_kem():
    with pytest.raises(ValueError, match="Unsupported KEM algorithm"):
        AlgorithmRegistry.get_kem("INVALID-KEM")


def test_registry_rejects_unsupported_signature():
    with pytest.raises(ValueError, match="Unsupported signature algorithm"):
        AlgorithmRegistry.get_signature("INVALID-SIGNATURE")
