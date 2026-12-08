
from quantumshield.algorithms.interfaces import KemProvider, SignatureProvider
from quantumshield.algorithms.kem import LiboqsKemProvider
from quantumshield.algorithms.signatures import LiboqsSignatureProvider


def test_ml_kem_provider():
    provider: KemProvider = LiboqsKemProvider("ML-KEM-768")

    public_key = provider.generate_keypair()
    ciphertext, sender_secret = provider.encapsulate(public_key)
    recipient_secret = provider.decapsulate(ciphertext)

    assert sender_secret == recipient_secret


def test_ml_dsa_provider():
    provider: SignatureProvider = LiboqsSignatureProvider("ML-DSA-65")

    public_key = provider.generate_keypair()
    message = b"QuantumShield provider test"
    signature = provider.sign(message)

    assert provider.verify(message, signature, public_key)


def test_slh_dsa_provider():
    provider: SignatureProvider = LiboqsSignatureProvider(
        "SLH_DSA_PURE_SHA2_128S"
    )

    public_key = provider.generate_keypair()
    message = b"QuantumShield provider test"
    signature = provider.sign(message)

    assert provider.verify(message, signature, public_key)
