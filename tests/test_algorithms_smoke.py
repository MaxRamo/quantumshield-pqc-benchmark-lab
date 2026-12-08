
import pytest

from quantumshield.native import oqs

MESSAGE = b"QuantumShield PQC Benchmark Laboratory"


def test_ml_kem_768_roundtrip() -> None:
    with oqs.KeyEncapsulation("ML-KEM-768") as kem:
        public_key = kem.generate_keypair()
        ciphertext, sender_secret = kem.encap_secret(public_key)
        receiver_secret = kem.decap_secret(ciphertext)

        assert sender_secret == receiver_secret
        assert len(public_key) == 1184
        assert len(ciphertext) == 1088


@pytest.mark.parametrize(
    ("algorithm", "expected_public_key_size", "expected_signature_size"),
    [
        ("ML-DSA-65", 1952, 3309),
        ("SLH_DSA_PURE_SHA2_128S", 32, 7856),
    ],
)
def test_signature_algorithm(
    algorithm: str,
    expected_public_key_size: int,
    expected_signature_size: int,
) -> None:
    with oqs.Signature(algorithm) as signature:
        public_key = signature.generate_keypair()
        signed_message = signature.sign(MESSAGE)

        assert signature.verify(MESSAGE, signed_message, public_key)
        assert len(public_key) == expected_public_key_size
        assert len(signed_message) == expected_signature_size
