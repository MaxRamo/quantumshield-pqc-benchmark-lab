
from quantumshield.native import oqs


class LiboqsKemProvider:
    """liboqs implementation of the KEM provider interface."""

    def __init__(self, algorithm_name: str) -> None:
        self.algorithm_name = algorithm_name
        self._kem = oqs.KeyEncapsulation(algorithm_name)

    def generate_keypair(self) -> bytes:
        return self._kem.generate_keypair()

    def encapsulate(self, public_key: bytes) -> tuple[bytes, bytes]:
        return self._kem.encap_secret(public_key)

    def decapsulate(self, ciphertext: bytes) -> bytes:
        return self._kem.decap_secret(ciphertext)
