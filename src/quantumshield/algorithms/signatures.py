
from quantumshield.native import oqs


class LiboqsSignatureProvider:
    """liboqs implementation of the digital signature provider interface."""

    def __init__(self, algorithm_name: str) -> None:
        self.algorithm_name = algorithm_name
        self._signature = oqs.Signature(algorithm_name)

    def generate_keypair(self) -> bytes:
        return self._signature.generate_keypair()

    def sign(self, message: bytes) -> bytes:
        return self._signature.sign(message)

    def verify(
        self,
        message: bytes,
        signature: bytes,
        public_key: bytes,
    ) -> bool:
        return self._signature.verify(message, signature, public_key)
