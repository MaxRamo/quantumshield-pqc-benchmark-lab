
from typing import Protocol


class KemProvider(Protocol):
    """Interface for post-quantum key encapsulation algorithms."""

    algorithm_name: str

    def generate_keypair(self) -> bytes:
        """Generate a public and private key pair."""
        ...

    def encapsulate(self, public_key: bytes) -> tuple[bytes, bytes]:
        """Generate a ciphertext and shared secret."""
        ...

    def decapsulate(self, ciphertext: bytes) -> bytes:
        """Recover the shared secret from a ciphertext."""
        ...


class SignatureProvider(Protocol):
    """Interface for post-quantum digital signature algorithms."""

    algorithm_name: str

    def generate_keypair(self) -> bytes:
        """Generate a public and private key pair."""
        ...

    def sign(self, message: bytes) -> bytes:
        """Sign a message using the private key."""
        ...

    def verify(
        self,
        message: bytes,
        signature: bytes,
        public_key: bytes,
    ) -> bool:
        """Verify a digital signature."""
        ...
