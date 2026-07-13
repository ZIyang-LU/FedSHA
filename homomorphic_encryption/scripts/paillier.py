"""Minimal Paillier additive HE utilities for microbenchmarking.

This module is intentionally small and dependency-free. It is suitable for
controlled timing experiments, not production cryptography.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass


def _is_probable_prime(n: int, rounds: int = 12) -> bool:
    if n < 2:
        return False
    small_primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False

    d = n - 1
    s = 0
    while d % 2 == 0:
        s += 1
        d //= 2

    for _ in range(rounds):
        a = random.randrange(2, n - 2)
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _generate_prime(bits: int) -> int:
    while True:
        candidate = random.getrandbits(bits)
        candidate |= (1 << (bits - 1))
        candidate |= 1
        if _is_probable_prime(candidate):
            return candidate


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b)


def _modinv(a: int, n: int) -> int:
    return pow(a, -1, n)


@dataclass
class PaillierPublicKey:
    n: int
    g: int
    n2: int

    @property
    def ciphertext_bytes(self) -> int:
        return (self.n2.bit_length() + 7) // 8


@dataclass
class PaillierPrivateKey:
    lam: int
    mu: int


@dataclass
class PaillierKeypair:
    public: PaillierPublicKey
    private: PaillierPrivateKey
    keygen_seconds: float


def generate_keypair(bits: int = 1024, seed: int | None = None) -> PaillierKeypair:
    if seed is not None:
        random.seed(seed)

    start = time.perf_counter()
    half = bits // 2
    p = _generate_prime(half)
    q = _generate_prime(bits - half)
    while p == q:
        q = _generate_prime(bits - half)

    n = p * q
    n2 = n * n
    g = n + 1
    lam = _lcm(p - 1, q - 1)
    x = pow(g, lam, n2)
    l_value = (x - 1) // n
    mu = _modinv(l_value, n)
    elapsed = time.perf_counter() - start
    return PaillierKeypair(
        public=PaillierPublicKey(n=n, g=g, n2=n2),
        private=PaillierPrivateKey(lam=lam, mu=mu),
        keygen_seconds=elapsed,
    )


def encode_signed(value: int, n: int) -> int:
    return value % n


def decode_signed(value: int, n: int) -> int:
    if value > n // 2:
        return value - n
    return value


def encrypt(pub: PaillierPublicKey, value: int) -> int:
    m = encode_signed(value, pub.n)
    while True:
        r = random.randrange(1, pub.n)
        if math.gcd(r, pub.n) == 1:
            break
    # With g=n+1, g^m mod n^2 = 1 + m*n.
    return ((1 + m * pub.n) * pow(r, pub.n, pub.n2)) % pub.n2


def add(pub: PaillierPublicKey, left: int, right: int) -> int:
    return (left * right) % pub.n2


def decrypt(pub: PaillierPublicKey, priv: PaillierPrivateKey, ciphertext: int) -> int:
    x = pow(ciphertext, priv.lam, pub.n2)
    l_value = (x - 1) // pub.n
    return decode_signed((l_value * priv.mu) % pub.n, pub.n)
