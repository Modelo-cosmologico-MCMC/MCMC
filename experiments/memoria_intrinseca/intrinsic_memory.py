"""T-ORIG-3a / H3: closed intrinsic-memory NULL MODEL, NOT a derivation of the MCMC.

The central two-state degree of freedom is an *internal* Mp/Ep proxy.
N additional qubits are hypothesized internal modes, NOT spatial points.
sigma is an ordering parameter, NOT physical time. No 0D geometry is created.
Units: auxiliary hbar=1. The hypotheses here are to be tested, not canonical.
"""
from __future__ import annotations

from math import comb

import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
PLUS = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2.0)


def model_scales(delta: float, e_bar: float = 1.0, g_bar: float = 1.0) -> tuple[float, float]:
    """Hypothesis eta=e_bar*delta^3, g=g_bar*delta^3; no derivation of g."""
    if not (0 <= delta <= 1):
        raise ValueError("delta must be in [0,1]")
    if e_bar < 0 or g_bar < 0:
        raise ValueError("reference scales must be nonnegative")
    return e_bar * delta**3, g_bar * delta**3


def dephasing_overlap(n: int, g: float, sigma: float) -> float:
    """Off-diagonal coherence magnitude factor for an internal, closed bath."""
    if n < 0:
        raise ValueError("n must be >=0")
    return float(np.cos(2.0 * g * sigma) ** n)


def reduced_dephasing(n: int, eta: float, g: float, sigma: float) -> np.ndarray:
    """Partial trace of |+>_S |+>^N with H=-eta Z_S+g Z_S sum Z_k."""
    off = 0.5 * np.exp(2j * eta * sigma) * dephasing_overlap(n, g, sigma)
    return np.array([[0.5, off], [np.conj(off), 0.5]], dtype=complex)


def full_closed_state(n: int, eta: float, g: float, sigma: float) -> np.ndarray:
    """Exact full pure state; exponential memory use only for n<=12."""
    if n < 0 or n > 12:
        raise ValueError("full state restricted to 0<=n<=12")
    d = 2 ** n
    j = np.arange(d, dtype=np.int64)
    popcount = np.array([int(k).bit_count() for k in j])
    memory_sum = n - 2 * popcount
    amp = np.empty((2, d), dtype=complex)
    for i, z in enumerate([1.0, -1.0]):
        eigenvalue = -eta * z + g * z * memory_sum
        amp[i] = np.exp(-1j * sigma * eigenvalue) / np.sqrt(2.0 * d)
    return amp.reshape(-1)


def partial_trace_memory(psi: np.ndarray) -> np.ndarray:
    if psi.ndim != 1 or len(psi) < 2 or (len(psi) & (len(psi) - 1)):
        raise ValueError("pure-state length must be 2^(N+1)")
    a = psi.reshape(2, -1)
    return a @ a.conj().T


def imperfection_trace_distance(rho: np.ndarray) -> float:
    """I_R=1/2 ||rho - X rho X||_1 for the central internal swap."""
    d = rho - X @ rho @ X
    return float(np.sum(np.abs(np.linalg.eigvalsh(d))) / 2.0)


def signed_orientation(rho: np.ndarray) -> float:
    """<Z>, which is NOT determined by I_R."""
    return float(np.real(np.trace(Z @ rho)))


def purity(rho: np.ndarray) -> float:
    return float(np.real(np.trace(rho @ rho)))


def von_neumann_entropy(rho: np.ndarray) -> float:
    p = np.linalg.eigvalsh(rho).real
    p = p[p > 1e-14]
    return float(-np.sum(p * np.log(p)))


def averaged_orientation_with_mixing(n: int, delta_mix: float, eta: float, g: float,
                                      sigma: float) -> float:
    """Exact <Z> from |+>_S |+>^N, H=-Delta X_S-eta Z_S+g Z_S sum Zk.

    This is a separate conditional route: noncommuting Delta X is required for
    population imbalance. It still does not create 0D or irreversible dynamics.
    """
    if n < 0:
        raise ValueError("n must be >=0")
    total = 0.0
    for k in range(n + 1):
        m = n - 2 * k
        h = eta - g * m
        omega2 = delta_mix**2 + h**2
        if omega2 == 0:
            z = 0.0
        else:
            z = delta_mix * h / omega2 * (1.0 - np.cos(2 * np.sqrt(omega2) * sigma))
        total += comb(n, k) / (2**n) * z
    return float(total)


def global_swap_defect(n: int, eta: float, g: float, sigma: float) -> float:
    """I_R of the full pure state for R=X_S ⊗ I_memory (choice of R is auxiliary)."""
    overlap = np.cos(2.0 * eta * sigma) * dephasing_overlap(n, g, sigma)
    return float(np.sqrt(max(0.0, 1.0 - overlap**2)))


def odd_generator_strength(n: int, eta: float, g: float) -> float:
    """B_ME=||H_- |+>^(N+1)||=sqrt(eta^2+N*g^2) for chosen R."""
    if n < 0:
        raise ValueError("n must be >=0")
    return float(np.sqrt(eta**2 + n * g**2))


def dephasing_regression(delta: float, n: int, sigma: float) -> dict:
    eta, g = model_scales(delta)
    rho = reduced_dephasing(n, eta, g, sigma)
    return {
        "delta": float(delta), "n": int(n), "sigma": float(sigma),
        "I_R": imperfection_trace_distance(rho),
        "signed_orientation": signed_orientation(rho),
        "coherence_abs": float(abs(rho[0, 1]) * 2),
        "reduced_purity": purity(rho),
        "reduced_entropy": von_neumann_entropy(rho),
    }
