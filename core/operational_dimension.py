"""E6 de H-BRIDGE-001 (subexpediente H-BRIDGE-001E, «Emergencia de libertades dimensionales»): un criterio operativo de
dimensión que distingue una dirección espacial de una amplitud o un campo nuevos. Candidato; no es canon.

El estudio H-GLOBAL-001 (§15, bloque III) propone la dimensión espectral de un operador de difusión,

    d_s(σ) = −2·d ln P(σ)/d ln σ,   P(σ) = (1/N)·Tr e^{−σL},

y advierte que una amplitud nueva, un campo nuevo y una dimensión espacial nueva son cosas distintas. Este módulo lo
hace operativo. Para el espectro {λ_i} de un operador L ≥ 0 sobre N grados de libertad, la derivada es exacta:

    d_s(σ) = 2σ·⟨λ⟩_σ,   ⟨λ⟩_σ = Σ λ_i e^{−σλ_i} / Σ e^{−σλ_i},

sin diferencias finitas.

**Criterio candidato.** Una estructura tiene d libertades dimensionales si su operador de difusión da una meseta
d_s ≈ d cuya anchura en σ crece sin límite con el número de sitios (escala extensiva). Tres casos de control:
  - una red de d dimensiones con n sitios por lado: meseta d_s ≈ d con anchura ~ 2·log10(n) décadas;
  - un espacio finito de modos (amplitudes) sin sitios, con rigideces λ_k: sin modo cero, d_s = 2σ⟨λ⟩_σ crece sin
    meseta; con modo cero, sube y vuelve a 0. Ninguna anchura crece con el tamaño;
  - los estados internos binarios de d direcciones (hipercubo Q_d, la cadena de álgebras C(d+1, 0) vista como estados):
    d_s tiene un pico proporcional a d, que cuenta direcciones internas, pero no una meseta que escale.

Consecuencia para la cadena: la cascada habilita amplitudes (q_k). Que sean dimensiones exige un soporte con sitios y
conectividad local, y eso es la D-2 del registro («¿PP y AP son dos lugares del soporte o dos estados internos de un
mismo punto?»). Con «dos estados», el criterio no puede cumplirse por construcción. Con «dos lugares», hay que derivar
el grafo del soporte y medir su meseta.

Estatuto: comprobación interna (E8) de un criterio candidato; no deriva ninguna dimensión.
"""

from __future__ import annotations

import itertools
import math

import numpy as np


def spectral_dimension(eigs, sigmas) -> np.ndarray:
    """d_s(σ) = 2σ·⟨λ⟩_σ para el espectro `eigs` (λ ≥ 0), en cada σ de `sigmas`. Exacta: es −2 d ln P/d ln σ con
    P(σ) = (1/N)·Σ e^{−σλ}. Usa el desplazamiento por el λ mínimo para evitar subdesbordamiento."""
    lam = np.asarray(eigs, dtype=float)
    if np.any(lam < -1e-12):
        raise ValueError("el operador de difusión debe ser semidefinido positivo")
    lam = np.clip(lam, 0.0, None)
    out = []
    for s in np.atleast_1d(np.asarray(sigmas, dtype=float)):
        w = np.exp(-s * (lam - lam.min()))
        out.append(2.0 * s * float(np.sum(lam * w) / np.sum(w)))
    return np.asarray(out)


def return_probability(eigs, sigmas) -> np.ndarray:
    """P(σ) = (1/N)·Σ e^{−σλ}: la probabilidad media de retorno del paseo de difusión."""
    lam = np.asarray(eigs, dtype=float)
    return np.asarray([float(np.mean(np.exp(-s * lam))) for s in np.atleast_1d(np.asarray(sigmas, dtype=float))])


def lattice_eigs(n: int, d: int) -> np.ndarray:
    """Espectro exacto del laplaciano de la red periódica de d dimensiones con n sitios por lado:
    λ = Σ_k 2·(1 − cos(2π m_k/n)), m_k = 0…n−1."""
    one = 2.0 * (1.0 - np.cos(2.0 * np.pi * np.arange(n) / n))
    lam = np.zeros(1)
    for _ in range(d):
        lam = (lam[:, None] + one[None, :]).ravel()
    return lam


def hypercube_eigs(d: int) -> np.ndarray:
    """Espectro del laplaciano del hipercubo Q_d (2^d estados internos binarios): λ = 2j con multiplicidad C(d, j)."""
    return np.concatenate([np.full(math.comb(d, j), 2.0 * j) for j in range(d + 1)])


def mode_space_eigs(stiffnesses, zero_mode: bool = False) -> np.ndarray:
    """Un espacio finito de modos (amplitudes sin sitios) con las rigideces dadas; con zero_mode, el modo plano."""
    lam = np.asarray(stiffnesses, dtype=float)
    return np.concatenate([[0.0], lam]) if zero_mode else lam


def plateau(sigmas, ds, target: float, tol: float = 0.1) -> dict:
    """La meseta más ancha con |d_s − target| ≤ tol: sus extremos y su anchura en décadas de σ."""
    s, ds = np.asarray(sigmas, dtype=float), np.asarray(ds, dtype=float)
    ok = np.abs(ds - target) <= tol
    best, start = (0.0, None, None), None
    for i, v in enumerate(itertools.chain(ok, [False])):
        if v and start is None:
            start = i
        if not v and start is not None:
            w = math.log10(s[i - 1] / s[start]) if i - 1 > start else 0.0
            if w > best[0]:
                best = (w, float(s[start]), float(s[i - 1]))
            start = None
    return {"target": target, "tol": tol, "width_decades": best[0], "sigma_from": best[1], "sigma_to": best[2]}


def criterion(eigs_by_size: dict, d: int, sigmas, tol: float = 0.1) -> dict:
    """Criterio candidato: para una familia de estructuras de tamaño creciente (claves: número de sitios), ¿hay meseta
    d_s ≈ d cuya anchura crece con el tamaño? Devuelve las anchuras y si crecen de forma estricta y superan una década
    en el mayor tamaño."""
    widths = {int(k): plateau(sigmas, spectral_dimension(v, sigmas), d, tol)["width_decades"]
              for k, v in sorted(eigs_by_size.items())}
    w = list(widths.values())
    grows = all(b > a for a, b in itertools.pairwise(w)) and w[-1] >= 1.0
    return {"d": d, "widths_by_size": widths, "extensive_plateau": bool(grows)}
