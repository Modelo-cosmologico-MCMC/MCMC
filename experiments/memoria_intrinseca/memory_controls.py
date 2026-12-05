"""Controles con mutante del control nulo de memoria intrínseca (experimento sin letra, fuera del canon).

Se añaden en el repositorio al importar el paquete del 5-dic-2026. Siguen la regla del registro de controles
(validation/controls.py): cada control nombra la función de intrinsic_memory que comprueba y al menos un mutante, la
misma función con un cambio que el control debe detectar. tests/test_intrinsic_memory.py exige que cada control pase con
el original, lo llame de verdad y falle con cada mutante. No entran en el registro oficial porque el experimento queda
separado del canon y del instrumento oficial.

Los tres primeros corresponden a los «controles dirigidos» del informe del Consejo: memoria activa con δ₀ = 0, signo de
η y modos de memoria descartados. Allí cambiaban los argumentos de la llamada; aquí se muta la implementación. Los demás
cubren las puertas de la orden del 5-dic que este control nulo sí puede comprobar: retornos de coherencia, ⟨Z⟩, el
defecto global frente al reducido, la norma del conmutador y la orientación con mezcla no conmutante. Que R actúe sobre
todos los modos internos es otra puerta, que el control nulo no cumple: su R solo actúa sobre el modo central.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable

import intrinsic_memory as M
import numpy as np


@dataclass(frozen=True)
class MemoryControl:
    control_id: str
    claim: str
    target: str                                          # nombre de la función de intrinsic_memory
    check: Callable[[Callable], bool]
    mutants: tuple                                       # ((descripción, implementación mutada), ...)


def run_check(control: MemoryControl, impl: Callable) -> bool:
    """True si el control pasa con esa implementación; una excepción cuenta como fallo."""
    try:
        return bool(control.check(impl))
    except Exception:
        return False


def _kron(ops):
    out = ops[0]
    for o in ops[1:]:
        out = np.kron(out, o)
    return out


def explicit_hamiltonian(n: int, eta: float, g: float) -> np.ndarray:
    """H = −ηZ_s + g·Z_s·Σ_k Z_k construido factor a factor (el modo central es el primero), sin usar intrinsic_memory."""
    H = -eta * _kron([M.Z] + [M.I2] * n)
    for k in range(n):
        ops = [M.Z] + [M.I2] * n
        ops[1 + k] = M.Z
        H = H + g * _kron(ops)
    return H


def central_swap(n: int) -> np.ndarray:
    """R = X_s ⊗ I: el intercambio elegido, solo sobre el modo central."""
    return _kron([M.X] + [M.I2] * n)


def initial_state(n: int) -> np.ndarray:
    return _kron([M.PLUS] * (n + 1))


# ------------------------------------------------------------------ 1. perfecto estacionario
def _check_perfect_is_stationary(model_scales) -> bool:
    eta, g = model_scales(0.0)
    plus = np.outer(M.PLUS, M.PLUS.conj())
    return eta == 0.0 and g == 0.0 and all(np.allclose(M.reduced_dephasing(n, eta, g, s), plus, atol=1e-14)
                                           for n in (0, 1, 4, 16) for s in (0.5, 123.0))


def _scales_with_memory_always_on(delta, e_bar=1.0, g_bar=1.0):
    return e_bar * delta ** 3, g_bar


# ------------------------------------------------------------------ 2. signo de η
def _check_eta_sign(reduced_dephasing) -> bool:
    p, m = reduced_dephasing(3, 0.23, 0.12, 0.87), reduced_dephasing(3, -0.23, 0.12, 0.87)
    return (abs(np.imag(p[0, 1])) > 0.05 and abs(np.imag(p[0, 1]) + np.imag(m[0, 1])) < 1e-14
            and abs(M.imperfection_trace_distance(p) - M.imperfection_trace_distance(m)) < 1e-14)


def _dephasing_blind_to_eta_sign(n, eta, g, sigma):
    return M.reduced_dephasing(n, abs(eta), g, sigma)


# ------------------------------------------------------------------ 3. modos de memoria
def _check_memory_modes(dephasing_overlap) -> bool:
    g, s = 0.25, 1.2
    vals = [abs(dephasing_overlap(n, g, s)) for n in range(9)]
    return (vals[0] == 1.0 and all(b < a for a, b in itertools.pairwise(vals))
            and abs(vals[6] - abs(math.cos(2 * g * s)) ** 6) < 1e-14)


def _overlap_discarding_memory(n, g, sigma):
    return float(np.cos(2.0 * g * sigma) ** 0)


def _overlap_single_mode(n, g, sigma):
    return float(np.cos(2.0 * g * sigma))


# ------------------------------------------------------------------ 4. recurrencia exacta
def _check_exact_revival(reduced_dephasing) -> bool:
    g, eta = 0.2, 0.13
    back = [reduced_dephasing(n, eta, g, math.pi / (2 * g)) for n in (1, 2, 4, 8, 16)]
    lost = reduced_dephasing(3, eta, g, math.pi / (4 * g))
    return all(abs(2 * abs(r[0, 1]) - 1.0) < 1e-13 for r in back) and abs(lost[0, 1]) < 1e-14


def _irreversible_dephasing(n, eta, g, sigma):
    off = 0.5 * np.exp(2j * eta * sigma) * math.exp(-n * (g * sigma) ** 2)
    return np.array([[0.5, off], [np.conj(off), 0.5]], dtype=complex)


# ------------------------------------------------------------------ 5. el desfase no orienta
def _check_no_orientation(reduced_dephasing) -> bool:
    return all(abs(M.signed_orientation(reduced_dephasing(n, 0.23, 0.34, s))) < 1e-14
               for n in (0, 1, 4, 16) for s in (0.1, 0.8, 7.0))


def _dephasing_with_population_drift(n, eta, g, sigma):
    rho = M.reduced_dephasing(n, eta, g, sigma).copy()
    drift = 0.1 * math.sin(2 * eta * sigma)
    rho[0, 0], rho[1, 1] = 0.5 + drift, 0.5 - drift
    return rho


# ------------------------------------------------------------------ 6. defecto global que la traza parcial esconde
def _check_hidden_global_defect(global_swap_defect) -> bool:
    n, g, t = 4, 0.21, 0.9
    psi = M.full_closed_state(n, 0.0, g, t)
    direct = math.sqrt(max(0.0, 1.0 - abs(np.vdot(psi, central_swap(n) @ psi)) ** 2))
    reduced = M.imperfection_trace_distance(M.reduced_dephasing(n, 0.0, g, t))
    glob = global_swap_defect(n, 0.0, g, t)
    return reduced < 1e-14 and glob > 0.5 and abs(glob - direct) < 1e-13


def _defect_of_the_reduced_state(n, eta, g, sigma):
    return M.imperfection_trace_distance(M.reduced_dephasing(n, eta, g, sigma))


# ------------------------------------------------------------------ 7. B_ME = ½‖[H, R]|Ψ₀⟩‖
def _check_commutator_norm(odd_generator_strength) -> bool:
    eta, g = 0.19, 0.27
    for n in (0, 1, 2, 4):
        H, R = explicit_hamiltonian(n, eta, g), central_swap(n)
        direct = 0.5 * float(np.linalg.norm((H @ R - R @ H) @ initial_state(n)))
        if abs(odd_generator_strength(n, eta, g) - direct) > 1e-13:
            return False
    return True


def _memory_counted_once(n, eta, g):
    return float(np.sqrt(eta ** 2 + min(n, 1) * g ** 2))


# ------------------------------------------------------------------ 8. orientación con mezcla no conmutante
def _check_mixing_orientation(averaged_orientation_with_mixing) -> bool:
    delta, eta, t = 0.55, 0.22, 0.7
    om = math.hypot(delta, eta)
    closed = delta * eta / om ** 2 * (1.0 - math.cos(2 * om * t))
    return (abs(averaged_orientation_with_mixing(0, delta, eta, 0.0, t) - closed) < 1e-14
            and averaged_orientation_with_mixing(8, 0.0, 0.2, 0.3, 1.25) == 0.0
            and averaged_orientation_with_mixing(0, delta, eta, 0.0, 0.01) > 0.0)


def _mixing_with_flipped_sign(n, delta_mix, eta, g, sigma):
    return -M.averaged_orientation_with_mixing(n, delta_mix, eta, g, sigma)


CONTROLS = (
    MemoryControl("MEM/perfecto-estacionario", "con δ₀ = 0 los acoplos se anulan y el estado no cambia con σ, con cualquier N",
                  "model_scales", _check_perfect_is_stationary,
                  (("memoria siempre activa: g no escala con δ₀³", _scales_with_memory_always_on),)),
    MemoryControl("MEM/signo-de-eta", "invertir η invierte la fase de la coherencia y deja igual el defecto I_R",
                  "reduced_dephasing", _check_eta_sign,
                  (("dinámica ciega al signo de η", _dephasing_blind_to_eta_sign),)),
    MemoryControl("MEM/modos-de-memoria", "la coherencia reducida es cos(2gσ)^N: cada modo de memoria la atenúa",
                  "dephasing_overlap", _check_memory_modes,
                  (("memoria descartada (N = 0)", _overlap_discarding_memory),
                   ("un solo modo, sea cual sea N", _overlap_single_mode))),
    MemoryControl("MEM/recurrencia-exacta", "la coherencia vuelve a 1 en σ = π/(2g) con todo N finito y se anula en π/(4g)",
                  "reduced_dephasing", _check_exact_revival,
                  (("decoherencia irreversible (gaussiana)", _irreversible_dephasing),)),
    MemoryControl("MEM/orientacion-nula", "el desfase diagonal deja ⟨Z_s⟩ = 0: no orienta una Unidad Dual equilibrada",
                  "reduced_dephasing", _check_no_orientation,
                  (("deriva de poblaciones con η", _dephasing_with_population_drift),)),
    MemoryControl("MEM/defecto-global-oculto", "con η = 0 y g ≠ 0 el defecto de intercambio global es > 0.5 y el reducido es 0",
                  "global_swap_defect", _check_hidden_global_defect,
                  (("defecto medido sobre el estado reducido", _defect_of_the_reduced_state),)),
    MemoryControl("MEM/norma-del-conmutador", "B_ME = ½‖[H, R]|Ψ₀⟩‖ = √(η² + N·g²), con H y R construidos factor a factor",
                  "odd_generator_strength", _check_commutator_norm,
                  (("la memoria contada una sola vez", _memory_counted_once),)),
    MemoryControl("MEM/orientacion-con-mezcla", "con −ΔX_s y N = 0, ⟨Z_s⟩ = Δη/(Δ² + η²)·(1 − cos 2Ωσ); sin Δ, nada",
                  "averaged_orientation_with_mixing", _check_mixing_orientation,
                  (("signo de Δη invertido", _mixing_with_flipped_sign),)),
)
