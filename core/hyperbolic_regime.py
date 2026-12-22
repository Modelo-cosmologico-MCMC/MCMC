"""E8-C, el régimen hiperbólico en el modelo lineal (acta del autor del 18-dic, §5; acta de continuación del 19-dic, §3).

LO QUE PIDE EL ACTA DEL 18-DIC (literal). «Comprueba si después de la transición aparecen: una única dirección temporal
efectiva; un problema de valores iniciales bien definido; propagación causal; estabilidad de las perturbaciones;
ausencia de grados de libertad fantasma; compatibilidad con la Rotación de Florencia; correspondencia con la Métrica
Dual Relativa.»

EL MARCO. Acción ½∫[K(∂_S u)² + c²|∇u|²] con K = cos 2θ (forma B) o un miembro de la familia K_β; después del cruce,
K < 0. La ecuación es ∂_S(K u_S) + c²∇²u = 0; un modo e^{ik·x} cumple (|K| f')' + c²k² f = 0.

LO QUE SE COMPRUEBA, en el modelo lineal y sin datos:
1. Dirección temporal (`effective_signature`, `florencia_signature`). Con K < 0, el símbolo K k_S² + c²|k|² tiene firma
   (−, +, +, +): una sola dirección temporal, S. Es la firma de C(3,1) que da la Rotación de Florencia de
   core/florencia.py, con un solo generador girado. Mutante: girar dos generadores da dos direcciones temporales.
2. Valores iniciales y estabilidad (`mode_energy_balance`). E = ½(|K| f'² + c²k² f²) cumple dE/dS = −½(d|K|/dS)·f'².
   Con |K| ≥ k₀ > 0 en [S₀, S₁], la energía controla la solución: el problema de valores iniciales en S está bien
   puesto (unicidad y dependencia continua de los datos). Si |K| crece, E no crece; si |K| decrece (un trayecto que
   vuelve hacia el cruce), E crece, acotada por E(S₀)·max|K|/min|K|.
3. Propagación causal (`horizon_distance`). La velocidad característica es c/√|K|, finita con K < 0 y divergente en el
   cruce. El horizonte desde el cruce, c∫dS/√|K|, es finito con el cero simple (2c√(ΔS/κ)) e infinito con el cero
   cúbico de β = −1 (diverge como 2c/√(κδ)).
4. Fantasmas (`coupled_growth_rate`). La acción entera cambia de signo con K: después del cruce, la energía de S es
   −½∫[|K| u_S² + c²|∇u|²]. Un solo sector con ese signo no es un fantasma; lo es frente a otro que no cambie de signo.
   Dos osciladores acoplados por g·u·v: con el mismo signo son estables si g² < ω_u²ω_v²; con signos opuestos se
   desestabilizan cerca de la resonancia, si |ω_u² − ω_v²| < 2|g|. Sin fantasma relativo hace falta que todos los
   sectores vean el mismo K (universalidad, una hipótesis auxiliar).
5. Rotación de Florencia, en la dinámica (`t_conv_2_persistence`). La rotación de core/florencia.py es un suceso único.
   En T-CONV-2, ninguna trayectoria válida termina del lado de Ep: todo cruce resuelto vuelve a Mp. Con esas
   trayectorias, el régimen hiperbólico sería transitorio y la firma volvería a ser euclídea. La compatibilidad
   dinámica pide un cruce que persista, y no aparece.
6. Métrica Dual Relativa (`mdr_background_check`). K es la componente SS de la métrica inversa efectiva, porque es el
   coeficiente de ∂²_S en el símbolo principal: g_SS = 1/K. En θ = π/2, K = −1 y g_SS = −1 con la forma B y con toda la
   familia K_β; es la g_tt = −1 de quantum/mdual_metric.py con tensión nula (la regla de REG-MDR-001: con tensión nula se
   recupera el fondo, no una métrica nula). En el cruce, g_SS diverge y no hay correspondencia. Solo coincide el fondo:
   - identificar S con t después de Florencia es un hueco declarado (la unidad S_post_unit; REG-S001-002 separa las dos
     unidades de S);
   - una relación 1/|K| = 1 + ζΦ_ten/M_Pl entre la rigidez y la fase tensorial no está en el repositorio, y no se supone.

Estatuto: comprobación interna (E8), sin datos, con la forma B como hipótesis de trabajo. No cambia el canon ni ningún
estado del registro.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import quad, solve_ivp

from .florencia import chain_generators, florencia_rotation, signature
from .florencia_rigidity import family_beta, form_B

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ 1. dirección temporal
def effective_signature(K: float, dims: int = 3) -> list[int]:
    """Signos del símbolo principal K k_S² + c²|k|² en (S, x¹..x^dims)."""
    if K == 0.0:
        raise ValueError("En el cruce, K = 0, el símbolo es degenerado")
    return [int(math.copysign(1, K))] + [1] * dims


def florencia_signature(n_rotations: int = 1) -> list[int]:
    """Firma tras la Rotación de Florencia de core/florencia.py sobre C(4,0); n_rotations > 1 es su control negativo."""
    return signature(florencia_rotation(chain_generators(3), n_rotations=n_rotations))


# ------------------------------------------------------------------ 2. valores iniciales y estabilidad
def mode_energy_balance(theta_of_S, dtheta_of_S, S0: float, S1: float, k: float = 1.0, c: float = 1.0,
                        data=(1.0, 0.0), form: str = "B") -> dict:
    """Integra (|K| f')' + c²k² f = 0 en [S0, S1] con K = cos 2θ(S) (o K_β) y K < 0 en todo el intervalo, junto con
    W = −½∫(d|K|/dS)·f'² dS. Devuelve E(S0), E(S1), W y el residuo E(S1) − E(S0) − W.
    `data` son (f, |K| f') en S0."""
    def K_of(S):
        th = theta_of_S(S)
        return float(form_B(th)) if form == "B" else float(family_beta(th, float(form)))

    def dK_dS(S):
        th, dth = theta_of_S(S), dtheta_of_S(S)
        e = 1e-6
        if form == "B":
            dK_dth = (float(form_B(th + e)) - float(form_B(th - e))) / (2 * e)
        else:
            dK_dth = (float(family_beta(th + e, float(form))) - float(family_beta(th - e, float(form)))) / (2 * e)
        return dK_dth * dth

    for S in np.linspace(S0, S1, 50):
        if K_of(S) >= 0.0:
            raise ValueError("El intervalo no está del lado hiperbólico (K ≥ 0)")

    def rhs(S, y):
        f, p, _ = y                                # p = |K| f'
        aK = -K_of(S)
        fp = p / aK
        dabsK = -dK_dS(S)
        return [fp, -c * c * k * k * f, -0.5 * dabsK * fp * fp]

    sol = solve_ivp(rhs, (S0, S1), [data[0], data[1], 0.0], method="DOP853", rtol=1e-11, atol=1e-13)
    f0, p0 = data
    f1, p1, W = sol.y[:, -1]

    def energy(S, f, p):
        aK = -K_of(S)
        return 0.5 * (p * p / aK + c * c * k * k * f * f)
    E0, E1 = energy(S0, f0, p0), energy(S1, f1, p1)
    return {"E0": float(E0), "E1": float(E1), "W": float(W), "residual": float(E1 - E0 - W),
            "absK0": -K_of(S0), "absK1": -K_of(S1)}


# ------------------------------------------------------------------ 3. propagación causal
def horizon_distance(order: int, dS: float, delta: float = 0.0, kappa: float = 1.0, c: float = 1.0) -> dict:
    """c∫_δ^{ΔS} dσ/√|K(σ)| con |K| = κσ^order (σ, distancia en S desde el cruce): cuadratura y forma cerrada."""
    if order >= 2 and delta == 0.0:
        return {"order": order, "dS": dS, "delta": delta, "quadrature": math.inf, "exact": math.inf}
    num = quad(lambda s: c / math.sqrt(kappa * s ** order), delta, dS, limit=200)[0]
    if order == 1:
        exact = 2.0 * c * (math.sqrt(dS) - math.sqrt(delta)) / math.sqrt(kappa)
    elif order == 3:
        exact = 2.0 * c * (1.0 / math.sqrt(delta) - 1.0 / math.sqrt(dS)) / math.sqrt(kappa) if delta > 0 else math.inf
    else:
        exact = float("nan")
    return {"order": order, "dS": dS, "delta": delta, "quadrature": num, "exact": exact}


# ------------------------------------------------------------------ 4. fantasmas
def coupled_growth_rate(sign_u: int, sign_v: int, w_u: float, w_v: float, g: float) -> float:
    """Máxima parte real de los autovalores de L = ½s_u(u̇² − ω_u²u²) + ½s_v(v̇² − ω_v²v²) − g·u·v.

    Ecuaciones: ü = −ω_u² u − (g/s_u)·v, v̈ = −ω_v² v − (g/s_v)·u. Positiva = crecimiento exponencial."""
    A = np.zeros((4, 4))
    A[0, 1] = A[2, 3] = 1.0
    A[1, 0], A[1, 2] = -w_u * w_u, -g / sign_u
    A[3, 2], A[3, 0] = -w_v * w_v, -g / sign_v
    return float(np.max(np.linalg.eigvals(A).real))


# ------------------------------------------------------------------ 5. Florencia en la dinámica (T-CONV-2)
def t_conv_2_persistence(path: str = "results/2026-12-02_crossing_routes/descriptive_2026_12_19.json") -> dict:
    """Cuenta, en las salidas sin letra de T-CONV-2 (#102), las configuraciones que terminan del lado de Ep, separando
    las válidas (resolution_ok) de las no válidas."""
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    out = {}
    for arm, rows in d["configurations"].items():
        valid = [r for r in rows if r["resolution_ok"]]
        crossing = [r for r in valid if r["first_last"]["n_up"] > 0]
        out[arm] = {
            "valid": len(valid),
            "valid_with_up_crossing": len(crossing),
            "valid_ending_on_Ep": sum(bool(r["persistence"]["ends_on_Ep_side"]) for r in valid),
            "invalid_ending_on_Ep": sum(bool(r["persistence"]["ends_on_Ep_side"]) for r in rows
                                        if not r["resolution_ok"]),
        }
    return out


# ------------------------------------------------------------------ 6. Métrica Dual Relativa
def effective_g_SS(theta: float, form: str = "B") -> float:
    """g_SS = 1/K(θ): la componente directa de la métrica cuyo símbolo inverso es K k_S² + c²|k|². Infinita en el cruce."""
    K = float(form_B(theta)) if form == "B" else float(family_beta(theta, float(form)))
    return math.inf if abs(K) < 1e-15 else 1.0 / K


def mdr_background_check(forms=("B", "-1", "0.5", "1")) -> dict:
    """g_SS en θ = π/2 con la forma B y la familia K_β, frente a g_tt(Φ_ten = 0) de quantum/mdual_metric.py."""
    from quantum.mdual_metric import g_tt
    return {"g_tt_zero_tension": float(g_tt(0.0)), **{f: effective_g_SS(math.pi / 2, f) for f in forms}}
