"""H-GEN-001G: la apertura de una libertad nueva por saturación del régimen anterior (acta del autor del 19-dic, §8).

Realización auxiliar: el acta la pide así, «Como realización auxiliar». Investigación separada del protocolo ciego
T-CASC-1, que está congelado. No entra en el canon ni cambia ningún estado. Interpretación del autor que orienta el
modelo (acta, §4 y §8):
- la masa central sigue produciendo energía por colisiones cuando la línea alcanza su máxima extensión;
- la energía se reparte entre crear extensión, quedar sellada y propagarse;
- la propagación alcanza un límite, que queda sellado como c.

EL MODELO (adimensional; τ es el tiempo de la dinámica). Un régimen d ya habilitado tiene:
- una extensión L con capacidad L_max (la longitud en V1D);
- una capacidad de propagación c con límite c_max (la c_eff del acta);
- una energía sellada E_s y una tensión residual T;
- el parámetro de orden q de la libertad siguiente.

La masa central entrega energía por colisiones con potencia J(τ) = J₀·e^{−δ_J·τ}, que se apaga en τ_off (las colisiones
paran). La reparte así, con a·(κ + ρ_s) + b·ε_c = 1 para que, lejos de la saturación, los canales la absorban entera:
- creación y sellado simultáneos: dL/dτ = a·J·(1 − (L/L_max)^m), que cuesta (κ + ρ_s)·dL, con R = ρ_s/κ;
- capacidad dinámica: dc/dτ = b·J·(1 − (c/c_max)^m), que cuesta ε_c·dc;
  con m = 6 la saturación es nítida: casi toda la energía entra en la estructura hasta cerca de la capacidad;
- lo que no cabe queda como tensión residual:
      dT/dτ = J − (κ + ρ_s)·dL/dτ − ε_c·dc/dτ − r·T − σ_s·T − γ·q²·T.
  Los tres últimos términos son, por orden, la reabsorción por la masa central, el sellado adicional del exceso (que va
  a E_s) y la energía que toma la libertad nueva cuando se abre;
- la libertad siguiente: V(q) = ½μ²q² + ¼λq⁴ + ⅙λ₆q⁶, con μ² = μ₀² − g·T y dq/dτ = −Γ·∂V/∂q, desde una semilla q₀.
  Con λ > 0 la transición es supercrítica; con λ < 0 y λ₆ > 0, subcrítica, con histéresis.

EL RELOJ. S es la fracción de un presupuesto fijo E_tot ya entregada, S = ∫J dτ / E_tot: crece mientras hay colisiones
y se detiene cuando paran. Por eso el cierre del control 5 se mide en τ, el tiempo de la dinámica.

LAS CUATRO CONDICIONES DEL ACTA, en el S de la apertura: dL/dS → 0, dc_eff/dS → 0, J_col > 0 y T_res > 0. La apertura
ocurre cuando T pasa del umbral μ₀²/g y q crece desde su semilla.

LOS SEIS CONTROLES DEL ACTA (los marcos de `controls()`):
1. Acumulación de energía sin apertura: g = 0. T crece y q se queda en su semilla.
2. Reabsorción por la masa central: con r > J₀·g/μ₀², T se estanca bajo el umbral.
3. Incremento de la densidad sellada: σ_s drena el exceso a E_s. T no llega al umbral y E_s crece.
4. Disminución de las colisiones: con δ_J grande, J se apaga antes de que T llegue al umbral.
5. Retorno hacia un estado anterior: tras abrirse, las colisiones paran y la masa central reabsorbe la tensión (r > 0).
   La libertad vuelve a cerrarse: en la variante supercrítica cuando T baja del umbral μ₀²/g; en la subcrítica, más
   tarde, cuando baja del espinodal inferior μ₀²/g − λ²/(4gλ₆) (histéresis). Ninguna de las dos es irreversible por sí
   sola: la irreversibilidad exigiría un sello (por ejemplo, que la extensión del régimen nuevo la estabilice), y el
   modelo no lo tiene.
6. Apertura de una libertad nueva: el caso de referencia.

FRENTE A R6. La cascada de R6 abre cada dirección con una compuerta postulada sobre el avance del tramo anterior,
m_k² = −tanh((Y_{k−1} − θ_g)/Δ_g) (core/enabling_cascade.py). Su análogo aquí es gate = "r6":
μ² = −tanh((L/L_max − θ_g)/Δ_g). Las dos tienen un umbral libre, θ_g o μ₀²/g. Se diferencian en tres cosas:
- la apertura por saturación exige que la fuente central siga activa después de saturar hasta que la tensión residual
  pase el umbral; la compuerta de R6 se abre aunque las colisiones paren justo al saturar (`compare_with_r6`, con
  τ_off = 4.5). Corrección del 19-dic por la tarde (acta de continuación del autor, §5): si la tensión ya pasó el umbral
  y nada la reabsorbe, la libertad se abre aunque la fuente se haya apagado. Con τ_off = 5.5, 6 y 7 se abre en τ =
  14.18, 10.30 y 8.45, después del apagado (`core/saturation_memory.py`);
- solo la saturación tiene un canal de tensión residual, así que solo ella distingue los controles 2 y 3: la
  reabsorción y el sellado del exceso impiden la apertura;
- ninguna de las dos deriva el número diez.

LA DÉCADA. `chain_openings` encadena tres regímenes. Cada uno se abre cuando el anterior se satura y su tensión
residual pasa el umbral, y la tensión acumulada se gasta al abrir. Los S de apertura dependen de las capacidades C_k
de cada régimen y del umbral. Con capacidades iguales, los cocientes entre aperturas sucesivas no se acercan a 10; con
capacidades en progresión geométrica de razón ℓ, tienden a ℓ. La Década aparece solo si la razón de capacidades vale
10: el mecanismo traslada la pregunta («¿por qué 10?») a las capacidades, no la responde.

Estatuto: comprobación interna (E8), realización auxiliar sin datos, con parámetros ilustrativos. No deriva el número
diez ni ningún parámetro del canon.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Params:
    J0: float = 1.0          # potencia de colisiones de la masa central
    delta_J: float = 0.0     # disminución de las colisiones (control 4)
    a: float = 0.5           # ritmo de extensión por unidad de energía
    L_max: float = 2.0       # capacidad de la extensión (saturación)
    kappa: float = 1.0       # energía que cuesta crear una unidad de extensión
    rho_s: float = 0.5       # energía sellada por unidad de extensión creada (R = ρ_s/κ)
    b: float = 0.25          # ritmo de la capacidad de propagación
    c_max: float = 1.0       # límite de la propagación (el que queda sellado como c)
    eps_c: float = 1.0       # energía por unidad de capacidad de propagación
    r: float = 0.0           # reabsorción por la masa central (control 2)
    sigma_s: float = 0.0     # sellado adicional del exceso (control 3)
    gamma: float = 0.0       # energía que toma la libertad nueva al abrirse (control 5)
    mu0sq: float = 1.0       # masa de la libertad nueva sin tensión
    g: float = 1.0           # acoplo de la tensión residual a la libertad nueva (control 1: g = 0)
    lam: float = 1.0         # cuártico (> 0: supercrítica)
    lam6: float = 0.0        # séxtico (> 0 con lam < 0: subcrítica)
    Gamma: float = 5.0       # movilidad de q
    q0: float = 1e-3         # semilla
    E_tot: float = 30.0      # presupuesto que normaliza S
    m: int = 6               # nitidez de la saturación
    gate: str = "residual"   # "residual": μ² = μ₀² − g·T (acta, §8); "r6": compuerta sobre el avance L/L_max
    theta_g: float = 0.9     # umbral de la compuerta "r6"
    delta_g: float = 0.05    # anchura de la compuerta "r6"
    tau_off: float = math.inf  # las colisiones paran en τ_off (control 5)
    tau_end: float = 30.0


def power(tau: float, p: Params) -> float:
    return p.J0 * math.exp(-p.delta_J * tau) if tau <= p.tau_off else 0.0


def rhs(tau: float, y, p: Params):
    L, c, Es, T, q, Jint = y
    J = power(tau, p)
    dL = p.a * J * (1.0 - (max(L, 0.0) / p.L_max) ** p.m)
    dc = p.b * J * (1.0 - (max(c, 0.0) / p.c_max) ** p.m)
    mu2 = mu_squared(p, L, T)
    dT = J - (p.kappa + p.rho_s) * dL - p.eps_c * dc - p.r * T - p.sigma_s * T - p.gamma * q * q * T
    dEs = p.rho_s * dL + p.sigma_s * T
    dq = -p.Gamma * (mu2 * q + p.lam * q ** 3 + p.lam6 * q ** 5)
    return [dL, dc, dEs, dT, dq, J]


def mu_squared(p: Params, L: float, T: float) -> float:
    if p.gate == "residual":
        return p.mu0sq - p.g * T
    if p.gate == "r6":
        return -math.tanh((L / p.L_max - p.theta_g) / p.delta_g)
    raise ValueError("gate: 'residual' | 'r6'")


def simulate(p: Params, n: int = 3001) -> dict:
    """Integra la dinámica y devuelve las trayectorias en una malla de τ, con S = ∫J dτ / (J₀·τ_fin)."""
    tau = np.linspace(0.0, p.tau_end, n)
    stops = [p.tau_off] if p.tau_off < p.tau_end else []
    sol = solve_ivp(rhs, (0.0, p.tau_end), [0.0, 0.0, 0.0, 0.0, p.q0, 0.0], t_eval=tau, args=(p,), method="LSODA",
                    rtol=1e-9, atol=1e-12, max_step=0.05, **({"first_step": 1e-4} if stops else {}))
    L, c, Es, T, q, Jint = sol.y
    return {"tau": tau, "S": Jint / p.E_tot, "L": L, "c": c, "Es": Es, "T": T, "q": q,
            "J": np.array([power(x, p) for x in tau]), "ok": bool(sol.success)}


def q_star(p: Params, T: float) -> float:
    """Amplitud del mínimo de V con μ² = μ₀² − g·T (0 si el origen es estable y no hay mínimo lejano más bajo)."""
    mu2 = p.mu0sq - p.g * T
    if p.lam6 == 0.0:
        return math.sqrt(-mu2 / p.lam) if mu2 < 0 else 0.0
    disc = p.lam ** 2 - 4.0 * p.lam6 * mu2       # ∂V/∂q = q(μ² + λq² + λ₆q⁴) = 0 → q² = (−λ + √disc)/(2λ₆)
    if disc < 0:
        return 0.0
    q2 = (-p.lam + math.sqrt(disc)) / (2.0 * p.lam6)
    return math.sqrt(q2) if q2 > 0 else 0.0


def diagnose(run: dict, p: Params) -> dict:
    """La apertura y las cuatro condiciones del acta en su S, y si la libertad vuelve a cerrarse."""
    tau, S, L, c, T, q, J = (run[k] for k in ("tau", "S", "L", "c", "T", "q", "J"))
    threshold = p.mu0sq / p.g if p.g > 0 else math.inf
    q_open = max(100.0 * p.q0, 0.05)
    opened = np.nonzero(np.abs(q) > q_open)[0]
    crossed = np.nonzero(T > threshold)[0]
    out = {"threshold_T": threshold, "T_max": float(T.max()), "Es_final": float(run["Es"][-1]),
           "S_threshold": float(S[crossed[0]]) if crossed.size else None, "opened": bool(opened.size),
           "S_open": None, "closed_again": False, "q_final": float(q[-1])}
    if opened.size:
        i = int(opened[0])
        after = np.nonzero(np.abs(q[i:]) < q_open)[0]
        out["tau_open"] = float(tau[i])
        out["tau_close"] = float(tau[i + after[0]]) if after.size else None
        out["T_at_close"] = float(T[i + after[0]]) if after.size else None
        dtau = np.gradient(tau)
        dS_dtau, dL_dtau, dc_dtau = (float(np.gradient(v)[i] / dtau[i]) for v in (S, L, c))
        frozen = dS_dtau <= 0.0          # la fuente ya se apagó: S no avanza y dL/dS no está definida
        out.update({"S_open": float(S[i]),
                    "conditions_at_open": {"dL_dS": None if frozen else dL_dtau / dS_dtau,
                                           "dc_dS": None if frozen else dc_dtau / dS_dtau,
                                           "dL_dtau": dL_dtau, "dc_dtau": dc_dtau, "dS_dtau": dS_dtau,
                                           "S_frozen": frozen, "source_active": bool(J[i] > 0.0),
                                           "J": float(J[i]), "T": float(T[i]), "L_over_Lmax": float(L[i] / p.L_max),
                                           "c_over_cmax": float(c[i] / p.c_max)},
                    "closed_again": bool(abs(q[-1]) < q_open)})
    return out


def controls(base: Params | None = None) -> dict:
    """Los seis marcos del acta, §8, más el control sin saturación, con sus diagnósticos."""
    b = base or Params()
    frames = {
        "1_acumulacion_sin_apertura": replace(b, g=0.0),
        "2_reabsorcion_central": replace(b, r=2.0 * b.J0 * b.g / b.mu0sq),
        "3_mas_densidad_sellada": replace(b, sigma_s=2.0 * b.J0 * b.g / b.mu0sq),
        "4_menos_colisiones": replace(b, delta_J=1.0),
        "5a_retorno_supercritico": replace(b, r=0.1, tau_off=15.0, tau_end=60.0),
        "5b_retorno_subcritico": replace(b, r=0.1, tau_off=15.0, tau_end=60.0, lam=-1.0, lam6=1.0),
        "6_apertura": b,
        "sin_saturacion": replace(b, L_max=1e6, c_max=1e6),
    }
    return {k: {"params": asdict(p), **diagnose(simulate(p), p)} for k, p in frames.items()}


def compare_with_r6(base: Params | None = None, tau_off: float = 4.5) -> dict:
    """Las colisiones paran justo después de saturar (τ_off). Con la saturación no hay tensión residual suficiente y la
    libertad no se abre; con la compuerta de tipo R6, que solo mira el avance, sí."""
    b = replace(base or Params(), tau_off=tau_off)
    out = {}
    for gate in ("residual", "r6"):
        p = replace(b, gate=gate)
        run = simulate(p)
        d = diagnose(run, p) if gate == "residual" else _open_only(run, p)
        out[gate] = {"opened": d["opened"], "S_open": d.get("S_open"), "T_max": float(run["T"].max()),
                     "L_over_Lmax_at_stop": float(np.interp(tau_off, run["tau"], run["L"]) / p.L_max)}
    return out


def _open_only(run: dict, p: Params) -> dict:
    q_open = max(100.0 * p.q0, 0.05)
    opened = np.nonzero(np.abs(run["q"]) > q_open)[0]
    return {"opened": bool(opened.size), "S_open": float(run["S"][opened[0]]) if opened.size else None}


# ------------------------------------------------------------------ la Década
def chain_openings(capacities, threshold: float = 1.0, J: float = 1.0, cost: float = 1.0) -> list:
    """Tres (o más) regímenes en cadena, con potencia de colisiones constante J. Cada régimen k absorbe J mientras le
    queda capacidad (cost·C_k de energía) y después la tensión residual crece a ritmo J. El régimen siguiente se abre
    cuando esa tensión pasa el umbral, y la tensión acumulada se gasta al abrir (la toma la libertad nueva). Devuelve el
    S (presupuesto entregado, J·τ) de cada apertura."""
    S, out = 0.0, []
    for Ck in capacities:
        S += cost * Ck / J + threshold / J      # se satura el régimen k y después se acumula el umbral
        out.append(S)
    return out


def ratios(S_list) -> list:
    return [S_list[i + 1] / S_list[i] for i in range(len(S_list) - 1)]


def capacities_from_linear_scale(ell: float, dims: int = 3) -> list:
    """Si la capacidad del régimen d es la medida de una región de lado ℓ (en unidades de la longitud mínima), C_d = ℓ^d
    y los cocientes de las aperturas tienden a ℓ: la Década equivale a que la línea saturada mida diez longitudes mínimas."""
    return [ell ** d for d in range(1, dims + 1)]
