"""H-GEN-001H, continuación: giro colectivo con movimiento relativo interno, compresión, dispersión y colisiones dentro de
cada población y entre las dos (acta de continuación del autor del 19-dic, §6; docs/decisiones_autor_2026-12-19_continuacion.md).

POR QUÉ. En el modelo de #101 (`core/rotation_collisions.py`), la frecuencia de colisión es ν = σn·R·|Ω_P − Ω_A|, así que
la corrotación no colisiona por construcción. El acta pide «No presupongas que la corrotación elimina todas las
colisiones físicas» y un giro colectivo «acompañado de movimiento relativo interno, compresión, dispersión y colisiones
radiales», con colisiones dentro de PP, dentro de AP y entre ambas.

EL MODELO (adimensional). PP y AP, de masa ½ cada una, comparten un anillo de radio R alrededor de la masa central. Cada
población X tiene:
- una velocidad angular media Ω_X;
- una dispersión de velocidades σ_X², movimientos al azar en todas las direcciones, también radiales. Su energía es
  K_X = σ_X²/4.

LAS COLISIONES.
- Entre poblaciones, con la velocidad relativa total, como propone la revisión:
  ν_PA = n·s·√(R²(Ω_P − Ω_A)² + σ_P² + σ_A²).
  - Igualan los giros: dΩ_X = −k·ν_PA·(Ω_X − Ω̄), que conserva el momento angular.
  - Quitan a la rotación relativa P_rel = 2k·ν_PA·K_rel, con K_rel = R²(Ω_P − Ω_A)²/8. De esa energía, una fracción ε_tr se
    transforma (va a los tres destinos) y el resto calienta la dispersión.
  - Igualan las dispersiones, conservando su energía total.
- Dentro de cada población, solo con la dispersión: ν_XX = n·s·√(2·σ_X²). Son inelásticas: transforman K_X a ritmo
  ε_in·ν_XX·K_X.

LA COMPRESIÓN. Los movimientos al azar sostienen el anillo como una presión, (σ_P² + σ_A²)/(2R) en la ecuación radial. Al
contraerse, el anillo los calienta: dσ_X²/dt = −2σ_X²·Ṙ/R. Los dos términos juntos conservan la energía.

LA ENERGÍA. E = R²(Ω_P² + Ω_A²)/4 + ½V² − G/R + (σ_P² + σ_A²)/4 + E_tr se conserva (`energy_balance`). Lo transformado sale
de la rotación relativa, de la dispersión y, a través de la compresión, de la caída hacia el centro.

Estatuto: comprobación interna (E8), sin datos, con parámetros ilustrativos. No entra en el canon. La partición entre
destinos no se modela aquí: E_tr es el total transformado.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Params:
    G: float = 1.0
    R0: float = 1.0
    Omega_P: float = 1.0
    Omega_A: float = 1.0
    sig2_P: float = 0.0       # dispersión inicial de PP (σ²)
    sig2_A: float = 0.0
    ns: float = 1.0           # densidad por sección eficaz de colisión
    k: float = 1.0            # eficacia del intercambio de momento
    eps_tr: float = 0.5       # fracción de la energía relativa que se transforma (el resto calienta)
    eps_in: float = 0.2       # inelasticidad de las colisiones dentro de cada población
    R_min: float = 0.05
    R_max: float = 50.0
    t_end: float = 40.0


def rates(R, wP, wA, s2P, s2A, p: Params):
    """ν_PA, ν_PP y ν_AA."""
    nu_pa = p.ns * np.sqrt(np.maximum(R * R * (wP - wA) ** 2 + s2P + s2A, 0.0))
    return nu_pa, p.ns * np.sqrt(np.maximum(2.0 * s2P, 0.0)), p.ns * np.sqrt(np.maximum(2.0 * s2A, 0.0))


def rhs(t, y, p: Params):
    R, V, wP, wA, s2P, s2A, Etr, Einter, Eintra = y
    R = max(R, 1e-12)
    s2P, s2A = max(s2P, 0.0), max(s2A, 0.0)
    nu_pa, nu_pp, nu_aa = rates(R, wP, wA, s2P, s2A, p)
    wbar = 0.5 * (wP + wA)
    K_rel = R * R * (wP - wA) ** 2 / 8.0
    P_rel = 2.0 * p.k * nu_pa * K_rel                      # lo que las colisiones quitan a la rotación relativa
    heat = (1.0 - p.eps_tr) * P_rel                        # a la dispersión, a partes iguales (K_X = σ_X²/4)
    cool_P, cool_A = p.eps_in * nu_pp * s2P / 4.0, p.eps_in * nu_aa * s2A / 4.0
    dV = -p.G / (R * R) + R * (wP * wP + wA * wA) / 2.0 + (s2P + s2A) / (2.0 * R)
    dwP = -p.k * nu_pa * (wP - wbar) - 2.0 * wP * V / R
    dwA = -p.k * nu_pa * (wA - wbar) - 2.0 * wA * V / R
    mix = 0.5 * p.k * nu_pa * (s2P - s2A)                  # las colisiones entre poblaciones igualan las dispersiones
    ds2P = -2.0 * s2P * V / R + 2.0 * heat - 4.0 * cool_P - mix
    ds2A = -2.0 * s2A * V / R + 2.0 * heat - 4.0 * cool_A + mix
    inter, intra = p.eps_tr * P_rel, cool_P + cool_A
    return [V, dV, dwP, dwA, ds2P, ds2A, inter + intra, inter, intra]


def simulate(p: Params, n: int = 4001) -> dict:
    """Hasta t_end o hasta el colapso (R_min) o la expansión (R_max); el estado del evento cierra la trayectoria."""
    def collapse(t, y, p):
        return y[0] - p.R_min
    collapse.terminal, collapse.direction = True, -1

    def escape(t, y, p):
        return y[0] - p.R_max
    escape.terminal, escape.direction = True, 1

    t = np.linspace(0.0, p.t_end, n)
    y0 = [p.R0, 0.0, p.Omega_P, p.Omega_A, p.sig2_P, p.sig2_A, 0.0, 0.0, 0.0]
    sol = solve_ivp(rhs, (0.0, p.t_end), y0, t_eval=t, args=(p,), events=(collapse, escape), method="DOP853",
                    rtol=1e-10, atol=1e-13)
    ts, ys, event = sol.t, sol.y, None
    for k, kind in ((0, "colapso hacia el centro"), (1, "expansión")):
        if sol.t_events[k].size:
            event = kind
            if ts.size == 0 or sol.t_events[k][0] > ts[-1]:
                ts, ys = np.append(ts, sol.t_events[k][0]), np.column_stack([ys, sol.y_events[k][0]])
    R, V, wP, wA, s2P, s2A, Etr, Einter, Eintra = ys
    nu_pa, nu_pp, nu_aa = rates(R, wP, wA, s2P, s2A, p)
    return {"t": ts, "R": R, "V": V, "Omega_P": wP, "Omega_A": wA, "sig2_P": s2P, "sig2_A": s2A, "Etr": Etr,
            "E_inter": Einter, "E_intra": Eintra, "nu_PA": nu_pa, "nu_PP": nu_pp, "nu_AA": nu_aa,
            "state": event or "anillo ligado", "t_stop": float(ts[-1]), "ok": bool(sol.success)}


def energy_balance(run: dict, p: Params) -> dict:
    R, V, wP, wA, s2P, s2A = (run[k] for k in ("R", "V", "Omega_P", "Omega_A", "sig2_P", "sig2_A"))
    E = R * R * (wP * wP + wA * wA) / 4.0 + 0.5 * V * V - p.G / R + (s2P + s2A) / 4.0 + run["Etr"]
    return {"E_initial": float(E[0]), "E_final": float(E[-1]), "max_abs_drift": float(np.max(np.abs(E - E[0])))}


def summary(run: dict, p: Params) -> dict:
    L = run["R"] ** 2 * (run["Omega_P"] + run["Omega_A"]) / 2.0
    return {"state": run["state"], "t_stop": run["t_stop"], "E_transformed": float(run["Etr"][-1]),
            "from_inter": float(run["E_inter"][-1]), "from_intra": float(run["E_intra"][-1]),
            "R_final": float(run["R"][-1]), "sigma2_final": float(run["sig2_P"][-1] + run["sig2_A"][-1]),
            "nu_PA_max_final": [float(run["nu_PA"].max()), float(run["nu_PA"][-1])],
            "nu_intra_max_final": [float((run["nu_PP"] + run["nu_AA"]).max()), float((run["nu_PP"] + run["nu_AA"])[-1])],
            "angular_momentum_initial_final": [float(L[0]), float(L[-1])],
            "energy_drift": energy_balance(run, p)["max_abs_drift"]}


def cases(base: Params | None = None) -> dict:
    """Corrotación sin y con dispersión, contrarrotación con dispersión y el giro colectivo con una parte relativa y
    dispersión. Las cuatro con rotación media de energía 0.5 y, las que la tienen, dispersión total 0.2."""
    b = base or Params()
    frames = {
        "corrotacion_sin_dispersion": b,
        "corrotacion_con_dispersion": replace(b, sig2_P=0.1, sig2_A=0.1),
        "contrarrotacion_con_dispersion": replace(b, Omega_A=-1.0, sig2_P=0.1, sig2_A=0.1),
        "giro_colectivo_con_parte_relativa_y_dispersion": replace(b, Omega_P=1.5 / np.sqrt(1.25), Omega_A=0.5 / np.sqrt(1.25),
                                                                  sig2_P=0.1, sig2_A=0.1),
    }
    return {k: {"params": asdict(p), **summary(simulate(p), p)} for k, p in frames.items()}
