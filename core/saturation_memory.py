"""H-GEN-001G, continuación: fuente, presupuesto, tensión residual y memoria; el reloj S detenido; límites que emergen; y
un sello que distingue la apertura transitoria, la estable y la sellada (acta de continuación del autor del 19-dic, §5
y §8; docs/decisiones_autor_2026-12-19_continuacion.md).

Realización auxiliar, como la de `core/saturation_opening.py` (#99), de la que usa el modelo sin cambiarlo. Investigación
separada de T-CASC-1. No cambia la definición de S (acta, §5: «No cambies la definición de S sin consultarme») ni entra
en el canon.

1. LA FUENTE PUEDE APAGARSE ANTES DE LA APERTURA (`source_off_scan`). Si la tensión residual ya pasó el umbral μ₀²/g y
   nada la reabsorbe, la libertad se abre después del apagado. Con τ_off = 5.5, 6 y 7 se abre en τ = 14.18, 10.30 y
   8.45 (las cifras de la revisión de ChatGPT). Se separan cuatro cosas:
   - la fuente activa, J > 0;
   - el presupuesto acumulado, S, la fracción entregada;
   - la tensión residual, T;
   - la memoria, la tensión que queda guardada tras el apagado y que la reabsorción r borra.
2. EL RELOJ S SE DETIENE. S = ∫J dτ/E_tot no avanza cuando J = 0, mientras q sigue evolucionando. En S la apertura
   ocurre «en el mismo instante» que el apagado. Este módulo no redefine S: mide la evolución en τ, que es solo un
   parámetro auxiliar de orden, sin identificarlo con el tiempo físico, y documenta la tensión con el papel de S.
3. LOS LÍMITES NO EMERGEN SIN UNA ESCALA (`simulate_cost_growth`). Sin capacidades, no hay saturación ni apertura (el
   control «sin_saturacion» de #99). Con un coste de crecer que aumenta con lo ya creado, dL/dτ = a·J/(1 + L/ℓ)^n, sin
   L_max ni c_max, la saturación aparece de forma gradual y la libertad se abre; pero el S de la apertura lo fija la
   escala ℓ. El máximo impuesto se sustituye por otra escala, no se deriva.
4. EL SELLO (`simulate_seal`, `classify`). Una variable de sellado σ ∈ [0, 1] crece mientras la libertad está abierta,
   dσ/dτ = k_s·q²·(1 − σ), y estabiliza el estado abierto: μ² = μ₀² − g·T − g_s·σ. Cuesta energía: sale de la tensión
   residual a ritmo c_s·dσ/dτ y queda como energía de sello. Se distinguen tres desenlaces con un mismo protocolo
   (apertura, retirada de la fuente, reabsorción de la tensión y una perturbación de q):
   - transitoria: se cierra al retirar la tensión;
   - estable: sigue abierta mientras hay tensión, pero se cierra al reabsorberla;
   - sellada: sigue abierta con la tensión reabsorbida y vuelve tras la perturbación.
   El presupuesto cierra en todos los casos (`budget`).

Estatuto: comprobación interna (E8), realización auxiliar sin datos, con parámetros ilustrativos. No deriva el diez, ni
los límites, ni el sello: muestra qué hace falta para cada cosa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp

from . import saturation_opening as M


# ------------------------------------------------------------------ 1. fuente, presupuesto, tensión y memoria
def source_off_scan(tau_offs=(4.5, 5.5, 6.0, 7.0, 9.0), r_values=(0.0,), base: M.Params | None = None,
                    tau_end: float = 30.0) -> list:
    """Para cada τ_off (apagado de la fuente) y cada reabsorción r: la tensión máxima y en el apagado, si se abre, cuándo,
    si es después del apagado, y el S en el apagado y en la apertura."""
    b = base or M.Params()
    rows = []
    for r in r_values:
        for t_off in tau_offs:
            p = replace(b, tau_off=t_off, r=r, tau_end=tau_end)
            run = M.simulate(p)
            d = M.diagnose(run, p)
            T_stop = float(np.interp(t_off, run["tau"], run["T"]))
            S_stop = float(np.interp(t_off, run["tau"], run["S"]))
            t_open = d.get("tau_open")
            rows.append({"tau_off": t_off, "r": r, "T_max": d["T_max"], "T_at_stop": T_stop, "S_at_stop": S_stop,
                         "opened": d["opened"], "tau_open": t_open, "S_open": d["S_open"],
                         "after_stop": bool(d["opened"] and t_open > t_off),
                         "delay_after_stop": (t_open - t_off) if (d["opened"] and t_open > t_off) else None,
                         "S_frozen_at_open": bool(d["opened"] and d["conditions_at_open"]["S_frozen"]),
                         "source_active_at_open": bool(d["opened"] and d["conditions_at_open"]["source_active"])})
    return rows


# ------------------------------------------------------------------ 4. el sello (y el presupuesto de todos)
@dataclass(frozen=True)
class Seal:
    k_s: float = 0.0         # ritmo de sellado mientras la libertad está abierta (0: sin sello)
    g_s: float = 0.0         # cuánto estabiliza el sello el estado abierto (g_s > μ₀²: lo sostiene sin tensión)
    c_s: float = 0.0         # energía que cuesta sellar, por unidad de σ
    tau_inv: float = math.inf  # desde aquí, reabsorción fuerte de la tensión (inversión)
    r_inv: float = 5.0
    tau_kick: float = math.inf  # aquí, q pasa a kick·q (perturbación)
    kick: float = 0.1


def _rhs_full(tau, y, p: M.Params, s: Seal):
    L, c, Es, T, q, Jint, sigma, Eseal, Dr, Dq = y
    J = M.power(tau, p)
    r = p.r + (s.r_inv if tau >= s.tau_inv else 0.0)
    dL = p.a * J * (1.0 - (max(L, 0.0) / p.L_max) ** p.m)
    dc = p.b * J * (1.0 - (max(c, 0.0) / p.c_max) ** p.m)
    dsig = s.k_s * q * q * (1.0 - sigma)
    mu2 = M.mu_squared(p, L, T) - s.g_s * sigma
    dT = J - (p.kappa + p.rho_s) * dL - p.eps_c * dc - r * T - p.sigma_s * T - p.gamma * q * q * T - s.c_s * dsig
    dEs = p.rho_s * dL + p.sigma_s * T
    dq = -p.Gamma * (mu2 * q + p.lam * q ** 3 + p.lam6 * q ** 5)
    return [dL, dc, dEs, dT, dq, J, dsig, s.c_s * dsig, r * T, p.gamma * q * q * T]


def simulate_seal(p: M.Params, s: Seal | None = None, n: int = 3001) -> dict:
    """La dinámica de #99 con el sello, la inversión y la perturbación, y los drenajes integrados para el presupuesto."""
    s = s or Seal()
    y0 = [0.0, 0.0, 0.0, 0.0, p.q0, 0.0, 0.0, 0.0, 0.0, 0.0]
    cuts = sorted({t for t in (p.tau_off, s.tau_inv, s.tau_kick) if 0.0 < t < p.tau_end})
    edges = [0.0, *cuts, p.tau_end]
    taus, ys = [], []
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        grid = np.linspace(a, b, max(int(n * (b - a) / p.tau_end), 3))
        sol = solve_ivp(_rhs_full, (a, b), y0, t_eval=grid, args=(p, s), method="LSODA", rtol=1e-9, atol=1e-12,
                        max_step=0.05, first_step=1e-4)
        taus.append(sol.t)
        ys.append(sol.y)
        y0 = list(sol.y[:, -1])
        if b == s.tau_kick:
            y0[4] *= s.kick
    tau, Y = np.concatenate(taus), np.concatenate(ys, axis=1)
    L, c, Es, T, q, Jint, sigma, Eseal, Dr, Dq = Y
    return {"tau": tau, "S": Jint / p.E_tot, "L": L, "c": c, "Es": Es, "T": T, "q": q, "Jint": Jint, "sigma": sigma,
            "E_seal": Eseal, "drain_r": Dr, "drain_gamma": Dq}


def budget(run: dict, p: M.Params) -> dict:
    """∫J = κ·L + E_s + ε_c·c + T + ∫r·T + ∫γ·q²·T + E_sello, en cada instante. Devuelve el mayor residuo."""
    parts = p.kappa * run["L"] + run["Es"] + p.eps_c * run["c"] + run["T"] + run["drain_r"] + run["drain_gamma"] + run["E_seal"]
    res = run["Jint"] - parts
    return {"max_abs_residual": float(np.max(np.abs(res))), "delivered": float(run["Jint"][-1])}


def classify(p: M.Params, s: Seal, tau_off: float = 12.0, tau_inv: float = 20.0, tau_kick: float = 40.0,
             tau_end: float = 60.0) -> dict:
    """El protocolo: la libertad se abre; la fuente se retira en τ_off; desde τ_inv se reabsorbe la tensión (inversión);
    en τ_kick, q se perturba a kick·q. Desenlace:
    - «no se abre»;
    - «transitoria»: cerrada antes de la inversión (la tensión no basta tras retirar la fuente);
    - «estable»: abierta hasta la inversión y cerrada después;
    - «sellada»: abierta tras la inversión y de nuevo abierta después de la perturbación."""
    q_open = max(100.0 * p.q0, 0.05)
    pp = replace(p, tau_off=tau_off, tau_end=tau_end)
    ss = replace(s, tau_inv=tau_inv, tau_kick=tau_kick)
    run = simulate_seal(pp, ss)
    tau, q, T = run["tau"], np.abs(run["q"]), run["T"]

    def is_open(t):
        return bool(np.interp(t, tau, q) > q_open)
    opened = bool(np.any(q > q_open))
    before_inv, after_inv, end = is_open(tau_inv - 0.5), is_open(tau_kick - 0.5), is_open(tau_end)
    if not opened:
        outcome = "no se abre"
    elif not before_inv:
        outcome = "transitoria"
    elif not after_inv:
        outcome = "estable"
    elif end:
        outcome = "sellada"
    else:
        outcome = "estable"
    return {"outcome": outcome, "opened": opened, "open_before_inversion": before_inv, "open_after_inversion": after_inv,
            "open_after_kick": end, "T_after_inversion": float(np.interp(tau_kick - 0.5, tau, T)),
            "sigma_final": float(run["sigma"][-1]), "E_seal": float(run["E_seal"][-1]),
            "budget_residual": budget(run, pp)["max_abs_residual"]}


# ------------------------------------------------------------------ 3. límites sin máximo impuesto
def simulate_cost_growth(p: M.Params, ell: float, n_exp: float = 2.0, n: int = 3001) -> dict:
    """Sin L_max ni c_max: el coste de crecer aumenta con lo creado, dL/dτ = a·J/(1 + L/ℓ)^n y dc/dτ = b·J/(1 + c/ℓ)^n.
    Con ℓ → ∞ no hay saturación. Devuelve la apertura (con μ² = μ₀² − g·T) y el estado en ella."""
    def rhs(tau, y):
        L, c, Es, T, q, Jint = y
        J = M.power(tau, p)
        dL = p.a * J / (1.0 + max(L, 0.0) / ell) ** n_exp
        dc = p.b * J / (1.0 + max(c, 0.0) / ell) ** n_exp
        dT = J - (p.kappa + p.rho_s) * dL - p.eps_c * dc - p.r * T - p.sigma_s * T - p.gamma * q * q * T
        mu2 = p.mu0sq - p.g * T
        dq = -p.Gamma * (mu2 * q + p.lam * q ** 3 + p.lam6 * q ** 5)
        return [dL, dc, p.rho_s * dL + p.sigma_s * T, dT, dq, J]
    tau = np.linspace(0.0, p.tau_end, n)
    sol = solve_ivp(rhs, (0.0, p.tau_end), [0.0, 0.0, 0.0, 0.0, p.q0, 0.0], t_eval=tau, method="LSODA", rtol=1e-9,
                    atol=1e-12, max_step=0.05)
    L, c, Es, T, q, Jint = sol.y
    q_open = max(100.0 * p.q0, 0.05)
    idx = np.nonzero(np.abs(q) > q_open)[0]
    i = int(idx[0]) if idx.size else None
    return {"opened": i is not None, "tau_open": float(tau[i]) if i is not None else None,
            "S_open": float(Jint[i] / p.E_tot) if i is not None else None,
            "L_open": float(L[i]) if i is not None else None, "c_open": float(c[i]) if i is not None else None,
            "absorbed_fraction_at_open": (float(((p.kappa + p.rho_s) * L[i] + p.eps_c * c[i]) / Jint[i])
                                          if i is not None else None)}
