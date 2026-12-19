"""ECV–MCV: las ramas de equilibrio, su estabilidad y la distancia de la trayectoria (acta de continuación del autor del
19-dic, §7; docs/decisiones_autor_2026-12-19_continuacion.md). Corrige la lectura de #100.

LA CORRECCIÓN. #100 (`cosmology/ecv_mcv_regimes.py`) evalúa el margen M = 1 − p + p·f_b/(1 + K) a lo largo de la
trayectoria y lee sus cambios de signo como transiciones de estabilidad. Pero M es el margen de T13 en un equilibrio, r =
K, y la trayectoria está lejos de él: en los cambios de signo publicados, r/K ≈ 68 (Γ_e = H0, z ≈ 2.43) y 59 (Γ_e = 10·H0,
z ≈ 5.01). Este módulo calcula lo que pide el acta:
1. Las ramas instantáneas de equilibrio, r* = K(x_b, r*), a x_b fijo y sobre la línea de intercambio (ρ_b y
   ρ_M + ρ_E fijos).
2. Su estabilidad, con el margen de T13 en la propia rama.
3. La derivada instantánea del intercambio fuera del equilibrio. Con Q = Γ_e·(ρ_E·K − ρ_M), ρ_b y ρ_M + ρ_E fijos y
   K = κ·x^p:
       (1/Γ_e)·∂Q/∂ρ_M = −1 − K + p·K·(1 + 1/x).
   En el equilibrio (K = r) es −(1 + K)·M, la tasa de T13; fuera de él no lo es.
4. El jacobiano de la evolución cosmológica acoplada, la de `ecv_mcv_direction.detailed_balance_history`, en un instante
   (u fijo), con la dependencia de H del estado. La expansión entra por la dependencia explícita en u. El jacobiano tiene
   rango uno: el intercambio solo mueve el estado a lo largo de la línea ρ_M + ρ_E = constante, y su autovalor no nulo
   es la tasa de relajación a lo largo de ella, (Γ_e/H)·(1/Γ_e)·∂Q/∂ρ_M.
5. La distancia de la trayectoria a las ramas y si la relajación cuasiestática es válida.

LO QUE NO HACE. No elige K, no usa datos, no ejecuta la R9 (acta, §7) y mantiene abiertos los regímenes lento,
intermedio y rápido.

Estatuto: comprobación interna (E8), posterior a R8, sin datos.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq

from . import ecv_mcv_direction as D
from . import ecv_mcv_equilibrium as Q
from . import ecv_mcv_regimes as R

R_MIN, R_MAX = 1e-15, 1e15          # recorrido de r en el que se buscan las ramas (cubre las dos de p > 1)
NEAR_EQ = 0.1                       # |ln(r/r*)| ≤ NEAR_EQ: la trayectoria está en la rama (declarado)


def _roots_in_log_r(g, n: int = 6001) -> list:
    """Raíces de g(r) en [R_MIN, R_MAX], buscadas en ln r."""
    t = np.linspace(math.log(R_MIN), math.log(R_MAX), n)
    vals = np.array([g(math.exp(v)) for v in t])
    roots = []
    for i in np.flatnonzero(np.isfinite(vals[:-1]) & np.isfinite(vals[1:]) & (np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)):
        roots.append(math.exp(brentq(lambda v: g(math.exp(v)), t[i], t[i + 1], xtol=1e-14)))
    return roots


def margin_at(kappa: float, p: float, x_b: float, r: float) -> float:
    """El margen de T13 en un equilibrio r = K: M = 1 − p + p·f_b/(1 + r), con f_b = x_b/(x_b + r)."""
    return float(R.margin_power_law(p, x_b / (x_b + r), r))


def branches_fixed_xb(kappa: float, p: float, x_b: float) -> list:
    """Las ramas r* = κ·(x_b + r*)^p a x_b fijo (la r_eq de ecv_mcv_equilibrium), con su margen y su estabilidad. Con
    p > 1 hay dos o ninguna; con p ≤ 1, una."""
    out = []
    for r in _roots_in_log_r(lambda r: kappa * (x_b + r) ** p - r):
        M = margin_at(kappa, p, x_b, r)
        out.append({"r": r, "M": M, "stable": M > 0})
    return out


def branches_on_exchange_line(kappa: float, p: float, yb: float, S: float) -> list:
    """Las ramas sobre la línea de intercambio (ρ_b = yb y ρ_M + ρ_E = S fijos). En la línea, ρ_E = S/(1 + r) y x_b =
    (yb/S)·(1 + r). La estabilidad es el signo de ρ_E·d(K − r)/dρ_M en la rama (T13 a lo largo del intercambio)."""
    def g(r):
        return kappa * ((yb / S) * (1.0 + r) + r) ** p - r
    out = []
    for r in _roots_in_log_r(g):
        yM = S * r / (1.0 + r)
        x_b = (yb / S) * (1.0 + r)
        d = exchange_slope_at_branch(p, r, x_b + r)
        out.append({"r": r, "rho_M": yM, "x_b": x_b, "slope": d, "stable": d < 0})
    return out


def exchange_slope_at_branch(p: float, r: float, x: float) -> float:
    """ρ_E·d(K − r)/dρ_M en una rama (K = r), en forma cerrada: p·r·(1 + 1/x) − (1 + r). Con ρ_b y ρ_M + ρ_E fijos,
    ρ_E·∂K/∂ρ_M = p·K·(1 + 1/x) y ρ_E·∂r/∂ρ_M = 1 + r. Es −(1 + K)·M: negativa si la rama es estable. Cerca de ρ_M = S
    (la rama alta) la diferencia finita de Q.exchange_derivative saldría de la línea."""
    return p * r * (1.0 + 1.0 / x) - (1.0 + r)


def instantaneous_rate(p: float, K, x):
    """(1/Γ_e)·∂Q/∂ρ_M a lo largo del intercambio, fuera del equilibrio: −1 − K + p·K·(1 + 1/x)."""
    K, x = np.asarray(K, dtype=float), np.asarray(x, dtype=float)
    return -1.0 - K + p * K * (1.0 + 1.0 / x)


def coupled_jacobian(gamma: float, kappa: float, p: float, u: float, yE: float, M: float, Omega_m: float = 0.31,
                     h: float = 0.68, omega_b: float = 0.0224, rel: float = 1e-6) -> dict:
    """El jacobiano de la evolución acoplada de detailed_balance_history, d(y_E, M)/dt con t = −u, en el estado (u, y_E, M),
    por diferencias centradas. Sus autovalores son tasas por unidad de ln(1 + z). Tiene rango uno: la imagen es la
    dirección del intercambio, (1, −e^{−3u}), y el autovalor no nulo es (Γ_e/H)·(1/Γ_e)·∂Q/∂ρ_M (H no cambia a lo largo de
    la línea, porque ρ_M + ρ_E es constante en ella)."""
    Ob, Or, _, _ = D._fiducial(Omega_m, h, omega_b)
    Kf = Q.K_power(kappa, p, "x")

    def rhs(yE_, M_):
        e3 = math.exp(3.0 * u)
        yb, yM, yr = Ob * e3, M_ * e3, Or * e3 * math.exp(u)
        E = math.sqrt(max(yb + yM + yE_ + yr, 1e-300))
        q = gamma / E * (Kf(u, yb, yM, yE_, yr) - yM / yE_)
        return np.array([-q * yE_, q * yE_ * math.exp(-3.0 * u)])

    J = np.zeros((2, 2))
    for j, (v, dv) in enumerate(((yE, rel * yE), (M, rel * M))):
        a, b = ([yE + dv, M], [yE - dv, M]) if j == 0 else ([yE, M + dv], [yE, M - dv])
        J[:, j] = (rhs(*a) - rhs(*b)) / (2.0 * dv)
    eig = np.linalg.eigvals(J)
    return {"J": J, "eigenvalues": eig, "max_real": float(np.max(eig.real))}


def diagnose_history(h: dict, kappa: float, p: float) -> dict:
    """A lo largo de una historia de Q.history con K = κ·x^p: las ramas (a x_b fijo y sobre la línea de intercambio), la
    distancia de la trayectoria a la rama estable, la derivada instantánea, el margen de #100 y el jacobiano acoplado."""
    z, yb, yM, yE = (np.asarray(h[k], dtype=float) for k in ("z", "yb", "yM", "yE"))
    K, r = np.asarray(h["K_path"], dtype=float), np.asarray(h["r"], dtype=float)
    x = (yb + yM) / yE
    rows = []
    for i in range(len(z)):
        fx = branches_fixed_xb(kappa, p, yb[i] / yE[i])
        line = branches_on_exchange_line(kappa, p, yb[i], yM[i] + yE[i])
        stable_line = [b for b in line if b["stable"]]
        r_star = stable_line[0]["r"] if stable_line else None
        rows.append({"z": float(z[i]), "r": float(r[i]), "K": float(K[i]), "r_over_K": float(r[i] / K[i]),
                     "branches_fixed_xb": fx, "branches_line": line,
                     "stable_branch_r": r_star,
                     "ln_r_over_stable_branch": (float(math.log(r[i] / r_star)) if r_star else None),
                     "instantaneous_rate": float(instantaneous_rate(p, K[i], x[i]))})
    a = R.along_history(h, p)
    near = [rw["ln_r_over_stable_branch"] is not None and abs(rw["ln_r_over_stable_branch"]) <= NEAR_EQ for rw in rows]

    def lowest_stable_rest_unstable(line):
        s = sorted(line, key=lambda b: b["r"])
        return bool(s) and s[0]["stable"] and not any(b["stable"] for b in s[1:])
    return {"rows": rows, "margin_trajectory": a["M"], "margin_sign_changes_z": a["margin_sign_changes_z"],
            "every_state_has_a_stable_branch": all(rw["stable_branch_r"] is not None for rw in rows),
            "lowest_branch_stable_and_upper_unstable": all(lowest_stable_rest_unstable(rw["branches_line"]) for rw in rows),
            "fraction_near_stable_branch": float(np.mean(near)),
            "min_ln_r_over_stable_branch": float(min(rw["ln_r_over_stable_branch"] for rw in rows if rw["stable_branch_r"])),
            "max_instantaneous_rate": float(max(rw["instantaneous_rate"] for rw in rows))}


def at_sign_changes(h: dict, kappa: float, p: float, Omega_m: float = 0.31, h_: float = 0.68,
                    omega_b: float = 0.0224) -> list:
    """En cada cero del margen de #100 (interpolado entre las dos muestras que lo encierran): el estado, r/K, la derivada
    instantánea, la rama estable y su margen, y el jacobiano acoplado."""
    z, u = np.asarray(h["z"], dtype=float), np.asarray(h["u"], dtype=float)
    a = R.along_history(h, p)
    Mz = np.asarray(a["M"], dtype=float)
    order = np.argsort(z)
    zs, Ms = z[order], Mz[order]
    zeros = [float(zs[i] - Ms[i] * (zs[i + 1] - zs[i]) / (Ms[i + 1] - Ms[i]))
             for i in range(len(zs) - 1) if np.sign(Ms[i]) != np.sign(Ms[i + 1])]     # el cero, interpolado
    out = []
    for zf in sorted(zeros, reverse=True):

        def at(key, zf=zf):
            return float(np.interp(zf, zs, np.asarray(h[key], dtype=float)[order]))
        yb, yM, yE, Kv, rv, M = at("yb"), at("yM"), at("yE"), at("K_path"), at("r"), at("M")
        x = (yb + yM) / yE
        line = branches_on_exchange_line(kappa, p, yb, yM + yE)
        stable = [b for b in line if b["stable"]]
        jac = coupled_jacobian(h["gamma"], kappa, p, float(np.interp(zf, zs, u[order])), yE, M,
                               Omega_m=Omega_m, h=h_, omega_b=omega_b)
        out.append({"z": float(zf), "K": Kv, "r": rv, "r_over_K": rv / Kv, "x": x,
                    "margin_trajectory": float(R.margin_power_law(p, yb / (yb + yM), Kv)),
                    "instantaneous_rate": float(instantaneous_rate(p, Kv, x)),
                    "stable_branch_r": stable[0]["r"] if stable else None,
                    "stable_branch_margin": (margin_at(kappa, p, stable[0]["x_b"], stable[0]["r"]) if stable else None),
                    "ln_r_over_stable_branch": (math.log(rv / stable[0]["r"]) if stable else None),
                    "jacobian_eigenvalues": [complex(e) for e in jac["eigenvalues"]], "jacobian_max_real": jac["max_real"]})
    return out


def instantaneous_regimes(h: dict, kappa: float, p: float) -> list:
    """Los regímenes de #100 con la tasa instantánea del intercambio en lugar de la de T13 fuera del equilibrio:
    Γ_inst/H = (Γ_e/H)·(−(1/Γ_e)·∂Q/∂ρ_M). Mismos umbrales declarados (⅓ y 3) y sin elegir ninguno."""
    z, yb, yM, yE, yr = (np.asarray(h[k], dtype=float) for k in ("z", "yb", "yM", "yE", "yr"))
    K = np.asarray(h["K_path"], dtype=float)
    E = np.sqrt(yb + yM + yE + yr)
    rate = -(h["gamma"] / E) * instantaneous_rate(p, K, (yb + yM) / yE)
    order = np.argsort(-z)
    labels = [R.regime(v) for v in rate[order]]
    spans, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            spans.append({"regime": labels[start], "z_from": float(z[order][start]), "z_to": float(z[order][i - 1])})
            start = i
    return spans
