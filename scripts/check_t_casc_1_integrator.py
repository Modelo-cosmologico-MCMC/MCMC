#!/usr/bin/env python
"""T-CASC-1, comprobación previa a congelar con un integrador independiente sobre los resultados PÚBLICOS de R6 (acta del
autor del 18-dic, docs/decisiones_autor_2026-12-18.md, §2: «Integrador independiente sobre los resultados públicos de
R6»). No corre ninguna ley de T-CASC-1: la prueba sigue ciega. Solo lee el directorio de la ronda 2 de R6 (y el de la
ronda 1 para comparar representaciones) y escribe en results/2026-12-18_t_casc_1_integrador/.

1. Reescritura independiente del modelo de la cascada, desde las formas declaradas y sin el código de core/:
   - el Basal del rayo θ = 0 en variables escaladas, V̂0 = ½m̄²x − ¼b̄x² + (C0/6)x³ − ē√δ0·χ̂, con sus puntos notables
     (falso vacío, barrera, vacío verdadero y punto de escape) por raíces del polinomio y brentq;
   - los pesos de la ley de escala con λ = 10 (decisión 7) respecto de la T₀ así calculada;
   - el potencial ampliado V̂ = V̂0 + Σ W_k·[½·m_k²(Y_{k−1})·Y_k + ¼·Y_k²], Y_0 = ρ̂²/ρ̂₊², Y_k = q̂_k², m_k² = −tanh((Y − θ_g)/Δ_g);
   - el gradiente por paso complejo (exacto a redondeo) en las variables (φ̂_M, φ̂_E, Y_1, Y_2, Y_3);
   - el hessiano reducido (dirección radial y tres latentes) por la regla de la cadena desde el hessiano en Y,
     obtenido por diferencias centradas del gradiente;
   - el mínimo del potencial ampliado por Newton, y T_total.
   Se compara con lo publicado en cada corrida base de R6: T₀, ρ̂₊², ρ̂²_esc, los pesos, el mínimo y T_total.
2. El flujo del Camino de gradiente proyectado sobre φ̂ ≥ 0, en las variables (φ̂_M, ln q̂_1, ln q̂_2, ln q̂_3) con φ̂_E = 0
   (la proyección lo deja en la frontera mientras ∂V/∂φ̂_E ≥ 0, y se comprueba en cada paso aceptado), y con
   S integrado aparte (dS/dσ̂ = Σ̇/T_total), con dos integradores adaptativos de scipy de órdenes y tablas distintos
   (DOP853 y RK45), tolerancia relativa 1e-10. Radau y LSODA se probaron y fallan en la apertura rápida de V2D: se
   declara como limitación. Las habilitaciones salen de la detección de eventos de scipy; los gatillos, del cambio de signo del autovalor
   asociado a cada q_k sobre los pasos del integrador, refinado con brentq sobre la salida densa.
3. Comparación con las corridas públicas base y convergencia de R6 en los tres δ₀: S de los gatillos y de las
   habilitaciones, cocientes, orden de los colapsos y lectura de la regla. Umbrales declarados antes de medir: la
   tolerancia de convergencia congelada de R6 (1e-4 relativo).
4. Suelo de las amplitudes: el mínimo de ln q̂_k a lo largo del flujo independiente, y si q̂_k baja del menor flotante
   normal (2.2e-308). Dice en qué δ₀ la representación lineal de R6 (ronda 1) era numéricamente utilizable, y compara
   allí las dos representaciones con las corridas públicas de las rondas 1 y 2.

Uso: python scripts/check_t_casc_1_integrator.py [--fast]   (--fast: solo DOP853, para pruebas)
"""

from __future__ import annotations

import argparse
import cmath
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
R6_DIR = ROOT / "results" / "2026-11-13_enabling_cascade_round2"
R6_ROUND1_DIR = ROOT / "results" / "2026-11-13_enabling_cascade"
R6_PREREG_SHA = "629cf13a25d66f6187361e992d7e7f8d14a6a7742cfdd6da24023902610d5a24"
OUT = ROOT / "results" / "2026-12-18_t_casc_1_integrador" / "integrator_check.json"

METHODS = ("DOP853", "RK45")
# probados y descartados antes de medir el acuerdo: Radau ("Required step size is less than spacing between numbers") y
# LSODA (desbordamiento en una iteración) fallan en la apertura rápida de V2D, cuando ln q̂_2 sube desde ≈ −680
TRIED_AND_FAILED = {"Radau": "paso mínimo agotado en la apertura de V2D (σ̂ ≈ 1.75)", "LSODA": "desbordamiento en una iteración"}
RTOL = 1e-10
LAMBDA = 10.0                      # el λ del canon con el que se corrió R6 (calibrado; aquí solo se reproduce)
# umbrales de acuerdo declarados ANTES de medir
AGREE = {"S_rel": 1e-4, "ratio_rel": 1e-4, "constants_rel": 1e-9, "y_min_abs": 1e-6,
         "note": "S_rel y ratio_rel son la tolerancia de convergencia congelada de R6 (convergence_rel = 1e-4); los "
                 "umbrales de las constantes miden la reescritura del modelo, no el integrador"}
LN_NORMAL_MIN = math.log(sys.float_info.min)          # ≈ −708.40: por debajo, q̂ es un subnormal en la representación lineal
SQRT2 = math.sqrt(2.0)
N = 3


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    return str(Path(p).relative_to(ROOT))


# ------------------------------------------------------------------ 1. el modelo, reescrito
def basal_ray(delta0: float, m_bar: float, b_bar: float, e_bar: float, C0: float) -> dict:
    """El Basal del rayo θ = 0 (φ̂_E = 0, χ̂ = ρ̂/√2) en variables escaladas y sus puntos notables."""
    m2, b, t = m_bar ** 2, b_bar, e_bar * math.sqrt(delta0)

    def V(r):
        x = r * r
        return 0.5 * m2 * x - 0.25 * b * x * x + (C0 / 6.0) * x ** 3 - t * r / SQRT2

    # V'(ρ) = C0·ρ⁵ − b·ρ³ + m²·ρ − t/√2: falso vacío, barrera y vacío verdadero
    roots = np.roots([C0, 0.0, -b, 0.0, m2, -t / SQRT2])
    real = sorted(float(z.real) for z in roots if abs(z.imag) < 1e-12 and z.real > 0.0)
    if len(real) != 3:
        raise ValueError(f"el rayo no tiene falso vacío, barrera y vacío verdadero en δ0 = {delta0}")

    def dV(r):
        return C0 * r ** 5 - b * r ** 3 + m2 * r - t / SQRT2

    r_fv, r_bar, r_tv = (brentq(dV, 0.98 * r, 1.02 * r, xtol=1e-15) if dV(0.98 * r) * dV(1.02 * r) < 0 else r for r in real)
    r_esc = brentq(lambda r: V(r) - V(r_fv), r_bar, r_tv, xtol=1e-15)
    return {"m2": m2, "b": b, "C0": C0, "tilt": t, "rho_fv": r_fv, "rho_bar": r_bar, "rho_tv": r_tv, "rho_esc": r_esc,
            "T0": V(r_fv) - V(r_tv), "x_plus": r_tv * r_tv, "x_esc": r_esc * r_esc}


class Model:
    """El potencial ampliado de la cascada escrito desde las formas declaradas, en las variables (a, e, Y_1, Y_2, Y_3)."""

    def __init__(self, cfg: dict, delta0: float):
        clk = cfg["clock"]
        self.B = basal_ray(delta0, clk["m_bar"], clk["b_bar"], clk["e_bar"], clk["C0"])
        self.G = float(clk["G"])
        self.theta_g, self.Delta_g, self.gated = float(cfg["gate_theta"]), float(cfg["gate_Delta"]), bool(cfg["gated"])
        lam = float(cfg["lam_scale"])
        self.shares = ((lam - 1.0) / lam ** 3, (lam - 1.0) / lam ** 2, (lam - 1.0) / lam, 1.0 / lam ** 3)
        if cfg.get("shares") is not None:
            self.shares = tuple(float(x) for x in cfg["shares"])
        self.depth = [self.B["T0"] * self.shares[j] / self.shares[0] for j in (1, 2, 3)]
        self.W = [4.0 * d for d in self.depth]
        self.seeds = [float(s) for s in cfg["seeds"]]
        self.x_plus = self.B["x_plus"]

    def gate(self, Y):
        if not self.gated:
            return 1.0
        z = (Y - self.theta_g) / self.Delta_g
        return -(cmath.tanh(z) if isinstance(z, complex) else math.tanh(z))

    def V(self, a, e, Y):
        B = self.B
        x = a * a + e * e
        chi = (a - e) / SQRT2
        v = 0.5 * B["m2"] * x - 0.25 * B["b"] * x * x + (B["C0"] / 6.0) * x ** 3 - B["tilt"] * chi
        prev = x / self.x_plus
        for j in range(N):
            v = v + self.W[j] * (0.5 * self.gate(prev) * Y[j] + 0.25 * Y[j] * Y[j])
            prev = Y[j]
        return v

    def grad(self, a, e, Y, h=1e-30):
        """∂V/∂(a, e, Y_1, Y_2, Y_3) por paso complejo: exacto a redondeo, sin derivadas escritas a mano."""
        out = []
        for i in range(5):
            z = [complex(a), complex(e)] + [complex(y) for y in Y]
            z[i] += 1j * h
            out.append(self.V(z[0], z[1], z[2:]).imag / h)
        return out

    def hess_Y(self, a, e, Y):
        """Hessiano en (a, e, Y) por diferencias centradas del gradiente de paso complejo."""
        p = [a, e] + list(Y)
        H = np.zeros((5, 5))
        for i in range(5):
            hi = 1e-6 * max(1.0, abs(p[i]))
            up, dn = list(p), list(p)
            up[i] += hi
            dn[i] -= hi
            H[:, i] = (np.array(self.grad(up[0], up[1], up[2:])) - np.array(self.grad(dn[0], dn[1], dn[2:]))) / (2.0 * hi)
        return 0.5 * (H + H.T)

    def kappas(self, a, e, s):
        """Autovalor del hessiano reducido (radial y tres latentes, en las variables q̂) asociado a cada q_k: el de
        autovector con mayor componente en q_k (definición declarada del gatillo)."""
        q = [math.exp(v) if v > -math.inf else 0.0 for v in s]
        Y = [v * v for v in q]
        HY = self.hess_Y(a, e, Y)
        gY = self.grad(a, e, Y)[2:]
        rho = math.hypot(a, e)
        er = np.array([a / rho, e / rho]) if rho > 0.0 else np.array([1.0, 0.0])
        R = np.zeros((4, 4))
        R[0, 0] = er @ HY[:2, :2] @ er
        for k in range(N):
            R[0, k + 1] = R[k + 1, 0] = 2.0 * q[k] * float(er @ HY[:2, 2 + k])
            for m in range(N):
                R[k + 1, m + 1] = 4.0 * q[k] * q[m] * HY[2 + k, 2 + m] + (2.0 * gY[k] if k == m else 0.0)
        w, U = np.linalg.eigh(R)
        return [float(w[int(np.argmax(np.abs(U[k + 1, :])))]) for k in range(N)]

    def minimum(self) -> tuple[list, float]:
        """Mínimo del potencial ampliado en φ̂ ≥ 0, por Newton en (a, Y_1, Y_2, Y_3) con φ̂_E = 0 (la inclinación empuja
        φ̂_E hacia la frontera); se comprueba después que ∂V/∂φ̂_E ≥ 0 allí."""
        p = np.array([math.sqrt(self.x_plus), 1.0, 1.0, 1.0])
        idx = [0, 2, 3, 4]
        for _ in range(100):
            g = np.array(self.grad(p[0], 0.0, list(p[1:])))[idx]
            H = self.hess_Y(p[0], 0.0, list(p[1:]))[np.ix_(idx, idx)]
            step = np.linalg.solve(H, -g)
            p = p + step
            if float(np.max(np.abs(step))) < 1e-15:
                break
        gE = self.grad(p[0], 0.0, list(p[1:]))[1]
        if gE < 0.0:
            raise ValueError("el mínimo no está en la frontera φ̂_E = 0")
        y = [float(p[0]), 0.0] + [math.sqrt(float(v)) for v in p[1:]]
        return y, float(self.V(p[0], 0.0, list(p[1:])))


# ------------------------------------------------------------------ 2. el flujo, con integradores adaptativos
def flow(M: Model, T_total: float):
    """dz/dσ̂ para z = (φ̂_M, ln q̂_1, ln q̂_2, ln q̂_3, S), con φ̂_E = 0: el gradiente proyectado sobre φ̂ ≥ 0 deja φ̂_E en
    la frontera mientras ∂V/∂φ̂_E ≥ 0 (la inclinación empuja hacia fuera del dominio). Se comprueba después en cada paso
    aceptado (`boundary_ok`). S = ∫Σ̇/T_total, con Σ̇ = −∇V·(dΦ/dσ̂)."""
    G = M.G

    def rhs(_sigma, z):
        a = float(z[0])
        # un paso de prueba del integrador (o una iteración de Newton de Radau) puede salirse mucho; el control de error lo
        # rechaza, pero no debe desbordar. Los Y_k físicos son de orden 1, así que el tope e^50 nunca actúa en un paso aceptado
        Y = [math.exp(min(2.0 * float(v), 50.0)) for v in z[1:4]]
        g = M.grad(a, 0.0, Y)
        va = -g[0] / G
        if a <= 0.0 and va < 0.0:
            va = 0.0
        ds = [-2.0 * gy / G for gy in g[2:]]
        sprod = -g[0] * va + sum(4.0 * gy * gy * y / G for gy, y in zip(g[2:], Y))
        return [va] + ds + [sprod / T_total]
    return rhs


def integrate(M: Model, method: str, sigma_end: float, sigma_stop_extra: float = 0.0) -> dict:
    y_min, V_min = M.minimum()
    a0 = math.sqrt(M.B["x_esc"])
    if min(M.seeds) <= 0.0:
        raise ValueError("la comprobación cubre brazos con las tres direcciones sembradas")
    z0 = [a0] + [math.log(s) for s in M.seeds] + [0.0]
    V_start = M.V(a0, 0.0, [s * s for s in M.seeds])
    T_total = V_start - V_min
    half = 0.5 * math.log(0.5)
    events = []
    for k in range(N):
        def ev(_s, z, k=k):
            return float(z[1 + k]) - half
        ev.direction = 1.0
        events.append(ev)
    atol = [1e-12, 1e-10, 1e-10, 1e-10, 1e-12]
    sol = solve_ivp(flow(M, T_total), (0.0, sigma_end + sigma_stop_extra), z0, method=method, rtol=RTOL, atol=atol,
                    dense_output=True, events=events, first_step=1e-6)

    def f_at(z):
        return (V_start - M.V(float(z[0]), 0.0, [math.exp(2.0 * float(v)) for v in z[1:4]])) / T_total

    def kap_at(z):
        return M.kappas(float(z[0]), 0.0, [float(v) for v in z[1:4]])

    halves = {k + 1: float(sol.t_events[k][0]) for k in range(N) if len(sol.t_events[k])}
    # gatillos: cambio de signo de κ_k sobre los pasos del integrador, refinado con brentq sobre la salida densa
    ts = sol.t
    kap = np.array([kap_at(z) for z in sol.y.T])
    # φ̂_E sigue en la frontera solo si ∂V/∂φ̂_E ≥ 0 en todo el recorrido
    gE_min = min(M.grad(float(z[0]), 0.0, [math.exp(2.0 * float(v)) for v in z[1:4]])[1] for z in sol.y.T)
    triggers = {}
    for k in range(N):
        idx = np.where((kap[:-1, k] > 0.0) & (kap[1:, k] <= 0.0))[0]
        if idx.size:
            i = int(idx[0])

            def g(s, k=k):
                return kap_at(sol.sol(s))[k]
            triggers[k + 1] = float(brentq(g, ts[i], ts[i + 1], xtol=1e-13)) if g(ts[i + 1]) <= 0.0 < g(ts[i]) else float(ts[i + 1])
    collapses = [k for k in (1, 2, 3) if k in triggers and k in halves]
    S_of = {k: float(sol.sol(s)[4]) for k, s in triggers.items()}
    f_of = {k: float(f_at(sol.sol(s))) for k, s in triggers.items()}
    S_half = {k: float(sol.sol(s)[4]) for k, s in halves.items()}
    order = [f"colapso_{k}D" for k in sorted(collapses, key=lambda k: triggers[k])]
    ln_min = [float(np.min(sol.y[1 + k])) for k in range(N)]
    z_end = sol.y[:, -1]
    return {"method": method, "success": bool(sol.success and gE_min >= 0.0), "message": sol.message, "nfev": int(sol.nfev),
            "njev": int(getattr(sol, "njev", 0)), "nlu": int(getattr(sol, "nlu", 0)), "steps": int(len(ts) - 1),
            "rtol": RTOL, "atol": atol, "sigma_end": float(ts[-1]),
            "T_total_hat": T_total, "V_start": V_start, "y_min": y_min, "V_min": V_min,
            "sigma_triggers": [triggers.get(k) for k in (1, 2, 3)], "sigma_half_enabling": [halves.get(k) for k in (1, 2, 3)],
            "S_triggers": [S_of[k] for k in collapses], "f_at_triggers": [f_of[k] for k in collapses],
            "S_half_enabling": [S_half[k] for k in collapses], "collapse_order_by_sigma": order,
            "n_collapses": len(collapses), "ln_q_min": ln_min,
            "below_normal_float": [bool(v < LN_NORMAL_MIN) for v in ln_min],
            "S_final": float(z_end[4]), "f_final": float(f_at(z_end)),
            "dV_dphiE_min_over_T_total": float(gE_min / T_total), "boundary_ok": bool(gE_min >= 0.0)}


# ------------------------------------------------------------------ 3. comparación con lo publicado
def _ratios(S):
    return [S[i + 1] / S[i] for i in range(len(S) - 1)]


def _letter(S, interval=(7.0, 14.0), n_req=3):
    if len(S) < n_req:
        return {"letter": "C", "n_in_interval": 0}
    r = _ratios(S[:n_req])
    inside = sum(1 for x in r if interval[0] <= x <= interval[1])
    return {"letter": "A" if inside == len(r) else "B" if inside else "C", "n_in_interval": inside}


def _max_rel(a, b):
    if len(a) != len(b):
        return None
    return max((abs(x - y) / abs(y) for x, y in zip(a, b)), default=0.0)


def constants_vs_record(M: Model, rec: dict, y_min: list, T_total: float) -> dict:
    pairs = {"T0_basal_hat": (M.B["T0"], rec["T0_basal_hat"]), "x_plus_hat": (M.x_plus, rec["x_plus_hat"]),
             "x_esc_hat": (M.B["x_esc"], rec["x_esc_hat"]), "T_total_hat": (T_total, rec["T_total_hat"])}
    out = {k: {"independent": a, "public": b, "rel_diff": abs(a - b) / abs(b)} for k, (a, b) in pairs.items()}
    out["W"] = {"independent": M.W, "public": rec["W"], "rel_diff": _max_rel(M.W, rec["W"])}
    out["shares"] = {"independent": list(M.shares), "public": rec["shares"], "rel_diff": _max_rel(list(M.shares), rec["shares"])}
    out["y_min"] = {"independent": y_min, "public": rec["y_min"],
                    "abs_diff": max(abs(a - b) for a, b in zip(y_min, rec["y_min"]))}
    out["pass"] = bool(all(v["rel_diff"] <= AGREE["constants_rel"] for k, v in out.items() if k not in ("y_min",))
                       and out["y_min"]["abs_diff"] <= AGREE["y_min_abs"])
    return out


def compare(ind: dict, rec: dict) -> dict:
    S_pub, S_ind = rec["S_triggers"], ind["S_triggers"]
    halves_pub = rec["S_half_enabling"]
    d_S = _max_rel(S_ind, S_pub)
    d_half = _max_rel(ind["S_half_enabling"], halves_pub)
    d_ratio = _max_rel(_ratios(S_ind), rec["ratios"])
    pub_order = [c["kind"] for c in sorted(rec["collapses"], key=lambda c: c["sigma_hat"])]
    L_pub, L_ind = _letter(S_pub), _letter(S_ind)
    ok = (ind["success"] and d_S is not None and d_S <= AGREE["S_rel"] and d_half is not None and d_half <= AGREE["S_rel"]
          and d_ratio is not None and d_ratio <= AGREE["ratio_rel"] and pub_order == ind["collapse_order_by_sigma"]
          and L_pub == L_ind)
    return {"S_triggers_rel_diff": d_S, "S_half_enabling_rel_diff": d_half, "ratios_rel_diff": d_ratio,
            "sigma_triggers_abs_diff": (max(abs(a - c["sigma_hat"]) for a, c in zip(ind["sigma_triggers"], rec["collapses"]))
                                        if None not in ind["sigma_triggers"] else None),
            "collapse_order_public": pub_order, "collapse_order_independent": ind["collapse_order_by_sigma"],
            "reading_public": L_pub, "reading_independent": L_ind, "agree": bool(ok)}


def representation_comparison(d0: float, ind: dict) -> dict:
    """Ronda 1 (amplitudes) frente a ronda 2 (logaritmos), corridas públicas, cuando la lineal es utilizable: terminada,
    sin direcciones a cero y sin que el flujo independiente lleve ninguna amplitud por debajo del menor flotante normal."""
    p1, p2 = R6_ROUND1_DIR / "runs" / f"d{d0}_base.json", R6_DIR / "runs" / f"d{d0}_base.json"
    r1, r2 = json.loads(p1.read_text(encoding="utf-8")), json.loads(p2.read_text(encoding="utf-8"))
    subnormal = any(ind["below_normal_float"])
    usable = bool(r1["finished"] and not r1["underflow_modes"] and not subnormal)
    out = {"round1_file": _rel(p1), "round1_sha256": _sha(p1), "round1_finished": bool(r1["finished"]),
           "round1_stop_reason": r1["stop_reason"], "round1_underflow_modes": r1["underflow_modes"],
           "independent_ln_q_min": ind["ln_q_min"], "subnormal_in_linear": subnormal, "linear_usable": usable}
    if usable:
        d = _max_rel(r1["S_triggers"], r2["S_triggers"])
        dr = _max_rel(r1["ratios"], r2["ratios"])
        same = _letter(r1["S_triggers"]) == _letter(r2["S_triggers"])
        out.update({"S_triggers_rel_diff": d, "ratios_rel_diff": dr, "same_reading": same,
                    "agree": bool(d is not None and d <= AGREE["S_rel"] and dr is not None and dr <= AGREE["ratio_rel"] and same)})
    else:
        out.update({"agree": None, "note": "no aplicable: la representación lineal no es numéricamente utilizable en este δ₀"})
    return out


def build(methods=METHODS) -> dict:
    pre_p = R6_DIR / "preregistration.json"
    if _sha(pre_p) != R6_PREREG_SHA:
        raise SystemExit("FALLO CERRADO: la preinscripción de la ronda 2 de R6 no es la congelada (629cf13a…)")
    pre = json.loads(pre_p.read_text(encoding="utf-8"))
    cells = []
    for d0 in pre["declared"]["delta0_grid"]:
        files = {arm: R6_DIR / "runs" / f"d{d0}_{arm}.json" for arm in ("base", "convergencia")}
        recs = {arm: json.loads(p.read_text(encoding="utf-8")) for arm, p in files.items()}
        base = recs["base"]
        cfg = {**base["config"], "clock": base["config"]["clock"]}
        if cfg.get("amplitude_representation") != "log" or float(cfg["lam_scale"]) != LAMBDA:
            raise SystemExit("FALLO CERRADO: la corrida base de R6 no es la de la ronda 2 con el λ del canon")
        M = Model(cfg, d0)
        y_min, V_min = M.minimum()
        res = {}
        for m in methods:
            ind = integrate(M, m, float(base["sigma_hat_final"]))
            res[m] = {**ind, "vs_base": compare(ind, base), "vs_convergencia": compare(ind, recs["convergencia"])}
        first = res[methods[0]]
        cells.append({"delta0": d0, "files": {arm: {"file": _rel(p), "sha256": _sha(p)} for arm, p in files.items()},
                      "constants": constants_vs_record(M, base, y_min, first["T_total_hat"]), "methods": res,
                      "representations": representation_comparison(d0, first),
                      "all_agree": bool(all(r["vs_base"]["agree"] and r["vs_convergencia"]["agree"] for r in res.values()))})
    reps = [c["representations"] for c in cells]
    return {"test_id": "T-CASC-1", "what": "comprobación del instrumento previa a congelar: integrador independiente sobre "
                                          "las corridas públicas de la ronda 2 de R6 (λ del canon); ninguna ley de T-CASC-1",
            "source": "acta del 18-dic, §2 (docs/decisiones_autor_2026-12-18.md)", "r6_prereg_sha256": R6_PREREG_SHA,
            "agreement_thresholds": AGREE, "methods": list(methods), "rtol": RTOL, "cells": cells,
            "all_constants_pass": bool(all(c["constants"]["pass"] for c in cells)),
            "all_agree": bool(all(c["all_agree"] for c in cells)),
            "representations_all_agree_where_usable": bool(all(r["agree"] for r in reps if r["linear_usable"])),
            "representations_usable_at": [c["delta0"] for c in cells if c["representations"]["linear_usable"]],
            "all_pass": bool(all(c["constants"]["pass"] and c["all_agree"] for c in cells)
                             and all(r["agree"] for r in reps if r["linear_usable"])),
            "limitations": [
                "las constantes de la configuración (δ0, m̄, b̄, ē, C0, G, θ_g, Δ_g, semillas, λ) se leen de las corridas "
                "públicas: lo independiente es el modelo escrito desde las formas, sus derivadas, el mínimo y el integrador",
                "la definición del gatillo (autovalor del hessiano reducido con mayor componente en q_k) es la declarada; "
                "un error en esa definición no lo detecta esta comprobación",
                "el S de un evento se lee de S integrado; el f = (V_inicio − V)/T_total en el mismo punto se publica al lado",
                "solo dos métodos explícitos: Radau y LSODA fallan en la apertura rápida de V2D (" +
                "; ".join(f"{k}: {v}" for k, v in TRIED_AND_FAILED.items()) + ")",
                "se reducen las ecuaciones a φ̂_E = 0 tras comprobar que la proyección lo mantiene en la frontera; una "
                "trayectoria que saliera de ella la marcaría `boundary_ok = False`",
            ], "tried_and_failed": TRIED_AND_FAILED}


def render(doc: dict) -> str:
    L = ["# T-CASC-1 — Integrador independiente sobre las corridas públicas de R6", "",
         doc["what"] + ".", "", f"Fuente: {doc['source']}. Umbrales declarados antes de medir: "
         f"`{json.dumps({k: v for k, v in doc['agreement_thresholds'].items() if k != 'note'})}`; rtol = {doc['rtol']}.", "",
         "| δ₀ | método | pasos | nfev | S de los gatillos (independiente) | dif. rel. frente a base | frente a h/2 | lectura | acuerdo |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c in doc["cells"]:
        for m, r in c["methods"].items():
            L.append(f"| {c['delta0']} | {m} | {r['steps']} | {r['nfev']} | {', '.join(f'{x:.8f}' for x in r['S_triggers'])} | "
                     f"{r['vs_base']['S_triggers_rel_diff']:.2e} | {r['vs_convergencia']['S_triggers_rel_diff']:.2e} | "
                     f"{r['vs_base']['reading_independent']['letter']} | {'sí' if r['vs_base']['agree'] and r['vs_convergencia']['agree'] else 'NO'} |")
    L += ["", "| δ₀ | T₀ (dif. rel.) | pesos (dif. rel.) | T_total (dif. rel.) | mínimo (dif. abs.) | constantes |", "|---|---|---|---|---|---|"]
    for c in doc["cells"]:
        k = c["constants"]
        L.append(f"| {c['delta0']} | {k['T0_basal_hat']['rel_diff']:.1e} | {k['W']['rel_diff']:.1e} | "
                 f"{k['T_total_hat']['rel_diff']:.1e} | {k['y_min']['abs_diff']:.1e} | {'pasan' if k['pass'] else 'NO'} |")
    L += ["", "## Suelo de las amplitudes y representaciones", "",
          "| δ₀ | mín. ln q̂_k (flujo independiente) | ¿subnormal en lineal? | ronda 1 (lineal) | ¿utilizable? | dif. rel. de S frente a la ronda 2 |",
          "|---|---|---|---|---|---|"]
    for c in doc["cells"]:
        r = c["representations"]
        d = "—" if not r["linear_usable"] else f"{r['S_triggers_rel_diff']:.1e}"
        L.append(f"| {c['delta0']} | {', '.join(f'{x:.1f}' for x in r['independent_ln_q_min'])} | "
                 f"{'sí' if r['subnormal_in_linear'] else 'no'} | {r['round1_stop_reason']} | {'sí' if r['linear_usable'] else 'no'} | {d} |")
    L += ["", f"**Resultado.** Constantes: {'pasan' if doc['all_constants_pass'] else 'NO pasan'}. Acuerdo con las corridas "
          f"públicas: {'sí' if doc['all_agree'] else 'NO'}. Representaciones, donde la lineal es utilizable "
          f"({', '.join(str(x) for x in doc['representations_usable_at']) or 'ninguno'}): "
          f"{'coinciden' if doc['representations_all_agree_where_usable'] else 'NO coinciden'}. all_pass = {doc['all_pass']}.", "",
          "## Limitaciones", ""] + [f"- {x}" for x in doc["limitations"]]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="solo DOP853")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    doc = build(("DOP853",) if args.fast else METHODS)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(render(doc), encoding="utf-8")
    print(render(doc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
