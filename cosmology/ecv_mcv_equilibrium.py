"""ECV–MCV: el equilibrio (acta del autor del 18-dic, §6; punto 7 de las prioridades del §8). Investigación posterior al
conocimiento de R8: no usa datos, no elige K para obtener ningún cruce y no diseña ningún contraste. La futura R9 queda
clasificada como posterior a R8, como pide el acta.

PARTE DE la opción C del 17-dic (cosmology/ecv_mcv_direction.py): u = ln(1 + z), q = Q/(H·ρ_E) y la plantilla

    Q_neto = Q_cond − Q_evap = Γ_c·ρ_E − Γ_e·ρ_M = Γ_e·ρ_E·(K − r),   r = ρ_M/ρ_E,   K = Γ_c/Γ_e.

1. UNA MISMA DINÁMICA (`potential_model`). Si el intercambio relaja un único potencial f(ρ_M, ρ_E; ρ_b) a lo largo de la
   línea de intercambio (ρ_M + ρ_E fijo), el flujo neto tiene el signo de la afinidad A = μ_E − μ_M, con μ_X = ∂f/∂ρ_X.
   - Con f = τ·Σ_X ρ_X·(ln(ρ_X/n_X) − 1) − F_int y la cinética de De Donder, Q_cond = k·e^{μ_E/τ} y Q_evap = k·e^{μ_M/τ}.
     Las dos direcciones son los dos signos de A, y las dos tasas no tienen la misma expresión.
   - Es la plantilla con K = (n_M/n_E)·e^ψ y ψ = (∂_M − ∂_E)F_int/τ: la dependencia de K del estado es la interacción.
     Sin interacción, K es constante.
   - Equilibrio: A = 0, es decir, r = K. Estabilidad: la convexidad de f a lo largo del intercambio, que equivale a T13.
   - Pero toda K positiva sale de algún F_int (basta ψ = ln(K·n_E/n_M)). La condición de potencial fija la estructura,
     no K: el contenido está en F_int, que el MCMC no define.

2. EL CONJUNTO MÍNIMO (`background_scalars`). K es un cociente de densidades: adimensional y escalar.
   - En el fondo FLRW, H² ∝ ρ_total y R ∝ ρ_m + 4ρ_E. Divididos por ρ_E son funciones de x_b = ρ_b/ρ_E, r = ρ_M/ρ_E y
     x_r = ρ_r/ρ_E. Sin una escala nueva, toda K así es función de esos cocientes. Las familias de T8 normalizadas con
     el fondo de hoy esconden una escala (la de hoy).
   - La conservación total la da la forma de intercambio: lo que pierde una componente lo gana la otra.
   - Las variables locales del acta (estado del halo, gradientes, contorno) solo entran en el fondo como promedios con una
     escala nueva, por ejemplo un umbral de masa (T8, halos).
   - La ley de Cronos vale N ≡ 1 en el fondo (Def. 6.4, core/s_clock.py). La débil (cronos/cronos_v3.py) trae la escala
     ρ_c.
   - El Campo de Adrián tras Florencia no tiene evolución definida en el repositorio (hueco declarado,
     diccionario-unidad-S-post-florencia).
   - Lo mínimo es una variable, x = ρ_m/ρ_E = x_b + r. Las leyes de potencia K = κ·x^p son las únicas sin un valor
     preferido de x, es decir, sin una época preferida.

3. EQUILIBRIO E INSTANTÁNEO.
   - r es el cociente instantáneo. K(estado) es el cociente de equilibrio que fija el estado presente.
   - r_eq es el punto fijo r = K(x_b, r) a x_b dado. Es distinto de K(estado) si K depende de r.
   - El balance b = (K − r)/(K + r) = (Q_cond − Q_evap)/(Q_cond + Q_evap) está en (−1, 1). Hay predominio de
     condensación si b > b_tol, equilibrio si |b| ≤ b_tol y predominio de evaporación si b < −b_tol (`phases`, con b_tol
     declarado).

TEOREMAS. Con las elasticidades ε_b = ∂ln K/∂ln x_b y ε_r = ∂ln K/∂ln r, y ε = ε_b + ε_r:
  T12 (sentido; generaliza T7 a K del estado). En un cero del flujo no hay conversión: x_b y r se diluyen como e^{3u}, así
      que d ln K/du = 3ε. Después del cero, el flujo es condensación si ε < 1 y evaporación si ε > 1.
  T13 (estabilidad). El equilibrio es estable a lo largo del intercambio (ρ_b y ρ_M + ρ_E fijos) si y solo si
      ε_r + ε_b·K/(1 + K) < 1. La tasa lineal es −Γ_e·(1 + K)·(margen).
  T14 (régimen de equilibrio: Γ_e ≫ H y equilibrio estable). r sigue a K con K − r = q·H/Γ_e, y el flujo tiende a
      q_eq = 3(1 − ε)/[(1 + K)(1 − ε_r)/K − ε_b]. No depende de Γ_e. El denominador es positivo si y solo si se cumple
      T13, así que el signo de q_eq es el de 1 − ε. El flujo se invierte donde ε cruza 1.
  T15 (sin época preferida). Con ε constante, el flujo se invierte como mucho una vez:
      - de evaporación a condensación si ε < 1, y de condensación a evaporación si ε > 1;
      - la conversión acumulada cruza el cero como mucho una vez, y w cruza −1 como mucho una vez: de fantasma a
        quintaesencia si ε < 1 y de quintaesencia a fantasma si ε > 1;
      - en el régimen de equilibrio no hay inversión;
      - con ε > 1 y condensación, la ECV se agota en un tiempo finito: al vaciarse, x y r crecen como 1/ρ_E y K como
        ρ_E^{−ε}, así que dρ_E/dt ∝ −ρ_E^{1−ε} (`where_it_stops`).
  T16 (el orden del acta con un equilibrio estable). Condensación → equilibrio → evaporación con un equilibrio estable en
      el cero exige ε > 1 y el margen de T13 positivo, es decir, ε_b > (ε − 1)(1 + K) > 0. K tiene que depender de materia
      que no se convierte. Si depende solo de la MCV (ε_b = 0), ese equilibrio es inestable. El orden inverso
      (ε < 1) es siempre estable si las elasticidades son ≥ 0.

Estatuto: derivación interna (E8) sin datos. Ninguna familia de K se propone: las de este módulo ilustran los teoremas.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from . import ecv_mcv_direction as D

VARIABLES = ("x", "x_b", "r")      # materia total, materia que no se convierte (bariones), la propia MCV
B_TOL = 0.1                        # tolerancia declarada del balance para hablar de fase de equilibrio


def background_scalars(yb, yM, yE, yr=0.0) -> dict:
    """Los escalares del fondo divididos por ρ_E. H²/(8πGρ_E/3) = 1 + x_b + r + x_r, y R/(8πGρ_E) = x_b + r + 4: la
    radiación no tiene traza y la ECV, con p = −ρ, aporta 4ρ_E. Solo dependen de los cocientes."""
    xb, r, xr = yb / yE, yM / yE, yr / yE
    return {"x_b": xb, "r": r, "x_r": xr, "x": xb + r, "H2_over_E": 1.0 + xb + r + xr, "R_over_E": xb + r + 4.0}


def _X(variable: str, yb, yM, yE):
    if variable == "x":
        return (yb + yM) / yE
    if variable == "x_b":
        return yb / yE
    if variable == "r":
        return yM / yE
    raise ValueError(f"variable desconocida: {variable!r} ({' | '.join(VARIABLES)})")


def K_power(kappa: float, p: float, variable: str = "x") -> Callable:
    """K = κ·X^p con X un cociente de densidades (VARIABLES). Sin escala: no cambia si todas las densidades se multiplican
    por el mismo factor. Su elasticidad es constante, p."""
    _X(variable, 1.0, 1.0, 1.0)
    return lambda u, yb, yM, yE, yr: kappa * _X(variable, yb, yM, yE) ** p


def K_saturating(K_max: float, p: float, x_s: float, variable: str = "x") -> Callable:
    """K = K_max·X^p/(x_s^p + X^p). Vale 0 en X = 0 y satura. x_s es un valor preferido de X, es decir, una época. Su
    elasticidad, p·x_s^p/(x_s^p + X^p), cruza 1 si p > 1."""
    _X(variable, 1.0, 1.0, 1.0)

    def K(u, yb, yM, yE, yr):
        X = _X(variable, yb, yM, yE)
        return K_max * X ** p / (x_s ** p + X ** p)
    return K


def elasticities(K: Callable, yb: float, yM: float, yE: float, yr: float = 0.0, h: float = 1e-6) -> tuple[float, float]:
    """(ε_b, ε_r) por diferencias centradas en logaritmos. Multiplicar ρ_b cambia x_b a r fijo; multiplicar ρ_M, r a x_b
    fijo."""
    d = math.log1p(h) - math.log1p(-h)

    def lnK(a, b):
        return math.log(K(0.0, a, b, yE, yr))
    eb = (lnK(yb * (1 + h), yM) - lnK(yb * (1 - h), yM)) / d
    er = (lnK(yb, yM * (1 + h)) - lnK(yb, yM * (1 - h))) / d
    return float(eb), float(er)


def direction_after_flux_zero(eps: float) -> int:
    """T12. +1 (condensación) si ε < 1, −1 (evaporación) si ε > 1 y 0 si ε = 1 (marginal)."""
    return D.flux_zero_direction(3.0 * eps)


def stability_margin(K_value: float, eps_b: float, eps_r: float) -> float:
    """T13. 1 − ε_r − ε_b·K/(1 + K): positivo si el equilibrio es estable a lo largo del intercambio."""
    return 1.0 - eps_r - eps_b * K_value / (1.0 + K_value)


def exchange_derivative(K: Callable, yb: float, yM: float, yE: float, yr: float = 0.0, h: float = 1e-6) -> float:
    """ρ_E·d(K − r)/dρ_M a lo largo del intercambio (ρ_b y ρ_M + ρ_E fijos), por diferencias centradas. En un equilibrio
    es la tasa lineal de la relajación en unidades de Γ_e: negativa si es estable."""
    S, dm = yM + yE, h * yM

    def g(m):
        return K(0.0, yb, m, S - m, yr) - m / (S - m)
    return float(yE * (g(yM + dm) - g(yM - dm)) / (2.0 * dm))


def exchange_relaxation(K: Callable, yb: float, S: float, rhoM0: float, t_end: float, yr: float = 0.0) -> dict:
    """Relajación sin expansión a lo largo del intercambio: dρ_M/dt = ρ_E·(K − r), con ρ_E = S − ρ_M y t en unidades de
    1/Γ_e. Para comprobar T13 con la dinámica, no solo con la fórmula."""
    def rhs(t, y):
        m = min(max(y[0], 1e-300), S * (1.0 - 1e-15))
        e = S - m
        return [e * (K(0.0, yb, m, e, yr) - m / e)]
    sol = solve_ivp(rhs, (0.0, t_end), [rhoM0], method="LSODA", rtol=1e-11, atol=1e-14 * S)
    return {"success": bool(sol.success), "t": sol.t, "rhoM": sol.y[0]}


def quasi_static_flux(K_value: float, eps_b: float, eps_r: float) -> float:
    """T14. q_eq = 3(1 − ε)/[(1 + K)(1 − ε_r)/K − ε_b]. Sale de exigir d ln r/du = d ln K/du con r = K, usando
    d ln r/du = 3 − q(1 + r)/r y d ln x_b/du = 3 − q."""
    eps = eps_b + eps_r
    return 3.0 * (1.0 - eps) / ((1.0 + K_value) * (1.0 - eps_r) / K_value - eps_b)


def balance(K_value, r):
    """b = (K − r)/(K + r) = (Q_cond − Q_evap)/(Q_cond + Q_evap)."""
    K_value, r = np.asarray(K_value, dtype=float), np.asarray(r, dtype=float)
    return (K_value - r) / (K_value + r)


def phases(z, b, tol: float = B_TOL) -> list[dict]:
    """Las fases en orden cronológico (de z mayor a z menor): «condensación» si b > tol, «equilibrio» si |b| ≤ tol y
    «evaporación» si b < −tol, con el intervalo de z de cada una."""
    z, b = np.asarray(z, dtype=float), np.asarray(b, dtype=float)
    order = np.argsort(-z)
    z, b = z[order], b[order]
    lab = np.where(b > tol, "condensación", np.where(b < -tol, "evaporación", "equilibrio"))
    out = []
    for k in range(len(z)):
        if not out or out[-1]["phase"] != lab[k]:
            out.append({"phase": str(lab[k]), "z_from": float(z[k]), "z_to": float(z[k])})
        else:
            out[-1]["z_to"] = float(z[k])
    return out


def history(gamma: float, K, **kw) -> dict:
    """La historia de la plantilla de equilibrio detallado (D.detailed_balance_history) con lo que añade este módulo:
    - el balance y las fases;
    - en cada cero del flujo, las elasticidades del estado y el sentido que predice T12.
    Si el integrador falla (las historias muy alejadas del fondo fiducial pueden hacerlo), devuelve success = False."""
    try:
        h = D.detailed_balance_history(gamma, K, **kw)
    except (ValueError, IndexError, OverflowError, ZeroDivisionError, FloatingPointError) as exc:
        return {"gamma": gamma, "success": False, "error": f"{type(exc).__name__}: {exc}",
                "diagnosis": where_it_stops(gamma, K, **kw)}
    if not h["success"]:
        h["diagnosis"] = where_it_stops(gamma, K, **kw)
        return h
    K_of = K if callable(K) else (lambda *_: K)
    h["balance"] = balance(h["K_path"], h["r"])
    h["phases"] = phases(h["z"], h["balance"])
    for c in h["q_changes"]:
        yb, yM, yE, yr = (float(np.interp(c["z"], h["z"], h[k])) for k in ("yb", "yM", "yE", "yr"))
        eb, er = elasticities(K_of, yb, yM, yE, yr)
        c["eps_b"], c["eps_r"] = eb, er
        c["predicted_to_eps"] = direction_after_flux_zero(eb + er)
        c["stability_margin"] = stability_margin(K_of(0.0, yb, yM, yE, yr), eb, er)
    return h


def where_it_stops(gamma: float, K, Omega_m: float = 0.31, h: float = 0.68, omega_b: float = 0.0224, z_ini: float = 6.0,
                   **_) -> dict:
    """Integra la misma plantilla que D.detailed_balance_history, sin rejilla de salida, y dice dónde se detiene y con qué
    ECV y MCV comóvil, relativas a las iniciales. Sirve para distinguir un agotamiento de la ECV (condensación desbocada)
    de un fallo numérico."""
    Ob, Or, yE0, M0 = D._fiducial(Omega_m, h, omega_b)
    K_of = K if callable(K) else (lambda *_: K)

    def rhs(t, y):
        u = -t
        yE, M = y
        e3 = math.exp(3.0 * u)
        yb, yM, yr = Ob * e3, M * e3, Or * e3 * math.exp(u)
        q = gamma / math.sqrt(max(yb + yM + yE + yr, 1e-300)) * (K_of(u, yb, yM, yE, yr) - yM / yE)
        return [-q * yE, q * yE * math.exp(-3.0 * u)]
    sol = solve_ivp(rhs, (-math.log1p(z_ini), 0.0), [yE0, M0], method="Radau", rtol=1e-10, atol=1e-13)
    return {"reaches_today": bool(sol.success), "z_stop": float(math.expm1(-sol.t[-1])),
            "yE_over_initial": float(sol.y[0][-1] / yE0), "M_over_initial": float(sol.y[1][-1] / M0)}


def potential_model(F_int: Callable, tau: float = 1.0, n_M: float = 1.0, n_E: float = 1.0, k: float = 1.0,
                    h: float = 1e-6) -> dict:
    """La misma dinámica en los dos sentidos (§1 del módulo). f = τ·Σ ρ_X(ln(ρ_X/n_X) − 1) − F_int(ρ_M, ρ_E, ρ_b), con
    derivadas numéricas de F_int. Devuelve funciones del estado (ρ_M, ρ_E, ρ_b):
    - mu: (μ_M, μ_E);
    - rates: (Q_cond, Q_evap) = (k·e^{μ_E/τ}, k·e^{μ_M/τ}), la cinética de De Donder;
    - K: (n_M/n_E)·e^ψ, con ψ = (∂_M − ∂_E)F_int/τ;
    - convexity: la segunda derivada de f a lo largo del intercambio (δρ_M = −δρ_E)."""
    def dF(m, e, b):
        dm, de = h * max(m, 1e-300), h * max(e, 1e-300)
        return ((F_int(m + dm, e, b) - F_int(m - dm, e, b)) / (2 * dm),
                (F_int(m, e + de, b) - F_int(m, e - de, b)) / (2 * de))

    def mu(m, e, b):
        fm, fe = dF(m, e, b)
        return tau * math.log(m / n_M) - fm, tau * math.log(e / n_E) - fe

    def rates(m, e, b):
        mM, mE = mu(m, e, b)
        return k * math.exp(mE / tau), k * math.exp(mM / tau)

    def K(m, e, b):
        fm, fe = dF(m, e, b)
        return n_M / n_E * math.exp((fm - fe) / tau)

    def convexity(m, e, b, step: float = 1e-4):
        d = step * min(m, e)

        def A(mm):
            a, c = mu(mm, m + e - mm, b)
            return a - c
        return (A(m + d) - A(m - d)) / (2 * d)

    return {"mu": mu, "rates": rates, "K": K, "convexity": convexity}


def equilibrium_on_exchange_line(K: Callable, yb: float, S: float, yr: float = 0.0, n: int = 2000) -> list[float]:
    """Los ρ_M de la línea ρ_M + ρ_E = S en los que K(estado) = r (puede haber varios)."""
    m = S * np.logspace(-9, math.log10(1.0 - 1e-9), n)

    def g(mm):
        try:
            return K(0.0, yb, mm, S - mm, yr) - mm / (S - mm)
        except OverflowError:
            return math.inf
    vals = np.array([g(v) for v in m])
    roots = []
    ok = np.isfinite(vals[:-1]) & np.isfinite(vals[1:])
    for i in np.flatnonzero(ok & (np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)):
        roots.append(float(brentq(g, m[i], m[i + 1], xtol=1e-14 * S)))
    return roots
