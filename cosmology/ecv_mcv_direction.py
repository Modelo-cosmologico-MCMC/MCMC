"""Opción C de la línea ECV–MCV (decisión del autor del 17-dic, docs/decisiones_autor_2026-12-17.md, §3): ¿cuándo condensa
y cuándo evapora la MCV, y qué cambio de signo decide el cruce de w = −1? Derivación sin datos: no se ajusta ni se elige
ninguna ley por su parecido con observaciones.

CONVENCIONES (las de R8, cosmology/ecv_mcv_background.py). La variable es u = ln(1 + z), que crece hacia el pasado. La
conversión es Q = q(u)·H·ρ_E:
  - q > 0 es condensación de ECV en MCV;
  - q < 0 es evaporación de MCV en ECV.
En unidades de ρ_c0, con y_E la densidad de ECV y M la MCV comóvil (ρ_M = M·e^{3u}):

    dy_E/du = q·y_E,   dM/du = −q·y_E·e^{−3u},   M(u_ini) = M_early.

La conversión acumulada desde z_ini es Δ(u) = M(u) − M_early = ∫_u^{u_ini} q·y_E·e^{−3u'} du'. Un observador que supone
la materia conservada desde el CMB ve ρ_DE,ef = y_E + Δ·e^{3u}, y la identidad de PR-A dice:

    1 + w_ef(u) = Δ(u)·e^{3u} / ρ_DE,ef(u).

TEOREMAS CINEMÁTICOS (valen para cualquier ley q; con ρ_DE,ef > 0):
  T1. Si q ≥ 0 en todo u, entonces Δ ≥ 0 y w_ef ≥ −1 siempre.
  T2. Si q ≤ 0 en todo u, entonces w_ef ≤ −1 siempre.
  T3. w_ef cruza −1 en u* si y solo si Δ cambia de signo en u*.
  T4. Un cambio de signo de Δ en u* exige que q cambie de signo en (u*, u_ini), porque Δ(u_ini) = 0.
  T5. El recíproco es falso: q puede cambiar de signo sin que Δ lo haga.
  T6. El paso de w < −1 en el pasado a w > −1 hoy exige evaporación neta temprana (Δ < 0) y una condensación posterior
      que supere toda la evaporación acumulada.
El cruce de w = −1 lo decide el signo de la conversión ACUMULADA, no el del flujo instantáneo. Que el flujo cambie de
signo es necesario (T4), pero no suficiente (T5). El signo de 1 + w_ef depende además de la referencia: con la materia
de hoy como referencia, una condensación pura daría w_ef < −1. La de R8 es la materia del CMB.

DINÁMICA: EL SENTIDO DEL FLUJO. Si la condensación es proporcional a la ECV y la evaporación a la MCV, con tasas
específicas Γ_c y Γ_e > 0 (por unidad de densidad de la fuente), entonces

    Q = Γ_c·ρ_E − Γ_e·ρ_M = Γ_e·ρ_E·(K − r),   r = ρ_M/ρ_E,   K = Γ_c/Γ_e,   q = (Γ_e/H)·(K − r),

y dr/dt = Γ_e·(K − r)·(1 + r) − 3H·r. K es la razón de equilibrio: el valor de r en el que condensación y evaporación se
compensan. Toda ley con las dos partes no negativas se puede escribir así; el contenido físico está en cómo dependen
Γ_c y Γ_e del entorno, no en la forma.
  T7 (sentido del cambio). En un cero del flujo, r = K y la conversión se anula, así que r se diluye exactamente como la
     materia: d ln r/du = 3. Después del cero, el flujo es condensación si d ln K/du < 3 y evaporación si d ln K/du > 3.
     Es decir, pasa a condensación si K cae (hacia el futuro) más despacio que la dilución de la materia, y a
     evaporación si cae más deprisa. Vale para Γ_e(t) > 0 cualquiera.
  T7a. Con K constante, q cambia de signo como mucho una vez, de evaporación a condensación, y Δ cruza el cero como
     mucho una vez, hacia arriba: todo cruce de w = −1 va de w < −1 a w > −1.
  T7b. El paso de quintaesencia a fantasma exige que en algún cero del flujo se cumpla d ln K/du ≥ 3.
  T7′. Si la ley usa una razón local r_loc (por ejemplo, la del borde de los halos) en lugar de la media, el 3 se
     sustituye por d ln r_loc/du, que fija la estructura y no la dilución.
  T8 (dependencias). d ln K/du en el cero, para K ∝ X^p (dlnK_du_at_flux_zero):
     - X = 1 + z: p. La condensación pasa a evaporación solo si p > 3.
     - X = H: p·(3Ω_m + 4Ω_r)/2. Solo si p > 6/(3Ω_m + 4Ω_r), es decir, p > 2 en la era de materia.
     - X = R (curvatura escalar, ∝ ρ − 3P): 3p·Ω_m/(Ω_m + 4Ω_E). Solo si p > 1 + 4ρ_E/ρ_m; nunca con p ≤ 1.
     - X = ρ_m: 3p. Solo si p > 1.
     - Evaporación activada en halos por encima de un umbral (de masa o de potencial): Γ_e,ef ∝ f_coll y K_ef ∝ 1/f_coll,
       así que d ln K_ef/du = d ln f_coll/d ln a. Solo si la fracción colapsada crece más deprisa que a³. En
       Press–Schechter, d ln f_coll/d ln a = ν·f_D·√(2/π)·e^{−ν²/2}/erfc(ν/√2), con f_D = d ln D/d ln a: solo para
       halos raros (ν ≳ 1.5 con f_D = 1).
     - Condensación activada en halos: K_ef ∝ f_coll crece hacia el futuro y el flujo solo pasa a condensación.
  T9 (régimen rápido, Γ_e ≫ H, K constante). r sigue el punto fijo r* ∈ (0, K) de Γ_e·(K − r)·(1 + r) = 3H·r. Es
     estable y da q > 0: después del transitorio, solo hay condensación.
  T10 (régimen lento, a primer orden en γ = Γ_e/H0, K constante). Δ(u)/γ = ∫_u^{u_ini} (K·y_E0·e^{−3u'} − M0)/E du' no
     depende de γ (perturbative_boundaries):
     - el flujo cambia de signo antes de hoy si K > r_0 = M0/y_E0, en (1 + z_q)³ = K·y_E0/M0;
     - la conversión acumulada cambia de signo antes de hoy (y w cruza −1) si K > K_c(z_ini) > r_0.
     Entre r_0 y K_c está la región de T5: el flujo cambia de signo y w no cruza −1.
  T11 (coste de la evaporación temprana). La MCV que se evapora a redshift z se convierte en ECV con su densidad física,
     (1 + z)³ veces la comóvil, y la ECV no se diluye. Con Γ_e constante, la ECV creada desde z_ini crece como
     (2/3)·γ·(M0/√Ω_m)·(1 + z_ini)^{3/2} en la era de materia (early_ecv_created). O la conversión empieza tarde (R8 la
     activa en z_ini = 6), o Γ_e/H cae hacia el pasado más deprisa que (1 + z)^{−3/2} (por ejemplo, si la evaporación
     necesita halos), o la ECV creada domina el fondo y la historia deja de ser una corrección del fiducial.

Estatuto: derivación interna (E8) sin datos. Las dependencias de T8 son candidatas: qué dependencia tiene la ontología
lo decide el autor.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import brentq
from scipy.special import erfc

OMEGA_R_H2 = 4.18e-5        # radiación (fotones y neutrinos sin masa), el mismo orden que el fondo de R8
DILUTION = 3.0              # d ln(ρ_M/ρ_E)/du en un cero del flujo: la materia se diluye como (1+z)³ y la ECV no cambia


def accumulated(u, q, yE):
    """Δ(u) = ∫_u^{u_ini} q·y_E·e^{−3u'} du' en una rejilla creciente de u (trapecios acumulados desde u_ini)."""
    u, f = np.asarray(u, dtype=float), np.asarray(q, dtype=float) * np.asarray(yE, dtype=float) * np.exp(-3.0 * np.asarray(u))
    seg = 0.5 * (f[1:] + f[:-1]) * np.diff(u)
    return np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])


def one_plus_w(u, yE, Delta):
    """La identidad de PR-A: 1 + w_ef = Δ·e^{3u}/ρ_DE,ef, con ρ_DE,ef = y_E + Δ·e^{3u}."""
    u, yE, D = (np.asarray(x, dtype=float) for x in (u, yE, Delta))
    rho = yE + D * np.exp(3.0 * u)
    return D * np.exp(3.0 * u) / rho


def time_ordered_changes(z, y, tol: float = 0.0) -> list:
    """Cambios de signo de y en una rejilla de z creciente, en orden cronológico (del más antiguo al más reciente). «from»
    es el signo antes del cambio (z mayor) y «to» el de después (z menor). Los valores con |y| ≤ tol no cuentan; el cero
    se interpola linealmente."""
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    s = np.where(np.abs(y) <= tol, 0.0, np.sign(y))
    idx = np.flatnonzero(s != 0)
    out = []
    for a, b in itertools.pairwise(idx):
        if s[a] != s[b]:
            zc = float(z[a] + (z[b] - z[a]) * (-y[a]) / (y[b] - y[a]))
            out.append({"z": zc, "from": int(s[b]), "to": int(s[a])})
    return out[::-1]


def sign_changes(x, y, tol: float = 0.0) -> list:
    """Los x en que y cambia de signo (interpolación lineal). Los valores con |y| ≤ tol no cuentan."""
    return [c["z"] for c in time_ordered_changes(x, y, tol)]


def flux_zero_direction(dlnK_du: float, dlnr_du: float = DILUTION) -> int:
    """T7. Signo del flujo después de un cero, para q = f·(K − r) con f > 0. Devuelve +1 (condensación) si
    d ln K/du < d ln r/du, −1 (evaporación) si es mayor y 0 si son iguales (marginal: decide el orden siguiente).
    Para la razón media r = ρ_M/ρ_E, d ln r/du = 3 en el cero."""
    if dlnK_du < dlnr_du:
        return 1
    if dlnK_du > dlnr_du:
        return -1
    return 0


def dlnK_du_at_flux_zero(family: str, p: float, yb: float, yM: float, yE: float, yr: float = 0.0) -> float:
    """T8. d ln K/du en un cero del flujo para K ∝ X^p. Densidades en unidades de ρ_c0: bariones, MCV, ECV y radiación.
    En el cero no hay conversión, así que solo cuentan la dilución y la conservación de la energía total."""
    rho_m = yb + yM
    if family == "constante":
        return 0.0
    if family == "tiempo":                       # X = 1 + z
        return float(p)
    if family == "H":                            # dE²/du = 3ρ_m + 4ρ_r siempre (Q se cancela)
        return p * (3.0 * rho_m + 4.0 * yr) / (2.0 * (rho_m + yE + yr))
    if family == "R":                            # R ∝ ρ − 3P = ρ_m + 4ρ_E (la radiación no tiene traza)
        return 3.0 * p * rho_m / (rho_m + 4.0 * yE)
    if family == "rho_m":
        return 3.0 * p
    raise ValueError(f"familia desconocida: {family}")


def _fiducial(Omega_m: float, h: float, omega_b: float) -> tuple:
    Omega_b, Omega_r = omega_b / h ** 2, OMEGA_R_H2 / h ** 2
    return Omega_b, Omega_r, 1.0 - Omega_m - Omega_r, Omega_m - Omega_b


def K_family(family: str, K0: float, p: float, Omega_m: float = 0.31, h: float = 0.68,
             omega_b: float = 0.0224) -> Callable:
    """K(u, y_b, y_M, y_E, y_r) = K0·(X/X_fid,0)^p, normalizada con el fondo fiducial de hoy (sin conversión)."""
    Ob, Or, yE0, M0 = _fiducial(Omega_m, h, omega_b)
    ref = {"H": math.sqrt(Ob + M0 + yE0 + Or), "R": Ob + M0 + 4.0 * yE0, "rho_m": Ob + M0}

    def X(u, yb, yM, yE, yr):
        if family == "constante":
            return 1.0
        if family == "tiempo":
            return math.exp(u)
        if family == "H":
            return math.sqrt(yb + yM + yE + yr) / ref["H"]
        if family == "R":
            return (yb + yM + 4.0 * yE) / ref["R"]
        if family == "rho_m":
            return (yb + yM) / ref["rho_m"]
        raise ValueError(f"familia desconocida: {family}")

    return lambda u, yb, yM, yE, yr: K0 * X(u, yb, yM, yE, yr) ** p


def detailed_balance_history(gamma: float, K, q_extra: Callable | None = None, Omega_m: float = 0.31, h: float = 0.68,
                             omega_b: float = 0.0224, z_ini: float = 6.0, n: int = 2001) -> dict:
    """La plantilla de equilibrio detallado, integrada hacia delante en el tiempo desde z_ini.
    - Parámetros: Γ_e = γ·H0 constante; K es un número o una función K(u, y_b, y_M, y_E, y_r) (K_family). Entonces
      q = (γ/E)·(K − r) + q_extra(u), con r = ρ_M/ρ_E. q_extra es un canal que no sale del equilibrio detallado (por
      defecto, ninguno): sirve para los mutantes de T7.
    - Condiciones iniciales: en z_ini, las de un fondo fiducial sin conversión (y_E = 1 − Ω_m − Ω_r, M = Ω_m − Ω_b),
      así que M_early es la MCV que ve el CMB.
    - Devuelve la historia en una rejilla de u: q, Δ, 1 + w_ef, K, los cambios de signo con su sentido, el sentido que
      predice T7 en cada cero del flujo y si las densidades son positivas.
    Sin datos: el fondo fiducial solo fija la escala; no se compara con ninguna observación."""
    Ob, Or, yE0, M0 = _fiducial(Omega_m, h, omega_b)
    u_ini = math.log1p(z_ini)
    K_of = K if callable(K) else (lambda *_: K)

    def parts(u, M):
        e3 = math.exp(3.0 * u)
        return Ob * e3, M * e3, Or * e3 * math.exp(u)

    def q_of(u, yE, M):
        yb, yM, yr = parts(u, M)
        E = math.sqrt(max(yb + yM + yE + yr, 1e-300))
        q = gamma / E * (K_of(u, yb, yM, yE, yr) - yM / yE)
        return q + (q_extra(u) if q_extra is not None else 0.0)

    def rhs(t, y):                       # t = −u: hacia delante en el tiempo
        u = -t
        yE, M = y
        q = q_of(u, yE, M)
        return [-q * yE, q * yE * math.exp(-3.0 * u)]

    t_eval = np.linspace(-u_ini, 0.0, n)
    sol = solve_ivp(rhs, (-u_ini, 0.0), [yE0, M0], t_eval=t_eval, method="Radau", rtol=1e-10, atol=1e-13)
    u = -sol.t[::-1]
    yE, M = sol.y[0][::-1], sol.y[1][::-1]
    yb, yM, yr = Ob * np.exp(3.0 * u), M * np.exp(3.0 * u), Or * np.exp(4.0 * u)
    q = np.array([q_of(a, b, c) for a, b, c in zip(u, yE, M)])
    K_path = np.array([K_of(a, b, c, d, e) for a, b, c, d, e in zip(u, yb, yM, yE, yr)])
    Delta = M - M0
    opw = one_plus_w(u, yE, Delta)
    rho_de = yE + Delta * np.exp(3.0 * u)
    z = np.expm1(u)
    with np.errstate(divide="ignore", invalid="ignore"):          # K = 0: sin ceros del flujo
        dlnK = np.gradient(np.log(K_path), u)
    q_changes = time_ordered_changes(z, q)
    for c in q_changes:
        c["dlnK_du"] = float(np.interp(c["z"], z, dlnK))
        c["predicted_to"] = flux_zero_direction(c["dlnK_du"])
        c["label"] = "evaporación → condensación" if c["to"] > 0 else "condensación → evaporación"
    D_changes = time_ordered_changes(z, Delta, tol=1e-12 * M0)
    for c in D_changes:
        c["label"] = "fantasma → quintaesencia" if c["to"] > 0 else "quintaesencia → fantasma"
    return {"gamma": gamma, "K": "K(u, estado)" if callable(K) else K, "success": bool(sol.success),
            "u": u, "z": z, "q": q, "Delta": Delta, "one_plus_w": opw, "rho_DE_ef": rho_de, "K_path": K_path,
            "yE": yE, "M": M, "yb": yb, "yM": yM, "yr": yr, "r": yM / yE,
            "q_changes": q_changes, "Delta_changes": D_changes,
            "q_sign_changes_z": [c["z"] for c in q_changes], "Delta_sign_changes_z": [c["z"] for c in D_changes],
            "w_crossings_z": sign_changes(z, opw),
            "crossing_direction": D_changes[0]["label"] if D_changes else None,
            "admissible": bool(np.min(yE) > 0 and np.min(M) > 0 and np.min(rho_de) > 0),
            "Delta_today_over_M": float(Delta[0] / M0), "w_today": float(opw[0] - 1.0)}


def conservation_residual(u, yb, yM, yE, yr) -> float:
    """Máximo de |d(ρ_total)/du − 3(ρ_b + ρ_M) − 4ρ_r| relativo a ρ_total: cero si la conversión conserva la energía total
    (la ECV pierde lo que gana la MCV). Derivada numérica en la rejilla; se ignoran los dos extremos."""
    tot = np.asarray(yb) + np.asarray(yM) + np.asarray(yE) + np.asarray(yr)
    res = np.gradient(tot, u) - 3.0 * (np.asarray(yb) + np.asarray(yM)) - 4.0 * np.asarray(yr)
    return float(np.max(np.abs(res[1:-1]) / tot[1:-1]))


def quasi_static_ratio(gamma: float, K: float, E: float) -> float:
    """T9. El punto fijo r* ∈ (0, K) de γ·(K − r)·(1 + r) = 3E·r (con Γ_e = γ·H0 y H = E·H0)."""
    b = gamma * K - gamma - 3.0 * E
    return (b + math.sqrt(b * b + 4.0 * gamma * gamma * K)) / (2.0 * gamma)


def _E_fid(u, Ob, Or, yE0, M0):
    return np.sqrt((Ob + M0) * np.exp(3.0 * u) + Or * np.exp(4.0 * u) + yE0)


def perturbative_Delta(u, gamma: float, K: float, z_ini: float = 6.0, Omega_m: float = 0.31, h: float = 0.68,
                       omega_b: float = 0.0224):
    """T10. Δ(u) a primer orden en γ: γ·∫_u^{u_ini} (K·y_E0·e^{−3u'} − M0)/E_fid du', en una rejilla creciente de u que
    empieza en 0 y llega a u_ini = ln(1 + z_ini)."""
    Ob, Or, yE0, M0 = _fiducial(Omega_m, h, omega_b)
    u = np.asarray(u, dtype=float)
    f = (K * yE0 * np.exp(-3.0 * u) - M0) / _E_fid(u, Ob, Or, yE0, M0)
    seg = 0.5 * (f[1:] + f[:-1]) * np.diff(u)
    return gamma * np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])


def perturbative_boundaries(z_ini: float = 6.0, Omega_m: float = 0.31, h: float = 0.68, omega_b: float = 0.0224,
                            n: int = 20001) -> dict:
    """T10. Las fronteras del régimen lento con K constante: r_0 (el flujo cambia de signo antes de hoy) y K_c (la
    conversión acumulada también). No dependen de γ."""
    Ob, Or, yE0, M0 = _fiducial(Omega_m, h, omega_b)
    u = np.linspace(0.0, math.log1p(z_ini), n)
    E = _E_fid(u, Ob, Or, yE0, M0)
    I0, I3 = trapezoid(1.0 / E, u), trapezoid(np.exp(-3.0 * u) / E, u)
    return {"z_ini": z_ini, "r_0": M0 / yE0, "K_c": M0 * I0 / (yE0 * I3)}


def early_ecv_created(gamma: float, z_ini: float, Omega_m: float = 0.31, h: float = 0.68, omega_b: float = 0.0224,
                      n: int = 20001) -> float:
    """T11. La ECV que crea la evaporación entre z_ini y hoy a primer orden en γ con K = 0 (el peor caso):
    γ·∫_0^{u_ini} M0·e^{3u}/E_fid du, en unidades de ρ_c0."""
    Ob, Or, yE0, M0 = _fiducial(Omega_m, h, omega_b)
    u = np.linspace(0.0, math.log1p(z_ini), n)
    return float(gamma * trapezoid(M0 * np.exp(3.0 * u) / _E_fid(u, Ob, Or, yE0, M0), u))


def phase_diagram(gammas, Ks, **kw) -> list:
    """Para cada (γ, K): ¿cambia de signo el flujo q? ¿cambia la conversión acumulada Δ (y por tanto w_ef cruza −1)? Y
    en qué z y en qué sentido."""
    rows = []
    for g in gammas:
        for K in Ks:
            h = detailed_balance_history(g, K, **kw)
            rows.append({"gamma": g, "K": K, "admissible": h["admissible"], "success": h["success"],
                         "q_changes": len(h["q_changes"]), "q_change_z": h["q_sign_changes_z"][:2],
                         "q_labels": [c["label"] for c in h["q_changes"]],
                         "Delta_changes": len(h["Delta_changes"]), "w_cross_z": h["w_crossings_z"][:2],
                         "direction": h["crossing_direction"], "w_today": h["w_today"],
                         "Delta_today_over_M": h["Delta_today_over_M"]})
    return rows


def collapsed_growth_rate_ps(nu, f_growth: float = 1.0):
    """T8, halos. d ln f_coll/d ln a en Press–Schechter, con f_coll = erfc(ν/√2) y ν = δ_c/(σ·D):
    ν·f_D·√(2/π)·e^{−ν²/2}/erfc(ν/√2), con f_D = d ln D/d ln a."""
    nu = np.asarray(nu, dtype=float)
    return nu * f_growth * math.sqrt(2.0 / math.pi) * np.exp(-nu * nu / 2.0) / erfc(nu / math.sqrt(2.0))


def ps_threshold_nu(f_growth: float = 1.0, target: float = DILUTION) -> float:
    """El ν por encima del cual la fracción colapsada crece más deprisa que a^target (T8, halos)."""
    return float(brentq(lambda x: float(collapsed_growth_rate_ps(x, f_growth)) - target, 0.05, 20.0))


def halo_activation_rate(z: float, M_min: float, kind: str = "ST", dz: float = 1e-3) -> float:
    """d ln f_h/d ln a con la función de masa del repositorio (cosmology/halo_exchange.f_h, fondo fiducial). Si la
    evaporación solo actúa en halos por encima de M_min, este es el d ln K_ef/du de T8."""
    from cosmology.halo_exchange import f_h
    lo, hi = f_h(z - dz, M_min, kind), f_h(z + dz, M_min, kind)
    return float(-(1.0 + z) * (math.log(hi) - math.log(lo)) / (2.0 * dz))
