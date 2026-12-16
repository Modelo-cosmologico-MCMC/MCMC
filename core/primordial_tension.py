"""Tensión Primordial completa: serie en √δ₀, definiciones y dominio (PR-B, H-GLOBAL-001, 16-dic-2026).

Qué añade a lo que ya había. El repositorio separa desde el 21-sep la ley 3.4 (T₀ = c̄·δ₀³, sin inclinación) y la
Tensión Primordial del paisaje completo (V_fv − V_tv con −η·χ; core.s_clock.radial_landscape), y publica su primer
orden, κ₁·√δ₀ (core.s_clock.kappa1_tilt; errata 2 de la lista v36). Este módulo da la serie completa hasta δ₀² con
coeficientes cerrados, la compara con el paisaje exacto en todo el dominio metastable y reúne en una tabla las
«tensiones» que el programa usa con nombres parecidos.

Derivación (transformada de Legendre en el rayo θ). En la variable escalada ρ = √δ₀·u el Basal del rayo es

    V(u) = δ₀³·[f(u) − a·u],   f(u) = ½m̄²u² − ¼b̄u⁴ + (C0/6)u⁶,   a = ē·(cos θ − sin θ)·√δ₀/√2.

Cada mínimo u* de f se desplaza con a, y el valor del mínimo de f(u) − a·u junto a u* es (teorema de la envolvente,
dG/da = −u(a), con f₂, f₃, f₄ las derivadas de f en u*)

    G(a) = f(u*) − a·u* − a²/(2f₂) + f₃·a³/(6f₂³) − (f₃²/(8f₂⁵) − f₄/(24f₂⁴))·a⁴ + O(a⁵).

El falso vacío nace en u* = 0 (f₂ = m̄², f₃ = 0, f₄ = −6b̄): G_fv = −a²/(2m̄²) − b̄·a⁴/(4m̄⁸) + O(a⁶).
El vacío verdadero nace en u₊ = √κ₊ con f(u₊) = −c̄. La Tensión Primordial completa es T₀ = δ₀³·(G_fv − G_tv):

    T₀/(c̄δ₀³) = 1 + κ₁√δ₀ + κ₂δ₀ + κ₃δ₀^{3/2} + κ₄δ₀² + O(δ₀^{5/2})

    κ₁ = ē_θ·u₊/(√2·c̄)                               (= 1.36068 con las formas por defecto; ya en kappa1_tilt)
    κ₂ = ē_θ²·(1/f₂ − 1/m̄²)/(4c̄)                       (= −0.27193)
    κ₃ = −ē_θ³·f₃/(12√2·c̄·f₂³)                         (= −0.00243)
    κ₄ = ē_θ⁴·(f₃²/(8f₂⁵) − f₄/(24f₂⁴) − b̄/(4m̄⁸))/(4c̄)  (= −0.22256)

con ē_θ = ē·(cos θ − sin θ) y f₂, f₃, f₄ evaluadas en u₊. La serie del falso vacío tiene radio de convergencia
a_c = g_max (la espinodal): converge en todo el dominio metastable δ₀ < δ₀_max, más despacio al acercarse a él.

Estatuto: derivación matemática con verificación numérica (E8), sin datos ni letra. No cambia ninguna cifra publicada:
el reloj S ya usa T₀ del paisaje completo, y la decisión A del autor (22-sep) ya nombra esa T₀ en el Lema 10.3.
"""

from __future__ import annotations

import numpy as np

from .basal import (
    B_BAR,
    C0_DEFAULT,
    E_BAR,
    M_BAR,
    T0_analytic,
    c_bar,
    chi_residue,
    chi_residue_c4,
    kappa_plus,
)

SERIES_ORDER = 4          # la serie llega a δ₀² (κ₄); el resto es O(δ₀^{5/2})


def _f_derivatives(u: float, m_bar: float, b_bar: float, C0: float) -> tuple[float, float, float]:
    """f₂, f₃, f₄ de f(u) = ½m̄²u² − ¼b̄u⁴ + (C0/6)u⁶ en u."""
    f2 = m_bar ** 2 - 3.0 * b_bar * u ** 2 + 5.0 * C0 * u ** 4
    f3 = -6.0 * b_bar * u + 20.0 * C0 * u ** 3
    f4 = -6.0 * b_bar + 60.0 * C0 * u ** 2
    return float(f2), float(f3), float(f4)


def tilt_factor(e_bar: float = E_BAR, theta: float = 0.0) -> float:
    """ē_θ = ē·(cos θ − sin θ): la inclinación vista en el rayo θ (0 sobre la diagonal)."""
    return float(e_bar * (np.cos(theta) - np.sin(theta)))


def kappa_coefficients(m_bar: float = M_BAR, b_bar: float = B_BAR, e_bar: float = E_BAR,
                       C0: float = C0_DEFAULT, theta: float = 0.0) -> dict:
    """κ₁…κ₄ de T₀/(c̄δ₀³) = 1 + Σ κ_n·δ₀^{n/2}, en forma cerrada (ver la cabecera)."""
    u_plus = float(np.sqrt(kappa_plus(m_bar, b_bar, C0)))
    cb = c_bar(m_bar, b_bar, C0)
    f2, f3, f4 = _f_derivatives(u_plus, m_bar, b_bar, C0)
    e = tilt_factor(e_bar, theta)
    return {
        "kappa1": e * u_plus / (np.sqrt(2.0) * cb),
        "kappa2": e ** 2 * (1.0 / f2 - 1.0 / m_bar ** 2) / (4.0 * cb),
        "kappa3": -(e ** 3) * f3 / (12.0 * np.sqrt(2.0) * cb * f2 ** 3),
        "kappa4": e ** 4 * (f3 ** 2 / (8.0 * f2 ** 5) - f4 / (24.0 * f2 ** 4) - b_bar / (4.0 * m_bar ** 8)) / (4.0 * cb),
        "u_plus": u_plus, "c_bar": cb, "f2_plus": f2, "f3_plus": f3, "f4_plus": f4, "e_theta": e,
    }


def T0_series(delta0: float, order: int = SERIES_ORDER, m_bar: float = M_BAR, b_bar: float = B_BAR,
              e_bar: float = E_BAR, C0: float = C0_DEFAULT, theta: float = 0.0) -> float:
    """T₀ completa por la serie, truncada en δ₀^{order/2} (order = 0 da la ley 3.4; 1, la de kappa1_tilt)."""
    if not 0 <= order <= SERIES_ORDER:
        raise ValueError(f"order en 0…{SERIES_ORDER}")
    k = kappa_coefficients(m_bar, b_bar, e_bar, C0, theta)
    s = float(np.sqrt(delta0))
    corr = 1.0 + sum(k[f"kappa{n}"] * s ** n for n in range(1, order + 1))
    return T0_analytic(delta0, m_bar, b_bar, C0) * corr


def chi_residue_series(delta0: float, order: int = 2, m_bar: float = M_BAR, b_bar: float = B_BAR,
                       e_bar: float = E_BAR, C0: float = C0_DEFAULT, theta: float = 0.0) -> float:
    """Residuo χ del falso vacío de C4 en serie (sobre la frontera φ_E = 0 del rayo θ = 0, o en el rayo θ):

        χ_fv = (ē_θ²/(2ē·m̄²))·δ₀·[1 + (b̄ē_θ²/(2m̄⁶))·δ₀ + ((3b̄² − C0m̄²)·ē_θ⁴/(4m̄¹²))·δ₀² + O(δ₀³)]

    (inversión de f'(u) = m̄²u − b̄u³ + C0u⁵ = a; en θ = 0, ē_θ = ē y el prefactor es el de core.basal.chi_residue_c4).
    Los coeficientes crecen como 1/δ₀_max: la serie converge con razón ≈ δ₀/δ₀_max (0.54 en δ_H)."""
    if not 0 <= order <= 2:
        raise ValueError("order en 0…2")
    e = tilt_factor(e_bar, theta)
    c = (1.0, b_bar * e ** 2 / (2.0 * m_bar ** 6), (3.0 * b_bar ** 2 - C0 * m_bar ** 2) * e ** 4 / (4.0 * m_bar ** 12))
    lead = e * (np.cos(theta) - np.sin(theta)) * delta0 / (2.0 * m_bar ** 2)
    return float(lead * sum(c[n] * delta0 ** n for n in range(order + 1)))


def T0_exact(delta0: float, m_bar: float = M_BAR, b_bar: float = B_BAR, e_bar: float = E_BAR,
             C0: float = C0_DEFAULT, theta: float = 0.0) -> float | None:
    """T₀ completa del paisaje exacto del rayo (core.s_clock.radial_landscape); None sin falso vacío."""
    from .s_clock import radial_landscape
    return radial_landscape(delta0, theta, m_bar, b_bar, e_bar, C0)["T0_full"]


def tension_ledger(delta0: float, m_bar: float = M_BAR, b_bar: float = B_BAR, e_bar: float = E_BAR,
                   C0: float = C0_DEFAULT, theta: float = 0.0) -> dict:
    """Las tensiones del programa en un δ₀, con su definición operativa (todas son diferencias del Potencial Basal en C4;
    ninguna presupone energía clásica antes de Florencia).

    - canonica: c̄·δ₀³, la ley 3.4 (exacta para la parte neutra, η = 0).
    - completa: V_fv − V_tv con la inclinación; es la unidad del reloj S y la del Lema 10.3 (decisión A, 22-sep).
    - disponible_para_el_camino: V(ρ_esc) − V_tv, con ρ_esc el punto de escape a la altura del falso vacío: coincide con
      la completa por definición del punto de escape (se comprueba).
    - barrera: V_barrera − V_fv (lo que separa el falso vacío del descenso; no se descarga).
    - residuo χ del falso vacío: el de C4, (ē/2m̄²)·δ₀·[1 + (b̄ē²/2m̄⁶)·δ₀ + …], frente al de la Prop. 3.4 sin restringir.
    El trabajo de los acoplos que fluyen (W_J, W_conv, W_tilt) y la tensión residual al final de un descenso son
    propiedades de una corrida, no del paisaje: el reloj los da en su identidad S = f − f₀ + W/T₀.
    """
    from .s_clock import (
        delta0_metastability_max_analytic,
        radial_landscape,
    )
    ld = radial_landscape(delta0, theta, m_bar, b_bar, e_bar, C0)
    law = T0_analytic(delta0, m_bar, b_bar, C0)
    out = {"delta0": delta0, "theta": theta, "metastable": ld["metastable"],
           "delta0_max": delta0_metastability_max_analytic(m_bar, b_bar, e_bar, C0, theta),
           "canonica": law, "completa": ld["T0_full"],
           "serie": {n: T0_series(delta0, n, m_bar, b_bar, e_bar, C0, theta) for n in range(SERIES_ORDER + 1)},
           "barrera": ld["barrier_height"] if ld["metastable"] else 0.0,
           "chi_residuo_c4": chi_residue_c4(delta0, m_bar, e_bar), "chi_residuo_prop_3_4": chi_residue(delta0, m_bar, e_bar)}
    if ld["metastable"]:
        e_th = tilt_factor(e_bar, theta)

        def V(r):
            return (0.5 * m_bar ** 2 * delta0 ** 2 * r ** 2 - 0.25 * b_bar * delta0 * r ** 4
                    + (C0 / 6.0) * r ** 6 - e_bar * delta0 ** 3 * e_th / np.sqrt(2.0) * r)
        out["disponible_para_el_camino"] = float(V(ld["rho_esc"]) - ld["V_tv"]) if ld["rho_esc"] is not None else None
        out["chi_falso_vacio_medido"] = float(ld["rho_fv"] * (np.cos(theta) - np.sin(theta)) / np.sqrt(2.0))
        out["completa_sobre_canonica"] = ld["T0_full"] / law
        out["serie_sobre_canonica"] = {n: out["serie"][n] / law for n in out["serie"]}
        out["error_relativo_serie"] = {n: abs(out["serie"][n] - ld["T0_full"]) / ld["T0_full"] for n in out["serie"]}
    return out


def domain_scan(deltas, m_bar: float = M_BAR, b_bar: float = B_BAR, e_bar: float = E_BAR,
                C0: float = C0_DEFAULT, theta: float = 0.0) -> list[dict]:
    """La tabla de tension_ledger en una rejilla de δ₀ (los que superan δ₀_max salen sin falso vacío)."""
    return [tension_ledger(float(d), m_bar, b_bar, e_bar, C0, theta) for d in deltas]
