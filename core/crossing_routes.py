"""Las cuatro salidas del lema de no-cruce como brazos de una preinscripción (T-CONV-2 de H-CONV-1 y H-FLOR-1; PR-2 del
Plan de pruebas del 29-nov-2026).

El lema (core/dual_reflection.py, PR-1) dice que con la parte impar de V ≥ 0 del lado de Ep el estado final queda del
lado de Mp. Cada brazo rompe una de sus hipótesis, con las opciones que el reloj S ya tiene:
  a. parte orientada con signo que depende de S, η_eff = η₀·(1 − f/f_×) (tilt_cross_f), más ½μ²χ² (angular_A):
     rompe el signo fijo. Su letra queda marcada «pendiente de D-4»;
  b. cruce transitorio con la circulación J∇C, C = V (J_circ): rompe que el estado final sea el que cuenta;
  c. corriente no gradiente κ·Σ̇·ê_E (kappa_conv, κ = κ̂·ρ₊/T₀): rompe que la dinámica sea de gradiente;
  d. θ_imp(S) = (π/4)·min(1, S/S_diag) como definición: cruza en S ≃ 1 por construcción. Es un control, sin letra.

Este módulo da el detector de cruces, la lectura de Florencia (cambio de signo de ⟨γ_S⟩ = ρ²·cos 2θ = φ_M² − φ_E²),
las configuraciones de cada brazo, la extracción de una corrida y la regla de letras. Las corridas las lanza
scripts/run_crossing_routes.py, y solo tras congelar la preinscripción.

Estatuto: comprobación interna (E8).
"""

from __future__ import annotations

import math

import numpy as np

from mcmc_ontology import constants as C

THETA_DIAGONAL = math.pi / 4.0
ARMS_WITH_LETTER = ("a", "b", "c")
SCALE_KEY = {"a": "tilt_cross_f", "b": "J_circ", "c": "kappa_conv"}


def crossings(S, theta, level: float = THETA_DIAGONAL, tol: float = 1e-12) -> list:
    """Cruces de θ por `level` a lo largo de S, con interpolación lineal: [{"S", "direction": "up" | "down"}]. Un valor a
    menos de `tol` por debajo del nivel cuenta como alcanzado (un perfil que toca el nivel y se queda en él, como θ_imp,
    cruza donde lo toca y no una muestra después por el redondeo)."""
    S, th = np.asarray(S, dtype=float), np.asarray(theta, dtype=float) - level + tol
    out = []
    for i in range(len(th) - 1):
        a, b = th[i], th[i + 1]
        if a < 0.0 <= b or a >= 0.0 > b:
            x = S[i] if b == a else S[i] + (S[i + 1] - S[i]) * (-a) / (b - a)
            out.append({"S": float(x), "direction": "up" if a < 0.0 <= b else "down"})
    return out


def first_up_crossing(S, theta, level: float = THETA_DIAGONAL):
    """S del primer cruce hacia arriba de θ = π/4, o None."""
    for c in crossings(S, theta, level):
        if c["direction"] == "up":
            return c["S"]
    return None


def florencia_sign_changes(S, rho, theta) -> list:
    """S en que ⟨γ_S⟩ = ρ²·cos 2θ = φ_M² − φ_E² cambia de signo: el candidato a disparador de Florencia (H4 del Ap. J).
    En una trayectoria clásica con ρ > 0 coincide con los cruces de θ = π/4."""
    g = np.asarray(rho, dtype=float) ** 2 * np.cos(2.0 * np.asarray(theta, dtype=float))
    return [c["S"] for c in crossings(S, -g, 0.0)]


def theta_imposed(S, S_diag: float = 1.0):
    """θ_imp(S) = (π/4)·min(1, S/S_diag): la Prop. 3.5 declarada (brazo d, control)."""
    S = np.asarray(S, dtype=float)
    return THETA_DIAGONAL * np.minimum(1.0, S / S_diag)


def arm_clock_kwargs(arm: str, scale: float, angular_A: float | None = None) -> dict:
    """Entradas del reloj S de cada brazo con letra: una sola escala por brazo (y A fija en el brazo a)."""
    if arm == "a":
        if angular_A is None:
            raise ValueError("el brazo a lleva el término ½μ²χ²: hace falta A")
        return {"tilt_cross_f": float(scale), "angular_A": float(angular_A)}
    if arm == "b":
        return {"J_circ": float(scale), "circulation_C": "V"}
    if arm == "c":
        return {"kappa_conv": float(scale)}
    raise ValueError(f"brazo desconocido: {arm}")


def extract(out: dict) -> dict:
    """Lo que la regla necesita de una corrida del reloj S (salida de SClock.run())."""
    tr = out["trajectory"]
    S, th = tr["clock"], tr["theta"]
    cr = crossings(S, th)
    fl = out["checks"]["diagonal"]["flow"]
    desc = out["checks"]["descent"]
    flor = florencia_sign_changes(S, tr["rho"], th)
    return {"crossed": bool(fl["crossed"]), "S_first_up": first_up_crossing(S, th), "crossings": cr,
            "returns": any(c["direction"] == "down" for c in cr), "theta_final": fl["theta_final"], "theta_max": fl["theta_max"],
            "theta_max_drop": fl["theta_max_drop"], "identity_max_abs_diff": desc["S_equals_f_identity"]["max_abs_diff"],
            "monotonia_4_5": bool(desc["monotonia_4_5"]["pass"]), "T0_over_law": float(out["T0"] / out["T0_law_3_4"]),
            "theta_nuc": float(out["config"]["theta_nuc"]), "finished": bool(out["finished"]), "diverged": bool(out["diverged"]),
            "stop_reason": out["stop_reason"], "florencia_sign_changes_S": flor}


def cell_ok(r: dict, rules: dict) -> dict:
    """Las condiciones del criterio común para una corrida (sin la de la escala única, que es entre δ₀). La tolerancia de
    T₀ se aplica al campo que fija la preinscripción (rules["T0_field"]: frente al reloj por defecto o frente a la ley)."""
    lo, hi = rules["S_window"]
    return {"crosses_in_window": r["S_first_up"] is not None and lo <= r["S_first_up"] <= hi,
            "identity": r["identity_max_abs_diff"] <= rules["tol_identity"],
            "mp_exit": r["theta_nuc"] < THETA_DIAGONAL,
            "T0_within": abs(r[rules.get("T0_field", "T0_over_law")] - 1.0) <= rules["T0_rel_tol"]}


def gate_failures(rows: list, rules: dict) -> list:
    """Puertas numéricas: identidad de la Monotonía en su forma con trabajo, descenso terminado, sin divergencia."""
    return [(r["delta0"], r["scale"]) for r in rows
            if r["diverged"] or not r["finished"] or r["identity_max_abs_diff"] > rules["tol_identity"]]


def arm_letter(rows: list, rules: dict, grid: list) -> dict:
    """Letra de un brazo con letra sobre sus corridas (una por δ₀ y valor de la escala).

    A: algún valor de la escala, el mismo en los tres δ₀, cruza en la ventana con todas las condiciones.
    B: cruza, pero fuera de la ventana, o con un valor distinto por δ₀ (dos escalas), o sin alguna otra condición.
    C: ninguna corrida cruza θ = π/4.
    INDETERMINADO: alguna puerta numérica falla o falta alguna corrida."""
    expected = {(d, s) for d in grid for s in rules["scale_grid"]}
    have = {(r["delta0"], r["scale"]) for r in rows}
    if expected - have:
        return {"letter": "INDETERMINADO", "reason": f"faltan {len(expected - have)} corridas"}
    bad = gate_failures(rows, rules)
    if bad:
        return {"letter": "INDETERMINADO", "reason": f"puertas numéricas en {bad[:5]}"}
    if not any(r["crossed"] for r in rows):
        return {"letter": "C", "reason": "ninguna corrida cruza θ = π/4"}
    good = {}
    for r in rows:
        ok = cell_ok(r, rules)
        good.setdefault(r["scale"], set())
        if all(ok.values()):
            good[r["scale"]].add(r["delta0"])
    common = sorted(s for s, ds in good.items() if ds == set(grid))
    if common:
        return {"letter": "A", "reason": f"una sola escala cruza en la ventana en los tres δ₀: {common}", "common_scale": common}
    per_delta = {d: sorted(s for s, ds in good.items() if d in ds) for d in grid}
    if all(per_delta[d] for d in grid):
        return {"letter": "B", "reason": "la ventana se alcanza en cada δ₀, pero con valores distintos de la escala",
                "in_window_by_delta0": per_delta}
    return {"letter": "B", "reason": "cruza, pero fuera de la ventana o sin alguna condición del criterio común",
            "in_window_by_delta0": per_delta,
            "S_first_up_range": [min(r["S_first_up"] for r in rows if r["S_first_up"] is not None),
                                 max(r["S_first_up"] for r in rows if r["S_first_up"] is not None)]}


def best_letter(letters: list) -> str:
    """La mejor letra (A > B > INDETERMINADO > C)."""
    return min(letters, key=["A", "B", "INDETERMINADO", "C"].index)


def s_seal_v3d() -> float:
    """S_diag del perfil impuesto: el sello de V3D del canon."""
    return float(C.S_SEALS["V3D"])
