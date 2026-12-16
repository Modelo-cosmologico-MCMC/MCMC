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

REVISIÓN DEL 16-DIC (PR-C de H-GLOBAL-001, docs/decisiones_autor_2026-12-16.md, §4 de la primera respuesta). Sin tocar la
regla de letras ni las mallas, cada corrida publica sin letra seis diagnósticos: todos los cruces y un detector
independiente (el signo de χ = (φ_M − φ_E)/√2, que se anula en θ = π/4 cuando ρ > 0); la monotonía angular dθ/dS y la
del propio reloj; la persistencia del lado de Ep; las cuatro tensiones que una corrida puede medir (completa frente al
reloj por defecto, cúbica frente a c̄δ₀³, trabajo de los acoplos y residual); y la clasificación de Florencia (si el
cambio de signo de ⟨γ_S⟩ coincide con el cruce). Se añaden dos puertas numéricas, que solo pueden llevar a
INDETERMINADO: el desacuerdo de los dos detectores en el primer cruce hacia arriba y el refinamiento del paso (las celdas
con el primer cruce cerca de la ventana se repiten con la mitad del paso).

Estatuto: comprobación interna (E8).
"""

from __future__ import annotations

import math

import numpy as np

from mcmc_ontology import constants as C

THETA_DIAGONAL = math.pi / 4.0
ARMS_WITH_LETTER = ("a", "b", "c")
SCALE_KEY = {"a": "tilt_cross_f", "b": "J_circ", "c": "kappa_conv"}
REFINE_BAND = 0.10          # se refinan las celdas con el primer cruce en [0.95 − 0.10, 1.05 + 0.10]
REFINE_TOL_S = 1e-3         # puerta: |S(paso) − S(paso/2)| del primer cruce hacia arriba
STEP_REFINE_FACTOR = 0.5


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


def chi_crossings(S, chi) -> list:
    """Detector independiente del cruce: con ρ > 0, θ = π/4 ⟺ χ = (φ_M − φ_E)/√2 = 0, y θ sube por π/4 ⟺ χ pasa de
    positivo a no positivo. Interpola en χ, no en θ: las dos lecturas difieren solo por el error de interpolación."""
    return crossings(S, -np.asarray(chi, dtype=float), 0.0, tol=0.0)


def detectors_agree(S, theta, chi) -> dict:
    """Puerta numérica: el primer cruce hacia arriba según θ y según χ debe existir en los dos o en ninguno, y diferir como
    mucho en el paso local de S (la resolución de la trayectoria muestreada)."""
    S = np.asarray(S, dtype=float)
    a = first_up_crossing(S, theta)
    b = next((c["S"] for c in chi_crossings(S, chi) if c["direction"] == "up"), None)
    if a is None or b is None:
        return {"agree": a is None and b is None, "S_theta": a, "S_chi": b, "diff": None, "tol": None}
    i = int(np.clip(np.searchsorted(S, a), 1, len(S) - 1))
    tol = float(abs(S[i] - S[i - 1])) + 1e-12
    return {"agree": abs(a - b) <= tol, "S_theta": a, "S_chi": b, "diff": float(abs(a - b)), "tol": tol}


def angular_monotonicity(S, theta, tol: float = 1e-12) -> dict:
    """¿Sube θ con S? Tramos en que θ baja mientras el reloj avanza, bajada total, retroceso tras el máximo y si el propio
    reloj es monótono (sin ello, «el S del cruce» no está bien definido)."""
    S, th = np.asarray(S, dtype=float), np.asarray(theta, dtype=float)
    dS, dth = np.diff(S), np.diff(th)
    down = dth < -tol
    runs, start = [], None
    for i, d in enumerate(down):
        if d and start is None:
            start = i
        if (not d or i == len(down) - 1) and start is not None:
            end = i + 1 if d else i
            runs.append([float(S[start]), float(S[end])])
            start = None
    k = int(np.argmax(th))
    return {"clock_monotone": bool(np.all(dS >= -tol)), "min_dS": float(np.min(dS)) if len(dS) else 0.0,
            "theta_monotone": not bool(np.any(down)), "n_decreasing_runs": len(runs), "decreasing_runs_S": runs[:10],
            "total_decrease": float(-np.sum(dth[down])), "theta_max": float(th[k]), "S_at_theta_max": float(S[k]),
            "drop_after_max": float(th[k] - th[-1])}


def persistence(S, theta, level: float = THETA_DIAGONAL) -> dict:
    """Cuánto S pasa la trayectoria del lado de Ep (θ ≥ π/4): la longitud en S por encima (con interpolación lineal en los
    tramos que cruzan), su fracción del recorrido posterior al primer cruce, el número de regresos y el lado final."""
    S, x = np.asarray(S, dtype=float), np.asarray(theta, dtype=float) - level
    above = 0.0
    for i in range(len(S) - 1):
        a, b, h = x[i], x[i + 1], S[i + 1] - S[i]
        if a >= 0.0 and b >= 0.0:
            above += h
        elif a >= 0.0 > b or a < 0.0 <= b:
            above += h * (max(a, b) / (abs(a) + abs(b)))
    cr = crossings(S, theta, level)
    first = next((c["S"] for c in cr if c["direction"] == "up"), None)
    after = (float(S[-1]) - first) if first is not None else 0.0
    return {"S_length_above": float(above), "fraction_after_first_crossing": (float(above / after) if after > 0 else None),
            "n_returns": sum(c["direction"] == "down" for c in cr), "ends_on_Ep_side": bool(x[-1] >= 0.0)}


def tension_measures(out: dict) -> dict:
    """Las tensiones que una corrida puede medir (definiciones de la §4 de PR-B): completa (T₀ del reloj; frente al reloj
    por defecto la normaliza el análisis), cúbica (T₀/c̄δ₀³), trabajo de los acoplos (W_J + W_conv + W_tilt)/T₀ al final
    y residual 1 − f al final del descenso."""
    tr, T0 = out["trajectory"], float(out["T0"])
    wj, wc, wt = (float(tr[k][-1]) / T0 for k in ("W_J", "W_conv", "W_tilt"))
    return {"T0_over_law": T0 / float(out["T0_law_3_4"]), "W_J_over_T0": wj, "W_conv_over_T0": wc, "W_tilt_over_T0": wt,
            "work_over_T0": wj + wc + wt, "residual_over_T0": 1.0 - float(tr["f"][-1])}


def florencia_classification(S, rho, theta, tol_rho: float = 1e-12) -> dict:
    """¿Es el cruce de θ = π/4 necesario y suficiente para el cambio de signo de ⟨γ_S⟩ = ρ²·cos 2θ? En C4 (θ ∈ [0, π/2])
    con ρ > 0 lo es: cos 2θ = 0 ⟺ θ = π/4. Cada cambio de signo de γ se clasifica como «coincide» (con un cruce de θ a
    menos del paso local) o «sin cruce de θ»; cada cruce de θ sin cambio de γ, como «cruce sin cambio de γ». Fuera de esas
    condiciones (ρ que pasa por 0, θ fuera de [0, π/2]) la clasificación lo señala."""
    S = np.asarray(S, dtype=float)
    th = np.asarray(theta, dtype=float)
    g = florencia_sign_changes(S, rho, th)
    t = [c["S"] for c in crossings(S, th)]

    def near(x, ys):
        if not ys:
            return False
        i = int(np.clip(np.searchsorted(S, x), 1, len(S) - 1))
        return min(abs(x - y) for y in ys) <= abs(S[i] - S[i - 1]) + 1e-12

    return {"gamma_sign_changes": len(g), "theta_crossings": len(t), "coincide": sum(near(x, t) for x in g),
            "gamma_without_theta": sum(not near(x, t) for x in g), "theta_without_gamma": sum(not near(x, g) for x in t),
            "rho_min": float(np.min(rho)), "rho_positive": bool(np.min(rho) > tol_rho),
            "theta_in_C4": bool(np.min(th) >= -1e-12 and np.max(th) <= math.pi / 2 + 1e-12)}


def needs_refinement(S_first_up, rules: dict) -> bool:
    """Celdas que se repiten con la mitad del paso: las que tienen el primer cruce hacia arriba cerca de la ventana."""
    if S_first_up is None:
        return False
    lo, hi = rules["S_window"]
    return lo - REFINE_BAND <= S_first_up <= hi + REFINE_BAND


def refinement_check(S_coarse, S_fine) -> dict:
    """Puerta numérica: el primer cruce no debe moverse más de REFINE_TOL_S al dividir el paso por dos, ni desaparecer."""
    if S_coarse is None and S_fine is None:
        return {"ok": True, "diff": None}
    if S_coarse is None or S_fine is None:
        return {"ok": False, "diff": None}
    d = abs(S_coarse - S_fine)
    return {"ok": d <= REFINE_TOL_S, "diff": float(d)}


def extract(out: dict) -> dict:
    """Lo que la regla necesita de una corrida del reloj S (salida de SClock.run()), más los diagnósticos sin letra de la
    revisión del 16-dic."""
    tr = out["trajectory"]
    S, th = tr["clock"], tr["theta"]
    cr = crossings(S, th)
    fl = out["checks"]["diagonal"]["flow"]
    desc = out["checks"]["descent"]
    flor = florencia_sign_changes(S, tr["rho"], th)
    det = detectors_agree(S, th, tr["chi"])
    return {"crossed": bool(fl["crossed"]), "S_first_up": first_up_crossing(S, th), "crossings": cr,
            "returns": any(c["direction"] == "down" for c in cr), "theta_final": fl["theta_final"], "theta_max": fl["theta_max"],
            "theta_max_drop": fl["theta_max_drop"], "identity_max_abs_diff": desc["S_equals_f_identity"]["max_abs_diff"],
            "monotonia_4_5": bool(desc["monotonia_4_5"]["pass"]), "T0_over_law": float(out["T0"] / out["T0_law_3_4"]),
            "theta_nuc": float(out["config"]["theta_nuc"]), "finished": bool(out["finished"]), "diverged": bool(out["diverged"]),
            "stop_reason": out["stop_reason"], "florencia_sign_changes_S": flor,
            "detectors_agree": bool(det["agree"]), "detector": det, "crossings_chi": chi_crossings(S, tr["chi"]),
            "angular": angular_monotonicity(S, th), "persistence": persistence(S, th), "tension": tension_measures(out),
            "florencia": florencia_classification(S, tr["rho"], th)}


def cell_ok(r: dict, rules: dict) -> dict:
    """Las condiciones del criterio común para una corrida (sin la de la escala única, que es entre δ₀). La tolerancia de
    T₀ se aplica al campo que fija la preinscripción (rules["T0_field"]: frente al reloj por defecto o frente a la ley)."""
    lo, hi = rules["S_window"]
    return {"crosses_in_window": r["S_first_up"] is not None and lo <= r["S_first_up"] <= hi,
            "identity": r["identity_max_abs_diff"] <= rules["tol_identity"],
            "mp_exit": r["theta_nuc"] < THETA_DIAGONAL,
            "T0_within": abs(r[rules.get("T0_field", "T0_over_law")] - 1.0) <= rules["T0_rel_tol"]}


def gate_failures(rows: list, rules: dict) -> list:
    """Puertas numéricas: identidad de la Monotonía en su forma con trabajo, descenso terminado, sin divergencia y, desde
    la revisión del 16-dic, acuerdo de los dos detectores y estabilidad del primer cruce al refinar el paso. Las dos
    últimas faltan en las filas anteriores a la revisión y entonces no cuentan."""
    return [(r["delta0"], r["scale"]) for r in rows
            if r["diverged"] or not r["finished"] or r["identity_max_abs_diff"] > rules["tol_identity"]
            or not r.get("detectors_agree", True) or not r.get("refinement", {"ok": True})["ok"]]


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
