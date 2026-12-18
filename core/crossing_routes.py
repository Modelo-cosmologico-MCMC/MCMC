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

REVISIÓN FINAL DEL 17-DIC (docs/decisiones_autor_2026-12-17.md, §1). Las dos puertas siguen siendo vinculantes, con la
tolerancia 1e-3 en S. Se añaden cuatro cosas:
  - todas las configuraciones se repiten con h/2, también las que no cruzan;
  - estabilidad de la clasificación respecto de la ventana, por los dos extremos: si h y h/2 cambian de clase, h/4 decide,
    y el valor recuperado debe quedar separado del borde según el error estimado;
  - protección frente a cruces entre muestras: el reloj registra cada cinco pasos;
  - validez propia de cada corrida refinada.
Las apariciones y desapariciones de cruces se registran aparte. La letra sigue siendo la del 3-dic. Los siete niveles de
resultado se publican sin letra (result_levels).

REVISIÓN DEL 18-DIC (docs/decisiones_autor_2026-12-18.md, §1: hallazgo del revisor sobre el borrador f068611b…). El
control de cruces entre muestras cuenta también el tramo inmediatamente anterior al primer cruce detectado. En h/4, la
última resolución, el riesgo de ese tramo bloquea solo si un borde de la ventana cae en su rango de S. Sin letra, cada
celda publica la sensibilidad «mismo lado, cerca del borde» (same_side_near_edge). La letra sigue siendo la del 3-dic.

Estatuto: comprobación interna (E8).
"""

from __future__ import annotations

import math

import numpy as np

from mcmc_ontology import constants as C

THETA_DIAGONAL = math.pi / 4.0
ARMS_WITH_LETTER = ("a", "b", "c")
SCALE_KEY = {"a": "tilt_cross_f", "b": "J_circ", "c": "kappa_conv"}
REFINE_BAND = 0.10          # borrador 0b1a79b2… (16-dic): se refinaban las celdas con el primer cruce en [0.85, 1.15]
REFINE_TOL_S = 1e-3         # puerta: |S(paso) − S(paso/2)| del primer cruce hacia arriba
STEP_REFINE_FACTOR = 0.5
QUARTER_STEP_FACTOR = 0.25  # revisión del 17-dic: tercera resolución, solo cuando hace falta
EDGE_SEPARATION_K = 2.0     # revisión del 17-dic: el S recuperado debe distar del borde ≥ K·|S(h/2) − S(h/4)|
WINDOW_CLASSES = ("ninguno", "antes", "dentro", "despues")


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


# ------------------------------------------------- revisión del 17-dic (docs/decisiones_autor_2026-12-17.md, §1)
def window_class(S_first_up, window) -> str:
    """Pertenencia del primer cruce a la ventana: «ninguno», «antes», «dentro» o «despues» (los dos extremos cuentan)."""
    if S_first_up is None:
        return "ninguno"
    lo, hi = window
    return "antes" if S_first_up < lo else "despues" if S_first_up > hi else "dentro"


def subsample_crossing_risk(S, theta, level: float = THETA_DIAGONAL) -> dict:
    """¿Puede θ haber tocado `level` entre dos muestras registradas sin que el detector lo vea? El reloj registra la
    trayectoria cada cinco pasos; un tramo con las dos muestras por debajo del nivel es de riesgo si max(θ_i, θ_{i+1}) +
    ½·v_loc ≥ nivel, con v_loc el mayor |Δθ| del tramo y de sus dos vecinos (cota heurística declarada de la subida
    posible entre muestras). No cuenta el tramo del primer cruce detectado: no tiene sus dos muestras por debajo.

    Revisión del 18-dic (hallazgo del revisor sobre el borrador f068611b…): cuenta también el tramo inmediatamente
    anterior al del primer cruce, que hasta el 17-dic se excluía como «su aproximación». Una excursión oculta en él
    adelantaría el primer cruce hasta el comienzo del tramo. Se publica además por separado (pre_crossing: si la cota lo
    marca, el rango de S en que caería ese cruce anterior y el margen), porque la regla de resolución lo trata aparte en
    su última resolución (resolution_stability). Devuelve si hay riesgo hasta el primer cruce, incluido ese tramo (o en
    todo el recorrido si no hay cruce), el riesgo de los tramos anteriores a él por separado y el menor margen."""
    S, th = np.asarray(S, dtype=float), np.asarray(theta, dtype=float)
    if len(th) < 3:
        return {"risk": False, "n_intervals": 0, "first_interval_S": None, "margin": None,
                "risk_before_pre_crossing": False, "pre_crossing": None}
    d = np.abs(np.diff(th))
    pad = np.concatenate([[d[0]], d, [d[-1]]])
    vloc = np.maximum(np.maximum(pad[:-2], pad[1:-1]), pad[2:])
    top = np.maximum(th[:-1], th[1:]) + 0.5 * vloc
    below = (th[:-1] < level) & (th[1:] < level)
    k = next((i for i in range(len(th) - 1) if th[i] < level <= th[i + 1]), None)    # tramo del primer cruce hacia arriba
    n = np.arange(len(below))
    scope = np.ones(len(below), dtype=bool) if k is None else n < k                  # 18-dic: incluye el tramo k − 1
    earlier = np.ones(len(below), dtype=bool) if k is None else n < max(k - 1, 0)    # los anteriores a él (regla del 17-dic)
    risky = below & scope & (top >= level)
    idx = np.flatnonzero(risky)
    margin = float(np.min(level - top[below & scope])) if np.any(below & scope) else None
    pre = None
    if k is not None and k >= 1:
        j = k - 1
        s_cross = float(S[k] + (S[k + 1] - S[k]) * (level - th[k]) / (th[k + 1] - th[k]))
        pre = {"risk": bool(risky[j]), "S_range": [float(S[j]), s_cross],
               "margin": float(level - top[j]) if below[j] else None}
    return {"risk": bool(idx.size), "n_intervals": int(idx.size), "first_interval_S": float(S[idx[0]]) if idx.size else None,
            "margin": margin, "risk_before_pre_crossing": bool(np.any(below & earlier & (top >= level))), "pre_crossing": pre}


def run_validity(r: dict, rules: dict) -> dict:
    """Las comprobaciones propias de una corrida, también de las refinadas (acta del 17-dic, §1.4): finalización,
    ausencia de divergencia, balance de trabajo (identidad de la Monotonía), valores finitos, acuerdo de los dos detectores
    y permanencia en el dominio físico C4 (θ en [0, π/2])."""
    checks = {"finished": bool(r["finished"]), "not_diverged": not bool(r["diverged"]),
              "work_balance": r["identity_max_abs_diff"] <= rules["tol_identity"], "finite": bool(r.get("finite", True)),
              "detectors_agree": bool(r.get("detectors_agree", True)), "physical_domain": bool(r.get("in_domain", True))}
    return {"ok": all(checks.values()), "failed": [k for k, v in checks.items() if not v]}


def _step_summary(r: dict, rules: dict) -> dict:
    return {"S_first_up": r["S_first_up"], "class": window_class(r["S_first_up"], rules["S_window"]),
            "crossed": bool(r["crossed"]), "n_crossings": len(r.get("crossings", [])), "theta_max": r.get("theta_max"),
            "subsample": r.get("subsample", {"risk": False}), "validity": run_validity(r, rules)}


def edge_separation(S_val: float, window) -> float:
    """Distancia del primer cruce al borde más cercano de la ventana."""
    return min(abs(S_val - window[0]), abs(S_val - window[1]))


def same_side_near_edge(S1, S2, window) -> bool:
    """Sensibilidad sin letra (revisión del 18-dic): h y h/2 cumplen la tolerancia y tienen la misma clase, pero S(h/2)
    dista del borde más cercano menos de EDGE_SEPARATION_K·|S(h) − S(h/2)|. Es la limitación que señala la revisión de
    ChatGPT del 18-dic, que recomienda estudiarla como sensibilidad adicional conservando el protocolo: no pide h/4, no es
    puerta y no cambia ninguna letra; se publica por celda."""
    if S1 is None or S2 is None or abs(S1 - S2) > REFINE_TOL_S or window_class(S1, window) != window_class(S2, window):
        return False
    sep = edge_separation(S2, window)
    return bool(sep < EDGE_SEPARATION_K * abs(S1 - S2) or sep == 0.0)


def needs_quarter_step(r_h: dict, r_h2: dict, rules: dict) -> bool:
    """¿Hace falta h/4? Sí si el primer cruce no se mueve más de la tolerancia pero cambia de clase respecto de la ventana
    (por cualquiera de los dos extremos), o si la corrida con h/2 tiene un tramo de riesgo de cruce entre muestras hasta
    su primer cruce (o en todo el recorrido si no cruza). Desde la revisión del 18-dic, ese riesgo incluye el tramo
    inmediatamente anterior al primer cruce de h/2 (subsample_crossing_risk)."""
    S1, S2 = r_h["S_first_up"], r_h2["S_first_up"]
    w = rules["S_window"]
    if S1 is not None and S2 is not None and abs(S1 - S2) <= REFINE_TOL_S and window_class(S1, w) != window_class(S2, w):
        return True
    return bool(r_h2.get("subsample", {"risk": False})["risk"]) and (S1 is None) == (S2 is None)


def resolution_stability(runs: dict, rules: dict) -> dict:
    """Puerta de resolución de la revisión del 17-dic. `runs` lleva las corridas extraídas con h (clave 1.0), h/2 (0.5)
    y, si hizo falta, h/4 (0.25). Mantiene la puerta del 16-dic (|S(h) − S(h/2)| ≤ REFINE_TOL_S, sin que el cruce
    aparezca ni desaparezca) y añade:
      - estabilidad de clasificación: si h y h/2 cumplen la tolerancia pero cambian de clase respecto de la ventana, h/4
        debe tener la clase de h/2, cumplir la tolerancia con ella y quedar a ≥ EDGE_SEPARATION_K·|S(h/2) − S(h/4)| del
        borde más cercano; entonces se adopta h/4. Si no, INDETERMINADO;
      - falsos negativos: si h/2 tiene riesgo de cruce entre muestras, h/4 no puede mostrar un cruce nuevo ni seguir con
        riesgo;
      - validez de cada corrida refinada (run_validity).
    Revisión del 18-dic (hallazgo del revisor sobre el borrador f068611b…): el riesgo de h/2 incluye el tramo
    inmediatamente anterior a su primer cruce (needs_quarter_step). Cuando corre h/4 con cruce: si adelanta el primer
    cruce más que la tolerancia, el fallo se etiqueta «cruce_anterior_en_h4» (había un cruce entre muestras; antes caía en
    «clasificacion_ambigua», y sigue siendo INDETERMINADO); los tramos de h/4 anteriores al de su aproximación no pueden
    tener riesgo, como el 17-dic; y el tramo anterior a su primer cruce, que la regla ya no refina, lleva a INDETERMINADO
    solo si su cota lo marca y un borde de la ventana cae entre su comienzo y el cruce detectado («cruce_previo_posible_
    en_el_borde»); si no, se publica como riesgo residual. Exigirlo sin condición haría INDETERMINADO, por construcción,
    a la mitad de las celdas que llegan a h/4 por ese tramo: con pendiente constante, la cota alcanza el nivel cuando la
    última muestra queda a menos de medio paso de él. Sin letra, cada celda publica la sensibilidad «mismo lado, cerca
    del borde» (same_side_near_edge), que no es puerta.
    Devuelve ok, el resultado («estable_h2», «estable_h4», «recuperada_h4», «sin_cruce_estable», «sin_cruce_confirmado_
    h4» o la causa del fallo), el paso adoptado, las apariciones y desapariciones de cruces y el resumen por paso."""
    tol, w = REFINE_TOL_S, rules["S_window"]
    r1, r2, r4 = runs[1.0], runs[STEP_REFINE_FACTOR], runs.get(QUARTER_STEP_FACTOR)
    S1, S2 = r1["S_first_up"], r2["S_first_up"]
    by_step = {str(f): _step_summary(r, rules) for f, r in sorted(runs.items(), reverse=True)}
    events = []
    if (S1 is None) != (S2 is None):
        events.append({"from": "h", "to": "h/2", "event": "aparece" if S1 is None else "desaparece"})
    if r4 is not None and (S2 is None) != (r4["S_first_up"] is None):
        events.append({"from": "h/2", "to": "h/4", "event": "aparece" if S2 is None else "desaparece"})
    out = {"by_step": by_step, "appearance": events, "quarter_step_run": r4 is not None, "adopted": "h",
           "sensitivity_same_side_near_edge": same_side_near_edge(S1, S2, w)}          # sin letra (18-dic)

    def fail(outcome, reason):
        return {**out, "ok": False, "outcome": outcome, "reason": reason}

    bad = [f for f, r in runs.items() if f != 1.0 and not run_validity(r, rules)["ok"]]
    if bad:
        return fail("corrida_refinada_invalida", f"falla la validez con el paso × {sorted(bad, reverse=True)}")
    if (S1 is None) != (S2 is None):
        return fail("cruce_aparece_o_desaparece", "el primer cruce aparece o desaparece al dividir el paso por dos")
    need4 = needs_quarter_step(r1, r2, rules)
    if S1 is not None:
        d12 = abs(S1 - S2)
        out["diff_h_h2"] = float(d12)
        if d12 > tol:
            return fail("deriva_del_primer_cruce", f"|S(h) − S(h/2)| = {d12:.3g} > {tol}")
        if not need4:
            return {**out, "ok": True, "outcome": "estable_h2"}
        if r4 is None:
            return fail("falta_h4", "hace falta la corrida con h/4")
        S4 = r4["S_first_up"]
        if S4 is None:
            return fail("cruce_desaparece_en_h4", "el primer cruce desaparece con h/4")
        err = abs(S2 - S4)
        sep = edge_separation(S4, w)
        out.update({"err_est": float(err), "edge_separation": float(sep)})
        if S4 < S2 - tol:
            return fail("cruce_anterior_en_h4", f"h/4 adelanta el primer cruce {S2 - S4:.3g} (> {tol}): había un cruce entre "
                                                "muestras que h y h/2 no veían")
        if window_class(S4, w) != window_class(S2, w) or err > tol:
            return fail("clasificacion_ambigua", "h/2 y h/4 no coinciden en la clase o en la tolerancia")
        sub4 = r4.get("subsample", {"risk": False})
        if sub4.get("risk_before_pre_crossing", sub4["risk"]):       # sin desglose, todo el riesgo cuenta
            return fail("cercania_no_resuelta", "h/4 sigue con riesgo de un cruce anterior entre muestras")
        pc4 = sub4.get("pre_crossing")
        if pc4 and pc4["risk"]:
            out["residual_pre_crossing_h4"] = pc4
            if any(pc4["S_range"][0] <= e <= pc4["S_range"][1] for e in w):
                return fail("cruce_previo_posible_en_el_borde", "la cota marca el tramo anterior al primer cruce de h/4 y un "
                                                                "borde de la ventana cae en su rango de S")
        if window_class(S1, w) != window_class(S2, w):
            if sep < EDGE_SEPARATION_K * err or sep == 0.0:
                return fail("demasiado_cerca_del_borde", f"S(h/4) a {sep:.3g} del borde con error estimado {err:.3g}")
            return {**out, "ok": True, "outcome": "recuperada_h4", "adopted": "h/4"}
        return {**out, "ok": True, "outcome": "estable_h4"}
    if not need4:
        return {**out, "ok": True, "outcome": "sin_cruce_estable"}
    if r4 is None:
        return fail("falta_h4", "hace falta la corrida con h/4")
    if r4["S_first_up"] is not None:
        return fail("cruce_aparece_en_h4", "aparece un cruce con h/4 que h y h/2 no veían")
    if r4.get("subsample", {"risk": False})["risk"]:
        return fail("cercania_no_resuelta", "h/4 sigue con riesgo de cruce entre muestras")
    return {**out, "ok": True, "outcome": "sin_cruce_confirmado_h4"}


def run_cell(run_fn, rules: dict) -> dict:
    """Una configuración (δ₀, escala) con la puerta de resolución del 17-dic. run_fn(factor) devuelve la corrida extraída
    con el paso × factor: h (1) y h/2 siempre (también las que no cruzan) y h/4 solo si needs_quarter_step lo pide. La
    fila es la corrida adoptada (h, o h/4 si se recuperó la clase), con la puerta del 16-dic, la del 17-dic, el S del
    primer cruce en cada paso y los siete niveles de resultado."""
    runs = {1.0: run_fn(1.0), STEP_REFINE_FACTOR: run_fn(STEP_REFINE_FACTOR)}
    if needs_quarter_step(runs[1.0], runs[STEP_REFINE_FACTOR], rules):
        runs[QUARTER_STEP_FACTOR] = run_fn(QUARTER_STEP_FACTOR)
    res = resolution_stability(runs, rules)
    row = dict(runs[QUARTER_STEP_FACTOR] if res["adopted"] == "h/4" else runs[1.0])
    row["S_first_up_by_step"] = {k: v["S_first_up"] for k, v in res["by_step"].items()}
    row["refinement"] = refinement_check(runs[1.0]["S_first_up"], runs[STEP_REFINE_FACTOR]["S_first_up"])
    row["resolution"] = res
    row["levels"] = result_levels(row, rules)
    return row


RESULT_LEVELS = ("1_existencia_de_cruce", "2_cruce_en_la_ventana", "3_conversion_persistente", "4_conversion_monotona",
                 "5_irreversibilidad", "6_disparador_fisico_de_florencia", "7_emergencia_del_regimen_temporal")
NOT_EVALUABLE = {
    "5_irreversibilidad": "no evaluable en el reloj clásico: es determinista y no registra historias (H-BRIDGE-001C)",
    "6_disparador_fisico_de_florencia": "no evaluable: el reloj da solo la condición geométrica (el cambio de signo de "
                                        "⟨γ_S⟩ coincide con el cruce), no el cambio de signatura (H-BRIDGE-001H)",
    "7_emergencia_del_regimen_temporal": "no evaluable en T-CONV-2 (H-BRIDGE-001I)"}


def result_levels(r: dict, rules: dict) -> dict:
    """Los siete resultados que el autor distingue (acta del 17-dic, §1.6), sin letra. Cada uno se evalúa aparte. Que uno
    se cumpla no implica los siguientes. Los tres últimos no son medibles en este instrumento y se declaran así."""
    S = r["S_first_up"]
    crossed = S is not None
    per, ang = r.get("persistence", {}), r.get("angular", {})
    out = {"1_existencia_de_cruce": crossed,
           "2_cruce_en_la_ventana": window_class(S, rules["S_window"]) == "dentro",
           "3_conversion_persistente": bool(crossed and per.get("ends_on_Ep_side") and per.get("n_returns", 1) == 0),
           "4_conversion_monotona": bool(crossed and ang.get("theta_monotone")),
           **dict.fromkeys(NOT_EVALUABLE)}
    out["condicion_geometrica_de_florencia"] = bool(crossed and r.get("florencia", {}).get("coincide", 0) > 0)
    return out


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
    keys = ("clock", "theta", "rho", "chi", "V", "f", "S")
    finite = all(bool(np.all(np.isfinite(np.asarray(tr[k], dtype=float)))) for k in keys if k in tr)
    tha = np.asarray(th, dtype=float)
    in_domain = bool(finite and np.min(tha) >= -1e-12 and np.max(tha) <= math.pi / 2 + 1e-12
                     and np.min(np.asarray(tr["rho"], dtype=float)) >= 0.0)
    return {"finite": finite, "in_domain": in_domain, "subsample": subsample_crossing_risk(S, th),
            "crossed": bool(fl["crossed"]), "S_first_up": first_up_crossing(S, th), "crossings": cr,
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
    la revisión del 16-dic, acuerdo de los dos detectores y estabilidad del primer cruce al refinar el paso. Desde la del
    17-dic, además: valores finitos y dominio físico, y la puerta de resolución (resolution_stability), que incluye la
    validez de las corridas refinadas. Los campos que faltan en las filas anteriores a cada revisión no cuentan."""
    return [(r["delta0"], r["scale"]) for r in rows
            if r["diverged"] or not r["finished"] or r["identity_max_abs_diff"] > rules["tol_identity"]
            or not r.get("detectors_agree", True) or not r.get("refinement", {"ok": True})["ok"]
            or not r.get("finite", True) or not r.get("in_domain", True) or not r.get("resolution", {"ok": True})["ok"]]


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
