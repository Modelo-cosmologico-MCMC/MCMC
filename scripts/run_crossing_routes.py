#!/usr/bin/env python
"""Las cuatro salidas del lema de no-cruce (T-CONV-2 de H-CONV-1 y H-FLOR-1; PR-2 del Plan de pruebas del 29-nov-2026):
¿cruza alguna ruta la diagonal θ = π/4 en S = 1 ± 0.05 con una sola escala, en los tres δ₀?

    python scripts/run_crossing_routes.py draft     # BORRADOR de la preinscripción: no congela y no corre ningún brazo
    python scripts/run_crossing_routes.py prereg    # congela; exige la aprobación del autor citando el sha256 del borrador
    python scripts/run_crossing_routes.py run       # corre los brazos congelados; falla cerrado sin preinscripción
    python scripts/run_crossing_routes.py analyze   # letra por brazo; falla cerrado sin preinscripción

Brazos (core/crossing_routes.py): a, parte orientada con signo que depende de S más ½μ²χ² (letra marcada «pendiente de
D-4»); b, cruce transitorio con J∇C; c, corriente no gradiente κ·Σ̇·ê_E; d, θ_imp como definición (control, sin letra).
Criterio común del plan, letras por brazo y lectura sin letra para Florencia (S del cambio de signo de ρ²·cos 2θ).

ESTADO. Borrador para la revisión del autor. Versión del 3-dic (docs/instruccion_autor_2026-12-03.md): angular_A = 1 fija;
el criterio de T₀ compara cada corrida con el reloj por defecto en su δ₀, y la desviación respecto de la ley canónica
c̄δ₀³ se publica aparte. Revisión del 16-dic (PR-C de H-GLOBAL-001, docs/decisiones_autor_2026-12-16.md): seis
diagnósticos sin letra por corrida, dos puertas numéricas nuevas (detector independiente y refinamiento del paso) y los
oráculos previos a congelar, medidos solo en el reloj por defecto y en perfiles sintéticos. Revisión final del 17-dic
(docs/decisiones_autor_2026-12-17.md): h/2 en todas las configuraciones, estabilidad de clase con h/4, cruces entre
muestras, validez de las corridas refinadas y siete niveles sin letra. Revisión del 18-dic (docs/decisiones_autor_2026-
12-18.md): el control de cruces entre muestras cuenta el tramo anterior al primer cruce (hallazgo del revisor). Las
letras, las mallas y la ventana no cambian. La D-4 sigue abierta. `prereg` falla cerrado sin la aprobación del autor
citando el sha256 del borrador. Ningún brazo se ha corrido.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import crossing_routes as X  # noqa: E402
from core.s_clock import DECLARED_FORMS, ClockConfig, SClock  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUTDIR = ROOT / "results" / "2026-12-02_crossing_routes"
DRAFT = OUTDIR / "preregistration_draft.json"
DRAFT_MD = OUTDIR / "preregistration_draft.md"
PREREG = OUTDIR / "preregistration.json"
RUNS = OUTDIR / "runs"
APPROVAL = ROOT / "docs" / "aprobacion_autor_t_conv_2.md"
INSTRUCTION = ROOT / "docs" / "instruccion_autor_2026-12-03.md"
ACTA_REVISION = ROOT / "docs" / "decisiones_autor_2026-12-16.md"
PREVIOUS_DRAFT_SHA256 = "540f624a35e8b55c3242869cdf19adcf45e8017c33333c116376dfb0e8a11a83"   # versión del 3-dic (main e11730c)
ACTA_FINAL = ROOT / "docs" / "decisiones_autor_2026-12-17.md"
DRAFT_2026_12_16_SHA256 = "0b1a79b278b5fdef5c6e7d34c90130f9dade9d2c24d21e27ce4ecc61edee09ac"   # versión del 16-dic (PR #84)
INTEGRATOR_CHECK = OUTDIR / "pre_freeze_integrator_check.json"
ACTA_2026_12_18 = ROOT / "docs" / "decisiones_autor_2026-12-18.md"
DRAFT_2026_12_17_SHA256 = "f068611b4d8dd6154a91df29196986f60c09d50cbd54180332b9974b95cee738"   # revisión final del 17-dic (cdd5e00)

DELTA0_GRID = [0.003, 0.01, 0.0554]
SCALE_GRIDS = {
    "a": [float(x) for x in np.round(np.linspace(0.50, 1.00, 26), 4)],          # f_×: donde η_eff cambia de signo
    "b": [float(x) for x in np.round(np.geomspace(0.5, 20.0, 25), 5)],          # |J| de J∇C (C = V)
    "c": [float(x) for x in np.round(np.geomspace(0.05, 20.0, 25), 5)],         # κ̂ de la corriente de conversión
}
ANGULAR_A_ARM_A = 1.0          # A fija del término ½μ²χ² en el brazo a, sin calibrar (instrucción del autor del 3-dic)
T0_REFERENCE = "default_clock"  # instrucción del autor del 3-dic: criterio frente al reloj por defecto; la ley, aparte
RULES = {
    "S_window": [0.95, 1.05],
    "tol_identity": 1e-6,
    "T0_rel_tol": 0.10,
    "T0_criterion": "T₀ de cada corrida frente a la del reloj por defecto en su δ₀: |cociente − 1| ≤ T0_rel_tol (que el brazo "
                    "no deforme la Tensión Primordial más de un 10 %)",
    "T0_published_without_letter": "la desviación de T₀ respecto de la ley canónica c̄δ₀³ se publica aparte en cada corrida; "
                                   "el reloj por defecto ya se aparta de ella (inclinación del canon), y cumplir el criterio "
                                   "no es cumplir la ley canónica",
    "letters": {"A": "un valor de la única escala del brazo, el mismo en los tres δ₀, cruza θ = π/4 en la ventana y cumple "
                     "la identidad de la Monotonía con trabajo, la salida hacia Mp y T₀ dentro de la tolerancia",
                "B": "cruza fuera de la ventana, o con un valor distinto de la escala en cada δ₀ (dos escalas), o sin alguna otra "
                     "condición del criterio común",
                "C": "ninguna corrida del brazo cruza θ = π/4",
                "INDETERMINADO": "alguna puerta numérica (identidad > tol_identity, descenso sin terminar, divergencia) o "
                                 "falta alguna corrida"},
    "crossing": "el primer cruce hacia arriba de θ = π/4 (interpolación lineal en S); un cruce transitorio cuenta, y se "
                "publica si vuelve",
    "monotonia_form": "S = (W − ΔF)/Θ cuando los acoplos fluyen: en el reloj, la identidad S = f − f₀ + (W_J + W_conv + "
                      "W_tilt)/T₀ a tol_identity (Θ ≡ T₀, ΔF ≡ ΔV). Es puerta numérica",
    "mp_exit": "P(Mp) > 0.5 a la salida de S₀: en el reloj clásico la salida es determinista por el rayo θ_nuc = 0 y la "
               "inclinación inicial η₀ > 0, así que se comprueba como θ_nuc < π/4 (P(Mp) = 1)",
    "per_arm": "letra por brazo con la regla; el brazo a lleva la marca «pendiente de D-4»",
    "global": "la de T-CONV-2 es la mejor de los brazos b y c (A > B > INDETERMINADO > C); el brazo a se publica aparte",
    "control_d": "θ_imp(S) = (π/4)·min(1, S/S_diag), S_diag = S_V3D: el detector debe dar el cruce en S_diag; sin letra",
    "florencia_without_letter": "S en que ρ²·cos 2θ cambia de signo en cada corrida (candidato a disparador de Florencia, "
                                "H4 del Ap. J); si no hay cruce, no hay disparador",
    "numeric_gates_2026_12_16": {
        "independent_detector": "el primer cruce hacia arriba según θ y según el signo de χ = (φ_M − φ_E)/√2 (que se anula en "
                                "θ = π/4 con ρ > 0) existe en los dos o en ninguno y difiere como mucho en el paso local de S; "
                                "si no, INDETERMINADO",
        "step_refinement": f"las celdas con el primer cruce en [0.95 − {X.REFINE_BAND}, 1.05 + {X.REFINE_BAND}] se repiten con "
                           f"d_sigma_hat × {X.STEP_REFINE_FACTOR}; si el primer cruce se mueve más de {X.REFINE_TOL_S} o "
                           "desaparece, INDETERMINADO",
        "effect": "solo pueden llevar a INDETERMINADO: no crean ni quitan cruces y no cambian A, B ni C"},
    "diagnostics_without_letter_2026_12_16": {
        "4.1_existencia": "todos los cruces de θ = π/4 con su dirección, y los del detector independiente",
        "4.2_monotonia_angular": "tramos en que θ baja mientras el reloj avanza, bajada total, retroceso tras el máximo y "
                                 "monotonía del propio reloj (sin ella, el S del cruce no está bien definido)",
        "4.3_persistencia": "longitud en S del lado de Ep (θ ≥ π/4), su fracción del recorrido posterior al primer cruce, "
                            "número de regresos y lado final",
        "4.4_tensiones": "T₀ frente al reloj por defecto (criterio) y frente a c̄δ₀³ (aparte), trabajo de los acoplos "
                         "(W_J + W_conv + W_tilt)/T₀ y residual 1 − f al final del descenso",
        "4.5_florencia": "cada cambio de signo de ⟨γ_S⟩ = ρ²·cos 2θ se clasifica como coincidente con un cruce de θ o no; con "
                         "ρ > 0 y θ en [0, π/2] el cruce es necesario y suficiente, y otra clasificación señala un fallo del "
                         "detector o de la trayectoria",
        "4.6_controles": "control d (θ_imp), controles nulos (J = 0, κ̂ = 0: idénticos al reloj por defecto), refinamiento "
                         "del paso y detector independiente, medidos antes de congelar en el reloj por defecto y en perfiles "
                         "sintéticos (pre_freeze_oracles)"},
    "numeric_gates_2026_12_17": {
        "binding": "las dos puertas del 16-dic siguen siendo vinculantes y solo llevan a INDETERMINADO (decisión del autor "
                   "del 17-dic); la tolerancia del primer cruce sigue en 1e-3 en S",
        "refine_all": "todas las configuraciones se repiten con d_sigma_hat × 0.5, también las que no cruzan; la regla del "
                      "16-dic (|S(h) − S(h/2)| ≤ 1e-3, sin que el cruce aparezca ni desaparezca) se aplica a todas",
        "classification_stability": "si h y h/2 cumplen la tolerancia pero el primer cruce cambia de clase respecto de la "
                                    "ventana (antes / dentro / después, por los dos extremos), se corre h/4; supera la "
                                    f"puerta si h/4 tiene la clase de h/2, cumple la tolerancia con ella y su S dista del "
                                    f"borde más cercano al menos {X.EDGE_SEPARATION_K:g}·|S(h/2) − S(h/4)| (el error "
                                    "estimado); entonces la fila adopta h/4. Si no, INDETERMINADO",
        "false_negatives": "el reloj registra la trayectoria cada cinco pasos: si la corrida con h/2 tiene un tramo de riesgo "
                           "de cruce entre muestras (max(θ_i, θ_{i+1}) + ½·v_loc ≥ π/4, cota heurística declarada) antes de "
                           "su primer cruce o sin cruce, se corre h/4, que no puede mostrar un cruce nuevo ni seguir con "
                           "riesgo; si no, INDETERMINADO. Toda aparición o desaparición de un cruce entre resoluciones se "
                           "registra aparte",
        "refined_validity": "cada corrida refinada pasa sus propias comprobaciones (finalización, sin divergencia, balance "
                            "de trabajo, valores finitos, acuerdo de detectores y dominio C4); si no, INDETERMINADO",
        "limitation": "una excursión más estrecha que el muestreo de h/2 y sin rastro en las muestras vecinas no se detecta "
                      "desde la trayectoria registrada; el control sintético con detección de eventos lo muestra "
                      "(pre_freeze_integrator_check)",
        "effect": "llevan a INDETERMINADO; en el caso recuperado la fila usa el primer cruce de h/4, nunca el de h cuando h "
                  "discrepa de h/2 y h/4. No cambian la regla de letras"},
    "numeric_gates_2026_12_18": {
        "source": "hallazgo del revisor sobre el borrador f068611b… (docs/decisiones_autor_2026-12-18.md, §1): el control de "
                  "cruces entre muestras omitía el tramo inmediatamente anterior al primer cruce detectado, aunque su propia "
                  "cota lo marcara",
        "pre_crossing_interval": "el riesgo de cruce entre muestras de h/2 incluye ese tramo, con la misma cota "
                                 "(max(θ_i, θ_{i+1}) + ½·v_loc ≥ π/4); si lo marca, se corre h/4. Solo queda fuera el tramo "
                                 "del propio cruce, que no tiene sus dos muestras por debajo",
        "earlier_crossing_h4": f"si h/4 adelanta el primer cruce más de {X.REFINE_TOL_S} respecto de h/2, el fallo se etiqueta "
                               "cruce_anterior_en_h4 (había un cruce entre muestras); sigue siendo INDETERMINADO, como con la "
                               "regla del 17-dic",
        "residual_at_h4": "h/4 es la última resolución: sus tramos anteriores al de su aproximación no pueden tener riesgo (17-dic). "
                          "El tramo anterior a su primer cruce, si la cota lo marca, lleva a INDETERMINADO cuando un borde de la "
                          "ventana cae entre su comienzo y el cruce detectado (cruce_previo_posible_en_el_borde); si no, se "
                          "publica como riesgo residual (rango en S y margen). Exigirlo sin condición haría INDETERMINADO, "
                          "por construcción, a la mitad de las celdas que llegan a h/4 por ese tramo",
        "effect": "solo pueden pedir h/4 o llevar a INDETERMINADO; no cambian la regla de letras, la ventana, la tolerancia, "
                  "las mallas ni los brazos. Las demás puertas del 16-dic y del 17-dic siguen como estaban"},
    "sensitivity_without_letter_2026_12_18": {
        "same_side_near_edge": f"por celda: h y h/2 cumplen la tolerancia y tienen la misma clase, pero S(h/2) dista del borde "
                               f"más cercano menos de {X.EDGE_SEPARATION_K:g}·|S(h) − S(h/2)|. Es la limitación que señala la "
                               "revisión de ChatGPT del 18-dic, que recomienda estudiarla como sensibilidad adicional "
                               "conservando el protocolo: no pide h/4, no es puerta y no cambia ninguna letra",
        "levels_resolved_only": "el resumen de los niveles de resultado se publica también contando solo las celdas cuya puerta "
                                "de resolución pasa, con el número de celdas sin resolver"},
    "result_levels_2026_12_17": {
        "levels": list(X.RESULT_LEVELS),
        "rule": "se publican por separado y sin letra: que uno se cumpla no implica los siguientes; la letra sigue siendo la "
                "de la existencia del cruce en la ventana con el criterio común",
        "not_evaluable": X.NOT_EVALUABLE},
}
PLAN = ("«Plan de pruebas para Claude Code: de los avances a las hipótesis del MCMC» (29-nov-2026, con los añadidos del "
        "30-nov y del 2-dic), PR-2 theory/crossing-routes: T-CONV-2, las cuatro salidas del lema (H-CONV-1, H-FLOR-1)")
PLAN_TEXT = [
    "Criterio común, congelado antes de correr. Cruce de θ = π/4 con S en [0,95; 1,05], una sola escala calibrada, Monotonía "
    "en la forma S = (W − ΔF)/Θ cuando los acoplos fluyen, P(Mp) > 0,5 a la salida de S₀ y T₀ dentro del 10 % de c̄δ₀³. "
    "Rejilla δ₀ ∈ {0,003; 0,01; 0,0554}.",
    "Letras. A: un brazo a–c cumple todo en los tres δ₀. B: cruza fuera de la ventana o con dos escalas. C: ningún brazo "
    "cruza. INDETERMINADO: puertas numéricas. Letra por brazo; el brazo a lleva la marca «pendiente de D-4».",
    "Lectura sin letra para Florencia. Publicar el S en que ⟨γ_S⟩ = ρ²·cos 2θ cambia de signo: es el candidato natural al "
    "disparador de Florencia (H4 del Ap. J). Si no hay cruce, no hay disparador.",
    "Qué alimenta. A en b o c da a H-CONV-1 un mecanismo y fija κ, la entrada que falta a la unidad de S tras Florencia (E3 "
    "de core/s_post_unit). C en todos lleva la Prop. 3.5 a definición (decisión D-3).",
]
KNOWN_BEFORE = [
    "lema de no-cruce (PR-1): con la parte impar ≥ 0 del lado de Ep el estado final queda del lado de Mp; ½μ²χ², los "
    "términos angulares pares, el acoplo mixto y J∇C con C = V cumplen sus hipótesis",
    "vacío 2D (22-sep, results/2026-09-22_vacuum_2d, desenlace INDETERMINADO): en el piloto, la corriente de conversión cruza "
    "solo con κ̂ ≥ 2 (S 0.81 y 0.66) y vuelve al polo; la rotación de la inclinación con un empujón |J| = 0.1 cruza en "
    "S = 0.880 para f_× ≤ 0.8 y no cruza para f_× ≥ 0.9",
    "§3.25: con C = V, J∇C cruza solo si |J| ≥ |J|_min (≈ 1.36–1.39 para δ₀ = 0.003–0.03), el cruce tiene un S máximo < 1 y "
    "subir |J| lo adelanta",
    "término angular (23-oct, results/2026-10-23_angular_term): con η fija ninguna A de la ventana [t/4, 1 + t/√2] cruza; "
    "con A = 1 el vacío 2D queda a 0.026 rad de la diagonal en δ₀ = 0.003",
    "plan del 29-nov: los intentos que rompen el lema cruzaron solo de forma transitoria, en S = 0.75–0.93, y volvieron al polo",
]


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def default_clock_T0_over_law() -> dict:
    """T₀/c̄δ₀³ del reloj por defecto (sin ningún brazo) en la rejilla: se mide antes de congelar, sin correr el flujo."""
    out = {}
    for d in DELTA0_GRID:
        c = SClock(ClockConfig(delta0=d))
        out[str(d)] = round(float(c.T0 / c.T0_law), 6)
    return out


def decided(t0: dict) -> list:
    """Lo que fija la instrucción del autor del 3-dic."""
    return [
        "T₀: el criterio compara la T₀ de cada corrida con la del reloj por defecto en su δ₀ (≤ 10 %), y la desviación "
        "respecto de la ley canónica c̄δ₀³ se publica aparte. El reloj por defecto ya da T₀/c̄δ₀³ = "
        + ", ".join(f"{v:.4f} (δ₀ = {k})" for k, v in t0.items())
        + ": con la lectura literal ningún brazo podría dar A en δ₀ = 0.01 y 0.0554 (instrucción del autor del 3-dic).",
        "Brazo a: angular_A = 1 fija, sin calibrar; su única escala calibrada es f_× (instrucción del autor del 3-dic). La D-4 "
        "sigue abierta y ninguna letra la decide.",
    ]


def review_points(t0: dict) -> list:
    return [
        "Brazo a, u(S): el reloj usa f del paisaje de referencia, no S; en el flujo de gradiente S = f − f₀ + W/T₀. Además, el "
        "mínimo cruza la diagonal cuando η_eff = 0, es decir en f = f_×: con f_× cerca de 1 el cruce puede caer en la "
        "ventana por construcción. Es la razón de la marca «pendiente de D-4»: el signo de la parte orientada cambia a mano.",
        "Cruce transitorio: cuenta el primer cruce hacia arriba, vuelva o no (brazo b: «la Prop. 3.5 dice cruza, no termina "
        "en»). El regreso se publica sin letra.",
        "Monotonía con trabajo: se lee como la identidad S = f − f₀ + (W_J + W_conv + W_tilt)/T₀ que el reloj ya comprueba "
        "(Θ ≡ T₀, ΔF ≡ ΔV), como puerta numérica.",
        "P(Mp) > 0.5 a la salida: en el reloj clásico la salida es determinista (rayo θ_nuc = 0 con η₀ > 0), así que se cumple "
        "por construcción. La salida cuántica es la de PR-3.",
        "Otra condición fallida con cruce en la ventana (T₀, salida): se lee B. El plan no lo escribe.",
        "Agregación: la letra de T-CONV-2 es la mejor de b y c; el brazo a se publica con su marca y no entra hasta la D-4.",
        "Mallas de la escala: f_× en [0.5, 1] (26 valores), |J| en [0.5, 20] y κ̂ en [0.05, 20] (25 valores, geométricas), en "
        "la línea de las del vacío 2D. Una escala «única» es un valor de la malla común a los tres δ₀.",
        "Revisión del 16-dic: las dos puertas nuevas (detector independiente y refinamiento del paso) son vinculantes por "
        "decisión del autor del 17-dic: un fallo de convergencia o de detección es una insuficiencia computacional "
        "(INDETERMINADO), no una conclusión física.",
        "Revisión del 17-dic: la protección frente a cruces entre muestras es heurística (cota con la velocidad local) y se "
        "apoya en h/2 para todas las configuraciones y h/4 cuando hace falta; una excursión más estrecha que el muestreo "
        "de h/2 sin rastro en las muestras vecinas no se puede excluir sin cambiar el registro del reloj, que fijan otras "
        "preinscripciones. Correr h/4 en todas costaría unas siete veces el presupuesto de h.",
        "Revisión del 16-dic: la clasificación de Florencia es una comprobación de coherencia (con ρ > 0 en C4 el cambio de "
        "signo de ⟨γ_S⟩ y el cruce de θ = π/4 son el mismo suceso); no decide si el cruce ES el disparador (H4 del Ap. J).",
        "Revisión del 18-dic: el tramo anterior al primer cruce cuenta en el riesgo de h/2. En h/4, la última resolución, su "
        "riesgo residual solo bloquea si un borde cae en su rango: exigirlo siempre haría INDETERMINADO a la mitad de las "
        "celdas que llegan a h/4 por ese tramo (con pendiente constante la cota lo marca cuando la última muestra queda a "
        "menos de medio paso del nivel). El precio es que una celda lisa con el cruce muy cerca de un borde (a menos de unos "
        "dos pasos de muestreo de h/4) queda INDETERMINADO (muestras_rampa_junto_al_borde). La sensibilidad «mismo lado, "
        "cerca del borde» se publica sin letra y no es puerta, como recomienda la revisión de ChatGPT del 18-dic.",
    ]


def expectation() -> str:
    return ("Ninguna A en b ni en c: por lo ya publicado, J∇C y la corriente de conversión cruzan de forma transitoria antes "
            "de la ventana (S ≈ 0.66–0.93) y vuelven al polo. Se espera B en b y en c si cruzan en los tres δ₀, y C en algún "
            "δ₀ donde la escala de la malla no baste. En el brazo a el cruce sigue al cambio de signo de η_eff en f = f_×, así "
            "que con f_× cerca de 1 puede caer en la ventana por construcción: una A ahí no sería un mecanismo, y por eso queda "
            "pendiente de la D-4. La desviación de T₀ respecto de c̄δ₀³ (7–30 % ya en el reloj por defecto) se publica aparte y "
            "no es un cumplimiento de la ley canónica. Con C o B en b y c, la Prop. 3.5 queda para la D-3 («se acerca con "
            "residuo» o definición)")


def _r6(x) -> float:
    """Seis cifras significativas: las cifras del borrador deben regenerarse idénticas en otra máquina."""
    return float(f"{float(x):.6g}")


def _d6(x) -> float:
    """Diferencias: redondeo absoluto a 1e-10 antes de las seis cifras, para que el ruido de redondeo (1e-14) no cambie el
    borrador de una máquina a otra."""
    return _r6(round(float(x), 10))


def _resolution_rule_cases(rules: dict) -> dict:
    """La regla de resolución del 17-dic sobre casos sintéticos con desenlace conocido, por los dos extremos de la ventana
    (acta del 17-dic, §1.2–1.4). Ninguna corrida del reloj."""
    def run(S, risk=False, **kw):
        r = {"S_first_up": S, "crossed": S is not None, "crossings": [] if S is None else [{"S": S, "direction": "up"}],
             "finished": True, "diverged": False, "identity_max_abs_diff": 0.0, "finite": True, "detectors_agree": True,
             "in_domain": True, "subsample": {"risk": risk}, "theta_max": 0.9}
        r.update(kw)
        return r
    cases = {
        "estable_dentro": ({1.0: run(1.0), 0.5: run(1.0004)}, "estable_h2"),
        "borde_bajo_sin_h4": ({1.0: run(0.9502), 0.5: run(0.9498)}, "falta_h4"),
        "borde_bajo_recuperada": ({1.0: run(0.9502), 0.5: run(0.9498), 0.25: run(0.9497)}, "recuperada_h4"),
        "borde_bajo_demasiado_cerca": ({1.0: run(0.9502), 0.5: run(0.9498), 0.25: run(0.94995)}, "demasiado_cerca_del_borde"),
        "borde_bajo_ambigua": ({1.0: run(0.9502), 0.5: run(0.9498), 0.25: run(0.9503)}, "clasificacion_ambigua"),
        "borde_alto_recuperada": ({1.0: run(1.0498), 0.5: run(1.0502), 0.25: run(1.0503)}, "recuperada_h4"),
        "borde_alto_ambigua": ({1.0: run(1.0498), 0.5: run(1.0502), 0.25: run(1.0499)}, "clasificacion_ambigua"),
        "desaparece": ({1.0: run(1.0), 0.5: run(None)}, "cruce_aparece_o_desaparece"),
        "deriva": ({1.0: run(1.0), 0.5: run(1.002)}, "deriva_del_primer_cruce"),
        "sin_cruce": ({1.0: run(None), 0.5: run(None)}, "sin_cruce_estable"),
        "riesgo_confirmado": ({1.0: run(None), 0.5: run(None, risk=True), 0.25: run(None)}, "sin_cruce_confirmado_h4"),
        "riesgo_aparece": ({1.0: run(None), 0.5: run(None, risk=True), 0.25: run(0.97)}, "cruce_aparece_en_h4"),
        "refinada_invalida": ({1.0: run(1.0), 0.5: run(1.0002, finished=False)}, "corrida_refinada_invalida"),
    }
    got = {k: X.resolution_stability(runs, rules)["outcome"] for k, (runs, _) in cases.items()}
    expected = {k: v for k, (_, v) in cases.items()}
    return {"expected": expected, "got": got, "all_match": got == expected}


def _nested_grid() -> np.ndarray:
    """Malla de h/4 de los casos sintéticos del 18-dic: S de 0.900 a 1.100 con paso 0.001; h/2 y h son sus submallas cada
    dos y cada cuatro muestras."""
    return np.round(np.arange(0.900, 1.1000001, 0.001), 6)


def _by_step(S, th) -> dict:
    return {1.0: (S[::4], th[::4]), X.STEP_REFINE_FACTOR: (S[::2], th[::2]), X.QUARTER_STEP_FACTOR: (S, th)}


def reviewer_case_samples(shift: float = 0.0) -> dict:
    """El ejemplo sintético del revisor del 18-dic (acta del 18-dic, §1), con sus cifras: θ sube por tramos rectos hasta
    cruzar π/4, y una excursión estrecha, que solo ve la muestra intermedia de h/4 en S = 0.949, cruza antes. Primer cruce
    aparente: 0.9510 con h y 0.9504 con h/2, los dos dentro de la ventana; h/4 muestra 0.94875, fuera. Con shift = 0.05 el
    mismo perfil queda en el centro de la ventana (1.0010, 1.0004 y 0.99875): la clase no cambia, pero el primer cruce se
    adelanta más que la tolerancia. Es un caso sintético, no una corrida del reloj."""
    L, x = X.THETA_DIAGONAL, _nested_grid()
    th = np.where(x <= 0.948, L - 0.024 - 11.0 * (0.948 - x),
                  np.where(x <= 0.950, L - 0.024 + 11.0 * (x - 0.948), L - 0.002 + 5.0 * (x - 0.950)))
    th[int(np.argmin(np.abs(x - 0.949)))] = L + 0.008
    return _by_step(x + shift, th)


def ramp_samples(S_cross: float, slope: float = 5.0) -> dict:
    """Rampa lisa θ = π/4 + pendiente·(S − S_×) en las mismas mallas: sin excursiones, con la última muestra de cada
    resolución a menos de medio paso del nivel cuando S_× cae al principio de un tramo."""
    x = _nested_grid()
    return _by_step(x, X.THETA_DIAGONAL + slope * (x - S_cross))


def sampled_run(S, th) -> dict:
    """Lo que la regla de resolución lee de una corrida, sacado de una trayectoria muestreada con los detectores y el
    control de riesgo del módulo."""
    s = X.first_up_crossing(S, th)
    return {"S_first_up": s, "crossed": s is not None, "crossings": X.crossings(S, th), "finished": True, "diverged": False,
            "identity_max_abs_diff": 0.0, "finite": True, "detectors_agree": True, "in_domain": True,
            "subsample": X.subsample_crossing_risk(S, th), "theta_max": float(np.max(th))}


def run_sampled_cell(samples: dict, rules: dict) -> dict:
    """run_cell sobre una trayectoria sintética: los pasos que pide la regla y la fila resultante."""
    calls = []

    def run_fn(f):
        calls.append(f)
        return sampled_run(*samples[f])
    return {"row": X.run_cell(run_fn, rules), "calls": calls}


def _resolution_rule_cases_2026_12_18(rules: dict) -> dict:
    """Revisión del 18-dic: casos con desenlace conocido. Los «muestras_…» pasan por el detector y el control de riesgo
    reales (sampled_run, run_cell); los demás fijan las marcas a mano, como los del 17-dic. Ninguna corrida del reloj."""
    def run(S, risk=False, **kw):
        r = {"S_first_up": S, "crossed": S is not None, "crossings": [] if S is None else [{"S": S, "direction": "up"}],
             "finished": True, "diverged": False, "identity_max_abs_diff": 0.0, "finite": True, "detectors_agree": True,
             "in_domain": True, "subsample": {"risk": risk}, "theta_max": 0.9}
        r.update(kw)
        return r

    def residual(lo, hi, before=False):
        return {"risk": True, "risk_before_pre_crossing": before, "pre_crossing": {"risk": True, "S_range": [lo, hi], "margin": -1e-4}}
    flags = {
        "revisor_sin_h4": ({1.0: run(0.9510), 0.5: run(0.9504, risk=True)}, "falta_h4"),
        "revisor_h4_adelanta": ({1.0: run(0.9510), 0.5: run(0.9504, risk=True), 0.25: run(0.94875)}, "cruce_anterior_en_h4"),
        "residuo_h4_lejos_del_borde": ({1.0: run(1.0003), 0.5: run(1.0002, risk=True),
                                        0.25: run(1.0001, subsample=residual(0.9995, 1.0001))}, "estable_h4"),
        "residuo_h4_en_el_borde": ({1.0: run(0.9507), 0.5: run(0.9506, risk=True),
                                    0.25: run(0.9505, subsample=residual(0.9497, 0.9505))}, "cruce_previo_posible_en_el_borde"),
        "riesgo_anterior_en_h4": ({1.0: run(1.0003), 0.5: run(1.0002, risk=True),
                                   0.25: run(1.0001, subsample=residual(0.9995, 1.0001, before=True))}, "cercania_no_resuelta"),
        "mismo_lado_cerca_del_borde": ({1.0: run(0.9510), 0.5: run(0.9504)}, "estable_h2"),     # sensibilidad, no puerta
    }
    got = {k: X.resolution_stability(runs, rules)["outcome"] for k, (runs, _) in flags.items()}
    sensitivity = {k: bool(X.resolution_stability(runs, rules)["sensitivity_same_side_near_edge"])
                   for k, (runs, _) in flags.items() if k in ("mismo_lado_cerca_del_borde", "residuo_h4_lejos_del_borde")}
    sampled = {"muestras_revisor_borde": (reviewer_case_samples(0.0), "cruce_anterior_en_h4"),
               "muestras_revisor_centro": (reviewer_case_samples(0.05), "cruce_anterior_en_h4"),
               "muestras_rampa_lisa": (ramp_samples(1.0003), "estable_h4"),
               "muestras_rampa_junto_al_borde": (ramp_samples(0.9502), "cruce_previo_posible_en_el_borde")}
    detail = {}
    for k, (smp, _) in sampled.items():
        c = run_sampled_cell(smp, rules)
        res = c["row"]["resolution"]
        got[k] = res["outcome"]
        pc2 = res["by_step"]["0.5"]["subsample"].get("pre_crossing") or {}
        detail[k] = {"S_first_up_by_step": {s: (None if v is None else _r6(v)) for s, v in c["row"]["S_first_up_by_step"].items()},
                     "steps_run": [str(f) for f in c["calls"]], "pre_crossing_risk_h2": bool(pc2.get("risk", False)),
                     "residual_pre_crossing_h4": "residual_pre_crossing_h4" in res}
    expected = {**{k: v for k, (_, v) in flags.items()}, **{k: v for k, (_, v) in sampled.items()}}
    sens_ok = sensitivity == {"mismo_lado_cerca_del_borde": True, "residuo_h4_lejos_del_borde": False}
    return {"expected": expected, "got": got, "sensitivity_same_side_near_edge": sensitivity, "sampled_detail": detail,
            "all_match": got == expected and sens_ok}


def integrator_check_summary() -> dict:
    """Lo que el borrador cita de la comprobación con integradores adaptativos (scripts/check_crossing_integrators.py):
    el fichero por su sha256 y sus booleanos. Las diferencias numéricas quedan en el fichero."""
    if not INTEGRATOR_CHECK.exists():
        return {"file": _rel(INTEGRATOR_CHECK), "exists": False}
    d = json.loads(INTEGRATOR_CHECK.read_text(encoding="utf-8"))
    return {"file": _rel(INTEGRATOR_CHECK), "exists": True, "sha256": _sha(INTEGRATOR_CHECK), "all_pass": bool(d["all_pass"]),
            "methods": d["methods"], "agreement_thresholds": d["agreement_thresholds"],
            "default_clock_all_agree": {str(c["delta0"]): bool(c["all_agree"]) for c in d["default_clock"]},
            "narrow_excursion_seen_by_sampled_detector": bool(d["synthetic"]["narrow_excursion"]["sampled_detector_sees_it"]),
            "narrow_excursion_found_by_events": bool(d["synthetic"]["narrow_excursion"]["events_ok"])}


def pre_freeze_oracles() -> dict:
    """Oráculos antes de congelar, SIN correr ningún brazo (revisión del 16-dic, §4.6 del acta): perfiles sintéticos, el
    control d, el reloj por defecto en la rejilla, los controles nulos (J = 0, κ̂ = 0) y el refinamiento del paso del reloj
    por defecto. Cifras redondeadas a seis cifras y booleanos."""
    S = np.linspace(0.0, 1.2, 12001)
    th = 0.9 * np.sin(np.pi * S / 1.2)
    rho = 1.0 + S
    chi = rho * (np.cos(th) - np.sin(th)) / np.sqrt(2.0)
    det = X.detectors_agree(S, th, chi)
    s1 = 1.2 / np.pi * np.arcsin(np.pi / 4.0 / 0.9)
    per = X.persistence(S, th)
    flo = X.florencia_classification(S, rho, th)
    synthetic = {"control_d_S_cross": _r6(X.first_up_crossing(S, X.theta_imposed(S, X.s_seal_v3d()))),
                 "control_d_expected": _r6(X.s_seal_v3d()),
                 "transient_detectors_agree": bool(det["agree"]),
                 "transient_persistence_error": _d6(abs(per["S_length_above"] - (1.2 - 2.0 * s1))),
                 "transient_returns": per["n_returns"],
                 "florencia_coincide_all": flo["coincide"] == flo["gamma_sign_changes"] == flo["theta_crossings"] == 2}
    base = ClockConfig().d_sigma_hat
    clock = {}
    for d in DELTA0_GRID:
        out = SClock(ClockConfig(delta0=d)).run()
        r = X.extract(out)
        nullJ = SClock(ClockConfig(delta0=d, J_circ=0.0, circulation_C="V")).run()
        nullK = SClock(ClockConfig(delta0=d, kappa_conv=0.0)).run()
        half = SClock(ClockConfig(delta0=d, d_sigma_hat=base * X.STEP_REFINE_FACTOR)).run()
        same = all(np.array_equal(o["trajectory"][k], out["trajectory"][k]) for o in (nullJ, nullK) for k in ("clock", "theta", "rho"))
        clock[str(d)] = {"crossed": r["crossed"], "theta_max": _r6(r["theta_max"]), "detectors_agree": r["detectors_agree"],
                         "identity_ok": r["identity_max_abs_diff"] <= RULES["tol_identity"],
                         "clock_monotone": r["angular"]["clock_monotone"], "residual_over_T0": _r6(r["tension"]["residual_over_T0"]),
                         "null_controls_identical": bool(same),
                         "step_half_S_end_diff": _d6(abs(out["trajectory"]["clock"][-1] - half["trajectory"]["clock"][-1])),
                         "step_half_residual_diff": _d6(abs(r["tension"]["residual_over_T0"]
                                                            - X.tension_measures(half)["residual_over_T0"]))}
    rules = {"S_window": RULES["S_window"], "tol_identity": RULES["tol_identity"]}
    rule_cases = _resolution_rule_cases(rules)
    rule_cases_18 = _resolution_rule_cases_2026_12_18(rules)
    resolution = {}
    for d in DELTA0_GRID:
        def one(factor, d=d):
            return X.extract(SClock(ClockConfig(delta0=d, d_sigma_hat=base * factor)).run())
        row = X.run_cell(one, rules)
        res = row["resolution"]
        resolution[str(d)] = {"ok": res["ok"], "outcome": res["outcome"], "quarter_step_run": res["quarter_step_run"],
                              "appearance_events": len(res["appearance"]),
                              "subsample_risk_h2": bool(res["by_step"]["0.5"]["subsample"]["risk"]),
                              "levels_1_4": [row["levels"][k] for k in X.RESULT_LEVELS[:4]]}
    passed = (abs(synthetic["control_d_S_cross"] - synthetic["control_d_expected"]) < 1e-5 and synthetic["transient_detectors_agree"]
              and synthetic["transient_persistence_error"] < 1e-6 and synthetic["florencia_coincide_all"]
              and all(not c["crossed"] and c["detectors_agree"] and c["identity_ok"] and c["clock_monotone"]
                      and c["null_controls_identical"] and c["step_half_S_end_diff"] < X.REFINE_TOL_S for c in clock.values())
              and rule_cases["all_match"] and rule_cases_18["all_match"]
              and all(r["ok"] and r["appearance_events"] == 0 for r in resolution.values()))
    return {"synthetic": synthetic, "default_clock": clock, "resolution_rule_2026_12_17": rule_cases,
            "resolution_rule_2026_12_18": rule_cases_18,
            "default_clock_resolution_2026_12_17": resolution, "all_pass": bool(passed),
            "note": "ningún brazo corrido: J = 0 y κ̂ = 0 no están en las mallas y deben reproducir el reloj por defecto"}


def build_draft() -> dict:
    t0 = default_clock_T0_over_law()
    return {
        "title": "Las cuatro salidas del lema de no-cruce: rutas de cruce de la diagonal en el reloj S (T-CONV-2)",
        "status": "BORRADOR para la aprobación del autor (versión del 3-dic con las revisiones del 16-dic, del 17-dic y del "
                  "18-dic): sin congelar y sin ninguna corrida de los brazos",
        "revision_2026_12_18": {
            "acta": {"file": _rel(ACTA_2026_12_18), "sha256": _sha(ACTA_2026_12_18)},
            "supersedes_draft_sha256": DRAFT_2026_12_17_SHA256,
            "history": [PREVIOUS_DRAFT_SHA256, DRAFT_2026_12_16_SHA256, DRAFT_2026_12_17_SHA256],
            "finding": "el control de cruces entre muestras omitía el tramo inmediatamente anterior al primer cruce detectado, "
                       "aunque su cota lo marcara (el revisor, acta del 18-dic, §1). Con la regla del 17-dic, el ejemplo del "
                       "revisor (0.9510 con h, 0.9504 con h/2) queda estable_h2 dentro de la ventana sin correr h/4, que "
                       "muestra 0.94875 (muestras_revisor_borde)",
            "what_changes": ["el riesgo de cruce entre muestras de h/2 incluye el tramo inmediatamente anterior a su primer "
                             "cruce (rules.numeric_gates_2026_12_18)",
                             "en h/4, la última resolución, el riesgo de ese tramo lleva a INDETERMINADO solo si un borde de la "
                             "ventana cae en su rango de S; si no, se publica como riesgo residual",
                             "etiqueta propia (cruce_anterior_en_h4) cuando h/4 adelanta el primer cruce más que la tolerancia; "
                             "con la regla del 17-dic era clasificacion_ambigua, también INDETERMINADO",
                             "sensibilidad sin letra «mismo lado, cerca del borde» por celda y resumen de los niveles también "
                             "solo sobre las celdas resueltas (rules.sensitivity_without_letter_2026_12_18)",
                             "los casos sintéticos del 18-dic, con desenlace conocido, entre los oráculos previos "
                             "(pre_freeze_oracles.resolution_rule_2026_12_18), cuatro de ellos con el detector real"],
            "what_does_not_change": ["la pregunta, la ventana S ∈ [0.95, 1.05], la rejilla de δ₀, los brazos a–d, sus mallas y "
                                     "la regla de letras",
                                     "las puertas del 16-dic y del 17-dic, vinculantes, con la tolerancia de 1e-3 en S",
                                     "los 13 casos del 17-dic dan el mismo desenlace con la regla del 18-dic",
                                     "el reloj por defecto y la comprobación con integradores adaptativos (el mismo fichero, con "
                                     "el mismo sha256)"],
            "approval_of_previous_draft": "la aprobación transmitida el 18-dic cita f068611b…; no se usa para congelar este "
                                          "borrador, que es otro (acta del 18-dic, «Qué se hace con estas decisiones»)",
            "freeze": "congelar y correr esperan la aprobación del autor citando el sha256 de este borrador"},
        "revision_2026_12_17": {
            "acta": {"file": _rel(ACTA_FINAL), "sha256": _sha(ACTA_FINAL)},
            "supersedes_draft_sha256": DRAFT_2026_12_16_SHA256,
            "history": [PREVIOUS_DRAFT_SHA256, DRAFT_2026_12_16_SHA256],
            "what_changes": ["las dos puertas del 16-dic son vinculantes (decisión del autor) y se aplican a todas las "
                             "configuraciones: h/2 en todas, también en las que no cruzan",
                             "estabilidad de la clasificación respecto de la ventana por los dos extremos, con h/4 y separación "
                             "del borde según el error estimado",
                             "protección frente a cruces entre muestras (h/4 cuando h/2 tiene riesgo) y registro aparte de "
                             "cada aparición o desaparición de un cruce",
                             "validez propia de cada corrida refinada",
                             "siete niveles de resultado publicados por separado y sin letra (rules.result_levels_2026_12_17)",
                             "comprobación previa con integradores adaptativos independientes sobre el reloj por defecto y "
                             "controles sintéticos (independent_integrator_check)"],
            "what_does_not_change": ["la pregunta, la ventana S ∈ [0.95, 1.05], la rejilla de δ₀, los brazos a–d y sus mallas",
                                     "la regla de letras y el criterio de una única escala común",
                                     "angular_A = 1 fija y el criterio de T₀ frente al reloj por defecto (instrucción del 3-dic)",
                                     "la separación entre cruce, monotonía, persistencia y Florencia",
                                     "la agregación (la mejor de b y c) y la marca «pendiente de D-4» del brazo a"],
            "freeze": "congelar y correr esperan la aprobación del autor citando el sha256 de este borrador (acta del 17-dic, "
                      "§1.7)"},
        "revision_2026_12_16": {
            "acta": {"file": _rel(ACTA_REVISION), "sha256": _sha(ACTA_REVISION)},
            "supersedes_draft_sha256": PREVIOUS_DRAFT_SHA256,
            "what_changes": ["seis diagnósticos sin letra por corrida (rules.diagnostics_without_letter_2026_12_16)",
                             "dos puertas numéricas que solo llevan a INDETERMINADO: detector independiente y refinamiento del "
                             "paso (rules.numeric_gates_2026_12_16)",
                             "oráculos previos a congelar sin correr ningún brazo (pre_freeze_oracles)"],
            "what_does_not_change": ["la pregunta, los brazos, las mallas, la ventana S ∈ [0.95, 1.05]", "las letras A, B, C",
                                     "angular_A = 1 fija y el criterio de T₀ frente al reloj por defecto (instrucción del 3-dic)",
                                     "la agregación (la mejor de b y c) y la marca «pendiente de D-4» del brazo a"],
            "freeze": "este borrador no está aprobado: congelarlo exige la aprobación del autor citando su sha256 (acta, §12)"},
        "author_instruction": {"file": _rel(INSTRUCTION), "sha256": _sha(INSTRUCTION),
                               "pr2": next(ln[2:] for ln in INSTRUCTION.read_text(encoding="utf-8").splitlines()
                                           if ln.startswith("> **PR-2:**"))},
        "hypotheses": ["H-CONV-1", "H-FLOR-1"], "test_id": "T-CONV-2", "ordered_by": PLAN, "plan_text": PLAN_TEXT,
        "question": "¿Cruza alguno de los brazos a–c la diagonal θ = π/4 en S ∈ [0.95, 1.05] con una sola escala, la misma en "
                    "los tres δ₀, cumpliendo la Monotonía con trabajo, la salida hacia Mp y la tolerancia de T₀?",
        "declared": {
            "delta0_grid": DELTA0_GRID,
            "clock": "reloj por defecto (core/s_clock.py): rayo θ_nuc = 0, punto de escape, acoplos fijos, con la inclinación "
                     "(ē = 1), G = 1, d_sigma_hat = 5e-4; cada brazo añade sus opciones",
            "arms": {
                "a": {"breaks": "el signo fijo", "options": "tilt_cross_f = f_× (η_eff = η₀·(1 − f/f_×)) y angular_A = A",
                      "scale": "f_×", "scale_grid": SCALE_GRIDS["a"], "fixed": {"angular_A": ANGULAR_A_ARM_A},
                      "mark": "pendiente de D-4"},
                "b": {"breaks": "que el estado final sea el que cuenta", "options": "J_circ = |J|, circulation_C = 'V'",
                      "scale": "|J|", "scale_grid": SCALE_GRIDS["b"], "fixed": {}},
                "c": {"breaks": "que la dinámica sea de gradiente", "options": "kappa_conv = κ̂ (κ = κ̂·ρ₊/T₀)",
                      "scale": "κ̂", "scale_grid": SCALE_GRIDS["c"], "fixed": {}},
                "d": {"breaks": "todo (control, sin letra)", "options": "perfil θ_imp(S) = (π/4)·min(1, S/S_diag), S_diag = S_V3D",
                      "form": DECLARED_FORMS["theta_imposed"]},
            },
            "T0_reference": T0_REFERENCE,
            "default_clock_T0_over_law": t0,
            "budget": f"{sum(len(v) for v in SCALE_GRIDS.values())} valores × {len(DELTA0_GRID)} δ₀ = "
                      f"{sum(len(v) for v in SCALE_GRIDS.values()) * len(DELTA0_GRID)} configuraciones, cada una con h y h/2 "
                      "(más h/4 cuando la regla lo pide): unas tres veces el coste de correrlas solo con h. Desde el 18-dic, "
                      "con aproximaciones lisas, cerca de la mitad de las que cruzan piden h/4 por el tramo anterior al cruce: "
                      "unas siete veces el coste de h en esas",
        },
        "rules": RULES,
        "known_before_freeze": KNOWN_BEFORE,
        "pre_freeze_checks": "sin correr ningún brazo: las configuraciones de los tres brazos se construyen en los tres δ₀ (el "
                             "reloj encuentra punto de escape con A = 1), el detector da el cruce de θ_imp en S_diag, T₀/c̄δ₀³ "
                             "del reloj por defecto se mide en la rejilla, y los oráculos de la revisión del 16-dic "
                             "(pre_freeze_oracles) pasan",
        "pre_freeze_oracles": pre_freeze_oracles(),
        "independent_integrator_check": integrator_check_summary(),
        "expectation_E13": expectation(),
        "consequences_declared_before": PLAN_TEXT[3],
        "decided": decided(t0),
        "review_points": review_points(t0),
        "what_this_cannot_decide": [
            "que un brazo sea el mecanismo del tratado: la letra dice si sitúa el cruce con una escala, no si es verdadero",
            "el signo de la parte orientada a lo largo de S (D-4): el brazo a lo cambia a mano",
            "la sede cuántica de la salida de S₀ (PR-3)",
            "nada observable: recorrido interno del reloj (E8)"],
        "prohibitions": {"no_runs_before_freeze": True, "no_threshold_tuning": True, "default_clock_untouched": True},
        "freeze_requirements": [
            "la aprobación del autor en docs/aprobacion_autor_t_conv_2.md, citando el sha256 de este borrador",
            "ninguna corrida en el directorio de resultados",
            "el borrador regenerado idéntico al aprobado; cualquier cambio posterior abre una ronda nueva, declarada no ciega"],
    }


def render_md(doc: dict, sha: str, frozen: bool = False) -> str:
    D = doc["declared"]
    head = (f"Congelada {doc['frozen_utc']} en el commit `{doc['code_commit'][:9]}`, ANTES de ninguna corrida. sha256 de "
            f"`preregistration.json`: `{sha}`." if frozen else
            f"**BORRADOR, sin congelar y sin corridas.** sha256 de `preregistration_draft.json`: `{sha}`. La aprobación del autor "
            "debe citar este sha256.")
    L = [f"# {'Preinscripción' if frozen else 'Borrador de preinscripción'} — {doc['title']}", "", head, "",
         f"**Pregunta**: {doc['question']}", "", f"**Encargo**: {doc['ordered_by']}.", ""]
    L += [f"> {t}" + ("\n>" if i < len(doc["plan_text"]) - 1 else "") for i, t in enumerate(doc["plan_text"])]
    L += ["", "## Brazos", "", "| brazo | qué rompe del lema | opciones del reloj | escala | malla | fijo | marca |", "|---|---|---|---|---|---|---|"]
    for k, a in D["arms"].items():
        grid = a.get("scale_grid")
        g = "—" if grid is None else f"{len(grid)} valores en [{min(grid):g}, {max(grid):g}]"
        cells = [k, a["breaks"], a["options"], a.get("scale", "—"), g,
                 json.dumps(a.get("fixed", {}), ensure_ascii=False) if a.get("fixed") else "—", a.get("mark", "—")]
        L.append("| " + " | ".join(str(x).replace("|", "\\|") for x in cells) + " |")
    L += ["", f"- **delta0_grid**: {D['delta0_grid']}", f"- **clock**: {D['clock']}",
          f"- **T₀/c̄δ₀³ del reloj por defecto (medido antes de congelar)**: {D['default_clock_T0_over_law']}",
          f"- **referencia de T₀ para el criterio**: {D['T0_reference'] or 'PENDIENTE de la decisión del autor'} (la desviación "
          "respecto de c̄δ₀³ se publica aparte)", f"- **presupuesto**: {D['budget']}"]
    ai = doc.get("author_instruction")
    if ai:
        L += ["", f"**Instrucción del autor del 3-dic** (`{ai['file']}`, sha256 `{ai['sha256']}`):", "", f"> {ai['pr2']}"]
    L += ["", "## Reglas", ""]
    for k, v in doc["rules"].items():
        if isinstance(v, dict):
            L += [f"- **{k}**:"] + [f"    - {kk}: {vv}" for kk, vv in v.items()]
        else:
            L.append(f"- **{k}**: {v}")
    L += ["", "## Lo que ya se sabe (no es ciego en todo)", ""] + [f"- {x}" for x in doc["known_before_freeze"]]
    L += ["", "## Comprobaciones antes de congelar", "", doc["pre_freeze_checks"] + ".",
          "", "## Expectativa (E13, escrita antes de congelar)", "", doc["expectation_E13"] + ".",
          "", "## Consecuencias declaradas antes", "", doc["consequences_declared_before"], ""]
    if doc.get("decided"):
        L += ["## Decidido antes de congelar", ""] + [f"- {x}" for x in doc["decided"]] + [""]
    if not frozen:
        L += ["## Elecciones declaradas que conviene revisar", ""] + [f"{i}. {p}" for i, p in enumerate(doc["review_points"], 1)]
        L += ["", "## Para congelar", ""] + [f"- {x}" for x in doc["freeze_requirements"]]
    rev = doc.get("revision_2026_12_16")
    if rev:
        L += ["", "## Revisión del 16-dic (PR-C de H-GLOBAL-001)", "",
              f"Acta: `{rev['acta']['file']}` (sha256 `{rev['acta']['sha256']}`). Sustituye al borrador `{rev['supersedes_draft_sha256']}`.",
              "", "Cambia:"] + [f"- {x}" for x in rev["what_changes"]] + ["", "No cambia:"] + [f"- {x}" for x in rev["what_does_not_change"]]
        L += ["", f"**{rev['freeze']}.**"]
    rev3 = doc.get("revision_2026_12_18")
    if rev3:
        L += ["", "## Revisión del 18-dic (hallazgo del revisor)", "",
              f"Acta: `{rev3['acta']['file']}` (sha256 `{rev3['acta']['sha256']}`). Sustituye al borrador "
              f"`{rev3['supersedes_draft_sha256']}`; historia: " + " → ".join(f"`{h[:8]}…`" for h in rev3["history"]) + ".",
              "", f"Hallazgo: {rev3['finding']}.", "", "Cambia:"] + [f"- {x}" for x in rev3["what_changes"]]
        L += ["", "No cambia:"] + [f"- {x}" for x in rev3["what_does_not_change"]]
        L += ["", f"{rev3['approval_of_previous_draft'][0].upper()}{rev3['approval_of_previous_draft'][1:]}.", "",
              f"**{rev3['freeze'][0].upper()}{rev3['freeze'][1:]}.**"]
    rev2 = doc.get("revision_2026_12_17")
    if rev2:
        L += ["", "## Revisión final del 17-dic (decisión del autor)", "",
              f"Acta: `{rev2['acta']['file']}` (sha256 `{rev2['acta']['sha256']}`). Sustituye al borrador "
              f"`{rev2['supersedes_draft_sha256']}`; historia: " + " → ".join(f"`{h[:8]}…`" for h in rev2["history"]) + ".",
              "", "Cambia:"] + [f"- {x}" for x in rev2["what_changes"]] + ["", "No cambia:"] + [f"- {x}" for x in rev2["what_does_not_change"]]
        L += ["", f"**{rev2['freeze']}.**"]
    ic = doc.get("independent_integrator_check")
    if ic and ic.get("exists"):
        L += ["", "## Integradores adaptativos independientes (antes de congelar, sin brazos)", "",
              f"`{ic['file']}` (sha256 `{ic['sha256']}`). Métodos: {', '.join(ic['methods'])}. Pasa todo: "
              f"**{'sí' if ic['all_pass'] else 'NO'}**; acuerdo con el reloj por δ₀: {ic['default_clock_all_agree']}. "
              f"Excursión sintética más estrecha que el muestreo: la ve el detector por muestras "
              f"{ic['narrow_excursion_seen_by_sampled_detector']}; la encuentran los eventos {ic['narrow_excursion_found_by_events']}."]
    orc = doc.get("pre_freeze_oracles")
    if orc:
        L += ["", "## Oráculos previos a congelar (sin correr ningún brazo)", "",
              f"Pasan todos: **{'sí' if orc['all_pass'] else 'NO'}**. {orc['note']}.", "",
              "- sintéticos: " + ", ".join(f"{k} = {v}" for k, v in orc["synthetic"].items()), "",
              "| δ₀ | cruza | θ_max | detectores | identidad | reloj monótono | residual/T₀ | nulos idénticos | ΔS_fin con paso/2 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for d, c in orc["default_clock"].items():
            L.append(f"| {d} | {c['crossed']} | {c['theta_max']:g} | {c['detectors_agree']} | {c['identity_ok']} | {c['clock_monotone']} | "
                     f"{c['residual_over_T0']:g} | {c['null_controls_identical']} | {c['step_half_S_end_diff']:g} |")
        rc = orc.get("resolution_rule_2026_12_17")
        if rc:
            L += ["", f"Regla de resolución del 17-dic sobre {len(rc['expected'])} casos sintéticos (los dos extremos de la "
                  f"ventana): coinciden todos **{'sí' if rc['all_match'] else 'NO'}**.", "",
                  "| caso | desenlace esperado | obtenido |", "|---|---|---|"]
            L += [f"| {k} | {v} | {rc['got'][k]} |" for k, v in rc["expected"].items()]
        rc18 = orc.get("resolution_rule_2026_12_18")
        if rc18:
            L += ["", f"Revisión del 18-dic, {len(rc18['expected'])} casos sintéticos más (los «muestras_…» pasan por el detector y "
                  f"el control de riesgo reales): coinciden todos **{'sí' if rc18['all_match'] else 'NO'}**.", "",
                  "| caso | desenlace esperado | obtenido | primer cruce con h, h/2, h/4 |", "|---|---|---|---|"]
            for k, v in rc18["expected"].items():
                det = rc18["sampled_detail"].get(k)
                s = ", ".join("—" if x is None else f"{x:g}" for x in det["S_first_up_by_step"].values()) if det else "marcas fijadas"
                L.append(f"| {k} | {v} | {rc18['got'][k]} | {s} |")
            L += ["", "Sensibilidad sin letra «mismo lado, cerca del borde»: " + ", ".join(
                f"{k} = {v}" for k, v in rc18["sensitivity_same_side_near_edge"].items()) + "."]
        dr = orc.get("default_clock_resolution_2026_12_17")
        if dr:
            L += ["", "Reloj por defecto con h, h/2 y, si hace falta, h/4: " + "; ".join(
                f"δ₀ = {d}: {v['outcome']} (h/4 corrida: {v['quarter_step_run']}, riesgo en h/2: {v['subsample_risk_h2']})"
                for d, v in dr.items()) + "."]
    L += ["", "## Lo que no puede decidir", ""] + [f"- {x}" for x in doc["what_this_cannot_decide"]]
    return "\n".join(L) + "\n"


def cmd_draft(_args=None) -> int:
    if PREREG.exists():
        raise SystemExit("FALLO CERRADO: la preinscripción ya está congelada; el borrador queda como estaba")
    doc = build_draft()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    DRAFT.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sha = _sha(DRAFT)
    DRAFT_MD.write_text(render_md(doc, sha), encoding="utf-8")
    print(f"borrador: {_rel(DRAFT)} sha256 {sha}")
    return 0


def freeze_blockers() -> list:
    out = []
    if PREREG.exists():
        out.append(f"la preinscripción ya está congelada (sha256 {_sha(PREREG)})")
    if RUNS.exists() and any(RUNS.rglob("*.json")):
        out.append("hay corridas: la preinscripción se congela antes de correr")
    if not DRAFT.exists():
        out.append("falta el borrador")
    else:
        if json.dumps(build_draft(), ensure_ascii=False, indent=2) + "\n" != DRAFT.read_text(encoding="utf-8"):
            out.append("el borrador del disco no es el que da el generador: el protocolo cambió tras escribirlo")
        if not APPROVAL.exists() or _sha(DRAFT) not in APPROVAL.read_text(encoding="utf-8"):
            out.append(f"falta la aprobación del autor ({_rel(APPROVAL)}) citando el sha256 del borrador")
    if T0_REFERENCE not in ("default_clock", "law"):
        out.append("falta la lectura del autor para la tolerancia de T₀")
    ic = integrator_check_summary()
    if not ic["exists"] or not ic["all_pass"]:
        out.append("falta la comprobación con integradores adaptativos o no pasa (scripts/check_crossing_integrators.py)")
    return out


def cmd_prereg(_args=None) -> int:
    blockers = freeze_blockers()
    if blockers:
        raise SystemExit("FALLO CERRADO: " + "; ".join(blockers))
    doc = json.loads(DRAFT.read_text(encoding="utf-8"))
    doc.update({"status": "congelada", "frozen_utc": datetime.now(timezone.utc).isoformat(), "code_commit": _git_head(),
                "draft_sha256": _sha(DRAFT), "approval": {"file": _rel(APPROVAL), "sha256": _sha(APPROVAL)}})
    PREREG.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sha = _sha(PREREG)
    (OUTDIR / "preregistration.md").write_text(render_md(doc, sha, frozen=True), encoding="utf-8")
    print(f"preinscripción congelada: {_rel(PREREG)} sha256 {sha}")
    return 0


def _json_default(o):
    """Escalares de numpy a los tipos de Python, con el mismo valor (o.item()). Corrección del 19-dic, después de
    congelar: el `run` congelado fallaba al escribir el np.int64 que florencia_classification deja en `coincide` cuando
    ⟨γ_S⟩ cambia de signo. Solo afecta a la escritura; no cambia ningún cálculo, regla ni criterio
    (docs/t_conv_2_resultados_2026-12-19.md, §2)."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _load_prereg() -> tuple:
    if not PREREG.exists():
        raise SystemExit("FALLO CERRADO: falta la preinscripción congelada de las rutas de cruce")
    return json.loads(PREREG.read_text(encoding="utf-8")), _sha(PREREG)


def cmd_run(_args=None) -> int:
    pre, psha = _load_prereg()
    D = pre["declared"]
    for arm in X.ARMS_WITH_LETTER:
        A = D["arms"][arm]
        (RUNS / arm).mkdir(parents=True, exist_ok=True)
        for d0 in D["delta0_grid"]:
            path = RUNS / arm / f"d{d0}.json"
            if path.exists():
                continue
            rows, t0 = [], time.time()
            base = ClockConfig().d_sigma_hat
            for s in A["scale_grid"]:
                kw = X.arm_clock_kwargs(arm, s, A["fixed"].get("angular_A"))

                def one(factor, kw=kw):
                    return X.extract(SClock(ClockConfig(delta0=d0, d_sigma_hat=base * factor, **kw)).run())
                r = X.run_cell(one, pre["rules"])                              # h, h/2 y, si hace falta, h/4 (17-dic)
                rows.append({"delta0": d0, "scale": s, **r})
            path.write_text(json.dumps({"preregistration_sha256": psha, "arm": arm, "delta0": d0, "rows": rows,
                                        "wall_s": round(time.time() - t0, 1), "code_commit": _git_head()},
                                       ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8")
            print(f"  {arm}/{path.name}: cruzan {sum(r['crossed'] for r in rows)}/{len(rows)}", flush=True)
    return 0


def _with_t0_measures(rows: list, D: dict) -> list:
    """Cada corrida lleva las dos medidas de T₀: frente a la ley canónica (T0_over_law, como sale del reloj) y frente al
    reloj por defecto en su δ₀ (T0_over_default_clock). El criterio usa la que fija la preinscripción."""
    ref = D["default_clock_T0_over_law"]
    return [dict(r, T0_over_default_clock=r["T0_over_law"] / ref[str(r["delta0"])]) for r in rows]


def _t0_summary(rows: list, rules: dict) -> dict:
    """Las dos medidas de T₀ juntas: el intervalo de cada una y, por corrida (δ₀, escala), la desviación absoluta respecto
    de la ley canónica c̄δ₀³ al lado de la variación frente al reloj por defecto, que es la que usa la puerta (orden de
    continuación del 5-dic, punto 4: la puerta no cambia; la ley se publica también corrida a corrida)."""
    if not rows:
        return {}
    law = [r["T0_over_law"] - 1.0 for r in rows]
    ref = [r["T0_over_default_clock"] - 1.0 for r in rows]
    cells = [{"delta0": r["delta0"], "scale": r["scale"], "T0_over_law": r["T0_over_law"],
              "deviation_from_law": r["T0_over_law"] - 1.0, "abs_deviation_from_law": abs(r["T0_over_law"] - 1.0),
              "change_vs_default_clock": r["T0_over_default_clock"] - 1.0, "T0_criterion_ok": X.cell_ok(r, rules)["T0_within"]}
             for r in sorted(rows, key=lambda r: (r["delta0"], r["scale"]))]
    return {"deviation_from_law": [min(law), max(law)], "change_vs_default_clock": [min(ref), max(ref)],
            "criterion_field": rules.get("T0_field", "T0_over_law"), "cells": cells,
            "note": "cumplir el criterio frente al reloj por defecto no es cumplir la ley canónica c̄δ₀³"}


def _diagnostics_summary(rows: list) -> dict:
    """Resumen sin letra de los diagnósticos de la revisión del 16-dic sobre las corridas de un brazo."""
    rs = [r for r in rows if "angular" in r]
    if not rs:
        return {}
    crossed = [r for r in rs if r["S_first_up"] is not None]
    return {"runs": len(rs), "crossing_runs": len(crossed), "returning_runs": sum(r["returns"] for r in rs),
            "detector_disagreements": sum(not r["detectors_agree"] for r in rs),
            "refined": sum("refinement" in r for r in rs), "refinement_failures": sum(not r.get("refinement", {"ok": True})["ok"] for r in rs),
            "clock_not_monotone": sum(not r["angular"]["clock_monotone"] for r in rs),
            "ends_on_Ep_side": sum(r["persistence"]["ends_on_Ep_side"] for r in rs),
            "S_length_above_range": [min(r["persistence"]["S_length_above"] for r in crossed),
                                     max(r["persistence"]["S_length_above"] for r in crossed)] if crossed else None,
            "work_over_T0_range": [min(r["tension"]["work_over_T0"] for r in rs), max(r["tension"]["work_over_T0"] for r in rs)],
            "residual_over_T0_range": [min(r["tension"]["residual_over_T0"] for r in rs), max(r["tension"]["residual_over_T0"] for r in rs)],
            "florencia": {k: sum(r["florencia"][k] for r in rs) for k in ("gamma_sign_changes", "theta_crossings", "coincide",
                                                                           "gamma_without_theta", "theta_without_gamma")},
            **_resolution_summary(rs)}


def _resolution_summary(rows: list) -> dict:
    """Revisión del 17-dic: desenlaces de la puerta de resolución, corridas con h/4, apariciones y desapariciones de
    cruces (aparte) y los siete niveles de resultado, sin letra."""
    rs = [r for r in rows if "resolution" in r]
    if not rs:
        return {}
    outcomes = {}
    for r in rs:
        outcomes[r["resolution"]["outcome"]] = outcomes.get(r["resolution"]["outcome"], 0) + 1
    events = [{"delta0": r["delta0"], "scale": r["scale"], **e} for r in rs for e in r["resolution"]["appearance"]]
    def count_levels(rows_):
        lv = {k: sum(bool(r["levels"][k]) for r in rows_) for k in X.RESULT_LEVELS[:4]}
        lv["condicion_geometrica_de_florencia"] = sum(bool(r["levels"]["condicion_geometrica_de_florencia"]) for r in rows_)
        return lv
    resolved = [r for r in rs if r["resolution"]["ok"]]
    near = [{"delta0": r["delta0"], "scale": r["scale"]} for r in rs if r["resolution"].get("sensitivity_same_side_near_edge")]
    return {"resolution_outcomes": outcomes, "quarter_step_runs": sum(r["resolution"]["quarter_step_run"] for r in rs),
            "appearance_events": events, "result_levels": count_levels(rs),
            "result_levels_resolved_only": count_levels(resolved), "unresolved_rows": len(rs) - len(resolved),
            "sensitivity_same_side_near_edge": {"n": len(near), "cells": near},
            "result_levels_not_evaluable": X.NOT_EVALUABLE}


def cmd_analyze(_args=None) -> int:
    pre, psha = _load_prereg()
    D, R = pre["declared"], pre["rules"]
    letters, detail = {}, {}
    for arm in X.ARMS_WITH_LETTER:
        rows = []
        for d0 in D["delta0_grid"]:
            p = RUNS / arm / f"d{d0}.json"
            if p.exists():
                rec = json.loads(p.read_text(encoding="utf-8"))
                if rec["preregistration_sha256"] != psha:
                    raise SystemExit(f"FALLO CERRADO: {arm}/{p.name} se corrió con otra preinscripción")
                rows += rec["rows"]
        rules = dict(R, scale_grid=D["arms"][arm]["scale_grid"],
                     T0_field="T0_over_default_clock" if D["T0_reference"] == "default_clock" else "T0_over_law")
        rows = _with_t0_measures(rows, D)
        L = X.arm_letter(rows, rules, D["delta0_grid"])
        letters[arm] = L["letter"]
        detail[arm] = {**L, "mark": D["arms"][arm].get("mark"), "T0": _t0_summary(rows, rules),
                       "diagnostics_2026_12_16": _diagnostics_summary(rows),
                       "florencia_sign_changes": [{"delta0": r["delta0"], "scale": r["scale"], "S": r["florencia_sign_changes_S"]}
                                                  for r in rows if r["florencia_sign_changes_S"]]}
    S = np.linspace(0.0, 1.2, 12001)
    control_d = X.first_up_crossing(S, X.theta_imposed(S, X.s_seal_v3d()))
    letter = X.best_letter([letters["b"], letters["c"]])
    doc = {"test_id": "T-CONV-2", "prereg_sha256": psha, "code_commit": _git_head(),
           "analyzed_utc": datetime.now(timezone.utc).isoformat(), "letter": letter, "letters_by_arm": letters,
           "arm_a_mark": "pendiente de D-4", "control_d_S_crossing": control_d, "detail": detail,
           "reading": "comprobación interna (E8): A en b o c daría a H-CONV-1 un mecanismo y fijaría κ; C o B en ambos deja la "
                      "Prop. 3.5 para la D-3"}
    (OUTDIR / "analysis.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=_json_default) + "\n",
                                          encoding="utf-8")
    print(f"T-CONV-2: {letter}; por brazo: {letters} (a: pendiente de D-4); control d: S = {control_d}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("draft", "prereg", "run", "analyze"):
        sub.add_parser(c)
    args = ap.parse_args(argv)
    return {"draft": cmd_draft, "prereg": cmd_prereg, "run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
