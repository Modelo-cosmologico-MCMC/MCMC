#!/usr/bin/env python
"""Prueba ciega de λ (T-CASC-1 de H-CASC-1; PR-4 del Plan de pruebas del 29-nov-2026): ¿da la cascada de habilitación de
R6 tres colapsos con cocientes de Década cuando los pesos salen de leyes que no contienen el 10?

    python scripts/run_blind_lambda.py draft     # escribe el BORRADOR de la preinscripción: no congela y no corre nada
    python scripts/run_blind_lambda.py prereg    # congela; exige la aprobación del autor citando el sha256 del borrador
    python scripts/run_blind_lambda.py run       # corre las leyes congeladas; falla cerrado sin preinscripción
    python scripts/run_blind_lambda.py analyze   # letra por ley con la regla de R6; falla cerrado sin preinscripción

LA REGLA ES LA DE R6, SIN TOCAR. Se lee de la preinscripción congelada de la ronda 2 (sha256 629cf13a…, comprobado), y el
análisis aplica la misma función de celda (scripts/run_enabling_cascade.py, `_cell`): puertas → controles → C → B → A
por δ₀, con la peor sobre δ₀. Los brazos de puerta y de control son los de R6 con el reparto de cada ley. Lo único que
cambia es el reparto de pesos (V0D, V1D, V2D, V3D), que sale de core/cascade_weight_laws.py sin el 10. Sin brazos de
sensibilidad en λ: las leyes no tienen λ.

LETRA DE LA PRUEBA. Cada ley lleva la de R6 (la peor sobre δ₀). La de T-CASC-1 es la mejor de las leyes congeladas, con
el orden A > B > INDETERMINADO > C: según el plan, una A en alguna sería la primera derivación candidata de λ; con C en
las tres, la Década queda como postulado del Axioma 5 y la decisión 7 como hipótesis sin derivar.

ESTADO. Borrador para la revisión del autor, versión del 18-dic (docs/decisiones_autor_2026-12-18.md, §2: «Elijo la
opción C ampliada»). De la versión del 3-dic (docs/instruccion_autor_2026-12-03.md) se mantiene todo: se preparan para
congelar las leyes (ii) y (iii); la (i) queda aplazada hasta recuperar su definición original, y el peso cero de V3D en la
(iii) se lee C por construcción, sin peso artificial. `prereg` falla cerrado sin la aprobación del autor citando el sha256
del borrador. Ninguna ley se ha corrido.

REVISIÓN DEL 18-DIC. La regla de R6 se copia sin tocar y se le añaden puertas que solo pueden dar INDETERMINADO, nunca
cambiar ni mejorar una letra (bloque `additional_gates_2026_12_18` del borrador):
- validez completa de las corridas refinadas (h/2 y, si se corre, h/4) con las seis puertas propias de R6;
- los mismos colapsos y en el mismo orden con h y h/2, con las apariciones y desapariciones registradas aparte;
- estabilidad de la clasificación en los bordes de [7, 14], estabilidad de los cocientes, separación del borde frente al
  error y orden de los eventos; si algo de esto es ambiguo, refinamiento a h/4;
- control de subdesbordamiento con las variables logarítmicas (el núcleo registra el suelo de ln q̂_k);
- comparación entre amplitudes y logaritmos cuando la representación lineal es numéricamente utilizable.
El integrador independiente sobre los resultados públicos de R6 es una comprobación previa a congelar
(scripts/check_t_casc_1_integrator.py) que el borrador cita por su sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import cascade_weight_laws as W  # noqa: E402
from core.enabling_cascade import cascade_letter, run_cascade  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUTDIR = ROOT / "results" / "2026-12-02_blind_lambda"
DRAFT = OUTDIR / "preregistration_draft.json"
DRAFT_MD = OUTDIR / "preregistration_draft.md"
PREREG = OUTDIR / "preregistration.json"
RUNS = OUTDIR / "runs"
APPROVAL = ROOT / "docs" / "aprobacion_autor_t_casc_1.md"
INSTRUCTION = ROOT / "docs" / "instruccion_autor_2026-12-03.md"
ORDER_5DIC = ROOT / "docs" / "orden_continuacion_2026-12-05.md"
R6_DIR = ROOT / "results" / "2026-11-13_enabling_cascade_round2"
R6_PREREG_SHA = "629cf13a25d66f6187361e992d7e7f8d14a6a7742cfdd6da24023902610d5a24"
R6_SCRIPT = ROOT / "scripts" / "run_enabling_cascade.py"
ACTA_2026_12_18 = ROOT / "docs" / "decisiones_autor_2026-12-18.md"
INTEGRATOR_CHECK = ROOT / "results" / "2026-12-18_t_casc_1_integrador" / "integrator_check.json"
DRAFT_HISTORY = [
    {"version": "3-dic", "sha256": "5a277fe0c0fd3b77f025f83f6aeca414c4ea8dbd06cc9e290a74273a64df785e",
     "note": "la regla de R6 sin tocar, sin puertas añadidas; preparada el 17-dic (docs/t_casc_1_preparacion_2026-12-17.md) "
             "sin cambiar el borrador; superada por la opción C ampliada del 18-dic, que el autor eligió antes de aprobarla"},
]

# Revisión del 18-dic (acta, §2): las puertas añadidas a la regla de R6. Solo pueden dar INDETERMINADO.
H4_ARM = {"model": {"dS_step": 5e-5}, "clock": {"d_sigma_hat": 1.25e-4}}            # la mitad del paso de la convergencia
LINEAR_ARM = {"model": {"amplitude_representation": "linear"}, "clock": {}}         # el paso de la base, en amplitudes
ADDITIONAL_ARMS_ALWAYS = ["amplitudes_lineales"]
ADDITIONAL_ARMS_CONDITIONAL = ["convergencia_h4"]
ADDITIONAL_GATES = {
    "source": "acta del autor del 18-dic, §2 («Elijo la opción C ampliada»), docs/decisiones_autor_2026-12-18.md",
    "effect": "solo pueden dar INDETERMINADO: la letra de cada δ₀ es la de la regla de R6, leída de la base como en R6, o "
              "INDETERMINADO si falla alguna de estas puertas. Ninguna puede cambiar ni mejorar una letra A, B o C",
    "applies_to": "la celda de cada δ₀ de cada ley que se corre: su base (h), su convergencia (h/2) y, si hace falta, h/4",
    "refined_run_valid": "la corrida con el paso a la mitad, y la de h/4 si se corre, pasa las seis puertas propias de R6: fin "
                         "sin divergencia ni subdesbordamiento, monotonía, identidad S = f, gatillo como autovalor mínimo, "
                         "jerarquía y estado final",
    "collapse_sequence": "h y h/2 dan los mismos colapsos, en el mismo orden en σ̂; las apariciones y las desapariciones se "
                         "registran aparte",
    "event_order": "el orden en σ̂ de los gatillos y las habilitaciones es el mismo con h y con h/2; si cambia, hay ambigüedad",
    "classification": "h y h/2 dan la misma lectura de la regla: la misma letra y el mismo número de cocientes en [7, 14]",
    "ratio_rel": 1e-4,
    "ratio_stability": "cada cociente S_{k+1}/S_k cambia ≤ ratio_rel en valor relativo entre h y h/2: la tolerancia que la "
                       "regla ya aplica a los S, aplicada a la magnitud de la que se lee la letra",
    "edge_separation_K": 2.0,
    "edge_separation": "cada cociente de la base dista de los dos bordes de [7, 14] al menos K·|ρ(h) − ρ(h/2)|",
    "refinement_h4": {
        "arm": "convergencia_h4", **H4_ARM,
        "when": "solo si hay ambigüedad: la refinada es válida y da los mismos colapsos, pero falla la clasificación, la "
                "estabilidad de los cocientes, la separación del borde o el orden de los eventos",
        "class_change": "si h y h/2 clasifican distinto, la celda es INDETERMINADO: ninguna puerta puede cambiar la letra que la "
                        "regla lee de la base. h/4 se corre igual y su lectura se publica sin letra",
        "resolves_if": "h/4 pasa sus propias puertas y el control de subdesbordamiento, da los mismos colapsos y el mismo orden "
                       "de eventos que h/2 y la misma lectura que la base, cada S de gatillo cambia ≤ convergence_rel y cada "
                       "cociente ≤ ratio_rel entre h/2 y h/4, y cada cociente de h/4 dista de los bordes ≥ "
                       "K·|ρ(h/2) − ρ(h/4)|. La letra sigue siendo la de la base",
        "otherwise": "INDETERMINADO",
    },
    "underflow_log": "la base, h/2 y h/4 se integran en logaritmos (amplitude_representation = 'log') y registran el suelo de "
                     "las amplitudes; ninguna dirección sembrada se pierde (ln q̂_k finito en todo el recorrido). Se publica "
                     "el mínimo de ln q̂_k y si baja del menor flotante normal (ln 2.2e-308 ≈ −708.4)",
    "representations": {
        "arm": "amplitudes_lineales", **LINEAR_ARM,
        "usable": "la corrida lineal es numéricamente utilizable si termina, pasa las seis puertas propias de R6, no lleva "
                  "ninguna dirección sembrada a cero y ninguna amplitud sembrada baja del menor flotante normal",
        "agreement": "si lo es, lineal y logarítmica dan los mismos colapsos y la misma lectura, cada S de gatillo cambia ≤ "
                     "convergence_rel y cada cociente ≤ ratio_rel; si no lo es, la comparación no se aplica y se publica "
                     "por qué",
    },
}

LAWS_TO_FREEZE = ("cadena", "marginalidad")      # instrucción del autor del 3-dic: (ii) y (iii); la (i), aplazada
ZERO_WEIGHT_READING = "C"                        # instrucción del autor del 3-dic: C por construcción, sin peso artificial
DEFERRED_LAWS = {"herencia": "aplazada a una ronda propia hasta recuperar su definición original (el cálculo «herencia ḡ» "
                             "del Proyecto); no se inventan x_k, ḡ ni la conversión a pesos. Si la recupera, su rejilla de δ₀ "
                             "debe declararse sabiendo que 1/√δ₀ = 10 en δ₀ = 0.01"}
TEST_LETTER_ORDER = ["A", "B", "INDETERMINADO", "C"]     # la mejor de las leyes congeladas

PLAN = ("«Plan de pruebas para Claude Code: de los avances a las hipótesis del MCMC» (29-nov-2026, con los añadidos del "
        "30-nov y del 2-dic), PR-4 clock/cascade-close-and-blind-lambda: T-CASC-1 (H-CASC-1)")
PLAN_TEXT = [
    "Prueba ciega de λ. Misma regla de letras que R6 (cocientes de gatillos en [7, 14]), con pesos que no contienen el 10. "
    "Tres leyes, congeladas antes de correr: (i) tensiones por herencia en cadena, η_(k+1) = ḡ·√δ₀·x_k con ḡ declarado; "
    "(ii) dimensiones de la Cadena de Álgebras (2, 4, 8, 16); (iii) marginalidad del séxtico por dimensión (Prop. H.1).",
    "Expectativa E13, escrita antes. C en las tres: la Cadena duplica (razón 2) y la marginalidad sugiere 4:2:0.",
    "Qué alimenta. Con C en las tres, la v36 declara la Década postulado del Axioma 5, y la decisión 7 queda como "
    "hipótesis sin derivar. Una A en alguna sería la primera derivación candidata de λ.",
]

DECIDED = [
    "Leyes que se congelan: (ii) y (iii). La (i) queda aplazada hasta recuperar su definición original (instrucción del autor "
    "del 3-dic).",
    "Sector de peso cero de la ley (iii): C por construcción, sin corrida y sin añadir un peso artificial (instrucción del "
    "autor del 3-dic). Con W_3 = 0 la dirección q_3 es plana y no hay tercer gatillo: es la cláusula «menos de tres colapsos "
    "completos» de la regla.",
    "Opción C ampliada (acta del autor del 18-dic, §2): «Autorizo revisar el borrador de T-CASC-1 incorporando las dos "
    "puertas numéricas adicionales de la opción B y la comprobación independiente de la opción C.» Las puertas solo pueden "
    "dar INDETERMINADO; la regla de R6 se copia sin tocar y los resultados históricos de R6 no cambian.",
]

REVIEW_POINTS = [
    "Ley (ii), correspondencia: (V0D, V1D, V2D, V3D) ↔ C(1,0), C(2,0), C(3,0), C(4,0), de dimensión 2, 4, 8 y 16, con "
    "pesos proporcionales a la dimensión. La alternativa, la forma de la decisión 7 con razón 2, da (1/8, 1/4, 1/2, 1/8) y "
    "los mismos cocientes nominales (3 y 7/3); solo cambia el peso residual de V3D.",
    "Ley (iii), correspondencia: la Prop. H.1 da 4:2:0 para V1D, V2D y V3D; el 6 de V0D sale de la misma fórmula con "
    "d = 0. Con otra elección para el Basal cambian los umbrales nominales, no la ausencia del tercer colapso.",
    "Agregación: la letra de T-CASC-1 es la mejor de las dos leyes congeladas (una A en alguna, como dice el plan). Dos "
    "leyes son dos oportunidades; queda declarado aquí y no se corrige.",
    "Sin brazos de sensibilidad: las leyes no tienen λ, y el barrido de la compuerta (θ_g y Δ_g) ya está publicado en R6. "
    "Si el autor lo quiere, se añade antes de congelar.",
    "Puertas del 18-dic, tolerancias: ratio_rel = 1e-4 (la convergence_rel de R6 aplicada a los cocientes) y separación del "
    "borde K = 2 (la misma K que la regla de T-CONV-2 del 17-dic). Son elecciones de esta sesión, declaradas antes de "
    "correr nada.",
    "Puertas del 18-dic, cambio de clasificación: si h y h/2 leen distinto, la celda es INDETERMINADO aunque h/4 coincida con "
    "una de las dos. A diferencia de T-CONV-2, donde h/4 puede adoptarse, aquí la letra se lee de la base (regla de R6) y una "
    "puerta añadida no puede cambiarla. h/4 se corre igual y su lectura se publica sin letra.",
    "Puertas del 18-dic, h/4 condicional: solo se corre cuando h y h/2 son ambiguos (lectura, cocientes, borde u orden de "
    "eventos), como en T-CONV-2. Con h/4 siempre, el coste sería unas siete veces el de la base por celda.",
    "Puertas del 18-dic, representaciones: la comparación con amplitudes es vinculante cuando la representación lineal es "
    "utilizable. En R6 lo fue en δ₀ = 0.003 y 0.01, no en 0.0554 (comprobación del integrador independiente).",
    "Integrador independiente: DOP853 y RK45 sobre el modelo reescrito desde las formas declaradas; Radau y LSODA fallan en "
    "la apertura rápida de V2D y se declaran. Es una comprobación del instrumento sobre R6, no de las leyes.",
]

WHAT_THIS_CANNOT_DECIDE = [
    "la Década como ley física: una A sería una derivación candidata de λ dentro del modelo efectivo de R6, con su compuerta "
    "postulada y sus dos números elegidos, no una derivación de la Década desde la Unidad Dual",
    "que un parámetro de orden q_k sea una dimensión espacial (decisión 5 del autor)",
    "si el colapso es nucleado o espinodal (R7, espera la D-5)",
    "nada observable: recorrido interno del reloj (E8)",
]


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def scope_note() -> str | None:
    """La nota matemática del punto 3 de la orden de continuación del 5-dic, leída literalmente. Es una observación de
    alcance: va en el documento y en los registros, NO en el JSON del borrador, cuyo sha256 no cambia (la ley, los pesos,
    los criterios y la lectura C del peso cero quedan como están)."""
    if not ORDER_5DIC.exists():
        return None
    line = next(ln for ln in ORDER_5DIC.read_text(encoding="utf-8").splitlines() if ln.startswith("3. T-CASC-1:"))
    return line.split("añadir nota matemática: ", 1)[1]


def r6_frozen() -> dict:
    """La preinscripción congelada de la ronda 2 de R6, comprobada por su sha256."""
    p = R6_DIR / "preregistration.json"
    if not p.exists() or _sha(p) != R6_PREREG_SHA:
        raise SystemExit("FALLO CERRADO: la preinscripción de la ronda 2 de R6 no es la congelada (629cf13a…)")
    return json.loads(p.read_text(encoding="utf-8"))


def r6_module():
    """El guion de R6, para usar su misma función de celda (`_cell`) y su peor letra (`_worst`)."""
    spec = importlib.util.spec_from_file_location("run_enabling_cascade_for_blind_lambda", R6_SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def blind_base(r6: dict) -> dict:
    """La base del modelo de la ronda 2 de R6 sin λ: el reparto lo pone cada ley."""
    return {k: v for k, v in r6["declared"]["base"].items() if k != "lam_scale"}


def arm_names(r6: dict) -> list:
    D = r6["declared"]
    return list(D["letter_arms"]) + list(D["gate_arms"]) + list(D["control_arms"])


def law_arms(r6: dict, shares) -> dict:
    """Los brazos de R6 (letra, puerta y controles) con el reparto de una ley; pesos_iguales conserva su 1:1:1:1."""
    out = {}
    for name in arm_names(r6):
        arm = r6["declared"]["arms"][name]
        model = dict(arm["model"])
        model.setdefault("shares", [float(s) for s in shares])
        out[name] = {"model": model, "clock": dict(arm["clock"])}
    return out


def extra_arms(shares) -> dict:
    """Los dos brazos que añade la revisión del 18-dic, con el reparto de la ley: amplitudes lineales (siempre) y h/4 (solo
    si hay ambigüedad)."""
    s = [float(x) for x in shares]
    return {"amplitudes_lineales": {"model": {**LINEAR_ARM["model"], "shares": s}, "clock": dict(LINEAR_ARM["clock"])},
            "convergencia_h4": {"model": {**H4_ARM["model"], "shares": s}, "clock": dict(H4_ARM["clock"])}}


def r6_runs_manifest() -> dict:
    """Huella de los resultados históricos de la ronda 2 de R6 (preinscripción, análisis y corridas): si cambia un byte,
    el borrador regenerado deja de coincidir y la congelación falla cerrada."""
    files = [R6_DIR / "preregistration.json", R6_DIR / "analysis.json"] + sorted((R6_DIR / "runs").glob("*.json"))
    lines = "".join(f"{_rel(p)} {_sha(p)}\n" for p in files)
    return {"n_files": len(files), "sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest()}


# ------------------------------------------------------------------ puertas del 18-dic (solo INDETERMINADO)
def run_gates(R6, R: dict, d0: float, rec: dict) -> dict:
    """Las seis puertas propias de R6 aplicadas a una corrida cualquiera: la función de celda de R6 con esa corrida como
    base. La de convergencia se quita: compararía la corrida consigo misma."""
    def load(_dd, name):
        return rec if name in ("base", "convergencia") else None
    return {k: v for k, v in R6._cell(d0, R, load)["gates"].items() if k != "convergence"}


def collapse_order(rec: dict) -> list:
    return [c["kind"] for c in sorted(rec["collapses"], key=lambda c: c["sigma_hat"])]


def event_order(rec: dict) -> list:
    return [e["kind"] for e in sorted(rec["events"], key=lambda e: e["sigma_hat"])]


def reading(S_triggers, R: dict) -> list:
    L = cascade_letter(S_triggers, R)
    return [L["letter"], L["n_in_interval"]]


def max_rel(a, b) -> float | None:
    """Mayor cambio relativo de a respecto de b; None si no tienen la misma longitud."""
    if len(a) != len(b):
        return None
    return max((abs(x - y) / abs(y) for x, y in zip(a, b)), default=0.0)


def edge_margins(ratios, ref_ratios, interval, K: float) -> dict:
    """Separación de cada cociente respecto de los dos bordes de la ventana frente a K veces su error estimado
    |ρ − ρ_ref|. Con distinto número de cocientes no hay estimación y no pasa."""
    lo, hi = interval
    if len(ratios) != len(ref_ratios):
        return {"ok": False, "rows": [], "note": "distinto número de cocientes"}
    rows = [{"ratio": x, "error": abs(x - y), "separation": min(abs(x - lo), abs(x - hi)),
             "ok": bool(min(abs(x - lo), abs(x - hi)) >= K * abs(x - y))} for x, y in zip(ratios, ref_ratios)]
    return {"ok": all(r["ok"] for r in rows), "rows": rows}


def log_floor_ok(rec: dict) -> bool:
    """Control de subdesbordamiento: la corrida se integró en logaritmos, registra el suelo de las amplitudes y ninguna
    dirección sembrada se perdió. Sin registro del suelo, falla cerrado."""
    floor = rec.get("amplitude_floor")
    if rec.get("amplitude_representation") != "log" or not floor:
        return False
    return all(f["ln_q_min"] is not None and not f["reached_zero"] for f in floor if f["seeded"])


def representation_check(R6, R: dict, X: dict, d0: float, base: dict, lin: dict | None) -> dict:
    """Amplitudes frente a logaritmos, cuando la representación lineal es numéricamente utilizable."""
    if lin is None:
        return {"pass": False, "applicable": None, "reason": "falta la corrida con amplitudes lineales"}
    floor = lin.get("amplitude_floor")
    if lin.get("amplitude_representation") != "linear" or not floor:
        return {"pass": False, "applicable": None,
                "reason": "la corrida de comparación no es la lineal declarada o no registra el suelo de las amplitudes"}
    gates = run_gates(R6, R, d0, lin)
    seeded = [f for f in floor if f["seeded"]]
    usable = bool(lin["finished"] and not lin["underflow_modes"] and all(gates.values())
                  and not any(f["reached_zero"] or f["below_normal_float"] for f in seeded))
    out = {"applicable": usable, "linear_gates": gates, "linear_floor": floor, "linear_stop_reason": lin["stop_reason"]}
    if not usable:
        return {**out, "pass": True, "reason": "no aplicable: la representación lineal no es numéricamente utilizable"}
    dS, dr = max_rel(lin["S_triggers"], base["S_triggers"]), max_rel(lin["ratios"], base["ratios"])
    same = collapse_order(lin) == collapse_order(base) and reading(lin["S_triggers"], R) == reading(base["S_triggers"], R)
    ok = bool(same and dS is not None and dS <= R["gates"]["convergence_rel"] and dr is not None and dr <= X["ratio_rel"])
    return {**out, "pass": ok, "S_rel_change": dS, "ratio_rel_change": dr, "same_collapses_and_reading": same}


def additional_gates(R6, R: dict, X: dict, d0: float, load) -> dict:
    """Las puertas del 18-dic en un δ₀. Devuelve las puertas (todas tienen que pasar), el detalle, si hace falta h/4 (se
    decide con h y h/2 solamente) y el desenlace de la estabilidad frente a la ventana."""
    base, h2, h4, lin = (load(d0, n) for n in ("base", "convergencia", "convergencia_h4", "amplitudes_lineales"))
    out = {"delta0": d0, "gates": {}, "detail": {}, "needs_h4": False, "outcome": None}
    g, det = out["gates"], out["detail"]
    if base is None or h2 is None:
        g["runs_present"] = False
        out["outcome"] = "faltan la base o la convergencia"
        return out
    tol_S, tol_r, K, interval = R["gates"]["convergence_rel"], X["ratio_rel"], X["edge_separation_K"], R["A_interval"]
    # validez completa de la refinada
    v2 = run_gates(R6, R, d0, h2)
    g["refined_h2_valid"] = all(v2.values())
    det["refined_h2_gates"] = v2
    # colapsos: secuencia y orden; apariciones y desapariciones aparte
    cb, c2 = collapse_order(base), collapse_order(h2)
    det["collapses"] = {"h": cb, "h2": c2, "appeared_h2": [k for k in c2 if k not in cb],
                        "disappeared_h2": [k for k in cb if k not in c2]}
    g["collapse_sequence_h2"] = cb == c2
    # subdesbordamiento con variables logarítmicas
    det["amplitude_floor"] = {"h": base.get("amplitude_floor"), "h2": h2.get("amplitude_floor")}
    g["underflow_log"] = log_floor_ok(base) and log_floor_ok(h2)
    # amplitudes frente a logaritmos
    det["representations"] = representation_check(R6, R, X, d0, base, lin)
    g["representations"] = det["representations"]["pass"]
    # estabilidad frente a la ventana con h y h/2
    same_reading = reading(base["S_triggers"], R) == reading(h2["S_triggers"], R)
    d_ratio = max_rel(base["ratios"], h2["ratios"])
    edge = edge_margins(base["ratios"], h2["ratios"], interval, K)
    order_same = event_order(base) == event_order(h2)
    det["h_vs_h2"] = {"reading_h": reading(base["S_triggers"], R), "reading_h2": reading(h2["S_triggers"], R),
                      "ratio_rel_change": d_ratio, "edge": edge, "event_order_h": event_order(base),
                      "event_order_h2": event_order(h2), "event_order_same": order_same}
    ambiguous = not (same_reading and d_ratio is not None and d_ratio <= tol_r and edge["ok"] and order_same)
    if not ambiguous:
        g["window_stability"], out["outcome"] = True, "estable_h2"
    elif not (g["refined_h2_valid"] and g["collapse_sequence_h2"]):
        g["window_stability"], out["outcome"] = False, "refinada_no_valida"
    else:
        out["needs_h4"] = True
        if not same_reading:
            g["window_stability"], out["outcome"] = False, "clasificacion_cambia_con_h2"
            if h4 is not None:
                det["h4_reading_without_letter"] = reading(h4["S_triggers"], R)
        elif h4 is None:
            g["window_stability"], out["outcome"] = False, "falta_h4"
        else:
            v4 = run_gates(R6, R, d0, h4)
            dS4, dr4 = max_rel(h4["S_triggers"], h2["S_triggers"]), max_rel(h4["ratios"], h2["ratios"])
            edge4 = edge_margins(h4["ratios"], h2["ratios"], interval, K)
            checks = {"refined_h4_valid": all(v4.values()), "underflow_log_h4": log_floor_ok(h4),
                      "collapses_same": collapse_order(h4) == c2, "event_order_same": event_order(h4) == event_order(h2),
                      "same_reading": reading(h4["S_triggers"], R) == reading(base["S_triggers"], R),
                      "S_stable": dS4 is not None and dS4 <= tol_S, "ratio_stable": dr4 is not None and dr4 <= tol_r,
                      "edge": edge4["ok"]}
            det["h4"] = {**checks, "gates": v4, "S_rel_change_h2_h4": dS4, "ratio_rel_change_h2_h4": dr4, "edge_detail": edge4}
            g["window_stability"] = all(checks.values())
            out["outcome"] = "estable_h4" if g["window_stability"] else "ambiguedad_no_resuelta_h4"
    return out


def cell_with_additional_gates(R6, R: dict, X: dict, d0: float, load) -> dict:
    """La celda de R6 (su función, sin tocar) y, encima, las puertas del 18-dic: solo pueden llevarla a INDETERMINADO."""
    cell = R6._cell(d0, R, load)
    xg = additional_gates(R6, R, X, d0, load)
    failed = [k for k, v in xg["gates"].items() if not v]
    if not failed:
        return {**cell, "letter_r6_rule": cell["letter"], "additional_gates": xg}
    reasons = ([cell["reason"]] if cell["letter"] == "INDETERMINADO" else []) + [f"puerta del 18-dic {k}" for k in failed]
    return {**cell, "letter_r6_rule": cell["letter"], "letter": "INDETERMINADO", "reason": "; ".join(reasons),
            "additional_gates": xg}


def integrator_reference() -> dict | None:
    """La comprobación del integrador independiente sobre R6 (previa a congelar), citada por su sha256 y su veredicto."""
    if not INTEGRATOR_CHECK.exists():
        return None
    doc = json.loads(INTEGRATOR_CHECK.read_text(encoding="utf-8"))
    diffs = [r[k]["S_triggers_rel_diff"] for c in doc["cells"] for r in c["methods"].values()
             for k in ("vs_base", "vs_convergencia")]
    return {"script": "scripts/check_t_casc_1_integrator.py", "file": _rel(INTEGRATOR_CHECK), "sha256": _sha(INTEGRATOR_CHECK),
            "all_pass": bool(doc["all_pass"]), "methods": doc["methods"], "rtol": doc["rtol"],
            "max_S_triggers_rel_diff_vs_r6": None if None in diffs else max(diffs),
            "representations_usable_at": doc["representations_usable_at"],
            "reading": "comprobación del instrumento sobre las corridas públicas de R6 con el λ del canon; no corre ninguna ley"}


def expectation(laws: dict) -> dict:
    """La expectativa (E13), escrita antes de congelar, con la aritmética de los umbrales nominales."""
    c, m = laws["cadena"], laws["marginalidad"]
    text = (
        "C en las dos leyes que se congelan. Cadena (2, 4, 8, 16): umbrales nominales "
        f"{', '.join(f'{x:.3f}' for x in c['nominal_thresholds'])} y cocientes {', '.join(f'{x:.2f}' for x in c['nominal_ratios'])}, "
        "lejos de [7, 14]: la Cadena duplica. En R6 los gatillos medidos se apartaron de los cocientes nominales un 3 % como "
        "mucho (11.24–11.30 y 10.12 frente a 11 y 10.09), así que la C solo cambiaría si el reloj completo se alejara del "
        "reparto mucho más que allí. Marginalidad (6, 4, 2, 0): V3D pesa cero y no hay tercer colapso posible; los dos primeros "
        f"cocientes nominales son {', '.join(f'{x:.2f}' for x in m['nominal_ratios'])}: es C por construcción, sin corrida. "
        "La herencia queda aplazada y no tiene expectativa. Lo que puede fallar y añadiría contenido son las puertas y los "
        "controles de la Cadena (el Basal pesa 6.7 % con ella, frente al 0.9 % de R6): un INDETERMINADO sería el resultado "
        "con contenido. Una A sería la primera derivación candidata de λ.")
    return {"text": text, "nominal": {k: {"nominal_thresholds": v.get("nominal_thresholds"), "nominal_ratios": v.get("nominal_ratios")}
                                      for k, v in laws.items()},
            "scale_law_reference_lambda_10": W.scale_law_reference(10.0)}


def build_draft() -> dict:
    """El borrador, determinista (sin fechas): un test exige que el del disco coincida con el regenerado."""
    r6 = r6_frozen()
    laws = W.laws()
    a6 = json.loads((R6_DIR / "analysis.json").read_text(encoding="utf-8"))
    runnable = {k: v for k, v in laws.items() if v["shares"] is not None and v["runnable"]}
    return {
        "title": "Prueba ciega de λ: la cascada de habilitación de R6 con pesos de leyes sin el 10 (T-CASC-1)",
        "status": "BORRADOR para la revisión del autor (versión del 18-dic, opción C ampliada): sin congelar y sin ninguna "
                  "corrida de las leyes",
        "revision_2026_12_18": {
            "acta": {"file": _rel(ACTA_2026_12_18), "sha256": _sha(ACTA_2026_12_18)},
            "author_text": next(ln[2:] for ln in ACTA_2026_12_18.read_text(encoding="utf-8").splitlines()
                                if ln.startswith("> Autorizo revisar el borrador de T-CASC-1")),
            "supersedes": DRAFT_HISTORY,
            "what_changes": [
                "se añaden las puertas del bloque additional_gates_2026_12_18, que solo pueden dar INDETERMINADO",
                "se añaden dos brazos por ley: amplitudes_lineales (siempre) y convergencia_h4 (solo si hay ambigüedad)",
                "cada corrida registra el suelo de las amplitudes (amplitude_floor), que el núcleo calcula sin cambiar la dinámica",
                "la congelación exige además la comprobación del integrador independiente sobre R6 con all_pass = true",
                "la prohibición rules_identical_to_r6 pasa a r6_rules_verbatim más additional_gates_only_indeterminate: la "
                "regla de R6 se copia byte a byte y lo añadido está aparte",
            ],
            "what_does_not_change": [
                "la pregunta, las leyes, sus pesos, las leyes que se congelan y la lectura C del peso cero",
                "la regla de letras de R6 (bloque rules, idéntico al congelado), sus brazos, la rejilla de δ₀ y la base",
                "la agregación: la peor sobre δ₀ por ley y la mejor de las leyes congeladas",
                "la expectativa E13 y las consecuencias declaradas antes",
                "los resultados históricos de R6 (huella r6_reference.runs_manifest)",
            ],
            "approval_of_previous_draft": "el autor no llegó a aprobar 5a277fe0…: eligió la opción C ampliada antes",
            "freeze": "el autor aprueba el sha256 de este borrador en docs/aprobacion_autor_t_casc_1.md; hasta entonces no se "
                      "congela ni se corre ninguna ley",
        },
        "author_instruction": {"file": _rel(INSTRUCTION), "sha256": _sha(INSTRUCTION),
                               "pr4": next(ln[2:] for ln in INSTRUCTION.read_text(encoding="utf-8").splitlines()
                                           if ln.startswith("> **PR-4:**"))},
        "hypothesis": "H-CASC-1", "test_id": "T-CASC-1", "ordered_by": PLAN, "plan_text": PLAN_TEXT,
        "question": "Con el instrumento, las puertas, los controles y la regla de letras de la ronda 2 de R6, y los pesos del "
                    "Basal y de las tres direcciones latentes dados por una ley que no contiene el 10, ¿hay tres colapsos "
                    "completos, en orden, con los dos cocientes de gatillos en [7, 14] en los tres δ₀?",
        "r6_reference": {
            "dir": f"results/{R6_DIR.name}", "preregistration_sha256": R6_PREREG_SHA,
            "analysis_sha256": _sha(R6_DIR / "analysis.json"), "letter_global": a6["letter_global"],
            "reading": "A no ciega, con λ = 10 calibrado; en la sensibilidad la A solo sale con λ entre 7 y 13. R6 no deriva λ",
            "reused": "la regla de letras, las puertas y sus tolerancias, los brazos de puerta y de control, la rejilla de δ₀, "
                      "la base del modelo (amplitudes en logaritmo) y la función de celda del análisis",
            "runs_manifest": r6_runs_manifest()},
        "declared": {
            "delta0_grid": r6["declared"]["delta0_grid"],
            "clock": r6["declared"]["clock"], "model": r6["declared"]["model"],
            "base": blind_base(r6), "base_clock": r6["declared"]["base_clock"],
            "weights": "W_k = 4·(profundidad nominal), respecto de la T₀ MEDIDA, con el reparto de cada ley (como R6)",
            "laws": laws, "laws_to_freeze": list(LAWS_TO_FREEZE), "deferred_laws": DEFERRED_LAWS,
            "zero_weight_reading": ZERO_WEIGHT_READING,
            "arms": {k: law_arms(r6, v["shares"]) for k, v in runnable.items()},
            "letter_arms": r6["declared"]["letter_arms"], "gate_arms": r6["declared"]["gate_arms"],
            "control_arms": r6["declared"]["control_arms"], "sensitivity_arms": [],
            "additional_arms": {k: extra_arms(v["shares"]) for k, v in runnable.items()},
            "additional_arms_always": ADDITIONAL_ARMS_ALWAYS, "additional_arms_conditional": ADDITIONAL_ARMS_CONDITIONAL,
        },
        "rules": r6["rules"],
        "additional_gates_2026_12_18": ADDITIONAL_GATES,
        "pre_freeze_checks": {"integrator": integrator_reference()},
        "aggregation": {
            "per_law": "letra por δ₀ con la regla de R6; la de cada ley es la peor sobre δ₀ (A < B < INDETERMINADO < C)",
            "additional_gates": "por δ₀, después de la regla de R6: si falla una puerta del 18-dic, la letra de ese δ₀ es "
                                "INDETERMINADO; nunca cambia de otro modo",
            "test_letter": "la de T-CASC-1 es la mejor de las leyes congeladas (A > B > INDETERMINADO > C)",
            "zero_weight_law": "una ley con un tramo de peso cero no se corre; su letra es la lectura que fije el autor antes de congelar",
            "r6_items_not_applicable": "sensitivity_without_letter, published_without_letter y no_letter_on_lambda describen los "
                                       "brazos de R6 y se copian sin tocar para que la regla sea la congelada byte a byte; aquí "
                                       "no hay brazos de sensibilidad ni λ"},
        "expectation_E13": expectation(laws),
        "consequences_declared_before": PLAN_TEXT[2],
        "decided": DECIDED,
        "review_points": REVIEW_POINTS,
        "what_this_cannot_decide": WHAT_THIS_CANNOT_DECIDE,
        "prohibitions": {"no_runs_before_freeze": True, "no_threshold_tuning": True, "default_clock_untouched": True,
                         "no_decade_in_weights": True, "r6_rules_verbatim": True, "additional_gates_only_indeterminate": True,
                         "r6_results_untouched": True},
        "freeze_requirements": [
            "la aprobación del autor en docs/aprobacion_autor_t_casc_1.md, citando el sha256 de este borrador",
            "ninguna corrida en el directorio de resultados",
            "la comprobación del integrador independiente sobre R6 con all_pass = true, citada aquí por su sha256",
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
    rev = doc.get("revision_2026_12_18")
    if rev:
        L += ["", "## Revisión del 18-dic: opción C ampliada", "",
              f"Acta: `{rev['acta']['file']}` (sha256 `{rev['acta']['sha256']}`). Texto del autor:", "", f"> {rev['author_text']}", "",
              "| versión | sha256 del borrador | nota |", "|---|---|---|"]
        L += [f"| {h['version']} | `{h['sha256']}` | {h['note']} |" for h in rev["supersedes"]]
        L += ["", "**Qué cambia:**", ""] + [f"- {x}" for x in rev["what_changes"]]
        L += ["", "**Qué no cambia:**", ""] + [f"- {x}" for x in rev["what_does_not_change"]]
        L += ["", f"- **Aprobación del borrador anterior**: {rev['approval_of_previous_draft']}.", f"- **Congelación**: {rev['freeze']}."]
    r = doc["r6_reference"]
    L += ["", "## Lo que se toma de R6", "",
          f"Ronda 2: `{r['dir']}`, preinscripción `{r['preregistration_sha256']}`, letra global {r['letter_global']} ({r['reading']}).",
          f"Se reutiliza: {r['reused']}."]
    if r.get("runs_manifest"):
        L += [f"Huella de los resultados históricos de la ronda 2 ({r['runs_manifest']['n_files']} archivos): "
              f"`{r['runs_manifest']['sha256']}`. Si cambia un byte, el borrador regenerado deja de coincidir."]
    L += ["", "## Las leyes", "",
          "| ley | estado | pesos (V0D, V1D, V2D, V3D) | umbrales nominales | cocientes nominales | se puede correr | fuente |",
          "|---|---|---|---|---|---|---|"]
    for k, v in D["laws"].items():
        w = "—" if v["weights"] is None else ", ".join(f"{x:g}" for x in v["weights"])
        th = "—" if v["shares"] is None else ", ".join(f"{x:.3f}" for x in v["nominal_thresholds"])
        ra = "—" if v["shares"] is None else ", ".join(f"{x:.2f}" for x in v["nominal_ratios"])
        run = "—" if v["shares"] is None else ("sí" if v["runnable"] else "no (un peso cero)")
        L.append(f"| {v['plan']} | {v['status']} | {w} | {th} | {ra} | {run} | {v['source']} |")
    ai = doc.get("author_instruction")
    L += ["", f"Leyes que se congelan: {', '.join(D['laws_to_freeze'])}. Lectura de un sector de peso cero: "
          f"{D['zero_weight_reading'] or 'PENDIENTE de la decisión del autor'}."]
    L += [f"- **aplazada, {k}**: {v}" for k, v in D.get("deferred_laws", {}).items()]
    if ai:
        L += ["", f"**Instrucción del autor del 3-dic** (`{ai['file']}`, sha256 `{ai['sha256']}`):", "", f"> {ai['pr4']}"]
    note = scope_note()
    if note:
        L += ["", f"**Nota de alcance de la ley (iii)** (orden de continuación del 5-dic, punto 3, `{_rel(ORDER_5DIC)}`). No forma "
              "parte del JSON ni cambia su sha256: la ley, los pesos, los criterios y la lectura C del peso cero quedan como "
              "están.", "", f"> {note}", "",
              "Una ponderación que conserve un peso positivo en V3D sería otra ley, en una ronda nueva declarada no ciega, y no "
              "una corrección de la (iii)."]
    L += ["", "## Declarado", "",
          f"- **delta0_grid**: {D['delta0_grid']}", f"- **clock**: {D['clock']}", f"- **model**: {D['model']}",
          f"- **base** (la de la ronda 2 de R6 sin λ): {json.dumps(D['base'], ensure_ascii=False)}",
          f"- **base_clock**: {json.dumps(D['base_clock'], ensure_ascii=False)}", f"- **weights**: {D['weights']}",
          f"- **brazos por ley**: {', '.join(D['letter_arms'] + D['gate_arms'] + D['control_arms'])} (los de R6, con el reparto "
          "de la ley; pesos_iguales conserva su 1:1:1:1); sin brazos de sensibilidad"]
    if D.get("additional_arms"):
        L += [f"- **brazos añadidos el 18-dic**: {', '.join(D['additional_arms_always'])} (siempre) y "
              f"{', '.join(D['additional_arms_conditional'])} (solo si hay ambigüedad); con el reparto de la ley: "
              f"{json.dumps(D['additional_arms'], ensure_ascii=False)}"]
    L += ["", "## Reglas (las de la ronda 2 de R6, sin tocar)", ""]
    for k, v in doc["rules"].items():
        if isinstance(v, dict):
            L += [f"- **{k}**:"] + [f"    - {kk}: {vv}" for kk, vv in v.items()]
        elif isinstance(v, list) and k != "A_interval":
            L += [f"- **{k}**:"] + [f"    - {x}" for x in v]
        else:
            L.append(f"- **{k}**: {v}")
    X = doc.get("additional_gates_2026_12_18")
    if X:
        L += ["", "## Puertas añadidas el 18-dic (solo pueden dar INDETERMINADO)", ""]
        for k, v in X.items():
            if isinstance(v, dict):
                L += [f"- **{k}**:"] + [f"    - {kk}: {vv}" for kk, vv in v.items()]
            else:
                L.append(f"- **{k}**: {v}")
    ig = (doc.get("pre_freeze_checks") or {}).get("integrator")
    if "pre_freeze_checks" in doc:
        L += ["", "## Comprobación previa a congelar: integrador independiente sobre R6", ""]
        L += (["FALTA: la congelación queda bloqueada hasta que exista y pase."] if ig is None else
              [f"`{ig['file']}` (sha256 `{ig['sha256']}`, guion `{ig['script']}`): all_pass = {ig['all_pass']}; métodos "
               f"{', '.join(ig['methods'])} con rtol {ig['rtol']}; mayor diferencia relativa de los S de gatillo frente a las "
               f"corridas públicas de R6: {ig['max_S_triggers_rel_diff_vs_r6']:.1e}; representación lineal utilizable en "
               f"δ₀ = {', '.join(str(x) for x in ig['representations_usable_at'])}. {ig['reading']}."])
    L += ["", "## Agregación", ""] + [f"- **{k}**: {v}" for k, v in doc["aggregation"].items()]
    L += ["", "## Expectativa (E13, escrita antes de congelar)", "", doc["expectation_E13"]["text"], "",
          "## Consecuencias declaradas antes", "", doc["consequences_declared_before"], ""]
    if doc.get("decided"):
        L += ["## Decidido antes de congelar", ""] + [f"- {x}" for x in doc["decided"]] + [""]
    if not frozen:
        L += ["## Elecciones declaradas que conviene revisar", ""] + [f"{i}. {p}" for i, p in enumerate(doc["review_points"], 1)]
        L += ["", "## Para congelar", ""] + [f"- {x}" for x in doc["freeze_requirements"]]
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
    """Lo que impide congelar. Vacío = se puede congelar."""
    out = []
    if PREREG.exists():
        out.append(f"la preinscripción ya está congelada (sha256 {_sha(PREREG)})")
    if RUNS.exists() and any(RUNS.rglob("*.json")):
        out.append("hay corridas: la preinscripción se congela antes de correr")
    if not DRAFT.exists():
        out.append("falta el borrador")
    else:
        regenerated = json.dumps(build_draft(), ensure_ascii=False, indent=2) + "\n"
        if regenerated != DRAFT.read_text(encoding="utf-8"):
            out.append("el borrador del disco no es el que da el generador: el protocolo cambió tras escribirlo")
        if not APPROVAL.exists() or _sha(DRAFT) not in APPROVAL.read_text(encoding="utf-8"):
            out.append(f"falta la aprobación del autor ({_rel(APPROVAL)}) citando el sha256 del borrador")
    ig = integrator_reference()
    if ig is None or not ig["all_pass"]:
        out.append("falta la comprobación del integrador independiente sobre R6 con all_pass = true "
                   f"({_rel(INTEGRATOR_CHECK)}, scripts/check_t_casc_1_integrator.py)")
    laws = W.laws()
    pending = [k for k in LAWS_TO_FREEZE if laws[k]["status"] != "definida"]
    if pending:
        out.append(f"leyes pendientes de definición entre las que se congelan: {pending}")
    if any(laws[k]["shares"] is not None and not laws[k]["runnable"] for k in LAWS_TO_FREEZE) and ZERO_WEIGHT_READING is None:
        out.append("falta la lectura del autor para un sector de peso cero (ley iii)")
    return out


def cmd_prereg(_args=None) -> int:
    blockers = freeze_blockers()
    if blockers:
        raise SystemExit("FALLO CERRADO: " + "; ".join(blockers))
    doc = json.loads(DRAFT.read_text(encoding="utf-8"))
    doc.update({"status": "congelada", "frozen_utc": datetime.now(timezone.utc).isoformat(), "code_commit": _git_head(),
                "draft_sha256": _sha(DRAFT), "approval": {"file": str(_rel(APPROVAL)), "sha256": _sha(APPROVAL)}})
    PREREG.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sha = _sha(PREREG)
    (OUTDIR / "preregistration.md").write_text(render_md(doc, sha, frozen=True), encoding="utf-8")
    print(f"preinscripción congelada: {_rel(PREREG)} sha256 {sha}")
    return 0


def _load_prereg() -> tuple:
    if not PREREG.exists():
        raise SystemExit("FALLO CERRADO: falta la preinscripción congelada de la prueba ciega de λ")
    return json.loads(PREREG.read_text(encoding="utf-8")), _sha(PREREG)


def run_cell(R6, delta0: float, model: dict, clock: dict, base: dict, base_clock: dict, with_trajectory: bool = False) -> dict:
    """Una corrida con el instrumento de R6: la misma llamada y el mismo registro compacto que R6._run_cell, más el suelo de
    las amplitudes (control de subdesbordamiento del 18-dic), que el registro de R6 no conserva."""
    kw = {**base, **model}
    kw["seeds"] = tuple(kw["seeds"])
    if "shares" in kw:
        kw["shares"] = tuple(kw["shares"])
    t0 = time.time()
    r = run_cascade(delta0, clock_kwargs={**base_clock, **clock}, **kw)
    out = R6._compact(r, time.time() - t0, with_trajectory)
    out["amplitude_floor"] = r["amplitude_floor"]
    return out


def _loader(law: str, psha: str):
    def load(d0, name):
        p = RUNS / law / f"d{d0}_{name}.json"
        if not p.exists():
            return None
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("preregistration_sha256") != psha:
            raise SystemExit(f"FALLO CERRADO: {law}/{p.name} se corrió con otra preinscripción")
        return rec
    return load


def cmd_run(_args=None) -> int:
    pre, psha = _load_prereg()
    D, R, X = pre["declared"], pre["rules"], pre["additional_gates_2026_12_18"]
    R6 = r6_module()

    def run_one(law, d0, name, arm):
        path = RUNS / law / f"d{d0}_{name}.json"
        if path.exists():
            return
        rec = run_cell(R6, d0, arm["model"], arm["clock"], D["base"], D["base_clock"], with_trajectory=name in D["letter_arms"])
        rec.update({"law": law, "arm": name, "preregistration_sha256": psha, "code_commit": _git_head()})
        path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  {law}/{path.name}: {rec['n_collapses']} colapsos, cocientes {[round(x, 3) for x in rec['ratios']]}", flush=True)

    for law, arms in D["arms"].items():
        if law not in D["laws_to_freeze"]:
            continue
        extra = D["additional_arms"][law]
        (RUNS / law).mkdir(parents=True, exist_ok=True)
        for d0 in D["delta0_grid"]:
            for name, arm in arms.items():
                run_one(law, d0, name, arm)
            for name in D["additional_arms_always"]:
                run_one(law, d0, name, extra[name])
            # refinamiento adicional solo si hay ambigüedad, decidido con h y h/2 por la regla congelada
            if additional_gates(R6, R, X, d0, _loader(law, psha))["needs_h4"]:
                for name in D["additional_arms_conditional"]:
                    run_one(law, d0, name, extra[name])
    return 0


def law_cells(R6, rules: dict, grid: list, load, additional: dict | None = None) -> tuple:
    """Las celdas de una ley con la función de celda de R6 y su letra (la peor sobre δ₀). Con `additional` (el bloque de
    puertas del 18-dic de la preinscripción), cada celda pasa además por esas puertas, que solo pueden dar INDETERMINADO."""
    cells = [R6._cell(d0, rules, load) if additional is None else cell_with_additional_gates(R6, rules, additional, d0, load)
             for d0 in grid]
    return cells, R6._worst([c["letter"] for c in cells])


def best_letter(letters: list) -> str:
    return min(letters, key=TEST_LETTER_ORDER.index)


def cmd_analyze(_args=None) -> int:
    pre, psha = _load_prereg()
    D, R = pre["declared"], pre["rules"]
    R6 = r6_module()
    by_law, cells_by_law = {}, {}
    for law in D["laws_to_freeze"]:
        if law not in D["arms"]:
            by_law[law] = D["zero_weight_reading"]
            cells_by_law[law] = {"note": "ley con un tramo de peso cero: no se corre; letra por la lectura fijada antes de congelar"}
            continue

        cells, letter = law_cells(R6, R, D["delta0_grid"], _loader(law, psha), pre["additional_gates_2026_12_18"])
        by_law[law], cells_by_law[law] = letter, cells
    letter = best_letter(list(by_law.values()))
    doc = {"test_id": "T-CASC-1", "prereg_sha256": psha, "code_commit": _git_head(),
           "analyzed_utc": datetime.now(timezone.utc).isoformat(), "letter": letter, "letters_by_law": by_law,
           "cells_by_law": cells_by_law,
           "reading": "comprobación interna (E8): una A sería la primera derivación candidata de λ dentro del modelo efectivo de "
                      "R6; con C en todas, la Década queda como postulado y la decisión 7 como hipótesis sin derivar"}
    (OUTDIR / "analysis.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"T-CASC-1: {letter}; por ley: {by_law}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("draft", "prereg", "run", "analyze"):
        sub.add_parser(c)
    args = ap.parse_args(argv)
    t0 = time.time()
    rc = {"draft": cmd_draft, "prereg": cmd_prereg, "run": cmd_run, "analyze": cmd_analyze}[args.cmd](args)
    if args.cmd in ("run", "analyze"):
        print(f"({time.time() - t0:.1f} s)")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
