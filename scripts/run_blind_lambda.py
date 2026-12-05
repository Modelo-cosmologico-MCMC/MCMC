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

ESTADO. Borrador para la revisión del autor, versión del 3-dic (docs/instruccion_autor_2026-12-03.md): se preparan para
congelar las leyes (ii) y (iii); la (i) queda aplazada hasta recuperar su definición original, y el peso cero de V3D en la
(iii) se lee C por construcción, sin peso artificial. `prereg` falla cerrado sin la aprobación del autor citando el sha256
del borrador. Ninguna ley se ha corrido.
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
    return {
        "title": "Prueba ciega de λ: la cascada de habilitación de R6 con pesos de leyes sin el 10 (T-CASC-1)",
        "status": "BORRADOR para la revisión del autor (versión del 3-dic): sin congelar y sin ninguna corrida de las leyes",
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
                      "la base del modelo (amplitudes en logaritmo) y la función de celda del análisis"},
        "declared": {
            "delta0_grid": r6["declared"]["delta0_grid"],
            "clock": r6["declared"]["clock"], "model": r6["declared"]["model"],
            "base": blind_base(r6), "base_clock": r6["declared"]["base_clock"],
            "weights": "W_k = 4·(profundidad nominal), respecto de la T₀ MEDIDA, con el reparto de cada ley (como R6)",
            "laws": laws, "laws_to_freeze": list(LAWS_TO_FREEZE), "deferred_laws": DEFERRED_LAWS,
            "zero_weight_reading": ZERO_WEIGHT_READING,
            "arms": {k: law_arms(r6, v["shares"]) for k, v in laws.items() if v["shares"] is not None and v["runnable"]},
            "letter_arms": r6["declared"]["letter_arms"], "gate_arms": r6["declared"]["gate_arms"],
            "control_arms": r6["declared"]["control_arms"], "sensitivity_arms": [],
        },
        "rules": r6["rules"],
        "aggregation": {
            "per_law": "letra por δ₀ con la regla de R6; la de cada ley es la peor sobre δ₀ (A < B < INDETERMINADO < C)",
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
                         "no_decade_in_weights": True, "rules_identical_to_r6": True},
        "freeze_requirements": [
            "la aprobación del autor en docs/aprobacion_autor_t_casc_1.md, citando el sha256 de este borrador",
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
    r = doc["r6_reference"]
    L += ["", "## Lo que se toma de R6", "",
          f"Ronda 2: `{r['dir']}`, preinscripción `{r['preregistration_sha256']}`, letra global {r['letter_global']} ({r['reading']}).",
          f"Se reutiliza: {r['reused']}.", "", "## Las leyes", "",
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
          "de la ley; pesos_iguales conserva su 1:1:1:1); sin brazos de sensibilidad", "",
          "## Reglas (las de la ronda 2 de R6, sin tocar)", ""]
    for k, v in doc["rules"].items():
        if isinstance(v, dict):
            L += [f"- **{k}**:"] + [f"    - {kk}: {vv}" for kk, vv in v.items()]
        elif isinstance(v, list) and k != "A_interval":
            L += [f"- **{k}**:"] + [f"    - {x}" for x in v]
        else:
            L.append(f"- **{k}**: {v}")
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


def cmd_run(_args=None) -> int:
    pre, psha = _load_prereg()
    D = pre["declared"]
    R6 = r6_module()
    for law, arms in D["arms"].items():
        if law not in D["laws_to_freeze"]:
            continue
        (RUNS / law).mkdir(parents=True, exist_ok=True)
        for d0 in D["delta0_grid"]:
            for name, arm in arms.items():
                path = RUNS / law / f"d{d0}_{name}.json"
                if path.exists():
                    continue
                rec = R6._run_cell(d0, arm["model"], arm["clock"], D["base"], D["base_clock"],
                                   with_trajectory=name in D["letter_arms"])
                rec.update({"law": law, "arm": name, "preregistration_sha256": psha, "code_commit": _git_head()})
                path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
                print(f"  {law}/{path.name}: {rec['n_collapses']} colapsos, cocientes {[round(x, 3) for x in rec['ratios']]}",
                      flush=True)
    return 0


def law_cells(R6, rules: dict, grid: list, load) -> tuple:
    """Las celdas de una ley con la función de celda de R6 y su letra (la peor sobre δ₀)."""
    cells = [R6._cell(d0, rules, load) for d0 in grid]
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

        def load(d0, name, law=law):
            p = RUNS / law / f"d{d0}_{name}.json"
            if not p.exists():
                return None
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("preregistration_sha256") != psha:
                raise SystemExit(f"FALLO CERRADO: {law}/{p.name} se corrió con otra preinscripción")
            return rec

        cells, letter = law_cells(R6, R, D["delta0_grid"], load)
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
