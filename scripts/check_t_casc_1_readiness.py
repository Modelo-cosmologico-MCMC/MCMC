#!/usr/bin/env python
"""Preparación de T-CASC-1 sin alterar su carácter ciego. Solo lee el borrador: no lo escribe, no congela y no corre
ninguna ley.

    python scripts/check_t_casc_1_readiness.py [--out results/2026-12-18_t_casc_1_revision/readiness.json] [--skip-rerun]

Versión del 18-dic (acta del autor, docs/decisiones_autor_2026-12-18.md, §2: opción C ampliada). La del 17-dic
(paso 7 del orden del 17-dic) dejó su salida en results/2026-12-17_t_casc_1_preparacion/readiness.json, que no se toca.

Comprueba:
  1. Ceguera y candados. El borrador del disco es el que da el generador (sha256 esperado abajo), no hay corridas ni
     preinscripción congelada, la ronda 2 de R6 es la congelada (629cf13a…) y lo único que falta para congelar es la
     aprobación del autor.
  2. Correspondencias. La tabla del 17-dic (qué cubría la regla de R6 frente a la revisión de T-CONV-2) y la cobertura
     del 18-dic: dónde está cada punto que pidió el autor.
  3. Auditoría de las corridas PÚBLICAS de la ronda 2 de R6 (λ del canon, ya analizadas), como el 17-dic.
  4. Las corridas de R6 rehechas con el núcleo de hoy (base, convergencia y amplitudes lineales; λ del canon, nunca una
     ley de T-CASC-1), y sobre ellas las puertas del 18-dic: la letra de R6 no debe cambiar. No escribe en el directorio
     de R6. Dos comparaciones distintas:
     a. Núcleo anterior frente a núcleo de hoy, en este mismo entorno: el núcleo con que se corrieron los registros de la
        ronda 2 (su code_commit, leído de git) y el de hoy dan la misma salida completa de run_cascade, trayectoria
        incluida, bit a bit; la única clave nueva es el suelo de las amplitudes. Es la prueba de que el cambio del
        núcleo es aditivo. Requiere el historial de git.
     b. Corridas rehechas frente a registros históricos: idénticas bit a bit o, donde el entorno de aritmética cambia el
        último bit, a ≤ 4 ulp en relativo (REPRO_REL_TOL) y sin diferencias de estructura (número y tipo de eventos,
        colapsos, fin). Una corrida histórica que no terminó se informa y no se exige.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.enabling_cascade import cascade_letter  # noqa: E402

BLIND_SCRIPT = ROOT / "scripts" / "run_blind_lambda.py"
R6_ROUND1_DIR = ROOT / "results" / "2026-11-13_enabling_cascade"
EXPECTED_DRAFT_SHA = "1fe02631e4fe315f6f21f6c22332795937dc24026987bdee819590c72e023303"
APPROVAL_BLOCKER = "falta la aprobación del autor"
OUT = ROOT / "results" / "2026-12-18_t_casc_1_revision" / "readiness.json"
RERUN_ARMS = ("base", "convergencia", "amplitudes_lineales")
# reproducción de un registro histórico: el último bit puede cambiar con el entorno de aritmética (mismo código)
REPRO_REL_TOL = 4 * sys.float_info.epsilon
# celdas en que se corre el núcleo anterior frente al de hoy: la base y las amplitudes lineales (los dos caminos del
# integrador) y la convergencia a 0.0554 (la corrida cuyo registro difiere en el último bit de un σ̂)
PRE_CHANGE_CELLS = ((0.01, "base"), (0.01, "amplitudes_lineales"), (0.0554, "convergencia"))
# las cifras que deben salir idénticas al rehacer una corrida de R6
COMPARED = ("n_collapses", "n_triggers", "S_triggers", "ratios", "S_half_enabling", "steps", "finished", "stop_reason",
            "f_final", "S_final", "sigma_hat_final", "h_min_used", "underflow_modes")

# Puntos de la revisión del 17-dic de T-CONV-2 (acta del 17-dic, §1) frente a la regla de R6 que T-CASC-1 hereda sin tocar.
CORRESPONDENCE = [
    {"point": "1. Puertas vinculantes con INDETERMINADO", "covered": True,
     "how": "cualquier puerta o control obligatorio que falle da INDETERMINADO (regla de R6)"},
    {"point": "2. Estabilidad de la clasificación respecto a la ventana [7, 14]", "covered": False,
     "how": "la puerta de convergencia exige que cada S de gatillo cambie ≤ 1e-4 con el paso a la mitad, pero la letra se "
            "lee solo de la base: un cociente a menos de ~2e-4 de un borde podría clasificar distinto con h/2 sin que "
            "la regla lo detecte; no hay paso a h/4 ni separación exigida del borde"},
    {"point": "3. Protección frente a falsos negativos", "covered": True,
     "how": "con el paso a la mitad tiene que haber el mismo número de colapsos; si aparece o desaparece uno, la puerta "
            "de convergencia falla (INDETERMINADO). No se registran por separado apariciones y desapariciones"},
    {"point": "4. Validez de la corrida refinada", "covered": False,
     "how": "de la corrida con el paso a la mitad solo se comparan los S de gatillo; sus propias puertas (fin, "
            "monotonía, identidad, autovalor mínimo, jerarquía, estado final) no se comprueban"},
    {"point": "5. Integrador independiente", "covered": False,
     "how": "el descenso de la cascada no se ha comparado con un integrador adaptativo independiente"},
]

# Lo que pidió el autor el 18-dic (acta, §2, «Incluye:»), punto por punto, y dónde queda en el borrador nuevo.
COVERAGE_2026_12_18 = [
    {"item": "Estabilidad de clasificación en los extremos del intervalo [7,14].",
     "where": "additional_gates_2026_12_18: classification, edge_separation (K = 2) y refinement_h4"},
    {"item": "Comprobación de la validez completa de las corridas refinadas.",
     "where": "additional_gates_2026_12_18: refined_run_valid (las seis puertas de R6 en h/2 y en h/4)"},
    {"item": "Integrador independiente sobre los resultados públicos de R6.",
     "where": "pre_freeze_checks.integrator: scripts/check_t_casc_1_integrator.py, citado por su sha256 y exigido por prereg"},
    {"item": "Refinamiento adicional cuando exista ambigüedad.",
     "where": "additional_gates_2026_12_18: refinement_h4 (brazo convergencia_h4, condicional)"},
    {"item": "Detección de cambios de orden entre colapsos.",
     "where": "additional_gates_2026_12_18: collapse_sequence (con apariciones y desapariciones aparte) y event_order"},
    {"item": "Verificación de la estabilidad de los cocientes.",
     "where": "additional_gates_2026_12_18: ratio_stability (ratio_rel = 1e-4), también entre h/2 y h/4"},
    {"item": "Control de subdesbordamiento mediante las variables logarítmicas.",
     "where": "additional_gates_2026_12_18: underflow_log; el núcleo registra amplitude_floor (mínimo de ln q̂_k)"},
    {"item": "Comparación entre amplitudes y sus logaritmos cuando ambas representaciones sean numéricamente utilizables.",
     "where": "additional_gates_2026_12_18: representations (brazo amplitudes_lineales, siempre)"},
]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def blind_module():
    return _load(BLIND_SCRIPT, "run_blind_lambda_readiness")


def blindness(M) -> dict:
    """Candados y ceguera de T-CASC-1, con las funciones del propio guion."""
    runs = sorted(str(p.relative_to(M.RUNS)) for p in M.RUNS.rglob("*.json")) if M.RUNS.exists() else []
    blockers = M.freeze_blockers()
    sha = M._sha(M.DRAFT) if M.DRAFT.exists() else None
    try:
        M.r6_frozen()
        r6_ok = True
    except SystemExit:
        r6_ok = False
    only_approval = len(blockers) == 1 and blockers[0].startswith(APPROVAL_BLOCKER)
    return {"draft_sha256": sha, "draft_sha_is_expected": sha == EXPECTED_DRAFT_SHA,
            "previous_drafts": [h["sha256"] for h in M.DRAFT_HISTORY], "runs": runs,
            "prereg_frozen": M.PREREG.exists(), "r6_round2_prereg_ok": r6_ok, "freeze_blockers": blockers,
            "blind": not runs and not M.PREREG.exists(), "ready_except_author_approval": only_approval and r6_ok}


def refined_run_gates(R6, R: dict, d0: float, record: dict) -> dict:
    """Las puertas de R6 aplicadas a una corrida refinada (la función del borrador, run_gates)."""
    return blind_module().run_gates(R6, R, d0, record)


def window_margin(ratios, interval) -> float:
    """Separación relativa mínima de los cocientes respecto a los bordes de la ventana: min |ρ − borde|/borde."""
    lo, hi = interval
    return min(min(abs(x - lo) / lo, abs(x - hi) / hi) for x in ratios) if ratios else float("nan")


def classification_stable(base_S, refined_S, R: dict) -> bool:
    """¿Da la corrida refinada la misma lectura de la regla (letra y cocientes dentro) que la base?"""
    a, b = cascade_letter(base_S, R), cascade_letter(refined_S, R)
    return a["letter"] == b["letter"] and a["n_in_interval"] == b["n_in_interval"]


def audit_r6(M) -> dict:
    """Auditoría de las corridas públicas de la ronda 2 de R6 (ya analizadas): validez y clasificación de la corrida con
    el paso a la mitad, y separación de los bordes frente al error estimado."""
    r6 = M.r6_frozen()
    R = r6["rules"]
    R6 = M.r6_module()
    rows = []
    for d0 in r6["declared"]["delta0_grid"]:
        base = json.loads((M.R6_DIR / "runs" / f"d{d0}_base.json").read_text(encoding="utf-8"))
        conv = json.loads((M.R6_DIR / "runs" / f"d{d0}_convergencia.json").read_text(encoding="utf-8"))
        gates = M.run_gates(R6, R, d0, conv)
        err = max(abs(x - y) / abs(y) for x, y in zip(conv["S_triggers"], base["S_triggers"]))
        margin = window_margin(base["ratios"], R["A_interval"])
        rows.append({"delta0": d0, "ratios_base": base["ratios"], "ratios_refined": conv["ratios"],
                     "refined_run_gates": gates, "refined_run_valid": all(gates.values()),
                     "classification_stable": classification_stable(base["S_triggers"], conv["S_triggers"], R),
                     "convergence_rel_change": err, "window_margin_rel": margin,
                     "margin_over_error": margin / err if err > 0 else float("inf")})
    return {"source": f"results/{M.R6_DIR.name}", "prereg_sha256": M.R6_PREREG_SHA, "rows": rows,
            "all_refined_valid": all(r["refined_run_valid"] for r in rows),
            "all_classification_stable": all(r["classification_stable"] for r in rows),
            "min_window_margin_rel": min(r["window_margin_rel"] for r in rows)}


def historical_record(M, d0: float, arm: str) -> tuple:
    """La corrida histórica con la que se compara una corrida rehecha: las de la ronda 2 para base y convergencia; para
    amplitudes_lineales, la base de la ronda 1 (las dos rondas solo difieren en la representación de las amplitudes)."""
    p = (R6_ROUND1_DIR / "runs" / f"d{d0}_base.json") if arm == "amplitudes_lineales" else (M.R6_DIR / "runs" / f"d{d0}_{arm}.json")
    return p, json.loads(p.read_text(encoding="utf-8"))


def r6_arm(M, r6: dict, arm: str) -> dict:
    if arm == "amplitudes_lineales":
        return {"model": dict(M.LINEAR_ARM["model"]), "clock": dict(M.LINEAR_ARM["clock"])}
    return r6["declared"]["arms"][arm]


def _numbers(x):
    """Los números de un valor (escalar o lista anidada), en orden; None si no es numérico."""
    if x is None or isinstance(x, (bool, str)):
        return None
    if isinstance(x, (int, float)):
        return [float(x)]
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            f = _numbers(v)
            if f is None:
                return None
            out += f
        return out
    return None


def rel_diff(a, b):
    """Máxima diferencia relativa |a − b|/max(|a|, |b|) entre dos valores numéricos de la misma forma; None si difieren
    en tipo o en forma (diferencia de estructura)."""
    fa, fb = _numbers(a), _numbers(b)
    if fa is None or fb is None or len(fa) != len(fb):
        return None
    m = 0.0
    for x, y in zip(fa, fb):
        if x == y:
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            return math.inf
        m = max(m, abs(x - y) / max(abs(x), abs(y)))
    return m


def compare_numbers(new: dict, old: dict) -> dict:
    """Corrida rehecha frente a la histórica. Se comparan las cifras de COMPARED, los eventos (tipo, S y σ̂) y los dos
    controles numéricos del recorrido (monotonía e identidad S = f). Una diferencia es de estructura si cambia el tipo o
    la forma (número de eventos o de colapsos, fin, motivo de parada); si no, se mide su tamaño relativo. Los dos
    controles son residuos de redondeo: su tamaño relativo no significa nada y se informan aparte, con sus valores."""
    diffs, structural, rels, checks = [], [], [], {}
    for k in COMPARED:
        if new.get(k) != old.get(k):
            diffs.append(k)
            r = rel_diff(new.get(k), old.get(k))
            (structural.append(k) if r is None else rels.append(r))

    def ev(r):
        return [(e["kind"], e["S"], e["sigma_hat"]) for e in r["events"]]
    if ev(new) != ev(old):
        diffs.append("events")
        if [e[0] for e in ev(new)] != [e[0] for e in ev(old)]:
            structural.append("events")
        else:
            rels.append(rel_diff([e[1:] for e in ev(new)], [e[1:] for e in ev(old)]))
    for name, (a, b) in (("monotonia", ("monotonia_4_5", "max_dV_over_T_total")),
                         ("identity", ("S_equals_f_identity", "max_abs_diff"))):
        if new["checks"][a][b] != old["checks"][a][b]:
            diffs.append(name)
            checks[name] = {"rerun": new["checks"][a][b], "historical": old["checks"][a][b]}
    mx = max(rels) if rels else 0.0
    return {"identical": not diffs, "differing": diffs, "structural": structural, "max_rel_diff": mx,
            "max_rel_diff_in_ulp": mx / sys.float_info.epsilon, "control_residuals_differing": checks,
            "reproduces": not structural and mx <= REPRO_REL_TOL}


def rerun_r6(M) -> tuple:
    """Rehace con el núcleo de hoy los brazos base, convergencia y amplitudes lineales de la ronda 2 de R6 (λ del canon)."""
    r6 = M.r6_frozen()
    D = r6["declared"]
    R6 = M.r6_module()
    rows, records = [], {}
    for d0 in D["delta0_grid"]:
        for arm in RERUN_ARMS:
            a = r6_arm(M, r6, arm)
            rec = M.run_cell(R6, d0, a["model"], a["clock"], D["base"], D["base_clock"], with_trajectory=False)
            p, old = historical_record(M, d0, arm)
            records[(d0, arm)] = rec
            rows.append({"delta0": d0, "arm": arm, "historical": str(p.relative_to(ROOT)), "historical_sha256": M._sha(p),
                         "historical_finished": old["finished"], **compare_numbers(rec, old),
                         "amplitude_floor": rec["amplitude_floor"], "n_collapses": rec["n_collapses"],
                         "finished": rec["finished"]})
    required = [r for r in rows if r["historical_finished"]]
    return {"tolerance": {"rel": REPRO_REL_TOL, "ulp": REPRO_REL_TOL / sys.float_info.epsilon,
                          "why": "mismo código, otro entorno de aritmética: el último bit puede cambiar (véase "
                                 "pre_change_core, que separa el efecto del núcleo del efecto del entorno)"},
            "rows": rows,
            "bitwise_identical": [[r["delta0"], r["arm"]] for r in rows if r["identical"]],
            "not_bitwise_identical": [[r["delta0"], r["arm"], r["max_rel_diff_in_ulp"]] for r in rows if not r["identical"]],
            "not_required": [[r["delta0"], r["arm"], "la corrida histórica no terminó"] for r in rows
                             if not r["historical_finished"]],
            "all_reproduce": all(r["reproduces"] for r in required)}, records


def _jsonable(o):
    return o.tolist() if hasattr(o, "tolist") else repr(o)


def pre_change_core(M, cells=PRE_CHANGE_CELLS, edit=None) -> dict:
    """El núcleo con que se corrieron los registros de la ronda 2 de R6 (su code_commit, leído de git) y el de hoy, en este
    mismo entorno y en las celdas dadas: la salida completa de run_cascade (trayectoria incluida) debe ser idéntica bit a
    bit, salvo la clave nueva amplitude_floor. `edit` (texto → texto) altera el núcleo anterior: solo para el mutante de
    los tests."""
    from core import enabling_cascade as today
    r6 = M.r6_frozen()
    D = r6["declared"]
    commit = json.loads((M.R6_DIR / "runs" / f"d{D['delta0_grid'][0]}_base.json").read_text(encoding="utf-8"))["code_commit"]
    src = subprocess.run(["git", "show", f"{commit}:core/enabling_cascade.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "enabling_cascade_pre_2026_12_18.py"
        f.write_text(edit(src) if edit else src, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("core.enabling_cascade_pre_2026_12_18", f)
        old = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = old
        spec.loader.exec_module(old)
    rows = []
    for d0, arm in cells:
        a = r6_arm(M, r6, arm)
        kw = {**D["base"], **a["model"]}
        kw["seeds"] = tuple(kw["seeds"])
        ck = {**D["base_clock"], **a["clock"]}
        ro = old.run_cascade(d0, clock_kwargs=ck, **kw)
        rn = today.run_cascade(d0, clock_kwargs=ck, **kw)
        only_new = sorted(set(rn) - set(ro))
        rn_common = {k: v for k, v in rn.items() if k in ro}
        jo = json.dumps(ro, sort_keys=True, default=_jsonable)
        jn = json.dumps(rn_common, sort_keys=True, default=_jsonable)
        rows.append({"delta0": d0, "arm": arm, "identical": jo == jn and only_new == ["amplitude_floor"],
                     "keys_only_today": only_new, "sha256_previous_core_output": hashlib.sha256(jo.encode()).hexdigest(),
                     "sha256_today_core_output_without_new_key": hashlib.sha256(jn.encode()).hexdigest()})
    return {"commit": commit, "file": "core/enabling_cascade.py", "what": "salida completa de run_cascade, trayectoria "
            "incluida, serializada en JSON con claves ordenadas", "rows": rows, "all_identical": all(r["identical"] for r in rows)}


def audit_new_gates(M, records: dict) -> dict:
    """Las puertas del 18-dic sobre las corridas rehechas de R6; los controles, de las corridas históricas (su código no
    ha cambiado). La letra debe seguir siendo la de R6."""
    r6 = M.r6_frozen()
    R = r6["rules"]
    R6 = M.r6_module()
    a6 = json.loads((M.R6_DIR / "analysis.json").read_text(encoding="utf-8"))

    def load(dd, name):
        if (dd, name) in records:
            return records[(dd, name)]
        p = M.R6_DIR / "runs" / f"d{dd}_{name}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    rows = []
    for d0, published in zip(r6["declared"]["delta0_grid"], a6["cells"]):
        cell = M.cell_with_additional_gates(R6, R, M.ADDITIONAL_GATES, d0, load)
        xg = cell["additional_gates"]
        rep = xg["detail"]["representations"]
        rows.append({"delta0": d0, "letter_published": published["letter"], "letter_with_new_gates": cell["letter"],
                     "gates": xg["gates"], "outcome": xg["outcome"], "needs_h4": xg["needs_h4"],
                     "representations_applicable": rep.get("applicable"), "representations_S_rel_change": rep.get("S_rel_change"),
                     "edge": xg["detail"]["h_vs_h2"]["edge"]})
    return {"rows": rows, "letters_unchanged": all(r["letter_published"] == r["letter_with_new_gates"] for r in rows),
            "all_gates_pass": all(all(r["gates"].values()) for r in rows)}


def build(rerun: bool = True) -> dict:
    M = blind_module()
    doc = {"test_id": "T-CASC-1", "what": "preparación sin alterar su carácter ciego: solo lee el borrador; rehace corridas "
                                          "públicas de R6 con el λ del canon, nunca una ley de T-CASC-1",
           "version": "18-dic (opción C ampliada)", "blindness": blindness(M),
           "correspondence_with_t_conv_2_review": CORRESPONDENCE, "coverage_2026_12_18": COVERAGE_2026_12_18,
           "r6_public_audit": audit_r6(M)}
    if rerun:
        doc["pre_change_core"] = pre_change_core(M)
        doc["r6_rerun"], records = rerun_r6(M)
        doc["r6_new_gates_audit"] = audit_new_gates(M, records)
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--skip-rerun", action="store_true", help="sin rehacer las corridas de R6 (rápido; para pruebas)")
    args = ap.parse_args(argv)
    doc = build(rerun=not args.skip_rerun)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in doc.items() if k not in ("correspondence_with_t_conv_2_review", "coverage_2026_12_18")},
                     ensure_ascii=False, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
