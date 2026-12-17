#!/usr/bin/env python
"""Preparación de T-CASC-1 sin alterar su carácter ciego (paso 7 del orden del autor del 17-dic,
docs/decisiones_autor_2026-12-17.md, §4). Solo lee: no escribe el borrador, no congela y no corre ninguna ley.

    python scripts/check_t_casc_1_readiness.py [--out results/2026-12-17_t_casc_1_preparacion/readiness.json]

Comprueba tres cosas.
  1. Ceguera y candados. El borrador del disco es el que da el generador (sha256 5a277fe0…), no hay corridas ni
     preinscripción congelada, la ronda 2 de R6 es la congelada (629cf13a…) y lo único que falta para congelar es la
     aprobación del autor.
  2. Correspondencia con la revisión del 17-dic de T-CONV-2. Para cada punto (puertas, estabilidad de clasificación,
     falsos negativos, validez de la corrida refinada, integrador independiente), qué cubre ya la regla de R6 que
     T-CASC-1 hereda sin tocar y qué no.
  3. Auditoría de las corridas PÚBLICAS de la ronda 2 de R6 (λ del canon, ya analizadas): si la corrida con el paso a la
     mitad pasa también sus propias puertas, si clasifica igual que la base y cuánto se separan los cocientes de los
     bordes de [7, 14] frente al error numérico estimado. No toca ninguna corrida de las leyes de T-CASC-1, que no existen.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.enabling_cascade import cascade_letter  # noqa: E402

BLIND_SCRIPT = ROOT / "scripts" / "run_blind_lambda.py"
EXPECTED_DRAFT_SHA = "5a277fe0c0fd3b77f025f83f6aeca414c4ea8dbd06cc9e290a74273a64df785e"
APPROVAL_BLOCKER = "falta la aprobación del autor"

# Puntos de la revisión del 17-dic de T-CONV-2 (acta, §1) frente a la regla de R6 que T-CASC-1 hereda sin tocar.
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
    return {"draft_sha256": sha, "draft_sha_is_expected": sha == EXPECTED_DRAFT_SHA, "runs": runs,
            "prereg_frozen": M.PREREG.exists(), "r6_round2_prereg_ok": r6_ok, "freeze_blockers": blockers,
            "blind": not runs and not M.PREREG.exists(), "ready_except_author_approval": only_approval and r6_ok}


def refined_run_gates(R6, R: dict, d0: float, record: dict) -> dict:
    """Las puertas de R6 aplicadas a una corrida refinada: la misma función de celda con esa corrida como base. La puerta
    de convergencia no aplica (compararía la corrida consigo misma) y se quita."""
    def load(dd, name):
        return record if name in ("base", "convergencia") else None
    return {k: v for k, v in R6._cell(d0, R, load)["gates"].items() if k != "convergence"}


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
        gates = refined_run_gates(R6, R, d0, conv)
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


def build() -> dict:
    M = blind_module()
    return {"test_id": "T-CASC-1", "what": "preparación sin alterar su carácter ciego: solo lectura",
            "blindness": blindness(M), "correspondence_with_t_conv_2_review": CORRESPONDENCE, "r6_public_audit": audit_r6(M)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "2026-12-17_t_casc_1_preparacion" / "readiness.json"))
    args = ap.parse_args(argv)
    doc = build()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(doc, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
