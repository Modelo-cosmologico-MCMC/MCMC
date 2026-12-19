"""Estado de las dos preinscripciones que el autor aprobó el 19-dic (docs/decisiones_autor_2026-12-19.md, §1 y §2).

Sustituye a las comprobaciones «sin congelar y sin corridas» de los tests de los borradores.
- **Antes de congelar.** No puede haber corridas ni análisis.
- **Una vez congelada.** La preinscripción tiene que ser el borrador aprobado más los campos que añade `prereg`. La
  aprobación tiene que citar ese borrador y no cambiar después. Cada corrida y el análisis tienen que citar la
  preinscripción congelada.
- **T-CASC-1.** Solo tiene aprobada la congelación: cualquier corrida o análisis es un fallo.

Los mutantes están en tests/test_freeze_state.py.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Los campos que añade `prereg` (cmd_prereg de scripts/run_crossing_routes.py y de scripts/run_blind_lambda.py).
FREEZE_FIELDS = ("status", "frozen_utc", "code_commit", "draft_sha256", "approval")

APPROVED = {
    "T-CONV-2": {"out": "results/2026-12-02_crossing_routes", "approval": "docs/aprobacion_autor_t_conv_2.md",
                 "draft_sha256": "b866b73632fb3dfd6def005449c18126c16ebbcb3b1c17a69ee52825752671fe",
                 "runs_authorized": True},
    "T-CASC-1": {"out": "results/2026-12-02_blind_lambda", "approval": "docs/aprobacion_autor_t_casc_1.md",
                 "draft_sha256": "1fe02631e4fe315f6f21f6c22332795937dc24026987bdee819590c72e023303",
                 "runs_authorized": False},
}


def sha256(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _json_files(d: Path) -> list:
    return sorted(d.rglob("*.json")) if d.exists() else []


def _without_freeze_fields(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k not in FREEZE_FIELDS}


def problems(out, approval, draft_sha256: str, runs_authorized: bool) -> list:
    """Lista de fallos del estado de una preinscripción; vacía si el estado es el aprobado."""
    out, approval = Path(out), Path(approval)
    draft, pre, analysis = out / "preregistration_draft.json", out / "preregistration.json", out / "analysis.json"
    runs = _json_files(out / "runs")
    if not draft.exists():
        return ["falta el borrador"]
    errs = []
    if sha256(draft) != draft_sha256:
        errs.append("el borrador del disco no es el aprobado")
    if not pre.exists():
        if runs:
            errs.append("hay corridas sin preinscripción congelada")
        if analysis.exists():
            errs.append("hay análisis sin preinscripción congelada")
        return errs
    doc = json.loads(pre.read_text(encoding="utf-8"))
    if doc.get("status") != "congelada":
        errs.append("la preinscripción no está marcada como congelada")
    if doc.get("draft_sha256") != draft_sha256:
        errs.append("la preinscripción congela otro borrador")
    if _without_freeze_fields(doc) != _without_freeze_fields(json.loads(draft.read_text(encoding="utf-8"))):
        errs.append("la preinscripción no es el borrador aprobado más los campos de la congelación")
    if not approval.exists() or draft_sha256 not in approval.read_text(encoding="utf-8"):
        errs.append("falta la aprobación del autor citando el borrador")
    elif doc.get("approval", {}).get("sha256") != sha256(approval):
        errs.append("la aprobación cambió después de congelar")
    psha = sha256(pre)
    if runs and not runs_authorized:
        errs.append("hay corridas y el autor solo aprobó la congelación")
    for p in runs:
        if json.loads(p.read_text(encoding="utf-8")).get("preregistration_sha256") != psha:
            errs.append(f"{p.relative_to(out)} se corrió con otra preinscripción")
    if analysis.exists():
        a = json.loads(analysis.read_text(encoding="utf-8"))
        if psha not in (a.get("prereg_sha256"), a.get("preregistration_sha256")):
            errs.append("el análisis cita otra preinscripción")
        if not runs_authorized:
            errs.append("hay análisis y el autor solo aprobó la congelación")
    return errs


def repository_problems(test_id: str) -> list:
    a = APPROVED[test_id]
    return problems(REPO / a["out"], REPO / a["approval"], a["draft_sha256"], a["runs_authorized"])
