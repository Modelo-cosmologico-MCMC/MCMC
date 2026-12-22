"""El estado de las preinscripciones aprobadas el 19-dic (tests/freeze_state.py), con sus mutantes."""

import json
import shutil

import pytest

from tests import freeze_state as F


@pytest.mark.parametrize("test_id", sorted(F.APPROVED))
def test_repository_state_is_the_approved_one(test_id):
    assert F.repository_problems(test_id) == []


def _copy(test_id, tmp_path):
    a = F.APPROVED[test_id]
    out = tmp_path / "out"
    out.mkdir()
    src = F.REPO / a["out"]
    for name in ("preregistration_draft.json", "preregistration.json"):
        if (src / name).exists():
            shutil.copy(src / name, out / name)
    approval = tmp_path / "aprobacion.md"
    if (F.REPO / a["approval"]).exists():
        shutil.copy(F.REPO / a["approval"], approval)
    return out, approval, a


def _freeze_copy(out, approval, a):
    """Si el repositorio aún no está congelado, una congelación como la de `prereg` sobre la copia del borrador."""
    if (out / "preregistration.json").exists():
        return
    approval.write_text(f"Apruebo {a['draft_sha256']}\n", encoding="utf-8")
    doc = json.loads((out / "preregistration_draft.json").read_text(encoding="utf-8"))
    doc.update({"status": "congelada", "frozen_utc": "x", "code_commit": "x", "draft_sha256": a["draft_sha256"],
                "approval": {"file": "aprobacion.md", "sha256": F.sha256(approval)}})
    (out / "preregistration.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@pytest.mark.parametrize("test_id", sorted(F.APPROVED))
def test_mutants_of_the_frozen_state_are_caught(test_id, tmp_path):
    out, approval, a = _copy(test_id, tmp_path)
    _freeze_copy(out, approval, a)

    def check():
        return F.problems(out, approval, a["draft_sha256"], a["runs_authorized"])

    assert check() == []
    pre = out / "preregistration.json"
    good = pre.read_text(encoding="utf-8")
    # mutante 1: un campo añadido a la preinscripción después de congelar
    pre.write_text(json.dumps({**json.loads(good), "añadido_despues": True}, ensure_ascii=False), encoding="utf-8")
    assert "la preinscripción no es el borrador aprobado más los campos de la congelación" in check()
    # mutante 2: la preinscripción congela otro borrador
    pre.write_text(json.dumps({**json.loads(good), "draft_sha256": "0" * 64}, ensure_ascii=False), encoding="utf-8")
    assert "la preinscripción congela otro borrador" in check()
    pre.write_text(good, encoding="utf-8")
    # mutante 3: la aprobación, editada después de congelar
    kept = approval.read_text(encoding="utf-8")
    approval.write_text(kept + "\nañadido\n", encoding="utf-8")
    assert "la aprobación cambió después de congelar" in check()
    approval.write_text(kept, encoding="utf-8")
    # mutante 4: una corrida hecha con otra preinscripción
    run = out / "runs" / "x" / "d0.json"
    run.parent.mkdir(parents=True)
    run.write_text(json.dumps({"preregistration_sha256": "0" * 64}), encoding="utf-8")
    assert any("se corrió con otra preinscripción" in e for e in check())
    # mutante 5: en T-CASC-1, cualquier corrida es un fallo aunque cite la preinscripción congelada
    run.write_text(json.dumps({"preregistration_sha256": F.sha256(pre)}), encoding="utf-8")
    assert ("hay corridas y el autor solo aprobó la congelación" in check()) is (not a["runs_authorized"])
    # mutante 6: un análisis que cita otra preinscripción
    shutil.rmtree(out / "runs")
    (out / "analysis.json").write_text(json.dumps({"prereg_sha256": "0" * 64}), encoding="utf-8")
    assert "el análisis cita otra preinscripción" in check()
    (out / "analysis.json").unlink()
    assert check() == []


@pytest.mark.parametrize("test_id", sorted(F.APPROVED))
def test_mutants_before_freezing_are_caught(test_id, tmp_path):
    out, approval, a = _copy(test_id, tmp_path)
    (out / "preregistration.json").unlink(missing_ok=True)
    assert F.problems(out, approval, a["draft_sha256"], a["runs_authorized"]) == []
    # mutante: corridas sin preinscripción congelada
    (out / "runs").mkdir()
    (out / "runs" / "d.json").write_text("{}", encoding="utf-8")
    assert "hay corridas sin preinscripción congelada" in F.problems(out, approval, a["draft_sha256"], a["runs_authorized"])
    # mutante: un borrador que no es el aprobado
    assert "el borrador del disco no es el aprobado" in F.problems(out, approval, "0" * 64, a["runs_authorized"])


def test_t_casc_1_runs_need_the_execution_approval_citing_the_frozen_preregistration(tmp_path):
    """Acta de continuación del 19-dic, §2: la ejecución la aprueba un fichero aparte que cita la preinscripción congelada.
    Mutantes: sin ese fichero, o con uno que cita otra preinscripción, una corrida o un análisis es un fallo."""
    out, approval, a = _copy("T-CASC-1", tmp_path)
    _freeze_copy(out, approval, a)
    pre = out / "preregistration.json"
    run = out / "runs" / "cadena" / "d0.003_base.json"
    run.parent.mkdir(parents=True)
    run.write_text(json.dumps({"preregistration_sha256": F.sha256(pre)}), encoding="utf-8")
    ra = tmp_path / "ejecucion.md"

    def check():
        return F.problems(out, approval, a["draft_sha256"], a["runs_authorized"], ra)

    assert a["run_approval"] == "docs/aprobacion_autor_t_casc_1_ejecucion.md" and not a["runs_authorized"]
    # mutante 1: sin la aprobación de la ejecución
    assert "hay corridas y el autor solo aprobó la congelación" in check()
    # mutante 2: una aprobación que cita otra preinscripción
    ra.write_text("Apruebo ejecutar " + "0" * 64 + "\n", encoding="utf-8")
    errs = check()
    assert "la aprobación de la ejecución no cita la preinscripción congelada" in errs
    assert "hay corridas y el autor solo aprobó la congelación" in errs
    # control: con la aprobación citando la preinscripción congelada valen la corrida y el análisis
    ra.write_text("Apruebo ejecutar " + F.sha256(pre) + "\n", encoding="utf-8")
    (out / "analysis.json").write_text(json.dumps({"prereg_sha256": F.sha256(pre)}), encoding="utf-8")
    assert check() == []
    # mutante 3: con la aprobación, una corrida hecha con otra preinscripción sigue siendo un fallo
    run.write_text(json.dumps({"preregistration_sha256": "0" * 64}), encoding="utf-8")
    assert any("se corrió con otra preinscripción" in e for e in check())


def test_the_repository_execution_approval_cites_the_frozen_t_casc_1():
    """El fichero de la aprobación de la ejecución cita la huella congelada 3b3c7460… y no el borrador. El mutante (una
    aprobación que cita otra huella) está en el test anterior."""
    a = F.APPROVED["T-CASC-1"]
    text = (F.REPO / a["run_approval"]).read_text(encoding="utf-8")
    frozen = F.sha256(F.REPO / a["out"] / "preregistration.json")
    assert frozen == "3b3c7460089014bef5b97249c3d8b1346df72f8fe8dd2e0e867c2e83f3df0157" and frozen in text
    assert a["draft_sha256"] not in text.replace(frozen, "")
