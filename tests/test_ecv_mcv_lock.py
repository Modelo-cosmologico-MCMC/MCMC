"""Candado de R8 (conversión ECV–MCV frente a los datos): en borrador y, desde el 6-dic, congelada.

Vigila: (1) que el borrador vigente es el que genera el código actual (si cambia un fichero del protocolo, hay que
regenerarlo y el autor revisa ese); (2) que cita las actas del autor por su sha256; (3) que lo declarado coincide con el
módulo (brazos, contacto, dominio, regla de letras, calibración del CMB); (4) que nada puede congelar sin la aprobación
escrita del autor ni correr o analizar sin la preinscripción congelada; (5) que el ensayo sintético no puede escribir en
results/. Cuando la preinscripción se congele, los candados del borrador se saltan y rigen los de la preinscripción.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from cosmology import ecv_mcv_background as B
from cosmology import ecv_mcv_inference as I

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "run_ecv_mcv_conversion.py"
OUT = REPO / "results" / "2026-11-14_ecv_mcv_conversion"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location("run_ecv_mcv_conversion", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def draft():
    if (OUT / "preregistration.json").exists():
        pytest.skip("la preinscripción ya está congelada: rigen sus candados")
    return json.loads((OUT / "preregistration_draft.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def r8_doc():
    """Lo declarado: la preinscripción congelada si existe (desde el 6-dic) y, si no, el borrador."""
    name = "preregistration.json" if (OUT / "preregistration.json").exists() else "preregistration_draft.json"
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def test_the_draft_is_the_one_the_current_code_writes(script, draft):
    assert draft["state"].startswith("BORRADOR")
    changed = [f for f, h in draft["protocol_sha256_when_drafted"].items() if _sha(REPO / f) != h]
    assert not changed, f"el protocolo cambió desde el borrador: regenera con «draft» ({changed})"
    now = json.loads(json.dumps(script._plain(script.declared()), ensure_ascii=False))
    assert {k: v for k, v in draft.items() if k in now} == now, "lo declarado ya no es lo que dice el borrador"
    md = (OUT / "preregistration_draft.md").read_text(encoding="utf-8")
    assert md == script.render_md(draft, None)
    assert "BORRADOR, sin congelar" in md and "Puntos que conviene revisar antes de congelar" in md


def test_the_draft_cites_the_author_decisions_by_sha(r8_doc):
    ad = r8_doc["author_decisions"]
    assert ad["decision_8"]["sha256"] == _sha(REPO / ad["decision_8"]["file"])
    assert ad["r8"]["sha256"] == _sha(REPO / ad["r8"]["file"])
    text = (REPO / ad["r8"]["file"]).read_text(encoding="utf-8")
    for literal in ("adoptar el intervalo principal", "mejora estadística y compatibilidad cosmológica",
                    "conversión que traza los halos", "mostrar y revisar la preinscripción completa antes de congelarla"):
        assert literal in text


def test_what_is_declared_is_what_the_module_does(r8_doc):
    arms = {a["name"]: a for a in r8_doc["arms"]["arms"]}
    cat = B.catalogue_arms()
    assert [a.name for a in cat["arms"]] == list(arms) and r8_doc["arms"]["equivalent"] == cat["equivalent"]
    assert r8_doc["arms"]["principal"] == "Tc+E2" and arms["Tc+E2"]["free"] == ["xi"] and len(r8_doc["arms"]["secondary"]) == 26
    R = r8_doc["rules"]
    assert R["alpha"] == 0.05 and R["constants_domain"] == [0.0, 1.0]
    assert R["region"]["delta_chi2_95_2dof"] == pytest.approx(5.991464547107979)
    assert R["conditions"]["crecimiento"]["delta_chi2_max"] == pytest.approx(3.841458820694124)
    cal = I.cmb_calibration()
    assert r8_doc["data"]["cmb_calibration"]["factor_l_A"] == pytest.approx(cal["l_A"], abs=5e-13)    # publicado a 12 decimales
    assert r8_doc["prohibitions"] == {"no_data_before_freeze": True, "no_threshold_tuning": True,
                                     "no_law_selection_by_best_fit": True, "changes_after_freeze_need_a_new_non_blind_round": True}
    assert set(r8_doc["letter_rule"]) >= {"A", "B", "C", "INDETERMINADO"}


def test_nothing_freezes_without_the_written_approval_of_the_author(script):
    if script.PREREG.exists():
        pytest.skip("ya congelada")
    assert not script.APPROVAL.exists()
    with pytest.raises(SystemExit, match="FALLO CERRADO"):
        script.cmd_prereg(None)
    assert not script.PREREG.exists() and not script.PROFILES.exists()


def test_the_frozen_preregistration_is_the_approved_draft(script):
    """Congelada el 6-dic: la preinscripción es el borrador que la aprobación literal del autor cita por su sha256, el
    protocolo y los perfiles no han cambiado desde entonces, no se vuelve a congelar y no hay corridas ni análisis."""
    if not script.PREREG.exists():
        pytest.skip("aún sin congelar")
    doc = json.loads(script.PREREG.read_text(encoding="utf-8"))
    assert doc["state"] == "CONGELADA"
    assert doc["frozen"]["approved_draft_sha256"] == "0b18178ab8d40ba872e45525a961ccfbb614656d21d209e5108474f83fddc67d"
    approval = (REPO / doc["frozen"]["approval"]["file"]).read_text(encoding="utf-8")
    assert ("Apruebo el borrador de R8 con sha256 0b18178ab8d40ba872e45525a961ccfbb614656d21d209e5108474f83fddc67d para "
            "congelarlo") in approval
    assert _sha(REPO / doc["frozen"]["approval"]["file"]) == doc["frozen"]["approval"]["sha256"]
    frozen, psha = script.require_frozen()                                  # protocolo y perfiles intactos
    assert psha == _sha(script.PREREG) and frozen["frozen"]["protocol_sha256"] == doc["frozen"]["protocol_sha256"]
    assert not script.DRAFT_JSON.exists() and not script.DRAFT_MD.exists()
    assert (OUT / "preregistration.md").read_text(encoding="utf-8") == script.render_md(doc, psha)
    with pytest.raises(SystemExit, match="ya existe"):
        script.cmd_prereg(None)
    assert not (OUT / "runs").exists() and not (OUT / "analysis.json").exists()


def test_nothing_runs_or_is_analysed_without_the_frozen_preregistration(script):
    if script.PREREG.exists():
        pytest.skip("ya congelada")
    for cmd in (script.cmd_analyze,):
        with pytest.raises(SystemExit, match="FALLO CERRADO"):
            cmd(None)
    with pytest.raises(SystemExit, match="FALLO CERRADO"):
        script.cmd_run(type("A", (), {"workers": 1})())
    with pytest.raises(SystemExit, match="FALLO CERRADO"):
        script.growth_observed()
    assert not (OUT / "runs").exists()


def test_the_synthetic_dry_run_cannot_write_into_results(script):
    with pytest.raises(SystemExit, match="FALLO CERRADO"):
        script.main(["dry-run", str(REPO / "results" / "ensayo")])
    assert not (REPO / "results" / "ensayo").exists()
