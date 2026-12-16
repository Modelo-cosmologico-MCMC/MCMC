"""R8-B: el factor de primer orden de l_A en el instrumento de R8. Solo teoría (fondos sintéticos y la evidencia de CAMB
ya escrita); no lee observaciones ni aprueba o congela la preinscripción. Los mutantes de la implementación (sin el
factor, con la materia de hoy, con el signo de a_b invertido) están en validation/controls.py, control R8B/first-order-lA.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from cosmology import ecv_mcv_background as B
from cosmology import ecv_mcv_inference as I

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "2026-11-14_ecv_mcv_conversion"
R8B = OUT / "alternativas_puerta_cmb" / "cmb_first_order_vs_camb.json"
DECISION = REPO / "docs" / "seleccion_tecnica_r8_b_2026-12-05.md"


def _r8b() -> dict:
    return json.loads(R8B.read_text(encoding="utf-8"))


def _background(r: dict):
    Om = r["omega_m"] / r["h"] ** 2
    if (r["w0"], r["wa"]) == (-1.0, 0.0):
        return B.solve_background(Om, r["h"], r["omega_b"], B.no_conversion())
    return B.cpl_background(Om, r["h"], r["omega_b"], r["w0"], r["wa"])


def test_first_order_identity_at_anchor():
    a = I.PLANCK_ANCHOR
    assert I.cmb_first_order_factor(a["omega_m"], a["omega_b"]) == 1.0


def test_first_order_changes_only_lA():
    a = I.PLANCK_ANCHOR
    pars = (a["omega_m"] / a["h"] ** 2 + 0.02, a["h"], a["omega_b"] + 0.0003)
    bg = B.solve_background(*pars, B.no_conversion())
    blocks = I.theory_blocks(bg, I.synthetic_design(seed=1))
    r, la, _ = I._cmb_raw(bg)
    cal = I.cmb_calibration()
    assert blocks["cmb"][0] == pytest.approx(cal["R"] * r, rel=1e-12)
    factor = I.cmb_first_order_factor(bg.omega_m_early, bg.omega_b)
    assert factor != 1.0 and blocks["cmb"][1] == pytest.approx(cal["l_A"] * factor * la, rel=1e-12)
    assert blocks["cmb"][2] == pytest.approx(bg.omega_b)


def test_first_order_uses_the_early_matter_not_todays():
    """Con conversión, la materia temprana (la que ve el CMB) se aparta de la de hoy: el factor usa la temprana, y usar la
    de hoy movería l_A de forma medible."""
    a = I.PLANCK_ANCHOR
    model = I.ShapeModel("conversión constante", [lambda z: np.ones_like(z)])
    bg = model.background(np.array([a["omega_m"] / a["h"] ** 2, a["h"], a["omega_b"], 0.05]))
    today = bg.Omega_m * bg.h ** 2
    assert bg.admissible and abs(bg.omega_m_early - today) > 0.003
    lA = I.theory_blocks(bg, I.synthetic_design(seed=1))["cmb"][1]
    raw, cal = I._cmb_raw(bg)[1], I.cmb_calibration()["l_A"]
    assert lA == pytest.approx(cal * I.cmb_first_order_factor(bg.omega_m_early, bg.omega_b) * raw, rel=1e-13)
    with_today = cal * I.cmb_first_order_factor(today, bg.omega_b) * raw
    assert abs(lA - with_today) / I.CMB_OBS["l_A"][1] > 0.005


def test_instrument_reproduces_the_validated_r8b_numbers():
    """En los 115 puntos de la comprobación de R8-B, el instrumento da la l_A corregida que se comparó con CAMB, y la puerta
    rehecha con él sobre V1 y V2 (74 puntos nuevos) queda por debajo de la tolerancia declarada antes."""
    d = _r8b()
    k_l, sig, design = d["anchor_ratio_code_over_camb"]["l_A"], I.CMB_OBS["l_A"][1], I.synthetic_design(seed=1)
    worst_rel, gate = 0.0, 0.0
    for name, rows in d["points"].items():
        for r in rows:
            lA = I.theory_blocks(_background(r), design)["cmb"][1]
            worst_rel = max(worst_rel, abs(lA / r["l_A_code_first_order"] - 1.0))
            if name in ("V1", "V2"):
                gate = max(gate, abs(lA - k_l * r["l_A_camb"]) / sig)
    assert worst_rel < 1e-12
    assert gate == pytest.approx(max(d["summary"]["V1"]["l_A_first_order"], d["summary"]["V2"]["l_A_first_order"]), rel=1e-9)
    assert gate < d["declared_before"]["tolerance_sigma"]


def test_factor_formula():
    a = I.PLANCK_ANCHOR
    om, ob = a["omega_m"] + 0.004, a["omega_b"] + 0.0004
    expected = 1 + I.CMB_FIRST_ORDER["a_b"] * 0.0004 + I.CMB_FIRST_ORDER["a_m"] * 0.004
    assert I.cmb_first_order_factor(om, ob) == pytest.approx(expected, rel=1e-13)


def test_invalid_factor_fails_closed():
    with pytest.raises(ValueError):
        I.cmb_first_order_factor(-1e8, -1e8)


def test_historical_failure_remains_and_new_validation_passes():
    old = json.loads((OUT / "cmb_compression_vs_camb.json").read_text(encoding="utf-8"))
    new = _r8b()
    assert old["pass"] is False
    assert old["worst_sigma"]["l_A"] > old["tolerance_sigma"]
    assert new["published_check"]["pass"] is False
    assert new["pass"] is True
    assert new["correction"]["n_training_points"] == 27
    assert new["summary"]["V1"]["n"] + new["summary"]["V2"]["n"] == 74
    assert new["gate_max_sigma"] < new["declared_before"]["tolerance_sigma"]


def test_selection_is_literal_and_does_not_authorise_freezing_or_real_data():
    """La selección de R8-B no autoriza por sí sola ni congelar ni correr con datos: la congelación (6-dic) exigió además
    la aprobación del autor que cita el sha256 del borrador, y la corrida, su consentimiento literal aparte."""
    s = DECISION.read_text(encoding="utf-8")
    frozen = (OUT / "preregistration.json").exists()
    doc = json.loads((OUT / ("preregistration.json" if frozen else "preregistration_draft.json")).read_text(encoding="utf-8"))
    sel = doc["author_decisions"]["selection_r8b"]
    assert f"«{sel['literal']}»" in s and f"«{sel['confirmation_to_claude_code']}»" in s
    assert sel["literal"] == "Procede con la opción R8 B"
    assert sel["confirmation_to_claude_code"] == "Vuelve a realizarlo y procede con la opción r8B"
    assert sel["sha256"] == hashlib.sha256(DECISION.read_bytes()).hexdigest()
    assert "No equivale a:" in s
    if frozen:
        approval = REPO / doc["frozen"]["approval"]["file"]
        assert doc["frozen"]["approved_draft_sha256"] in approval.read_text(encoding="utf-8")
        assert doc["frozen"]["approved_draft_sha256"] not in s                  # la selección no aprobó ningún sha256
    if (OUT / "runs").exists() or (OUT / "analysis.json").exists():
        assert frozen
        consent = (REPO / "docs" / "consentimiento_autor_corrida_r8.md").read_text(encoding="utf-8")
        assert "> Procede con la siguiente parte" in consent and "Procede con la siguiente parte" not in s


def test_calibration_report_matches_runtime_coefficient():
    new = _r8b()
    assert I.CMB_FIRST_ORDER["a_b"] == new["correction"]["a_b"] and I.CMB_FIRST_ORDER["a_m"] == new["correction"]["a_m"]
    assert I.CMB_FIRST_ORDER["omega_b_anchor"] == new["anchor"]["omega_b"]
    assert I.CMB_FIRST_ORDER["omega_m_anchor"] == new["anchor"]["omega_m"]


def test_contact_early_matter_offset_quoted_in_the_draft():
    """El punto de revisión del borrador cita que, con el contacto y ξ = 1 en el ancla, ω_m,early queda 0.0069 por debajo de
    Ω_m·h² (unos 5σ del prior de ω_m)."""
    spec = importlib.util.spec_from_file_location("run_ecv_mcv_conversion", REPO / "scripts" / "run_ecv_mcv_conversion.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    a = I.PLANCK_ANCHOR
    contact = R.build_models(R.law_profiles(R.Setup()), arm_names=["Tc+E2"])["arms"]["Tc+E2"]
    bg = contact.background(np.array([a["omega_m"] / a["h"] ** 2, a["h"], a["omega_b"], 1.0]))
    offset = bg.Omega_m * bg.h ** 2 - bg.omega_m_early
    assert offset == pytest.approx(0.0069, abs=5e-5) and 4.5 < offset / 0.0013 < 5.5
    assert "0.0069 por debajo de Ω_m·h²" in " ".join(body for _, body in R.REVIEW_POINTS)
