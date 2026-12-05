"""R8-B: controles adversariales de compresión CMB. Solo fondo sintético y evidencia CAMB archivada.

No lee observaciones ni aprueba/congela la preinscripción.
"""
import json
from pathlib import Path

import pytest

from cosmology import ecv_mcv_background as B
from cosmology import ecv_mcv_inference as I

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results" / "2026-11-14_ecv_mcv_conversion"


def test_first_order_identity_at_anchor():
    a = I.PLANCK_ANCHOR
    assert I.cmb_first_order_factor(a["omega_m"], a["omega_b"]) == 1.0


def test_first_order_changes_only_lA_and_uses_early_matter():
    a = I.PLANCK_ANCHOR
    pars = (a["omega_m"] / a["h"] ** 2 + 0.02, a["h"], a["omega_b"] + 0.0003)
    bg = B.solve_background(*pars, B.no_conversion())
    d = I.synthetic_design(seed=1)
    blocks = I.theory_blocks(bg, d)
    r, la, _ = I._cmb_raw(bg)
    cal = I.cmb_calibration()
    assert blocks["cmb"][0] == pytest.approx(cal["R"] * r, rel=1e-12)
    factor = I.cmb_first_order_factor(bg.omega_m_early, bg.omega_b)
    assert blocks["cmb"][1] == pytest.approx(cal["l_A"] * factor * la, rel=1e-12)
    assert blocks["cmb"][2] == pytest.approx(bg.omega_b)


def test_wrong_matter_or_sign_mutant_is_detectable():
    a = I.PLANCK_ANCHOR
    om, ob = a["omega_m"] + 0.004, a["omega_b"] + 0.0004
    expected = 1 + I.CMB_FIRST_ORDER["a_b"] * 0.0004 + I.CMB_FIRST_ORDER["a_m"] * 0.004
    assert I.cmb_first_order_factor(om, ob) == pytest.approx(expected, rel=1e-13)
    assert abs(expected - (1 - I.CMB_FIRST_ORDER["a_b"] * 0.0004 +
                           I.CMB_FIRST_ORDER["a_m"] * 0.004)) > 1e-5
    assert abs(expected - (1 + I.CMB_FIRST_ORDER["a_b"] * 0.004 +
                           I.CMB_FIRST_ORDER["a_m"] * 0.0004)) > 1e-4


def test_invalid_factor_fails_closed():
    with pytest.raises(ValueError):
        I.cmb_first_order_factor(-1e8, -1e8)


def test_historical_failure_remains_and_new_validation_passes():
    old = json.loads((OUT / "cmb_compression_vs_camb.json").read_text(encoding="utf-8"))
    new = json.loads((OUT / "alternativas_puerta_cmb" / "cmb_first_order_vs_camb.json").read_text(encoding="utf-8"))
    assert old["pass"] is False
    assert old["worst_sigma"]["l_A"] > old["tolerance_sigma"]
    assert new["published_check"]["pass"] is False
    assert new["pass"] is True
    assert new["correction"]["n_training_points"] == 27
    assert new["summary"]["V1"]["n"] + new["summary"]["V2"]["n"] == 74
    assert new["gate_max_sigma"] < new["declared_before"]["tolerance_sigma"]


def test_selection_does_not_authorise_freezing_or_real_data():
    s = (REPO / "docs" / "seleccion_tecnica_r8_b_2026-12-05.md").read_text(encoding="utf-8")
    assert "Procede con la opción R8 B" in s
    assert "no" in s.lower() and "congel" in s.lower()
    assert not (OUT / "preregistration.json").exists()


def test_calibration_report_matches_runtime_coefficient():
    new = json.loads((OUT / "alternativas_puerta_cmb" / "cmb_first_order_vs_camb.json").read_text(encoding="utf-8"))
    assert I.CMB_FIRST_ORDER["a_b"] == pytest.approx(new["correction"]["a_b"])
    assert I.CMB_FIRST_ORDER["a_m"] == pytest.approx(new["correction"]["a_m"])
