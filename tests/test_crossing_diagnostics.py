"""Revisión del 16-dic de T-CONV-2 (PR-C de H-GLOBAL-001): diagnósticos sin letra, detector independiente, puertas de
acuerdo y de refinamiento, y oráculos previos a congelar. Ningún test corre un brazo: solo perfiles sintéticos, filas
sintéticas y el borrador del disco."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from core import crossing_routes as X
from tests import freeze_state

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "2026-12-02_crossing_routes"
RULES = {"S_window": [0.95, 1.05], "tol_identity": 1e-6, "T0_rel_tol": 0.10}
GRID = [0.003, 0.01, 0.0554]


def _path(theta_fn, n=4001, rho_fn=lambda S: 1.0 + S):
    S = np.linspace(0.0, 1.2, n)
    th = theta_fn(S)
    rho = rho_fn(S)
    chi = rho * (np.cos(th) - np.sin(th)) / math.sqrt(2.0)
    return S, th, rho, chi


def test_chi_detector_agrees_with_theta_detector_and_keeps_direction():
    S, th, rho, chi = _path(lambda S: 0.9 * np.sin(math.pi * S / 1.2))
    a = [(c["direction"], c["S"]) for c in X.crossings(S, th)]
    b = [(c["direction"], c["S"]) for c in X.chi_crossings(S, chi)]
    assert [d for d, _ in a] == [d for d, _ in b] == ["up", "down"]
    assert max(abs(x - y) for (_, x), (_, y) in zip(a, b)) < S[1] - S[0]
    det = X.detectors_agree(S, th, chi)
    assert det["agree"] and det["diff"] <= det["tol"]


def test_detectors_disagree_when_chi_is_inconsistent():
    S, th, _, _ = _path(lambda S: 0.9 * np.sin(math.pi * S / 1.2))
    det = X.detectors_agree(S, th, np.ones_like(S))                       # χ > 0 siempre: «no cruza»
    assert not det["agree"] and det["S_chi"] is None


def test_angular_monotonicity_and_persistence_of_a_transient_crossing():
    S, th, _, _ = _path(lambda S: 0.9 * np.sin(math.pi * S / 1.2), n=12001)
    m = X.angular_monotonicity(S, th)
    assert m["clock_monotone"] and not m["theta_monotone"] and m["n_decreasing_runs"] == 1
    assert m["S_at_theta_max"] == pytest.approx(0.6, abs=1e-3) and m["drop_after_max"] == pytest.approx(0.9, abs=1e-6)
    s1 = 1.2 / math.pi * math.asin(math.pi / 4.0 / 0.9)
    p = X.persistence(S, th)
    assert p["S_length_above"] == pytest.approx(1.2 - 2.0 * s1, abs=1e-6)
    assert p["n_returns"] == 1 and not p["ends_on_Ep_side"]
    assert p["fraction_after_first_crossing"] == pytest.approx((1.2 - 2.0 * s1) / (1.2 - s1), abs=1e-6)


def test_monotone_profile_has_no_decrease_and_persists():
    S, th, _, _ = _path(lambda S: X.THETA_DIAGONAL * 1.2 * S)
    m, p = X.angular_monotonicity(S, th), X.persistence(S, th)
    assert m["theta_monotone"] and m["n_decreasing_runs"] == 0 and p["ends_on_Ep_side"] and p["n_returns"] == 0


def test_florencia_classification_coincides_on_classical_paths_and_flags_rho_zero():
    S, th, rho, _ = _path(lambda S: 0.9 * np.sin(math.pi * S / 1.2))
    f = X.florencia_classification(S, rho, th)
    assert f["coincide"] == f["gamma_sign_changes"] == f["theta_crossings"] == 2
    assert f["gamma_without_theta"] == 0 and f["theta_without_gamma"] == 0 and f["rho_positive"] and f["theta_in_C4"]
    S2, th2, rho2, _ = _path(lambda S: 0.2 + 0.0 * S, rho_fn=lambda S: S - 0.6)   # ρ pasa por 0: γ no cambia de signo
    f2 = X.florencia_classification(S2, rho2, th2)
    assert not f2["rho_positive"] and f2["theta_crossings"] == 0


def test_tension_measures_read_the_run():
    out = {"T0": 2.0, "T0_law_3_4": 1.6, "trajectory": {"W_J": [0.0, 0.2], "W_conv": [0.0, -0.1], "W_tilt": [0.0, 0.0],
                                                         "f": [0.0, 0.999]}}
    t = X.tension_measures(out)
    assert t["T0_over_law"] == pytest.approx(1.25) and t["work_over_T0"] == pytest.approx(0.05)
    assert t["residual_over_T0"] == pytest.approx(1e-3)


def test_refinement_band_and_check():
    assert X.needs_refinement(0.9, RULES) and X.needs_refinement(1.15, RULES)
    assert not X.needs_refinement(0.8, RULES) and not X.needs_refinement(None, RULES)
    assert X.refinement_check(1.0, 1.0005)["ok"] and not X.refinement_check(1.0, 1.002)["ok"]
    assert not X.refinement_check(1.0, None)["ok"] and X.refinement_check(None, None)["ok"]


def _row(d0, scale, S_up=None, **kw):
    r = {"delta0": d0, "scale": scale, "crossed": S_up is not None, "S_first_up": S_up, "identity_max_abs_diff": 1e-12,
         "theta_nuc": 0.0, "T0_over_law": 1.0, "finished": True, "diverged": False}
    r.update(kw)
    return r


def test_new_gates_only_turn_letters_into_INDETERMINADO():
    rules = dict(RULES, scale_grid=[1.0])
    good = [_row(d, 1.0, 1.0, detectors_agree=True, refinement={"ok": True}) for d in GRID]
    assert X.arm_letter(good, rules, GRID)["letter"] == "A"
    bad_det = [dict(r) for r in good]
    bad_det[1]["detectors_agree"] = False
    assert X.arm_letter(bad_det, rules, GRID)["letter"] == "INDETERMINADO"
    bad_ref = [dict(r) for r in good]
    bad_ref[2]["refinement"] = {"ok": False, "diff": 0.01}
    assert X.arm_letter(bad_ref, rules, GRID)["letter"] == "INDETERMINADO"
    legacy = [_row(d, 1.0, 1.0) for d in GRID]                             # filas sin los campos nuevos: no cuentan
    assert X.arm_letter(legacy, rules, GRID)["letter"] == "A"


def test_draft_records_the_revision_and_its_oracles_pass():
    doc = json.loads((OUT / "preregistration_draft.json").read_text(encoding="utf-8"))
    rev = doc["revision_2026_12_16"]
    assert rev["supersedes_draft_sha256"] == "540f624a35e8b55c3242869cdf19adcf45e8017c33333c116376dfb0e8a11a83"
    assert rev["acta"]["file"] == "docs/decisiones_autor_2026-12-16.md"
    orc = doc["pre_freeze_oracles"]
    assert orc["all_pass"] is True
    assert all(not c["crossed"] and c["null_controls_identical"] for c in orc["default_clock"].values())
    assert set(doc["rules"]) >= {"numeric_gates_2026_12_16", "diagnostics_without_letter_2026_12_16"}
    assert doc["declared"]["arms"]["a"]["scale_grid"][0] == 0.5 and len(doc["declared"]["arms"]["b"]["scale_grid"]) == 25
    assert freeze_state.repository_problems("T-CONV-2") == []   # congelada solo con la aprobación del 19-dic


def test_analysis_summary_counts_the_new_diagnostics():
    spec = importlib.util.spec_from_file_location("run_crossing_routes", REPO / "scripts" / "run_crossing_routes.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    S, th, rho, chi = _path(lambda S: 0.9 * np.sin(math.pi * S / 1.2))
    diag = {"angular": X.angular_monotonicity(S, th), "persistence": X.persistence(S, th), "detectors_agree": True,
            "tension": {"work_over_T0": 0.1, "residual_over_T0": 1e-3}, "florencia": X.florencia_classification(S, rho, th),
            "returns": True}
    rows = [_row(0.01, 1.0, 0.6, **diag), _row(0.01, 2.0, None, **{**diag, "returns": False})]
    out = m._diagnostics_summary(rows)
    assert out["runs"] == 2 and out["crossing_runs"] == 1 and out["returning_runs"] == 1
    assert out["florencia"]["coincide"] == 4 and out["detector_disagreements"] == 0
