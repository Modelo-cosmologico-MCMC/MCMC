"""T-CONV-2, revisión final del 17-dic (docs/decisiones_autor_2026-12-17.md, §1). Comprueba la puerta de resolución:
clase respecto de la ventana por los dos extremos, h/4 y separación del borde; h/2 en todas las configuraciones;
cruces entre muestras; validez de las corridas refinadas; los siete niveles de resultado; el borrador nuevo; y la
comprobación con integradores adaptativos. Cada control declara el mutante que lo hace fallar."""

import hashlib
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
RULES = {"S_window": [0.95, 1.05], "tol_identity": 1e-6}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def M():
    return _load("run_crossing_routes", REPO / "scripts" / "run_crossing_routes.py")


def _run(S, risk=False, **kw):
    r = {"S_first_up": S, "crossed": S is not None, "crossings": [] if S is None else [{"S": S, "direction": "up"}],
         "finished": True, "diverged": False, "identity_max_abs_diff": 0.0, "finite": True, "detectors_agree": True,
         "in_domain": True, "subsample": {"risk": risk}, "theta_max": 0.9}
    r.update(kw)
    return r


def test_window_class_covers_both_edges():
    w = RULES["S_window"]
    assert [X.window_class(s, w) for s in (None, 0.9499, 0.95, 1.0, 1.05, 1.0501)] == \
        ["ninguno", "antes", "dentro", "dentro", "dentro", "despues"]


def test_the_rule_matches_every_declared_case(M):
    rc = M._resolution_rule_cases(RULES)
    assert rc["all_match"], {k: (v, rc["got"][k]) for k, v in rc["expected"].items() if rc["got"][k] != v}
    assert {"borde_bajo_recuperada", "borde_alto_recuperada", "borde_bajo_ambigua", "borde_alto_ambigua"} <= set(rc["expected"])


def test_class_change_within_tolerance_is_not_accepted_at_h2_mutant_old_gate():
    """Mutante: la puerta del 16-dic sola acepta 0.9502 → 0.9498 (diferencia 4e-4 ≤ 1e-3); la del 17-dic pide h/4."""
    assert X.refinement_check(0.9502, 0.9498)["ok"]
    runs = {1.0: _run(0.9502), 0.5: _run(0.9498)}
    assert X.needs_quarter_step(runs[1.0], runs[0.5], RULES)
    res = X.resolution_stability(runs, RULES)
    assert not res["ok"] and res["outcome"] == "falta_h4"


def test_edge_separation_uses_the_estimated_error_mutant_zero_margin(monkeypatch):
    """Mutante: con margen cero, un S(h/4) pegado al borde pasaría; con K = 2 no pasa."""
    runs = {1.0: _run(0.9502), 0.5: _run(0.9498), 0.25: _run(0.94995)}
    assert X.resolution_stability(runs, RULES)["outcome"] == "demasiado_cerca_del_borde"
    monkeypatch.setattr(X, "EDGE_SEPARATION_K", 0.0)
    assert X.resolution_stability(runs, RULES)["outcome"] == "recuperada_h4"


def test_run_cell_refines_every_configuration_and_adopts_h4_only_when_recovered():
    calls = []

    def fake(table):
        def run_fn(f):
            calls.append(f)
            return _run(table[f])
        return run_fn

    row = X.run_cell(fake({1.0: None, 0.5: None, 0.25: None}), RULES)     # sin cruce: también se corre h/2
    assert calls == [1.0, 0.5] and row["resolution"]["outcome"] == "sin_cruce_estable"
    calls.clear()
    row = X.run_cell(fake({1.0: 0.9502, 0.5: 0.9498, 0.25: 0.9497}), RULES)
    assert calls == [1.0, 0.5, 0.25] and row["resolution"]["adopted"] == "h/4" and row["S_first_up"] == 0.9497
    assert row["S_first_up_by_step"] == {"1.0": 0.9502, "0.5": 0.9498, "0.25": 0.9497}
    assert row["refinement"]["ok"] and row["levels"]["2_cruce_en_la_ventana"] is False
    calls.clear()
    row = X.run_cell(fake({1.0: 1.0, 0.5: None, 0.25: None}), RULES)       # desaparece: se registra aparte
    assert row["resolution"]["appearance"] == [{"from": "h", "to": "h/2", "event": "desaparece"}]
    assert (0.01, 1.0) in X.gate_failures([{"delta0": 0.01, "scale": 1.0, **row}], RULES)


def test_subsample_risk_flags_a_near_approach_but_not_the_approach_to_a_real_crossing():
    S = np.linspace(0.0, 1.0, 101)
    near = X.THETA_DIAGONAL - 0.004 * np.abs(S - 0.5) ** 0.0 + 0.0 * S          # constante a 0.004 del nivel
    near = near + 0.006 * np.sin(40 * S)                                         # se acerca y se aleja con |Δθ| ~ 0.002
    near = np.minimum(near, X.THETA_DIAGONAL - 1e-4)
    assert X.subsample_crossing_risk(S, near)["risk"]
    far = 0.5 * np.sin(np.pi * S)
    assert not X.subsample_crossing_risk(S, far)["risk"]
    ramp = X.THETA_DIAGONAL * S / 0.6                                            # cruza en S = 0.6 sin excursiones previas
    r = X.subsample_crossing_risk(S, ramp)
    assert not r["risk"], r              # la cota no alcanza el nivel en la aproximación (desde el 18-dic, cuenta si lo alcanza)


def test_refined_runs_must_be_valid_mutant_identical_crossing_with_bad_trajectory():
    """Mutante: que el primer cruce refinado coincida no basta si la corrida refinada es inválida (acta, §1.4)."""
    for bad in ({"finished": False}, {"diverged": True}, {"identity_max_abs_diff": 1e-3}, {"finite": False},
                {"detectors_agree": False}, {"in_domain": False}):
        runs = {1.0: _run(1.0), 0.5: _run(1.0, **bad)}
        res = X.resolution_stability(runs, RULES)
        assert not res["ok"] and res["outcome"] == "corrida_refinada_invalida", bad


def test_seven_levels_are_separate_and_the_last_three_are_declared_not_evaluable():
    r = _run(1.0, persistence={"ends_on_Ep_side": False, "n_returns": 1}, angular={"theta_monotone": True},
             florencia={"coincide": 2})
    lv = X.result_levels(r, RULES)
    assert lv["1_existencia_de_cruce"] and lv["2_cruce_en_la_ventana"] and lv["4_conversion_monotona"]
    assert lv["3_conversion_persistente"] is False                               # cruza pero vuelve
    assert all(lv[k] is None for k in X.NOT_EVALUABLE) and len(X.RESULT_LEVELS) == 7
    assert lv["condicion_geometrica_de_florencia"] is True


def test_the_draft_is_the_final_revision_and_cites_its_history(M):
    doc = json.loads((OUT / "preregistration_draft.json").read_text(encoding="utf-8"))
    rev = doc["revision_2026_12_17"]
    assert rev["supersedes_draft_sha256"] == "0b1a79b278b5fdef5c6e7d34c90130f9dade9d2c24d21e27ce4ecc61edee09ac"
    assert rev["history"][0] == "540f624a35e8b55c3242869cdf19adcf45e8017c33333c116376dfb0e8a11a83"
    assert rev["acta"]["sha256"] == hashlib.sha256((REPO / rev["acta"]["file"]).read_bytes()).hexdigest()
    assert "Apruebo mantener las dos puertas numéricas nuevas" in (REPO / rev["acta"]["file"]).read_text(encoding="utf-8")
    assert {"numeric_gates_2026_12_17", "result_levels_2026_12_17"} <= set(doc["rules"])
    ic = doc["independent_integrator_check"]
    assert ic["all_pass"] and ic["sha256"] == hashlib.sha256((REPO / ic["file"]).read_bytes()).hexdigest()
    orc = doc["pre_freeze_oracles"]
    assert orc["all_pass"] and orc["resolution_rule_2026_12_17"]["all_match"]
    assert all(v["ok"] for v in orc["default_clock_resolution_2026_12_17"].values())
    assert freeze_state.repository_problems("T-CONV-2") == []   # congelada solo con la aprobación del 19-dic


def test_freezing_needs_the_integrator_check(M, monkeypatch, tmp_path):
    monkeypatch.setattr(M, "INTEGRATOR_CHECK", tmp_path / "no_existe.json")
    assert any("integradores adaptativos" in b for b in M.freeze_blockers())


def test_independent_integrators_reproduce_the_stored_check():
    """Rehace la comparación en δ₀ = 0.01 y comprueba los umbrales declarados (no el último bit). Mutante: un Basal
    independiente con la inclinación un 10 % mayor no reproduce la T₀ del reloj."""
    C = _load("check_crossing_integrators", REPO / "scripts" / "check_crossing_integrators.py")
    stored = json.loads((OUT / "pre_freeze_integrator_check.json").read_text(encoding="utf-8"))
    assert stored["all_pass"] and stored["synthetic"]["narrow_excursion"]["sampled_detector_sees_it"] is False
    again = C.default_clock_comparison(0.01)
    assert again["all_agree"] and again["setup"]["params_equal"]
    b = C.basal_independent(0.01)
    mutant = C.basal_independent(0.01, e_bar=1.1)
    assert again["setup"]["T0_rel_diff"] < 1e-12 and not math.isclose(b["T0"], mutant["T0"], rel_tol=1e-3)
