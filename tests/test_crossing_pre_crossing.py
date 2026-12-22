"""T-CONV-2, revisión del 18-dic (docs/decisiones_autor_2026-12-18.md, §1): el control de cruces entre muestras cuenta el
tramo inmediatamente anterior al primer cruce detectado (hallazgo del revisor sobre el borrador f068611b…). En h/4, la
última resolución, ese tramo se juzga contra los bordes de la ventana. La limitación «mismo lado, cerca del borde» se
publica como sensibilidad sin letra. Cada control declara el mutante que lo hace fallar."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from core import crossing_routes as X

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "2026-12-02_crossing_routes"
RULES = {"S_window": [0.95, 1.05], "tol_identity": 1e-6}
F068611B = "f068611b4d8dd6154a91df29196986f60c09d50cbd54180332b9974b95cee738"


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


def _subsample_risk_17dic(S, theta, level=X.THETA_DIAGONAL):
    """Mutante: la función del 17-dic (commit cdd5e00), que excluía el tramo anterior al primer cruce detectado."""
    S, th = np.asarray(S, dtype=float), np.asarray(theta, dtype=float)
    d = np.abs(np.diff(th))
    pad = np.concatenate([[d[0]], d, [d[-1]]])
    vloc = np.maximum(np.maximum(pad[:-2], pad[1:-1]), pad[2:])
    top = np.maximum(th[:-1], th[1:]) + 0.5 * vloc
    below = (th[:-1] < level) & (th[1:] < level)
    k = next((i for i in range(len(th) - 1) if th[i] < level <= th[i + 1]), None)
    scope = np.ones(len(below), dtype=bool) if k is None else np.arange(len(below)) < max(k - 1, 0)
    idx = np.flatnonzero(below & scope & (top >= level))
    return {"risk": bool(idx.size), "n_intervals": int(idx.size), "first_interval_S": None, "margin": None}


def test_reviewer_case_has_its_numbers_and_now_fails_closed_mutant_17dic_rule(M, monkeypatch):
    """El ejemplo del revisor con sus cifras: 0.9510 (h) y 0.9504 (h/2) dentro, 0.94875 (h/4) fuera. Con la regla del
    18-dic se corre h/4 y la celda queda INDETERMINADO. Mutante (la regla del 17-dic): estable_h2, sin h/4, dentro."""
    smp = M.reviewer_case_samples(0.0)
    S = {f: X.first_up_crossing(*smp[f]) for f in (1.0, 0.5, 0.25)}
    assert [round(S[f], 6) for f in (1.0, 0.5, 0.25)] == [0.951, 0.9504, 0.94875]
    assert [X.window_class(S[f], RULES["S_window"]) for f in (1.0, 0.5, 0.25)] == ["dentro", "dentro", "antes"]
    c = M.run_sampled_cell(smp, RULES)
    assert c["calls"] == [1.0, 0.5, 0.25] and c["row"]["resolution"]["outcome"] == "cruce_anterior_en_h4"
    assert (0.01, 1.0) in X.gate_failures([{"delta0": 0.01, "scale": 1.0, **c["row"]}], RULES)
    monkeypatch.setattr(X, "subsample_crossing_risk", _subsample_risk_17dic)
    c = M.run_sampled_cell(smp, RULES)
    assert c["calls"] == [1.0, 0.5] and c["row"]["resolution"]["outcome"] == "estable_h2"
    assert c["row"]["levels"]["2_cruce_en_la_ventana"] is True                  # la clase que la regla del 17-dic daba


def test_centred_case_isolates_the_pre_crossing_interval_mutant_17dic_rule(M, monkeypatch):
    """En el centro de la ventana la clase no cambia y la sensibilidad de borde no marca: solo el tramo anterior al cruce
    pide h/4. Mutante: la regla del 17-dic adopta S = 1.0010, y h/4 muestra 0.99875 (más que la tolerancia antes)."""
    smp = M.reviewer_case_samples(0.05)
    c = M.run_sampled_cell(smp, RULES)
    res = c["row"]["resolution"]
    assert res["outcome"] == "cruce_anterior_en_h4" and res["sensitivity_same_side_near_edge"] is False
    monkeypatch.setattr(X, "subsample_crossing_risk", _subsample_risk_17dic)
    c = M.run_sampled_cell(smp, RULES)
    assert c["row"]["resolution"]["outcome"] == "estable_h2" and c["row"]["S_first_up"] == pytest.approx(1.001)


def test_pre_crossing_interval_is_flagged_and_reported_apart(M):
    S, th = M.reviewer_case_samples(0.0)[0.5]
    r = X.subsample_crossing_risk(S, th)
    assert r["risk"] and not r["risk_before_pre_crossing"] and r["n_intervals"] == 1
    pc = r["pre_crossing"]
    assert pc["risk"] and pc["margin"] < 0.0
    assert pc["S_range"] == pytest.approx([0.948, 0.9504])
    assert not _subsample_risk_17dic(S, th)["risk"]                             # mutante: el 17-dic no lo ve


def test_the_approach_counts_only_when_the_bound_reaches_the_level():
    """Rampas sin excursiones, muestreo 0.01: con la última muestra a 3/4 de paso del nivel la cota no lo alcanza y no hay
    riesgo; a 1/4 de paso sí, y el riesgo es solo el del tramo anterior al cruce."""
    S = np.linspace(0.0, 1.0, 101)
    late = X.subsample_crossing_risk(S, X.THETA_DIAGONAL * S / 0.6075)
    early = X.subsample_crossing_risk(S, X.THETA_DIAGONAL * S / 0.6025)
    assert not late["risk"] and late["pre_crossing"]["risk"] is False
    assert early["risk"] and early["pre_crossing"]["risk"] and not early["risk_before_pre_crossing"]
    none = X.subsample_crossing_risk(S, 0.5 * np.sin(np.pi * S))
    assert none["pre_crossing"] is None and not none["risk"]


def test_residual_at_h4_is_judged_against_the_edges_mutants_strict_and_blind(M):
    """Mutante estricto (todo el riesgo de h/4 cuenta como anterior a su aproximación): una rampa lisa lejos de los bordes
    queda INDETERMINADO. Mutante ciego (se ignora el tramo): una rampa lisa a 2e-4 del borde pasa sin poder excluir un
    cruce anterior fuera de la ventana."""
    far = M.ramp_samples(1.0003)
    c = M.run_sampled_cell(far, RULES)
    assert c["row"]["resolution"]["outcome"] == "estable_h4" and "residual_pre_crossing_h4" in c["row"]["resolution"]
    runs = {f: M.sampled_run(*far[f]) for f in far}
    strict = {f: dict(r, subsample=dict(r["subsample"], risk_before_pre_crossing=r["subsample"]["risk"])) for f, r in runs.items()}
    assert X.resolution_stability(strict, RULES)["outcome"] == "cercania_no_resuelta"
    edge = M.ramp_samples(0.9502)
    assert M.run_sampled_cell(edge, RULES)["row"]["resolution"]["outcome"] == "cruce_previo_posible_en_el_borde"
    runs = {f: M.sampled_run(*edge[f]) for f in edge}
    blind = dict(runs)
    blind[0.25] = dict(runs[0.25], subsample=dict(runs[0.25]["subsample"], pre_crossing=None))
    assert X.resolution_stability(blind, RULES)["outcome"] == "estable_h4"


def test_strict_residual_would_block_half_of_the_smooth_crossings_that_reach_h4(M):
    """Con pendiente constante la cota marca el tramo anterior al cruce cuando la última muestra queda a menos de medio
    paso del nivel: la mitad de las fases en h/2 y, de esas, la mitad en h/4. La regla del 18-dic no deja ninguna celda
    INDETERMINADO lejos de los bordes; el mutante estricto dejaría la mitad de las que llegan a h/4."""
    phases = [1.0 + 0.004 * (j + 0.5) / 40 for j in range(40)]                   # cruces repartidos en un tramo de h
    flagged_h2 = to_h4 = strict_fail = ok = 0
    for sc in phases:
        c = M.run_sampled_cell(M.ramp_samples(sc), RULES)
        res = c["row"]["resolution"]
        ok += res["ok"]
        flagged_h2 += bool(res["by_step"]["0.5"]["subsample"]["pre_crossing"]["risk"])
        if 0.25 in c["calls"]:
            to_h4 += 1
            strict_fail += bool(res["by_step"]["0.25"]["subsample"]["pre_crossing"]["risk"])
    assert ok == len(phases)
    assert 0.4 <= flagged_h2 / len(phases) <= 0.6 and to_h4 == flagged_h2
    assert 0.4 <= strict_fail / to_h4 <= 0.6


def test_same_side_near_edge_is_published_without_letter_mutant_zero_K(monkeypatch):
    """La limitación que señala la revisión de ChatGPT del 18-dic se publica como sensibilidad: no pide h/4 ni cambia el
    desenlace. Mutante: con K = 0 no marcaría nunca dos resoluciones pegadas al borde."""
    runs = {1.0: _run(0.9510), 0.5: _run(0.9504)}
    assert not X.needs_quarter_step(runs[1.0], runs[0.5], RULES)
    res = X.resolution_stability(runs, RULES)
    assert res["outcome"] == "estable_h2" and res["sensitivity_same_side_near_edge"] is True
    assert X.resolution_stability({1.0: _run(1.0), 0.5: _run(1.0004)}, RULES)["sensitivity_same_side_near_edge"] is False
    monkeypatch.setattr(X, "EDGE_SEPARATION_K", 0.0)
    assert X.resolution_stability(runs, RULES)["sensitivity_same_side_near_edge"] is False


def test_level_summary_also_counts_resolved_cells_only_mutant_all_rows(M):
    """Mutante: contar todas las filas da por «cruce en la ventana» la celda del revisor, que la puerta no resuelve."""
    bad = M.run_sampled_cell(M.reviewer_case_samples(0.0), RULES)["row"]
    good = M.run_sampled_cell(M.ramp_samples(1.0003), RULES)["row"]
    s = M._resolution_summary([{"delta0": 0.01, "scale": 1.0, **bad}, {"delta0": 0.01, "scale": 2.0, **good}])
    assert s["unresolved_rows"] == 1 and s["sensitivity_same_side_near_edge"]["n"] == 1
    assert s["result_levels"]["2_cruce_en_la_ventana"] == 2
    assert s["result_levels_resolved_only"]["2_cruce_en_la_ventana"] == 1


def test_the_17dic_cases_keep_their_outcomes_and_the_18dic_cases_match(M):
    r17 = M._resolution_rule_cases(RULES)
    r18 = M._resolution_rule_cases_2026_12_18(RULES)
    assert r17["all_match"] and len(r17["expected"]) == 13
    assert r18["all_match"], {k: (v, r18["got"][k]) for k, v in r18["expected"].items() if r18["got"][k] != v}
    assert {"muestras_revisor_borde", "muestras_revisor_centro", "muestras_rampa_lisa",
            "muestras_rampa_junto_al_borde"} <= set(r18["expected"])


def test_the_draft_carries_the_18dic_revision_and_is_not_f068611b(M):
    doc = json.loads((OUT / "preregistration_draft.json").read_text(encoding="utf-8"))
    rev = doc["revision_2026_12_18"]
    assert rev["supersedes_draft_sha256"] == F068611B
    assert rev["history"] == ["540f624a35e8b55c3242869cdf19adcf45e8017c33333c116376dfb0e8a11a83",
                              "0b1a79b278b5fdef5c6e7d34c90130f9dade9d2c24d21e27ce4ecc61edee09ac", F068611B]
    acta = REPO / rev["acta"]["file"]
    assert rev["acta"]["sha256"] == hashlib.sha256(acta.read_bytes()).hexdigest()
    text = acta.read_text(encoding="utf-8")
    assert "omite el intervalo inmediatamente anterior al primer cruce detectado" in text
    assert "Comprueba que el borrador regenerado coincide exactamente con la huella aprobada antes de congelarlo." in text
    assert {"numeric_gates_2026_12_18", "sensitivity_without_letter_2026_12_18"} <= set(doc["rules"])
    orc = doc["pre_freeze_oracles"]
    assert orc["all_pass"] and orc["resolution_rule_2026_12_17"]["all_match"] and orc["resolution_rule_2026_12_18"]["all_match"]
    assert hashlib.sha256((OUT / "preregistration_draft.json").read_bytes()).hexdigest() != F068611B
    blockers = M.freeze_blockers()
    if (OUT / "preregistration.json").exists():           # congelada con la aprobación del 19-dic
        assert any("ya está congelada" in b for b in blockers)
        assert not any("protocolo cambió" in b or "integradores adaptativos" in b for b in blockers)
    else:
        assert all("aprobación del autor" in b for b in blockers)        # solo falta la aprobación
