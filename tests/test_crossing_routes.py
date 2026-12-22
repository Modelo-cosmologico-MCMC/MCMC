"""Rutas de cruce (T-CONV-2; PR-2 del Plan de pruebas del 29-nov-2026): el detector, la lectura de Florencia, la regla de
letras sobre corridas sintéticas, las configuraciones de los brazos (sin correr el flujo), el borrador y los candados.
Ningún test corre un brazo."""

import copy
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from core import crossing_routes as X
from core.s_clock import ClockConfig, SClock
from tests import freeze_state

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "run_crossing_routes.py"
OUT = REPO / "results" / "2026-12-02_crossing_routes"
RULES = {"S_window": [0.95, 1.05], "tol_identity": 1e-6, "T0_rel_tol": 0.10}
GRID = [0.003, 0.01, 0.0554]


def _module():
    spec = importlib.util.spec_from_file_location("run_crossing_routes", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def M():
    return _module()


# ------------------------------------------------------------------ detector y Florencia
def test_detector_on_imposed_transient_and_flat_profiles():
    S = np.linspace(0.0, 1.2, 12001)
    assert X.first_up_crossing(S, X.theta_imposed(S, 1.0)) == pytest.approx(1.0, abs=1e-6)     # brazo d: por construcción
    th = 0.9 * np.sin(math.pi * S / 1.2)                                                        # sube, cruza y vuelve
    cr = X.crossings(S, th)
    assert [c["direction"] for c in cr] == ["up", "down"]
    assert X.first_up_crossing(S, th) == pytest.approx(1.2 / math.pi * math.asin(math.pi / 4 / 0.9), abs=1e-6)
    assert X.first_up_crossing(S, 0.5 * np.ones_like(S)) is None and X.crossings(S, 0.5 * np.ones_like(S)) == []


def test_florencia_reading_is_the_diagonal_crossing_for_a_classical_path():
    S = np.linspace(0.0, 1.2, 4001)
    th = 0.9 * np.sin(math.pi * S / 1.2)
    rho = 1.0 + S                                                   # ρ > 0: ρ²·cos 2θ cambia de signo donde θ cruza π/4
    assert X.florencia_sign_changes(S, rho, th) == pytest.approx([c["S"] for c in X.crossings(S, th)], abs=1e-6)


# ------------------------------------------------------------------ regla de letras sobre corridas sintéticas
def _row(d0, scale, S_up=None, **kw):
    r = {"delta0": d0, "scale": scale, "crossed": S_up is not None, "S_first_up": S_up, "identity_max_abs_diff": 1e-12,
         "theta_nuc": 0.0, "T0_over_law": 1.0, "finished": True, "diverged": False}
    r.update(kw)
    return r


def _rules(grid_scales):
    return dict(RULES, scale_grid=grid_scales)


def test_letter_A_needs_one_scale_for_the_three_delta0():
    rows = [_row(d, s, 1.0 if s == 2.0 else 0.8) for d in GRID for s in (1.0, 2.0)]
    L = X.arm_letter(rows, _rules([1.0, 2.0]), GRID)
    assert L["letter"] == "A" and L["common_scale"] == [2.0]


def test_letter_B_two_scales_outside_window_or_failed_condition():
    in_window = {0.003: 1.0, 0.01: 2.0, 0.0554: 1.0}                  # un valor distinto en δ₀ = 0.01: dos escalas
    rows = [_row(d, s, 1.0 if s == in_window[d] else 0.8) for d in GRID for s in (1.0, 2.0)]
    assert X.arm_letter(rows, _rules([1.0, 2.0]), GRID)["letter"] == "B"
    rows = [_row(d, s, 0.88) for d in GRID for s in (1.0, 2.0)]        # cruza antes de la ventana
    L = X.arm_letter(rows, _rules([1.0, 2.0]), GRID)
    assert L["letter"] == "B" and L["S_first_up_range"] == [0.88, 0.88]
    rows = [_row(d, s, 1.0, T0_over_law=1.2) for d in GRID for s in (1.0, 2.0)]      # T₀ fuera de tolerancia
    assert X.arm_letter(rows, _rules([1.0, 2.0]), GRID)["letter"] == "B"


def test_letter_C_and_INDETERMINADO():
    rows = [_row(d, s) for d in GRID for s in (1.0, 2.0)]
    assert X.arm_letter(rows, _rules([1.0, 2.0]), GRID)["letter"] == "C"
    rows[0]["identity_max_abs_diff"] = 1e-3
    assert X.arm_letter(rows, _rules([1.0, 2.0]), GRID)["letter"] == "INDETERMINADO"
    assert X.arm_letter(rows[1:], _rules([1.0, 2.0]), GRID)["letter"] == "INDETERMINADO"        # falta una corrida
    assert X.best_letter(["C", "B"]) == "B" and X.best_letter(["INDETERMINADO", "C"]) == "INDETERMINADO"


# ------------------------------------------------------------------ configuraciones (sin correr el flujo)
def test_every_arm_config_builds_in_the_grid(M):
    for arm in X.ARMS_WITH_LETTER:
        for d in M.DELTA0_GRID:
            for s in (M.SCALE_GRIDS[arm][0], M.SCALE_GRIDS[arm][-1]):
                kw = X.arm_clock_kwargs(arm, s, M.ANGULAR_A_ARM_A if arm == "a" else None)
                SClock(ClockConfig(delta0=d, **kw))                    # punto de escape y paisaje: sin flujo
    with pytest.raises(ValueError):
        X.arm_clock_kwargs("a", 0.9)                                    # el brazo a lleva su A fija


def test_default_clock_T0_against_the_law_is_measured_before_freezing(M):
    t0 = M.default_clock_T0_over_law()
    assert t0["0.003"] == pytest.approx(1.0737, abs=1e-4) and t0["0.01"] == pytest.approx(1.1333, abs=1e-4)
    assert t0["0.0554"] == pytest.approx(1.3043, abs=1e-4)              # el criterio literal del 10 % falla sin brazo


# ------------------------------------------------------------------ borrador y candados
def test_draft_on_disk_is_the_generated_one_and_the_freeze_is_the_approved_one(M):
    on_disk = (OUT / "preregistration_draft.json").read_text(encoding="utf-8")
    assert on_disk == json.dumps(M.build_draft(), ensure_ascii=False, indent=2) + "\n"
    assert M._sha(OUT / "preregistration_draft.json") in (OUT / "preregistration_draft.md").read_text(encoding="utf-8")
    assert freeze_state.repository_problems("T-CONV-2") == []   # congelada solo con la aprobación del 19-dic


def _sandbox(M, tmp_path, monkeypatch):
    out = tmp_path / "routes"
    out.mkdir()
    (out / "preregistration_draft.json").write_text((OUT / "preregistration_draft.json").read_text(encoding="utf-8"), encoding="utf-8")
    for name, p in (("OUTDIR", out), ("DRAFT", out / "preregistration_draft.json"), ("DRAFT_MD", out / "preregistration_draft.md"),
                    ("PREREG", out / "preregistration.json"), ("RUNS", out / "runs"), ("APPROVAL", tmp_path / "aprobacion.md")):
        monkeypatch.setattr(M, name, p)
    return out


def test_prereg_fails_closed_and_freezes_only_the_approved_draft(M, tmp_path, monkeypatch):
    """En un directorio aparte: sin aprobación no congela; cambiar la lectura de T₀ invalida el borrador aprobado; con la
    aprobación del sha vigente congela una vez y no sobrescribe."""
    repo_pre = OUT / "preregistration.json"
    before = M._sha(repo_pre) if repo_pre.exists() else None
    out = _sandbox(M, tmp_path, monkeypatch)
    assert M.T0_REFERENCE == "default_clock" and M.ANGULAR_A_ARM_A == 1.0                  # instrucción del autor del 3-dic
    with pytest.raises(SystemExit, match="aprobación del autor"):
        M.cmd_prereg()
    sha = M._sha(out / "preregistration_draft.json")
    M.APPROVAL.write_text(f"Apruebo {sha}\n", encoding="utf-8")
    monkeypatch.setattr(M, "T0_REFERENCE", "law")
    with pytest.raises(SystemExit, match="protocolo cambió"):
        M.cmd_prereg()
    monkeypatch.setattr(M, "T0_REFERENCE", "default_clock")
    assert M.freeze_blockers() == []
    M.cmd_prereg()
    frozen = json.loads(M.PREREG.read_text(encoding="utf-8"))
    assert frozen["status"] == "congelada" and frozen["draft_sha256"] == sha and frozen["declared"]["T0_reference"] == "default_clock"
    with pytest.raises(SystemExit, match="ya está congelada"):
        M.cmd_prereg()
    assert (M._sha(repo_pre) if repo_pre.exists() else None) == before   # el del repositorio no cambia


def test_T0_criterion_uses_the_declared_reference_and_the_law_deviation_is_kept_apart():
    """Una corrida que no deforma T₀ respecto del reloj por defecto pasa el criterio aunque se aparte un 30 % de c̄δ₀³."""
    r = _row(0.0554, 1.0, 1.0, T0_over_law=1.30, T0_over_default_clock=1.0)
    assert X.cell_ok(r, dict(RULES, T0_field="T0_over_default_clock"))["T0_within"]
    assert not X.cell_ok(r, dict(RULES, T0_field="T0_over_law"))["T0_within"]


def test_run_and_analyze_fail_closed_without_prereg(M, tmp_path, monkeypatch):
    _sandbox(M, tmp_path, monkeypatch)
    for cmd in (M.cmd_run, M.cmd_analyze):
        with pytest.raises(SystemExit, match="falta la preinscripción"):
            cmd()
    assert not M.RUNS.exists()


def test_analysis_on_synthetic_frozen_runs(M, tmp_path, monkeypatch):
    """Una preinscripción sintética congelada y corridas sintéticas: b cruza en la ventana con una escala común (A), c no
    cruza (C), a cruza antes (B, marcada). La letra de T-CONV-2 es la mejor de b y c, y el registro de hipótesis la lee."""
    out = _sandbox(M, tmp_path, monkeypatch)
    doc = copy.deepcopy(json.loads((OUT / "preregistration_draft.json").read_text(encoding="utf-8")))
    doc["declared"]["T0_reference"] = "default_clock"
    M.PREREG.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    psha = M._sha(M.PREREG)
    ref = doc["declared"]["default_clock_T0_over_law"]
    for arm in ("a", "b", "c"):
        grid = doc["declared"]["arms"][arm]["scale_grid"]
        for d in doc["declared"]["delta0_grid"]:
            S_up = {"a": lambda s: 0.88, "b": lambda s: 1.0 if s == grid[3] else 0.7, "c": lambda s: None}[arm]
            rows = [dict(_row(d, s, S_up(s), T0_over_law=ref[str(d)]), florencia_sign_changes_S=[] if S_up(s) is None else [S_up(s)])
                    for s in grid]
            (M.RUNS / arm).mkdir(parents=True, exist_ok=True)
            (M.RUNS / arm / f"d{d}.json").write_text(json.dumps({"preregistration_sha256": psha, "rows": rows}), encoding="utf-8")
    M.cmd_analyze()
    a = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert a["letters_by_arm"] == {"a": "B", "b": "A", "c": "C"} and a["letter"] == "A"
    assert a["control_d_S_crossing"] == pytest.approx(1.0, abs=1e-6) and a["arm_a_mark"] == "pendiente de D-4"
    t0 = a["detail"]["b"]["T0"]                                          # las dos medidas de T₀, publicadas aparte
    assert t0["change_vs_default_clock"] == pytest.approx([0.0, 0.0], abs=1e-12)
    assert t0["deviation_from_law"] == pytest.approx([min(ref.values()) - 1.0, max(ref.values()) - 1.0], abs=1e-12)
    # y corrida a corrida (orden del 5-dic, punto 4): la desviación absoluta de c̄δ₀³ al lado de la variación de la puerta
    grid_b = doc["declared"]["arms"]["b"]["scale_grid"]
    assert t0["criterion_field"] == "T0_over_default_clock" and len(t0["cells"]) == len(grid_b) * len(ref)
    for c in t0["cells"]:
        assert c["deviation_from_law"] == pytest.approx(ref[str(c["delta0"])] - 1.0, abs=1e-12)
        assert c["abs_deviation_from_law"] == pytest.approx(abs(c["deviation_from_law"]), abs=1e-15)
        assert c["change_vs_default_clock"] == pytest.approx(0.0, abs=1e-12) and c["T0_criterion_ok"]
    assert max(c["abs_deviation_from_law"] for c in t0["cells"]) > 0.10      # pasa la puerta sin cumplir la ley: se ven las dos
    spec = importlib.util.spec_from_file_location("update_hypotheses", REPO / "scripts" / "update_hypotheses.py")
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    assert U.read_letter(out) == "A"
