"""Prueba ciega de λ (T-CASC-1; PR-4 del Plan de pruebas del 29-nov-2026): las leyes de pesos sin el 10, la regla de R6
sin tocar, el borrador sin divergencia y los candados. Ningún test corre una ley: la prueba sigue ciega."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from core import cascade_weight_laws as W
from core.enabling_cascade import CascadeConfig, scale_law_shares
from core.s_clock import ClockConfig
from mcmc_ontology import constants as C
from tests import freeze_state

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "run_blind_lambda.py"
OUT = REPO / "results" / "2026-12-02_blind_lambda"
R6 = REPO / "results" / "2026-11-13_enabling_cascade_round2"


def _module():
    spec = importlib.util.spec_from_file_location("run_blind_lambda", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def M():
    return _module()


# ------------------------------------------------------------------ las leyes
def test_the_two_defined_laws_and_the_pending_one():
    L = W.laws()
    assert L["cadena"]["weights"] == [2, 4, 8, 16] and L["cadena"]["runnable"]
    assert L["cadena"]["shares"] == pytest.approx([x / 30 for x in (2, 4, 8, 16)], abs=1e-15)
    assert L["cadena"]["nominal_ratios"] == pytest.approx([3.0, 7.0 / 3.0], abs=1e-12)          # la Cadena duplica
    assert L["marginalidad"]["weights"] == [6.0, 4.0, 2.0, 0.0] and not L["marginalidad"]["runnable"]
    assert L["marginalidad"]["nominal_ratios"] == pytest.approx([5.0 / 3.0, 1.2], abs=1e-12)
    assert L["herencia"]["status"] == "pendiente de definición" and L["herencia"]["shares"] is None
    with pytest.raises(W.PendingDefinition):
        W.inheritance_shares(1.0, 0.01, [1.0, 1.0, 1.0])


def test_no_law_contains_the_decade(monkeypatch):
    ref = W.laws()
    for lam in (7.0, 13.0):
        monkeypatch.setattr(C, "LAMBDA_DECADE", lam)
        assert W.laws() == ref                                       # el λ del canon no entra en ningún reparto


def test_algebra_chain_comes_from_florencia(monkeypatch):
    assert W.algebra_chain_dimensions() == (2, 4, 8, 16)
    monkeypatch.setattr(W, "chain_generators", lambda d: [None] * d)   # mutante: sin el generador entrópico
    with pytest.raises(ValueError):
        W.algebra_chain_dimensions()


def test_nominal_ratios_reproduce_the_written_r6_expectation():
    for lam in (5.0, 7.0, 10.0, 14.0, 20.0):                          # «1 + λ y λ + 1/(1 + λ)», E13 de R6
        assert W.nominal_ratios(scale_law_shares(lam)) == pytest.approx([1.0 + lam, lam + 1.0 / (1.0 + lam)], rel=1e-12)


# ------------------------------------------------------------------ la regla y los brazos son los de R6
def test_rules_grid_base_and_arms_are_r6_round2(M):
    r6 = json.loads((R6 / "preregistration.json").read_text(encoding="utf-8"))
    d = M.build_draft()
    assert d["rules"] == r6["rules"]                                  # la misma regla de letras, sin tocar
    assert d["declared"]["delta0_grid"] == r6["declared"]["delta0_grid"]
    assert d["declared"]["base"] == {k: v for k, v in r6["declared"]["base"].items() if k != "lam_scale"}
    assert "lam_scale" not in json.dumps(d["declared"]["arms"])
    assert set(d["declared"]["arms"]) == {"cadena"}                    # la única ley definida y que se puede correr
    for name, arm in d["declared"]["arms"]["cadena"].items():
        r6arm = r6["declared"]["arms"][name]
        assert arm["clock"] == r6arm["clock"]
        assert {k: v for k, v in arm["model"].items() if k != "shares"} == {k: v for k, v in r6arm["model"].items() if k != "shares"}
        want = [1.0, 1.0, 1.0, 1.0] if name == "pesos_iguales" else W.laws()["cadena"]["shares"]
        assert arm["model"]["shares"] == want
        # cada brazo es una configuración válida del instrumento (sin correrla)
        cfg = CascadeConfig(clock=ClockConfig(delta0=0.01, **{**d["declared"]["base_clock"], **arm["clock"]}),
                            **{**d["declared"]["base"], **{k: tuple(v) if isinstance(v, list) else v for k, v in arm["model"].items()}})
        assert len(cfg.shares) == 4


def test_the_analysis_uses_the_r6_cell_function_on_the_r6_runs(M):
    """Aplicada a las corridas públicas de la ronda 2 de R6, la función de celda del análisis da sus letras."""
    r6 = M.r6_frozen()
    a6 = json.loads((R6 / "analysis.json").read_text(encoding="utf-8"))

    def load(d0, name):
        p = R6 / "runs" / f"d{d0}_{name}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    cells, letter = M.law_cells(M.r6_module(), r6["rules"], r6["declared"]["delta0_grid"], load)
    assert [c["letter"] for c in cells] == [c["letter"] for c in a6["cells"]] and letter == a6["letter_global"] == "A"


def test_test_letter_is_the_best_law(M):
    assert M.best_letter(["C", "A", "INDETERMINADO"]) == "A"
    assert M.best_letter(["C", "INDETERMINADO"]) == "INDETERMINADO"
    assert M.best_letter(["C", "B", "C"]) == "B" and M.best_letter(["C", "C"]) == "C"


# ------------------------------------------------------------------ borrador y candados
def test_draft_on_disk_is_the_generated_one(M):
    on_disk = (OUT / "preregistration_draft.json").read_text(encoding="utf-8")
    assert on_disk == json.dumps(M.build_draft(), ensure_ascii=False, indent=2) + "\n"
    sha = M._sha(OUT / "preregistration_draft.json")
    assert sha in (OUT / "preregistration_draft.md").read_text(encoding="utf-8")


def test_scope_note_of_law_iii_is_in_the_document_and_not_in_the_json(M):
    """Punto 3 de la orden del 5-dic: la nota de alcance va literal en el documento y deja el JSON (y su sha256) igual."""
    note = M.scope_note()
    assert note.startswith("`[C0]=0` en d=3 significa acoplamiento adimensional y NO C0=0.")
    assert f"añadir nota matemática: {note}" in M.ORDER_5DIC.read_text(encoding="utf-8")
    assert note in (OUT / "preregistration_draft.md").read_text(encoding="utf-8")
    assert "NO C0=0" not in (OUT / "preregistration_draft.json").read_text(encoding="utf-8")
    # el borrador del 18-dic (opción C ampliada); el anterior, 5a277fe0…, queda en el historial del borrador
    assert M._sha(OUT / "preregistration_draft.json") == "1fe02631e4fe315f6f21f6c22332795937dc24026987bdee819590c72e023303"
    assert "5a277fe0c0fd3b77f025f83f6aeca414c4ea8dbd06cc9e290a74273a64df785e" in [h["sha256"] for h in M.DRAFT_HISTORY]
    assert W.laws()["marginalidad"]["weights"] == [6.0, 4.0, 2.0, 0.0] and M.ZERO_WEIGHT_READING == "C"


def test_frozen_as_approved_and_run_only_with_the_execution_approval():
    """Acta del 19-dic, §2: congelada con la aprobación del autor. Acta de continuación de la tarde, §2: las leyes ciegas se
    corren solo con la aprobación de la ejecución, que cita la preinscripción congelada (tests/freeze_state.py, con sus
    mutantes); cada corrida y el análisis la citan también."""
    assert freeze_state.repository_problems("T-CASC-1") == []
    if (OUT / "runs").exists() or (OUT / "analysis.json").exists():
        frozen = freeze_state.sha256(OUT / "preregistration.json")
        approval = freeze_state.REPO / freeze_state.APPROVED["T-CASC-1"]["run_approval"]
        assert frozen in approval.read_text(encoding="utf-8")


def _sandbox(M, tmp_path, monkeypatch):
    out = tmp_path / "blind"
    out.mkdir()
    (out / "preregistration_draft.json").write_text((OUT / "preregistration_draft.json").read_text(encoding="utf-8"), encoding="utf-8")
    for name, p in (("OUTDIR", out), ("DRAFT", out / "preregistration_draft.json"), ("DRAFT_MD", out / "preregistration_draft.md"),
                    ("PREREG", out / "preregistration.json"), ("RUNS", out / "runs"), ("APPROVAL", tmp_path / "aprobacion.md")):
        monkeypatch.setattr(M, name, p)
    return out


def test_prereg_fails_closed_and_freezes_only_the_approved_draft(M, tmp_path, monkeypatch):
    """En un directorio aparte: sin aprobación no congela; con el protocolo cambiado tampoco; una ley pendiente no se
    congela; con la aprobación del sha vigente congela una vez y no sobrescribe."""
    repo_pre = OUT / "preregistration.json"
    before = M._sha(repo_pre) if repo_pre.exists() else None
    out = _sandbox(M, tmp_path, monkeypatch)
    assert M.LAWS_TO_FREEZE == ("cadena", "marginalidad") and M.ZERO_WEIGHT_READING == "C"     # instrucción del 3-dic
    with pytest.raises(SystemExit, match="aprobación del autor"):
        M.cmd_prereg()
    sha = M._sha(out / "preregistration_draft.json")
    M.APPROVAL.write_text(f"Apruebo el borrador {sha}\n", encoding="utf-8")
    monkeypatch.setattr(M, "LAWS_TO_FREEZE", ("herencia", "cadena", "marginalidad"))
    with pytest.raises(SystemExit, match="pendientes de definición") as e:
        M.cmd_prereg()
    assert "protocolo cambió" in str(e.value)                          # y el borrador aprobado ya no es el vigente
    monkeypatch.setattr(M, "LAWS_TO_FREEZE", ("cadena", "marginalidad"))
    assert M.freeze_blockers() == []
    M.cmd_prereg()
    frozen = json.loads(M.PREREG.read_text(encoding="utf-8"))
    assert frozen["status"] == "congelada" and frozen["draft_sha256"] == sha
    assert frozen["approval"]["sha256"] == M._sha(M.APPROVAL) and frozen["declared"]["laws_to_freeze"] == ["cadena", "marginalidad"]
    with pytest.raises(SystemExit, match="ya está congelada"):
        M.cmd_prereg()
    assert (M._sha(repo_pre) if repo_pre.exists() else None) == before   # el del repositorio no cambia


def test_run_and_analyze_fail_closed_without_prereg(M, tmp_path, monkeypatch):
    _sandbox(M, tmp_path, monkeypatch)
    for cmd in (M.cmd_run, M.cmd_analyze):
        with pytest.raises(SystemExit, match="falta la preinscripción"):
            cmd()
    assert not M.RUNS.exists()


def test_zero_weight_law_takes_the_frozen_reading_without_runs(M, tmp_path, monkeypatch):
    """Con una preinscripción congelada sintética (solo la ley iii, lectura C), el análisis da C sin corridas y el guion
    del registro de hipótesis lee esa letra."""
    out = _sandbox(M, tmp_path, monkeypatch)
    doc = json.loads((OUT / "preregistration_draft.json").read_text(encoding="utf-8"))
    doc = copy.deepcopy(doc)
    doc["declared"].update({"laws_to_freeze": ["marginalidad"], "zero_weight_reading": "C"})
    M.PREREG.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    M.cmd_analyze()
    a = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert a["letter"] == "C" and a["letters_by_law"] == {"marginalidad": "C"}
    spec = importlib.util.spec_from_file_location("update_hypotheses", REPO / "scripts" / "update_hypotheses.py")
    U = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(U)
    assert U.read_letter(out) == "C"
