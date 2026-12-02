"""El registro de hipótesis (PR-0a del Plan de pruebas del 29-nov-2026): esquema, vocabulario, citas literales del
autor, reglas de actualización y vista sin divergencia. Cada regla se comprueba también con un registro mutado que debe
fallar."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("update_hypotheses", REPO / "scripts" / "update_hypotheses.py")
U = importlib.util.module_from_spec(spec)
spec.loader.exec_module(U)


@pytest.fixture(scope="module")
def reg():
    return U.load_registry()


def _ids(reg):
    return [h["hypothesis_id"] for h in reg["hypotheses"]]


def _row(reg, hid):
    return next(h for h in reg["hypotheses"] if h["hypothesis_id"] == hid)


def test_registry_is_valid_and_has_the_rows_of_the_plan(reg):
    assert U.validate(reg) == []
    expected = {"H-ORIG-0", "H-ORIG-1", "H-ORIG-2", "H-ORIG-3", "H-CONV-1", "H-CASC-1", "H-DIM-1", "H-FLOR-1", "H-VIC-1",
                "H-DARK-1", "H-DARK-2", "H-CRON-1", "H-ORIG-INT-002", "H-ORIG-C4-001", "H-ORIG-T3-001"}
    assert set(_ids(reg)) == expected
    assert set(_row(reg, "H-ORIG-1")["components"]) == {"C1a", "C1b", "C1c"}
    assert len(_row(reg, "H-ORIG-INT-002")["acceptance_gates"]) == 8


def test_starting_states_are_those_of_the_29nov_report(reg):
    s = {h["hypothesis_id"]: {d: h["status"][d]["estado"] for d in U.DIMENSIONS} for h in reg["hypotheses"]}
    assert s["H-CONV-1"] == {"ontologia": "definida", "matematica": "incompleta", "fisica": "pendiente",
                             "computacion": "implementada", "empiria": "sin contrastar"}
    assert s["H-CASC-1"]["matematica"] == "condicional" and _row(reg, "H-CASC-1")["status"]["matematica"]["detalle"] == "Condicional: λ = 10 calibrado"
    assert s["H-DARK-2"]["fisica"] == "equivalente" and s["H-CRON-1"]["ontologia"] == "condicional"
    assert all(v["empiria"] == "sin contrastar" for v in s.values())                 # nada propio contrastado aún


def test_author_texts_are_literal_or_declared_pending(reg):
    in_repo = [h for h in reg["hypotheses"] if h["author_text"] and not str(h["author_text_ref"]).startswith("externo")]
    assert {h["hypothesis_id"] for h in in_repo} == {"H-CASC-1", "H-DIM-1", "H-DARK-1"}
    for h in in_repo:
        assert h["author_text"] in (REPO / h["author_text_ref"]).read_text(encoding="utf-8")
    pending = [h["hypothesis_id"] for h in reg["hypotheses"] if h["author_text"] is None]
    assert "H-ORIG-2" in pending and "H-CONV-1" in pending
    # mutante: un texto del autor retocado se detecta
    bad = copy.deepcopy(reg)
    _row(bad, "H-CASC-1")["author_text"] = _row(bad, "H-CASC-1")["author_text"].replace("provisionalmente", "definitivamente")
    assert any("literalmente" in e for e in U.validate(bad))
    bad = copy.deepcopy(reg)
    _row(bad, "H-ORIG-2")["author_text_status"] = "registrado"
    assert any("pendiente" in e for e in U.validate(bad))


def test_letters_never_touch_the_ontology_and_only_declared_dimensions(reg):
    bad = copy.deepcopy(reg)
    t = _row(bad, "H-DARK-1")["tests"][0]
    t["dimensions"] = ["empiria", "ontologia"]
    assert any("ontología" in e for e in U.validate(bad))
    bad = copy.deepcopy(reg)
    _row(bad, "H-DARK-1")["tests"][0]["letter_effects"]["A"]["fisica"] = "consistente"
    assert any("no está declarado" in e for e in U.validate(bad))
    bad = copy.deepcopy(reg)
    _row(bad, "H-DARK-1")["tests"][0]["letter_effects"]["B"] = {"empiria": "compatible"}
    assert any("solo A y C" in e for e in U.validate(bad))


def test_vocabulary_and_claims_are_enforced(reg):
    bad = copy.deepcopy(reg)
    _row(bad, "H-VIC-1")["status"]["fisica"]["estado"] = "probada"
    assert any("fuera del vocabulario" in e for e in U.validate(bad))
    bad = copy.deepcopy(reg)
    _row(bad, "H-VIC-1")["claims"].append("fila-que-no-existe")
    assert any("inexistentes" in e for e in U.validate(bad))


def test_r6_letters_are_proposed_as_history_only(reg):
    props = {(p["hypothesis_id"], p["test_id"]): p for p in U.propose(reg)}
    r1, r2 = props[("H-CASC-1", "R6-ronda-1")], props[("H-CASC-1", "R6-ronda-2")]
    assert r1["letter"] == "INDETERMINADO" and r2["letter"] == "A"
    assert r1["changes"] == {} and r2["changes"] == {}                  # la A de la ronda 2 no es ciega: no cambia estados
    assert r2["history_entry"]["effect"] == "sin cambio de estado"


def test_update_rules_on_a_synthetic_result(reg, tmp_path):
    """A con efectos declarados → cambia solo esas dimensiones; B o INDETERMINADO → solo history."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "claims_registry.yaml").write_text((REPO / "docs" / "claims_registry.yaml").read_text(encoding="utf-8"),
                                                             encoding="utf-8")
    rd = tmp_path / "results" / "x"
    rd.mkdir(parents=True)
    (rd / "preregistration.json").write_text("{}", encoding="utf-8")
    r = copy.deepcopy(reg)
    t = _row(r, "H-DARK-1")["tests"][0]
    t["results_dir"] = "results/x"
    for letter, want in (("A", {"empiria": {"de": "sin contrastar", "a": "favorecida"}}),
                         ("C", {"empiria": {"de": "sin contrastar", "a": "excluida"}}), ("B", {}), ("INDETERMINADO", {})):
        (rd / "analysis.json").write_text(json.dumps({"letter": letter}), encoding="utf-8")
        p = [x for x in U.propose(r, root=tmp_path) if x["test_id"] == "T-DARK-1"]
        assert len(p) == 1 and p[0]["changes"] == want
    (rd / "analysis.json").write_text(json.dumps({"letter": "A", "synthetic": True}), encoding="utf-8")
    assert not [x for x in U.propose(r, root=tmp_path) if x["test_id"] == "T-DARK-1"]   # un ensayo sintético no cuenta


def test_matrix_view_does_not_diverge(reg):
    assert U.MATRIX.read_text(encoding="utf-8") == U.render_matrix(reg)
