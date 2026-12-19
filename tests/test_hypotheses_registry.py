"""El registro de hipótesis (PR-0a del Plan de pruebas del 29-nov-2026): esquema, vocabulario, citas literales del
autor, reglas de actualización y vista sin divergencia. Cada regla se comprueba también con un registro mutado que debe
fallar."""

import copy
import hashlib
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
    # nada propio contrastado aún, salvo la predicción de R8 que el autor aceptó como incumplida el 16-dic
    assert all(v["empiria"] == "sin contrastar" for k, v in s.items() if k != "H-DARK-1")
    assert s["H-DARK-1"]["empiria"] == "excluida"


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


def test_vocabulary_extensions_are_documented_with_the_cells_that_use_them(reg):
    """Orden del 5-dic, punto 1: la base es la lista del 29-nov, cada extensión está documentada con sus celdas y ningún
    estado cambia. Con un registro mutado (extensión sin documentar o celdas que no coinciden) la validación falla."""
    base = {"ontologia": ["definida", "ambigua", "contradictoria"],
            "matematica": ["demostrada bajo hipótesis", "condicional", "incompleta", "refutada"],
            "fisica": ["consistente", "pendiente", "incompatible"],
            "computacion": ["sin ejecutar", "implementada", "test sintético", "verificada", "reproducida"],
            "empiria": ["sin contrastar", "compatible", "favorecida", "excluida"]}
    assert reg["vocabulary_base"] == base
    for dim in U.DIMENSIONS:                                            # cada término es de la base o una extensión
        assert sorted(reg["vocabulary"][dim]) == sorted(base[dim] + list(reg["vocabulary_extensions"][dim]))
    used = {(d, t): doc["used_by"] for d, e in reg["vocabulary_extensions"].items() for t, doc in e.items() if doc["used_by"]}
    assert used == {("ontologia", "condicional"): ["H-CRON-1"], ("matematica", "demostrada"): ["H-FLOR-1"],
                    ("fisica", "sin contenido propio"): ["H-ORIG-0"], ("fisica", "equivalente"): ["H-DARK-2"],
                    ("computacion", "no requerida"): ["H-ORIG-0"], ("computacion", "no implementada"): ["H-ORIG-1.C1c"],
                    ("computacion", "implementada fuera del repositorio"): ["H-ORIG-1.C1b"]}
    assert reg["vocabulary_manual_v07"]["available"] is True            # la tabla del §24 (informe H-REPO-008), desde el 5-dic
    bad = copy.deepcopy(reg)
    bad["vocabulary"]["fisica"].append("plausible")
    assert any("sin documentar" in e for e in U.validate(bad))
    bad = copy.deepcopy(reg)
    _row(bad, "H-CRON-1")["status"]["ontologia"]["estado"] = "definida"
    assert any("used_by no coincide" in e for e in U.validate(bad))
    bad = copy.deepcopy(reg)
    bad["vocabulary_extensions"]["empiria"]["compatible"] = {"used_by": []}
    assert any("no es una extensión" in e for e in U.validate(bad))


def test_vocabulary_corresponds_to_the_states_of_section_24(reg):
    """Cada término del registro lleva su estado del §24 y la relación; los estados del §24 son los de su transcripción y
    todos tienen término; ningún estado cambia. Con un registro mutado la validación falla."""
    m = reg["vocabulary_manual_v07"]
    text = (REPO / m["source"]).read_text(encoding="utf-8")
    assert "«Evidencia por dimensiones, sin nota global engañosa»" in text and "| Computación | No implementado" in text
    assert m["states"]["fisica"] == ["consistente en dominio delimitado", "pendiente", "inconsistente"]
    c = m["correspondence"]
    assert {d: sorted(c[d]) for d in U.DIMENSIONS} == {d: sorted(reg["vocabulary"][d]) for d in U.DIMENSIONS}
    assert c["computacion"]["no implementada"] == {"manual": "no implementado", "relacion": "igual"}     # extensión que el §24 recoge
    assert c["empiria"]["compatible"]["relacion"] == "el §24 añade una condición"
    assert c["matematica"]["demostrada"]["manual"] is None                                         # no se convierte en demostración
    assert U.cells_without_manual_correspondence(reg) == [
        ("H-CRON-1", "ontologia", "condicional"), ("H-FLOR-1", "matematica", "demostrada"),
        ("H-ORIG-0", "fisica", "sin contenido propio"), ("H-DARK-2", "fisica", "equivalente"),
        ("H-ORIG-0", "computacion", "no requerida")]
    bad = copy.deepcopy(reg)
    bad["vocabulary_manual_v07"]["correspondence"]["matematica"]["demostrada"] = {"manual": "demostrado", "relacion": "igual"}
    assert any("no es un estado del §24" in e for e in U.validate(bad))
    bad = copy.deepcopy(reg)
    del bad["vocabulary_manual_v07"]["correspondence"]["fisica"]["equivalente"]
    assert any("no cubre exactamente el vocabulario" in e for e in U.validate(bad))
    bad = copy.deepcopy(reg)
    bad["vocabulary_manual_v07"]["correspondence"]["fisica"]["incompatible"] = {"manual": None, "relacion": "palabra distinta"}
    assert any("no casan" in e for e in U.validate(bad))
    bad = copy.deepcopy(reg)
    bad["vocabulary_manual_v07"]["states"]["empiria"].append("probado sin condiciones")
    assert any("no está en docs/manual_v07_seccion_24.md" in e for e in U.validate(bad))


def test_intrinsic_memory_is_linked_without_letter(reg):
    """El control nulo de memoria intrínseca va enlazado a H-ORIG-T3-001 como prueba sin letra: no toca dimensiones, no
    tiene efectos de letra ni directorio de resultados que el guion pueda leer."""
    h = _row(reg, "H-ORIG-T3-001")
    t = next(t for t in h["tests"] if t["test_id"] == "T-ORIG-3a-control-nulo")
    assert t["dimensions"] == [] and t["letter_effects"] == {} and "results_dir" not in t
    assert "experiments/memoria_intrinseca" in t["pr"] and "experiments/memoria_intrinseca" in h["notes"]
    assert not [p for p in U.propose(reg) if p["hypothesis_id"] == "H-ORIG-T3-001"]


def test_r6_letters_are_proposed_as_history_only(reg):
    props = {(p["hypothesis_id"], p["test_id"]): p for p in U.propose(reg)}
    r1, r2 = props[("H-CASC-1", "R6-ronda-1")], props[("H-CASC-1", "R6-ronda-2")]
    assert r1["letter"] == "INDETERMINADO" and r2["letter"] == "A"
    assert r1["changes"] == {} and r2["changes"] == {}                  # la A de la ronda 2 no es ciega: no cambia estados
    assert r2["history_entry"]["effect"] == "sin cambio de estado"


def test_r8_letter_is_accepted_with_limited_scope(reg):
    """La letra C de R8 la aceptó el autor el 16-dic con alcance limitado (docs/decisiones_autor_2026-12-16.md, §2.2):
    «excluida» vale solo para la predicción conjunta de R8 en su dominio; la fila se divide en 1a–1d y la evidencia se
    cuenta una vez (1d). Mutantes: un detalle sin el límite, un acta con otro sha256 o un 1a excluido."""
    f = REPO / "results" / "2026-11-14_ecv_mcv_conversion" / "analysis.json"
    if not f.exists():
        pytest.skip("R8 sin análisis")
    letter = json.loads(f.read_text(encoding="utf-8"))["letter"]
    assert letter == "C"
    assert [p for p in U.propose(reg) if p["test_id"] == "T-DARK-1"] == []          # ya registrada en history
    h = _row(reg, "H-DARK-1")
    assert h["status"]["empiria"]["estado"] == "excluida"
    det = h["status"]["empiria"]["detalle"]
    assert "Excluida solo la predicción conjunta" in det and "No es una exclusión estadística general" in det
    (e,) = h["history"]
    assert (e["test_id"], e["letter"], e["effect"]) == ("T-DARK-1", "C", "cambia empiria")
    assert e["prereg_sha256"] == h["tests"][0]["prereg_sha256"]
    acta = REPO / e["acta"]
    assert hashlib.sha256(acta.read_bytes()).hexdigest() == e["acta_sha256"]
    literal = ("La predicción específica de que el mecanismo de contacto Tc+E2, con ξ ∈ [0,1], mejora significativamente al "
               "control Q = 0 y alcanza la región de compatibilidad cosmológica exigida ha quedado incumplida bajo las "
               "condiciones preinscritas de R8. La hipótesis ontológica general de conversión ECV–MCV permanece abierta.")
    assert literal in acta.read_text(encoding="utf-8")
    c = h["components"]
    assert set(c) == {"1a", "1b", "1c", "1d"}
    emp = {k: v["status"]["empiria"]["estado"] for k, v in c.items()}
    assert emp == {"1a": "sin contrastar", "1b": "sin contrastar", "1c": "sin contrastar", "1d": "excluida"}
    assert sum(v == "excluida" for v in emp.values()) == 1                          # la evidencia de R8, una sola vez


def test_update_rules_on_a_synthetic_result(reg, tmp_path):
    """A con efectos declarados → cambia solo esas dimensiones; B o INDETERMINADO → solo history."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "claims_registry.yaml").write_text((REPO / "docs" / "claims_registry.yaml").read_text(encoding="utf-8"),
                                                             encoding="utf-8")
    rd = tmp_path / "results" / "x"
    rd.mkdir(parents=True)
    (rd / "preregistration.json").write_text("{}", encoding="utf-8")
    r = copy.deepcopy(reg)
    h = _row(r, "H-DARK-1")
    h["status"]["empiria"]["estado"], h["history"] = "sin contrastar", []         # las reglas, no el estado aceptado
    t = h["tests"][0]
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
