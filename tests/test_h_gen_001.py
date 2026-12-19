"""El mapa de H-GEN-001 (acta del 19-dic, §6; scripts/check_h_gen_001.py), con un mutante por comprobación."""

import copy
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def M():
    spec = importlib.util.spec_from_file_location("check_h_gen_001", REPO / "scripts" / "check_h_gen_001.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_map_is_valid_and_its_view_is_current(M):
    m = M.load()
    assert M.validate(m) == []
    assert (REPO / "docs" / "h_gen_001_mapa.md").read_text(encoding="utf-8") == M.render(m)
    assert [s["id"] for s in m["subexpedientes"]] == list(M.SUBEXPEDIENTES)
    assert {s["status"] for s in m["subexpedientes"]} <= set(M.STATES)


def _mutate(M, fn):
    m = copy.deepcopy(M.load())
    fn(m)
    return M.validate(m)


@pytest.mark.parametrize("name,fn,expected", [
    ("falta un subexpediente", lambda m: m["subexpedientes"].pop(3), "los diez del acta"),
    ("orden cambiado", lambda m: m["subexpedientes"].reverse(), "los diez del acta"),
    ("nombre que no es el del acta", lambda m: m["subexpedientes"][0].update(name="Concentración"), "no es el del acta"),
    ("pregunta cambiada", lambda m: m.update(question="¿Otra pregunta?"), "la pregunta del expediente"),
    ("hipótesis inexistente", lambda m: m["subexpedientes"][1]["hypotheses"].append("H-XYZ-9"), "hipótesis desconocida"),
    ("decisión no pendiente en sus hipótesis", lambda m: m["subexpedientes"][0]["author_decisions"].append("D-5"),
     "no está pendiente"),
    ("decisión desconocida", lambda m: m["subexpedientes"][0]["author_decisions"].append("D-99"), "decisión desconocida"),
    ("eslabón desconocido", lambda m: m["subexpedientes"][2]["bridge_links"].append("E12"), "eslabón desconocido"),
    ("sección del acta fuera de rango", lambda m: m["subexpedientes"][2]["acta"].append(14), "fuera de 1–13"),
    ("ruta inexistente", lambda m: m["subexpedientes"][4]["mechanisms"].append("core/no_existe.py"), "no existe"),
    ("estado fuera del vocabulario", lambda m: m["subexpedientes"][5].update(status="derivado"), "fuera del vocabulario"),
    ("texto vacío", lambda m: m["subexpedientes"][6].update(missing=" "), "está vacío"),
    ("sin mecanismo ni fuente", lambda m: m["subexpedientes"][7].update(mechanisms=[], history=[]), "sin mecanismo"),
    ("campo ausente", lambda m: m["subexpedientes"][8].pop("first_step"), "faltan los campos"),
])
def test_each_check_catches_its_mutant(M, name, fn, expected):
    errs = _mutate(M, fn)
    assert any(expected in e for e in errs), (name, errs)


def test_a_stale_view_fails_the_check_mode(M, tmp_path, monkeypatch, capsys):
    stale = tmp_path / "vista.md"
    stale.write_text(M.render(M.load()) + "\nlínea añadida a mano\n", encoding="utf-8")
    monkeypatch.setattr(M, "VIEW", stale)
    assert M.main(["--check"]) == 1
    assert "no coincide con la regenerada" in capsys.readouterr().out
    stale.write_text(M.render(M.load()), encoding="utf-8")
    assert M.main(["--check"]) == 0
