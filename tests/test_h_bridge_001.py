"""H-BRIDGE-001: el mapa de eslabones es válido frente a los registros, su vista no diverge y el validador falla con
cada mutante (una cadena rota, una hipótesis o prueba ajena, una fila de claims con otro estado, una ruta inexistente,
una decisión que no está pendiente, un campo vacío o un estado fuera del vocabulario)."""

import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_h_bridge_001", REPO / "scripts" / "check_h_bridge_001.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)
EXPEDIENTE = REPO / "docs" / "h_bridge_001_expediente.md"
ACTA = "fbc320b49e4589f9e4eb5c34900f757ac379124e3b66bf199d0a7652bc448660"


@pytest.fixture(scope="module")
def mapa():
    return B.load()


def _link(m, lid):
    return next(lk for lk in m["links"] if lk["id"] == lid)


def test_the_map_is_valid_against_the_registries(mapa):
    assert B.validate(mapa) == []
    assert [lk["id"] for lk in mapa["links"]] == [f"E{i}" for i in range(1, 12)]


def test_the_view_does_not_diverge(mapa):
    assert B.VIEW.read_text(encoding="utf-8") == B.render(mapa)


def _mut_chain(m):
    _link(m, "E4")["to"] = "N7"


def _mut_hypothesis(m):
    _link(m, "E1")["hypotheses"].append("H-NO-EXISTE")


def _mut_test(m):
    _link(m, "E5")["tests"].append("T-DARK-1")


def _mut_claim(m):
    _link(m, "E10")["claims"]["ley-q-catalogo-r8"] = "experimento-no-ejecutado"


def _mut_path(m):
    _link(m, "E1")["evidence"].append("core/no_existe.py")


def _mut_decision(m):
    _link(m, "E3")["author_decisions"].append("D-5")


def _mut_empty(m):
    _link(m, "E6")["refutation"] = " "


def _mut_status(m):
    _link(m, "E2")["status"] = "demostrado"


@pytest.mark.parametrize("mutate, message", [
    (_mut_chain, "la cadena no es"),
    (_mut_hypothesis, "hipótesis desconocida"),
    (_mut_test, "no es de"),
    (_mut_claim, "actualiza el mapa"),
    (_mut_path, "no existe core/no_existe.py"),
    (_mut_decision, "ya no está pendiente"),
    (_mut_empty, "está vacío"),
    (_mut_status, "fuera del vocabulario"),
])
def test_each_mutant_makes_the_validator_fail(mapa, mutate, message):
    m = copy.deepcopy(mapa)
    mutate(m)
    errs = B.validate(m)
    assert errs and any(message in e for e in errs), errs


ACTA_17 = "6e3b1c0026332d2f029f071e547365b6dec1f804cc3f3a8fbbd8840ed0ae0ad8"


def test_subexpedientes_are_the_authors_and_cover_every_link(mapa):
    """Los subexpedientes A–J son los del acta del 17-dic (nombres literales); cubren E1–E11 salvo E10, declarado fuera;
    las prioridades del autor (E4, E6, E7) son eslabones incompletos."""
    acta = (REPO / "docs" / "decisiones_autor_2026-12-17.md")
    assert hashlib.sha256(acta.read_bytes()).hexdigest() == ACTA_17
    text = acta.read_text(encoding="utf-8")
    assert all(f"| {k} | {v} |" in text for k, v in B.SUBEXPEDIENTES.items())
    assert {s["id"] for s in mapa["subexpedientes"]} == set(B.SUBEXPEDIENTES)
    assert set(mapa["outside_subexpedientes"]) == {"E10"} and mapa["author_priority"] == ["E4", "E6", "E7"]


def _mut_sub_missing(m):
    m["subexpedientes"] = [s for s in m["subexpedientes"] if s["id"] != "H-BRIDGE-001C"]


def _mut_sub_renamed(m):
    m["subexpedientes"][0]["name"] = "Unidad dual"


def _mut_sub_unknown_link(m):
    m["subexpedientes"][0]["links"] = ["E99"]


def _mut_uncovered(m):
    m["outside_subexpedientes"] = {}


def _mut_priority_not_incomplete(m):
    _link(m, "E6")["status"] = "condicional"


@pytest.mark.parametrize("mutate, message", [
    (_mut_sub_missing, "no son los del acta"),
    (_mut_sub_renamed, "no son los del acta"),
    (_mut_sub_unknown_link, "eslabón desconocido E99"),
    (_mut_uncovered, "ni lo cubre un subexpediente"),
    (_mut_priority_not_incomplete, "prioridad del autor"),
])
def test_each_subexpediente_mutant_fails(mapa, mutate, message):
    m = copy.deepcopy(mapa)
    mutate(m)
    errs = B.validate(m)
    assert errs and any(message in e for e in errs), errs


def test_the_expediente_cites_the_map_the_act_and_does_not_freeze_anything():
    assert hashlib.sha256((REPO / "docs" / "decisiones_autor_2026-12-16.md").read_bytes()).hexdigest() == ACTA
    text = EXPEDIENTE.read_text(encoding="utf-8")
    assert "docs/h_bridge_001_mapa.yaml" in text and "docs/h_bridge_001_mapa.md" in text
    assert ACTA[:8] in text and "docs/decisiones_autor_2026-12-16.md" in text
    assert ACTA_17[:8] in text and "docs/decisiones_autor_2026-12-17.md" in text and "H-BRIDGE-001G" in text
    assert "no se atribuye al autor" in text
    for e in ("E1", "E7", "E11"):
        assert f"**{e}**" in text
    assert "12 puntos para la revisión cruzada" in text and "Lo que este expediente no hace" in text
