"""Preparación de T-CASC-1 sin alterar su carácter ciego (paso 7 del orden del 17-dic): la comprobación solo lee, la
prueba sigue ciega y lo único que falta para congelar es la aprobación del autor. Las dos lagunas de la regla de R6
frente a la revisión del 17-dic de T-CONV-2 se muestran con ejemplos. Cada control declara el mutante que lo hace
fallar. Ningún test corre una ley."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "check_t_casc_1_readiness.py"


@pytest.fixture(scope="module")
def C():
    spec = importlib.util.spec_from_file_location("check_t_casc_1_readiness", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def M(C):
    return C.blind_module()


def _r6_records(M, d0=0.01):
    runs = M.R6_DIR / "runs"
    return (json.loads((runs / f"d{d0}_base.json").read_text(encoding="utf-8")),
            json.loads((runs / f"d{d0}_convergencia.json").read_text(encoding="utf-8")))


def test_still_blind_and_only_the_author_approval_is_missing_mutant_a_run(C, M, tmp_path, monkeypatch):
    """El borrador es el de sha256 5a277fe0…, no hay corridas ni preinscripción y la ronda 2 de R6 es la congelada.
    Mutante: una corrida en el directorio de T-CASC-1 rompe la ceguera y añade un bloqueo."""
    b = C.blindness(M)
    assert b["draft_sha_is_expected"] and b["blind"] and b["r6_round2_prereg_ok"]
    assert b["ready_except_author_approval"] and b["runs"] == [] and not b["prereg_frozen"]
    runs = tmp_path / "runs" / "cadena"
    runs.mkdir(parents=True)
    (runs / "d0.01_base.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(M, "RUNS", tmp_path / "runs")
    m = C.blindness(M)
    assert not m["blind"] and not m["ready_except_author_approval"]
    assert any("hay corridas" in x for x in m["freeze_blockers"])


def test_r6_public_refined_runs_pass_their_own_gates_mutant_unfinished_refined_run(C, M):
    """En la ronda 2 de R6, cada corrida con el paso a la mitad pasa sus propias puertas, clasifica igual que la base y
    sus cocientes quedan a ≥ 19 % de los bordes, con errores ≤ 1.5e-6. Mutante: una corrida refinada que no termina."""
    a = C.audit_r6(M)
    assert a["all_refined_valid"] and a["all_classification_stable"] and a["min_window_margin_rel"] > 0.19
    assert all(r["convergence_rel_change"] < 1.5e-6 and r["margin_over_error"] > 1e5 for r in a["rows"])
    base, conv = _r6_records(M)
    bad = copy.deepcopy(conv)
    bad["finished"] = False
    gates = C.refined_run_gates(M.r6_module(), M.r6_frozen()["rules"], 0.01, bad)
    assert gates["finished"] is False


def test_gap_point_4_the_r6_rule_does_not_check_the_refined_run_gates(C, M):
    """Laguna del punto 4: la celda de R6 solo compara los S de gatillo de la corrida refinada. Con una refinada que no
    termina pero da los mismos gatillos, la puerta de convergencia de R6 pasa; la comprobación nueva la detecta.
    Mutante del control: si la celda de R6 mirara las puertas de la refinada, este ejemplo fallaría en ella."""
    base, conv = _r6_records(M)
    bad = copy.deepcopy(conv)
    bad["finished"] = False
    R6, R = M.r6_module(), M.r6_frozen()["rules"]
    cell = R6._cell(0.01, R, lambda d0, name: {"base": base, "convergencia": bad}.get(name))
    assert cell["gates"]["convergence"] is True
    assert not all(C.refined_run_gates(R6, R, 0.01, bad).values())


def test_gap_point_2_a_classification_flip_at_the_window_edge_passes_the_r6_convergence_gate(C, M):
    """Laguna del punto 2: un primer cociente en 7.0001 con la base y en 6.9999 con el paso a la mitad cambia la letra
    (A → B) con un cambio relativo de 2.9e-5 ≤ 1e-4, así que la puerta de convergencia de R6 pasa. Mutante del control:
    con el cociente lejos del borde (R6 real), la clasificación es estable."""
    base, conv = _r6_records(M)
    R6, R = M.r6_module(), M.r6_frozen()["rules"]
    s1 = base["S_triggers"][0]
    b, c = copy.deepcopy(base), copy.deepcopy(conv)
    b["S_triggers"] = [s1, 7.0001 * s1, 70.001 * s1]
    c["S_triggers"] = [s1, 6.9999 * s1, 70.001 * s1]
    cell = R6._cell(0.01, R, lambda d0, name: {"base": b, "convergencia": c}.get(name))
    assert cell["gates"]["convergence"] is True
    assert not C.classification_stable(b["S_triggers"], c["S_triggers"], R)
    assert C.window_margin([7.0001, 10.0], R["A_interval"]) < 1e-4
    assert C.classification_stable(base["S_triggers"], conv["S_triggers"], R)


def test_correspondence_table_flags_points_2_4_and_5_as_not_covered(C):
    """La tabla de correspondencia con la revisión del 17-dic marca como no cubiertos los puntos 2 (estabilidad de la
    clasificación), 4 (validez de la refinada) y 5 (integrador independiente). Mutante: una tabla que los diera por
    cubiertos contradiría los dos tests de lagunas de arriba."""
    uncovered = [r["point"].split(".")[0] for r in C.CORRESPONDENCE if not r["covered"]]
    assert uncovered == ["2", "4", "5"]
    mutant = [dict(r, covered=True) for r in C.CORRESPONDENCE]
    assert [r["point"].split(".")[0] for r in mutant if not r["covered"]] != uncovered
