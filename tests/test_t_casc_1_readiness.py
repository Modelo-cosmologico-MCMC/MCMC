"""Preparación de T-CASC-1 sin alterar su carácter ciego (paso 7 del orden del 17-dic y revisión del 18-dic): la
comprobación solo lee, la prueba sigue ciega y lo único que falta para congelar es la aprobación del autor. Las dos
lagunas de la regla de R6 frente a la revisión del 17-dic de T-CONV-2 se muestran con ejemplos; los puntos del acta del
18-dic se cubren con sus palabras, y las corridas de R6 rehechas con el núcleo de hoy reproducen las históricas. Cada
control declara el mutante que lo hace fallar. Ningún test corre una ley."""

import copy
import importlib.util
import json
import math
import subprocess
from pathlib import Path

import pytest

from tests import freeze_state

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "check_t_casc_1_readiness.py"
ACT = REPO / "docs" / "decisiones_autor_2026-12-18.md"
STORED = REPO / "results" / "2026-12-18_t_casc_1_revision" / "readiness.json"
R6_CODE_COMMIT = json.loads((REPO / "results" / "2026-11-13_enabling_cascade_round2" / "runs" / "d0.01_base.json")
                            .read_text(encoding="utf-8"))["code_commit"]


def _has_commit(sha: str) -> bool:
    return subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], cwd=REPO, capture_output=True).returncode == 0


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


def test_frozen_only_as_approved_and_run_only_with_the_execution_approval_mutant_a_run(C, M, tmp_path, monkeypatch):
    """El borrador es el de sha256 1fe02631… (18-dic) y la ronda 2 de R6 es la congelada. El acta del 19-dic (§2) aprobó la
    congelación, y el acta de continuación de la tarde (§2), la ejecución: las corridas solo valen si su aprobación cita la
    preinscripción congelada (tests/freeze_state.py). Mutante: una corrida en un directorio sin preinscripción rompe la
    ceguera y añade un bloqueo."""
    b = C.blindness(M)
    assert b["draft_sha_is_expected"] and b["r6_round2_prereg_ok"]
    assert freeze_state.repository_problems("T-CASC-1") == []
    if b["runs"]:
        a = freeze_state.APPROVED["T-CASC-1"]
        frozen = freeze_state.sha256(freeze_state.REPO / a["out"] / "preregistration.json")
        assert frozen in (freeze_state.REPO / a["run_approval"]).read_text(encoding="utf-8")
    if b["prereg_frozen"]:
        assert any("ya está congelada" in x for x in b["freeze_blockers"])
    else:
        assert b["blind"] and b["freeze_blockers"] == []                  # aprobada: solo falta congelar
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


# ------------------------------------------------------------------ revisión del 18-dic (opción C ampliada)
def test_coverage_of_the_18_dec_items_uses_the_authors_words_and_declared_gates_mutant_paraphrase(C, M):
    """Los ocho puntos del acta del 18-dic (§2) van con sus palabras literales y cada uno señala una puerta que el
    borrador declara, o la comprobación del integrador. Mutantes: una paráfrasis no está en el acta; un nombre de puerta
    mal escrito no está en el borrador."""
    act = ACT.read_text(encoding="utf-8")
    cov = C.COVERAGE_2026_12_18
    assert len(cov) == 8 and all(f"> - {r['item']}" in act for r in cov)
    assert "> - Estabilidad de la clasificación en los bordes." not in act
    draft = M.build_draft()
    gates = draft["additional_gates_2026_12_18"]
    named = []
    for r in cov:
        head, _, tail = r["where"].partition(": ")
        if head == "additional_gates_2026_12_18":
            named.append(tail.split()[0].rstrip(",;"))
        else:
            assert head == "pre_freeze_checks.integrator" and "integrator" in draft["pre_freeze_checks"]
    assert len(named) == 7 and all(g in gates for g in named)
    assert "ratio_stabilty" not in gates


def test_compare_numbers_separates_the_last_bit_from_real_changes_mutants(C, M):
    """El mismo registro es idéntico. Un S de gatillo movido 1 ulp no es idéntico pero reproduce (≤ 4 ulp). Mutantes:
    movido 1e-12 en relativo no reproduce; con un evento menos hay diferencia de estructura. Un residuo de control
    distinto se informa aparte y no cuenta (es redondeo; las puertas de R6 lo acotan)."""
    base, _ = _r6_records(M)
    assert C.compare_numbers(base, base)["identical"]
    one = copy.deepcopy(base)
    one["S_triggers"][1] = math.nextafter(base["S_triggers"][1], 1.0)
    r = C.compare_numbers(one, base)
    assert not r["identical"] and r["reproduces"] and 0.0 < r["max_rel_diff_in_ulp"] <= 1.0
    far = copy.deepcopy(base)
    far["S_triggers"][1] *= 1.0 + 1e-12
    assert not C.compare_numbers(far, base)["reproduces"]
    fewer = copy.deepcopy(base)
    fewer["events"] = base["events"][:-1]
    r = C.compare_numbers(fewer, base)
    assert "events" in r["structural"] and not r["reproduces"]
    res = copy.deepcopy(base)
    res["checks"]["S_equals_f_identity"]["max_abs_diff"] *= 2.0
    r = C.compare_numbers(res, base)
    assert r["reproduces"] and "identity" in r["control_residuals_differing"]


def _consistent(C, row) -> bool:
    return row["reproduces"] == (not row["structural"] and row["max_rel_diff"] <= C.REPRO_REL_TOL)


def test_stored_readiness_core_change_is_additive_and_r6_letters_are_unchanged_mutant_inconsistent_row(C):
    """La salida guardada (18-dic): el borrador es el esperado y solo falta la aprobación; el núcleo anterior y el de hoy
    dan la misma salida bit a bit; las corridas rehechas reproducen los ocho registros históricos que terminaron (≤ 4 ulp,
    sin diferencias de estructura); con las puertas nuevas las letras de R6 siguen siendo A, A, A. Mutante: una fila que
    dice reproducir con una diferencia por encima de la tolerancia no es coherente."""
    d = json.loads(STORED.read_text(encoding="utf-8"))
    b = d["blindness"]
    assert b["draft_sha256"] == C.EXPECTED_DRAFT_SHA and b["blind"] and b["ready_except_author_approval"]
    pc = d["pre_change_core"]
    assert pc["all_identical"] and pc["commit"] == R6_CODE_COMMIT
    assert [[r["delta0"], r["arm"]] for r in pc["rows"]] == [list(x) for x in C.PRE_CHANGE_CELLS]
    assert all(r["keys_only_today"] == ["amplitude_floor"] for r in pc["rows"])
    rr = d["r6_rerun"]
    req = [r for r in rr["rows"] if r["historical_finished"]]
    assert rr["all_reproduce"] and len(rr["rows"]) == 9 and len(req) == 8
    assert all(r["reproduces"] and not r["structural"] and _consistent(C, r) for r in req)
    a = d["r6_new_gates_audit"]
    assert a["letters_unchanged"] and a["all_gates_pass"]
    assert [r["letter_with_new_gates"] for r in a["rows"]] == ["A", "A", "A"]
    bad = dict(req[0], max_rel_diff=10 * C.REPRO_REL_TOL)
    assert not _consistent(C, bad)


@pytest.mark.skipif(not _has_commit(R6_CODE_COMMIT), reason="sin el commit de la ronda 2 de R6 en el historial (clon superficial)")
def test_previous_core_gives_bitwise_the_same_run_on_a_cheap_r6_control_mutant_edited_core(C, M):
    """El núcleo con que se corrieron los registros de la ronda 2 (leído de git) y el de hoy dan la misma salida completa,
    trayectoria incluida, bit a bit, en una corrida barata de R6 (jerarquia_rota a δ₀ = 0.01). Mutante: el núcleo
    anterior con el paso de RK4 multiplicado por 1 + 1e-12 ya da otra salida (la comparación es bit a bit)."""
    cells = ((0.01, "jerarquia_rota"),)
    r = C.pre_change_core(M, cells=cells)
    assert r["all_identical"] and r["rows"][0]["keys_only_today"] == ["amplitude_floor"]
    rk4 = "(h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)"

    def nudge_rk4(src: str) -> str:
        assert src.count(rk4) == 1
        return src.replace(rk4, f"{rk4} * (1.0 + 1e-12)")
    assert not C.pre_change_core(M, cells=cells, edit=nudge_rk4)["all_identical"]


def test_live_rerun_of_a_cheap_r6_control_reproduces_its_record_mutant_half_step(C, M):
    """Una corrida pública barata de R6 (jerarquia_rota a δ₀ = 0.01, ~1.4 s), rehecha con el núcleo de hoy, reproduce su
    registro sin diferencias de estructura y a ≤ 1e-12 en relativo (tolerancia holgada para los Python 3.10 a 3.12 de la
    CI). Mutante: con el paso del reloj a la mitad ya no lo reproduce (en este brazo el límite del paso en S no actúa)."""
    r6 = M.r6_frozen()
    D, R6 = r6["declared"], M.r6_module()
    arm = D["arms"]["jerarquia_rota"]
    old = json.loads((M.R6_DIR / "runs" / "d0.01_jerarquia_rota.json").read_text(encoding="utf-8"))
    rec = M.run_cell(R6, 0.01, arm["model"], arm["clock"], D["base"], D["base_clock"])
    r = C.compare_numbers(rec, old)
    assert not r["structural"] and r["max_rel_diff"] <= 1e-12
    assert [f["seeded"] for f in rec["amplitude_floor"]] == [False, True, True]
    half = {**arm["clock"], "d_sigma_hat": D["base_clock"]["d_sigma_hat"] / 2}
    m = C.compare_numbers(M.run_cell(R6, 0.01, arm["model"], half, D["base"], D["base_clock"]), old)
    assert m["structural"] or m["max_rel_diff"] > 1e-9
