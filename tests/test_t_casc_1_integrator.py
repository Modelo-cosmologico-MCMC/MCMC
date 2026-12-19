"""Integrador independiente de T-CASC-1 (acta del autor del 18-dic, §2: «Integrador independiente sobre los resultados
públicos de R6»). Comprueba el instrumento sobre las corridas públicas de la ronda 2 de R6, con el λ del canon; ninguna
ley de T-CASC-1. Cada control declara el mutante que lo hace fallar."""

import copy
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "check_t_casc_1_integrator.py"
OUT = REPO / "results" / "2026-12-18_t_casc_1_integrador" / "integrator_check.json"
DRAFT = REPO / "results" / "2026-12-02_blind_lambda" / "preregistration_draft.json"
R6_RUNS = REPO / "results" / "2026-11-13_enabling_cascade_round2" / "runs"


@pytest.fixture(scope="module")
def ic():
    spec = importlib.util.spec_from_file_location("check_t_casc_1_integrator", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _base(d0=0.01):
    return json.loads((R6_RUNS / f"d{d0}_base.json").read_text(encoding="utf-8"))


def test_committed_check_passes_and_the_draft_cites_its_exact_bytes_mutant_one_byte(ic, tmp_path):
    """La comprobación guardada pasa en las tres δ₀, con los dos métodos, frente a la base y a la convergencia de R6, y el
    borrador la cita por su sha256. Mutante: una copia con un byte cambiado ya no es la citada."""
    d = json.loads(OUT.read_text(encoding="utf-8"))
    assert d["all_pass"] and d["all_constants_pass"] and d["all_agree"] and d["methods"] == ["DOP853", "RK45"]
    assert [c["delta0"] for c in d["cells"]] == [0.003, 0.01, 0.0554]
    for c in d["cells"]:
        for m in d["methods"]:
            r = c["methods"][m]
            assert r["vs_base"]["agree"] and r["vs_convergencia"]["agree"]
            assert r["vs_base"]["S_triggers_rel_diff"] < 1e-5
    assert d["representations_usable_at"] == [0.003, 0.01] and d["representations_all_agree_where_usable"]
    cited = json.loads(DRAFT.read_text(encoding="utf-8"))["pre_freeze_checks"]["integrator"]
    assert cited["sha256"] == _sha(OUT)
    bad = tmp_path / OUT.name
    shutil.copy(OUT, bad)
    raw = bytearray(bad.read_bytes())
    raw[-2] = ord(" ") if raw[-2] != ord(" ") else ord("\t")
    bad.write_bytes(bytes(raw))
    assert _sha(bad) != cited["sha256"]


def test_independent_model_reproduces_the_public_constants_mutant_wrong_weight(ic):
    """El modelo escrito desde las formas declaradas da las constantes de la corrida pública (T₀, x₊, x_esc, T_total, W,
    reparto, mínimo) a 1e-9. Mutante: un peso W_2 equivocado en un 1 % no pasa."""
    rec = _base()
    M = ic.Model({**rec["config"], "clock": rec["config"]["clock"]}, 0.01)
    y_min, V_min = M.minimum()
    a0 = M.B["x_esc"] ** 0.5
    T_total = M.V(a0, 0.0, [s * s for s in M.seeds]) - V_min
    ok = ic.constants_vs_record(M, rec, y_min, T_total)
    assert ok["pass"] and ok["W"]["rel_diff"] < 1e-12
    bad = copy.deepcopy(M)
    bad.W = [M.W[0], 1.01 * M.W[1], M.W[2]]
    assert not ic.constants_vs_record(bad, rec, y_min, T_total)["pass"]


def test_short_independent_flow_finds_the_public_first_triggers_mutant_gate_width(ic):
    """Un tramo corto del flujo independiente (σ̂ ≤ 4, DOP853) da los dos primeros gatillos de la corrida pública de R6 a
    δ₀ = 0.01 en S a 1e-5 y en σ̂ a 1e-3. Mutante: con la anchura de la compuerta Δ_g = 0.06 en lugar de 0.05, los
    gatillos se mueven fuera de esa tolerancia."""
    rec = _base()
    cfg = {**rec["config"], "clock": rec["config"]["clock"]}
    ind = ic.integrate(ic.Model(cfg, 0.01), "DOP853", 4.0)
    S2 = [s for s in ind["S_triggers"] if s is not None][:2]
    assert len(S2) == 2 and all(abs(a - b) / b < 1e-5 for a, b in zip(S2, rec["S_triggers"][:2]))
    sig = [s for s in ind["sigma_triggers"] if s is not None][:2]
    assert all(abs(a - c["sigma_hat"]) < 1e-3 for a, c in zip(sig, rec["collapses"][:2]))
    mut = ic.integrate(ic.Model({**cfg, "gate_Delta": 0.06}, 0.01), "DOP853", 4.0)
    S2m = [s for s in mut["S_triggers"] if s is not None][:2]
    assert len(S2m) < 2 or any(abs(a - b) / b > 1e-5 for a, b in zip(S2m, rec["S_triggers"][:2]))


def test_compare_fails_closed_on_a_different_collapse_order_or_reading_mutants(ic):
    """La comparación exige los mismos S (1e-4), el mismo orden de colapsos y la misma lectura de la regla. Mutantes: un
    orden de colapsos cambiado, y un cociente que cruza el borde 7 de la ventana con un cambio de S de solo 2.9e-6 (dentro
    de la tolerancia de S: lo rechaza la lectura)."""
    d = json.loads(OUT.read_text(encoding="utf-8"))
    rec = _base()
    ind = {"success": True, "S_triggers": list(rec["S_triggers"]), "S_half_enabling": list(rec["S_half_enabling"]),
           "sigma_triggers": [c["sigma_hat"] for c in rec["collapses"]],
           "collapse_order_by_sigma": [c["kind"] for c in sorted(rec["collapses"], key=lambda c: c["sigma_hat"])]}
    assert ic.compare(ind, rec)["agree"] and d["agreement_thresholds"]["S_rel"] == 1e-4
    swapped = dict(ind, collapse_order_by_sigma=list(reversed(ind["collapse_order_by_sigma"])))
    assert not ic.compare(swapped, rec)["agree"]
    s1 = rec["S_triggers"][0]
    at_edge = dict(copy.deepcopy(rec), S_triggers=[s1, 7.00001 * s1, 70.0 * s1])
    at_edge["ratios"] = ic._ratios(at_edge["S_triggers"])
    across = dict(ind, S_triggers=[s1, 6.99999 * s1, 70.0 * s1])
    c = ic.compare(across, at_edge)
    assert c["S_triggers_rel_diff"] < 1e-5 and c["ratios_rel_diff"] < 1e-4
    assert c["reading_public"] != c["reading_independent"] and not c["agree"]
