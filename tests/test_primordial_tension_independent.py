"""Revisión cruzada de PR-B (17-dic-2026): las formas cerradas de core/primordial_tension.py frente a un cálculo
independiente en precisión arbitraria (scripts/check_primordial_tension_mpmath.py, guardado en
results/2026-12-16_primordial_tension/independiente_mpmath.json). Ese cálculo busca los mínimos con findroot y deriva
numéricamente, sin la fórmula de la envolvente.

Mutante: un κ₂ con el signo cambiado debe romper el acuerdo. Si mpmath está instalado, el cálculo independiente se
rehace; si no, esa parte se salta y la comparación con el JSON guardado se mantiene.
"""

import json
from pathlib import Path

import pytest

from core.basal import T0_analytic
from core.primordial_tension import T0_exact, chi_residue_series, kappa_coefficients

REPO = Path(__file__).resolve().parent.parent
INDEP = REPO / "results" / "2026-12-16_primordial_tension" / "independiente_mpmath.json"
TOL = 1e-10


@pytest.fixture(scope="module")
def indep():
    return json.loads(INDEP.read_text(encoding="utf-8"))


def _kappa_disagreement(closed: dict, indep: dict) -> float:
    return max(abs(closed[k] - v) for k, v in indep["kappa"].items())


def test_closed_kappas_match_the_independent_computation(indep):
    assert indep["dps"] >= 50 and indep["ratio_at_zero"] == pytest.approx(1.0, abs=1e-14)
    closed = kappa_coefficients()
    assert _kappa_disagreement(closed, indep) < TOL
    assert closed["c_bar"] == pytest.approx(indep["c_bar"], abs=TOL)
    mutant = dict(closed, kappa2=-closed["kappa2"])                        # mutante: κ₂ con el signo cambiado
    assert _kappa_disagreement(mutant, indep) > 0.5


def test_exact_landscape_matches_the_independent_ratio(indep):
    for d, ratio in indep["ratio_on_grid"].items():
        delta0 = float(d)
        assert T0_exact(delta0) / T0_analytic(delta0) == pytest.approx(ratio, rel=1e-9), d


def test_residue_series_matches_the_independent_coefficients(indep):
    r1, r2, _r3 = indep["residue_coefficients"]
    assert (r1, r2) == pytest.approx((1.5, 6.5), abs=1e-12)
    for delta0 in (0.003, 0.01):
        lead = delta0 / 2.0                                                # (ē/2m̄²)·δ₀ con las formas por defecto
        assert chi_residue_series(delta0, order=2) == pytest.approx(lead * (1.0 + r1 * delta0 + r2 * delta0 ** 2), rel=1e-12)


def test_the_independent_computation_reproduces_when_mpmath_is_available(indep):
    pytest.importorskip("mpmath")
    import importlib.util
    spec = importlib.util.spec_from_file_location("check_pt_mpmath", REPO / "scripts" / "check_primordial_tension_mpmath.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    again = m.compute(dps=indep["dps"])
    assert again["kappa"] == pytest.approx(indep["kappa"], abs=1e-14)
    assert again["residue_coefficients"] == pytest.approx(indep["residue_coefficients"], abs=1e-12)
