"""ECV–MCV, acta del 19-dic, §11 (cosmology/ecv_mcv_regimes.py): margen, ritmo de relajación y regímenes, con mutantes."""

import numpy as np
import pytest

from cosmology import ecv_mcv_equilibrium as Q
from cosmology import ecv_mcv_regimes as R


@pytest.mark.parametrize("p", [0.5, 1.5, 2.0])
def test_the_review_margin_is_t13_for_power_laws_mutant_without_the_f_b_term(p):
    """Con K = κ·x^p, el margen de T13 con elasticidades numéricas es M = 1 − p + p·f_b/(1 + K). Mutante: sin el término
    de f_b (M = 1 − p) no coincide."""
    rng = np.random.default_rng(19)
    states = [(rng.uniform(0.01, 2), rng.uniform(0.01, 2), rng.uniform(0.1, 3)) for _ in range(20)]
    for c in R.check_formula(p, 0.7, states):
        assert c["formula"] == pytest.approx(c["t13"], abs=1e-7)
        assert c["eps_b"] == pytest.approx(p * c["f_b"], abs=1e-6) and c["eps_r"] == pytest.approx(p * (1 - c["f_b"]), abs=1e-6)
        assert abs((1 - p) - c["t13"]) > 1e-3


def test_the_bound_for_p_above_one_mutant_inverted_bound():
    """Con p > 1, M > 0 si y solo si f_b > (p − 1)(1 + K)/p; con p ≤ 1, M > 0 para toda f_b. Mutante: la cota invertida,
    p(1 + K)/(p − 1), no da la equivalencia."""
    f_b = np.linspace(0.01, 0.99, 99)
    for p in (1.1, 1.5, 3.0):
        for K in (0.05, 0.5, 2.0):
            M = R.margin_power_law(p, f_b, K)
            assert np.array_equal(M > 0, f_b > R.margin_bound(p, K))
            if 0.01 < float(R.margin_bound(p, K)) < 0.99:                 # el mutante solo se distingue si la cota cae en (0, 1)
                assert not np.array_equal(M > 0, f_b > p * (1 + K) / (p - 1))
    for p in (0.3, 1.0):
        assert np.all(R.margin_power_law(p, f_b, 1.0) > 0)


def test_the_relaxation_rate_is_the_exchange_derivative_at_the_equilibria_mutant_without_one_plus_K():
    """En cada equilibrio de una línea de intercambio, la derivada del intercambio de #94 es −(1 + K)·M: es la tasa de
    Γ_rel en unidades de Γ_e. Hay un equilibrio estable y otro inestable. Mutante: −M sin el factor (1 + K) no coincide."""
    K = Q.K_power(0.7, 1.5, "x")
    yb, S = 0.4, 2.0
    eqs = Q.equilibrium_on_exchange_line(K, yb, S)
    signs = []
    for m in eqs:
        e = S - m
        Kv = K(0.0, yb, m, e, 0.0)
        M = float(R.margin_power_law(1.5, yb / (yb + m), Kv))
        d = Q.exchange_derivative(K, yb, m, e)
        assert d == pytest.approx(-(1 + Kv) * M, rel=1e-5)
        assert abs(d + M) > 1e-3
        signs.append(np.sign(M))
    assert sorted(signs) == [-1.0, 1.0]
    assert float(R.relaxation_over_H(2.0, 0.5, 0.25)) == pytest.approx(2.0 * 1.5 * 0.25)


def test_the_margin_changes_sign_where_the_state_crosses_the_bound_not_at_an_epoch_mutant_p_below_one():
    """Con K = 0.01·x^1.2, el margen cambia de signo donde f_b = (p − 1)(1 + K)/p. Con Γ_e = H0 ocurre en z ≈ 2.4 y con
    Γ_e = 10·H0 en z ≈ 5.0: la misma condición sobre el estado, en épocas distintas. Antes, el equilibrio es inestable;
    después, estable. Mutante: con p = 0.5 no hay cambio de signo."""
    z_flip = []
    for gamma in (1.0, 10.0):
        h = Q.history(gamma, Q.K_power(0.01, 1.2, "x"))
        assert h["success"]
        a = R.along_history(h, 1.2)
        assert len(a["margin_sign_changes_z"]) == 1
        z0 = a["margin_sign_changes_z"][0]
        i = int(np.argmin(np.abs(a["z"] - z0)))
        assert a["f_b"][i] == pytest.approx(float(R.margin_bound(1.2, a["K"][i])), abs=2e-3)
        assert a["M"][np.argmax(a["z"])] < 0 < a["M"][np.argmin(a["z"])]
        assert a["regimes"][0]["regime"] == "inestable"
        z_flip.append(z0)
    assert z_flip[1] - z_flip[0] > 2.0
    h = Q.history(1.0, Q.K_power(1.0, 0.5, "x"))
    assert R.along_history(h, 0.5)["margin_sign_changes_z"] == []


def test_the_three_regimes_appear_without_choosing_one_mutant_swapped_thresholds():
    """Con K = x^0.5 (siempre estable), la historia es lenta con Γ_e = 0.1·H0, intermedia con H0 y rápida con 100·H0; con
    10·H0 pasa de rápida a intermedia y vuelve. Mutante: con los umbrales intercambiados, 0.2 no sería lento."""
    def labels(gamma):
        return [s["regime"] for s in R.along_history(Q.history(gamma, Q.K_power(1.0, 0.5, "x")), 0.5)["regimes"]]
    assert labels(0.1) == ["lento"] and labels(1.0) == ["intermedio"] and labels(100.0) == ["rápido"]
    assert labels(10.0) == ["rápido", "intermedio", "rápido"]
    assert [R.regime(x) for x in (0.2, 1.0, 5.0, -0.1)] == ["lento", "intermedio", "rápido", "inestable"]
    assert (0.2 < R.SLOW) and not (0.2 > R.FAST)
