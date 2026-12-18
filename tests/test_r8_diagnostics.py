"""Tests de cosmology/r8_diagnostics.py (diagnósticos de R8 sin letra). Ningún test lee un valor observado: usan fondos
sintéticos, el diseño (covarianzas y redshifts) y distribuciones nulas inventadas."""
import numpy as np
import pytest

from cosmology import ecv_mcv_background as B
from cosmology import ecv_mcv_inference as I
from cosmology import r8_diagnostics as D

P0 = (0.31, 0.68, 0.0224)


def _bg(q_of_z):
    return B.solve_background(*P0, B.conversion_from_callable(q_of_z))


def test_without_conversion_w_is_minus_one_and_delta_zero():
    t = D.effective_w(_bg(lambda z: 0.0 * z))
    assert np.max(np.abs(t["w_ecv"] + 1.0)) == 0.0
    assert np.max(np.abs(t["w_eff"] + 1.0)) < 1e-9
    assert np.max(np.abs(t["delta"])) < 1e-12


def test_constant_rate_gives_w_ecv_minus_one_plus_q_over_three():
    q0 = 0.06
    bg = _bg(lambda z: q0 + 0.0 * z)
    t = D.effective_w(bg)
    assert np.allclose(t["w_ecv"], -1.0 + q0 / 3.0, atol=0.0, rtol=1e-12)
    assert np.max(np.abs(t["w_ecv_check"] - t["w_ecv"])[2:-2]) < 1e-6      # y_E por diferencias: misma ecuación
    assert t["delta"][0] == pytest.approx(bg.delta_today, rel=1e-12)
    assert bg.delta_today > 0.0                                           # q > 0: la ECV se condensa en MCV


def test_sign_identity_of_the_effective_equation_of_state():
    """1 + w_ef = (M(u) − M_early)·e^{3u}/ρ_DE,ef: el término de Q se cancela, así que w_ef < −1 exactamente donde la MCV
    neta desde z_ini es negativa (evaporación neta) y w_ef > −1 donde es positiva (condensación neta)."""
    bg = _bg(lambda z: 0.25 * (0.6 - z) * np.exp(-z))                     # condensa a z < 0.6 y evapora antes
    t = D.effective_w(bg)
    u = t["u"]
    M = bg.yM * np.exp(-3.0 * u)
    lhs = (1.0 + t["w_eff"]) * t["rho_eff"]
    rhs = (M - bg.M_early) * np.exp(3.0 * u)
    assert np.max(np.abs(lhs - rhs)[2:-2]) < 1e-6
    inner = slice(2, -2)
    sign_w = np.sign(1.0 + t["w_eff"][inner])
    sign_d = np.sign(t["delta"][inner])
    big = np.abs(t["delta"][inner]) > 1e-6
    assert np.all(sign_w[big] == sign_d[big])
    assert np.any(t["w_eff"][inner] < -1.0) and np.any(t["w_eff"][inner] > -1.0)   # esta ley cruza w = −1


def test_monotone_condensation_cannot_cross_minus_one():
    """Una ley que solo condensa (q ≥ 0 en todo z) deja Δ ≥ 0 y w_ef ≥ −1 en todas las épocas: no puede dar el cruce."""
    t = D.effective_w(_bg(lambda z: 0.08 * np.exp(-z)))
    assert np.min(t["delta"]) >= -1e-12
    assert np.min(t["w_eff"][1:-2]) >= -1.0 - 1e-6


def test_p_values_match_inference_p_value():
    rng = np.random.default_rng(1)
    T_null = rng.chisquare(1, 5000)
    for T in (-1.0, 0.0, 0.3, 2.0, 3.84, 9.0):
        assert D.p_values([T], T_null)[0] == pytest.approx(I.p_value(T, T_null), abs=0.0)


def test_critical_T_is_the_smallest_significant_value():
    rng = np.random.default_rng(2)
    T_null = rng.chisquare(1, 20000)
    tc = D.critical_T(T_null, 0.05)
    assert I.p_value(tc, T_null) < 0.05
    assert I.p_value(tc - 1e-5, T_null) >= 0.05
    assert 3.4 < tc < 4.3                                                 # cerca del 3.84 de χ²₁ con 20 000 réplicas


def test_block_decomposition_sums_to_T():
    ref = {"bao": 12.0, "sn": 64.0, "cmb": 3.0}
    arm = {"bao": 11.0, "sn": 61.5, "cmb": 4.5}
    d = D.block_decomposition(ref, arm)
    assert d == {"bao": 1.0, "sn": 2.5, "cmb": -1.5, "total": 2.0}


def test_zero_cmb_target_is_consistent_with_the_design_without_cmb():
    design = I.repo_design(48)
    d2 = I.without_cmb(design)
    bg = _bg(lambda z: 0.0 * z)
    w = I.whitened_theory(bg, design)
    target = w + np.random.default_rng(3).standard_normal(design.n)
    t2 = D.zero_cmb_target(target, design)
    blocks = I.block_chi2(I.whitened_theory(bg, d2), t2, d2)
    assert blocks["cmb"] == 0.0
    assert np.array_equal(t2[: len(design.bao_z) + design.sn_A.shape[0]], target[: len(design.bao_z) + design.sn_A.shape[0]])
    raw = I.block_chi2(I.whitened_theory(bg, d2), target, d2)["cmb"]
    assert raw == pytest.approx(float(np.sum(target[-3:] ** 2)))         # la constante que el objetivo sin anular arrastra


def test_simulate_T_is_reproducible_and_independent_of_workers():
    design = I.repo_design(48)
    null = I.NoConversionModel()
    arm = I.ShapeModel("toy", [lambda z: np.exp(-z)])                    # anidado: c1 = 0 es Q = 0
    p_null = np.array(P0)
    s1 = D.simulate_T(null, p_null, null, arm, design, n=3, seed=7, workers=1)
    s2 = D.simulate_T(null, p_null, null, arm, design, n=3, seed=7, workers=2)
    assert np.allclose(s1["T"], s2["T"], atol=1e-9, rtol=0.0)
    assert np.all(s1["T"] > -1e-6)                                        # modelo anidado: T ≥ 0 salvo el redondeo
    summ = D.power_summary(s1, np.random.default_rng(4).chisquare(1, 2000))
    assert summ["n"] == 3 and 0.0 <= summ["power_significant"] <= 1.0
