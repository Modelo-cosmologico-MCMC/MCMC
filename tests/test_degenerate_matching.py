"""El empalme en el cruce degenerado (core/degenerate_matching.py; acta del 19-dic, §10), con mutantes."""

import math

import pytest

from core import degenerate_matching as M
from core.degenerate_transition import canonical_coupling, regular_mode, singular_mode

LAM = 1.0


def _phi(z):
    return (1 - z * z) ** 2 * (1 + 0.3 * z)


def _dphi(z):
    return -4 * z * (1 - z * z) * (1 + 0.3 * z) + 0.3 * (1 - z * z) ** 2


def _psi(z):
    return (1 - z * z) ** 3 * math.cos(2 * z)


def _dpsi(z):
    return -6 * z * (1 - z * z) ** 2 * math.cos(2 * z) - 2 * (1 - z * z) ** 3 * math.sin(2 * z)


def test_the_crossing_has_zero_capacity_for_the_weight_K_mutant_unweighted_H1():
    """Con el peso |K| ∝ |z|, la escalera logarítmica tiene energía 1/ln(1/ε) → 0 y tiende en L² al escalón: el espacio de
    energía admite saltos en el cruce. Mutante: sin peso (H¹), la misma escalera tiene energía que diverge."""
    w = [M.ramp_energy(e, "abs_z") for e in (1e-2, 1e-4, 1e-8)]
    for r in w:
        assert r["quadrature"] == pytest.approx(r["exact"], rel=1e-9)
    assert [r["exact"] for r in w] == pytest.approx([1 / math.log(1 / e) for e in (1e-2, 1e-4, 1e-8)])
    assert w[0]["exact"] > w[1]["exact"] > w[2]["exact"] and w[2]["exact"] < 0.06
    assert M.ramp_l2_distance_to_step(1e-8) < 1e-4
    one = [M.ramp_energy(e, "one")["exact"] for e in (1e-2, 1e-4, 1e-8)]
    assert one[0] < one[1] < one[2] and one[2] > 1e12


@pytest.mark.parametrize("A_minus,A_plus", [(1.0, 1.0), (0.3, 1.7), (-2.0, 0.5), (0.0, 1.0)])
def test_a_jump_of_regular_amplitudes_is_a_weak_solution_mutant_log_on_one_side(A_minus, A_plus):
    """f = A_−·F | A_+·F cumple la forma débil de la acción para cualquier par de amplitudes: los términos de borde
    −K f' φ en 0± son nulos. Mutante: con la solución logarítmica en z > 0 queda φ(0)/2, con φ(0) = 1."""
    for phi, dphi in ((_phi, _dphi), (_psi, _dpsi)):
        assert abs(M.weak_residual(A_minus, A_plus, LAM, phi, dphi)) < 1e-10
    assert M.weak_residual(1.0, 1.0, LAM, _phi, _dphi, right="log") == pytest.approx(0.5, abs=1e-9)


def test_the_flux_vanishes_on_both_sides_for_regular_modes_but_not_for_the_log():
    """K f' → 0 en 0± para F (sea cual sea la amplitud), así que la continuidad del flujo no liga A_− con A_+.
    Mutante: la solución logarítmica tiene flujo −½ (K₀) y 1/π (Y₀)."""
    for z in (1e-9, -1e-9):
        assert abs(M.flux(regular_mode, z, LAM)) < 1e-8
    assert M.flux(singular_mode, 1e-9, LAM) == pytest.approx(-0.5, abs=1e-6)
    assert M.flux(singular_mode, -1e-9, LAM) == pytest.approx(1 / math.pi, abs=1e-6)


def test_neutral_regularizations_give_continuity_mutant_insulating_interface():
    """Las regularizaciones sin término de interfaz dan A_− → A_+ y ninguna parte logarítmica: el desplazamiento complejo
    y K real con |K| ≥ ε. Mutante: una interfaz muy aislante, (r/ε²)·K f', deja en el límite un salto finito
    A_− = A_+·(1 + rλ²/6), que depende del modo."""
    for eps in (1e-3, 1e-4):
        a_m, b_m = M.transfer_sign_jump(eps, LAM)
        assert abs(a_m - 1.0) < 1.5 * eps and abs(b_m) < eps
        for sign in (1, -1):
            a_c, b_c = M.transfer_complex_shift(eps, LAM, sign=sign)
            assert abs(a_c - 1.0) < 1.5 * eps and abs(b_c) < eps
    for lam in (1.0, 2.0):
        a_r, _ = M.transfer_sign_jump(1e-4, lam, r=0.3)
        assert a_r == pytest.approx(1.0 + 0.3 * lam ** 2 / 6.0, abs=5e-4)
        assert abs(a_r - 1.0) > 0.04


def test_the_log_solution_gains_plus_or_minus_i_pi_with_the_side_of_the_complex_shift():
    """La solución logarítmica, regularizada con z ± iε, llega al otro lado con la parte regular conjugada: ±iπ por la
    rama del logaritmo. Es la dependencia de la orientación que #92 señaló."""
    up = M.transfer_complex_shift(1e-4, LAM, sign=1, data="log")
    down = M.transfer_complex_shift(1e-4, LAM, sign=-1, data="log")
    assert up[0] == pytest.approx(down[0].conjugate(), abs=1e-9)
    assert up[0].imag == pytest.approx(math.pi, abs=2e-3) and down[0].imag == pytest.approx(-math.pi, abs=2e-3)


def test_cubic_zero_only_the_decaying_mode_has_finite_action_and_none_on_the_hyperbolic_side_mutant_simple_zero():
    """β = −1 (K ∝ z³). Del lado elíptico, la WKB decae como z^{−3/4}e^{−2√(λ/z)} con acción finita; la que crece, no.
    Del lado hiperbólico, la acción de cualquier solución diverge como δ^{−1/2}. Mutante: con el cero simple, la solución
    regular J₀ tiene acción finita del lado hiperbólico."""
    for z in (1e-2, 1e-3):
        for branch in ("decay", "grow"):
            assert M.cubic_residual(z, LAM, branch) < 1.0 * z
    d1, d2 = (M.cubic_elliptic_action(LAM, "decay", d) for d in (1e-2, 1e-3))
    assert abs(d1 - d2) < 1e-9 * d1
    g1, g2 = (M.cubic_elliptic_action(LAM, "grow", d) for d in (1e-2, 1e-3))
    assert g2 > 1e30 * g1
    h = M.cubic_hyperbolic_action(LAM, deltas=(1e-3, 1e-4))
    assert h[1] / h[0] == pytest.approx(math.sqrt(10.0), rel=0.1)
    h2 = M.cubic_hyperbolic_action(LAM, deltas=(1e-3, 1e-4), data=(0.0, 1.0))
    assert h2[1] / h2[0] == pytest.approx(math.sqrt(10.0), rel=0.1)
    s = M.simple_hyperbolic_action(LAM)
    assert abs(s[-1] - s[-2]) < 1e-5 * s[-1]


def test_strong_coupling_strip_where_the_linear_matching_does_not_hold():
    """Con g·uⁿ/n! de coeficiente fijo, el acoplo canónico vale 1 en |z| = g^{2/n}/κ y pasa de 1 dentro. Mutante: el
    borde con el exponente sin invertir (g^{n/2}) no da acoplo 1."""
    for g, n, kappa in ((0.01, 4, 1.0), (0.1, 3, 2.0)):
        w = M.strong_coupling_half_width(g, n, kappa)
        assert canonical_coupling(g, kappa * w, n) == pytest.approx(1.0)
        assert canonical_coupling(g, kappa * w / 2, n) > 1.0
        assert canonical_coupling(g, kappa * g ** (n / 2.0) / kappa, n) != pytest.approx(1.0)
