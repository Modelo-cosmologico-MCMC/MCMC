"""E8-C: el empalme bajo regularizaciones microscópicas (core/matching_regularization.py; acta de continuación del
19-dic, §3), con mutantes."""

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import airy

from core import matching_regularization as M
from core.degenerate_transition import regular_mode


# ------------------------------------------------------------------ cero simple
@pytest.mark.parametrize("lam", [1.0, 2.0])
def test_a_micro_region_with_small_resistance_gives_continuity_mutant_critical_floor(lam):
    """R0: con K = ±ε^m en |z| < ε, si ε·R_ε = 2ε^{2−m} → 0, A_− → A_+ sin término logarítmico, y el salto respeta la
    cota. Mutante: con m = 2, ε·R_ε no se anula y queda un salto finito que depende del modo, el de la forma cerrada."""
    for m in (1.0, 1.5):
        r = [M.floor_transfer(lam, e, m) for e in (1e-2, 1e-4, 1e-6)]
        dev = [abs(x["a_minus"] - 1.0) for x in r]
        assert r[0]["eps_R"] > r[1]["eps_R"] > r[2]["eps_R"] and dev[0] > dev[1] > dev[2] and dev[2] < 3e-3
        assert abs(r[2]["b_minus"]) < 1e-9
        for e in (1e-4, 1e-6):
            jump = abs(M.floor_transfer(lam, e, m)["a_minus"] * regular_mode(-e, lam)[0] - regular_mode(e, lam)[0])
            assert jump <= M.resistance_bound(lam, e, 2.0 * e ** (1.0 - m))
    r = math.sqrt(lam)
    exact = ((math.cosh(r) - r * math.sinh(r)) * math.cos(r) + (r * math.cosh(r) - math.sinh(r)) * math.sin(r))
    assert M.floor_transfer(lam, 1e-6, 2.0)["a_minus"] == pytest.approx(exact, abs=1e-4)
    assert abs(exact - 1.0) > 0.04


@pytest.mark.parametrize("lam", [1.0, 2.0])
def test_the_lattice_selects_continuity_for_generic_offsets_mutant_link_on_the_crossing(lam):
    """R1: con δ fijo, la amplitud del lado hiperbólico tiende a la del elíptico y el término logarítmico se anula, como
    h². Mutante: con un enlace en el cruce (φ = ½) la red se desacopla; dos saltos distintos cumplen todas sus
    ecuaciones."""
    for phi in (0.0, 0.2, 0.45):
        r2, r3 = M.lattice_transfer(lam, 1e-2, phi), M.lattice_transfer(lam, 1e-3, phi)
        assert not r2["decoupled"] and not r3["decoupled"]
        assert abs(r3["a_minus"] - 1.0) < 3e-5 and abs(r3["b_minus"]) < 1e-5
        assert abs(r3["a_minus"] - 1.0) < abs(r2["a_minus"] - 1.0) / 50.0
        assert abs(r3["b_minus"]) < abs(r2["b_minus"]) / 50.0
    assert M.lattice_transfer(lam, 1e-3, 0.5)["decoupled"]
    for A in (0.3, -2.0):
        r = M.decoupled_lattice(lam, 1e-3, A)
        assert r["max_residual"] < 1e-11
        assert r["a_minus"] == pytest.approx(A, rel=2e-3) and abs(r["b_minus"]) < 1e-5
        assert r["a_plus"] == pytest.approx(1.0, abs=2e-3)


def test_the_lattice_jump_scales_as_h2_over_delta_mutant_fine_tuned_offset():
    """R1: el salto que deja la red es ≈ C(λ)·h²/|δ|. Mutante: colocar el cruce a δ ~ h² de un enlace (un ajuste del
    detalle microscópico) produce un salto finito, que no baja al refinar."""
    C = [(M.lattice_transfer(1.0, h, 0.5 - d)["a_minus"] - 1.0) * d / h ** 2
         for h, d in ((1e-3, 1e-2), (1e-3, 1e-3), (1e-4, 1e-3))]
    assert C == pytest.approx([0.0129] * 3, rel=0.06)
    tuned = [M.lattice_transfer(1.0, h, 0.5 - 0.13 * h ** 2)["a_minus"] - 1.0 for h in (1e-2, 1e-3)]
    assert tuned == pytest.approx([0.1, 0.1], rel=0.05)


def test_an_interface_term_needs_the_critical_scaling_to_give_a_jump_mutants_p2_and_p3():
    """R2: f(0+) − f(0−) = (r/ε^p)·(K f')(0) sobre la regularización con |K| ≥ ε: con p = 1 queda la continuidad.
    Mutantes: con p = 2, un salto finito que depende del modo, 1 + rλ²/6; con p = 3, un salto que diverge como 1/ε."""
    r, lam = 0.3, 1.0
    p1 = [M.interface_family(lam, e, r, 1.0)[0] for e in (1e-2, 1e-3, 1e-4)]
    assert abs(p1[2] - 1.0) < 2e-4 and abs(p1[0] - 1.0) > abs(p1[1] - 1.0) > abs(p1[2] - 1.0)
    assert M.interface_family(lam, 1e-4, r, 2.0)[0] == pytest.approx(1.0 + r * lam ** 2 / 6.0, abs=2e-4)
    assert M.interface_family(2.0, 1e-4, r, 2.0)[0] == pytest.approx(1.0 + r * 4.0 / 6.0, abs=1e-3)
    p3 = [M.interface_family(lam, e, r, 3.0)[0] for e in (1e-2, 1e-3)]
    assert p3[1] > 40.0 and p3[1] / p3[0] > 8.0


def test_a_higher_derivative_stiffness_leaves_the_jump_free_mutant_wrong_sign():
    """R3: las integrales de contorno F_ℓ y f_A cumplen exactamente ℓ² f'''' − (z f')' + λ f = 0. F_ℓ → F como ℓ², sin
    salto. f_A no tiene parte lenta del lado elíptico y del hiperbólico su parte lenta es −F: f_A + F_ℓ → 0, por debajo
    de la amplitud de Airy. Así, A_+·F_ℓ + J·f_A da un salto J cualquiera. Mutante: f_A − F_ℓ no tiende a 0."""
    lam, zz = 1.0, np.linspace(-0.9, -0.5, 21)
    for ell in (1e-2, 3e-3):
        for z in (0.3, -0.3):
            assert M.stiff_residual(M.stiff_regular, z, lam, ell) < 1e-12
            assert M.stiff_residual(M.stiff_fast, z, lam, ell) < 1e-10
    d = [M.stiff_regular(-0.7, lam, e) - regular_mode(-0.7, lam)[0] for e in (1e-2, 1e-3)]
    assert d[0] / d[1] == pytest.approx(100.0, rel=0.01)
    assert abs(M.stiff_fast(0.5, lam, 3e-3)) < 1e-30
    slow = [max(abs(M.stiff_fast(z, lam, e) + M.stiff_regular(z, lam, e)) for z in zz) for e in (3e-2, 3e-3)]
    airy_amplitude = [(e ** (2 / 3) / 0.5) ** 0.75 / math.sqrt(math.pi) for e in (3e-2, 3e-3)]
    assert slow[0] < 1.05 * airy_amplitude[0] and slow[1] < 1.05 * airy_amplitude[1] < 0.06
    assert max(abs(M.stiff_fast(z, lam, 3e-3) - M.stiff_regular(z, lam, 3e-3)) for z in zz) > 1.0


def test_bounded_energy_of_the_fast_modes_gives_continuity_mutant_elliptic_side_only():
    """R3: la energía del modo rápido de salto unidad, en forma cerrada, coincide con la cuadratura y crece como
    (L/s)^{3/2}/(3π) del lado hiperbólico; con energía acotada, el salto máximo baja como s^{3/4}. Mutante: contando solo
    el lado elíptico, donde el modo rápido decae, el salto máximo no baja."""
    def dens(u):
        a, ap = airy(u)[:2]
        return 0.5 * (abs(u) * a * a + ap * ap)
    assert M.fast_mode_energy(0.1) == pytest.approx(quad(dens, -10.0, 0.0, limit=500)[0], rel=1e-9)
    assert M.fast_mode_energy(0.1, side="elliptic") == pytest.approx(quad(dens, 0.0, 30.0, limit=500)[0], rel=1e-9)
    assert M.fast_mode_energy(1e-4) == pytest.approx(1e6 / (3 * math.pi), rel=1e-3)
    J = [M.max_jump_bounded_energy(s, 1.0) for s in (1e-2, 1e-4)]
    assert J[0] / J[1] == pytest.approx(100.0 ** 0.75, rel=1e-3) and J[1] < 4e-3
    ell = [M.max_jump_bounded_energy(s, 1.0, side="elliptic") for s in (1e-2, 1e-4)]
    assert ell[0] == ell[1] > 1.0


# ------------------------------------------------------------------ cero cúbico (β = −1)
def test_the_cubic_solutions_are_bessel_functions_of_order_two_mutant_order_one():
    """R5: z^{−1}K₂, |z|^{−1}J₂ y |z|^{−1}Y₂, con argumento 2√(λ/|z|), cumplen (z³ f')' = λ f. Mutante: con orden 1, no."""
    from scipy.special import kv, kvp

    def order_one(z, lam):
        x = 2 * math.sqrt(lam / z)
        return kv(1, x) / z, -kv(1, x) / z ** 2 - kvp(1, x) * x / (2 * z * z)

    def residual(fun, z, lam):
        h = 1e-4 * abs(z)
        return abs(((z + h) ** 3 * fun(z + h, lam)[1] - (z - h) ** 3 * fun(z - h, lam)[1]) / (2 * h) / lam
                   / fun(z, lam)[0] - 1.0)
    assert residual(M.cubic_decaying, 0.3, 1.0) < 1e-6
    for i in (0, 1):
        assert residual(lambda z, lam, i=i: M.cubic_waves(z, lam)[i], -0.3, 1.0) < 1e-6
    assert residual(order_one, 0.3, 1.0) > 0.1


def test_the_cubic_wall_persists_with_real_regularizations_mutant_simple_zero():
    """R5: con K = z³ en la red, T ≈ 0.82·√(h/λ)·e^{−c(λ/h)^{1/3}}, con c = 2^{−2/3}·B(1/3, 1/2), y solo depende de λ/h.
    Con |K| ≥ ε³, T ~ e^{−3√(λ/ε)}. Mutante: con el cero simple, en la misma red, T = 1 + O(h)."""
    assert M.CUBIC_LATTICE_RATE == pytest.approx(2.650, abs=1e-3)
    pre = []
    for h in (1e-3, 1e-4, 1e-5):
        r = M.cubic_lattice_transmission(1.0, h)
        assert r["log_derivative_error"] < 2e-6
        pre.append(r["T"] / (math.sqrt(h) * math.exp(-M.CUBIC_LATTICE_RATE * h ** (-1 / 3))))
    assert pre == pytest.approx([0.82] * 3, abs=0.015)
    same = M.cubic_lattice_transmission(2.0, 2e-3)["T"] / M.cubic_lattice_transmission(1.0, 1e-3)["T"]
    assert same == pytest.approx(1.0, rel=1e-3)
    floor = [M.cubic_floor_transmission(1.0, e) * math.exp(3.0 / math.sqrt(e)) for e in (2e-2, 1e-2, 5e-3)]
    assert all(1.2 < x < 1.8 for x in floor)
    simple = [M.cubic_lattice_transmission(1.0, h, order=1)["T"] - 1.0 for h in (1e-2, 1e-3)]
    assert 0.0 < simple[1] < simple[0] < 0.01


@pytest.mark.parametrize("sign", [1, -1])
def test_a_complex_shift_opens_the_cubic_wall_mutant_bounded_action(sign):
    """R5: con K = (z ± iε)³ el modo pasa entero, T → 1, como una onda en un solo sentido (c_Y = ±i·c_J) que elige el
    signo de ε. No hay universalidad. Mutante: al pedir acción acotada, la onda se excluye, porque su acción crece como
    0.557·(λ/ε)^{1/3}."""
    r = [M.cubic_complex_transfer(1.0, e, sign) for e in (1e-4, 1e-5)]
    assert r[1]["T"] == pytest.approx(1.0, abs=1e-3)
    assert r[1]["c_J"] == pytest.approx(sign * 1j * math.pi / 2, abs=1e-3)
    assert r[1]["c_Y"] == pytest.approx(sign * 1j * r[1]["c_J"], abs=1e-3)
    growth = (r[1]["action"] - r[0]["action"]) / (1e-5 ** (-1 / 3) - 1e-4 ** (-1 / 3))
    assert growth == pytest.approx(M.CUBIC_COMPLEX_ACTION, rel=5e-3) and r[1]["action"] > 20.0
