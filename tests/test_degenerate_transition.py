"""E8-B de H-BRIDGE-001H (acta del autor del 18-dic, §5): el régimen degenerado θ = π/4, K_S = 0, con la forma B como
hipótesis de trabajo, y el dominio ρ → 0. Investigación candidata, no canon. Cada control declara el mutante que lo hace
fallar."""

import math

import numpy as np
import pytest

from core import degenerate_transition as D

LAM, Z0 = 2.0, 0.1


def test_regular_mode_solves_the_action_equation_on_both_sides_and_is_smooth_at_the_crossing_mutant_nondivergence():
    """F(λz) = I_0(2√(λz)) | J_0(2√(λ|z|)) cumple (z f')' = λ f a los dos lados del cruce y sus derivadas en z = 0 son
    las de la serie, λⁿ/n!, desde los dos lados. Mutante: no cumple la ecuación sin divergencia, z f'' = λ f."""
    def f(x):
        return D.regular_mode(x, LAM)[0]
    for z in (0.3, 0.05, -0.05, -0.3):
        assert abs(D.residual(f, z, LAM)) < 1e-5
    assert abs(D.residual(f, 0.3, LAM, form="nondivergence")) > 0.1
    d = D.series_derivatives(LAM, 2)
    h = 1e-4
    for side in (1, -1):
        assert (f(2 * side * h) - f(side * h)) / (side * h) == pytest.approx(d[1], rel=1e-3)
        assert D.regular_mode(side * 1e-9, LAM)[1] == pytest.approx(d[1], rel=1e-6)


def test_finite_action_selects_one_solution_per_mode_mutant_nondivergence_form_keeps_two():
    """Con la forma de la acción, la energía cerca del cruce, ∫K(f')² dz desde ε, converge para la solución regular y
    diverge como ¼·ln(1/ε) para la logarítmica (K_0). Así, acción finita deja una sola solución por modo. Mutante: en la
    forma sin divergencia las dos soluciones independientes tienen energía finita y el empalme no queda determinado."""
    reg = D.near_line_energy(D.regular_mode(Z0, LAM), LAM, "divergence")
    sing = D.near_line_energy(D.singular_mode(Z0, LAM), LAM, "divergence")
    assert abs(reg[-1] - reg[-2]) < 1e-9
    slope = (sing[-1] - sing[-2]) / math.log(1e4)
    assert slope == pytest.approx(0.25, rel=1e-3)
    for data in ((1.0, 0.0), (0.0, 1.0)):
        e = D.near_line_energy(data, LAM, "nondivergence")
        assert abs(e[-1] - e[-2]) < 1e-9


def test_the_regular_continuation_through_the_crossing_does_not_depend_on_the_side_mutant_log_solution():
    """Continuada por el plano complejo alrededor del cruce, la solución regular llega a J_0(2√(λz0)) por arriba y por
    abajo. La logarítmica no: sus dos continuaciones difieren en iπ·F(−λz0). El límite es estable solo para la
    regular."""
    target = D.regular_mode(-Z0, LAM)[0]
    up = D.continue_around(D.regular_mode(Z0, LAM), LAM, Z0, +1)[0]
    lo = D.continue_around(D.regular_mode(Z0, LAM), LAM, Z0, -1)[0]
    assert abs(up - target) < 1e-9 and abs(lo - target) < 1e-9
    s_up = D.continue_around(D.singular_mode(Z0, LAM), LAM, Z0, +1)[0]
    s_lo = D.continue_around(D.singular_mode(Z0, LAM), LAM, Z0, -1)[0]
    assert abs((s_up - s_lo) - (-1j * math.pi * target)) < 1e-8


def test_characteristics_become_tangent_to_the_crossing_and_canonical_coupling_diverges():
    """Del lado hiperbólico, la pendiente de las características, √|K|/c, tiende a 0 en el cruce (geometría de Keldysh)
    y la velocidad local c/√|K| tiende a c cuando |K| → 1. Con un acoplo no derivativo de coeficiente fijo, el acoplo
    canónico crece como |K|^{−n/2}. Mutante del control: del lado elíptico no hay características reales."""
    slopes = [D.characteristic_slope(-k) for k in (1.0, 1e-2, 1e-4, 1e-6)]
    assert slopes == pytest.approx([1.0, 0.1, 0.01, 0.001])
    assert D.canonical_coupling(1.0, 1e-4, 3) == pytest.approx(1e6)
    with pytest.raises(ValueError):
        D.characteristic_slope(0.5)


def test_rho_to_zero_B_has_no_limit_and_every_odd_continuous_extension_vanishes_at_the_origin_mutant_K0_equal_1():
    """B vale cos 2θ en cada rayo: no tiene límite en el origen (1 en el eje de Mp, −1 en el de Ep). El origen es fijo
    bajo la reflexión dual, así que una extensión continua e impar vale 0 allí. La regularización ⟨γ_S⟩/(ρ² + ε²) es
    continua, impar, del signo de B y converge a B en ρ ≥ r_0 con error ≤ ε²/(r_0² + ε²). Mutante: una extensión con
    K(0) = 1 no es impar en el punto fijo."""
    r = 1e-9
    assert D.stiffness(r, 0.0) == pytest.approx(1.0) and D.stiffness(0.0, r) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        D.stiffness(0.0, 0.0)
    eps, r0 = 1e-3, 0.05
    assert D.stiffness(0.0, 0.0, eps) == 0.0
    rng = np.random.default_rng(18)
    for _ in range(200):
        rho, th = r0 + rng.random(), rng.random() * math.pi / 2
        x, y = rho * math.cos(th), rho * math.sin(th)
        k_eps, k_b = D.stiffness(x, y, eps), D.stiffness(x, y)
        assert abs(k_eps - k_b) <= eps * eps / (r0 * r0 + eps * eps) + 1e-15
        assert k_eps * k_b >= 0.0 and D.stiffness(y, x, eps) == pytest.approx(-k_eps)

    def bumped(x, y):                                   # mutante: la misma regularización con K(0) = 1
        return D.stiffness(x, y, eps) + math.exp(-(x * x + y * y) / (eps * eps))
    near = [(2e-4, 1e-4), (1e-4, 3e-4), (0.0, 0.0)]
    assert all(D.stiffness(y, x, eps) == pytest.approx(-D.stiffness(x, y, eps), abs=1e-15) for x, y in near)
    assert not all(bumped(y, x) == pytest.approx(-bumped(x, y), abs=1e-6) for x, y in near)
