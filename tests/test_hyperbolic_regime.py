"""E8-C: el régimen hiperbólico en el modelo lineal (core/hyperbolic_regime.py; actas del 18-dic, §5, y del 19-dic,
continuación, §3), con mutantes."""

import math

import pytest

from core import hyperbolic_regime as H
from core.florencia import chain_generators, signature


def test_one_time_direction_after_the_crossing_as_in_the_florencia_rotation_mutant_two_rotations():
    """Con K < 0, el símbolo K k_S² + c²|k|² tiene firma (−, +, +, +): la de C(3,1) tras la Rotación de Florencia, con
    un solo generador girado. Antes del cruce, la euclídea de C(4,0). Mutante: girar dos generadores da dos direcciones
    temporales, que el símbolo no tiene."""
    assert H.effective_signature(-0.3) == H.florencia_signature() == [-1, 1, 1, 1]
    assert H.effective_signature(0.3) == signature(chain_generators(3)) == [1, 1, 1, 1]
    with pytest.raises(ValueError):
        H.effective_signature(0.0)
    two = H.florencia_signature(2)
    assert two.count(-1) == 2 and two != H.effective_signature(-0.3)


@pytest.mark.parametrize("form", ["B", "1"])
def test_the_energy_identity_controls_the_initial_value_problem_mutant_conserved_energy(form):
    """E = ½(|K| f'² + c²k² f²) cumple dE/dS = −½(d|K|/dS)·f'² del lado hiperbólico: con |K| ≥ k₀ > 0 la energía controla
    la solución. Si |K| crece, E no crece. Mutantes: si |K| decrece (un trayecto que vuelve hacia el cruce), E crece,
    acotada por E(S₀)·max|K|/min|K|; y una energía conservada (sin el término de |K|') no cuadra."""
    up = H.mode_energy_balance(lambda S: math.pi / 4 + S, lambda S: 1.0, 0.05, math.pi / 4, k=2.0, form=form)
    assert abs(up["residual"]) < 1e-8 and up["E1"] < up["E0"]
    assert abs(up["E1"] - up["E0"]) > 0.1
    down = H.mode_energy_balance(lambda S: math.pi / 2 - S, lambda S: -1.0, 0.0, math.pi / 4 - 0.05, k=2.0, form=form)
    assert abs(down["residual"]) < 1e-8 and down["E1"] > down["E0"]
    assert down["E1"] <= down["E0"] * down["absK0"] / down["absK1"] * (1 + 1e-9)
    with pytest.raises(ValueError):
        H.mode_energy_balance(lambda S: math.pi / 4 - 0.1 + S, lambda S: 1.0, 0.0, 0.2, form=form)


def test_the_causal_horizon_is_finite_for_the_simple_zero_mutant_cubic_zero():
    """La velocidad característica c/√|K| diverge en el cruce, pero el horizonte desde el cruce, c∫dS/√|K|, es finito con
    el cero simple: 2c√(ΔS/κ). Mutante: con el cero cúbico de β = −1 diverge como 2c/√(κδ)."""
    r = H.horizon_distance(1, 1e-3)
    assert r["quadrature"] == pytest.approx(r["exact"], rel=1e-9) and r["exact"] == pytest.approx(2 * math.sqrt(1e-3))
    cubic = [H.horizon_distance(3, 1e-3, d) for d in (1e-6, 1e-8)]
    for c in cubic:
        assert c["quadrature"] == pytest.approx(c["exact"], rel=1e-8)
    assert cubic[1]["exact"] / cubic[0]["exact"] > 9.5 and H.horizon_distance(3, 1e-3, 0.0)["exact"] == math.inf


def test_no_relative_ghost_if_every_sector_sees_the_same_K_mutant_one_sector_without_the_sign_change():
    """Después del cruce, la energía de un sector cambia de signo con K. Dos sectores acoplados por g·u·v: con el mismo
    signo (los dos ven el mismo K) son estables. Mutante: si uno no cambia de signo, se desestabilizan cerca de la
    resonancia, con tasa ≈ g/2, y no lejos de ella (|ω_u² − ω_v²| > 2|g|)."""
    g = 0.1
    assert H.coupled_growth_rate(1, 1, 1.0, 1.0, g) < 1e-12
    assert H.coupled_growth_rate(-1, -1, 1.0, 1.0, g) < 1e-12
    assert H.coupled_growth_rate(-1, 1, 1.0, 1.0, g) == pytest.approx(g / 2, rel=0.01)
    assert H.coupled_growth_rate(-1, 1, 1.0, 1.5, g) < 1e-12
    assert H.coupled_growth_rate(-1, 1, 1.0, math.sqrt(1.15), g) > 0.0


def test_no_valid_t_conv_2_trajectory_ends_on_the_ep_side_mutant_counting_invalid_runs():
    """La Rotación de Florencia es un suceso único. En las salidas sin letra de T-CONV-2 (#102), 8 configuraciones
    válidas de b y 8 de c cruzan hacia arriba, y ninguna válida termina del lado de Ep: el régimen hiperbólico sería
    transitorio. Mutante: contando las corridas no válidas aparecen 22 de c, que divergen."""
    p = H.t_conv_2_persistence()
    assert p["b"]["valid_with_up_crossing"] == 8 and p["c"]["valid_with_up_crossing"] == 8
    assert all(v["valid_ending_on_Ep"] == 0 for v in p.values())
    assert p["c"]["invalid_ending_on_Ep"] == 22


def test_the_background_matches_the_dual_relative_metric_mutant_at_the_crossing():
    """K es la componente SS de la métrica inversa efectiva: g_SS = 1/K. En θ = π/2, g_SS = −1 con la forma B y con la
    familia K_β: es la g_tt = −1 de la Métrica Dual Relativa con tensión nula (REG-MDR-001). Mutante: en el cruce, g_SS
    diverge, y a mitad de camino (θ = 3π/8) no es −1: solo coincide el fondo."""
    m = H.mdr_background_check()
    assert m["g_tt_zero_tension"] == -1.0
    assert all(v == pytest.approx(-1.0, abs=1e-12) for v in m.values())
    assert abs(H.effective_g_SS(math.pi / 4)) > 1e15
    assert H.effective_g_SS(3 * math.pi / 8) == pytest.approx(-math.sqrt(2.0))
