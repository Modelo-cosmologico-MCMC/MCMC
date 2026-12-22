"""T-CONV-2-R2: la integración independiente de los brazos b y c (core/crossing_independent.py; acta de continuación del
autor del 19-dic, §1), con mutantes."""

import json
import math
from pathlib import Path

import pytest

from core import crossing_independent as C
from core.s_clock import ClockConfig, SClock

REPO = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("delta0", [0.003, 0.0554])
def test_the_reduced_landscape_is_the_basal_of_the_clock_mutant_without_the_tilt_scaling(delta0):
    """T₀ = δ₀³·t₀, ρ_esc = √δ₀·r_esc y ρ₊ = √δ₀·r_tv son los del reloj del repositorio, sin usar su código. Mutante: con la
    inclinación ε = δ₀ en vez de √δ₀, no."""
    clock, P = SClock(ClockConfig(delta0=delta0)), C.ReducedLandscape(delta0, "b", 1.0)
    assert P.t0 * delta0 ** 3 == pytest.approx(clock.T0, rel=1e-9)
    assert P.r_esc * math.sqrt(delta0) == pytest.approx(math.sqrt(clock.x_esc), rel=1e-9)
    assert P.r_tv * math.sqrt(delta0) == pytest.approx(math.sqrt(clock.x_plus0), rel=1e-9)
    bad = C.ReducedLandscape(delta0, "b", 1.0, e_bar=math.sqrt(delta0))
    assert abs(bad.t0 * delta0 ** 3 / clock.T0 - 1.0) > 1e-3


@pytest.mark.parametrize("arm,scale", [("b", 3.16228), ("c", 5.74029)])
def test_adaptive_and_stiff_methods_agree_with_the_clock_mutant_opposite_circulation(arm, scale):
    """DOP853, LSODA, Radau y BDF dan el mismo final y el mismo primer cruce, a 10⁻⁸, y coinciden con el paso más fino de
    R2 a 10⁻⁵. El balance de entropía cierra. Mutante: con el sentido de J invertido no cruza."""
    rs = [C.integrate(arm, 0.003, scale, method=m) for m in C.METHODS]
    assert {(r["outcome"], len(r["S_ups"]), len(r["S_downs"])) for r in rs} == {("descarga", 1, 1)}
    ups = [r["S_ups"][0] for r in rs]
    assert max(ups) - min(ups) < 1e-8 and all(r["closure"] < 1e-8 for r in rs)
    cases = json.loads((REPO / "results/2026-12-19_t_conv_2_r2_run/run.json").read_text(encoding="utf-8"))["cases"]
    clock = next(c for c in cases if (c["arm"], c["delta0"], c["scale"]) == (arm, 0.003, scale))["runs"][-1]["S_first_up"]
    assert ups[0] == pytest.approx(clock, abs=1e-5)
    if arm == "b":
        assert not C.integrate(arm, 0.003, -scale)["S_ups"]


def test_large_circulation_ends_at_a_boundary_fixed_point_mutant_below_the_threshold():
    """Con |J| por encima del umbral, la trayectoria acaba en θ = 0 con velocidad nula: no gira. El f* de la forma cerrada es
    el S en que se queda el reloj en las 46 configuraciones que agotan los pasos. Mutante: por debajo del umbral, la
    descarga termina."""
    r = C.integrate("b", 0.0554, 1.07828)
    fp = C.boundary_fixed_point(0.0554, 1.07828)
    assert r["outcome"] == "punto fijo en θ = 0" and r["theta_end"] == 0.0
    assert r["S_end"] == pytest.approx(fp["f"], abs=1e-9) and fp["f"] < 0.999 and fp["r_over_r_tv"] > 1.0
    P = C.ReducedLandscape(0.0554, "b", 1.07828)
    assert max(abs(v) for v in P.velocity(fp["r"], 0.0, "E0")) < 1e-12 and fp["outward"] < 0.0
    cases = json.loads((REPO / "results/2026-12-19_t_conv_2_r2_run/run.json").read_text(encoding="utf-8"))["cases"]
    stalled = [c for c in cases if c["cause"] == "max_steps"]
    assert len(stalled) == 46
    for c in stalled:
        assert c["runs"][-1]["S_end"] == pytest.approx(C.boundary_fixed_point(c["delta0"], c["scale"])["f"], abs=1e-10)
        assert c["scale"] > C.boundary_threshold(c["delta0"])
    assert C.integrate("b", 0.0554, 0.99 * C.boundary_threshold(0.0554))["outcome"] == "descarga"


def test_the_potential_only_falls_in_the_interior_mutant_conversion_current():
    """Con C = V, J∇v ⊥ ∇v: dv/ds = −|∇v|² en el interior, y no hay giro sostenido. Mutante: la corriente de conversión del
    brazo c sí trabaja, y con κ̂ grande v sube."""
    P = C.ReducedLandscape(0.003, "b", 20.0)
    for M, E in ((1.2, 0.3), (0.7, 1.1), (0.2, 1.7)):
        gM, gE = P.g(M, E)
        a, b = P.velocity(M, E)
        assert gM * a + gE * b == pytest.approx(-(gM * gM + gE * gE), rel=1e-12)
    Q = C.ReducedLandscape(0.003, "c", 20.0)
    gM, gE = Q.g(0.2, 1.9)
    a, b = Q.velocity(0.2, 1.9)
    assert gM * a + gE * b > 0.0


def test_the_strong_current_blows_up_at_a_finite_sigma_mutant_below_the_threshold():
    """Brazo c con κ̂ = 7.36806: diverge en ŝ = 0.98976 con los cuatro métodos, el σ en que diverge el reloj con h/16 (31 673
    pasos). Mutante: por debajo del umbral, cruza y vuelve."""
    ss = [C.integrate("c", 0.003, 7.36806, method=m) for m in C.METHODS]
    assert {r["outcome"] for r in ss} == {"divergencia"}
    assert max(r["s_end"] for r in ss) - min(r["s_end"] for r in ss) < 1e-7
    assert ss[0]["s_end"] == pytest.approx(31673 * 5e-4 / 16, abs=5e-5)
    low = C.integrate("c", 0.003, 6.4)
    assert low["outcome"] == "descarga" and len(low["S_ups"]) == len(low["S_downs"]) == 1


def test_extrema_find_a_double_crossing_inside_one_step_mutant_sign_changes_only():
    """Cerca del umbral, la trayectoria sube y baja por la diagonal dentro de un paso. Con los extremos de x_M − x_E el
    cruce se ve. Mutante: solo con los signos en los pasos, se pierde."""
    scale = 1.3624027
    seen = C.integrate("b", 0.003, scale)
    missed = C.integrate("b", 0.003, scale, find_extrema=False)
    assert len(seen["S_ups"]) == 1 and seen["chi_min"] < 0.0
    assert not missed["S_ups"]


@pytest.mark.parametrize("arm", ["b", "c"])
def test_no_scale_puts_the_first_crossing_in_the_window_mutant_smaller_delta0(arm):
    """El primer cruce más tardío es el tangente, en el umbral de la escala, y se adelanta al subirla. Con δ₀ = 0.003, el
    menor de la malla congelada, queda en S < 0.95. Mutante: con δ₀ = 0.0005, fuera de la malla, el techo entra en la
    ventana."""
    th = C.crossing_threshold(arm, 0.003)
    assert 0.92 < th["S_first_up"] < 0.95
    ups = [C.integrate(arm, 0.003, th["scale"] * f)["S_ups"][0] for f in (1.0, 1.05, 1.5, 3.0, 10.0)]
    assert ups == sorted(ups, reverse=True) and ups[0] == th["S_first_up"]
    assert C.crossing_threshold(arm, 0.0005)["S_first_up"] > 0.96


def test_the_published_comparison_matches_the_module():
    """Los valores publicados en comparison.json son los del módulo, y ningún primer cruce cae en la ventana."""
    doc = json.loads((REPO / "results/2026-12-22_t_conv_2_r2_integrators/comparison.json").read_text(encoding="utf-8"))
    s = doc["summary"]
    assert len(doc["configurations"]) == 150 and s["methods_agree"] and s["crossing_agrees_with_clock"]
    assert s["first_crossings_in_window"] == 0 and s["n_boundary_fixed_points"] == 46
    assert sum(r["outcome"] == "divergencia" for r in doc["configurations"]) == 22
    for r in (doc["configurations"][0], doc["configurations"][40], doc["configurations"][149]):
        o = C.integrate(r["arm"], r["delta0"], r["scale"])
        assert o["outcome"] == r["outcome"] and [round(u, 8) for u in o["S_ups"][:1]] == (
            [] if r["S_first_up_independent"] is None else [round(r["S_first_up_independent"], 8)])
