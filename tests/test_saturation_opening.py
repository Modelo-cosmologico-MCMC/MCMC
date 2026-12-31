"""H-GEN-001G: apertura por saturación (core/saturation_opening.py; acta del 19-dic, §8), con un mutante por control."""

import math

import numpy as np
import pytest

from core import saturation_opening as M


@pytest.fixture(scope="module")
def C():
    return M.controls()


def test_the_reference_opens_only_after_saturation_with_the_four_conditions_mutant_no_saturation(C):
    """La libertad nueva se abre después de saturar la extensión y la propagación, con J > 0 y T > umbral: las cuatro
    condiciones del acta en el S de la apertura. Mutante: sin saturación la tensión residual no crece y no se abre."""
    p = M.Params()
    d = C["6_apertura"]
    assert d["opened"] and not d["closed_again"] and d["S_open"] > d["S_threshold"]
    k = d["conditions_at_open"]
    assert k["L_over_Lmax"] > 0.999 and k["c_over_cmax"] > 0.999
    assert k["dL_dS"] < 2e-3 * p.a * p.E_tot and k["dc_dS"] < 2e-3 * p.b * p.E_tot     # frente al ritmo inicial
    assert k["J"] > 0 and k["T"] > d["threshold_T"]
    s = C["sin_saturacion"]
    assert not s["opened"] and s["T_max"] < 1e-3


@pytest.mark.parametrize("name", ["1_acumulacion_sin_apertura", "2_reabsorcion_central", "3_mas_densidad_sellada",
                                  "4_menos_colisiones"])
def test_controls_1_to_4_keep_the_freedom_closed(C, name):
    assert not C[name]["opened"]


def test_what_each_control_does_with_the_residual_tension_mutant_reference(C):
    """1: la tensión crece sin abrir (g = 0); 2 y 3: se estanca en J/r y J/σ_s = 0.5, bajo el umbral 1, y en 3 va a la
    energía sellada; 4: las colisiones se apagan antes de saturar. Mutante: la referencia sí abre con el mismo umbral."""
    assert C["1_acumulacion_sin_apertura"]["T_max"] > 20 * C["6_apertura"]["threshold_T"]
    for name in ("2_reabsorcion_central", "3_mas_densidad_sellada"):
        assert C[name]["T_max"] == pytest.approx(0.5, abs=1e-3) and C[name]["T_max"] < C[name]["threshold_T"]
    assert C["3_mas_densidad_sellada"]["Es_final"] > 20 * C["6_apertura"]["Es_final"]
    assert C["4_menos_colisiones"]["T_max"] < 0.05
    assert C["6_apertura"]["opened"]


def test_the_freedom_returns_in_both_variants_the_subcritical_later_mutant_no_reabsorption(C):
    """Si las colisiones paran y la masa central reabsorbe la tensión, la libertad vuelve a cerrarse: la supercrítica al
    bajar T de 1, la subcrítica más tarde, al bajar del espinodal 0.75. Con T = 0.85 la subcrítica sigue en su rama
    abierta y la supercrítica ya se cierra. Mutante: sin reabsorción la tensión no baja y la libertad sigue abierta."""
    a, b = C["5a_retorno_supercritico"], C["5b_retorno_subcritico"]
    assert a["opened"] and b["opened"] and a["closed_again"] and b["closed_again"]
    assert b["tau_close"] > a["tau_close"] + 2.0
    for name, open_at_085 in (("5a_retorno_supercritico", False), ("5b_retorno_subcritico", True)):
        p = M.Params(**C[name]["params"])
        run = M.simulate(p)
        i = np.nonzero((run["tau"] > p.tau_off) & (run["T"] < 0.85))[0][0]
        assert bool(abs(run["q"][i]) > 0.8) is open_at_085
        assert (M.q_star(p, run["T"][i]) > 0) is open_at_085
    mutant = M.Params(**{**C["5a_retorno_supercritico"]["params"], "r": 0.0})
    d = M.diagnose(M.simulate(mutant), mutant)
    assert d["opened"] and not d["closed_again"]


def test_a_r6_type_gate_opens_without_a_persistent_source_and_saturation_does_not_mutant_persistent_source():
    """Si las colisiones paran cerca de la saturación (τ_off = 4.5), antes de que la tensión residual pase el umbral, la
    apertura por saturación no ocurre y la compuerta de tipo R6, que solo mira el avance L/L_max, sí. Mutante: con la
    fuente activa, las dos se abren. Si la fuente para después de que la tensión pase el umbral, la saturación también se
    abre tras el apagado (tests/test_saturation_memory.py)."""
    c = M.compare_with_r6()
    assert not c["residual"]["opened"] and c["r6"]["opened"]
    assert c["residual"]["L_over_Lmax_at_stop"] > 0.9
    both = M.compare_with_r6(tau_off=math.inf)
    assert both["residual"]["opened"] and both["r6"]["opened"]


def test_the_decade_appears_only_if_the_capacities_carry_it_mutant_other_ratios():
    """Con capacidades iguales los cocientes de las aperturas son 2 y 1.5. Con capacidades ℓ^d tienden a ℓ: la Década
    exige ℓ = 10, que el mecanismo no deriva. Mutante: con ℓ = 7 los cocientes siguen a 7, no a 10."""
    assert M.ratios(M.chain_openings([1, 1, 1])) == pytest.approx([2.0, 1.5])
    r10 = M.ratios(M.chain_openings(M.capacities_from_linear_scale(10.0), threshold=0.01))
    assert 10.0 < r10[1] < r10[0] < 11.1
    r7 = M.ratios(M.chain_openings(M.capacities_from_linear_scale(7.0), threshold=0.01))
    assert 7.0 < r7[1] < r7[0] < 8.1


def test_branches_of_the_new_freedom_mutant_supercritical_has_no_branch_above_threshold():
    """q* = √(−μ²/λ) en la supercrítica; la subcrítica (λ = −1, λ₆ = 1) tiene rama abierta mientras μ² < λ²/(4λ₆) = ¼.
    Mutante: con μ² = 0.15 > 0 la supercrítica no tiene rama."""
    sup, sub = M.Params(), M.Params(lam=-1.0, lam6=1.0)
    assert M.q_star(sup, 2.0) == pytest.approx(1.0) and M.q_star(sup, 0.85) == 0.0
    assert M.q_star(sub, 0.85) > 0.8 and M.q_star(sub, 0.7) == 0.0
