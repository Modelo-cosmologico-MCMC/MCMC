"""H-GEN-001G, continuación (core/saturation_memory.py; acta de continuación del autor del 19-dic, §5 y §8), con mutantes.
Realización auxiliar sin datos; no toca T-CASC-1 ni la definición de S."""

import warnings

import numpy as np
import pytest

from core import saturation_memory as S
from core import saturation_opening as M


@pytest.fixture(scope="module")
def scan():
    return {(row["tau_off"], row["r"]): row for row in S.source_off_scan(r_values=(0.0, 0.1, 0.5))}


def test_the_freedom_can_open_after_the_source_stops_the_review_counterexamples_mutant_early_stop(scan):
    """Con r = 0, las cifras de la revisión: con τ_off = 5.5, 6 y 7 la libertad se abre después del apagado, en τ = 14.18,
    10.30 y 8.45, con T_max = 1.5532, 2.0256 y 3.0058; con τ_off = 9 se abre con la fuente activa (8.13). Mutante: con
    τ_off = 4.5, T_max = 0.7146 no llega al umbral y no se abre."""
    for t_off, t_open, T_max in ((5.5, 14.18, 1.5532), (6.0, 10.30, 2.0256), (7.0, 8.45, 3.0058)):
        row = scan[(t_off, 0.0)]
        assert row["opened"] and row["after_stop"] and not row["source_active_at_open"]
        assert row["tau_open"] == pytest.approx(t_open, abs=0.011) and row["T_max"] == pytest.approx(T_max, abs=1e-4)
    nine = scan[(9.0, 0.0)]
    assert nine["opened"] and not nine["after_stop"] and nine["tau_open"] == pytest.approx(8.13, abs=0.011)
    early = scan[(4.5, 0.0)]
    assert not early["opened"] and early["T_max"] == pytest.approx(0.7146, abs=1e-4)


def test_what_opens_after_the_stop_is_the_stored_tension_mutant_reabsorption(scan):
    """La apertura tras el apagado depende de la tensión guardada (la memoria), no de la fuente: con reabsorción r = 0.1 la
    memoria decae y solo se abre con τ_off = 7; con r = 0.5, con ninguno. Mutante: sin reabsorción se abre con 5.5, 6 y 7."""
    assert [scan[(t, 0.1)]["after_stop"] for t in (5.5, 6.0, 7.0)] == [False, False, True]
    assert not any(scan[(t, 0.5)]["opened"] for t in (4.5, 5.5, 6.0, 7.0, 9.0))
    assert all(scan[(t, 0.0)]["after_stop"] for t in (5.5, 6.0, 7.0))


def test_the_clock_S_stops_while_q_evolves_and_the_diagnosis_divides_by_nothing_mutant_the_old_division(scan):
    """Tras el apagado, dS/dτ = 0 mientras q crece: en S, la apertura cae en el S del apagado. El diagnóstico ya no divide
    por dS = 0 (antes daba nan con un aviso de numpy). dL/dS queda sin definir y se publica dL/dτ. Mutante: la división
    antigua, gradiente(L)/gradiente(S), avisa de división inválida en el mismo punto."""
    row = scan[(6.0, 0.0)]
    assert row["S_frozen_at_open"] and row["S_open"] == pytest.approx(row["S_at_stop"], abs=1e-9)
    p = M.Params(tau_off=6.0)
    run = M.simulate(p)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        d = M.diagnose(run, p)
    c = d["conditions_at_open"]
    assert c["dL_dS"] is None and c["dc_dS"] is None and c["dS_dtau"] == 0.0 and c["S_frozen"]
    i = int(np.nonzero(np.abs(run["q"]) > 0.1)[0][0])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _ = np.gradient(run["L"])[i] / np.gradient(run["S"])[i]
    assert any(issubclass(x.category, RuntimeWarning) for x in w)


def test_the_budget_closes_with_every_channel_mutant_without_the_seal_energy():
    """∫J = κ·L + E_s + ε_c·c + T + ∫r·T + ∫γ·q²·T + E_sello cierra a 1e-10, también con sello, reabsorción e inversión.
    Mutante: sin la energía del sello el presupuesto no cierra (le falta c_s·σ)."""
    p = M.Params(r=0.1, gamma=0.5, tau_off=12.0, tau_end=60.0)
    s = S.Seal(k_s=1.0, g_s=2.0, c_s=0.5, tau_inv=20.0, tau_kick=40.0)
    run = S.simulate_seal(p, s)
    assert S.budget(run, p)["max_abs_residual"] < 1e-10
    missing = run["Jint"] - (p.kappa * run["L"] + run["Es"] + p.eps_c * run["c"] + run["T"] + run["drain_r"] + run["drain_gamma"])
    assert abs(missing[-1]) == pytest.approx(0.5 * run["sigma"][-1], rel=1e-6) and abs(missing[-1]) > 0.4


def test_the_protocol_tells_transient_stable_and_sealed_apart_mutant_weak_seal():
    """El mismo protocolo (apertura, retirada de la fuente en τ = 12, reabsorción de la tensión desde τ = 20 y una
    perturbación de q en τ = 40):
    - con reabsorción r = 0.3 y sin sello, «transitoria»: se cierra antes de la inversión;
    - sin reabsorción ni sello, «estable», tanto la supercrítica como la subcrítica: se cierran al reabsorber la tensión;
    - con sello g_s = 2 > μ₀², «sellada»: sigue abierta sin tensión y vuelve tras la perturbación, también con r = 0.3.
    Mutante: un sello débil, g_s = 0.5 < μ₀², no sostiene la apertura sin tensión y queda «estable»."""
    seal = S.Seal(k_s=1.0, g_s=2.0, c_s=0.5)
    assert S.classify(M.Params(r=0.3), S.Seal())["outcome"] == "transitoria"
    assert S.classify(M.Params(), S.Seal())["outcome"] == "estable"
    assert S.classify(M.Params(lam=-1.0, lam6=1.0), S.Seal())["outcome"] == "estable"
    for p in (M.Params(), M.Params(r=0.3)):
        d = S.classify(p, seal)
        assert d["outcome"] == "sellada" and d["T_after_inversion"] < 1e-6 and d["sigma_final"] > 0.999
    assert S.classify(M.Params(), S.Seal(k_s=1.0, g_s=0.5, c_s=0.5))["outcome"] == "estable"


def test_limits_do_not_emerge_without_a_scale_mutant_no_scale():
    """Sin L_max ni c_max, con un coste de crecer que aumenta con lo creado, la saturación aparece de forma gradual y la
    libertad se abre; el S de la apertura lo fija la escala ℓ (0.145, 0.170, 0.206 y 0.257 con ℓ = 0.5, 1, 2 y 4). El
    máximo se sustituye por otra escala. Mutante: sin escala (ℓ → ∞) no hay saturación ni apertura."""
    S_open = [S.simulate_cost_growth(M.Params(tau_end=60.0), ell)["S_open"] for ell in (0.5, 1.0, 2.0, 4.0)]
    assert all(v is not None for v in S_open) and S_open == sorted(S_open)
    assert S_open[0] == pytest.approx(0.1447, abs=2e-3) and S_open[-1] == pytest.approx(0.2567, abs=2e-3)
    assert not S.simulate_cost_growth(M.Params(tau_end=60.0), 1e6)["opened"]
