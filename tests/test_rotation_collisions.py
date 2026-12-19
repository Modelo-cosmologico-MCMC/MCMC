"""H-GEN-001H: giro y colisiones en V2D (core/rotation_collisions.py; acta del 19-dic, §9), con mutantes."""

from dataclasses import replace

import pytest

from core import rotation_collisions as M


@pytest.fixture(scope="module")
def C():
    return M.cases()


def test_the_energy_balance_closes_with_the_growth_work_mutant_without_it(C):
    """d(E_rot + E_rad + U)/dt = −P + W − α·f_cre·P·V̇: con el trabajo del crecimiento, W_grow, el balance cierra a 10⁻⁶ en
    todos los casos, también en el 6 (acta de continuación del 19-dic, §6). Mutantes: sin W_grow, el caso 6 no cierra por
    107; y contar dos veces la potencia transformada no cierra el caso 3."""
    for name, d in C.items():
        p = M.Params(**d["params"])
        b = M.energy_balance(M.simulate(p), p)
        assert b["E_mec_final"] == pytest.approx(b["expected"], abs=1e-6), name
        if not p.alpha:
            assert b["growth_work"] == 0.0
    p6 = M.Params(**C["6_con_crecimiento_y_sellado"]["params"])
    b6 = M.energy_balance(M.simulate(p6), p6)
    assert b6["growth_work"] == pytest.approx(107.108, abs=1e-3)
    assert abs(b6["E_mec_final"] - b6["expected_without_growth_work"]) > 100.0
    p = M.Params(**C["3_contrarrotacion_sin_autoatraccion"]["params"])
    run = M.simulate(p)
    b = M.energy_balance(run, p)
    assert abs(b["E_mec_initial"] - 2.0 * run["Etr"][-1] - b["E_mec_final"]) > 0.1


def test_corotation_is_stable_and_collisionless_mutant_counter_rotation(C):
    """La corrotación es un anillo ligado sin colisiones: estabiliza y no transforma. Mutante: la contrarrotación sí colisiona."""
    d = C["2_corrotacion"]
    assert d["state"] == "anillo ligado" and d["E_transformed"] == 0.0 and d["max_collision_rate"] == 0.0
    assert d["R_final"] == pytest.approx(1.0, abs=1e-6)
    assert C["4_contrarrotacion_con_autoatraccion"]["max_collision_rate"] > 1.0


def test_without_rotation_the_populations_fall_to_the_centre_without_transforming(C):
    d = C["1_sin_rotacion"]
    assert d["state"] == "colapso hacia el centro" and d["E_transformed"] == 0.0


def test_counter_rotation_alone_transforms_transiently_as_the_ring_expands(C):
    """Sin autoatracción, la contrarrotación transforma parte de su energía (0.44 de 0.5) mientras el anillo se expande;
    la frecuencia de colisión cae por debajo del 1 % de su máximo."""
    d = C["3_contrarrotacion_sin_autoatraccion"]
    assert 0.0 < d["E_transformed"] < d["E_rot0"]
    assert d["final_collision_rate"] < 0.01 * d["max_collision_rate"] and d["R_final"] > 10.0


def test_with_self_attraction_counter_rotation_collapses_and_infall_powers_the_transformation_mutant_no_attraction(C):
    """Sin momento angular neto, la contrarrotación con autoatracción cae al centro en t ≈ 1.4; la caída acelera el giro y
    transforma más que la energía de rotación inicial: el exceso sale de la caída, no de la rotación. Mutante: sin
    autoatracción no pasa de la energía de rotación."""
    d = C["4_contrarrotacion_con_autoatraccion"]
    assert d["state"] == "colapso hacia el centro" and d["t_stop"] < 2.0
    assert d["E_transformed"] > 2.0 * d["E_rot0"]
    assert C["3_contrarrotacion_sin_autoatraccion"]["E_transformed"] < d["E_rot0"]


def test_transfer_and_growth_add_transformation_and_growth_delays_the_collapse(C):
    """En el evento de colapso (R = 0.05): 1.23649 (4), 2.38743 (5) y 1.96050 (6), los valores de la revisión del 19-dic.
    La transferencia transforma más que el crecimiento, y el crecimiento retrasa el colapso. Ese retraso lo paga un trabajo
    de 107, cien veces la energía que el caso 6 destina a crear: el término de crecimiento no es coherente con el
    presupuesto energético del modelo."""
    four, five, six = (C[k] for k in ("4_contrarrotacion_con_autoatraccion", "5_con_transferencia_energetica",
                                      "6_con_crecimiento_y_sellado"))
    assert four["E_transformed"] == pytest.approx(1.23649, abs=1e-5)
    assert five["E_transformed"] == pytest.approx(2.38743, abs=1e-5)
    assert six["E_transformed"] == pytest.approx(1.96050, abs=1e-5)
    assert five["E_transformed"] > six["E_transformed"] > four["E_transformed"]
    assert six["t_stop"] > four["t_stop"] + 0.2
    assert five["state"] == six["state"] == "colapso hacia el centro"
    assert six["growth_work"] > 100.0 * six["destinations"]["creada"]


def test_the_generic_case_relaxes_to_corotation_mutant_without_collisions(C):
    """Con rotación neta y una componente relativa, las colisiones amortiguan el momento angular relativo R²(Ω_P − Ω_A) y
    el anillo tiende a la corrotación: la frecuencia de colisión cae del 1 al 0.023. Mutante: sin colisiones (σn = 0) el
    momento angular relativo se conserva y no se transforma nada."""
    d = C["7_mixta_rotacion_neta_y_relativa"]
    assert d["state"] == "anillo ligado" and d["final_collision_rate"] < 0.05 * d["max_collision_rate"]
    p = M.Params(**d["params"])
    run = M.simulate(p)
    rel = run["R"] ** 2 * (run["Omega_P"] - run["Omega_A"])
    assert rel[-1] < 0.1 * rel[0]
    q = replace(p, sigma_n=0.0)
    run0 = M.simulate(q)
    rel0 = run0["R"] ** 2 * (run0["Omega_P"] - run0["Omega_A"])
    assert run0["Etr"][-1] == 0.0 and abs(rel0[-1] - rel0[0]) < 1e-6


def test_the_three_destinations_keep_the_declared_fractions(C):
    for name, d in C.items():
        e, dest = d["E_transformed"], d["destinations"]
        if e > 0:
            assert dest["creada"] == pytest.approx(0.5 * e) and dest["sellada"] == pytest.approx(0.3 * e)
            assert dest["dinamica"] == pytest.approx(0.2 * e), name


def test_the_final_state_is_the_event_state_independent_of_sampling_mutant_last_sample(C):
    """Acta de continuación del 19-dic, §6: el estado final es el del evento (sol.t_events, sol.y_events). Con 401, 4001 y
    40001 muestras y con DOP853, RK45 y Radau, la energía en el evento es la misma. Mutante: la última muestra antes del
    evento, que daba la versión anterior, cambia con n más de un 50 % en el caso 5."""
    p = M.Params(**C["5_con_transferencia_energetica"]["params"])
    sens = M.sensitivity(p, R_mins=(0.05,))
    by_n = list(sens["E_transformed_by_n"].values())
    assert max(by_n) - min(by_n) < 1e-9
    for method in ("RK45", "Radau"):
        assert M.simulate(p, method=method)["Etr"][-1] == pytest.approx(by_n[0], rel=1e-6)
    last = list(sens["last_sample_before_event_by_n"].values())
    assert (max(last) - min(last)) / max(last) > 0.5


def test_the_energy_at_the_collapse_depends_on_the_cut_mutant_a_finite_limit():
    """Al caer al centro, la energía transformada al llegar a R_min crece al bajar el corte: es una medida del corte
    numérico, no del estado en el centro. Con R_min = 0.1, 0.05, 0.02 y 0.01, el caso 4 da 0.82, 1.24, 3.32 y 16.4, y el
    orden entre los casos 4 y 6 cambia con el corte. Mutante: un límite finito sería una sucesión de Cauchy, y no lo es."""
    four = M.sensitivity(M.Params(), ns=(4001,))["E_transformed_by_R_min"]
    six = M.sensitivity(replace(M.Params(), alpha=1.0), ns=(4001,))["E_transformed_by_R_min"]
    v4 = [four[k] for k in ("0.1", "0.05", "0.02", "0.01")]
    assert v4 == sorted(v4) and v4[-1] > 10.0 * v4[0]
    assert v4[-1] - v4[-2] > v4[1] - v4[0]
    assert (four["0.05"] < six["0.05"]) and (four["0.01"] > six["0.01"])


def test_the_mixed_case_with_the_same_initial_energy_still_relaxes_to_corotation_mutant_unnormalized(C):
    """Control del caso mixto con la misma energía inicial de rotación que los casos 2–6 (0.5): anillo ligado, energía
    transformada 0.111783 y momento angular conservado (0.894427). Mutante: el caso 7 sin normalizar parte de 0.625."""
    d = C["7n_mixta_con_la_misma_energia"]
    assert d["E_rot0"] == pytest.approx(0.5, abs=1e-12) and d["state"] == "anillo ligado"
    assert d["E_transformed"] == pytest.approx(0.111783, abs=1e-6)
    L0, L1 = d["angular_momentum_initial_final"]
    assert L0 == pytest.approx(0.894427, abs=1e-6) and L1 == pytest.approx(L0, abs=1e-8)
    assert d["final_collision_rate"] < 0.05 * d["max_collision_rate"]
    assert C["7_mixta_rotacion_neta_y_relativa"]["E_rot0"] == pytest.approx(0.625)
