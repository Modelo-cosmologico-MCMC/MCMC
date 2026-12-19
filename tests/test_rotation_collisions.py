"""H-GEN-001H: giro y colisiones en V2D (core/rotation_collisions.py; acta del 19-dic, §9), con mutantes."""

from dataclasses import replace

import pytest

from core import rotation_collisions as M


@pytest.fixture(scope="module")
def C():
    return M.cases()


def test_the_mechanical_energy_balance_holds_without_growth_mutant_double_counted_power(C):
    """Con α = 0, d(E_rot + E_rad + U)/dt = −P + W: el balance cierra a 10⁻⁶ en todos los casos. Mutante: contar dos veces
    la potencia transformada no cierra el caso 3."""
    for name, d in C.items():
        p = M.Params(**d["params"])
        if p.alpha:
            continue
        b = M.energy_balance(M.simulate(p), p)
        assert b["E_mec_final"] == pytest.approx(b["expected"], abs=1e-6), name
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
    four, five, six = (C[k] for k in ("4_contrarrotacion_con_autoatraccion", "5_con_transferencia_energetica",
                                      "6_con_crecimiento_y_sellado"))
    assert five["E_transformed"] > four["E_transformed"] and six["E_transformed"] > four["E_transformed"]
    assert six["t_stop"] > four["t_stop"] + 0.2
    assert five["state"] == six["state"] == "colapso hacia el centro"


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
