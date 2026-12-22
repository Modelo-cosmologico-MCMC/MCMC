"""H-GEN-001H, continuación: giro colectivo con movimiento interno y colisiones dentro y entre poblaciones
(core/rotation_internal.py; acta de continuación del autor del 19-dic, §6), con mutantes."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from core import rotation_internal as M


@pytest.fixture(scope="module")
def C():
    return M.cases()


def test_the_total_energy_is_conserved_mutant_without_compression_heating(C):
    """E = E_rot + E_rad + U + K_int + E_tr se conserva a 1e-8 en los cuatro casos. Mutante: sin el calentamiento por
    compresión (−2σ²·Ṙ/R), la presión trabaja sin pagar y la energía deriva."""
    for name, d in C.items():
        assert d["energy_drift"] < 1e-8, name
    p = M.Params(**C["contrarrotacion_con_dispersion"]["params"])

    def mutant(t, y, p):
        d = M.rhs(t, y, p)
        R, V, s2P, s2A = max(y[0], 1e-12), y[1], max(y[4], 0.0), max(y[5], 0.0)
        d[4] += 2.0 * s2P * V / R
        d[5] += 2.0 * s2A * V / R
        return d
    y0 = [p.R0, 0.0, p.Omega_P, p.Omega_A, p.sig2_P, p.sig2_A, 0.0, 0.0, 0.0]
    sol = solve_ivp(mutant, (0.0, 3.0), y0, args=(p,), method="DOP853", rtol=1e-10, atol=1e-13)
    R, V, wP, wA, s2P, s2A, Etr = sol.y[:7]
    E = R * R * (wP * wP + wA * wA) / 4.0 + 0.5 * V * V - p.G / R + (s2P + s2A) / 4.0 + Etr
    assert np.max(np.abs(E - E[0])) > 1e-3


def test_corotation_collides_when_there_is_internal_motion_mutant_the_101_frequency(C):
    """Sin dispersión, la corrotación no colisiona (el caso 2 de #101). Con dispersión (σ² total 0.2) sigue colisionando:
    dentro de cada población y entre las dos, al final todavía, y transforma 0.0386 sin perder el anillo. Mutante: con la
    frecuencia de #101, que solo mira el giro relativo, la corrotación no colisiona nunca."""
    zero, disp = C["corrotacion_sin_dispersion"], C["corrotacion_con_dispersion"]
    assert zero["E_transformed"] == 0.0 and zero["nu_PA_max_final"] == [0.0, 0.0]
    assert disp["state"] == "anillo ligado" and disp["E_transformed"] == pytest.approx(0.0386, abs=2e-4)
    assert disp["nu_PA_max_final"][1] > 0.1 and disp["nu_intra_max_final"][1] > 0.1
    assert disp["from_intra"] > 0.0 and disp["from_inter"] == 0.0
    p = M.Params(**disp["params"])
    nu_101 = p.ns * p.R0 * abs(p.Omega_P - p.Omega_A)
    assert nu_101 == 0.0


def test_counter_rotation_with_dispersion_collapses_later_and_the_energy_depends_on_the_cut_mutant_the_101_model():
    """La presión de la dispersión retrasa el colapso de la contrarrotación: t = 4.90 con dispersión inicial y 4.52 sin
    ella, porque las colisiones calientan. Lo transformado al llegar a R_min sigue dependiendo del corte: 3.27, 7.70 y
    20.2 con R_min = 0.1, 0.05 y 0.02. Mutante, y control: con ε_tr = 1 (nada calienta) y sin dispersión, el modelo es
    exactamente el de #101, que cae en t = 1.401 y transforma 1.23649."""
    hot = M.Params(Omega_A=-1.0, sig2_P=0.1, sig2_A=0.1)
    run = M.simulate(hot)
    assert run["state"] == "colapso hacia el centro" and run["t_stop"] == pytest.approx(4.905, abs=5e-3)
    assert M.simulate(M.Params(Omega_A=-1.0))["t_stop"] == pytest.approx(4.525, abs=5e-3)
    old = M.simulate(M.Params(Omega_A=-1.0, eps_tr=1.0))
    assert old["t_stop"] == pytest.approx(1.4012, abs=1e-3) and old["Etr"][-1] == pytest.approx(1.23649, abs=1e-5)
    by_cut = [M.simulate(replace(hot, R_min=r))["Etr"][-1] for r in (0.1, 0.05, 0.02)]
    assert by_cut == sorted(by_cut) and by_cut[-1] > 5.0 * by_cut[0]


def test_collective_spin_with_a_relative_part_transforms_through_both_channels_mutant_no_dispersion(C):
    """El giro colectivo con una parte relativa y dispersión es un anillo ligado. Transforma 0.162 por los dos canales, 0.049
    entre poblaciones y 0.113 dentro de cada una, y conserva el momento angular. Mutante, y control: con ε_tr = 1 y sin
    dispersión es el caso 7n de #101, que solo transforma por el giro relativo (0.111783) y se detiene al corrotar."""
    d = C["giro_colectivo_con_parte_relativa_y_dispersion"]
    assert d["state"] == "anillo ligado" and d["E_transformed"] == pytest.approx(0.1624, abs=5e-4)
    assert d["from_inter"] > 0.04 and d["from_intra"] > 0.1
    L0, L1 = d["angular_momentum_initial_final"]
    assert L1 == pytest.approx(L0, abs=1e-8)
    old = M.simulate(M.Params(**{**d["params"], "sig2_P": 0.0, "sig2_A": 0.0, "eps_tr": 1.0}))
    assert old["E_intra"][-1] == 0.0 and old["Etr"][-1] == pytest.approx(0.111783, abs=1e-6)
