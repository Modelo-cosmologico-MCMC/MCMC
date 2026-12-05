"""Fondo y crecimiento lineal con conversión ECV–MCV (R8): solo leyes sintéticas y cifras ya publicadas en PR-65.

Antes de congelar la preinscripción no se proyecta ninguna ley del catálogo al plano (w0, wa) ni se ajusta a ningún dato:
estos tests comprueban el instrumento con leyes de juguete, la composición del contacto que pide la decisión 1 del autor
y la Δ del contacto que PR-65 ya dejó escrita.
"""

import math

import numpy as np
import pytest
from scipy.integrate import quad, solve_ivp

from cosmology import ecv_mcv_background as B
from cosmology.halo_exchange import F_BH, Setup, combine, delta_today, law_profiles

OM, H, WB = 0.315, 0.674, 0.0224


def bump(amp=0.3, z0=1.0, width=0.6, offset=-0.05):
    return lambda z: amp * np.exp(-0.5 * ((z - z0) / width) ** 2) + offset


@pytest.fixture(scope="module")
def profiles():
    return law_profiles(Setup())


@pytest.fixture(scope="module")
def profiles_u(profiles):
    return B.resample_profiles(profiles)


def test_no_conversion_is_flat_lcdm_with_exact_closure_today():
    bg = B.solve_background(OM, H, WB, B.no_conversion())
    orad = B.OMEGA_R_H2 / H ** 2
    assert bg.E2[0] == 1.0 and bg.admissible and bg.delta_today == pytest.approx(0.0, abs=1e-15)
    z = np.array([0.0, 0.3, 1.0, 2.5, 6.0, 50.0, 1090.0])
    exact = OM * (1 + z) ** 3 + orad * (1 + z) ** 4 + (1 - OM - orad)
    assert np.allclose(bg.E_of_z(z) ** 2, exact, rtol=1e-11)
    for zq in (0.5, 6.0, 1090.0):
        ref = quad(lambda t: 1.0 / math.sqrt(OM * (1 + t) ** 3 + orad * (1 + t) ** 4 + 1 - OM - orad), 0, zq, epsrel=1e-12, limit=400)[0]
        assert float(bg.chi_of_z(zq)[0]) == pytest.approx(ref, rel=1e-9)
    assert bg.omega_m_early == pytest.approx(OM * H ** 2, rel=1e-14)


def test_quadrature_matches_the_independent_ode_integrator():
    for law in (bump(), bump(amp=-0.2, offset=0.1), lambda z: 0.4 * np.ones_like(z)):
        diff = B.cross_check(OM, H, WB, B.conversion_from_callable(law))
        assert max(diff.values()) < 1e-7, diff


def test_energy_is_conserved_and_only_moves_between_the_two_sectors():
    conv = B.conversion_from_callable(bump())
    bg = B.solve_background(OM, H, WB, conv)
    res = B.conservation_residual(bg)
    assert res["cierre_hoy"] == 0.0 and res["mcv"] < 1e-12 and res["ecv"] < 1e-8 and res["dE2du"] < 1e-7
    # lo que gana la MCV (en masa comóvil) es la integral de lo que pierde la ECV, pesada por a³
    du = float(bg.u[1] - bg.u[0])
    lost = B._cumsimpson(bg.q * bg.yE * np.exp(-3.0 * bg.u), du)[-1]
    assert bg.Omega_m - bg.Omega_b - bg.M_early == pytest.approx(lost, rel=1e-12)
    # con el integrador adaptativo el balance se cierra hasta la diferencia de interpolar q entre nodos (Simpson frente
    # al interpolador monótono): unas 1e-8 del total transferido
    ode = B.conservation_residual(B.solve_background(OM, H, WB, conv, method="edo"))
    assert ode["mcv"] < 1e-6 and ode["ecv"] < 1e-6 and ode["dE2du"] < 1e-6


def test_contact_is_xi_times_condensation_minus_the_fixed_evaporation(profiles, profiles_u):
    """Decisión 1 del autor: «la condensación estará controlada por ξ y la evaporación E2 mantendrá su normalización fijada
    por la ley del borde. Antes de ejecutar R8 se comprobará que el código utiliza exactamente esa formulación.»"""
    contact = B.catalogue_arms()["arms"][0]
    assert contact.name == "Tc+E2" and contact.role == "principal" and contact.free == ("xi",) and contact.label == "contacto"
    for xi in (0.0, 0.2, 0.5, 1.0):
        assert B.arm_constants(contact, (xi,)) == {"Tc": xi, "E2": 1.0}
        q = B.arm_conversion(contact, (xi,), profiles_u).q
        assert np.array_equal(q, xi * profiles_u["Tc"] - profiles_u["E2"])
        assert np.array_equal(combine(profiles, {"Tc": xi, "E2": 1.0}), xi * profiles["Tc"] - profiles["E2"])
    # con ξ = 0 queda la evaporación: el contacto NO contiene al control Q = 0
    assert np.max(np.abs(B.arm_conversion(contact, (0.0,), profiles_u).q)) > 1e-3
    # los perfiles remuestreados son los de PR-65 en los nodos que comparten las dos rejillas (z = 0 y z = z_ini)
    for k in ("Tc", "E2"):
        assert profiles_u[k][0] == pytest.approx(profiles[k][0], rel=1e-12) and profiles_u[k][-1] == pytest.approx(profiles[k][-1], rel=1e-12)


def test_contact_delta_reproduces_the_figures_already_published_in_pr65(profiles, profiles_u):
    """Δ del contacto con ξ = 0.1 / 0.3 / 1: PR-65 dio −0.006 / +0.006 / +0.045 con H de ΛCDM, la ECV constante y la
    materia temprana fija. El fondo exacto (la ECV evoluciona y el cierre se impone hoy) da lo mismo salvo el segundo
    orden en la conversión: un 10 % de Δ, o 2e-3."""
    contact = B.catalogue_arms()["arms"][0]
    for xi, doc in ((0.1, -0.006), (0.3, 0.006), (1.0, 0.045)):
        bg = B.solve_background(OM, H, WB, B.arm_conversion(contact, (xi,), profiles_u))
        linear = delta_today(combine(profiles, {"Tc": xi, "E2": 1.0}), profiles["z"])
        assert bg.admissible and linear == pytest.approx(doc, abs=6e-4)
        assert bg.delta_today == pytest.approx(linear, abs=max(2e-3, 0.1 * abs(linear)))


def test_catalogue_has_one_principal_arm_and_no_duplicated_tests(profiles_u):
    cat = B.catalogue_arms()
    arms = {a.name: a for a in cat["arms"]}
    assert [a.name for a in cat["arms"] if a.role == "principal"] == ["Tc+E2"]
    secondary = [a for a in cat["arms"] if a.role == "secundario"]
    assert len(secondary) == 26 and len(arms) == 27
    assert {"T1", "T2", "T3", "T4", "Tc", "E1", "E2", "E3", "T3+Tc"} <= set(arms) and "E4" not in arms
    assert cat["equivalent"] == {"E4": "Q0", "T1+E4": "T1", "T2+E4": "T2", "T3+E4": "T3", "T4+E4": "T4", "Tc+E4": "Tc",
                                 "T3+Tc+E4": "T3+Tc"}
    assert all(v == "Q0" or v in arms for v in cat["equivalent"].values())
    assert arms["E2"].free == () and arms["T3"].free == ("xi_s",) and arms["T3+Tc+E2"].free == ("xi",)
    assert arms["T1+E1"].free == ("xi_t", "xi_e") and arms["Tc+E3"].free == ("xi", "xi_e") and arms["T4+E2"].free == ("xi_4",)
    assert B.arm_constants(arms["T3+Tc+E1"], (0.4, 0.7)) == {"T3": 0.4, "Tc": 0.4, "E1": 0.7}
    assert B.arm_constants(arms["E3"], (0.7,)) == {"E3": 0.7}
    with pytest.raises(ValueError):
        B.arm_constants(arms["T1+E1"], (0.4,))
    # ningún par de brazos da la misma ley con constantes genéricas
    seen = {}
    for a in cat["arms"]:
        q = B.arm_conversion(a, tuple(0.37 + 0.2 * i for i in range(len(a.free))), profiles_u).q
        for other, qo in seen.items():
            assert np.max(np.abs(q - qo)) > 1e-6, (a.name, other)
        seen[a.name] = q


def test_e4_is_bounded_and_indistinguishable_from_no_conversion(profiles, profiles_u):
    rm = B.COSMO["Omega_m"] * (1 + profiles["z"]) ** 3 / B.COSMO["Omega_L"]
    assert np.allclose(profiles["E4"], F_BH * rm, rtol=1e-12)
    ref = B.solve_background(OM, H, WB, B.no_conversion())
    e4 = B.solve_background(OM, H, WB, B.Conversion(u=profiles_u["u"], q=-profiles_u["E4"]))
    # en su cota mueve la materia temprana F_BH·ln(1 + z_ini) ≈ 2e-5: muy por debajo de cualquier error de los datos
    assert np.max(np.abs(e4.E2 / ref.E2 - 1.0)) < 5e-5 and abs(e4.delta_today) < 5e-5


def test_cpl_reference_background_has_the_closed_form():
    w0, wa = -0.8, -0.7
    bg = B.cpl_background(OM, H, WB, w0, wa)
    orad = B.OMEGA_R_H2 / H ** 2
    z = np.array([0.0, 0.4, 1.3, 5.0, 30.0, 1090.0])
    a = 1.0 / (1.0 + z)
    de = (1 - OM - orad) * a ** (-3.0 * (1.0 + w0 + wa)) * np.exp(-3.0 * wa * (1.0 - a))
    assert np.allclose(bg.E_of_z(z) ** 2, OM * (1 + z) ** 3 + orad * (1 + z) ** 4 + de, rtol=1e-10)
    assert bg.admissible and bg.delta_today == pytest.approx(0.0, abs=1e-15)
    assert not B.cpl_background(OM, H, WB, -0.5, 0.6).admissible            # w0 + wa ≥ 0 queda fuera del dominio
    with pytest.raises(ValueError):
        B.conservation_residual(bg)


def test_constant_conversion_control_has_the_closed_form_slope_with_conservation():
    """El control fenomenológico (ρ̇_E = −κ·H0·ρ_c0, con la energía entrando en la MCV): 1 + w = κ/(3·E·y_E) y, en a = 1,
    wa ≡ −dw/da = −(1 + w0)·[1.5·Ω_m + 2·Ω_r + 3·(1 + w0)]. Con w0 = −0.90 y −0.803, wa/(1 + w0) = −0.77 y −1.06."""
    orad = B.OMEGA_R_H2 / H ** 2
    for w0, slope in ((-0.90, -0.7725), (-0.803, -1.0635)):
        kappa = 3.0 * (1.0 + w0) * (1.0 - OM - orad)
        bg = B.solve_background(OM, H, WB, B.conversion_from_callable(lambda z: np.zeros_like(z), kappa=kappa))
        w = -1.0 + kappa / (3.0 * np.sqrt(bg.E2) * bg.yE)
        dw_du = (-3.0 * w[0] + 4.0 * w[1] - w[2]) / (2.0 * (bg.u[1] - bg.u[0]))    # −dw/da en a = 1 es dw/du en u = 0
        assert w[0] == pytest.approx(w0, abs=1e-12)
        assert dw_du / (1.0 + w0) == pytest.approx(-(1.5 * OM + 2.0 * orad + 3.0 * (1.0 + w0)), rel=1e-4)
        assert dw_du / (1.0 + w0) == pytest.approx(slope, abs=2e-3)
        assert B.conservation_residual(bg)["mcv"] < 1e-8 and bg.delta_today > 0.0
    with pytest.raises(ValueError):
        B.solve_background(OM, H, WB, B.conversion_from_callable(lambda z: np.zeros_like(z), kappa=0.1), method="cuadratura")


def test_a_law_that_creates_more_mcv_than_there_is_today_is_not_admissible():
    bg = B.solve_background(OM, H, WB, B.conversion_from_callable(lambda z: 3.0 * np.ones_like(z)))
    assert not bg.admissible
    with pytest.raises(ValueError):
        B.solve_growth(bg)


def test_growth_without_conversion_is_the_standard_equation():
    bg = B.solve_background(OM, H, WB, B.no_conversion())
    g = B.solve_growth(bg)
    assert np.allclose(g["delta_b"], g["delta_M"], rtol=1e-12) and np.all(g["nu"] == 0.0)
    assert np.allclose(g["source_ratio"], 1.0) and g["f"][0] == pytest.approx(OM ** 0.55, rel=1e-2)

    def rhs(x, y):                                                   # δ'' + (2 + dlnE/dx)·δ' − 1.5·Ω_m(a)·δ = 0
        u = -x
        e2 = float(bg.E2_of_u(u)[0])
        ym, yr = OM * math.exp(3 * u), bg.Omega_r * math.exp(4 * u)
        return [y[1], -(2.0 - (3 * ym + 4 * yr) / (2 * e2)) * y[1] + 1.5 * ym / e2 * y[0]]
    sol = solve_ivp(rhs, (math.log(1e-3), 0.0), [1e-3, 1e-3], rtol=1e-10, atol=1e-14)
    assert g["delta_m"][0] == pytest.approx(sol.y[0, -1], rel=1e-6)
    assert -g["Theta"][0] == pytest.approx(sol.y[1, -1], rel=1e-6)
    for closure in B.CLOSURES:
        for deficit in B.DEFICITS:
            other = B.solve_growth(bg, closure=closure, deficit=deficit)
            assert np.array_equal(other["delta_m"], g["delta_m"])         # sin conversión, los cierres coinciden


def test_homogeneous_closure_is_the_geodesic_interacting_vacuum_equation():
    """Con δQ = 0 y una sola especie de materia, δ'' + (A + γ)·δ' + (γ' + A·γ − 1.5·y_M/E²)·δ = 0 con A = 2 + dlnE/dx y
    γ = Q/(Hρ_M): la ecuación del vacío interactuante geodésico (Wands, De-Santiago y Wang 2012)."""
    wb = 1e-9                                                        # sin bariones: toda la materia es MCV
    law = bump(amp=0.25, z0=1.2, width=0.7, offset=0.0)
    bg = B.solve_background(OM, H, wb, B.conversion_from_callable(law))
    g = B.solve_growth(bg, closure="homogeneo")
    gamma_grid = bg.q * bg.yE / bg.yM
    dgam_du = np.gradient(gamma_grid, bg.u, edge_order=2)

    def coef(x):
        u = -x
        e2 = float(bg.E2_of_u(u)[0])
        if u > bg.u_ini:
            ym, gam, dgam = bg.M_early * math.exp(3 * u), 0.0, 0.0
        else:
            ym = float(np.interp(u, bg.u, bg.yM))
            gam, dgam = float(np.interp(u, bg.u, gamma_grid)), -float(np.interp(u, bg.u, dgam_du))
        A = 2.0 - (3 * (ym + bg.Omega_b * math.exp(3 * u)) + 4 * bg.Omega_r * math.exp(4 * u)) / (2 * e2)
        return A, gam, dgam, 1.5 * ym / e2

    def rhs(x, y):
        A, gam, dgam, src = coef(x)
        return [y[1], -(A + gam) * y[1] - (dgam + A * gam - src) * y[0]]
    sol = solve_ivp(rhs, (math.log(1e-3), 0.0), [1e-3, 1e-3], rtol=1e-9, atol=1e-13, max_step=0.01)
    assert g["delta_M"][0] == pytest.approx(sol.y[0, -1], rel=2e-4)


def test_the_closures_differ_as_the_author_decision_describes():
    conv = B.conversion_from_callable(bump(amp=0.3, offset=0.0))         # Q > 0: la ECV pasa a MCV
    bg = B.solve_background(OM, H, WB, conv)
    halos = B.solve_growth(bg, closure="halos", deficit="reservorio")
    bound = B.solve_growth(bg, closure="halos", deficit="ligado")
    homog = B.solve_growth(bg, closure="homogeneo")
    # el cierre de halos quita el término de dilución: bariones y MCV crecen igual
    assert np.allclose(halos["delta_b"], halos["delta_M"], rtol=1e-12) and np.all(halos["nu"] == 0.0)
    # el homogéneo diluye el contraste de la MCV
    assert homog["delta_M"][0] < halos["delta_M"][0] and homog["delta_M"][0] < homog["delta_b"][0]
    # con el vacío puro el déficit de ECV queda ligado al halo y refuerza la gravedad
    assert bound["nu"][0] < 0.0 and bound["source_ratio"][0] > 1.0 and bound["delta_m"][0] > halos["delta_m"][0]
    assert B.gradient_force_scale(bound)["sign"] == "restaurador" and B.gradient_force_scale(halos)["k_J_h_per_Mpc"] == math.inf
    assert B.gradient_force_scale(bound)["k_J_h_per_Mpc"] < 0.01             # un campo suave borraría todas las escalas observadas
    # en sentido contrario (la MCV vuelve a ECV) el exceso de ECV ligado al halo resta gravedad
    back = B.solve_growth(B.solve_background(OM, H, WB, B.conversion_from_callable(lambda z: -0.3 * np.ones_like(z))), deficit="ligado")
    assert back["nu"][0] > 0.0 and back["source_ratio"][0] < 1.0 and B.gradient_force_scale(back)["sign"] == "inestable"
    rep = B.stability_report(bound)
    assert rep["source_ratio_min"] > 0.99 and 0.0 < rep["f_min"] < rep["f_max"] < 2.0
    with pytest.raises(ValueError):
        B.solve_growth(bg, closure="otro")


def test_fsigma8_is_read_from_the_velocity_with_the_fiducial_amplitude():
    h = B.COSMO["h"]
    fid = B.solve_background(B.COSMO["Omega_m"], h, B.COSMO["Omega_b"] * h * h, B.no_conversion())
    g = B.solve_growth(fid)
    d0 = B.fiducial_growth_today()
    assert d0 == pytest.approx(g["delta_m"][0], rel=1e-14)
    fs8 = B.f_sigma8(g, np.array([0.0, 0.5, 1.0]), d0)
    assert fs8[0] == pytest.approx(B.SIGMA8_FID * g["f"][0], rel=1e-12)       # en el fiducial, fσ8(0) = σ8·f(0)
    assert 0.40 < fs8[0] < 0.45 and fs8[1] > fs8[0] and fs8[1] > fs8[2] * 0.95
    with pytest.raises(ValueError):
        B.f_sigma8(g, np.array([7.0]), d0)


def test_grid_and_resampling_guards(profiles):
    with pytest.raises(ValueError):
        B.u_grid(6.0, 512)
    with pytest.raises(ValueError):
        B.solve_background(OM, H, WB, B.Conversion(u=B.u_grid(6.0), q=np.zeros(7)))
    fine = B.resample_profiles(profiles, 1025)
    assert len(fine["u"]) == 1025 and fine["z"][-1] == profiles["z"][-1] and set(fine) >= {"T1", "T2", "T4", "Tc", "E1", "E2", "E3", "E4", "acc"}
