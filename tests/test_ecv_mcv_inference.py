"""Estadística de R8 (vector teórico, ajuste, región del plano, proyección, bootstrap, Holm y letras): solo datos sintéticos.

Ningún test evalúa una ley del catálogo contra un dato ni la proyecta al plano (w0, wa). Del diseño real solo se usan las
covarianzas y los redshifts, nunca un valor medido.
"""

import math

import numpy as np
import pytest

from cosmology import ecv_mcv_background as B
from cosmology import ecv_mcv_inference as I
from cosmology.extended_likelihoods import CMB_OBS

TRUTH = np.array([0.1432 / 0.6727 ** 2, 0.6727, 0.02236])         # el ancla: el ΛCDM medio de Planck 2018


@pytest.fixture(scope="module")
def design():
    return I.synthetic_design(seed=1)


@pytest.fixture(scope="module")
def q0():
    return I.NoConversionModel()


@pytest.fixture(scope="module")
def cpl():
    return I.CPLModel()


def bump(z):
    return np.exp(-0.5 * ((z - 0.8) / 0.5) ** 2)


def test_supernova_compression_is_exact_for_smooth_models():
    rng = np.random.default_rng(5)
    n = 260
    z = np.sort(rng.uniform(0.02, 1.12, n))
    zhel = z + rng.normal(0.0, 1e-3, n)
    cov = np.diag(rng.uniform(0.08, 0.2, n) ** 2) + 0.03 ** 2 * np.outer(1 + z, 1 + z) + 0.01 ** 2
    W = np.linalg.inv(cov)
    nodes, A, to_b = I.compress_sn(z, W, 48)
    bg_data = B.cpl_background(0.30, 0.69, 0.0224, -0.85, -0.5)
    mu = 5.0 * np.log10((1 + zhel) * bg_data.chi_of_z(z)) + 43.1 + rng.multivariate_normal(np.zeros(n), cov)
    y = mu - 5.0 * np.log10(z * (1 + zhel))
    b = to_b @ y
    one = np.ones(n)
    Wt = W - np.outer(W @ one, W @ one) / (one @ W @ one)
    const = float(y @ Wt @ y - b @ b)
    assert A.shape == (47, 48) and const > 0.0                         # cae justo el modo constante, el que absorbe M
    from cosmology.dovekie_sn import chi2_sn_marginalized
    for pars in ((0.31, 0.68, 0.0224), (0.25, 0.72, 0.0224), (0.40, 0.60, 0.0224)):
        bg = B.solve_background(*pars, B.no_conversion())
        mu_model = 5.0 * np.log10((1 + zhel) * bg.chi_of_z(z)) + 25.0
        direct = chi2_sn_marginalized(mu_model, mu, W) - math.log(float(np.sum(W)) / (2.0 * math.pi))
        g = 5.0 * np.log10(bg.chi_of_z(nodes) / nodes)
        compressed = float(np.sum((A @ g - b) ** 2)) + const
        assert compressed == pytest.approx(direct, rel=1e-9, abs=1e-7)
    # el mismo cálculo por target_from_values, el camino de los datos
    tgt = I.target_from_values(I.make_design("x", [0.5], ["DM_over_rs"], [[1.0]], z, W, [1.0, 1.0, 1.0], 48),
                               [0.0], y, W, [0.0, 0.0, 0.0])
    assert tgt["sn_const"] == pytest.approx(const, rel=1e-10) and np.allclose(tgt["w"][1:-3], b)


def test_real_design_uses_only_covariances_and_redshifts():
    d = I.repo_design()
    assert d.n_points == {"bao": 13, "sn": 1820, "cmb": 3} and d.n == 13 + 47 + 3
    assert d.bao_kind.count("DV_over_rs") == 1 and d.bao_kind.count("DM_over_rs") == 6 and d.bao_kind.count("DH_over_rs") == 6
    assert list(d.cmb_sigma) == [CMB_OBS[k][1] for k in ("R", "l_A", "omega_b")]
    # la compresión con la covarianza real no depende del número de nodos: 48 frente a 96, con un «dato» sintético
    from cosmology.dovekie_sn import load_dovekie_design, load_dovekie_inv_cov
    z, W = load_dovekie_design()["zHD"], load_dovekie_inv_cov("STAT+SYS")
    rng = np.random.default_rng(11)
    y = 5.0 * np.log10(B.cpl_background(0.30, 0.69, 0.0224, -0.9, -0.3).chi_of_z(z) / z) + rng.normal(0.0, 0.15, len(z))
    bg = B.solve_background(0.33, 0.66, 0.0224, B.no_conversion())
    chi2 = []
    for k in (48, 96):
        nodes, A, to_b = I.compress_sn(z, W, k)
        b = to_b @ y
        one = np.ones(len(z))
        const = float(y @ (W @ y) - (one @ (W @ y)) ** 2 / float(np.sum(W)) - b @ b)
        chi2.append(float(np.sum((A @ (5.0 * np.log10(bg.chi_of_z(nodes) / nodes)) - b) ** 2)) + const)
    assert chi2[0] == pytest.approx(chi2[1], abs=1e-4)


def test_theory_blocks_agree_with_the_existing_likelihood_code_at_lcdm(design, q0):
    from cosmology.background import OMEGA_R0
    from cosmology.desi_background_fit import predict_desi_dr2_vector
    from cosmology.dovekie_sn import mu_model
    om, wb = 0.30, 0.0224
    h = math.sqrt(B.OMEGA_R_H2 / OMEGA_R0)          # el h con el que la radiación de este código es la fija del código previo
    bg = q0.background((om, h, wb))
    blocks = I.theory_blocks(bg, design)
    old = predict_desi_dr2_vector(om, 100.0 * h * blocks["r_d"], data=(design.bao_z, design.bao_kind, None, None, None))
    assert np.allclose(blocks["bao"], old, rtol=1e-8)
    z = np.linspace(0.03, 1.1, 40)
    g = 5.0 * np.log10(bg.chi_of_z(z) / z)
    mu = mu_model(z, z, om) - 5.0 * np.log10(z * (1 + z))
    assert np.ptp(g - mu) < 1e-6                                       # iguales salvo la constante que M absorbe
    assert blocks["cmb"][2] == wb and 1085.0 < blocks["z_star"] < 1095.0


def test_cmb_block_is_anchored_on_the_planck_mean_cosmology(design, q0):
    cal = I.cmb_calibration()
    assert cal["anchor"] == {"h": 0.6727, "omega_m": 0.1432, "omega_b": 0.02236}
    # R sale sin tocar a 3e-5: confirma el ancla y la definición; l_A necesita el factor (su r_s no es el de la integral simple)
    assert cal["R"] == pytest.approx(1.0, abs=1e-4) and cal["l_A"] == pytest.approx(0.99726, abs=2e-5)
    bg = q0.background(TRUTH)
    blocks = I.theory_blocks(bg, design)
    assert blocks["cmb"][0] == pytest.approx(CMB_OBS["R"][0], rel=1e-12)
    assert blocks["cmb"][1] == pytest.approx(CMB_OBS["l_A"][0], rel=1e-12)
    assert blocks["cmb"][2] == CMB_OBS["omega_b"][0]
    assert I.r_drag_mpc(0.02236, 0.1432) == pytest.approx(147.05 * (3.046 / 3.04) ** -0.1, rel=1e-12)
    assert blocks["r_d"] == pytest.approx(147.02, abs=0.01)


def test_fits_recover_the_truth_without_noise(design, q0, cpl):
    target = I.whitened_theory(q0.background(TRUTH), design)
    f0 = I.fit_model(q0, design, target)
    assert f0.ok and f0.chi2 < 1e-12 and np.allclose(f0.p, TRUTH, rtol=1e-7) and f0.at_bound == ()
    pc = np.array([0.31, 0.68, 0.0224, -0.8, -0.7])
    tc = I.whitened_theory(cpl.background(pc), design)
    fc = I.fit_model(cpl, design, tc)
    assert fc.ok and fc.chi2 < 1e-10 and np.allclose(fc.p, pc, atol=1e-5)
    toy = I.ShapeModel("juguete", [bump])
    pt = np.array([0.315, 0.674, 0.0224, 0.35])
    ft = I.fit_model(toy, design, I.whitened_theory(toy.background(pt), design))
    assert ft.ok and ft.chi2 < 1e-10 and np.allclose(ft.p, pt, atol=1e-5) and I.multistart_spread(ft) < 1e-8
    # bajo el nulo sin ruido, la constante del brazo anidado cae en su cota inferior
    fn = I.fit_model(toy, design, target)
    assert fn.chi2 < 1e-10 and fn.p[3] < 1e-6 and "c1" in fn.at_bound
    assert set(f0.as_dict()["params"]) == {"Omega_m", "h", "omega_b"}


def test_region_of_the_plane_and_projection(design, cpl, q0):
    pc = np.array([0.31, 0.68, 0.0224, -0.8, -0.7])
    target = I.whitened_theory(cpl.background(pc), design)
    best = I.fit_model(cpl, design, target)
    assert I.region_distance(cpl, design, target, best, -0.8, -0.7) == pytest.approx(0.0, abs=1e-8)
    far = I.region_distance(cpl, design, target, best, -1.0, 0.0)
    assert far > 1.0                                                   # ΛCDM queda a distancia finita del máximo
    # la covarianza de Fisher reproduce la curvatura del perfil: a 1σ en la dirección mejor medida, D ≈ 1
    cov = I.gauss_newton_covariance(cpl, design, best.p)[3:, 3:]
    vals, vecs = np.linalg.eigh(cov)
    step = math.sqrt(vals[0]) * vecs[:, 0]
    assert I.region_distance(cpl, design, target, best, -0.8 + step[0], -0.7 + step[1]) == pytest.approx(1.0, rel=0.1)
    # un w0waCDM se proyecta sobre sí mismo con fidelidad perfecta; la proyección no toma ningún dato
    proj = I.project_to_cpl(cpl.background(pc), cpl, design)
    assert proj["ok"] and (proj["w0"], proj["wa"]) == pytest.approx((-0.8, -0.7), abs=1e-5) and proj["fidelity"] < 1e-10
    assert I.project_to_cpl(q0.background(TRUTH), cpl, design)["w0"] == pytest.approx(-1.0, abs=1e-5)
    toy = I.ShapeModel("juguete", [bump])
    pt = toy.background(np.array([0.315, 0.674, 0.0224, 0.4]))
    a, b = I.project_to_cpl(pt, cpl, design), I.project_to_cpl(pt, cpl, design)
    assert a == b and a["w0"] > -1.0 and a["wa"] < 0.0 and 0.0 < a["fidelity"] < 1.0   # el signo del dato, sin llegar a él


def test_a_model_that_does_not_contain_the_control_can_fit_worse_than_it(design, q0):
    """Como el contacto: con la constante en cero queda una conversión fija. T puede ser negativo."""
    target = I.whitened_theory(q0.background(TRUTH), design)
    fixed = I.ShapeModel("no-anidado", [bump], fixed=lambda z: -0.08 * np.exp(-z))
    assert np.max(np.abs(fixed.conversion((0.0,)).q)) > 0.0
    T = I.fit_model(q0, design, target).chi2 - I.fit_model(fixed, design, target).chi2
    assert T < -1e-3


def test_bootstrap_is_reproducible_and_does_not_depend_on_the_number_of_workers(design, q0):
    toy = I.ShapeModel("juguete", [bump])
    toy.starts = ((0.3,),)
    null = I.fit_model(q0, design, I.whitened_theory(q0.background(TRUTH), design))
    one = I.bootstrap_null({"juguete": toy}, q0, null, design, n=6, seed=7)
    two = I.bootstrap_null({"juguete": toy}, q0, null, design, n=6, seed=7, workers=2)
    assert np.array_equal(one["T"]["juguete"], two["T"]["juguete"]) and one["ok"].all()
    tail = I.bootstrap_null({"juguete": toy}, q0, null, design, n=3, seed=7, first=3)
    assert np.array_equal(tail["T"]["juguete"], one["T"]["juguete"][3:])      # ampliar B no cambia las réplicas ya hechas
    other = I.bootstrap_null({"juguete": toy}, q0, null, design, n=6, seed=8)
    assert not np.array_equal(other["T"]["juguete"], one["T"]["juguete"])


def test_bootstrap_null_of_a_bounded_nested_arm_follows_the_boundary_mixture(design, q0):
    """Una constante anidada con cota en cero: bajo el nulo, la mitad de las réplicas caen en la cota (T = 0) y el resto
    sigue una χ² de un grado de libertad. Es la calibración que Wilks no da y el bootstrap sí."""
    toy = I.ShapeModel("juguete", [bump])
    toy.starts = ((0.3,),)
    null = I.fit_model(q0, design, I.whitened_theory(q0.background(TRUTH), design))
    T = I.bootstrap_null({"juguete": toy}, q0, null, design, n=160, seed=2026)["T"]["juguete"]
    assert np.all(T > -1e-6)                                           # anidado: nunca peor que el control
    at_bound = float(np.mean(T < 1e-6))
    assert 0.36 < at_bound < 0.64
    assert 0.2 < float(np.mean(T)) < 0.9 and float(np.mean(T > 2.706)) < 0.14
    assert I.p_value(0.0, T) == 1.0 and I.p_value(1e9, T) == pytest.approx(1.0 / 161.0)


def test_holm_step_down():
    out = I.holm({"a": 0.001, "b": 0.02, "c": 0.03, "d": 0.5}, alpha=0.05)
    assert [out[k]["rank"] for k in "abcd"] == [1, 2, 3, 4]
    assert out["a"]["threshold"] == pytest.approx(0.0125) and out["b"]["threshold"] == pytest.approx(0.05 / 3)
    assert [out[k]["reject"] for k in "abcd"] == [True, False, False, False]      # al primer fallo se detiene
    assert I.holm({"a": 0.01, "b": 0.02}, alpha=0.05) == {"a": {"p": 0.01, "rank": 1, "threshold": 0.025, "reject": True},
                                                          "b": {"p": 0.02, "rank": 2, "threshold": 0.05, "reject": True}}
    assert I.holm({}, 0.05) == {}


def test_letter_rule_of_the_author_decision():
    ok = {"conservacion": True, "densidades": True, "estabilidad": True, "crecimiento": True}
    assert I.assign_letter(True, 0.01, True, ok, True)["letter"] == "A"
    assert I.assign_letter(True, 0.01, True, ok, False)["letter"] == "B"
    assert I.assign_letter(True, 0.30, False, ok, True)["letter"] == "C"
    assert I.assign_letter(True, 0.30, False, {**ok, "crecimiento": None}, None)["letter"] == "C"     # sin mejora, C sin más
    assert I.assign_letter(True, 0.01, True, {**ok, "crecimiento": False}, True)["letter"] == "C"
    assert I.assign_letter(True, 0.01, True, {**ok, "estabilidad": False, "crecimiento": None}, True)["letter"] == "C"
    assert I.assign_letter(True, 0.01, True, {**ok, "crecimiento": None}, True)["letter"] == "INDETERMINADO"
    assert I.assign_letter(True, 0.01, True, ok, None)["letter"] == "INDETERMINADO"
    assert I.assign_letter(False, 0.01, True, ok, True)["letter"] == "INDETERMINADO"
    assert I.assign_letter(True, None, None, ok, True)["letter"] == "INDETERMINADO"
    assert "crecimiento" in I.assign_letter(True, 0.01, True, {**ok, "crecimiento": False}, True)["reason"]
    # la condición de crecimiento con las dos variantes del déficit de ECV
    assert I.growth_condition({"ligado": True, "reservorio": True}) is True
    assert I.growth_condition({"ligado": False, "reservorio": False}) is False
    assert I.growth_condition({"ligado": True, "reservorio": False}) is None


def test_observed_values_cannot_be_read_without_the_frozen_preregistration(design, tmp_path):
    with pytest.raises(SystemExit, match="FALLO CERRADO"):
        I.observed_target(design, tmp_path / "preregistration.json")


def test_inadmissible_points_are_rejected_by_the_fit(design, q0):
    strong = I.ShapeModel("fuerte", [lambda z: 6.0 * np.ones_like(z)])
    assert not strong.background(np.array([0.315, 0.674, 0.0224, 1.0])).admissible
    target = I.whitened_theory(q0.background(TRUTH), design)
    fit = I.fit_model(strong, design, target)
    assert fit.ok and strong.background(fit.p).admissible and fit.chi2 < 1e-6       # el ajuste se queda en la zona admisible
    blocks = I.block_chi2(I.whitened_theory(q0.background(np.array([0.33, 0.66, 0.0224])), design), target, design)
    assert set(blocks) == {"bao", "sn", "cmb"} and all(v > 0.0 for v in blocks.values())
