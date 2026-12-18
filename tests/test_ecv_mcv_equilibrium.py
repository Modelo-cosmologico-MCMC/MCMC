"""El equilibrio ECV–MCV (acta del autor del 18-dic, §6): el conjunto mínimo de variables, una misma dinámica en los dos
sentidos, el cociente de equilibrio frente al instantáneo y los teoremas T12–T16. Sin datos; posterior a R8. Cada control
declara el mutante que lo hace fallar."""

import math
import random

import numpy as np
import pytest

from cosmology import ecv_mcv_direction as D
from cosmology import ecv_mcv_equilibrium as Q

STATE = (0.4, 1.3, 0.7, 0.01)          # ρ_b, ρ_M, ρ_E, ρ_r en unidades de ρ_c0


def test_minimal_set_is_scale_free_mutant_family_normalized_today():
    """Sin una escala nueva, K solo puede depender de los cocientes: no cambia si todas las densidades se multiplican por
    el mismo factor, igual que H² y R divididos por ρ_E. Mutante: la familia de T8 normalizada con el fondo de hoy
    (K ∝ ρ_m/ρ_m,0) sí cambia, porque esconde la escala de hoy."""
    lam = 3.7
    scaled = tuple(lam * v for v in STATE)
    for K in (Q.K_power(0.8, 1.7), Q.K_saturating(5.0, 3.0, 2.0), Q.K_power(2.0, 2.0, "x_b"), Q.K_power(1.0, 0.5, "r")):
        assert K(0.0, *scaled) == pytest.approx(K(0.0, *STATE), rel=1e-13)
    a, b = Q.background_scalars(*STATE), Q.background_scalars(*scaled)
    assert a["H2_over_E"] == pytest.approx(b["H2_over_E"], rel=1e-14) and a["R_over_E"] == pytest.approx(b["R_over_E"], rel=1e-14)
    assert a["x"] == pytest.approx(a["x_b"] + a["r"])
    mutant = D.K_family("rho_m", 1.0, 1.0)
    assert mutant(0.0, *scaled) == pytest.approx(lam * mutant(0.0, *STATE), rel=1e-12)


def test_one_dynamics_gives_both_directions_and_stability_is_convexity_mutant_ideal_part_only():
    """Una sola dinámica (la relajación de un potencial f con interacción) da los dos sentidos con tasas de expresión
    distinta: el flujo neto tiene el signo de K − r, con K = (n_M/n_E)·e^ψ, y se anula en r = K. En cada equilibrio, la
    convexidad de f a lo largo del intercambio tiene el signo contrario de la tasa lineal de relajación y el mismo que el
    margen de T13, también en los equilibrios inestables. Mutante: la K de la parte ideal sola (n_M/n_E, constante) no es
    el cociente del equilibrio."""
    rng = random.Random(20261218)
    for c in (-0.7, 0.5, 1.0):
        P = Q.potential_model(lambda m, e, b, c=c: c * m * math.log((b + m) / e), n_M=0.05 if c > 0 else 2.0, n_E=1.0)

        def K(u, yb, yM, yE, yr, P=P):
            return P["K"](yM, yE, yb)
        for _ in range(60):
            m, e, b = rng.uniform(0.05, 3.0), rng.uniform(0.05, 3.0), rng.uniform(0.05, 3.0)
            qc, qe = P["rates"](m, e, b)
            assert np.sign(qc - qe) == np.sign(K(0.0, b, m, e, 0.0) - m / e)
        for b, S in ((1.0, 3.0), (0.3, 4.0)):
            signs = set()
            roots = Q.equilibrium_on_exchange_line(K, b, S)
            assert roots
            for m in roots:
                e = S - m
                qc, qe = P["rates"](m, e, b)
                assert abs(qc - qe) <= 1e-9 * qc
                conv, lam = P["convexity"](m, e, b), Q.exchange_derivative(K, b, m, e)
                margin = Q.stability_margin(K(0.0, b, m, e, 0.0), *Q.elasticities(K, b, m, e))
                assert np.sign(conv) == -np.sign(lam) == np.sign(margin)
                signs.add(int(np.sign(conv)))
                ideal = Q.potential_model(lambda *_: 0.0, n_M=0.05 if c > 0 else 2.0, n_E=1.0)["K"](m, e, b)
                assert abs(ideal - m / e) > 0.05 * (m / e)
            if c > 0:
                assert signs == {1, -1}              # un equilibrio estable y uno inestable en la misma línea


def test_stability_formula_matches_the_relaxation_mutant_criterion_at_fixed_ECV():
    """T13 con la dinámica: en un equilibrio, la tasa lineal de la relajación a lo largo del intercambio es
    −(1 + K)·margen, y una perturbación decae si y solo si el margen es positivo. Mutante: el criterio que mantiene fija la
    ECV (1 − ε_r > 0) da por estable K = 2·x_b², que no lo es."""
    cases = [(Q.K_power(1.0, 0.5, "r"), 1.0, 1.0, 1.0, True), (Q.K_power(1.0, 1.5, "r"), 1.0, 1.0, 1.0, False),
             (Q.K_power(2.0, 2.0, "x_b"), 1.0, 2.0, 1.0, False), (Q.K_power(0.5, 2.0, "x_b"), 1.0, 0.5, 1.0, True)]
    mutant_wrong = 0
    for K, yb, yM, yE, stable in cases:
        Kv = K(0.0, yb, yM, yE, 0.0)
        assert Kv == pytest.approx(yM / yE)                   # es un equilibrio
        eb, er = Q.elasticities(K, yb, yM, yE)
        margin = Q.stability_margin(Kv, eb, er)
        assert Q.exchange_derivative(K, yb, yM, yE) == pytest.approx(-(1.0 + Kv) * margin, rel=1e-6)
        rel = Q.exchange_relaxation(K, yb, yM + yE, yM * (1.0 + 1e-4), t_end=4.0)
        grew = abs(rel["rhoM"][-1] / yM - 1.0) > 1e-4
        assert rel["success"] and (margin > 0) == stable and grew == (not stable)
        mutant_wrong += ((1.0 - er) > 0) != stable
    assert mutant_wrong >= 1


def test_direction_after_every_flux_zero_is_fixed_by_the_elasticity_mutant_sign_of_the_slope():
    """T12 en las historias: en cada cero del flujo, el sentido siguiente es condensación si ε < 1 y evaporación si
    ε > 1, con ε medida en el estado del cero. Se comprueba con leyes de potencia de los dos lados de 1 y con una K
    saturante que cambia de sentido dos veces. Mutante: predecir evaporación siempre que K crezca con la materia (ε > 0)
    falla en los ceros con 0 < ε < 1."""
    runs = [(0.3, Q.K_power(1.0, 0.5)), (0.03, Q.K_power(10.0, 0.5)), (0.3, Q.K_power(0.1, 1.5)),
            (0.03, Q.K_power(0.1, 1.5)), (1.0, Q.K_saturating(5.0, 3.0, 2.0))]
    zeros = 0
    mutant_wrong = 0
    for g, K in runs:
        h = Q.history(g, K)
        assert h["success"] and h["admissible"]
        for c in h["q_changes"]:
            assert c["to"] == c["predicted_to_eps"] == Q.direction_after_flux_zero(c["eps_b"] + c["eps_r"])
            zeros += 1
            mutant_wrong += (-1 if c["eps_b"] + c["eps_r"] > 0 else 1) != c["to"]
    assert zeros >= 6 and mutant_wrong >= 3


def test_equilibrium_regime_flux_does_not_depend_on_the_rate_mutant_constant_K_formula():
    """T14: con Γ_e ≫ H y un equilibrio estable, el flujo tiende a q_eq = 3(1 − ε)/[(1 + K)(1 − ε_r)/K − ε_b], que no
    depende de Γ_e, y el cociente instantáneo sigue al de equilibrio (|r/K − 1| = O(H/Γ_e)). Con ε constante no hay
    inversión. En el régimen lento, el cociente instantáneo se aleja del de equilibrio. Mutante: la fórmula de K constante,
    3K/(1 + K), no converge al flujo."""
    p, K = 0.5, Q.K_power(1.0, 0.5)
    errs = []
    for g in (100.0, 300.0):
        h = Q.history(g, K, n=4001)
        m = h["z"] <= 2.0
        xb, r, Kp = h["yb"] / h["yE"], h["r"], h["K_path"]
        x = xb + r
        qeq = np.array([Q.quasi_static_flux(k, p * a / b, p * c / b) for k, a, b, c in zip(Kp[m], xb[m], x[m], r[m])])
        errs.append(float(np.max(np.abs(h["q"][m] - qeq) / np.abs(qeq))))
        assert np.all(h["q"][m] > 0)                                           # signo de 1 − ε, sin inversión
        assert float(np.max(np.abs(h["q"][m] - 3 * Kp[m] / (1 + Kp[m])) / (3 * Kp[m] / (1 + Kp[m])))) > 0.03
        tracking = float(np.max(np.abs(r[m] / Kp[m] - 1.0)))         # la última, con Γ_e = 300·H0
    assert errs[1] < 2e-3 and errs[1] < errs[0] / 3 and tracking < 0.03
    slow = Q.history(0.03, K)
    assert float(np.max(np.abs(slow["balance"]))) > 0.5


def test_constant_elasticity_inverts_the_flux_at_most_once_and_fixes_the_crossing_mutant_saturating_K():
    """T15: sin época preferida (ley de potencia), el flujo se invierte como mucho una vez, en el sentido que fija p frente
    a 1, y w cruza −1 como mucho una vez: de fantasma a quintaesencia si p < 1 y de quintaesencia a fantasma si p > 1.
    Con p > 1 y K muy por encima de r al empezar, la condensación se desboca y agota la ECV antes de hoy. Mutante: una K
    saturante (con una época preferida, donde ε cruza 1) se invierte dos veces y cruza en los dos sentidos."""
    seen, depleted = set(), 0
    for p in (0.5, 1.5):
        for kappa in (0.1, 1.0, 10.0):
            for g in (0.03, 0.3):
                h = Q.history(g, Q.K_power(kappa, p))
                if not h["success"]:                  # solo con p > 1: la condensación se desboca y agota la ECV
                    d = h["diagnosis"]
                    assert p > 1 and not d["reaches_today"] and d["yE_over_initial"] < 1e-6 and d["z_stop"] > 1.0
                    depleted += 1
                    continue
                flux = [c["label"] for c in h["q_changes"]]
                cross = [c["label"] for c in h["Delta_changes"]]
                assert len(flux) <= 1 and len(cross) <= 1
                if p < 1:
                    assert set(flux) <= {"evaporación → condensación"} and set(cross) <= {"fantasma → quintaesencia"}
                else:
                    assert set(flux) <= {"condensación → evaporación"} and set(cross) <= {"quintaesencia → fantasma"}
                seen.update(cross)
    assert seen == {"fantasma → quintaesencia", "quintaesencia → fantasma"} and depleted >= 2
    sat = Q.history(1.0, Q.K_saturating(5.0, 3.0, 2.0))
    assert [c["label"] for c in sat["q_changes"]] == ["evaporación → condensación", "condensación → evaporación"]
    assert [c["label"] for c in sat["Delta_changes"]] == ["fantasma → quintaesencia", "quintaesencia → fantasma"]


def test_act_order_with_a_stable_equilibrium_needs_non_converting_matter_mutant_margin_without_mcv_term():
    """T16: condensación → equilibrio → evaporación con un equilibrio estable en el cero exige ε > 1 y margen > 0, y eso
    implica ε_b > (ε − 1)(1 + K) > 0. Si K depende solo de la MCV (ε_b = 0), no hay ningún caso. Con ε_b > 0, sí. El
    orden inverso (ε < 1, elasticidades ≥ 0) es siempre estable. En la historia de K saturante en la materia total, el
    cero de condensación → evaporación es inestable. Mutante: un margen que olvida ε_r encontraría casos con ε_b = 0."""
    def mutant_margin(K, eb, er):                       # olvida el término de la propia MCV, ε_r
        return 1.0 - eb * K / (1.0 + K)

    rng = random.Random(18)
    for _ in range(4000):
        K, eb, er = 10 ** rng.uniform(-2, 2), rng.uniform(0, 3), rng.uniform(0, 3)
        eps, margin = eb + er, Q.stability_margin(K, eb, er)
        if eps > 1 and margin > 0:
            assert eb > (eps - 1) * (1 + K) > 0
        if eps < 1:
            assert margin > 0
    grid = [(K, er) for er in np.linspace(1.001, 3.0, 50) for K in np.logspace(-2, 2, 50)]
    assert all(Q.stability_margin(K, 0.0, er) < 0 for K, er in grid)            # ε_b = 0: ningún caso
    assert Q.stability_margin(0.5, 1.5, 0.0) > 0                                 # ε_b > 0: ε = 1.5 y estable
    assert any(mutant_margin(K, 0.0, er) > 0 for K, er in grid)                  # el mutante sí los encontraría
    sat = Q.history(1.0, Q.K_saturating(5.0, 3.0, 2.0))
    to_evap = [c for c in sat["q_changes"] if c["to"] < 0]
    assert to_evap and all(c["stability_margin"] < 0 for c in to_evap)
