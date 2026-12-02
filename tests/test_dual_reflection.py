"""Tests de teorema de PR-1 (Plan de pruebas del 29-nov, con los añadidos del 30-nov y del 2-dic): lema de no-cruce
estático, lema de no estacionariedad dual y los dos teoremas de orientación. Sin letra (E8).

Los oráculos que se reproducen exactamente son los que dependen solo del canon: los ángulos del acoplo mixto −gδ0²φ_Mφ_E
(revisión de H-ORIG-INT-002) y la tabla del Basal cuántico en C4 (revisión de H-ORIG-NEC-001). Las cifras de los
generadores aleatorios del plan (θ máximo 44,07°; mínimo de ⟨X⟩ 6,874e-3) dependen de cómo se construyeron, que no está
en los documentos: aquí los generadores son propios, con las mismas semillas, y se comprueba el teorema, no la cifra.
"""

import math

import numpy as np
import pytest

from core import dual_reflection as D
from core.angular_term import potential as angular_potential
from core.basal import V0
from core.path_flow import EPS, circulation

DELTAS = (0.003, 0.01, 0.0554)


def _random_involution(rng, n):
    perm = np.arange(n)
    k = int(rng.integers(1, n // 2 + 1))
    idx = rng.permutation(n)[:2 * k]
    for a, b in zip(idx[:k], idx[k:]):
        perm[a], perm[b] = b, a
    return perm


def _sym(rng, n):
    A = rng.normal(size=(n, n))
    return 0.5 * (A + A.T)


def random_potential(rng, flip: bool = False):
    """Basal radial + términos simétricos de cualquier signo + términos cuya parte impar es ≥ 0 del lado de Ep."""
    m, b, c = rng.uniform(0.1, 1.0), rng.uniform(1.0, 4.0), rng.uniform(0.5, 1.5)
    s1, s2, s3, s4 = rng.uniform(-0.5, 0.5, 4)
    e1, e2, e3, e4, g = rng.uniform(0.0, 0.5, 5)
    e1 += 0.01
    sgn = -1.0 if flip else 1.0

    def V(x, y):
        r2, chi = x * x + y * y, (x - y) / math.sqrt(2.0)
        even = 0.5 * m * r2 - 0.25 * b * r2 * r2 + c * r2 ** 3 / 6 + s1 * chi * chi + s2 * x * x * y * y + s3 * chi ** 4 + s4 * chi * chi * r2
        odd_ge0 = -e1 * chi - e2 * chi * r2 - e3 * chi ** 3 - e4 * (x * x - y * y) - g * x * x * y
        return even + sgn * odd_ge0
    return V


def canon(delta0, extra=None):
    def V(x, y):
        r, chi = np.sqrt(x * x + y * y), (x - y) / math.sqrt(2.0)
        out = V0(r, chi, delta0)
        return out + (extra(x, y) if extra else 0.0)
    return V


# ------------------------------------------------------------------ la reflexión
def test_reflection_is_an_involution_and_splits_any_potential():
    x, y = np.array([0.3, 1.2, 0.0]), np.array([0.7, 0.1, 2.0])
    xx, yy = D.reflect(*D.reflect(x, y))
    assert np.array_equal(xx, x) and np.array_equal(yy, y)
    V = canon(0.01)
    even, odd = D.split_even_odd(V)
    assert np.allclose(even(x, y) + odd(x, y), V(x, y), rtol=0, atol=1e-18)
    assert np.allclose(even(y, x), even(x, y), atol=1e-18) and np.allclose(odd(y, x), -odd(x, y), atol=1e-18)
    # la parte impar del canon es la inclinación, −ηχ
    assert np.allclose(odd(x, y), -0.01 ** 3 * (x - y) / math.sqrt(2.0), rtol=1e-8, atol=0.0)


# ------------------------------------------------------------------ lema de no-cruce estático
@pytest.fixture(scope="module")
def random_lemma_run():
    rng = np.random.default_rng(20261129)
    thetas, viol, oddmin, pmp = [], [], [], []
    for k in range(400):
        V = random_potential(rng)
        x, y = D.e_side_points(20, 2.5, rng)
        oddmin.append(D.odd_sign_on_E_side(V, x, y))
        viol.append(D.lemma_violation(V, x, y))
        thetas.append(D.global_min_angle(V, 2.5, n_rho=50, n_theta=91, polish=False)["theta_deg"])
        if k < 40:
            pmp.append(min(D.gibbs_mp_probability(V, T, 2.5, n=161) for T in (0.01, 0.1, 1.0)))
    return {"theta": np.array(thetas), "viol": np.array(viol), "odd": np.array(oddmin), "pmp": np.array(pmp)}


def test_no_crossing_lemma_on_400_random_potentials(random_lemma_run):
    r = random_lemma_run
    assert np.all(r["odd"] >= 0.0)                                    # la hipótesis, por construcción
    assert np.all(r["viol"] <= 0.0) and r["viol"].size == 400           # V(Rp) ≤ V(p) en 8000 puntos del lado de Ep
    assert np.sum(r["theta"] > 45.0) == 0                               # ningún mínimo global del lado de Ep
    assert r["theta"].max() == pytest.approx(39.18, abs=0.05)           # con este generador (el del plan dio 44,07°)
    assert np.all(r["pmp"] >= 0.5)                                       # Gibbs: P(Mp) ≥ 1/2 a Θ = 0.01, 0.1 y 1


def test_flipping_the_odd_part_moves_the_minimum_to_the_Ep_side():
    rng = np.random.default_rng(20261129)
    angles = [D.global_min_angle(random_potential(rng, flip=True), 2.5, n_rho=50, n_theta=91, polish=False)["theta_deg"]
              for _ in range(40)]
    assert all(a > 45.0 for a in angles)
    for d in DELTAS:                                                      # el canon: el mínimo salta de 0° a 90°
        assert D.global_min_angle(canon(d), 3.0 * math.sqrt(d))["theta_deg"] == pytest.approx(0.0, abs=1e-6)
        flipped = lambda x, y, d=d: canon(d)(y, x)                         # noqa: E731
        assert D.global_min_angle(flipped, 3.0 * math.sqrt(d))["theta_deg"] == pytest.approx(90.0, abs=1e-6)


def test_symmetric_potential_has_exactly_half_on_each_side():
    V = lambda x, y: 0.5 * (x * x + y * y) - 0.75 * (x * x + y * y) ** 2 + (x * x + y * y) ** 3 / 6   # noqa: E731
    assert D.gibbs_mp_probability(V, 0.05, 2.0) == pytest.approx(0.5, abs=1e-15)


def test_monomial_peak_angles():
    assert D.monomial_peak_angle(2, 1) == pytest.approx(35.264, abs=1e-3)
    assert D.monomial_peak_angle(1, 1) == pytest.approx(45.0, abs=1e-12)
    assert D.monomial_peak_angle(1, 2) == pytest.approx(54.736, abs=1e-3)
    # el pico supera la diagonal solo si b > a: si el término favorece a Ep
    assert all((D.monomial_peak_angle(a, b) > 45.0) == (b > a) for a in (1, 2, 3) for b in (1, 2, 3) if a != b)


def test_the_families_of_the_programme_meet_the_hypothesis():
    rng = np.random.default_rng(5)
    x, y = D.e_side_points(400, 2.0, rng)
    for d in DELTAS:
        # ½μ²χ² del término angular del reloj (core.angular_term): par; con la inclinación, mínimo en θ ≤ 45°
        for A in (0.5, 1.0, 2.0):
            Va = np.vectorize(lambda p, q, d=d, A=A: angular_potential(np.array([p, q]), d, A))
            sx, sy = math.sqrt(d) * x, math.sqrt(d) * y
            assert D.odd_sign_on_E_side(Va, sx, sy) >= 0.0 and D.lemma_violation(Va, sx, sy) <= 0.0
            assert D.global_min_angle(Va, 3.0 * math.sqrt(d), n_rho=40, n_theta=46)["theta_deg"] <= 45.0
        # potencias pares de χ (χ⁴, χ⁶) y el acoplo −g·φ_M²·φ_E: parte impar ≥ 0 del lado de Ep
        for extra in (lambda p, q: 5.0 * ((p - q) / math.sqrt(2.0)) ** 4, lambda p, q: 5.0 * ((p - q) / math.sqrt(2.0)) ** 6,
                      lambda p, q, d=d: -1.0 * d ** 1.5 * p * p * q):
            V = canon(d, extra)
            sx, sy = math.sqrt(d) * x, math.sqrt(d) * y
            assert D.odd_sign_on_E_side(V, sx, sy) >= -1e-30 and D.lemma_violation(V, sx, sy) <= 1e-30
            assert D.global_min_angle(V, 3.0 * math.sqrt(d))["theta_deg"] <= 45.0
    # el armónico ρ⁶·cos 6θ es impar y cambia de signo del lado de Ep: el lema NO lo cubre
    h6 = lambda p, q: np.hypot(p, q) ** 6 * np.cos(6.0 * np.arctan2(q, p))     # noqa: E731
    _, odd = D.split_even_odd(h6)
    vals = odd(x, y)
    assert np.allclose(h6(y, x), -h6(x, y), atol=1e-12) and vals.min() < 0.0 < vals.max()


def test_mixed_coupling_of_h_orig_int_002_is_even_and_reproduces_its_angles():
    rng = np.random.default_rng(1)
    p, q = rng.uniform(0, 1, 50), rng.uniform(0, 1, 50)
    term, split = D.mixed_coupling_split(1.5, 0.01, p, q)
    assert np.allclose(term, split, rtol=0, atol=1e-18)
    oracle = {1.5: (44.411, 43.925, 42.470), 100.0: (44.995, 44.992, 44.980)}
    for g in (0.5, 1.5, 3.0, 10.0, 100.0):
        for d, want in zip(DELTAS, oracle.get(g, (None,) * 3)):
            V = canon(d, lambda a, b, g=g, d=d: -g * d * d * a * b)
            th = D.global_min_angle(V, 3.0 * math.sqrt(d))["theta_deg"]
            assert th < 45.0
            if want is not None:
                assert th == pytest.approx(want, abs=1.5e-3)


def test_the_circulation_with_c_equal_v_keeps_the_fixed_points_and_the_descent():
    rng = np.random.default_rng(3)
    for J in (0.1, 1.0, 10.0):
        M = -np.eye(2) - J * EPS                                          # v = −∇V + J∇C con C = V
        assert abs(np.linalg.det(M) - (1.0 + J * J)) < 1e-12              # invertible: mismos puntos fijos que ∇V = 0
        for _ in range(20):
            grad = rng.normal(size=2)
            v = -grad + circulation(np.zeros(2), grad, J, "V")
            assert np.dot(grad, v) == pytest.approx(-np.dot(grad, grad), rel=1e-12)


# ------------------------------------------------------------------ lema de no estacionariedad dual
def test_nonstationarity_split_on_300_random_generators():
    rng = np.random.default_rng(20261130)
    for _ in range(300):
        n = int(rng.integers(6, 41))
        R, H = _random_involution(rng, n), _sym(rng, n)
        s = rng.normal(size=n)
        s = s + s[R]
        out = D.nonstationarity_split(H, R, s)
        assert out["symmetry_defect"] < 1e-14
        assert out["identity_error"] <= 1e-12 * max(1.0, out["dE2"])
        assert math.sqrt(out["minus_norm_sq"]) == pytest.approx(out["commutator_half"], rel=1e-12, abs=1e-14)


def test_nonstationarity_counterexample_and_mutant():
    # H₋ ≠ 0 que aniquila al estado simétrico: con s propio de H₊, el estado es estacionario (ΔE = 0)
    R = np.array([1, 0, 2])                                               # intercambia 0 ↔ 1 y fija 2
    Hp = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    Hm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, -1.0, 0.0]])  # impar: R·Hm·R = −Hm
    P = np.eye(3)[R]
    assert np.allclose(P @ Hm @ P, -Hm) and np.allclose(P @ Hp @ P, Hp)
    s = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
    out = D.nonstationarity_split(Hp + Hm, R, s)
    assert np.linalg.norm(Hm) > 0 and np.allclose(Hm @ s, 0.0) and out["dE2"] == pytest.approx(0.0, abs=1e-15)
    # mutante: un estado no simétrico rompe la identidad (aparecen términos cruzados)
    rng = np.random.default_rng(9)
    R, H = _random_involution(rng, 12), _sym(rng, 12)
    bad = D.nonstationarity_split(H, R, rng.normal(size=12))
    assert bad["symmetry_defect"] > 0.1 and bad["identity_error"] > 1e-3


@pytest.fixture(scope="module")
def c4_runs():
    out = {}
    for n in (90, 130):
        mesh = D.c4_quantum_basal(n)
        _, s = D.c4_ground_state(mesh)
        out[n] = {d: D.c4_nonstationarity(mesh, s, d) for d in (0.001, 0.003, 0.01, 0.03, 0.0554)}
    return out


def test_quantum_basal_in_c4_reproduces_the_30nov_table(c4_runs):
    """Revisión de H-ORIG-NEC-001: ħ²/K = 1, paredes reflectantes, s = fundamental del Basal perfecto ρ⁶/6."""
    table = {0.001: (1.143e-3, 3.57e-10), 0.003: (3.426e-3, 9.65e-9), 0.01: (1.140e-2, 3.57e-7),
             0.03: (3.403e-2, 9.65e-6), 0.0554: (6.244e-2, 6.08e-5)}
    fine = c4_runs[130]
    for d, (neutral, oriented) in table.items():
        assert fine[d]["dE_neutral"] == pytest.approx(neutral, rel=6e-4)
        assert fine[d]["oriented_norm"] == pytest.approx(oriented, rel=2e-3)
        assert fine[d]["oriented_norm"] == pytest.approx(d ** 3 * math.sqrt(fine[d]["chi2"]), rel=1e-12)
    assert fine[0.01]["chi2"] == pytest.approx(0.1278, abs=5e-5)
    assert abs(c4_runs[90][0.01]["chi2"] / fine[0.01]["chi2"] - 1.0) < 3e-4          # dos mallas a 3e-4
    ds = np.array(sorted(table))
    slope_n = np.polyfit(np.log(ds), np.log([fine[d]["dE_neutral"] for d in ds]), 1)[0]
    slope_o = np.polyfit(np.log(ds), np.log([fine[d]["oriented_norm"] for d in ds]), 1)[0]
    assert slope_n == pytest.approx(0.997, abs=1e-3) and slope_o == pytest.approx(3.000, abs=1e-9)


# ------------------------------------------------------------------ teoremas de orientación
def _odd_pair(rng, n):
    R = _random_involution(rng, n)
    P = np.eye(n)[R]
    A, B = _sym(rng, n), _sym(rng, n)
    return 0.5 * (A + P @ A @ P), 0.5 * (B - P @ B @ P)


def test_equilibrium_orientation_theorem_on_300_random_generators():
    rng = np.random.default_rng(20261202)
    vals, muts = [], []
    for _ in range(300):
        Hp, X = _odd_pair(rng, int(rng.integers(4, 17)))
        alpha, Theta = rng.uniform(0.01, 2.0), 10.0 ** rng.uniform(-2.0, 1.0)
        vals.append(D.gibbs_orientation(Hp, X, alpha, Theta))
        muts.append(D.gibbs_orientation(Hp + 2.0 * alpha * X, X, alpha, Theta))   # mutante: impar escondido en la parte «par»
    assert min(vals) >= 0.0 and max(muts) < 0.0
    # η = 0: ⟨X⟩ = 0 exacto por paridad
    Hp, X = _odd_pair(np.random.default_rng(1), 8)
    assert D.gibbs_orientation(Hp, X, 0.0, 0.3) == pytest.approx(0.0, abs=1e-12)


def test_equilibrium_orientation_on_the_c4_basal_mesh():
    mesh = D.c4_quantum_basal(26)
    Hp0 = mesh["H_perfect"].toarray()
    chi = np.diag(mesh["chi"])
    for d in DELTAS:
        imp = D.c4_imperfection(mesh, d)
        Hp = Hp0 + np.diag(imp["neutral"])
        for Theta in (1e-3, 0.1, 10.0):
            up = D.gibbs_orientation(Hp, chi, d ** 3, Theta)
            down = D.gibbs_orientation(Hp, chi, -(d ** 3), Theta)
            assert up > 0.0 and down == pytest.approx(-up, rel=1e-6)


def test_orientation_from_the_ground_state_at_first_order():
    rng = np.random.default_rng(7)
    sigma = np.linspace(0.0, 20.0, 41)
    negative_from_excited = 0
    for _ in range(20):
        Hp, X = _odd_pair(rng, 10)
        w, v = np.linalg.eigh(Hp)
        a = 1e-5
        num = 0.5 * (D.evolved_expectation(Hp - a * X, X, v[:, 0], sigma) - D.evolved_expectation(Hp + a * X, X, v[:, 0], sigma))
        form = D.linear_response_from_ground(Hp, X, sigma, alpha=a)
        assert np.all(form >= -1e-18) and np.max(np.abs(num - form)) <= 1e-6 * np.max(np.abs(form))
        excited = D.linear_response_from_ground(Hp, X, sigma, alpha=a, state=1)
        negative_from_excited += int(np.any(excited < 0.0))
    assert negative_from_excited > 0                                     # desde un excitado el signo no está garantizado
