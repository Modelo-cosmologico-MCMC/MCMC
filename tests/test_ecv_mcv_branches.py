"""ECV–MCV: ramas de equilibrio, derivada instantánea y jacobiano acoplado (cosmology/ecv_mcv_branches.py; acta de
continuación del autor del 19-dic, §7), con mutantes. Sin datos y sin R9."""

import math

import numpy as np
import pytest

from cosmology import ecv_mcv_branches as B
from cosmology import ecv_mcv_equilibrium as Q
from cosmology import ecv_mcv_regimes as R

P, KAPPA = 1.2, 0.01


@pytest.fixture(scope="module")
def flips():
    return {g: B.at_sign_changes(Q.history(g, Q.K_power(KAPPA, P, "x")), KAPPA, P) for g in (1.0, 10.0)}


def test_the_instantaneous_rate_is_the_derivative_of_the_flux_and_T13_only_at_equilibrium_mutant_T13_off_it():
    """(1/Γ_e)·∂Q/∂ρ_M = −1 − K + p·K·(1 + 1/x) con ρ_b y ρ_M + ρ_E fijos: coincide con la diferencia finita en estados al
    azar y, en una rama (K = r), con −(1 + K)·M de T13. Mutante: fuera del equilibrio, −(1 + K)·M no es la derivada."""
    rng = np.random.default_rng(7)
    K = Q.K_power(KAPPA, P, "x")
    for _ in range(20):
        yb, yM, yE = rng.uniform(0.05, 2.0), rng.uniform(0.05, 2.0), rng.uniform(0.2, 3.0)
        Kv, x = K(0.0, yb, yM, yE, 0.0), (yb + yM) / yE
        numeric = Q.exchange_derivative(K, yb, yM, yE) - (Kv - yM / yE)     # ∂Q/∂ρ_M = ρ_E·∂(K − r)/∂ρ_M − (K − r)
        assert float(B.instantaneous_rate(P, Kv, x)) == pytest.approx(numeric, abs=1e-6)
    for b in B.branches_fixed_xb(KAPPA, P, 0.5):
        x = 0.5 + b["r"]
        if b["r"] < 1e3:
            assert float(B.instantaneous_rate(P, b["r"], x)) == pytest.approx(-(1.0 + b["r"]) * b["M"], rel=1e-9)
    yb, yM, yE = 0.4, 1.5, 1.0                                               # r = 1.5, lejos de K
    Kv, x = K(0.0, yb, yM, yE, 0.0), (yb + yM) / yE
    M = float(R.margin_power_law(P, yb / (yb + yM), Kv))
    assert abs(-(1.0 + Kv) * M - float(B.instantaneous_rate(P, Kv, x))) > 0.1


def test_the_published_sign_changes_are_far_from_equilibrium_mutant_reading_them_as_transitions(flips):
    """En los ceros del margen de #100, el estado está lejos de r = K (r/K ≈ 67.8 y 59.1), la derivada instantánea es
    negativa (−0.9787 y −0.9689, los valores de la revisión) y la rama estable de ese instante tiene margen 0.99. Mutante:
    el margen de la trayectoria vale 0 ahí; leerlo como la estabilidad del equilibrio daría una transición que no hay."""
    (one,), (ten,) = flips[1.0], flips[10.0]
    for c, z, ratio, rate in ((one, 2.433, 67.8, -0.9787), (ten, 5.011, 59.1, -0.9689)):
        assert c["z"] == pytest.approx(z, abs=2e-3) and c["r_over_K"] == pytest.approx(ratio, abs=0.1)
        assert c["instantaneous_rate"] == pytest.approx(rate, abs=2e-4)
        assert c["stable_branch_margin"] > 0.98 and c["ln_r_over_stable_branch"] > 7.0
        assert abs(c["margin_trajectory"]) < 1e-3


def test_with_p_above_one_there_are_two_branches_the_lower_stable_mutant_p_below_one():
    """Con K = κ·x^p y p > 1, a x_b fijo, r* = κ·(x_b + r*)^p tiene dos raíces: la baja es estable (M > 0) y la alta,
    inestable (M < 0). Mutante: con p = 0.5 hay una sola raíz, estable."""
    two = B.branches_fixed_xb(KAPPA, P, 0.5)
    assert len(two) == 2 and two[0]["stable"] and not two[1]["stable"]
    for b in two:
        assert KAPPA * (0.5 + b["r"]) ** P == pytest.approx(b["r"], rel=1e-9)
    one = B.branches_fixed_xb(1.0, 0.5, 0.5)
    assert len(one) == 1 and one[0]["stable"]


def test_along_the_histories_the_stable_branch_persists_and_the_trajectory_stays_far_mutant_a_near_state():
    """En z ∈ [0, 6], con Γ_e = H0 y 10·H0, cada estado tiene una rama estable (la baja) y la alta es inestable: la
    estabilidad de las ramas no cambia. La trayectoria queda a r/r* ≥ e^4.2 de la rama estable y la derivada instantánea
    es negativa en todo el recorrido. Control: en el régimen rápido (Γ_e = 100·H0) la trayectoria sí sigue la rama
    estable, con más de la mitad de sus estados a |ln(r/r*)| ≤ 0.1, así que el diagnóstico distingue los dos casos."""
    for gamma, floor in ((1.0, 6.5), (10.0, 4.2)):
        d = B.diagnose_history(Q.history(gamma, Q.K_power(KAPPA, P, "x"), n=401), KAPPA, P)
        assert d["every_state_has_a_stable_branch"] and d["lowest_branch_stable_and_upper_unstable"]
        assert d["fraction_near_stable_branch"] == 0.0 and d["min_ln_r_over_stable_branch"] > floor
        assert d["max_instantaneous_rate"] < 0.0
    fast = B.diagnose_history(Q.history(100.0, Q.K_power(KAPPA, P, "x"), n=201), KAPPA, P)
    assert fast["fraction_near_stable_branch"] > 0.5 and fast["min_ln_r_over_stable_branch"] < B.NEAR_EQ


def test_the_coupled_jacobian_moves_only_along_the_exchange_and_relaxes_slowly_mutant_wrong_direction(flips):
    """El jacobiano de la evolución acoplada (t = −u) tiene rango uno: el intercambio solo mueve el estado a lo largo de la
    línea ρ_M + ρ_E = constante, en la dirección (1, −e^{−3u}) de (y_E, M). Su autovalor no nulo es la tasa de relajación
    a lo largo de esa línea, (Γ_e/H)·(1/Γ_e)·∂Q/∂ρ_M: −0.248 con Γ_e = H0 y −1.156 con 10·H0, por unidad de ln(1 + z).
    No es rápida frente a la expansión, así que la aproximación cuasiestática no vale ahí. Mutante: (1, +e^{−3u}) no es
    autovector."""
    for g, lam in ((1.0, -0.248), (10.0, -1.156)):
        (c,) = flips[g]
        ev = sorted(c["jacobian_eigenvalues"], key=lambda e: e.real)
        assert ev[0].real == pytest.approx(lam, abs=2e-3) and abs(ev[1]) < 1e-6 and abs(ev[0].imag) < 1e-12
    h = Q.history(1.0, Q.K_power(KAPPA, P, "x"))
    z, u = np.asarray(h["z"]), np.asarray(h["u"])
    i = int(np.argmin(abs(z - 2.433)))
    yb, yM, yE, yr = (float(h[k][i]) for k in ("yb", "yM", "yE", "yr"))
    J = B.coupled_jacobian(1.0, KAPPA, P, float(u[i]), yE, float(h["M"][i]))
    e = math.exp(-3.0 * float(u[i]))
    v = np.array([1.0, -e])
    lam = min(J["eigenvalues"].real)
    assert np.allclose(J["J"] @ v, lam * v, atol=1e-8) and np.linalg.matrix_rank(J["J"], tol=1e-9) == 1
    rate = (1.0 / math.sqrt(yb + yM + yE + yr)) * float(B.instantaneous_rate(P, h["K_path"][i], (yb + yM) / yE))
    assert lam == pytest.approx(rate, rel=1e-6)
    w = np.array([1.0, e])
    assert not np.allclose(J["J"] @ w, (w @ (J["J"] @ w) / (w @ w)) * w, atol=1e-3)


def test_instantaneous_regimes_keep_the_three_open_and_differ_from_100_mutant_the_100_reading():
    """Con K = x^0.5 y Γ_e = H0, #100 daba «intermedio» en toda la historia. Con la tasa instantánea es intermedio, luego
    lento y, para z < 0.12, la derivada del intercambio se hace positiva aunque el equilibrio (T13) sea estable: a lo largo
    de la línea de intercambio, las perturbaciones crecen. Mutante: el margen de #100 sigue positivo (0.54) en z = 0."""
    h = Q.history(1.0, Q.K_power(1.0, 0.5, "x"))
    labels = [s["regime"] for s in B.instantaneous_regimes(h, 1.0, 0.5)]
    assert labels == ["intermedio", "lento", "inestable"]
    assert [s["regime"] for s in R.along_history(h, 0.5)["regimes"]] == ["intermedio"]
    z = np.asarray(h["z"])
    i0 = int(np.argmin(z))
    x0 = (h["yb"][i0] + h["yM"][i0]) / h["yE"][i0]
    assert float(B.instantaneous_rate(0.5, h["K_path"][i0], x0)) > 0.1
    assert R.along_history(h, 0.5)["M"][i0] > 0.5
