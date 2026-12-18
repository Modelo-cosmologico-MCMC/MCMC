"""Opción C de la línea ECV–MCV (acta del 17-dic, §3): el cruce de w = −1 lo decide el signo de la conversión acumulada,
no el del flujo instantáneo, y el sentido de cada cambio de signo del flujo lo fija d ln K/du frente a la dilución de la
materia. Sin datos. Cada control declara el mutante que lo hace fallar."""

import math

import numpy as np

from cosmology import ecv_mcv_direction as D

U_INI = math.log(7.0)                      # z_ini = 6


def synthetic(qfun, n=20001, yE_ini=0.69, M_ini=0.26, transfer=1.0):
    """Historia sin realimentación con q(u) dado: y_E y M salen por cuadratura desde u_ini. transfer < 1 es el mutante
    que no conserva la energía (la MCV recibe solo esa fracción de lo que pierde la ECV)."""
    u = np.linspace(0.0, U_INI, n)
    q = qfun(u)
    seg = 0.5 * (q[1:] + q[:-1]) * np.diff(u)
    yE = yE_ini * np.exp(-np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]))
    Delta = D.accumulated(u, q, yE)
    return u, q, yE, M_ini + transfer * Delta, Delta


def switch(z_s, q_early, q_late, width=0.02):
    """q = q_early antes de z_s y q_late después, con un paso suave."""
    u_s = math.log1p(z_s)
    return lambda u: q_early + (q_late - q_early) * 0.5 * (1.0 + np.tanh((u_s - u) / width))


def crossing_by_accumulated(z, q, Delta, tol=0.0):
    return D.sign_changes(z, Delta, tol)


def crossing_by_flux(z, q, Delta, tol=0.0):
    """Mutante: suponer que w cruza −1 donde el flujo cambia de signo."""
    return D.sign_changes(z, q)


def test_identity_matches_the_continuity_equation_mutant_flipped_sign():
    """1 + w_ef = Δ·e^{3u}/ρ_DE,ef coincide con (dρ_DE,ef/du)/(3ρ_DE,ef) calculada a partir de ρ_DE,ef. Mutante: Δ con el
    signo cambiado (la conversión contada al revés) no la cumple."""
    u, q, yE, M, Delta = synthetic(switch(2.0, -0.5, 0.5))
    rho = yE + Delta * np.exp(3.0 * u)
    numeric = np.gradient(rho, u) / (3.0 * rho)
    err = np.max(np.abs(D.one_plus_w(u, yE, Delta) - numeric)[1:-1])
    assert err < 1e-5
    rho_m = yE - Delta * np.exp(3.0 * u)
    err_m = np.max(np.abs(D.one_plus_w(u, yE, -Delta) - np.gradient(rho_m, u) / (3.0 * rho_m))[1:-1])
    assert err_m > 1e3 * err


def test_T1_T2_sign_definite_flux_mutant_reference_today():
    """T1: condensación pura da Δ ≥ 0 y w_ef ≥ −1; T2: evaporación pura da w_ef ≤ −1. Mutante: tomar la materia de hoy
    como referencia (Δ = M − M_hoy) hace que la condensación pura parezca fantasma."""
    for qc, sign in ((0.3, 1.0), (-0.3, -1.0)):
        u, q, yE, M, Delta = synthetic(lambda x, c=qc: np.full_like(x, c))
        opw = D.one_plus_w(u, yE, Delta)
        assert np.all(sign * Delta >= 0) and np.all(sign * opw >= -1e-15)
    u, q, yE, M, Delta = synthetic(lambda x: np.full_like(x, 0.3))
    mutant = D.one_plus_w(u, yE, M - M[0])
    assert np.min(mutant) < -1e-3                                      # T1 fallaría


def test_T3_T4_T6_the_crossing_is_set_by_the_accumulated_conversion_mutant_flux_criterion():
    """T3: w cruza −1 donde Δ cambia de signo. T4: antes, el flujo ha cambiado de signo. T6: la evaporación acumulada es
    máxima en el cero del flujo y la condensación posterior la supera. Mutante: el criterio del flujo pone el cruce en
    z = 2, lejos del verdadero."""
    u, q, yE, M, Delta = synthetic(switch(2.0, -0.5, 0.5))
    z = np.expm1(u)
    zq, zD, zw = D.sign_changes(z, q), D.sign_changes(z, Delta), D.sign_changes(z, D.one_plus_w(u, yE, Delta))
    assert len(zq) == len(zD) == len(zw) == 1
    assert abs(zw[0] - zD[0]) < 1e-3                                   # T3
    assert zq[0] > zD[0] + 0.3                                         # T4: el flujo cambió antes (z mayor)
    assert abs(z[np.argmin(Delta)] - zq[0]) < 0.01 and Delta[0] > 0   # T6
    mutant = crossing_by_flux(z, q, Delta)
    assert abs(mutant[0] - zw[0]) > 0.3


def test_T5_flux_changes_without_crossing_mutant_flux_criterion():
    """T5: el flujo cambia de signo y w no cruza −1, en una historia sintética (condensación tardía débil) y en la
    plantilla de equilibrio detallado (γ = 0.03, K = 0.5). El criterio de la conversión acumulada acierta en todas las
    historias; el mutante (criterio del flujo) falla en estas dos."""
    u, q, yE, M, Delta = synthetic(switch(0.3, -0.5, 0.05))
    z = np.expm1(u)
    h = D.detailed_balance_history(0.03, 0.5, n=801)
    hist = [(z, q, Delta, D.one_plus_w(u, yE, Delta)), (h["z"], h["q"], h["Delta"], h["one_plus_w"])]
    u2, q2, yE2, M2, Delta2 = synthetic(switch(2.0, -0.5, 0.5))
    hist.append((np.expm1(u2), q2, Delta2, D.one_plus_w(u2, yE2, Delta2)))
    for zz, qq, DD, opw in hist:
        assert len(crossing_by_accumulated(zz, qq, DD, 1e-14)) == len(D.sign_changes(zz, opw))
    for zz, qq, DD, opw in hist[:2]:
        assert len(D.sign_changes(zz, qq)) == 1 and D.sign_changes(zz, opw) == []
        assert len(crossing_by_flux(zz, qq, DD)) != len(D.sign_changes(zz, opw))


def _constant_K_claims(h):
    """T7a: como mucho un cambio del flujo, de evaporación a condensación; como mucho un cruce, de fantasma a
    quintaesencia; densidades positivas."""
    return (h["admissible"] and len(h["q_changes"]) <= 1 and len(h["Delta_changes"]) <= 1
            and all(c["label"] == "evaporación → condensación" for c in h["q_changes"])
            and all(c["label"] == "fantasma → quintaesencia" for c in h["Delta_changes"]))


def test_T7a_constant_K_mutants_fast_falling_K_and_second_channel():
    """T7a sobre una rejilla (γ, K) que incluye casos con y sin cruce. Mutantes: (a) K ∝ (1 + z)⁶, que cae más deprisa
    que la dilución; (b) un canal de evaporación tardía que no es de equilibrio detallado. Los dos dan el paso de
    condensación a evaporación y el control los rechaza."""
    rows = [D.detailed_balance_history(g, K, n=801) for g in (0.03, 0.3, 3.0) for K in (0.2, 0.5, 2.0, 20.0)]
    assert all(_constant_K_claims(h) for h in rows)
    assert any(h["q_changes"] and not h["Delta_changes"] for h in rows)       # T5 dentro de la plantilla
    assert any(h["Delta_changes"] for h in rows)
    fast = D.detailed_balance_history(0.3, D.K_family("tiempo", 0.05, 6.0), n=801)
    assert not _constant_K_claims(fast) and fast["crossing_direction"] == "quintaesencia → fantasma"
    late = switch(0.5, 0.0, -2.0, width=0.05)
    second = D.detailed_balance_history(0.3, 2.0, q_extra=lambda x: float(late(x)), n=801)
    assert not _constant_K_claims(second)
    assert [c["label"] for c in second["q_changes"]] == ["evaporación → condensación", "condensación → evaporación"]


FAMILIES = [("tiempo", 0.5, 2.5), ("tiempo", 0.05, 6.0), ("H", 0.3, 3.0), ("R", 0.3, 1.0), ("R", 0.3, 3.0),
            ("rho_m", 0.3, 2.0)]


def test_T7_T8_direction_rule_and_dependency_table_mutants_no_dilution_and_no_trace():
    """T7: en cada cero del flujo, el sentido del cambio es el que predice d ln K/du frente a 3. T8: el d ln K/du numérico
    en el cero coincide con la tabla. Mutantes: (a) ignorar la dilución (umbral 0 en lugar de 3) predice mal el sentido
    con K ∝ R; (b) usar ρ en lugar de la traza ρ − 3P para R da otro d ln K/du en el cero tardío (z ≈ 0.85), donde la
    ECV pesa."""
    zeros = 0
    for fam, K0, p in FAMILIES:
        h = D.detailed_balance_history(0.3, D.K_family(fam, K0, p), n=801)
        assert h["admissible"] and h["q_changes"]
        for c in h["q_changes"]:
            zeros += 1
            assert c["predicted_to"] == c["to"]
            i = int(np.argmin(np.abs(h["z"] - c["z"])))
            table = D.dlnK_du_at_flux_zero(fam, p, h["yb"][i], h["yM"][i], h["yE"][i], h["yr"][i])
            assert abs(table - c["dlnK_du"]) < 0.02 * max(1.0, abs(table))
            if fam == "R" and p == 1.0:                 # cero tardío, donde la ECV pesa en la traza
                no_trace = 3.0 * p * (h["yb"][i] + h["yM"][i]) / (h["yb"][i] + h["yM"][i] + h["yE"][i])
                assert abs(no_trace - c["dlnK_du"]) > 0.1
                assert D.flux_zero_direction(c["dlnK_du"], dlnr_du=0.0) != c["to"]
    assert zeros == len(FAMILIES)
    # p ≤ 1 en R y p = 1 en ρ_m: el flujo nunca pasa de condensación a evaporación
    for fam in ("R", "rho_m"):
        h = D.detailed_balance_history(0.3, D.K_family(fam, 0.3, 1.0), n=801)
        assert all(c["label"] == "evaporación → condensación" for c in h["q_changes"])


def test_T9_fast_regime_tracks_the_fixed_point_below_K_mutant_fixed_point_at_K():
    """T9: con Γ_e ≫ H, después del transitorio r sigue el punto fijo r* < K y el flujo es condensación. Mutante: sin la
    dilución el punto fijo sería r = K, que se aleja más de un 10 % de la historia."""
    gamma, K = 100.0, 0.5
    h = D.detailed_balance_history(gamma, K, n=1201)
    E = np.sqrt(h["yb"] + h["yM"] + h["yE"] + h["yr"])
    rs = np.array([D.quasi_static_ratio(gamma, K, e) for e in E])
    late = h["z"] < 3.0
    assert np.all(rs < K) and np.all(h["q"][late] > 0)
    assert np.max(np.abs(h["r"][late] - rs[late]) / rs[late]) < 0.01
    assert np.max(np.abs(h["r"][late] - K) / K) > 0.10


def test_conservation_of_total_energy_mutant_half_transfer():
    """La conversión conserva la energía total: dρ_total/du = 3(ρ_b + ρ_M) + 4ρ_r, sin Q. Mutante: la MCV recibe solo la
    mitad de lo que pierde la ECV."""
    for g, K in ((0.3, 2.0), (3.0, 0.5)):
        h = D.detailed_balance_history(g, K, n=4001)
        assert D.conservation_residual(h["u"], h["yb"], h["yM"], h["yE"], h["yr"]) < 1e-5
    for transfer, ok in ((1.0, True), (0.5, False)):
        u, q, yE, M, Delta = synthetic(switch(2.0, -0.5, 0.5), transfer=transfer)
        res = D.conservation_residual(u, np.zeros_like(u), M * np.exp(3.0 * u), yE, np.zeros_like(u))
        assert (res < 1e-6) is ok


def test_halo_activated_evaporation_needs_rare_halos_mutant_missing_nu():
    """T8, halos: si la evaporación solo actúa en halos por encima de un umbral, K_ef ∝ 1/f_coll y el flujo medio pasa a
    evaporación solo si f_coll crece más deprisa que a³. La fórmula de Press–Schechter coincide con la derivada numérica;
    el umbral es ν ≈ 1.53 con f_D = 1. Con la función de masa del repositorio, el umbral de 10⁸ M☉ no basta hasta z = 6 y
    el de 10¹² M☉ basta a z = 4. Mutante: la fórmula sin el factor ν no coincide con la derivada."""
    from scipy.special import erfc
    for nu0 in (0.5, 1.5, 3.0):
        a = np.array([1.0 - 1e-5, 1.0 + 1e-5])
        f = erfc(nu0 / a / math.sqrt(2.0))
        numeric = float(np.diff(np.log(f))[0] / np.diff(np.log(a))[0])
        assert abs(float(D.collapsed_growth_rate_ps(nu0)) - numeric) < 1e-5 * numeric
        assert abs(float(D.collapsed_growth_rate_ps(nu0)) / nu0 - numeric) > 1e-3          # mutante sin ν
    assert abs(D.ps_threshold_nu(1.0) - 1.528) < 2e-3
    assert D.ps_threshold_nu(0.53) > D.ps_threshold_nu(1.0)
    assert all(D.halo_activation_rate(z, 1e8) < 3.0 for z in (0.0, 2.0, 6.0))
    assert D.halo_activation_rate(4.0, 1e12) > 3.0 > D.halo_activation_rate(1.0, 1e12)


def test_T10_slow_regime_boundaries_mutant_static_expansion():
    """T10: a primer orden en γ, Δ(u)/γ no depende de γ; el flujo cambia de signo antes de hoy si K > r_0 y w cruza −1
    si K > K_c. La frontera K_c separa casos con y sin cruce, los dos con el flujo cambiando de signo (región de T5).
    Mutante: K_c calculada sin la historia de expansión (E = 1) clasifica mal K = 1.03·K_c."""
    for K in (0.5, 2.0):
        h = D.detailed_balance_history(1e-3, K, n=4001)
        lin = D.perturbative_Delta(h["u"], 1e-3, K)
        assert abs(h["Delta"][0] - lin[0]) < 0.03 * abs(lin[0])
    b = D.perturbative_boundaries(6.0)
    assert 0.37 < b["r_0"] < 0.39 and b["r_0"] < b["K_c"]
    below = D.detailed_balance_history(1e-3, 0.97 * b["K_c"], n=4001)
    above = D.detailed_balance_history(1e-3, 1.03 * b["K_c"], n=4001)
    assert below["q_changes"] and above["q_changes"]
    assert not below["Delta_changes"] and above["Delta_changes"]
    assert above["crossing_direction"] == "fantasma → quintaesencia"
    u_ini = math.log(7.0)
    K_c_static = b["r_0"] * u_ini / ((1.0 - math.exp(-3.0 * u_ini)) / 3.0)
    assert K_c_static > 1.03 * b["K_c"]                                # el mutante diría «sin cruce»
    assert all(D.perturbative_boundaries(zi)["K_c"] > b["r_0"] for zi in (3.0, 20.0, 1100.0))


def test_T11_early_evaporation_creates_ECV_with_its_physical_density_mutant_comoving_accounting():
    """T11: la evaporación convierte la MCV en ECV con su densidad física, (1 + z)³ veces la comóvil, y la ECV creada
    crece como (1 + z_ini)^{3/2} en la era de materia. Con K = 0 y γ pequeño, la plantilla da la ECV creada que predice
    early_ecv_created. Mutante: contar la ECV creada con la densidad comóvil la subestima."""
    gamma = 1e-3
    h = D.detailed_balance_history(gamma, 0.0, n=4001)
    created = h["yE"][0] - h["yE"][-1]
    assert abs(created - D.early_ecv_created(gamma, 6.0)) < 0.02 * created
    u = h["u"]
    comoving = gamma * float(np.sum(0.5 * np.diff(u) * ((h["M"] / np.sqrt(h["yb"] + h["yM"] + h["yE"] + h["yr"]))[1:]
                                                       + (h["M"] / np.sqrt(h["yb"] + h["yM"] + h["yE"] + h["yr"]))[:-1])))
    assert comoving < 0.5 * created
    ratio = D.early_ecv_created(1.0, 100.0) / D.early_ecv_created(1.0, 20.0)
    assert abs(ratio / (101.0 / 21.0) ** 1.5 - 1.0) < 0.05
