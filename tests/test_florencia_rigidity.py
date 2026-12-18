"""E8-A de H-BRIDGE-001H (acta del autor del 18-dic, §5): origen de la rigidez B, K_S = ⟨γ_S⟩/ρ² = cos 2θ, y su unicidad
bajo las simetrías del Plano Dual. Investigación candidata, no canon. Cada control declara el mutante que lo hace fallar."""

import math

import numpy as np
import pytest

from core import florencia_rigidity as F

TH = np.linspace(0.0, 2.0 * math.pi, 181)
QUADRANT = np.linspace(1e-6, math.pi / 2 - 1e-6, 20001)


def test_up_to_degree_4_the_only_admissible_rigidity_is_B_mutant_without_dual_oddness():
    """Con Z2 × Z2 y la imparidad bajo la reflexión dual, el espacio admisible de grado 2 y el de grado 4 son una recta,
    y en la circunferencia es cos 2θ: B, salvo la normalización. Mutante: sin la imparidad, el grado 2 admite también la
    constante (K = 1, sin cruce)."""
    for g in (2, 4):
        base = F.admissible_space(g)
        assert base.shape[1] == 1
        v = F.on_circle(base[:, 0], g, TH)
        assert np.allclose(v / v[0], F.form_B(TH), atol=1e-12)
    assert F.circle_function_dim(4) == 1
    loose = F.admissible_space(2, ("Z2_M", "Z2_E"))
    assert loose.shape[1] == 2
    const = loose @ np.linalg.lstsq(np.array([F.on_circle(loose[:, k], 2, TH) for k in range(2)]).T, np.ones_like(TH),
                                    rcond=None)[0]
    assert np.allclose(F.on_circle(const, 2, TH), 1.0, atol=1e-12)


def test_from_degree_6_uniqueness_fails_and_the_crossing_slope_tells_the_members_apart_mutant_beta_below_minus_one():
    """Con grado 6 aparece una segunda función, cos 2θ·sin² 2θ, y con grado 10 una tercera: dimensiones 1, 1, 2, 2, 3 para
    los grados 2 a 10. La familia K_β = cos 2θ·(1 + β sin² 2θ) es admisible, cambia de tipo una sola vez en el cuadrante si
    β ≥ −1 y tiene pendiente −2(1 + β) en el cruce. Mutante: β = −1.5 da tres cambios de tipo."""
    assert [F.circle_function_dim(g) for g in (2, 4, 6, 8, 10)] == [1, 1, 2, 2, 3]
    base6 = F.admissible_space(6)
    fam = F.family_beta(TH, 0.7)
    M = np.array([F.on_circle(base6[:, k], 6, TH) for k in range(base6.shape[1])]).T
    coef = np.linalg.lstsq(M, fam, rcond=None)[0]
    assert np.allclose(M @ coef, fam, atol=1e-12)
    for beta in (-1.0, -0.5, 0.0, 2.0):
        assert F.sign_changes(F.family_beta(QUADRANT, beta)) == 1
        assert F.crossing_slope(lambda t: F.family_beta(t, beta)) == pytest.approx(-2.0 * (1.0 + beta), abs=1e-6)
    assert F.sign_changes(F.family_beta(QUADRANT, -1.5)) == 3


def test_field_sign_symmetries_matter_from_degree_4_and_degree_1_gives_the_tilt_form_mutant_dropping_Z2():
    """La imparidad sola ya fija B en grado 2, pero no en grado 4, donde sin Z2 × Z2 entra cos 2θ·sin 2θ. En grado 1, la
    única forma impar es la inclinación, cos θ − sin θ, y Z2 × Z2 la excluye. Mutante del control: quitar Z2 × Z2."""
    assert F.admissible_space(2, ("R_odd",)).shape[1] == 1
    assert F.admissible_space(4, ("R_odd",)).shape[1] == 2 and F.admissible_space(4).shape[1] == 1
    tilt = F.admissible_space(1, ("R_odd",))
    assert tilt.shape[1] == 1 and F.admissible_space(1).shape[1] == 0
    v = F.on_circle(tilt[:, 0], 1, TH)
    assert np.allclose(v / v[0], np.cos(TH) - np.sin(TH), atol=1e-12)


def test_basal_curvature_does_not_depend_on_theta_mutant_angular_term():
    """El hessiano del Potencial Basal (ec. 3.1) tiene los mismos autovalores en cualquier θ a ρ fijo: la parte radial es
    O(2)-simétrica y la inclinación es lineal. El Basal no da una rigidez que dependa de θ. Mutante: con el término
    angular ½μ²χ² los autovalores sí dependen de θ, así que el control lo detectaría."""
    rho, d0 = 0.3, 0.01
    eig = [np.linalg.eigvalsh(F.basal_hessian(rho * math.cos(t), rho * math.sin(t), d0)) for t in (0.1, 0.5, math.pi / 4, 1.2)]
    assert all(np.allclose(e, eig[0], rtol=1e-6, atol=1e-10) for e in eig)

    def chi2(x, y):
        return 0.5 * 0.05 * ((x - y) / math.sqrt(2.0)) ** 2
    mut = [np.linalg.eigvalsh(F.basal_hessian(rho * math.cos(t), rho * math.sin(t), d0, extra=chi2)) for t in (0.1, 1.2)]
    assert not np.allclose(mut[0], mut[1], rtol=1e-3)


def test_tilt_projection_shares_the_zero_but_not_the_shape_of_B():
    """La proyección radial de la inclinación del Basal, (cos θ − sin θ)/√2, cambia de signo en el mismo θ = π/4 y es
    impar bajo la reflexión dual, pero no es par bajo φ_E → −φ_E y, normalizada en θ = 0, tiene pendiente −√2 en el
    cruce (B, −2). Mutante del control: B sí es par bajo φ_E → −φ_E."""
    t = F.tilt_radial_projection
    assert F.sign_changes(t(QUADRANT)) == 1 and abs(float(t(math.pi / 4))) < 1e-15
    assert np.allclose(t(math.pi / 2 - TH), -t(TH), atol=1e-12)
    assert not np.allclose(t(-TH), t(TH), atol=1e-6)
    assert np.allclose(F.form_B(-TH), F.form_B(TH), atol=1e-12)
    assert F.crossing_slope(lambda x: math.sqrt(2.0) * t(x)) == pytest.approx(-math.sqrt(2.0), abs=1e-6)
    assert F.crossing_slope(F.form_B) == pytest.approx(-2.0, abs=1e-6)


def test_camino_flow_does_not_single_out_the_crossing_mutant_tilt_off():
    """La velocidad angular del flujo del Camino que da la inclinación no se anula en el cuadrante físico (empuja hacia
    θ menores, hacia Mp); no señala θ = π/4. Mutante: sin inclinación (δ₀ → 0) se anula en todas partes."""
    w = F.camino_angular_velocity(QUADRANT, 0.3, 0.01)
    assert np.all(w < 0.0) and float(np.min(np.abs(w))) > 0.0
    assert np.allclose(F.camino_angular_velocity(QUADRANT, 0.3, 1e-12), 0.0, atol=1e-30)
