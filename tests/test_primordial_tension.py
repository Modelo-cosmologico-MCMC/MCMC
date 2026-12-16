"""Tensión Primordial completa: serie en √δ₀ con coeficientes cerrados frente al paisaje exacto (PR-B, 16-dic-2026).

Cada control declara el mutante que lo hace fallar (regla del plan del 29-nov): un κ₂ con el signo cambiado, un
coeficiente olvidado o la ley 3.4 usada como T₀ completa.
"""

import numpy as np
import pytest

from core.basal import T0_analytic, chi_residue_c4
from core.primordial_tension import (
    SERIES_ORDER,
    T0_exact,
    T0_series,
    chi_residue_series,
    kappa_coefficients,
    tension_ledger,
)
from core.s_clock import delta0_metastability_max_analytic, kappa1_tilt

GRID = (0.003, 0.01, 0.0554)


def test_kappa1_matches_clock():
    """κ₁ de la serie es el de core.s_clock.kappa1_tilt (errata 2 de la v36). Mutante: κ₁ sin el √2."""
    k = kappa_coefficients()
    assert k["kappa1"] == pytest.approx(kappa1_tilt(), rel=1e-12)
    assert k["kappa1"] == pytest.approx(1.360678, abs=1e-6)
    assert abs(k["kappa1"] * np.sqrt(2.0) - kappa1_tilt()) > 0.5        # el mutante se distingue


def test_closed_form_values():
    """Valores con las formas por defecto (m̄ = 1, b̄ = 3, C0 = 1, ē = 1, θ = 0)."""
    k = kappa_coefficients()
    assert k["kappa2"] == pytest.approx(-0.271925, abs=1e-6)
    assert k["kappa3"] == pytest.approx(-0.002428, abs=1e-6)
    assert k["kappa4"] == pytest.approx(-0.222559, abs=1e-6)


@pytest.mark.parametrize("d", GRID)
def test_series_error_decreases_with_order(d):
    """Cada orden mejora frente al paisaje exacto en la rejilla del programa. Mutante: κ₂ con el signo cambiado."""
    ex = T0_exact(d)
    errs = [abs(T0_series(d, n) - ex) / ex for n in range(SERIES_ORDER + 1)]
    assert errs[0] > errs[1] > errs[2] >= errs[3] > errs[4]
    law = T0_analytic(d)
    k = kappa_coefficients()
    s = np.sqrt(d)
    mutant = law * (1 + k["kappa1"] * s - k["kappa2"] * d)
    assert abs(mutant - ex) / ex > 5 * errs[2]


def test_truncation_order():
    """El error de la serie truncada en δ₀² baja al menos como δ₀^{5/2} hacia δ₀ → 0⁺."""
    ds = np.array([1e-4, 1e-3, 1e-2])
    errs = np.array([abs(T0_series(d, 4) - T0_exact(d)) / T0_exact(d) for d in ds])
    slope = np.polyfit(np.log(ds), np.log(errs), 1)[0]
    assert slope > 2.4


def test_program_grid_values():
    """T₀ completa / c̄δ₀³ en la rejilla: las cifras del borrador de T-CONV-2 (1.073709 / 1.133323 / 1.304339)."""
    want = {0.003: 1.073709, 0.01: 1.133323, 0.0554: 1.304339}
    for d, r in want.items():
        assert T0_exact(d) / T0_analytic(d) == pytest.approx(r, abs=1e-6)
        assert abs(T0_series(d, 4) / T0_analytic(d) - r) < 2e-4


def test_law_is_not_the_full_tension():
    """La ley 3.4 no es la T₀ completa en el dominio operativo. Mutante: usar c̄δ₀³ como T₀ completa (falla por 7–30 %)."""
    for d in GRID:
        assert abs(T0_analytic(d) / T0_exact(d) - 1) > 0.06


def test_available_equals_full_and_barrier_positive():
    """La tensión disponible para el Camino (desde el punto de escape) es la completa; la barrera es positiva y pequeña."""
    for d in GRID:
        L = tension_ledger(d)
        assert L["disponible_para_el_camino"] == pytest.approx(L["completa"], rel=1e-10)
    frac = [tension_ledger(d)["barrera"] / tension_ledger(d)["completa"] for d in GRID]
    assert all(0 < f < 0.11 for f in frac) and frac[0] > frac[1] > frac[2]      # la inclinación erosiona la barrera


def test_residue_c4_series():
    """Residuo del falso vacío en C4: serie (ē/2m̄²)·δ₀·[1 + 1.5·δ₀ + 6.5·δ₀² + O(δ₀³)] con las formas por defecto.
    El orden 0 es core.basal.chi_residue_c4. Mutante: el de la Prop. 3.4 sin restringir (el doble)."""
    for d in GRID:
        L = tension_ledger(d)
        meas = L["chi_falso_vacio_medido"]
        assert chi_residue_series(d, 0) == pytest.approx(chi_residue_c4(d), rel=1e-12)
        errs = [abs(chi_residue_series(d, n) / meas - 1) for n in range(3)]
        assert errs[0] > errs[1] > errs[2]
        assert errs[2] < 70 * d ** 3                     # razón de convergencia ≈ δ₀/δ₀_max: coeficiente siguiente ≈ 63
        assert abs(meas / L["chi_residuo_prop_3_4"] - 0.5) < 0.1


def test_domain_edges():
    """Sin falso vacío por encima de δ₀_max = 0.10278 (espinodal); la serie sigue acotada (< 0.2 %) justo debajo."""
    dmax = delta0_metastability_max_analytic()
    assert dmax == pytest.approx(0.1027828, abs=1e-6)
    assert T0_exact(1.001 * dmax) is None
    ex = T0_exact(0.999 * dmax)
    assert abs(T0_series(0.999 * dmax, 4) - ex) / ex < 2e-3


def test_diagonal_has_no_tilt_correction():
    """Sobre la diagonal (θ = π/4) la inclinación no actúa en el rayo: todos los κ se anulan y T₀ es la ley 3.4."""
    k = kappa_coefficients(theta=np.pi / 4)
    for n in range(1, SERIES_ORDER + 1):
        assert abs(k[f"kappa{n}"]) < 1e-12
