"""REG-MDR-001, regresión obligatoria del manual del Consejo (§29 y §36), como test real.

Con tensión nula, las tres implementaciones de la métrica recuperan el fondo, no una métrica nula:
  - quantum/mdual_metric.g_tt(0) = −1;
  - el lapso del Ap. A.7, N = e^{Φ_ten}, vale 1 en Φ_ten = 0 (en código, su inversa core.s_clock.phi_ten_from_lapse;
    mcmc_ontology/S_map solo lo declara en su docstring);
  - core.s_clock.lapse_ley_de_cronos(r, r) = 1 (Def. 6.4, N = r/r̄).
Y se registra la discrepancia D1: a primer orden las normalizaciones difieren, N ≈ 1 + ζΦ/(2M_Pl) en la métrica dual
frente a N ≈ 1 + Φ en el Ap. A.7. Cada comprobación es un control de validation/controls.py con sus mutantes.
"""

import math

import numpy as np
import pytest

from core.s_clock import lapse_ley_de_cronos, phi_ten_from_lapse
from mcmc_ontology import S_map
from mcmc_ontology import constants as C
from quantum.mdual_metric import M_PL_GEV, g_tt
from validation.controls import (
    CONTROLS,
    resolve,
    run_check,
    text_corpus,
    unqualified_null_metric,
)


def _control(cid):
    return next(c for c in CONTROLS if c.control_id == cid)


def test_null_tension_recovers_the_background_in_the_three_implementations():
    assert g_tt(0.0) == -1.0 and g_tt(np.zeros(3)).tolist() == [-1.0, -1.0, -1.0]
    assert phi_ten_from_lapse(1.0) == 0.0 and math.exp(0.0) == 1.0
    assert float(lapse_ley_de_cronos(0.7, 0.7)) == 1.0
    assert "N(S) = exp[Phi_ten(S)]" in S_map.__doc__
    for cid in ("REG-MDR-001/g_tt", "REG-MDR-001/lapse-A7", "REG-MDR-001/lapse-cronos"):
        c = _control(cid)
        assert run_check(c, resolve(c.target)), cid


def test_d1_first_order_normalisations_differ_and_are_recorded():
    """D1: N_mdual = √(−g_tt) = 1 + ζΦ/(2M_Pl) + O(Φ²); N_A7 = e^Φ = 1 + Φ + O(Φ²). No se elige ninguna: se registra."""
    zeta, eps = C.ZETA_CRONOS, 1e-6
    slope_mdual = (math.sqrt(-g_tt(eps * M_PL_GEV)) - math.sqrt(-g_tt(-eps * M_PL_GEV))) / (2 * eps * M_PL_GEV)
    slope_a7 = (math.exp(eps) - math.exp(-eps)) / (2 * eps)
    assert slope_mdual == pytest.approx(zeta / (2.0 * M_PL_GEV), rel=1e-6)
    assert slope_a7 == pytest.approx(1.0, rel=1e-9)
    assert slope_mdual != pytest.approx(slope_a7)
    c = _control("REG-MDR-001/D1")
    assert run_check(c, resolve(c.target))


def test_no_text_says_the_metric_vanishes_without_qualification():
    assert unqualified_null_metric(text_corpus()) == []
    assert unqualified_null_metric({"docs/x.md": "Con tensión nula la métrica se anula."}) == ["docs/x.md:1"]
    assert unqualified_null_metric({"docs/x.md": "Con tensión nula no es cierto que la métrica se anula."}) == []
