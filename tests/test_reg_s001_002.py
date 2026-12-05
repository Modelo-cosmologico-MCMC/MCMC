"""REG-S001-002, regresión obligatoria del manual del Consejo (§29 y §36), como test real.

Separa convención, época y afirmación ontológica en S₁,₀₀₁:
  - s_to_t_rel(1.001) = 0: el tiempo nace en Florencia (Fundamentos, Axioma 6). Es afirmación ontológica.
  - s_to_a(1.001) = 1/e = 0.367879 y z = e − 1 = 1.718282 con S_hoy = 95. Es convención (LEGACY_V32): con cualquier
    S_hoy sale lo mismo, porque a(S) = exp(−(S_hoy − S)/(S_hoy − S₄)).
  - Tres lecturas de la misma S₄, ninguna derivada: Fundamentos (nace el tiempo), apartado computacional de 2025 (a = 1,
    z = 0) y el repositorio (z = e − 1). Se escriben aquí para que ninguna pase por derivada.
  - s_to_a solo se importa desde la lista blanca; ningún ajuste la usa.
  - La unidad pregeométrica (dS_pre, fracción de T₀) y la de core/s_post_unit (dS_post, fracción del depósito sellado)
    no se suman en ningún sitio.
"""

import math

import pytest

from mcmc_ontology import constants as C
from mcmc_ontology.S_map import a_to_z, s_to_a, s_to_t_rel
from validation.controls import (
    CONTROLS,
    S_TO_A_WHITELIST,
    python_corpus,
    resolve,
    run_check,
    s_to_a_importers,
    sums_of_the_two_s_units,
)

READINGS_OF_S4 = {
    "Fundamentos (v35, Axioma 6)": "en S₁,₀₀₁ nace el tiempo: t_rel = 0",
    "apartado computacional de 2025": "S₄ en a = 1, z = 0 (hoy)",
    "repositorio (LEGACY_V32, S_hoy = 95)": "S₄ en a = 1/e, z = e − 1 = 1.718282",
}


def _control(cid):
    return next(c for c in CONTROLS if c.control_id == cid)


def test_time_is_born_at_florence_and_not_before():
    assert C.S_SEALS["C4"] == 1.001
    assert s_to_t_rel(1.001) == 0.0 and s_to_t_rel(0.999) == 0.0 and s_to_t_rel(1.5) > 0.0
    c = _control("REG-S001-002/t_rel")
    assert run_check(c, resolve(c.target))


def test_the_legacy_convention_puts_s4_at_one_over_e():
    a4 = s_to_a(1.001)
    assert a4 == pytest.approx(0.367879, abs=5e-7) and a4 == pytest.approx(math.exp(-1.0), rel=1e-15)
    assert a_to_z(a4) == pytest.approx(1.718282, abs=5e-7) and a_to_z(a4) == pytest.approx(math.e - 1.0, rel=1e-12)
    for S_today in (40.0, 95.0, 150.0):                     # es convención: no depende de S_hoy
        assert s_to_a(1.001, S_today=S_today) == pytest.approx(math.exp(-1.0), rel=1e-15)
    assert C.LEGACY_V32["S_actual"] == 95.0
    c = _control("REG-S001-002/s_to_a")
    assert run_check(c, resolve(c.target))


def test_three_readings_of_s4_are_written_and_none_is_derived():
    assert len(READINGS_OF_S4) == 3
    a_repo, a_2025 = s_to_a(1.001), 1.0
    assert a_repo != a_2025 and a_to_z(a_2025) == 0.0     # las dos lecturas operativas no coinciden


def test_s_to_a_is_imported_only_from_the_whitelist():
    importers = s_to_a_importers(python_corpus())
    assert importers <= S_TO_A_WHITELIST, f"s_to_a importada fuera de la lista blanca: {sorted(importers - S_TO_A_WHITELIST)}"
    assert "scripts/run_jax_crosscheck.py" in importers
    assert not any(p.startswith("cosmology/") for p in importers)


def test_the_two_units_of_s_are_never_added():
    assert sums_of_the_two_s_units(python_corpus()) == []
    assert sums_of_the_two_s_units({"x.py": "y = dS_pre(1, 2, 3) - dS_post(1, 2, 3)\n"}) == ["x.py:1"]
    assert sums_of_the_two_s_units({"x.py": "y = dS_pre(1, 2, 3)\nz = dS_post(1, 2, 3)\n"}) == []
