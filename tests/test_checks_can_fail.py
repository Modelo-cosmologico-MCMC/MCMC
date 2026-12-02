"""Guarda de mutantes (PR-0b del Plan de pruebas del 29-nov-2026): un control que no puede fallar no cuenta.

Para cada control de validation/controls.py: pasa con la implementación del repositorio, la llama de verdad (no es una
expresión constante) y falla con cada uno de sus mutantes. Un control sin mutantes no entra.
"""

import functools

import pytest

from validation.controls import CONTROLS, resolve, run_check

IDS = [c.control_id for c in CONTROLS]


def test_controls_are_unique_and_declare_mutants():
    assert len(IDS) == len(set(IDS)), "control_id duplicado"
    for c in CONTROLS:
        assert c.mutants, f"{c.control_id}: un control sin mutante no entra"
        assert all(len(m) == 2 and isinstance(m[0], str) and callable(m[1]) for m in c.mutants), c.control_id
        assert c.hypothesis.startswith("H-") and c.claim.strip(), c.control_id


@pytest.mark.parametrize("control", CONTROLS, ids=IDS)
def test_control_passes_with_the_repository_and_calls_it(control):
    original = resolve(control.target)
    calls = {"n": 0}

    @functools.wraps(original)
    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    assert run_check(control, counted), f"{control.control_id} falla con el código del repositorio"
    assert calls["n"] > 0, f"{control.control_id} no llama a {control.target}: es una expresión constante"


@pytest.mark.parametrize("control", CONTROLS, ids=IDS)
def test_every_declared_mutant_makes_the_control_fail(control):
    survivors = [desc for desc, mutant in control.mutants if run_check(control, mutant)]
    assert not survivors, f"{control.control_id}: mutantes que no lo tumban: {survivors}"


def test_a_constant_control_is_rejected():
    """La guarda misma puede fallar: un control que no llama a su objetivo, o que ningún mutante tumba, se detecta."""
    from validation.controls import Control

    constant = Control("ejemplo/constante", "H-EJEMPLO", "1 + 1 = 2", "core.victoria.lydia_gain", lambda f: 1 + 1 == 2,
                       (("ganancia nula", lambda *a, **k: 0.0),))
    calls = {"n": 0}

    def counted(*args, **kwargs):
        calls["n"] += 1
        return resolve(constant.target)(*args, **kwargs)

    assert run_check(constant, counted) and calls["n"] == 0                  # no llama a su objetivo
    assert all(run_check(constant, m) for _, m in constant.mutants)          # y ningún mutante lo tumba
