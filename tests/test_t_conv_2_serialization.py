"""T-CONV-2: la corrección de escritura del 19-dic (docs/t_conv_2_resultados_2026-12-19.md, §2), con su mutante.

El `run` congelado fallaba al escribir el np.int64 que florencia_classification deja en `coincide` cuando ⟨γ_S⟩ cambia de
signo. La corrección convierte los escalares de numpy a los tipos de Python con el mismo valor, solo al escribir."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from core import crossing_routes as X

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def R():
    spec = importlib.util.spec_from_file_location("run_crossing_routes", REPO / "scripts" / "run_crossing_routes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _florencia_with_a_crossing():
    S = np.linspace(0.9, 1.1, 201)
    theta = math.pi / 4 + 0.5 * (S - 1.0)
    rho = np.ones_like(S)
    return X.florencia_classification(S, rho, theta)


def test_the_classification_returns_a_numpy_integer_and_the_fix_keeps_its_value(R):
    f = _florencia_with_a_crossing()
    assert isinstance(f["coincide"], np.integer) and f["coincide"] == 1      # el origen del fallo
    row = {"florencia": f, "x": np.float64(0.25), "ok": np.bool_(True), "n": [np.int32(3)]}
    back = json.loads(json.dumps(row, default=R._json_default))
    assert back["florencia"]["coincide"] == 1 and type(back["florencia"]["coincide"]) is int
    assert back["x"] == 0.25 and back["ok"] is True and back["n"] == [3]
    for k, v in f.items():                                                    # ningún valor cambia
        assert back["florencia"][k] == (v.item() if isinstance(v, np.generic) else v)


def test_mutant_the_frozen_write_fails_without_the_converter(R):
    f = _florencia_with_a_crossing()
    with pytest.raises(TypeError, match="int64"):
        json.dumps({"florencia": f})
    with pytest.raises(TypeError, match="not JSON serializable"):
        R._json_default(object())                                              # lo que no es numpy sigue fallando
