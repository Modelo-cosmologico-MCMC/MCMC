"""T-CONV-2-R2, piloto (scripts/t_conv_2_r2_pilot.py; acta de continuación del autor del 19-dic, §1): la lectura sin
letra de cada escalera, con mutantes. Sin corridas del reloj: filas sintéticas."""

import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def P():
    spec = importlib.util.spec_from_file_location("t_conv_2_r2_pilot", REPO / "scripts" / "t_conv_2_r2_pilot.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(f=1.0, ms=400_000, fin=True, div=False, ident=1e-7, up=0.3, S_end=0.999, W=0.0, steps=None):
    return {"step_factor": f, "max_steps": ms, "finished": fin, "diverged": div, "identity_passes": ident <= 1e-6,
            "identity_max_abs_diff": ident, "S_first_up": up, "S_end": S_end, "work_over_T0": W, "steps": steps}


def test_a_ladder_that_passes_the_gate_and_converges_is_resolved_mutant_not_converged(P):
    """Dos pasos finos válidos con el mismo primer cruce a 10⁻⁴: «resuelta en R2». Mutante: si el cruce cambia 10⁻³ entre
    los dos más finos, no converge."""
    ok = {"runs": [_row(1.0, ident=2e-5), _row(0.125, up=0.279366), _row(0.0625, up=0.279366)]}
    assert P.reading(ok)["verdict"] == "resuelta en R2" and not P.reading(ok)["in_window"]
    bad = {"runs": [_row(0.125, up=0.279), _row(0.0625, up=0.2795)]}
    assert P.reading(bad)["verdict"] == "sin resolver en el piloto"


def test_divergence_at_the_same_point_with_every_step_is_dynamical_mutant_moving_point(P):
    """Si diverge con todos los pasos en el mismo σ (pasos × factor del paso, al 1 %), la divergencia es de la dinámica: con
    h, h/8 y h/16 el piloto da 1980, 15 837 y 31 673 pasos. Mutante: si el σ se mueve con el paso, solo «diverge con todos
    los pasos»."""
    same = {"runs": [_row(f, fin=False, div=True, up=0.5373, steps=n)
                     for f, n in ((1.0, 1980), (0.125, 15837), (0.0625, 31673))]}
    assert P.reading(same)["verdict"].endswith("divergencia de la dinámica")
    moving = {"runs": [_row(1.0, fin=False, div=True, up=0.53, steps=1980), _row(0.125, fin=False, div=True, up=0.61, steps=40000)]}
    assert P.reading(moving)["verdict"] == "diverge con todos los pasos"


def test_a_stall_is_read_as_a_boundary_fixed_point_only_with_its_closed_form_mutants_other_value_and_moving_S(P):
    """Con más presupuesto, S se queda igual por debajo de la parada y el trabajo crece. Si es el f* de la forma cerrada, la
    trayectoria acaba en el punto fijo de θ = 0. Mutantes: con otro valor, la parada queda sin identificar; si S sigue
    avanzando con el presupuesto, no es una parada."""
    def stall(S_end):
        return {"arm": "b", "delta0": 0.0554, "scale": 1.07828,
                "runs": [_row(1.0, ms=m, fin=False, up=None, S_end=S_end, W=w)
                         for m, w in ((400_000, 5.8), (1_600_000, 23.4), (3_200_000, 46.8))]}
    r = P.reading(stall(0.9988730545584703))
    assert r["stalled"] and r["verdict"].startswith("acaba en un punto fijo de la frontera θ = 0")
    other = P.reading(stall(0.9980))
    assert other["stalled"] and other["verdict"].startswith("no termina con ningún presupuesto")
    moving = {"runs": [_row(1.0, ms=m, fin=False, up=None, S_end=s, W=w)
                       for m, s, w in ((400_000, 0.990, 5.8), (1_600_000, 0.995, 23.4))]}
    assert not P.reading(moving)["stalled"]
