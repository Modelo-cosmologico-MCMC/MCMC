"""Las salidas sin letra de T-CONV-2 (acta del 19-dic, §1; docs/t_conv_2_salidas_sin_letra_2026-12-19.md), con mutantes.

Usan solo perfiles sintéticos y el reloj por defecto: ningún brazo."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from core import crossing_routes as X
from core import florencia_rigidity as FR
from core.s_clock import ClockConfig, SClock

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def D():
    spec = importlib.util.spec_from_file_location("t_conv_2_descriptive", REPO / "scripts" / "t_conv_2_descriptive.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _three_crossings():
    """θ cruza hacia arriba en 0.99, hacia abajo en 1.0005 y otra vez hacia arriba en 1.002."""
    S = np.linspace(0.95, 1.01, 601)
    th = math.pi / 4 + 1e4 * (S - 0.99) * (S - 1.0005) * (S - 1.002)
    return S, th


def test_first_last_positions_and_side_follow_every_crossing(D):
    S, th = _three_crossings()
    cr = X.crossings(S, th)
    fl = D.first_last(cr)
    assert (fl["n"], fl["n_up"], fl["n_down"]) == (3, 2, 1)
    assert fl["first"]["S"] == pytest.approx(0.99, abs=1e-4) and fl["last"]["S"] == pytest.approx(1.002, abs=1e-4)
    first = D.position_vs_refs(fl["first_up"]["S"])
    last = D.position_vs_refs(fl["last"]["S"])
    assert first["1"]["relation"] == "antes" and first["1.001"]["relation"] == "antes"
    assert last["1"]["relation"] == "después" and last["1.001"]["relation"] == "después"
    assert D.side_at(S, th, 1.0) == "Ep" and D.side_at(S, th, 1.001) == "Mp"
    assert D.side_at(S, th, 1.02) == "fuera del recorrido" and D.position_vs_refs(None) is None
    # mutante: el lado según el primer cruce hacia arriba, sin contar los regresos, pone Ep en S = 1.001
    mutant_side = "Ep" if 1.001 >= fl["first_up"]["S"] else "Mp"
    assert mutant_side != D.side_at(S, th, 1.001)


def test_slope_at_the_crossing_and_the_four_rigidity_forms(D):
    a, b, S0 = 2.0, 30.0, 1.00037
    S = np.linspace(0.99, 1.01, 2001)
    th = math.pi / 4 + a * (S - S0) + b * (S - S0) ** 2
    (c,) = X.crossings(S, th)
    d = D.slope_at_crossing(S, th, c["S"])
    h = S[1] - S[0]
    assert d == pytest.approx(a, abs=2 * b * h)                        # secante del tramo que encierra el cruce
    f = D.rigidity_at_crossing(d)
    assert f["B"]["dK_dtheta"] == pytest.approx(-2.0, abs=1e-8) and f["B"]["dK_dS"] == pytest.approx(-2.0 * d, rel=1e-7)
    assert abs(f["beta_-1"]["dK_dtheta"]) < 1e-8                       # cos³ 2θ: cero de orden tres en el cruce
    assert f["beta_1"]["dK_dtheta"] == pytest.approx(-4.0, abs=1e-8)
    assert f["basal"]["dK_dtheta"] == pytest.approx(-math.sqrt(2.0), abs=1e-8)
    assert D.slope_at_crossing(S, th, c["S"] + 0.003) is None          # un S que no es un cruce
    # mutante: la secante del tramo siguiente se aleja más de la pendiente local que la del tramo que encierra el cruce
    i = int(np.searchsorted(S, c["S"]))
    nxt = (th[i + 1] - th[i]) / (S[i + 1] - S[i])
    assert abs(nxt - a) > abs(d - a)
    # mutante: con el signo de dK/dθ cambiado, B crecería al cruzar hacia arriba
    assert f["B"]["dK_dS"] < 0 < -f["B"]["dK_dS"]


def test_rigidity_values_and_speed_factor_at_the_references(D):
    S = np.linspace(0.99, 1.01, 201)
    th = math.pi / 4 + 0.5 * (S - 1.0005)                              # Mp en S = 1, Ep en S = 1.001
    r1, r2 = D.rigidity_at(S, th, 1.0), D.rigidity_at(S, th, 1.001)
    for name in D.FORMS:
        assert r1[name]["K"] > 0 and r1[name]["speed_factor"] is None
    for name in ("B", "beta_1", "basal"):
        assert r2[name]["K"] < 0 and r2[name]["speed_factor"] == pytest.approx(abs(r2[name]["K"]) ** -0.5)
    assert r2["beta_-1"]["K"] == pytest.approx(r2["B"]["K"] ** 3)      # K_{−1} = cos³ 2θ
    assert D.rigidity_at(S, th, 1.02) is None
    # mutante: el factor de velocidad como |K|^(+1/2)
    assert abs(r2["B"]["K"]) ** 0.5 != pytest.approx(r2["B"]["speed_factor"])


def test_full_tension_against_the_default_landscape_and_the_prb_series(D):
    out = SClock(ClockConfig(delta0=0.01)).run()
    t = D.tension_full(out["T0"] / out["T0_law_3_4"], 0.01)
    assert t["T0"] == pytest.approx(out["T0"], rel=1e-12)
    assert t["over_exact_default"] == pytest.approx(1.0, abs=1e-12)    # el reloj por defecto es el paisaje completo
    assert abs(t["over_series_prb"] - 1.0) == pytest.approx(t["series_truncation_rel_error"], rel=1e-6)
    # mutante: medir la tensión «completa» con la ley cúbica la aleja un 13 % en δ₀ = 0.01
    assert out["T0"] / out["T0_law_3_4"] - 1.0 > 0.1


def test_rerun_reproduces_the_default_clock_and_another_step_does_not(D):
    row = X.extract(SClock(ClockConfig(delta0=0.01)).run())
    assert D.reproduces(row, D.rerun_config(0.01, {}, 1.0)["extract"])
    # mutante: rehacer con h/2 no reproduce la fila
    assert not D.reproduces(row, D.rerun_config(0.01, {}, X.STEP_REFINE_FACTOR)["extract"])


def test_describe_and_summarize_count_without_letter(D):
    out = SClock(ClockConfig(delta0=0.01)).run()
    row = {**X.extract(out), "delta0": 0.01, "scale": 1.0,
           "resolution": {"adopted": "h", "ok": True, "outcome": "sin_cruce_estable"}}
    rec = D.describe("b", row, D.rerun_config(0.01, {}, 1.0))
    assert rec["reproduces"] and not rec["existence"]["crossed_up"] and rec["rigidity"]["at_crossings"] == []
    bad = dict(D.describe("b", row, None), reproduces=False)
    s = D.summarize([rec, bad])
    assert s["configurations"] == 2 and s["existence"]["crossing_up"] == 0
    assert s["robustness"]["not_reproduced"] == 1 and s["robustness"]["unresolved"] == 0
    assert sum(s["side"]["1"].values()) == 1                          # solo la que se reproduce publica N1
    assert set(s["by_delta0"]) == {"0.01"} and "letter" not in json.dumps(s)
    # mutante: contar como reproducida una configuración sin comprobar
    assert D.summarize([rec, dict(bad, reproduces=True)])["robustness"]["not_reproduced"] == 0


def test_load_fails_closed(D, tmp_path, monkeypatch):
    monkeypatch.setattr(D, "PREREG", tmp_path / "preregistration.json")
    monkeypatch.setattr(D, "RUNS", tmp_path / "runs")
    with pytest.raises(SystemExit, match="falta la preinscripción"):
        D.load()
    D.PREREG.write_text(json.dumps({"status": "congelada", "declared": {"delta0_grid": [0.01]}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="falta la corrida"):
        D.load()
    (tmp_path / "runs" / "a").mkdir(parents=True)
    (tmp_path / "runs" / "a" / "d0.01.json").write_text(json.dumps({"preregistration_sha256": "0" * 64, "rows": []}),
                                                         encoding="utf-8")
    with pytest.raises(SystemExit, match="otra preinscripción"):
        D.load()
    # control: con la preinscripción citada, la carga sigue hasta el brazo siguiente
    (tmp_path / "runs" / "a" / "d0.01.json").write_text(
        json.dumps({"preregistration_sha256": D._sha(D.PREREG), "rows": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="falta la corrida b/"):
        D.load()
    assert FR.form_B(math.pi / 4) == pytest.approx(0.0, abs=1e-15)


def test_reproduces_normalizes_numpy_integers_like_the_json_of_the_runs_mutant_plain_dumps(D):
    """La clasificación de Florencia deja np.int64 cuando ⟨γ_S⟩ cambia de signo. reproduces() compara tras normalizar como
    el JSON de las corridas, con los escalares de numpy convertidos a su valor. Mutante: json.dumps sin el convertidor falla."""
    S = np.linspace(0.9, 1.1, 201)
    f = X.florencia_classification(S, np.ones_like(S), math.pi / 4 + 0.5 * (S - 1.0))
    assert isinstance(f["coincide"], np.integer)
    ex = {"florencia": f, "S_first_up": 1.0}
    row = json.loads(json.dumps(ex, default=D._np_default))
    assert D.reproduces(row, ex) and not D.reproduces(dict(row, S_first_up=1.0 + 1e-15), ex)
    with pytest.raises(TypeError, match="int64"):
        json.dumps(ex)


def test_view_shows_the_json_values_and_render_only_reruns_nothing_mutant_numpy_repr(D, tmp_path, monkeypatch):
    """La vista .md muestra los números como el JSON, y --render-only la reescribe desde el JSON sin rehacer corridas.
    Mutante: renderizar el documento sin normalizar deja «np.float64(…)» en la vista (con la repr de numpy ≥ 2)."""
    out = SClock(ClockConfig(delta0=0.01)).run()
    row = {**X.extract(out), "delta0": 0.01, "scale": 1.0,
           "resolution": {"adopted": "h", "ok": True, "outcome": "sin_cruce_estable"}}
    rec = D.describe("b", row, None)
    doc = {"preregistration_sha256": "0" * 64, "declaration": {"file": "x.md", "sha256": "0" * 64},
           "by_arm": {"b": D.summarize([rec])}}
    raw = D.render(doc)
    assert "np." not in D.render(D.normalized(doc))
    if "np." in repr(np.float64(1.0)):
        assert "np.float64(" in raw
    monkeypatch.setattr(D, "OUT_JSON", tmp_path / "descriptive.json")
    monkeypatch.setattr(D, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="falta"):
        D.main(["--render-only"])
    D.OUT_JSON.write_text(json.dumps(D.normalized(doc)), encoding="utf-8")
    monkeypatch.setattr(D, "load", lambda: pytest.fail("--render-only no debe leer ni rehacer corridas"))
    assert D.main(["--render-only"]) == 0
    assert D.OUT_JSON.with_suffix(".md").read_text(encoding="utf-8") == D.render(D.normalized(doc))
