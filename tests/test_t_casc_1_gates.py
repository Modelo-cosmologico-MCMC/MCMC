"""Puertas del 18-dic de T-CASC-1 (acta del autor, docs/decisiones_autor_2026-12-18.md, §2: opción C ampliada).

Solo pueden dar INDETERMINADO. Cada test construye corridas sintéticas a partir de las públicas de R6 (λ del canon, ya
analizadas) y declara el mutante que hace fallar su control. Ningún test corre una ley de T-CASC-1: la prueba sigue ciega.
El suelo de las amplitudes (amplitude_floor) se añade a mano a las corridas de R6, que no lo registraban; sus valores son
los del integrador independiente en δ₀ = 0.01. A la base de la ronda 1, que hace de corrida lineal, se le añade la clave
amplitude_representation, que entonces no se escribía.
"""

import copy
import importlib.util
import json
import random
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "run_blind_lambda.py"
R6_DIR = REPO / "results" / "2026-11-13_enabling_cascade_round2"
R6_ROUND1 = REPO / "results" / "2026-11-13_enabling_cascade"
D0 = 0.01
FLOOR = [{"mode": k, "seeded": True, "ln_q_min": v, "reached_zero": False, "below_normal_float": False}
         for k, v in ((1, -37.64), (2, -680.84), (3, -15.35))]


@pytest.fixture(scope="module")
def M():
    spec = importlib.util.spec_from_file_location("run_blind_lambda_gates", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def ctx(M):
    return {"R": M.r6_frozen()["rules"], "X": M.ADDITIONAL_GATES, "R6": M.r6_module()}


@pytest.fixture(scope="module")
def public():
    runs = {p.stem.split("_", 1)[1]: json.loads(p.read_text(encoding="utf-8")) for p in (R6_DIR / "runs").glob(f"d{D0}_*.json")}
    runs["amplitudes_lineales"] = json.loads((R6_ROUND1 / "runs" / f"d{D0}_base.json").read_text(encoding="utf-8"))
    runs["amplitudes_lineales"]["amplitude_representation"] = "linear"    # la ronda 1 no escribía la clave
    for name in ("base", "convergencia", "amplitudes_lineales"):
        runs[name]["amplitude_floor"] = copy.deepcopy(FLOOR)
    return runs


def _runs(public, **over):
    runs = copy.deepcopy(public)
    runs.update(over)
    return runs


def _load(runs):
    return lambda d0, name: runs.get(name)


def _with_S(rec, S):
    """Una corrida con otros S de gatillo (y sus cocientes y eventos de gatillo coherentes)."""
    r = copy.deepcopy(rec)
    r["S_triggers"] = list(S)
    r["ratios"] = [S[i + 1] / S[i] for i in range(len(S) - 1)]
    for c, s in zip(r["collapses"], S):
        c["S"] = s
    for e in r["events"]:
        if e["kind"].startswith("gatillo_"):
            e["S"] = S[int(e["kind"][-1]) - 1]
    return r


def _with_base_S(public, S, **over):
    """Otra base, con los controles de semilla y de suelo y la corrida lineal coherentes con ella (para que la regla de R6
    no caiga por los controles ni la comparación de representaciones, y el test mire solo la puerta que estudia)."""
    runs = _runs(public, base=_with_S(public["base"], S))
    for name in ("semilla_1e-3", "semilla_1e-9", "suelo_1e-18", "amplitudes_lineales"):
        runs[name] = _with_S(public[name], S)
    runs.update(over)
    return runs


def _cell(M, ctx, runs):
    return M.cell_with_additional_gates(ctx["R6"], ctx["R"], ctx["X"], D0, _load(runs))


def _r6_only(ctx, runs):
    return ctx["R6"]._cell(D0, ctx["R"], _load(runs))


def test_r6_public_runs_pass_every_new_gate_and_keep_their_letter_mutant_no_floor(M, ctx, public):
    """Con las corridas públicas de R6 (y el suelo registrado), todas las puertas pasan y la letra sigue siendo la A de R6.
    Mutante: sin el registro del suelo de las amplitudes, el control de subdesbordamiento falla cerrado."""
    cell = _cell(M, ctx, public)
    xg = cell["additional_gates"]
    assert all(xg["gates"].values()) and xg["outcome"] == "estable_h2" and not xg["needs_h4"]
    assert cell["letter"] == cell["letter_r6_rule"] == "A"
    base = copy.deepcopy(public["base"])
    del base["amplitude_floor"]
    bad = _cell(M, ctx, _runs(public, base=base))
    assert bad["letter"] == "INDETERMINADO" and bad["additional_gates"]["gates"]["underflow_log"] is False


def test_refined_run_must_pass_its_own_gates_mutant_r6_rule_alone(M, ctx, public):
    """Una refinada que no termina pero da los mismos gatillos: la regla de R6 sola da A (laguna del punto 4); la puerta
    del 18-dic la lleva a INDETERMINADO."""
    h2 = copy.deepcopy(public["convergencia"])
    h2["finished"] = False
    runs = _runs(public, convergencia=h2)
    assert _r6_only(ctx, runs)["letter"] == "A"
    cell = _cell(M, ctx, runs)
    assert cell["letter"] == "INDETERMINADO" and cell["additional_gates"]["gates"]["refined_h2_valid"] is False


def test_collapse_sequence_records_appearances_and_disappearances_mutant_counts_only(M, ctx, public):
    """Si cambian los colapsos con h/2, la puerta falla y se registra cuál aparece y cuál desaparece. Mutante: comparar
    solo el número de colapsos no ve un cambio de uno por otro."""
    h2 = copy.deepcopy(public["convergencia"])
    h2["collapses"] = [c for c in h2["collapses"] if c["kind"] != "colapso_3D"]
    xg = M.additional_gates(ctx["R6"], ctx["R"], ctx["X"], D0, _load(_runs(public, convergencia=h2)))
    assert xg["gates"]["collapse_sequence_h2"] is False and xg["detail"]["collapses"]["disappeared_h2"] == ["colapso_3D"]
    swap = copy.deepcopy(public["convergencia"])
    swap["collapses"][1]["kind"] = "colapso_9D"                      # mismo número, otro colapso
    xg = M.additional_gates(ctx["R6"], ctx["R"], ctx["X"], D0, _load(_runs(public, convergencia=swap)))
    assert xg["gates"]["collapse_sequence_h2"] is False and xg["detail"]["collapses"]["appeared_h2"] == ["colapso_9D"]
    assert len(swap["collapses"]) == len(public["base"]["collapses"])  # el mutante «solo el número» pasaría


def test_order_change_between_collapses_is_detected_mutant_order_blind(M, ctx, public):
    """Dos colapsos que cambian de orden en σ̂ con h/2. La comprobación de jerarquía guardada en la corrida no lo ve (es
    un dato precalculado); la puerta del 18-dic, sí. Mutante: comparar los colapsos como conjunto, sin orden."""
    h2 = copy.deepcopy(public["convergencia"])
    c = h2["collapses"]
    c[1]["sigma_hat"], c[2]["sigma_hat"] = c[2]["sigma_hat"], c[1]["sigma_hat"]
    xg = M.additional_gates(ctx["R6"], ctx["R"], ctx["X"], D0, _load(_runs(public, convergencia=h2)))
    assert xg["gates"]["collapse_sequence_h2"] is False and xg["gates"]["refined_h2_valid"] is True
    assert set(M.collapse_order(h2)) == set(M.collapse_order(public["base"]))


def test_classification_change_is_indeterminate_even_if_h4_agrees_mutant_adopt_h4(M, ctx, public):
    """Primer cociente 7.0001 con h y 6.9999 con h/2: la puerta de convergencia de R6 pasa (2.9e-5) y la lectura cambia.
    La celda es INDETERMINADO, sin h/4 y con un h/4 que coincida con la base. Mutante: adoptar la lectura de h/4, como en
    T-CONV-2, daría una A."""
    s1 = public["base"]["S_triggers"][0]
    h2 = _with_S(public["convergencia"], [s1, 6.9999 * s1, 70.71 * s1])
    h4 = _with_S(public["convergencia"], [s1, 7.0001 * s1, 70.71 * s1])
    runs = _with_base_S(public, [s1, 7.0001 * s1, 70.71 * s1], convergencia=h2)
    r6 = _r6_only(ctx, runs)
    assert r6["gates"]["convergence"] is True and r6["letter"] == "A"          # la regla de R6 sola daría A
    for extra in ({}, {"convergencia_h4": h4}):
        cell = _cell(M, ctx, {**runs, **extra})
        xg = cell["additional_gates"]
        assert xg["needs_h4"] and xg["outcome"] == "clasificacion_cambia_con_h2" and cell["letter"] == "INDETERMINADO"
    assert xg["detail"]["h4_reading_without_letter"] == ["A", 2]       # el mutante adoptaría esta lectura


def test_ratio_stability_needs_h4_and_resolves_only_if_h4_is_stable_mutant_loose_tolerance(M, ctx, public):
    """Cada S cambia 7e-5 con h/2 (la puerta de R6 pasa) pero el primer cociente cambia 1.4e-4 > ratio_rel: hace falta
    h/4. Sin h/4, INDETERMINADO; con un h/4 estable, la letra es la de la base; con uno inestable, INDETERMINADO.
    Mutante: con ratio_rel = 1e-3 no habría ambigüedad."""
    S = public["base"]["S_triggers"]
    h2S = [S[0] * (1 + 7e-5), S[1] * (1 - 7e-5), S[2]]
    h2 = _with_S(public["convergencia"], h2S)
    runs = _runs(public, convergencia=h2)
    assert _r6_only(ctx, runs)["gates"]["convergence"] is True
    cell = _cell(M, ctx, runs)
    assert cell["additional_gates"]["outcome"] == "falta_h4" and cell["letter"] == "INDETERMINADO"
    good = _with_S(public["convergencia"], [x * (1 + 1e-7) for x in h2S])
    cell = _cell(M, ctx, {**runs, "convergencia_h4": good})
    assert cell["additional_gates"]["outcome"] == "estable_h4" and cell["letter"] == "A"
    bad = _with_S(public["convergencia"], [h2S[0] * (1 + 2e-4), h2S[1], h2S[2]])
    cell = _cell(M, ctx, {**runs, "convergencia_h4": bad})
    assert cell["additional_gates"]["outcome"] == "ambiguedad_no_resuelta_h4" and cell["letter"] == "INDETERMINADO"
    loose = {**ctx["X"], "ratio_rel": 1e-3}
    assert M.additional_gates(ctx["R6"], ctx["R"], loose, D0, _load(runs))["outcome"] == "estable_h2"


def test_edge_separation_against_the_numerical_error_mutant_K_zero(M, ctx, public):
    """Un cociente dentro de la ventana con las dos resoluciones pero a 3e-5 del borde, con un error de 2e-5: la separación
    no llega a 2·error y hace falta h/4, que lo resuelve si su error es menor. Mutante: K = 0."""
    s1 = public["base"]["S_triggers"][0]
    h2 = _with_S(public["convergencia"], [s1, 7.00005 * s1, 70.71 * s1])
    runs = _with_base_S(public, [s1, 7.00003 * s1, 70.71 * s1], convergencia=h2)
    assert _r6_only(ctx, runs)["letter"] == "A"
    assert _cell(M, ctx, runs)["letter"] == "INDETERMINADO"
    xg = M.additional_gates(ctx["R6"], ctx["R"], ctx["X"], D0, _load(runs))
    assert xg["needs_h4"] and xg["outcome"] == "falta_h4" and not xg["detail"]["h_vs_h2"]["edge"]["ok"]
    h4 = _with_S(public["convergencia"], [s1, 7.000051 * s1, 70.71 * s1])
    cell = _cell(M, ctx, {**runs, "convergencia_h4": h4})
    assert cell["additional_gates"]["outcome"] == "estable_h4" and cell["letter"] == "A"
    k0 = {**ctx["X"], "edge_separation_K": 0.0}
    assert M.additional_gates(ctx["R6"], ctx["R"], k0, D0, _load(runs))["outcome"] == "estable_h2"


def test_event_order_change_needs_h4_mutant_collapse_order_only(M, ctx, public):
    """La habilitación de V1D y el gatillo de V2D cambian de orden con h/2, sin que cambien los colapsos ni su orden:
    hay ambigüedad y hace falta h/4. Mutante: mirar solo el orden de los colapsos no lo ve."""
    h2 = copy.deepcopy(public["convergencia"])
    ev = {e["kind"]: e for e in h2["events"]}
    ev["habilitacion_1"]["sigma_hat"], ev["gatillo_2"]["sigma_hat"] = ev["gatillo_2"]["sigma_hat"], ev["habilitacion_1"]["sigma_hat"]
    runs = _runs(public, convergencia=h2)
    xg = M.additional_gates(ctx["R6"], ctx["R"], ctx["X"], D0, _load(runs))
    assert xg["needs_h4"] and xg["outcome"] == "falta_h4" and not xg["detail"]["h_vs_h2"]["event_order_same"]
    assert M.collapse_order(h2) == M.collapse_order(public["base"])


def test_underflow_control_with_log_variables_mutant_underflow_modes_only(M, public):
    """El control pide la representación logarítmica, el suelo registrado y ninguna dirección sembrada perdida. Mutante:
    leer solo underflow_modes, que en la representación logarítmica siempre está vacío, lo daría por bueno."""
    base = public["base"]
    assert M.log_floor_ok(base)
    cases = [dict(copy.deepcopy(base), amplitude_representation="linear"), {k: v for k, v in base.items() if k != "amplitude_floor"}]
    lost = copy.deepcopy(base)
    lost["amplitude_floor"][1].update(ln_q_min=None, reached_zero=True)
    cases.append(lost)
    for c in cases:
        assert not M.log_floor_ok(c) and c.get("underflow_modes", []) == []


def test_representations_are_compared_only_where_the_linear_one_is_usable(M, ctx, public):
    """Con la lineal utilizable (ronda 1 en δ₀ = 0.01), coinciden; con otra discrepante, INDETERMINADO; con una lineal
    subnormal o sin terminar, la comparación no se aplica; sin ella, falla cerrado. Mutantes: exigir el acuerdo siempre
    (rompería los casos no utilizables) o no comparar nunca (dejaría pasar la discrepante)."""
    R6, R, X, base = ctx["R6"], ctx["R"], ctx["X"], public["base"]
    ok = M.representation_check(R6, R, X, D0, base, public["amplitudes_lineales"])
    assert ok["applicable"] and ok["pass"] and ok["S_rel_change"] < 1e-6
    off = _with_S(public["amplitudes_lineales"], [x * (1 + 1e-3) for x in public["amplitudes_lineales"]["S_triggers"]])
    bad = M.representation_check(R6, R, X, D0, base, off)
    assert bad["applicable"] and not bad["pass"]
    assert _cell(M, ctx, _runs(public, amplitudes_lineales=off))["letter"] == "INDETERMINADO"
    sub = copy.deepcopy(public["amplitudes_lineales"])
    sub["amplitude_floor"][1]["below_normal_float"] = True
    unfinished = copy.deepcopy(public["amplitudes_lineales"])
    unfinished["finished"] = False
    for lin in (sub, unfinished):
        r = M.representation_check(R6, R, X, D0, base, lin)
        assert r["applicable"] is False and r["pass"] is True
    assert M.representation_check(R6, R, X, D0, base, None)["pass"] is False


def test_needs_h4_is_decided_with_h_and_h2_only(M, ctx, public):
    """La decisión de correr h/4 no depende de h/4 ni de la corrida lineal: cmd_run puede tomarla antes de correrlas."""
    S = public["base"]["S_triggers"]
    h2 = _with_S(public["convergencia"], [S[0] * (1 + 7e-5), S[1] * (1 - 7e-5), S[2]])
    runs = _runs(public, convergencia=h2)
    full = {**runs, "convergencia_h4": public["convergencia"]}
    bare = {k: v for k, v in runs.items() if k != "amplitudes_lineales"}
    flags = [M.additional_gates(ctx["R6"], ctx["R"], ctx["X"], D0, _load(r))["needs_h4"] for r in (runs, full, bare)]
    assert flags == [True, True, True]


def test_new_gates_never_change_a_letter_other_than_to_indeterminate(M, ctx, public):
    """Propiedad: con perturbaciones al azar de h/2, de h/4, del fin de la refinada y de la corrida lineal, la letra con
    las puertas del 18-dic es la de la regla de R6 o INDETERMINADO, nunca otra. La base queda fija para que los controles
    de R6 sigan valiendo. Mutante: el de adoptar h/4, arriba."""
    rng = random.Random(18)
    S = public["base"]["S_triggers"]
    seen = set()
    for _ in range(60):
        f = [1 + rng.choice([0.0, 1e-6, 5e-5, 9e-5, 2e-4]) * rng.choice([-1, 1]) for _ in range(3)]
        g = [1 + rng.choice([0.0, 1e-7, 5e-5, 2e-4]) * rng.choice([-1, 1]) for _ in range(3)]
        h2 = _with_S(public["convergencia"], [x * y for x, y in zip(S, f)])
        h4 = _with_S(public["convergencia"], [x * y for x, y in zip(h2["S_triggers"], g)])
        h2["finished"] = rng.random() > 0.2
        lin = public["amplitudes_lineales"]
        if rng.random() < 0.2:
            lin = _with_S(lin, [x * (1 + 1e-3) for x in lin["S_triggers"]])
        runs = _runs(public, convergencia=h2, convergencia_h4=h4, amplitudes_lineales=lin)
        cell = _cell(M, ctx, runs)
        r6 = _r6_only(ctx, runs)["letter"]
        assert cell["letter"] in (r6, "INDETERMINADO")
        seen.add((r6, cell["letter"]))
    assert ("A", "A") in seen and ("A", "INDETERMINADO") in seen          # los dos caminos se recorren


def test_run_runs_h4_only_where_ambiguous_without_running_any_law(M, public, tmp_path, monkeypatch):
    """cmd_run con una preinscripción sintética en un directorio aparte y el instrumento sustituido por corridas de R6:
    la lineal se corre en todos los δ₀ y h/4 solo donde h y h/2 son ambiguos. Ninguna ley se corre de verdad, y el
    directorio real de corridas (con las del 19-dic, acta de continuación, §2) no cambia.
    Mutante: un cmd_run que corriera h/4 siempre dejaría el archivo también en los δ₀ sin ambigüedad."""
    real_runs = M.ROOT / "results" / "2026-12-02_blind_lambda" / "runs"

    def snapshot():
        return sorted((str(p.relative_to(real_runs)), p.read_bytes()) for p in real_runs.rglob("*.json")) if real_runs.exists() else []

    before = snapshot()
    draft = json.loads((M.DRAFT).read_text(encoding="utf-8"))
    out = tmp_path / "blind"
    out.mkdir()
    for name, p in (("OUTDIR", out), ("PREREG", out / "preregistration.json"), ("RUNS", out / "runs")):
        monkeypatch.setattr(M, name, p)
    M.PREREG.write_text(json.dumps({**draft, "status": "congelada"}, ensure_ascii=False), encoding="utf-8")
    ambiguous_d0 = 0.003
    calls = []

    def fake_run_cell(R6, d0, model, clock, base, base_clock, with_trajectory=False):
        rec = copy.deepcopy(public["base"])
        if clock.get("d_sigma_hat") == 2.5e-4 and d0 == ambiguous_d0:
            S = rec["S_triggers"]
            rec = _with_S(public["convergencia"], [S[0] * (1 + 7e-5), S[1] * (1 - 7e-5), S[2]])
        calls.append((d0, json.dumps(model, sort_keys=True), json.dumps(clock, sort_keys=True)))
        return rec

    monkeypatch.setattr(M, "run_cell", fake_run_cell)
    M.cmd_run()
    files = sorted(p.name for p in (out / "runs" / "cadena").glob("*.json"))
    assert [f for f in files if "convergencia_h4" in f] == [f"d{ambiguous_d0}_convergencia_h4.json"]
    assert sum("amplitudes_lineales" in f for f in files) == 3
    assert snapshot() == before


def test_freeze_requires_the_independent_integrator_check(M, tmp_path, monkeypatch):
    """Sin la comprobación del integrador, o con all_pass falso, prereg no puede congelar. Mutante: un freeze_blockers que
    no la mirara no tendría este bloqueo."""
    assert not any("integrador independiente" in b for b in M.freeze_blockers())
    monkeypatch.setattr(M, "INTEGRATOR_CHECK", tmp_path / "no_existe.json")
    assert any("integrador independiente" in b for b in M.freeze_blockers())
    doc = json.loads((M.ROOT / "results" / "2026-12-18_t_casc_1_integrador" / "integrator_check.json").read_text(encoding="utf-8"))
    (tmp_path / "falla.json").write_text(json.dumps({**doc, "all_pass": False}), encoding="utf-8")
    monkeypatch.setattr(M, "INTEGRATOR_CHECK", tmp_path / "falla.json")
    assert any("integrador independiente" in b for b in M.freeze_blockers())


def test_r6_historical_results_are_locked_by_the_manifest_mutant_one_byte(M, tmp_path, monkeypatch):
    """La huella de los resultados históricos de la ronda 2 de R6 está en el borrador. En una copia aparte con las mismas
    rutas relativas, la huella es la misma; con un byte cambiado en una corrida (mutante), ya no, y el borrador
    regenerado dejaría de ser el aprobado."""
    draft = json.loads(M.DRAFT.read_text(encoding="utf-8"))
    assert draft["r6_reference"]["runs_manifest"] == M.r6_runs_manifest()
    copy_dir = tmp_path / R6_DIR.relative_to(REPO)
    (copy_dir / "runs").mkdir(parents=True)
    for p in [R6_DIR / "preregistration.json", R6_DIR / "analysis.json"] + sorted((R6_DIR / "runs").glob("*.json")):
        (copy_dir / p.relative_to(R6_DIR)).write_bytes(p.read_bytes())
    monkeypatch.setattr(M, "R6_DIR", copy_dir)
    monkeypatch.setattr(M, "ROOT", tmp_path)
    assert M.r6_runs_manifest() == draft["r6_reference"]["runs_manifest"]
    victim = copy_dir / "runs" / f"d{D0}_base.json"
    victim.write_bytes(victim.read_bytes().replace(b'"steps": 131055', b'"steps": 131056', 1))
    assert M.r6_runs_manifest()["sha256"] != draft["r6_reference"]["runs_manifest"]["sha256"]
