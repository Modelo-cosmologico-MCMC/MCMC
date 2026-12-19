#!/usr/bin/env python
"""T-CONV-2: las once salidas que el acta del autor del 19-dic (§1) pide publicar aparte, sin letra.

Las definiciones están en docs/t_conv_2_salidas_sin_letra_2026-12-19.md. Se escribieron después de congelar y antes de
correr ningún brazo.

    python scripts/t_conv_2_descriptive.py   # escribe descriptive_2026_12_19.json y .md; falla cerrado sin corridas
    python scripts/t_conv_2_descriptive.py --render-only   # reescribe solo la vista .md desde el JSON

No da letra ni cambia ninguna puerta: la letra sale solo de `python scripts/run_crossing_routes.py analyze`.

N1 (posición respecto a S = 1 y S = 1.001) y N3 (rigidez de Florencia) necesitan la trayectoria, que las corridas no
guardan. Cada configuración se rehace con su paso adoptado y la misma llamada que `run`. Una configuración cuya
extracción rehecha no coincide bit a bit con la fila guardada queda señalada y no publica N1 ni N3.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import crossing_routes as X  # noqa: E402
from core import florencia_rigidity as FR  # noqa: E402
from core.basal import T0_analytic  # noqa: E402
from core.primordial_tension import T0_exact, T0_series  # noqa: E402
from core.s_clock import ClockConfig, SClock  # noqa: E402

OUTDIR = ROOT / "results" / "2026-12-02_crossing_routes"
PREREG = OUTDIR / "preregistration.json"
RUNS = OUTDIR / "runs"
DECLARATION = ROOT / "docs" / "t_conv_2_salidas_sin_letra_2026-12-19.md"
OUT_JSON = OUTDIR / "descriptive_2026_12_19.json"
S_REFS = (1.0, 1.001)
SAME_TOL = 1e-12
DIAG = X.THETA_DIAGONAL

# N3: la forma B y, sin elegir ninguna, la familia K_β con β = −1 y β = 1 y el candidato del Basal normalizado (K(0) = 1).
FORMS = {
    "B": FR.form_B,
    "beta_-1": lambda th: FR.family_beta(th, -1.0),
    "beta_1": lambda th: FR.family_beta(th, 1.0),
    "basal": lambda th: math.sqrt(2.0) * FR.tilt_radial_projection(th),
}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def _np_default(o):
    """Escalares de numpy a los tipos de Python, con el mismo valor (o.item()). Corrección del 19-dic, tras la primera
    ejecución: la clasificación de Florencia deja un np.int64 en `coincide` y la normalización de `reproduces` fallaba con
    él, como el `run` congelado (docs/t_conv_2_resultados_2026-12-19.md, §2). No cambia ninguna definición."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------ funciones puras
def relation(x: float, ref: float, tol: float = SAME_TOL) -> str:
    return "en" if abs(x - ref) <= tol else ("antes" if x < ref else "después")


def first_last(crossings: list) -> dict:
    ups = [c for c in crossings if c["direction"] == "up"]
    if not crossings:
        return {"n": 0, "n_up": 0, "n_down": 0, "first": None, "last": None, "first_up": None}
    return {"n": len(crossings), "n_up": len(ups), "n_down": len(crossings) - len(ups), "first": crossings[0],
            "last": crossings[-1], "first_up": ups[0] if ups else None}


def position_vs_refs(S_c, refs=S_REFS):
    if S_c is None:
        return None
    return {f"{r:g}": {"dS": float(S_c - r), "relation": relation(S_c, r)} for r in refs}


def value_at(S, y, s_query):
    """y en s_query por interpolación lineal, en el primer tramo que lo contiene; None fuera del recorrido."""
    S, y = np.asarray(S, dtype=float), np.asarray(y, dtype=float)
    for i in range(len(S) - 1):
        a, b = S[i], S[i + 1]
        if min(a, b) <= s_query <= max(a, b):
            return float(y[i] if b == a else y[i] + (y[i + 1] - y[i]) * (s_query - a) / (b - a))
    return None


def side_at(S, theta, s_query) -> str:
    th = value_at(S, theta, s_query)
    if th is None:
        return "fuera del recorrido"
    return "Ep" if th >= DIAG else "Mp"


def slope_at_crossing(S, theta, S_c):
    """dθ/dS en el cruce S_c con las dos muestras que lo encierran. Usa la misma convención que X.crossings, así que el
    tramo es el de su interpolación."""
    S, th = np.asarray(S, dtype=float), np.asarray(theta, dtype=float)
    x = th - DIAG + 1e-12
    for i in range(len(x) - 1):
        a, b = x[i], x[i + 1]
        if a < 0.0 <= b or a >= 0.0 > b:
            s = S[i] if b == a else S[i] + (S[i + 1] - S[i]) * (-a) / (b - a)
            if abs(s - S_c) <= SAME_TOL * max(1.0, abs(S_c)):
                dS = S[i + 1] - S[i]
                return float((th[i + 1] - th[i]) / dS) if dS != 0 else None
    return None


def rigidity_at_crossing(dtheta_dS) -> dict:
    out = {}
    for name, fun in FORMS.items():
        k_theta = FR.crossing_slope(fun)
        out[name] = {"dK_dtheta": k_theta, "dK_dS": (k_theta * dtheta_dS if dtheta_dS is not None else None)}
    return out


def rigidity_at(S, theta, s_query):
    th = value_at(S, theta, s_query)
    if th is None:
        return None
    out = {}
    for name, fun in FORMS.items():
        k = float(fun(th))
        out[name] = {"K": k, "speed_factor": (abs(k) ** -0.5 if k < 0 else None)}
    return out


def tension_full(T0_over_law: float, delta0: float) -> dict:
    """N2: T₀ de la corrida (T0_over_law·c̄δ₀³) frente a la completa del paisaje por defecto y a la serie de PR-B."""
    T0 = T0_over_law * T0_analytic(delta0)
    exact, series = T0_exact(delta0), T0_series(delta0, 4)
    return {"T0": T0, "over_exact_default": T0 / exact, "over_series_prb": T0 / series,
            "series_truncation_rel_error": abs(series - exact) / exact}


def _same(a, b) -> bool:
    """Igualdad exacta tras normalizar como el JSON de las corridas (tuplas → listas), con NaN igual a NaN."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def reproduces(row: dict, ex: dict) -> bool:
    """La corrida rehecha reproduce la fila: todos los campos de la extracción (cruces, θ, tensiones, identidad,
    diagnósticos) iguales a los guardados, bit a bit."""
    ex = json.loads(json.dumps(ex, ensure_ascii=False, default=_np_default))
    return all(k in row and _same(ex[k], row[k]) for k in ex)


def rerun_config(delta0: float, kw: dict, factor: float) -> dict:
    """La misma llamada que `cmd_run` de scripts/run_crossing_routes.py, con el paso × factor."""
    base = ClockConfig().d_sigma_hat
    out = SClock(ClockConfig(delta0=delta0, d_sigma_hat=base * factor, **kw)).run()
    return {"extract": X.extract(out), "S": out["trajectory"]["clock"], "theta": out["trajectory"]["theta"]}


def describe(arm: str, row: dict, rr: dict | None) -> dict:
    fl = first_last(row["crossings"])
    up = fl["first_up"]["S"] if fl["first_up"] else None
    runs_after = [r for r in row["angular"]["decreasing_runs_S"] if up is not None and r[0] >= up]
    rec = {"arm": arm, "delta0": row["delta0"], "scale": row["scale"], "adopted": row["resolution"]["adopted"],
           "resolution_ok": row["resolution"]["ok"], "resolution_outcome": row["resolution"]["outcome"],
           "existence": {"crossed_up": up is not None, "n_up": fl["n_up"], "n_down": fl["n_down"],
                         "detectors_agree": row["detectors_agree"]},
           "first_last": fl, "angular": row["angular"], "persistence": row["persistence"],
           "retrocesos": {"n_down": fl["n_down"], "decreasing_runs_after_first_up": runs_after,
                          "drop_after_max": row["angular"]["drop_after_max"]},
           "tension": {**row["tension"], **tension_full(row["T0_over_law"], row["delta0"])},
           "work_balance": {k: row["tension"][k] for k in ("W_J_over_T0", "W_conv_over_T0", "W_tilt_over_T0", "work_over_T0",
                                                          "residual_over_T0")} | {"identity_max_abs_diff": row["identity_max_abs_diff"]},
           "florencia_classification": row["florencia"]}
    if rr is None:
        return rec
    rec["reproduces"] = reproduces(row, rr["extract"])
    if not rec["reproduces"]:
        return rec
    S, th = rr["S"], rr["theta"]
    rec["position"] = {"first_up": position_vs_refs(up), "last": position_vs_refs(fl["last"]["S"] if fl["last"] else None),
                       "side": {f"{r:g}": side_at(S, th, r) for r in S_REFS}, "S_end": float(S[-1])}
    rec["rigidity"] = {"at_crossings": [crossing_entry(S, th, c) for c in row["crossings"]],
                       "at_refs": {f"{r:g}": rigidity_at(S, th, r) for r in S_REFS}}
    return rec


def crossing_entry(S, theta, c: dict) -> dict:
    d = slope_at_crossing(S, theta, c["S"])
    return {"S": c["S"], "direction": c["direction"], "dtheta_dS": d, "forms": rigidity_at_crossing(d)}


def first_up_entry(rec: dict):
    return next((c for c in rec["rigidity"]["at_crossings"] if c["direction"] == "up"), None)


def _rng(vals):
    v = [x for x in vals if x is not None]
    return [min(v), max(v)] if v else None


def summarize(recs: list) -> dict:
    """Resumen de un brazo, sin letra, con una tabla por δ₀ (dependencia con la imperfección inicial)."""
    def block(rs):
        crossing = [r for r in rs if r["existence"]["crossed_up"]]
        rep = [r for r in rs if r.get("reproduces") and "position" in r]
        outcomes = {}
        for r in rs:
            outcomes[r["resolution_outcome"]] = outcomes.get(r["resolution_outcome"], 0) + 1
        first_up = [e for e in (first_up_entry(r) for r in rep if r["existence"]["crossed_up"]) if e is not None]
        return {
            "configurations": len(rs),
            "existence": {"crossing_up": len(crossing), "with_down_crossings": sum(r["first_last"]["n_down"] > 0 for r in rs),
                          "detector_disagreements": sum(not r["existence"]["detectors_agree"] for r in rs)},
            "first_up_S_range": _rng([r["first_last"]["first_up"]["S"] for r in crossing]),
            "last_crossing_S_range": _rng([r["first_last"]["last"]["S"] for r in rs if r["first_last"]["last"]]),
            "crossing_scales": sorted({r["scale"] for r in crossing}),
            "position": {f"{ref:g}": {rel: sum(1 for r in rep if r["position"]["first_up"]
                                               and r["position"]["first_up"][f"{ref:g}"]["relation"] == rel)
                                      for rel in ("antes", "en", "después")} for ref in S_REFS},
            "side": {f"{ref:g}": {s: sum(1 for r in rep if r["position"]["side"][f"{ref:g}"] == s)
                                  for s in ("Mp", "Ep", "fuera del recorrido")} for ref in S_REFS},
            "angular": {"theta_monotone": sum(r["angular"]["theta_monotone"] for r in rs),
                        "clock_monotone": sum(r["angular"]["clock_monotone"] for r in rs),
                        "total_decrease_range": _rng([r["angular"]["total_decrease"] for r in rs])},
            "persistence": {"ends_on_Ep_side": sum(r["persistence"]["ends_on_Ep_side"] for r in rs),
                            "S_length_above_range": _rng([r["persistence"]["S_length_above"] for r in crossing])},
            "retrocesos": {"configurations_with_returns": sum(r["retrocesos"]["n_down"] > 0 for r in rs),
                           "down_crossings": sum(r["retrocesos"]["n_down"] for r in rs),
                           "with_decreasing_runs_after_first_up": sum(bool(r["retrocesos"]["decreasing_runs_after_first_up"]) for r in rs)},
            "tension": {"over_exact_default_minus_1": _rng([r["tension"]["over_exact_default"] - 1.0 for r in rs]),
                        "over_series_prb_minus_1": _rng([r["tension"]["over_series_prb"] - 1.0 for r in rs]),
                        "over_law_minus_1": _rng([r["tension"]["T0_over_law"] - 1.0 for r in rs])},
            "work_balance": {"work_over_T0": _rng([r["work_balance"]["work_over_T0"] for r in rs]),
                             "residual_over_T0": _rng([r["work_balance"]["residual_over_T0"] for r in rs]),
                             "identity_max_abs_diff": _rng([r["work_balance"]["identity_max_abs_diff"] for r in rs])},
            "robustness": {"resolution_outcomes": outcomes, "unresolved": sum(not r["resolution_ok"] for r in rs),
                           "adopted_h4": sum(r["adopted"] == "h/4" for r in rs),
                           "not_reproduced": sum(r.get("reproduces") is False for r in rs)},
            "florencia": {"classification": {k: sum(r["florencia_classification"][k] for r in rs)
                                             for k in ("gamma_sign_changes", "theta_crossings", "coincide",
                                                       "gamma_without_theta", "theta_without_gamma")},
                          "dK_dS_at_first_up": {name: _rng([c["forms"][name]["dK_dS"] for c in first_up]) for name in FORMS},
                          "K_at_refs": {f"{ref:g}": {name: _rng([r["rigidity"]["at_refs"][f"{ref:g}"][name]["K"]
                                                                 for r in rep if r["rigidity"]["at_refs"][f"{ref:g}"]])
                                                     for name in FORMS} for ref in S_REFS}},
        }
    out = block(recs)
    out["by_delta0"] = {str(d0): block([r for r in recs if r["delta0"] == d0]) for d0 in sorted({r["delta0"] for r in recs})}
    return out


# ------------------------------------------------------------------ lectura y escritura
def load() -> tuple:
    if not PREREG.exists():
        raise SystemExit("FALLO CERRADO: falta la preinscripción congelada de T-CONV-2")
    pre, psha = json.loads(PREREG.read_text(encoding="utf-8")), _sha(PREREG)
    if pre.get("status") != "congelada":
        raise SystemExit("FALLO CERRADO: la preinscripción no está congelada")
    rows = {}
    for arm in X.ARMS_WITH_LETTER:
        rows[arm] = []
        for d0 in pre["declared"]["delta0_grid"]:
            p = RUNS / arm / f"d{d0}.json"
            if not p.exists():
                raise SystemExit(f"FALLO CERRADO: falta la corrida {arm}/{p.name}")
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec["preregistration_sha256"] != psha:
                raise SystemExit(f"FALLO CERRADO: {arm}/{p.name} se corrió con otra preinscripción")
            rows[arm] += rec["rows"]
    return pre, psha, rows


def render(doc: dict) -> str:
    L = ["# T-CONV-2 — Salidas sin letra (acta del 19-dic, §1)", "",
         f"Preinscripción `{doc['preregistration_sha256']}`; definiciones en `{doc['declaration']['file']}` "
         f"(`{doc['declaration']['sha256'][:8]}…`, escritas antes de correr). Sin letra: la letra está en `analysis.json`.", ""]
    for arm, s in doc["by_arm"].items():
        L += [f"## Brazo {arm}", "",
              "| Salida | Valor |", "|---|---|",
              f"| Configuraciones | {s['configurations']} |",
              f"| Cruzan hacia arriba | {s['existence']['crossing_up']} (con cruces hacia abajo: {s['existence']['with_down_crossings']}) |",
              f"| S del primer cruce (rango) | {s['first_up_S_range']} |",
              f"| S del último cruce (rango) | {s['last_crossing_S_range']} |",
              f"| Primer cruce frente a S = 1 | {s['position']['1']} |",
              f"| Primer cruce frente a S = 1.001 | {s['position']['1.001']} |",
              f"| Lado en S = 1 / S = 1.001 | {s['side']['1']} / {s['side']['1.001']} |",
              f"| θ monótona / reloj monótono | {s['angular']['theta_monotone']} / {s['angular']['clock_monotone']} |",
              f"| Terminan del lado de Ep | {s['persistence']['ends_on_Ep_side']} |",
              f"| Retrocesos (configuraciones, cruces hacia abajo) | {s['retrocesos']['configurations_with_returns']}, {s['retrocesos']['down_crossings']} |",
              f"| T₀/T₀ completa por defecto − 1 | {s['tension']['over_exact_default_minus_1']} |",
              f"| T₀/serie de PR-B − 1 | {s['tension']['over_series_prb_minus_1']} |",
              f"| Trabajo/T₀ y residual | {s['work_balance']['work_over_T0']}, {s['work_balance']['residual_over_T0']} |",
              f"| Robustez | {s['robustness']} |",
              f"| Florencia (clasificación) | {s['florencia']['classification']} |",
              f"| dK/dS en el primer cruce (B, β=−1, β=1, Basal) | {s['florencia']['dK_dS_at_first_up']} |", "",
              "Por δ₀ (dependencia con la imperfección inicial):", "",
              "| δ₀ | Cruzan | Escalas que cruzan | S del primer cruce |", "|---|---|---|---|"]
        for d0, b in s["by_delta0"].items():
            L.append(f"| {d0} | {b['existence']['crossing_up']}/{b['configurations']} | {b['crossing_scales']} | {b['first_up_S_range']} |")
        L.append("")
    return "\n".join(L) + "\n"


def normalized(doc: dict) -> dict:
    """El documento con los escalares de numpy convertidos a su valor, como queda en el JSON."""
    return json.loads(json.dumps(doc, ensure_ascii=False, default=_np_default))


def render_only() -> int:
    """Reescribe la vista .md desde el JSON ya escrito, sin rehacer ninguna corrida (19-dic: la primera vista mostraba
    los flotantes de numpy como «np.float64(…)»; los valores del JSON no cambian)."""
    if not OUT_JSON.exists():
        raise SystemExit(f"FALLO CERRADO: falta {_rel(OUT_JSON)}")
    OUT_JSON.with_suffix(".md").write_text(render(json.loads(OUT_JSON.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"vista reescrita desde {_rel(OUT_JSON)}, sin rehacer corridas")
    return 0


def main(argv=None) -> int:
    if "--render-only" in (sys.argv[1:] if argv is None else argv):
        return render_only()
    pre, psha, rows = load()
    by_arm, configs = {}, {}
    for arm, rs in rows.items():
        A = pre["declared"]["arms"][arm]
        recs = []
        for row in rs:
            kw = X.arm_clock_kwargs(arm, row["scale"], A["fixed"].get("angular_A"))
            factor = X.QUARTER_STEP_FACTOR if row["resolution"]["adopted"] == "h/4" else 1.0
            recs.append(describe(arm, row, rerun_config(row["delta0"], kw, factor)))
        by_arm[arm] = summarize(recs)
        configs[arm] = recs
    doc = {"test_id": "T-CONV-2", "what": "salidas sin letra del acta del 19-dic, §1", "preregistration_sha256": psha,
           "declaration": {"file": _rel(DECLARATION), "sha256": _sha(DECLARATION)}, "code_commit": _git_head(),
           "written_utc": datetime.now(timezone.utc).isoformat(), "S_refs": list(S_REFS),
           "rigidity_forms": {name: FR.crossing_slope(fun) for name, fun in FORMS.items()},
           "by_arm": by_arm, "configurations": configs}
    doc = normalized(doc)
    OUT_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    OUT_JSON.with_suffix(".md").write_text(render(doc), encoding="utf-8")
    nrep = sum(r.get("reproduces") is False for rs in configs.values() for r in rs)
    print(f"salidas sin letra: {_rel(OUT_JSON)}; configuraciones que no se reproducen: {nrep}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
