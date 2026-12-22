#!/usr/bin/env python
"""T-CONV-2-R2: los brazos b y c con integradores independientes, adaptativos y rígidos, y detección de eventos (acta de
continuación del autor del 19-dic, §1; docs/t_conv_2_r2_plan_2026-12-19.md, §3c).

Posterior y no ciega, sin letra. No toca la preinscripción congelada (06467813…), sus corridas ni su análisis. La
dinámica es la de core/crossing_independent.py, que no usa el reloj del repositorio. Lee los resultados publicados solo
para compararse con ellos.

    python scripts/t_conv_2_r2_integrators.py    # results/2026-12-22_t_conv_2_r2_integrators/comparison.json y .md

1. Las 150 configuraciones de b y c, con DOP853, LSODA, Radau y BDF: el final, los cruces y el S de cada uno, frente al
   reloj del repositorio (la corrida adoptada en las válidas; la de paso más fino de R2 en las demás).
2. Los umbrales de cada brazo y δ₀, y un barrido continuo de la escala hasta 20, el máximo de la malla congelada.
3. Exploratorio, fuera de la malla congelada: el techo del S del primer cruce para δ₀ menores.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import crossing_independent as C  # noqa: E402

OUTDIR = ROOT / "results" / "2026-12-22_t_conv_2_r2_integrators"
DESCRIPTIVE = ROOT / "results" / "2026-12-02_crossing_routes" / "descriptive_2026_12_19.json"
R2_RUN = ROOT / "results" / "2026-12-19_t_conv_2_r2_run" / "run.json"
DELTA0 = (0.003, 0.01, 0.0554)
WINDOW = (0.95, 1.05)
SCALE_MAX, N_SCAN = 20.0, 200
EXTRA_DELTA0 = (2e-4, 5e-4, 1e-3, 1.5e-3, 2e-3)
D_SIGMA_HAT = 5e-4                                # el paso h del reloj, para comparar el σ de la divergencia


def published() -> list:
    """Las 150 configuraciones de b y c, con lo que publican T-CONV-2 (las válidas) y R2 (las demás)."""
    r2 = {(c["arm"], c["delta0"], c["scale"]): c for c in json.loads(R2_RUN.read_text(encoding="utf-8"))["cases"]}
    out = []
    for arm in ("b", "c"):
        for c in json.loads(DESCRIPTIVE.read_text(encoding="utf-8"))["configurations"][arm]:
            row = {"arm": arm, "delta0": c["delta0"], "scale": c["scale"], "valid": bool(c["resolution_ok"])}
            if row["valid"]:
                up = c["first_last"]["first_up"]
                row |= {"S_first_up": None if up is None else up["S"], "S_end": c["position"]["S_end"]}
            else:
                last = r2[(arm, c["delta0"], c["scale"])]["runs"][-1]
                row |= {"S_first_up": last["S_first_up"], "S_end": last["S_end"], "cause": r2[(arm, c["delta0"], c["scale"])]["cause"]}
                if last["diverged"]:
                    row["s_divergence"] = last["steps"] * last["step_factor"] * D_SIGMA_HAT
            out.append(row)
    return out


def compare(row: dict) -> dict:
    runs = {m: C.integrate(row["arm"], row["delta0"], row["scale"], method=m) for m in C.METHODS}
    ref = runs[C.METHODS[0]]
    kinds = {(r["outcome"], len(r["S_ups"]), len(r["S_downs"])) for r in runs.values()}
    ups = [r["S_ups"][0] for r in runs.values() if r["S_ups"]]
    out = dict(row, outcome=ref["outcome"], n_up=len(ref["S_ups"]), n_down=len(ref["S_downs"]), modes=ref["modes"],
               S_first_up_independent=ref["S_ups"][0] if ref["S_ups"] else None,
               S_last_down_independent=ref["S_downs"][-1] if ref["S_downs"] else None,
               S_end_independent=ref["S_end"] if ref["outcome"] != "divergencia" else None, s_end=ref["s_end"],
               methods_agree=len(kinds) == 1, method_spread=(max(ups) - min(ups)) if ups else None,
               closure=max((r["closure"] for r in runs.values() if r["closure"] is not None), default=None),
               nfev={m: r["nfev"] for m, r in runs.items()})
    if ref["outcome"].startswith("punto fijo"):
        out["f_closed_form"] = C.boundary_fixed_point(row["delta0"], row["scale"])["f"]
    return out


def scan(arm: str, delta0: float) -> dict:
    th = C.crossing_threshold(arm, delta0, hi=SCALE_MAX)
    scales = np.exp(np.linspace(math.log(th["scale"] * (1 + 1e-9)), math.log(SCALE_MAX), N_SCAN))
    rs = [C.integrate(arm, delta0, float(s)) for s in scales]
    ups = np.array([r["S_ups"][0] for r in rs])
    downs = [r["S_downs"][-1] for r in rs if r["S_downs"]]
    out = {"arm": arm, "delta0": delta0, "scale_threshold": th["scale"], "S_first_up_max": th["S_first_up"],
           "n_scan": N_SCAN, "monotone_decreasing": bool(np.all(np.diff(ups) < 0)), "S_first_up_at_max_scale": float(ups[-1]),
           "in_window": int(np.sum((ups >= WINDOW[0]) & (ups <= WINDOW[1]))), "S_last_down_range": [min(downs), max(downs)],
           "outcomes": {k: sum(r["outcome"] == k for r in rs) for k in sorted({r["outcome"] for r in rs})}}
    if arm == "b":
        out["fixed_point_below_stop_from"] = C.boundary_threshold(delta0)
    else:
        out["divergence_from"] = C.divergence_threshold(delta0, hi=SCALE_MAX)
    return out


def ceiling(arm: str, delta0: float) -> dict:
    """Exploratorio: el techo del S del primer cruce y, si supera 0.95, la banda de escalas que lo da en la ventana."""
    th = C.crossing_threshold(arm, delta0, hi=SCALE_MAX)
    out = {"arm": arm, "delta0": delta0, "scale_threshold": th["scale"], "S_first_up_max": th["S_first_up"],
           "gap_over_sqrt_delta0": (1.0 - th["S_first_up"]) / math.sqrt(delta0), "band": None}
    if th["S_first_up"] > WINDOW[0]:
        lo, hi = th["scale"], SCALE_MAX
        while hi / lo - 1.0 > 1e-7:
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if C.integrate(arm, delta0, mid)["S_ups"][0] >= WINDOW[0] else (lo, mid)
        r = C.integrate(arm, delta0, lo)
        out["band"] = {"scale_max": lo, "relative_width": lo / th["scale"] - 1.0, "S_first_up": r["S_ups"][0],
                       "S_return": r["S_downs"][-1], "outcome": r["outcome"]}
    return out


def summarize(rows: list) -> dict:
    tally = {}
    for r in rows:
        key = f"{r['arm']} | {'válida' if r['valid'] else r['cause']} | {r['outcome']} | cruces {r['n_up']}"
        tally[key] = tally.get(key, 0) + 1
    diff = [(abs(r["S_first_up"] - r["S_first_up_independent"]), r) for r in rows
            if r["S_first_up"] is not None and r["S_first_up_independent"] is not None]
    worst = max(diff, key=lambda t: t[0])
    fixed = [r for r in rows if "f_closed_form" in r]
    return {"tally": dict(sorted(tally.items())), "methods_agree": all(r["methods_agree"] for r in rows),
            "crossing_agrees_with_clock": all((r["S_first_up"] is None) == (r["S_first_up_independent"] is None) for r in rows),
            "max_method_spread": max(r["method_spread"] for r in rows if r["method_spread"] is not None),
            "max_closure": max(r["closure"] for r in rows if r["closure"] is not None),
            "n_crossing": len(diff), "max_diff_with_clock": worst[0],
            "max_diff_case": {k: worst[1][k] for k in ("arm", "delta0", "scale", "valid")},
            "n_boundary_fixed_points": len(fixed),
            "max_diff_fixed_point_vs_closed_form": max(abs(r["S_end_independent"] - r["f_closed_form"]) for r in fixed),
            "max_diff_clock_stall_vs_closed_form": max(abs(r["S_end"] - r["f_closed_form"]) for r in fixed),
            "max_diff_divergence_s": max(abs(r["s_divergence"] - r["s_end"]) for r in rows if "s_divergence" in r),
            "first_crossings_in_window": sum(1 for _, r in diff if WINDOW[0] <= r["S_first_up_independent"] <= WINDOW[1]),
            "max_first_crossing": max(r["S_first_up_independent"] for _, r in diff)}


def render(doc: dict) -> str:
    s = doc["summary"]
    L = ["# T-CONV-2-R2 — integradores independientes (sin letra)", "", f"Commit `{doc['code_commit'][:7]}`.", "",
         "## Las 150 configuraciones de b y c", "", "| Brazo, estado en T-CONV-2, final y cruces hacia arriba | n |", "|---|---|"]
    L += [f"| {k.replace(' | ', ', ')} | {v} |" for k, v in s["tally"].items()]
    L += ["", f"- Los cuatro métodos coinciden en el final y en el número de cruces: {'sí' if s['methods_agree'] else 'NO'}.",
          f"- Coinciden con el reloj en si cruza o no: {'sí' if s['crossing_agrees_with_clock'] else 'NO'}.",
          f"- S del primer cruce, dispersión máxima entre métodos: {s['max_method_spread']:.1e}; diferencia máxima con el "
          f"reloj: {s['max_diff_with_clock']:.1e} ({s['max_diff_case']}).",
          f"- Puntos fijos en la frontera: {s['n_boundary_fixed_points']}; diferencia máxima de S con la forma cerrada, "
          f"{s['max_diff_fixed_point_vs_closed_form']:.1e} (independiente) y {s['max_diff_clock_stall_vs_closed_form']:.1e} (reloj).",
          f"- σ de la divergencia, diferencia máxima con R2 (h/16): {s['max_diff_divergence_s']:.1e} en σ̂.",
          f"- Cierre del balance de entropía: {s['max_closure']:.1e}.",
          f"- Primeros cruces en la ventana: {s['first_crossings_in_window']}; el más tardío, S = {s['max_first_crossing']:.4f}.", "",
          "## Barrido continuo de la escala", "",
          "| Brazo | δ₀ | Cruza desde | Techo del S del primer cruce | Decreciente | En la ventana | Último regreso a Mp | Umbral siguiente |",
          "|---|---|---|---|---|---|---|---|"]
    for r in doc["scan"]:
        nxt = (f"punto fijo por debajo de la parada desde {r['fixed_point_below_stop_from']:.4f}" if r["arm"] == "b" else
               f"divergencia desde {r['divergence_from']:.4f}")
        L.append(f"| {r['arm']} | {r['delta0']} | {r['scale_threshold']:.5f} | {r['S_first_up_max']:.5f} | "
                 f"{'sí' if r['monotone_decreasing'] else 'NO'} | {r['in_window']} | {r['S_last_down_range'][0]:.4f}–"
                 f"{r['S_last_down_range'][1]:.4f} | {nxt} |")
    L += ["", "## Exploratorio: δ₀ menores que los de la malla congelada", "",
          "| Brazo | δ₀ | Cruza desde | Techo del S del primer cruce | (1 − S)/√δ₀ | Banda de escalas con el cruce en la ventana |",
          "|---|---|---|---|---|---|"]
    for r in doc["ceiling"]:
        b = r["band"]
        L.append(f"| {r['arm']} | {r['delta0']:g} | {r['scale_threshold']:.5f} | {r['S_first_up_max']:.5f} | "
                 f"{r['gap_over_sqrt_delta0']:.3f} | " + ("ninguna |" if b is None else
                 f"{100 * b['relative_width']:.1f} %; en su borde cruza en {b['S_first_up']:.4f} y vuelve en {b['S_return']:.4f} |"))
    return "\n".join(L) + "\n"


def main() -> int:
    t0 = time.time()
    rows = [compare(r) for r in published()]
    print(f"150 configuraciones en {time.time() - t0:.0f} s", flush=True)
    doc = {"what": "T-CONV-2-R2, integradores independientes de b y c; posterior y no ciega, sin letra",
           "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
           "methods": list(C.METHODS), "rtol": 1e-10, "window": list(WINDOW), "summary": summarize(rows),
           "scan": [scan(a, d) for a in ("b", "c") for d in DELTA0],
           "ceiling": [ceiling(a, d) for a in ("b", "c") for d in EXTRA_DELTA0], "configurations": rows}
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "comparison.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (OUTDIR / "comparison.md").write_text(render(doc), encoding="utf-8")
    print(render(doc), f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
