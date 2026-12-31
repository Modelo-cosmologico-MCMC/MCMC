#!/usr/bin/env python
"""T-CONV-2-R2, piloto: convergencia numérica de tres configuraciones sin resolver de T-CONV-2 (acta de continuación del
autor del 19-dic, §1; docs/t_conv_2_r2_plan_2026-12-19.md).

Ronda expresamente posterior y no ciega: los resultados de T-CONV-2 ya se conocen. No da letra, no toca la preinscripción
congelada (06467813…), sus corridas ni su análisis, y no cambia ninguna regla. Usa el reloj del repositorio
(core/s_clock.py) con la misma llamada que `run` (scripts/run_crossing_routes.py), cambiando solo el paso y el
presupuesto de pasos.

    python scripts/t_conv_2_r2_pilot.py              # escribe results/2026-12-19_t_conv_2_r2_pilot/pilot.json y .md
    python scripts/t_conv_2_r2_pilot.py --relabel    # rehace solo las lecturas y la vista, sin correr nada

Las tres configuraciones son una por cada causa de fallo de T-CONV-2:
- b, δ₀ = 0.003, |J| = 3.16228: termina, pero la identidad de la Monotonía falla la puerta de 1e-6. Se prueba una
  escalera de pasos, de h a h/16.
- b, δ₀ = 0.0554, |J| = 1.07828: agota max_steps (400 000). Se prueban presupuestos de pasos mayores con h. Si S se
  queda en el mismo valor y el trabajo crece con los pasos, la trayectoria no está a falta de pasos.
- c, δ₀ = 0.003, κ̂ = 7.36806: diverge numéricamente con h y h/2. Se prueban h/8 y h/16: si diverge en el mismo σ de la
  trayectoria, la divergencia es de la dinámica y no del paso.

Dos cambios después de la primera ejecución del piloto, que es no ciego: el escalón h/32 de la primera configuración
(solo h/16 pasaba la puerta, y la convergencia necesita dos pasos válidos), y medir el «mismo punto» de la divergencia
en σ y no en el S del primer cruce. El presupuesto mayor de la segunda configuración baja de 3 200 000 a 1 600 000
pasos, que basta para ver la parada.

CORRECCIÓN DEL 22-DIC. La primera versión llamaba «circulación estacionaria» a la parada de la segunda configuración y
decía que la trayectoria gira. Es falso: J∇V ⊥ ∇V y V baja siempre en el interior, así que no puede haber un giro
sostenido. La trayectoria acaba en un punto fijo de la frontera θ = 0 (core/crossing_independent.py), y la lectura lo
comprueba ahora con su forma cerrada. Las corridas no cambian; solo la lectura.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import crossing_routes as X  # noqa: E402
from core.crossing_independent import boundary_fixed_point  # noqa: E402
from core.s_clock import ClockConfig, SClock  # noqa: E402

OUTDIR = ROOT / "results" / "2026-12-19_t_conv_2_r2_pilot"
TOL_IDENTITY = 1e-6        # la puerta de la preinscripción congelada (rules.tol_identity)
CONVERGED_REL = 1e-4       # el S del primer cruce cambia menos que esto entre los dos pasos más finos (declarado)
SAME_POINT_REL = 1e-2      # la divergencia ocurre en el mismo σ con todos los pasos (declarado tras el primer piloto)
FIXED_POINT_ABS = 1e-6     # S parado frente al f* de la forma cerrada del punto fijo en θ = 0 (declarado el 22-dic)

PLAN = [
    {"cause": "identidad de la Monotonía", "arm": "b", "delta0": 0.003, "scale": 3.16228,
     "ladder": [{"step_factor": f, "max_steps": 4_000_000} for f in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)]},
    {"cause": "max_steps agotado", "arm": "b", "delta0": 0.0554, "scale": 1.07828,
     "ladder": [{"step_factor": 1.0, "max_steps": m} for m in (400_000, 1_600_000)]},
    {"cause": "divergencia numérica", "arm": "c", "delta0": 0.003, "scale": 7.36806,
     "ladder": [{"step_factor": f, "max_steps": 4_000_000} for f in (1.0, 0.5, 0.125, 0.0625)]},
]


def run_one(arm: str, delta0: float, scale: float, step_factor: float, max_steps: int) -> dict:
    base = ClockConfig().d_sigma_hat
    kw = X.arm_clock_kwargs(arm, scale, None)
    t0 = time.time()
    out = SClock(ClockConfig(delta0=delta0, d_sigma_hat=base * step_factor, max_steps=max_steps, **kw)).run()
    ex = X.extract(out)
    S = out["trajectory"]["clock"]
    return {"step_factor": step_factor, "max_steps": max_steps, "seconds": round(time.time() - t0, 2),
            "steps": out.get("steps"), "finished": bool(ex["finished"]), "diverged": bool(ex["diverged"]),
            "stop_reason": ex["stop_reason"], "S_end": float(S[-1]), "S_first_up": ex["S_first_up"],
            "n_crossings": len(ex["crossings"]), "returns": ex["returns"],
            "identity_max_abs_diff": float(ex["identity_max_abs_diff"]),
            "identity_passes": bool(ex["identity_max_abs_diff"] <= TOL_IDENTITY),
            "work_over_T0": float(ex["tension"]["work_over_T0"])}


def reading(case: dict, unresolved_label: str = "sin resolver en el piloto") -> dict:
    """Lectura sin letra de la escalera de una configuración."""
    rows = case["runs"]
    valid = [r for r in rows if r["finished"] and not r["diverged"] and r["identity_passes"]]
    ups = [r["S_first_up"] for r in valid if r["S_first_up"] is not None]
    converged = len(ups) >= 2 and abs(ups[-1] - ups[-2]) <= CONVERGED_REL * abs(ups[-1])
    diverged_all = all(r["diverged"] for r in rows)
    sig = [r["steps"] * r["step_factor"] for r in rows if r.get("steps")]      # σ de la divergencia, en unidades de h
    same_point = diverged_all and len(sig) == len(rows) and (max(sig) - min(sig)) <= SAME_POINT_REL * max(sig)
    budgets = [r for r in rows if not r["finished"] and not r["diverged"]]
    stalled = (len(budgets) >= 2 and len({r["step_factor"] for r in budgets}) == 1
               and max(r["S_end"] for r in budgets) - min(r["S_end"] for r in budgets) < 1e-9
               and all(b["work_over_T0"] > a["work_over_T0"] for a, b in pairwise(budgets)))
    f_star = (boundary_fixed_point(case["delta0"], case["scale"])["f"] if stalled and case.get("arm") == "b" else None)
    fixed = f_star is not None and abs(budgets[-1]["S_end"] - f_star) <= FIXED_POINT_ABS
    if valid and (converged or not ups):
        verdict = "resuelta en R2"
    elif diverged_all:
        verdict = "diverge con todos los pasos" + (" en el mismo punto: divergencia de la dinámica" if same_point else "")
    elif fixed:
        verdict = ("acaba en un punto fijo de la frontera θ = 0, por debajo de la parada: S se queda en el f* de la forma "
                   "cerrada y el trabajo crece con los pasos")
    elif stalled:
        verdict = ("no termina con ningún presupuesto: S se queda en el mismo valor por debajo de la parada y el trabajo "
                   "crece con los pasos")
    else:
        verdict = unresolved_label
    return {"verdict": verdict, "valid_runs": len(valid), "S_first_up_converged": converged, "stalled": stalled,
            "S_first_up_last": ups[-1] if ups else None,
            "in_window": (ups[-1] is not None and 0.95 <= ups[-1] <= 1.05) if ups else False}


def relabel() -> int:
    """Rehace las lecturas y la vista de pilot.json sin correr nada: las corridas no cambian."""
    path = OUTDIR / "pilot.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    for c in doc["cases"]:
        c["reading"] = reading(c)
    doc["relabelled"] = "2026-12-22: solo las lecturas (docs/t_conv_2_r2_plan_2026-12-19.md, §3c)"
    write(doc)
    return 0


def main(argv=None) -> int:
    if "--relabel" in (sys.argv[1:] if argv is None else argv):
        return relabel()
    cases = []
    for c in PLAN:
        runs = [run_one(c["arm"], c["delta0"], c["scale"], **step) for step in c["ladder"]]
        case = {k: c[k] for k in ("cause", "arm", "delta0", "scale")} | {"runs": runs}
        case["reading"] = reading(case)
        cases.append(case)
        print(f"{c['arm']} δ₀={c['delta0']} escala={c['scale']}: {case['reading']['verdict']}", flush=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    doc = {"what": "T-CONV-2-R2, piloto de convergencia, posterior y no ciego; sin letra", "code_commit": head,
           "written_utc": datetime.now(timezone.utc).isoformat(), "tol_identity": TOL_IDENTITY,
           "converged_rel": CONVERGED_REL, "cases": cases}
    write(doc)
    return 0


def write(doc: dict) -> None:
    cases = doc["cases"]
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "pilot.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    L = ["# T-CONV-2-R2 — piloto de convergencia (sin letra)", "", f"Commit `{doc['code_commit'][:7]}`.", ""]
    if "relabelled" in doc:
        L += ["Las lecturas se rehicieron el 22-dic; las corridas no cambian.", ""]
    for c in cases:
        L += [f"## Brazo {c['arm']}, δ₀ = {c['delta0']}, escala {c['scale']} ({c['cause']})", "",
              "| Paso | max_steps | Termina | Diverge | Identidad | S del primer cruce | S final | s |", "|---|---|---|---|---|---|---|---|"]
        for r in c["runs"]:
            L.append(f"| h×{r['step_factor']:g} | {r['max_steps']} | {r['finished']} | {r['diverged']} | "
                     f"{r['identity_max_abs_diff']:.2e} | {r['S_first_up']} | {r['S_end']:.6f} | {r['seconds']} |")
        L += ["", f"**Lectura.** {c['reading']['verdict']}.", ""]
    (OUTDIR / "pilot.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
