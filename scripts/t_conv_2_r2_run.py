#!/usr/bin/env python
"""T-CONV-2-R2, ronda completa: las 73 configuraciones sin resolver de T-CONV-2 con el método del plan
(docs/t_conv_2_r2_plan_2026-12-19.md, §3; acta de continuación del autor del 19-dic, §1).

Posterior y no ciega, sin letra. No toca la preinscripción congelada (06467813…), sus corridas ni su análisis. Usa el reloj
del repositorio con la misma llamada que `run` y la lectura de `scripts/t_conv_2_r2_pilot.py`.

    python scripts/t_conv_2_r2_run.py --shard 0/2    # una parte de las 73 (para correr en paralelo)
    python scripts/t_conv_2_r2_run.py --merge 2      # junta las partes en run.json y su vista
    python scripts/t_conv_2_r2_run.py --relabel      # rehace solo las lecturas y la vista de run.json, sin correr nada

La causa de cada configuración sale de su fila congelada, y cada causa tiene su escalera:
- diverge con h: h, h/2, h/8 y h/16 (si diverge en el mismo σ, la divergencia es de la dinámica);
- agota max_steps con h: 400 000 y 1 600 000 pasos con h (si S se queda igual y el trabajo crece, se compara con el
  punto fijo de la frontera θ = 0; hasta el 22-dic se leía, mal, como «circulación estacionaria»);
- termina con h pero falla la identidad o la validez de un paso refinado: escalera de h a h/32. Se para en cuanto dos
  pasos válidos dan el mismo primer cruce.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

RUNS = ROOT / "results" / "2026-12-02_crossing_routes" / "runs"
OUTDIR = ROOT / "results" / "2026-12-19_t_conv_2_r2_run"
UNRESOLVED = "sin resolver con la escalera de R2"
_spec = importlib.util.spec_from_file_location("t_conv_2_r2_pilot", ROOT / "scripts" / "t_conv_2_r2_pilot.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)


def unresolved() -> list:
    """Las configuraciones con la puerta de resolución fallida, con su causa según la fila congelada."""
    out = []
    for arm in ("b", "c"):
        for p in sorted(RUNS.glob(f"{arm}/d*.json")):
            for r in json.loads(p.read_text(encoding="utf-8"))["rows"]:
                if r["resolution"]["ok"]:
                    continue
                cause = ("divergencia" if r["diverged"] else "max_steps" if not r["finished"] else "identidad_o_refinada")
                out.append({"arm": arm, "delta0": r["delta0"], "scale": r["scale"], "cause": cause})
    return out


def ladder(cause: str) -> list:
    if cause == "divergencia":
        return [{"step_factor": f, "max_steps": 4_000_000} for f in (1.0, 0.5, 0.125, 0.0625)]
    if cause == "max_steps":
        return [{"step_factor": 1.0, "max_steps": m} for m in (400_000, 1_600_000)]
    return [{"step_factor": f, "max_steps": 4_000_000} for f in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)]


def run_case(c: dict) -> dict:
    runs = []
    for step in ladder(c["cause"]):
        runs.append(P.run_one(c["arm"], c["delta0"], c["scale"], **step))
        if c["cause"] == "identidad_o_refinada":
            valid = [r for r in runs if r["finished"] and not r["diverged"] and r["identity_passes"]]
            ups = [r["S_first_up"] for r in valid]
            if len(valid) >= 2 and (all(u is None for u in ups[-2:]) or
                                    (None not in ups[-2:] and abs(ups[-1] - ups[-2]) <= P.CONVERGED_REL * abs(ups[-1]))):
                break
    case = dict(c, runs=runs)
    case["reading"] = P.reading(case, unresolved_label=UNRESOLVED)
    return case


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", default=None)
    ap.add_argument("--merge", type=int, default=None)
    ap.add_argument("--relabel", action="store_true")
    a = ap.parse_args(argv)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if a.merge or a.relabel:
        old = json.loads((OUTDIR / "run.json").read_text(encoding="utf-8")) if a.relabel else None
        cases = old["cases"] if a.relabel else []
        for i in range(a.merge or 0):
            cases += json.loads((OUTDIR / f"shard_{i}.json").read_text(encoding="utf-8"))["cases"]
        cases.sort(key=lambda c: (c["arm"], c["delta0"], c["scale"]))
        for c in cases:                     # la lectura es pura: se rehace con la etiqueta de la ronda completa
            c["reading"] = P.reading(c, unresolved_label=UNRESOLVED)
        head = (old["code_commit"] if a.relabel else          # el commit de las corridas, que no cambian
                subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
        tally = {}
        for c in cases:
            key = (c["arm"], c["reading"]["verdict"].split(":")[0])
            tally[key] = tally.get(key, 0) + 1
        in_window = sum(1 for c in cases if c["reading"]["in_window"])
        doc = {"what": "T-CONV-2-R2, ronda completa, posterior y no ciega; sin letra", "code_commit": head,
               "n_cases": len(cases), "tally": {f"{k[0]}: {k[1]}": v for k, v in sorted(tally.items())},
               "resolved_first_crossings_in_window": in_window, "cases": cases}
        if a.relabel:
            doc["relabelled"] = "2026-12-22: solo las lecturas (docs/t_conv_2_r2_plan_2026-12-19.md, §3c)"
        (OUTDIR / "run.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        L = ["# T-CONV-2-R2 — ronda completa (sin letra)", "", f"Commit `{head[:7]}`; {len(cases)} configuraciones.", "",
             "| Brazo | Lectura | Configuraciones |", "|---|---|---|"]
        L += [f"| {k[0]} | {k[1]} | {v} |" for k, v in sorted(tally.items())]
        L += ["", f"Primeros cruces resueltos dentro de la ventana: {in_window}.", ""]
        if a.relabel:
            L += ["Las lecturas se rehicieron el 22-dic; las corridas no cambian.", ""]
        (OUTDIR / "run.md").write_text("\n".join(L) + "\n", encoding="utf-8")
        print(json.dumps(doc["tally"], ensure_ascii=False), "en ventana:", in_window)
        return 0
    i, n = (int(x) for x in a.shard.split("/"))
    todo = [c for k, c in enumerate(unresolved()) if k % n == i]
    cases = []
    for c in todo:
        cases.append(run_case(c))
        print(f"{c['arm']} δ₀={c['delta0']} escala={c['scale']} ({c['cause']}): {cases[-1]['reading']['verdict']}", flush=True)
        (OUTDIR / f"shard_{i}.json").write_text(json.dumps({"cases": cases}, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
