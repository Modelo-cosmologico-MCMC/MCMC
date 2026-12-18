"""Tablas del equilibrio ECV–MCV (docs/ecv_mcv_equilibrio_2026-12-18.md). Sin datos: todo sale de
cosmology/ecv_mcv_equilibrium.py sobre el fondo fiducial, que solo fija la escala. Posterior al conocimiento de R8.

Uso: python scripts/ecv_mcv_equilibrium_tables.py [--out results/2026-12-18_ecv_mcv_equilibrio/tablas.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cosmology import ecv_mcv_equilibrium as Q  # noqa: E402


def _r(x, k=3):
    return None if x is None else round(float(x), k)


def _history_row(g, K, **meta):
    h = Q.history(g, K)
    if not h["success"]:
        d = h["diagnosis"]
        return {**meta, "gamma": g, "llega_a_hoy": False, "z_de_parada": _r(d["z_stop"]),
                "ECV_sobre_inicial_al_parar": float(f"{d['yE_over_initial']:.3g}"),
                "lectura": "la ECV se agota antes de hoy (condensación desbocada)" if d["yE_over_initial"] < 1e-6 else "fallo numérico"}
    return {**meta, "gamma": g, "admisible": h["admissible"],
            "ceros_del_flujo": [{"z": _r(c["z"]), "sentido": c["label"], "epsilon": _r(c["eps_b"] + c["eps_r"]),
                                 "T12_acierta": c["predicted_to_eps"] == c["to"], "margen_T13": _r(c["stability_margin"])}
                                for c in h["q_changes"]],
            "cruces_de_w": [{"z": _r(c["z"]), "sentido": c["label"]} for c in h["Delta_changes"]],
            "fases": [{"fase": p["phase"], "z_desde": _r(p["z_from"], 2), "z_hasta": _r(p["z_to"], 2)} for p in h["phases"]],
            "Delta_hoy_sobre_M": _r(h["Delta_today_over_M"], 4), "w_hoy": _r(h["w_today"], 4)}


def build() -> dict:
    power = [_history_row(g, Q.K_power(k, p), familia="potencia", p=p, kappa=k)
             for p in (0.5, 1.5) for k in (0.1, 1.0, 10.0) for g in (0.03, 0.3)]
    sat = _history_row(1.0, Q.K_saturating(5.0, 3.0, 2.0), familia="saturante", K_max=5.0, p=3.0, x_s=2.0)
    fast = []
    for g in (30.0, 100.0, 300.0):
        h = Q.history(g, Q.K_power(1.0, 0.5), n=4001)
        m = h["z"] <= 2.0
        xb, r, Kp = h["yb"] / h["yE"], h["r"], h["K_path"]
        x = xb + r
        qeq = np.array([Q.quasi_static_flux(k, 0.5 * a / b, 0.5 * c / b) for k, a, b, c in zip(Kp[m], xb[m], x[m], r[m])])
        fast.append({"gamma": g, "error_relativo_q_frente_a_q_eq": _r(np.max(np.abs(h["q"][m] - qeq) / np.abs(qeq)), 5),
                     "error_relativo_formula_K_constante": _r(np.max(np.abs(h["q"][m] - 3 * Kp[m] / (1 + Kp[m]))
                                                                     / (3 * Kp[m] / (1 + Kp[m]))), 4),
                     "max_r_sobre_K_menos_1": _r(np.max(np.abs(r[m] / Kp[m] - 1.0)), 4)})
    stab = []
    for name, K, yb, yM, yE in (("r^0.5", Q.K_power(1.0, 0.5, "r"), 1.0, 1.0, 1.0),
                                ("r^1.5", Q.K_power(1.0, 1.5, "r"), 1.0, 1.0, 1.0),
                                ("2·x_b^2", Q.K_power(2.0, 2.0, "x_b"), 1.0, 2.0, 1.0),
                                ("0.5·x_b^2", Q.K_power(0.5, 2.0, "x_b"), 1.0, 0.5, 1.0)):
        Kv = K(0.0, yb, yM, yE, 0.0)
        eb, er = Q.elasticities(K, yb, yM, yE)
        rel = Q.exchange_relaxation(K, yb, yM + yE, yM * (1.0 + 1e-4), t_end=4.0)
        stab.append({"K": name, "K_eq": _r(Kv), "eps_b": _r(eb), "eps_r": _r(er), "margen_T13": _r(Q.stability_margin(Kv, eb, er), 4),
                     "tasa_lineal": _r(Q.exchange_derivative(K, yb, yM, yE), 4),
                     "perturbacion_final_sobre_inicial": _r(abs(rel["rhoM"][-1] / yM - 1.0) / 1e-4, 4),
                     "criterio_mutante_1_menos_eps_r": _r(1.0 - er)})
    return {"fuente": "cosmology/ecv_mcv_equilibrium.py",
            "datos": "ninguno (fondo fiducial Ω_m = 0.31, h = 0.68; conversión desde z_ini = 6, como en R8)",
            "estatuto": "posterior al conocimiento de R8; las familias de K ilustran los teoremas, no se proponen",
            "leyes_de_potencia": power, "saturante": sat, "regimen_de_equilibrio": fast, "estabilidad": stab}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "2026-12-18_ecv_mcv_equilibrio" / "tablas.json"))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tables = build()
    out.write_text(json.dumps(tables, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(tables, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
