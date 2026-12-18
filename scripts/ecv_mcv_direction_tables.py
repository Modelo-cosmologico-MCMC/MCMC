"""Tablas de la opción C de la línea ECV–MCV (docs/ecv_mcv_direccion_opcion_c_2026-12-17.md). Sin datos: todo sale de
cosmology/ecv_mcv_direction.py sobre el fondo fiducial, que solo fija la escala.

Uso: python scripts/ecv_mcv_direction_tables.py [--out results/2026-12-17_ecv_mcv_direction/tablas.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cosmology import ecv_mcv_direction as D  # noqa: E402

GAMMAS = (0.001, 0.03, 0.3, 3.0)
KS = (0.2, 0.5, 1.0, 2.0, 20.0)
FAMILIES = [("constante", 2.0, 0.0), ("tiempo", 0.5, 2.5), ("tiempo", 0.05, 6.0), ("H", 0.3, 3.0), ("R", 0.3, 1.0),
            ("R", 0.3, 3.0), ("rho_m", 0.3, 1.0), ("rho_m", 0.3, 2.0)]


def _changes(cs):
    return [{"z": round(c["z"], 3), "sentido": c["label"]} for c in cs]


def build() -> dict:
    phase = []
    for g in GAMMAS:
        for K in KS:
            h = D.detailed_balance_history(g, K, n=2001)
            phase.append({"gamma": g, "K": K, "admisible": h["admissible"], "flujo": _changes(h["q_changes"]),
                          "acumulada": _changes(h["Delta_changes"]), "w_hoy": round(h["w_today"], 4),
                          "Delta_hoy_sobre_M": round(h["Delta_today_over_M"], 4)})
    fams = []
    for fam, K0, p in FAMILIES:
        h = D.detailed_balance_history(0.3, D.K_family(fam, K0, p), n=2001)
        zeros = []
        for c in h["q_changes"]:
            i = min(range(len(h["z"])), key=lambda j: abs(h["z"][j] - c["z"]))
            zeros.append({"z": round(c["z"], 3), "sentido": c["label"], "dlnK_du_numerico": round(c["dlnK_du"], 3),
                          "dlnK_du_tabla": round(D.dlnK_du_at_flux_zero(fam, p, h["yb"][i], h["yM"][i], h["yE"][i],
                                                                        h["yr"][i]), 3),
                          "T7_acierta": c["predicted_to"] == c["to"]})
        fams.append({"familia": fam, "K0": K0, "p": p, "gamma": 0.3, "admisible": h["admissible"],
                     "ceros_del_flujo": zeros, "acumulada": _changes(h["Delta_changes"])})
    bounds = [D.perturbative_boundaries(zi) for zi in (3.0, 6.0, 20.0, 1100.0)]
    created = [{"z_ini": zi, "ECV_creada_por_gamma": round(D.early_ecv_created(1.0, zi), 3)}
               for zi in (3.0, 6.0, 20.0, 100.0, 1100.0)]
    halos = [{"M_min": M, "dlnf_dlna": {str(z): round(D.halo_activation_rate(z, M), 2) for z in (0.0, 1.0, 2.0, 4.0, 6.0)}}
             for M in (1e8, 1e10, 1e12, 1e14)]
    return {"fuente": "cosmology/ecv_mcv_direction.py", "datos": "ninguno (fondo fiducial Ω_m = 0.31, h = 0.68)",
            "diagrama_K_constante": phase, "familias_de_K": fams,
            "regimen_lento": [{"z_ini": b["z_ini"], "r_0": round(b["r_0"], 4), "K_c": round(b["K_c"], 4)} for b in bounds],
            "coste_evaporacion_temprana": created,
            "halos": {"nu_umbral_fD_1": round(D.ps_threshold_nu(1.0), 3), "nu_umbral_fD_0_53": round(D.ps_threshold_nu(0.53), 3),
                      "funcion_de_masa_ST": halos}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "2026-12-17_ecv_mcv_direction" / "tablas.json"))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tables = build()
    out.write_text(json.dumps(tables, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(tables, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
