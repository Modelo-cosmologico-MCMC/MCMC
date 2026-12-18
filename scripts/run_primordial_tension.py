"""Tabla de la Tensión Primordial completa en el dominio metastable (PR-B, H-GLOBAL-001, 16-dic-2026).

    python scripts/run_primordial_tension.py

Escribe results/2026-12-16_primordial_tension/tabla.json y tabla.md: para cada δ₀, la ley 3.4, la T₀ del paisaje
completo, la serie truncada en cada orden con su error, la barrera, el residuo χ medido frente a su serie y los
coeficientes κ₁…κ₄. Sin datos y sin letra (E8). Determinista: dos ejecuciones dan los mismos bytes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.primordial_tension import (  # noqa: E402
    SERIES_ORDER,
    chi_residue_series,
    kappa_coefficients,
    tension_ledger,
)
from core.s_clock import delta0_metastability_max_analytic  # noqa: E402

OUT = ROOT / "results" / "2026-12-16_primordial_tension"
GRID = (1e-6, 1e-4, 1e-3, 0.003, 0.01, 0.03, 0.0554, 0.0581, 0.08, 0.1, 0.1027)


def _r(x, n=9):
    return None if x is None else float(f"{float(x):.{n}g}")


def build() -> dict:
    k = kappa_coefficients()
    rows = []
    for d in GRID:
        L = tension_ledger(d)
        row = {"delta0": d, "metastable": bool(L["metastable"]), "T0_ley_3_4": _r(L["canonica"])}
        if L["metastable"]:
            meas = L["chi_falso_vacio_medido"]
            row.update({
                "T0_completa": _r(L["completa"]), "completa_sobre_ley": _r(L["completa_sobre_canonica"]),
                "error_relativo_serie": {str(n): _r(L["error_relativo_serie"][n], 4) for n in range(SERIES_ORDER + 1)},
                "barrera_sobre_T0": _r(L["barrera"] / L["completa"], 6),
                "disponible_menos_completa": _r(L["disponible_para_el_camino"] - L["completa"], 3),
                "chi_fv_medido": _r(meas), "chi_fv_sobre_c4": _r(meas / chi_residue_series(d, 0), 7),
                "error_relativo_chi_serie": {str(n): _r(abs(chi_residue_series(d, n) / meas - 1), 4) for n in range(3)},
            })
        rows.append(row)
    return {"titulo": "Tensión Primordial completa: serie en √δ₀ frente al paisaje exacto (PR-B, 16-dic-2026)",
            "formas": {"m_bar": 1.0, "b_bar": 3.0, "C0": 1.0, "e_bar": 1.0, "theta": 0.0},
            "kappa": {f"kappa{n}": _r(k[f"kappa{n}"]) for n in range(1, SERIES_ORDER + 1)},
            "delta0_max": _r(delta0_metastability_max_analytic()),
            "estatuto": "comprobación interna (E8): derivación cerrada con verificación numérica; sin datos ni letra",
            "filas": rows}


def render(doc: dict) -> str:
    k = doc["kappa"]
    L = [f"# {doc['titulo']}", "",
         f"Formas por defecto (m̄ = 1, b̄ = 3, C0 = 1, ē = 1, θ = 0). δ₀_max = {doc['delta0_max']}. {doc['estatuto']}.", "",
         ("T₀/(c̄δ₀³) = 1 + κ₁√δ₀ + κ₂δ₀ + κ₃δ₀^{3/2} + κ₄δ₀² + O(δ₀^{5/2}), con "
          f"κ₁ = {k['kappa1']}, κ₂ = {k['kappa2']}, κ₃ = {k['kappa3']}, κ₄ = {k['kappa4']}."), "",
         "| δ₀ | T₀ completa / ley 3.4 | error de la serie, órdenes 0 / 1 / 2 / 4 | barrera / T₀ | χ_fv / C4 |",
         "|---|---|---|---|---|"]
    for r in doc["filas"]:
        if not r["metastable"]:
            L.append(f"| {r['delta0']} | sin falso vacío | — | — | — |")
            continue
        e = r["error_relativo_serie"]
        L.append(f"| {r['delta0']} | {r['completa_sobre_ley']:.6f} | {e['0']:.2e} / {e['1']:.2e} / {e['2']:.2e} / {e['4']:.2e}"
                 f" | {r['barrera_sobre_T0']:.4f} | {r['chi_fv_sobre_c4']:.5f} |")
    L += ["", "Generado por `scripts/run_primordial_tension.py`; no se edita a mano.", ""]
    return "\n".join(L)


def main() -> int:
    doc = build()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tabla.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "tabla.md").write_text(render(doc), encoding="utf-8")
    print(render(doc))
    return 0


if __name__ == "__main__":
    np.seterr(all="ignore")
    raise SystemExit(main())
