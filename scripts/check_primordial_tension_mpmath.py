#!/usr/bin/env python
"""Comprobación independiente de PR-B (revisión cruzada, 17-dic-2026): los coeficientes κ₁…κ₄ de T₀/(c̄δ₀³) y la serie del
residuo del falso vacío, calculados SIN la fórmula de la envolvente de core/primordial_tension.py.

Método. En el rayo θ = 0, con s = √δ₀ y a = ē·s/√2, se buscan los dos mínimos de f(u) − a·u (f(u) = ½m̄²u² − ¼b̄u⁴ +
(C0/6)u⁶) con findroot en precisión de 60 dígitos. R(s) = [G_fv(s) − G_tv(s)]/c̄ se deriva numéricamente en s = 0
(mpmath.taylor), y los coeficientes de Taylor son los κ. El residuo χ_fv/((ē/2m̄²)·δ₀) se deriva igual en δ₀. Comparte
con PR-B solo la definición del Basal y las formas por defecto (m̄ = 1, b̄ = 3, C0 = 1, ē = 1).

Necesita mpmath, que no forma parte de las dependencias de la suite. Escribe
results/2026-12-16_primordial_tension/independiente_mpmath.json, que tests/test_primordial_tension_independent.py compara
con las formas cerradas sin necesitar mpmath.

Uso: python scripts/check_primordial_tension_mpmath.py
"""

from __future__ import annotations

import json
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "2026-12-16_primordial_tension" / "independiente_mpmath.json"
GRID = ("0.003", "0.01", "0.0554")


def compute(dps: int = 60) -> dict:
    mp.mp.dps = dps
    m, b, C0, e = mp.mpf(1), mp.mpf(3), mp.mpf(1), mp.mpf(1)
    kp = (b + mp.sqrt(b ** 2 - 4 * C0 * m ** 2)) / (2 * C0)
    up = mp.sqrt(kp)

    def f(u):
        return m ** 2 * u ** 2 / 2 - b * u ** 4 / 4 + C0 * u ** 6 / 6

    def fp(u):
        return m ** 2 * u - b * u ** 3 + C0 * u ** 5

    cbar = -f(up)

    def minima(s):
        a = e * s / mp.sqrt(2)
        return a, mp.findroot(lambda u: fp(u) - a, a / m ** 2), mp.findroot(lambda u: fp(u) - a, up)

    def ratio(s):
        a, ufv, utv = minima(s)
        return ((f(ufv) - a * ufv) - (f(utv) - a * utv)) / cbar

    def residue(d):
        _, ufv, _ = minima(mp.sqrt(d))
        return (mp.sqrt(d) * ufv / mp.sqrt(2)) / (e * d / (2 * m ** 2))

    k = mp.taylor(ratio, 0, 4)
    r = mp.taylor(residue, mp.mpf("1e-40"), 3)
    return {
        "method": "findroot de los dos mínimos y derivación numérica en precisión arbitraria (mpmath.taylor); sin la "
                  "fórmula de la envolvente",
        "dps": dps, "forms": {"m_bar": 1, "b_bar": 3, "C0": 1, "e_bar": 1, "theta": 0},
        "c_bar": float(cbar), "kappa_plus": float(kp),
        "kappa": {f"kappa{i}": float(k[i]) for i in range(1, 5)},
        "ratio_at_zero": float(k[0]),
        "residue_coefficients": [float(r[i]) for i in range(1, 4)],
        "ratio_on_grid": {d: float(ratio(mp.sqrt(mp.mpf(d)))) for d in GRID},
    }


def main() -> int:
    doc = compute()
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(doc["kappa"], indent=2), "\nresiduo:", doc["residue_coefficients"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
