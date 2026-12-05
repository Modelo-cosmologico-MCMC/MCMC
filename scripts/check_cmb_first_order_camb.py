#!/usr/bin/env python
"""R8 — la alternativa R8-B para la puerta del CMB comprimido, preparada para la decisión del autor (orden de continuación
del 5-dic, punto 2: «No editar umbral ni marcarlo como superado; preparar alternativas con nuevo SHA para aprobación
posterior»). No cambia el instrumento, ni el borrador de R8, ni la comprobación publicada.

    python scripts/check_cmb_first_order_camb.py      # necesita camb (no está en el CI): escribe el JSON y el informe

LA PUERTA PUBLICADA, INTACTA. results/2026-11-14_ecv_mcv_conversion/cmb_compression_vs_camb.json: 33 puntos, tolerancia de
0.1σ fijada antes de mirar y pass=false (máx |Δl_A| = 0.1018σ en las esquinas ±3σ de ω_b y ω_m). Este guion la lee y no la
reescribe ni la reinterpreta.

LA ALTERNATIVA R8-B. Al factor de l_A se le añade una dependencia de primer orden en ω_b y ω_m:

    l_A ← k_l·[1 + a_b·(ω_b − ω_b,ancla) + a_m·(ω_m − ω_m,ancla)]·l_A,código

con k_l el factor del ancla de siempre (la corrección se anula en el ancla) y R sin tocar, porque su desajuste varía
≤ 0.0004σ. (a_b, a_m) salen de mínimos cuadrados sobre los 27 puntos ΛCDM de la comprobación publicada, que ya llevan las
cifras de CAMB, así que el ajuste no llama a CAMB.

LA VALIDACIÓN, CON PUNTOS QUE NO ENTRAN EN EL AJUSTE. Se declaró antes de calcular ningún punto nuevo:

- V1: los 64 primeros puntos (sin el 0) de la sucesión de Halton en bases 2, 3 y 5, llevados a ±3σ de (ω_m, ω_b, h)
  alrededor del ancla.
- V2: los 5 (w0, wa) de la comprobación publicada distintos de ΛCDM, en las dos esquinas extremas de (ω_b, ω_m),
  (+3σ, +3σ) y (−3σ, −3σ), con h en el ancla. La primera versión llevaba los 6, y con (w0, wa) = (−1, 0) dos puntos
  repetían puntos del entrenamiento. Lo detectó un test y se quitaron sin tocar la tolerancia; el resultado con ellos
  queda en el JSON (validation_design_correction).
- Tolerancia, la misma de antes: |variación| ≤ 0.1σ en R y en l_A en todos los puntos de V1 y V2.
- Sin puerta: las 8 esquinas a ±4σ, como diagnóstico de extrapolación, y los 33 puntos publicados con la corrección,
  que reproducen el entrenamiento.

Al declararla ya se conocían las cifras de los 33 puntos publicados, que son el entrenamiento: la corrección lineal deja
en ellos un residuo de 0.0019σ. Comprobación interna (E8) del instrumento: no lee ningún dato observado.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "2026-11-14_ecv_mcv_conversion"
PUBLISHED = OUT / "cmb_compression_vs_camb.json"
ALT = OUT / "alternativas_puerta_cmb"
JSON_OUT = ALT / "cmb_first_order_vs_camb.json"
MD_OUT = ALT / "cmb_first_order_vs_camb.md"
TOL_SIGMA = 0.1
N_HALTON = 64


def _check_module():
    """El guion de la comprobación publicada, para usar exactamente sus mismas definiciones (camb_point, code_point)."""
    spec = importlib.util.spec_from_file_location("check_cmb_compression_camb", ROOT / "scripts" / "check_cmb_compression_camb.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def halton(i: int, base: int) -> float:
    f, r = 1.0, 0.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def validation_points(anchor: dict, sigma: dict, cpl: list) -> dict:
    """Los puntos de validación y de extrapolación, deterministas (sin semillas)."""
    v1 = [("ΛCDM", (anchor["omega_m"] + (6 * halton(i, 3) - 3) * sigma["omega_m"],
                    anchor["omega_b"] + (6 * halton(i, 2) - 3) * sigma["omega_b"],
                    anchor["h"] + (6 * halton(i, 5) - 3) * sigma["h"], -1.0, 0.0)) for i in range(1, N_HALTON + 1)]
    v2 = [("w0waCDM", (anchor["omega_m"] + s * 3 * sigma["omega_m"], anchor["omega_b"] + s * 3 * sigma["omega_b"], anchor["h"],
                       w0, wa)) for s in (1, -1) for w0, wa in cpl if (w0, wa) != (-1.0, 0.0)]
    ext = [("ΛCDM", (anchor["omega_m"] + sm * 4 * sigma["omega_m"], anchor["omega_b"] + sb * 4 * sigma["omega_b"],
                     anchor["h"] + sh * 4 * sigma["h"], -1.0, 0.0)) for sm, sb, sh in itertools.product((1, -1), repeat=3)]
    return {"V1": v1, "V2": v2, "extrapolation_4sigma": ext}


def fit_first_order(published: dict) -> dict:
    """(a_b, a_m) por mínimos cuadrados sobre los 27 puntos ΛCDM publicados: el factor que lleva el cociente código/CAMB
    de l_A, relativo al ancla, a 1."""
    a = published["anchor"]
    k_l = published["anchor_ratio_code_over_camb"]["l_A"]
    rows = [r for r in published["points"] if r["family"] == "ΛCDM"]
    A = np.array([[r["omega_b"] - a["omega_b"], r["omega_m"] - a["omega_m"]] for r in rows])
    y = np.array([k_l * r["l_A_camb"] / r["l_A_code"] - 1.0 for r in rows])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return {"a_b": float(coef[0]), "a_m": float(coef[1]), "n_training_points": len(rows)}


def correction(fit: dict, anchor: dict, omega_m: float, omega_b: float) -> float:
    return 1.0 + fit["a_b"] * (omega_b - anchor["omega_b"]) + fit["a_m"] * (omega_m - anchor["omega_m"])


def evaluate(C, points: list, fit: dict, anchor: dict, k_R: float, k_l: float) -> list:
    sig_R, sig_l = C.CMB_OBS["R"][1], C.CMB_OBS["l_A"][1]
    rows = []
    for fam, p in points:
        cd, cb = C.code_point(*p), C.camb_point(*p)
        lA_corr = cd["l_A"] * correction(fit, anchor, p[0], p[1])
        rows.append({"family": fam, "omega_m": p[0], "omega_b": p[1], "h": p[2], "w0": p[3], "wa": p[4],
                     "R_code": cd["R"], "R_camb": cb["R"], "l_A_code": cd["l_A"], "l_A_code_first_order": lA_corr,
                     "l_A_camb": cb["l_A"], "dR_sigma": (cd["R"] - k_R * cb["R"]) / sig_R,
                     "dlA_sigma_published": (cd["l_A"] - k_l * cb["l_A"]) / sig_l,
                     "dlA_sigma_first_order": (lA_corr - k_l * cb["l_A"]) / sig_l})
    return rows


def worst(rows: list, key: str) -> float:
    return max(abs(r[key]) for r in rows)


def main() -> int:
    import camb
    C = _check_module()
    published = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    anchor = published["anchor"]
    k_R, k_l = published["anchor_ratio_code_over_camb"]["R"], published["anchor_ratio_code_over_camb"]["l_A"]
    fit = fit_first_order(published)
    pts = validation_points(anchor, C.SIGMA, C.CPL_POINTS)
    training = [(r["family"], (r["omega_m"], r["omega_b"], r["h"], r["w0"], r["wa"])) for r in published["points"]]
    res = {name: evaluate(C, p, fit, anchor, k_R, k_l) for name, p in [("training_33", training), *pts.items()]}
    val = res["V1"] + res["V2"]
    summary = {name: {"n": len(rows), "R": worst(rows, "dR_sigma"), "l_A_published": worst(rows, "dlA_sigma_published"),
                      "l_A_first_order": worst(rows, "dlA_sigma_first_order")} for name, rows in res.items()}
    gate = max(worst(val, "dR_sigma"), worst(val, "dlA_sigma_first_order"))
    doc = {"what": "alternativa R8-B: factor de l_A con primer orden en ω_b y ω_m, ajustado a los 27 puntos ΛCDM publicados y "
                   "validado con CAMB en puntos nuevos; no cambia el instrumento, el borrador ni la comprobación publicada",
           "order": "docs/orden_continuacion_2026-12-05.md, punto 2",
           "published_check": {"file": str(PUBLISHED.relative_to(ROOT)), "sha256": _sha(PUBLISHED), "pass": published["pass"],
                               "worst_sigma": published["worst_sigma"], "tolerance_sigma": published["tolerance_sigma"]},
           "camb_version": camb.__version__, "assumptions": published["assumptions"], "anchor": anchor,
           "anchor_ratio_code_over_camb": {"R": k_R, "l_A": k_l},
           "correction": {"form": "l_A ← k_l·[1 + a_b·(ω_b − ω_b,ancla) + a_m·(ω_m − ω_m,ancla)]·l_A,código; R sin tocar",
                          **fit},
           "declared_before": {"validation": "V1: 64 puntos de Halton (bases 2, 3 y 5, sin el 0) en ±3σ de (ω_m, ω_b, h); V2: los "
                                             "5 (w0, wa) publicados distintos de ΛCDM en las esquinas (+3σ, +3σ) y (−3σ, −3σ) "
                                             "de (ω_b, ω_m)",
                               "tolerance_sigma": TOL_SIGMA, "gate": "máx |ΔR| y máx |Δl_A| corregido ≤ 0.1σ en V1 y V2",
                               "no_gate": "las 8 esquinas a ±4σ (extrapolación) y los 33 puntos publicados (entrenamiento)",
                               "known_before": "las cifras de los 33 puntos publicados (el entrenamiento): residuo lineal 0.0019σ"},
           "validation_design_correction": {
               "what": "la primera versión de V2 llevaba también (w0, wa) = (−1, 0), que con h en el ancla repite dos puntos del "
                       "entrenamiento (las esquinas ΛCDM ±3σ de ω_b y ω_m); un test lo detectó y se quitaron sin tocar la tolerancia",
               "first_version": {"n_validation_points": 76, "max_abs_dlA_first_order_sigma": 0.0020, "max_abs_dR_sigma": 0.0004,
                                 "pass": True, "sha256": "99208b244346544e70512d052243f9f6effe0776d2f1b3bd236c3c9d3810da66"}},
           "summary": summary, "gate_max_sigma": gate, "pass": bool(gate <= TOL_SIGMA), "points": res}
    ALT.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sha = _sha(JSON_OUT)
    L = ["# R8-B — el CMB comprimido con un factor de l_A de primer orden, frente a CAMB", "",
         f"Alternativa preparada para la decisión del autor (orden de continuación del 5-dic, punto 2). CAMB {doc['camb_version']}, "
         f"mismos supuestos que la comprobación publicada. sha256 del JSON: `{sha}`.", "",
         f"**La comprobación publicada no cambia.** `{doc['published_check']['file']}` (sha256 `{doc['published_check']['sha256']}`): "
         f"tolerancia {published['tolerance_sigma']}σ, máx |Δl_A| = {published['worst_sigma']['l_A']:.4f}σ → pass = "
         f"{str(published['pass']).lower()}.", "",
         f"**La corrección.** {doc['correction']['form']}, con a_b = {fit['a_b']:.6g} y a_m = {fit['a_m']:.6g} (mínimos cuadrados "
         f"sobre los {fit['n_training_points']} puntos ΛCDM publicados).", "",
         f"**Validación en puntos nuevos** (V1 y V2, {len(val)} puntos; diseño y tolerancia declarados antes de calcularlos, y "
         "V2 corregido después para quitar dos puntos que repetían el entrenamiento, ver validation_design_correction): máx |ΔR| = "
         f"{worst(val, 'dR_sigma'):.4f}σ y máx |Δl_A| = {worst(val, 'dlA_sigma_first_order'):.4f}σ con la corrección (sin ella, "
         f"{worst(val, 'dlA_sigma_published'):.4f}σ) → **{'pasa' if doc['pass'] else 'NO pasa'}** la tolerancia de {TOL_SIGMA}σ.", "",
         "| conjunto | puntos | máx \\|ΔR\\| [σ] | máx \\|Δl_A\\| publicada [σ] | máx \\|Δl_A\\| primer orden [σ] |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['R']:.4f} | {v['l_A_published']:.4f} | {v['l_A_first_order']:.4f} |" for k, v in summary.items()]
    L += ["", "V1 y V2 llevan la puerta; las esquinas a ±4σ son extrapolación y los 33 publicados, el entrenamiento: sin puerta.",
          "", "Comprobación interna (E8): no lee ningún dato observado. Adoptar R8-B cambia el instrumento (cosmology/"
          "ecv_mcv_inference.py) y por tanto el borrador de R8 y su sha256, que el autor tendría que aprobar de nuevo."]
    MD_OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"R8-B: validación máx |Δl_A| = {worst(val, 'dlA_sigma_first_order'):.4f}σ, |ΔR| = {worst(val, 'dR_sigma'):.4f}σ → "
          f"{'pasa' if doc['pass'] else 'NO pasa'}; sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
