#!/usr/bin/env python
"""Verificación independiente del CMB comprimido de R8 frente a CAMB, antes de congelar (precaución del Consejo del 3-dic).

    python scripts/check_cmb_compression_camb.py      # necesita camb (no está en el CI): escribe el JSON y el informe

LA PREGUNTA. R8 calcula (R, l_A) con z* de Hu y Sugiyama y la integral simple del horizonte sonoro, y los multiplica por
dos factores fijados en el ΛCDM medio de Planck (cosmology/ecv_mcv_inference.cmb_calibration). Eso solo es correcto si el
desajuste de definición es CONSTANTE en la región que recorren los ajustes: si variara con (ω_m, ω_b, h) o con la
expansión tardía, un brazo con libertad tardía podría «mejorar» a ΛCDM por el instrumento y no por la física.

LA COMPROBACIÓN. CAMB (z* del historial de recombinación, horizonte sonoro completo; los mismos supuestos de fondo que R8:
neutrinos sin masa con N_eff = 3.046 y T_CMB = 2.7255 K) da (R, l_A) en 27 puntos ΛCDM a ±3σ del ancla y en 6 puntos
w0waCDM. En cada punto se mide el cociente código/CAMB y su variación respecto del ancla, en unidades del error de los
priors (σ_R = 0.0046, σ_lA = 0.090). Tolerancia declarada antes de mirar: |variación| ≤ 0.1σ en todos los puntos.

No lee ningún dato observado: solo teoría. Comprobación interna (E8) del instrumento.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cosmology import ecv_mcv_background as B  # noqa: E402
from cosmology import ecv_mcv_inference as I  # noqa: E402
from cosmology.extended_likelihoods import CMB_OBS, N_EFF  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "2026-11-14_ecv_mcv_conversion"
JSON_OUT = OUT / "cmb_compression_vs_camb.json"
MD_OUT = OUT / "cmb_compression_vs_camb.md"
C_KMS = 299792.458
TOL_SIGMA = 0.1
T_CMB = 2.7255
SIGMA = {"omega_m": 0.0013, "omega_b": 0.00015, "h": 0.0060}      # ±3σ de Planck 2018 VI, tabla 2 (TT,TE,EE+lowE), redondeados
CPL_POINTS = [(-1.0, 0.0), (-0.9, -0.3), (-0.803, -0.72), (-0.7, -1.0), (-0.6, -1.3), (-0.5, -1.6)]


def camb_point(omega_m: float, omega_b: float, h: float, w0: float = -1.0, wa: float = 0.0) -> dict:
    import camb
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=100.0 * h, ombh2=omega_b, omch2=omega_m - omega_b, mnu=0.0, num_massive_neutrinos=0, nnu=N_EFF,
                       omk=0.0, TCMB=T_CMB)
    if (w0, wa) != (-1.0, 0.0):
        pars.set_dark_energy(w=w0, wa=wa, dark_energy_model="ppf")
    res = camb.get_background(pars)
    d = res.get_derived_params()
    dm = d["DAstar"] * 1000.0          # Mpc: en CAMB, DAstar ya es la distancia comóvil a z* (θ* = rstar/DAstar), en Gpc
    Om = omega_m / h ** 2
    return {"R": math.sqrt(Om) * 100.0 * h * dm / C_KMS, "l_A": math.pi * dm / d["rstar"], "zstar": d["zstar"],
            "rstar": d["rstar"], "thetastar_100": d["thetastar"]}


def code_point(omega_m: float, omega_b: float, h: float, w0: float = -1.0, wa: float = 0.0) -> dict:
    Om = omega_m / h ** 2
    bg = (B.solve_background(Om, h, omega_b, B.no_conversion()) if (w0, wa) == (-1.0, 0.0)
          else B.cpl_background(Om, h, omega_b, w0, wa))
    R, lA, zs = I._cmb_raw(bg)
    cal = I.cmb_calibration()
    return {"R": cal["R"] * R, "l_A": cal["l_A"] * lA, "zstar": zs}


def main() -> int:
    import camb
    a = I.PLANCK_ANCHOR
    anchor = (a["omega_m"], a["omega_b"], a["h"])
    pts = [("ΛCDM", (wm, wb, h, -1.0, 0.0)) for wm, wb, h in itertools.product(
        [anchor[0] - 3 * SIGMA["omega_m"], anchor[0], anchor[0] + 3 * SIGMA["omega_m"]],
        [anchor[1] - 3 * SIGMA["omega_b"], anchor[1], anchor[1] + 3 * SIGMA["omega_b"]],
        [anchor[2] - 3 * SIGMA["h"], anchor[2], anchor[2] + 3 * SIGMA["h"]])]
    pts += [("w0waCDM", (anchor[0], anchor[1], anchor[2], w0, wa)) for w0, wa in CPL_POINTS]
    ref_code, ref_camb = code_point(*anchor), camb_point(*anchor)
    k_R, k_l = ref_code["R"] / ref_camb["R"], ref_code["l_A"] / ref_camb["l_A"]
    rows = []
    for fam, p in pts:
        cd, cb = code_point(*p), camb_point(*p)
        rows.append({"family": fam, "omega_m": p[0], "omega_b": p[1], "h": p[2], "w0": p[3], "wa": p[4],
                     "R_code": cd["R"], "R_camb": cb["R"], "l_A_code": cd["l_A"], "l_A_camb": cb["l_A"],
                     "zstar_code": cd["zstar"], "zstar_camb": cb["zstar"],
                     "dR_sigma": (cd["R"] - k_R * cb["R"]) / CMB_OBS["R"][1],
                     "dlA_sigma": (cd["l_A"] - k_l * cb["l_A"]) / CMB_OBS["l_A"][1]})
    worst = {"R": max(abs(r["dR_sigma"]) for r in rows), "l_A": max(abs(r["dlA_sigma"]) for r in rows)}
    doc = {"what": "variación del desajuste código/CAMB de (R, l_A) respecto del ancla de Planck, en unidades del error de los "
                   "priors comprimidos; 0 = desajuste constante, que es lo que la calibración en el ancla supone",
           "camb_version": camb.__version__, "assumptions": {"neutrinos": "sin masa", "N_eff": N_EFF, "T_CMB": T_CMB,
                                                              "dark_energy_cpl": "PPF"},
           "anchor": dict(a), "anchor_code": ref_code, "anchor_camb": ref_camb,
           "anchor_ratio_code_over_camb": {"R": k_R, "l_A": k_l},
           "priors": {"R": list(CMB_OBS["R"]), "l_A": list(CMB_OBS["l_A"])},
           "tolerance_sigma": TOL_SIGMA, "worst_sigma": worst, "pass": bool(max(worst.values()) <= TOL_SIGMA), "points": rows}
    OUT.mkdir(parents=True, exist_ok=True)
    JSON_OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sha = hashlib.sha256(JSON_OUT.read_bytes()).hexdigest()
    L = ["# R8 — el CMB comprimido frente a CAMB (antes de congelar)", "",
         f"CAMB {doc['camb_version']}, neutrinos sin masa (N_eff = {N_EFF}), T_CMB = {T_CMB} K, CPL con PPF. sha256 del JSON: `{sha}`.", "",
         "En el ancla de Planck, el código calibrado reproduce los priors por construcción. CAMB da R = "
         f"{ref_camb['R']:.5f} y l_A = {ref_camb['l_A']:.3f} (100θ* = {ref_camb['thetastar_100']:.5f}, z* = {ref_camb['zstar']:.2f}); el "
         f"cociente código/CAMB es {k_R:.6f} en R y {k_l:.6f} en l_A.", "",
         f"**Variación del desajuste en {len(rows)} puntos**: máx |ΔR| = {worst['R']:.3f}σ y máx |Δl_A| = {worst['l_A']:.3f}σ "
         f"(tolerancia declarada antes de mirar: {TOL_SIGMA}σ) → **{'pasa' if doc['pass'] else 'NO pasa'}**.", "",
         "| familia | ω_m | ω_b | h | w0 | wa | z* código | z* CAMB | ΔR [σ] | Δl_A [σ] |", "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['family']} | {r['omega_m']:.4f} | {r['omega_b']:.5f} | {r['h']:.4f} | {r['w0']:g} | {r['wa']:g} | {r['zstar_code']:.2f} | "
          f"{r['zstar_camb']:.2f} | {r['dR_sigma']:+.3f} | {r['dlA_sigma']:+.3f} |" for r in rows]
    MD_OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"máx |ΔR| = {worst['R']:.3f}σ, máx |Δl_A| = {worst['l_A']:.3f}σ → {'pasa' if doc['pass'] else 'NO pasa'}; sha256 {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
