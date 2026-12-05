#!/usr/bin/env python
"""R8 — cuánto mueve el estadístico la elección del CMB comprimido, con datos SINTÉTICOS. Es el «impacto esperado» que
pide la alternativa R8-A (aceptar la desviación documentada) y lo que el revisor V del informe del 5-dic echa en falta:
dónde cae el ajuste en el espacio de parámetros.

    python scripts/impact_cmb_compression_synthetic.py [--seeds 20] [--out-dir DIR]   # un par de minutos; JSON e informe

QUÉ HACE. No lee ningún valor observado: usa el diseño sintético del ensayo de R8 (I.synthetic_parts), y no corre el flujo
de R8 ni su bootstrap.

1. Genera datos con Q0 (ΛCDM plano) y el CMB comprimido de R8-B, que es el que más se parece a CAMB
   (alternativas_puerta_cmb/cmb_first_order_vs_camb.json).
2. Usa cinco verdades: el ancla de Planck y ω_b a ±2σ y ±3σ de su prior, que es donde el desajuste de la compresión
   publicada cambia. Para cada verdad toma `--seeds` semillas.
3. Analiza cada conjunto dos veces, con la compresión publicada (factores constantes) y con la de R8-B. Desde la
   selección del 5-dic el instrumento ya lleva el factor de R8-B, así que la publicada se obtiene fijando ese factor a 1
   mientras dura el análisis. El JSON publicado se escribió antes, con el factor añadido por fuera: las dos formas dan las
   mismas cuentas salvo el orden de las multiplicaciones.
4. Ajusta en cada análisis Q0, el contacto Tc+E2 (ξ ∈ [0, 1]) y el w0waCDM, y anota T = χ²(Q0) − χ²(contacto),
   T_CPL = χ²(Q0) − χ²(w0waCDM) y los parámetros del mejor ajuste.

Lo que se publica es la diferencia entre los dos análisis. Sin letra: es un diagnóstico para que el autor decida entre
R8-A y R8-B, no un resultado de R8.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cosmology import ecv_mcv_inference as I  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ALT = ROOT / "results" / "2026-11-14_ecv_mcv_conversion" / "alternativas_puerta_cmb"
FIRST_ORDER = ALT / "cmb_first_order_vs_camb.json"
JSON_OUT = ALT / "impacto_sintetico.json"
MD_OUT = ALT / "impacto_sintetico.md"
OMEGA_B_SHIFTS_PRIOR_SIGMA = (0.0, 2.0, -2.0, 3.0, -3.0)


def _r8():
    spec = importlib.util.spec_from_file_location("run_ecv_mcv_conversion", ROOT / "scripts" / "run_ecv_mcv_conversion.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@contextlib.contextmanager
def published_compression():
    """La compresión publicada (factores constantes del ancla) mientras dura: el factor de primer orden de R8-B, que el
    instrumento lleva desde la selección del 5-dic, se fija a 1. Al salir, el instrumento queda como estaba."""
    original = I.cmb_first_order_factor
    I.cmb_first_order_factor = lambda omega_m_early, omega_b: 1.0
    try:
        yield
    finally:
        I.cmb_first_order_factor = original


def synthetic_target(models, parts, design, truth, rng):
    """Datos sintéticos de Q0 en `truth`, por el mismo camino que los observados (target_from_values)."""
    bg = models["Q0"].background(truth)
    blocks = I.theory_blocks(bg, design)
    bao = blocks["bao"] + np.linalg.cholesky(parts["bao_cov"]) @ rng.standard_normal(len(parts["bao_z"]))
    sn = (5.0 * np.log10(bg.chi_of_z(parts["sn_zHD"]) / parts["sn_zHD"]) + 43.1
          + rng.multivariate_normal(np.zeros(len(parts["sn_zHD"])), parts["sn_cov"]))
    cmb = blocks["cmb"] + parts["cmb_sigma"] * rng.standard_normal(3)
    return I.target_from_values(design, bao, sn, parts["sn_W"], cmb)["w"]


def analyse(models, design, target) -> dict:
    fits = {"Q0": I.fit_model(models["Q0"], design, target), "Tc+E2": I.fit_model(models["arms"]["Tc+E2"], design, target),
            "CPL": I.fit_model(models["CPL"], design, target)}
    return {"T": fits["Q0"].chi2 - fits["Tc+E2"].chi2, "T_CPL": fits["Q0"].chi2 - fits["CPL"].chi2,
            "ok": all(f.ok for f in fits.values()), "fits": {k: f.as_dict() for k, f in fits.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out-dir", default=str(ALT), help="dónde escribir el JSON y el informe (por defecto, junto a R8-B)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    R = _r8()
    assert R.I is I                                     # el mismo módulo: el cambio temporal le llega al guion
    fo = json.loads(FIRST_ORDER.read_text(encoding="utf-8"))
    coef, anchor = fo["correction"], fo["anchor"]
    if (coef["a_b"], coef["a_m"]) != (I.CMB_FIRST_ORDER["a_b"], I.CMB_FIRST_ORDER["a_m"]):
        raise SystemExit("FALLO CERRADO: el instrumento no lleva los coeficientes de la comprobación de R8-B")
    models = R.build_models(R.law_profiles(R.Setup()), arm_names=["Tc+E2"])
    sigma_wb = I.CMB_OBS["omega_b"][1]
    rows = []
    for shift in OMEGA_B_SHIFTS_PRIOR_SIGMA:
        wb = anchor["omega_b"] + shift * sigma_wb
        truth = np.array([anchor["omega_m"] / anchor["h"] ** 2, anchor["h"], wb])
        for seed in range(1, args.seeds + 1):
            parts = I.synthetic_parts(seed)
            design = I.make_design("sintético", parts["bao_z"], parts["bao_kind"], parts["bao_cov"], parts["sn_zHD"], parts["sn_W"],
                                   parts["cmb_sigma"], 24, {"kind": "sintético", "seed": seed})
            target = synthetic_target(models, parts, design, truth, np.random.default_rng([seed, 20261205]))   # con R8-B
            with published_compression():
                published = analyse(models, design, target)
            corrected = analyse(models, design, target)
            dp = {m: {k: corrected["fits"][m]["params"][k] - published["fits"][m]["params"][k] for k in ("Omega_m", "h", "omega_b")
                      if k in published["fits"][m]["params"]} for m in ("Q0", "Tc+E2")}
            rows.append({"omega_b_shift_prior_sigma": shift, "seed": seed, "T_published": published["T"], "T_first_order": corrected["T"],
                         "dT": corrected["T"] - published["T"], "T_CPL_published": published["T_CPL"],
                         "T_CPL_first_order": corrected["T_CPL"], "dT_CPL": corrected["T_CPL"] - published["T_CPL"],
                         "fits_ok": published["ok"] and corrected["ok"], "param_shift": dp,
                         "xi_published": published["fits"]["Tc+E2"]["params"].get("xi"),
                         "xi_first_order": corrected["fits"]["Tc+E2"]["params"].get("xi")})
            print(f"Δω_b = {shift:+.0f}σ, semilla {seed}: T {published['T']:.4f} → {corrected['T']:.4f}; T_CPL "
                  f"{published['T_CPL']:.4f} → {corrected['T_CPL']:.4f}", flush=True)
    summary = {"max_abs_dT": max(abs(r["dT"]) for r in rows), "max_abs_dT_CPL": max(abs(r["dT_CPL"]) for r in rows),
               "all_fits_ok": all(r["fits_ok"] for r in rows), "n": len(rows)}
    for key in ("Q0", "Tc+E2"):
        for k in ("Omega_m", "h", "omega_b"):
            vals = [abs(r["param_shift"][key][k]) for r in rows if k in r["param_shift"][key]]
            if vals:
                summary[f"max_abs_shift_{key}_{k}"] = max(vals)
    doc = {"what": "diferencia entre analizar con el CMB comprimido publicado y con el de R8-B, en datos sintéticos de Q0; sin "
                   "letra y sin ningún valor observado",
           "order": "docs/orden_continuacion_2026-12-05.md, punto 2 (alternativa R8-A: impacto esperado)",
           "first_order_check": {"file": str(FIRST_ORDER.relative_to(ROOT)), "sha256": _sha(FIRST_ORDER)},
           "design": "I.synthetic_parts(semilla), como el ensayo sintético de R8", "truths": {
               "model": "Q0 en el ancla de Planck con ω_b desplazado", "omega_b_shift_prior_sigma": list(OMEGA_B_SHIFTS_PRIOR_SIGMA),
               "sigma_omega_b_prior": sigma_wb, "data_compression": "la de R8-B"},
           "seeds": args.seeds, "summary": summary, "rows": rows}
    json_out, md_out = out_dir / JSON_OUT.name, out_dir / MD_OUT.name
    out_dir.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(R._plain(doc), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    sha = _sha(json_out)
    L = ["# R8 — impacto del CMB comprimido sobre el estadístico, con datos sintéticos", "",
         f"sha256 del JSON: `{sha}`. Sin letra y sin ningún valor observado: datos sintéticos de Q0 con el CMB de R8-B, "
         "analizados con la compresión publicada y con la de R8-B.", "",
         f"- {summary['n']} conjuntos ({args.seeds} semillas × ω_b de la verdad en el ancla y a ±2σ y ±3σ de su prior).",
         f"- Máx |ΔT| del contacto (T = χ²(Q0) − χ²(Tc+E2)): {summary['max_abs_dT']:.4f}.",
         f"- Máx |ΔT| del w0waCDM: {summary['max_abs_dT_CPL']:.4f}.",
         f"- Todos los ajustes convergen: {'sí' if summary['all_fits_ok'] else 'no'}."]
    L += [f"- Máx desplazamiento de {k.removeprefix('max_abs_shift_').replace('_', ' ', 1)}: {v:.3g}."
          for k, v in summary.items() if k.startswith("max_abs_shift_")]
    L += ["", "| Δω_b de la verdad [σ] | semilla | T publicada | T R8-B | ΔT | T_CPL publicada | T_CPL R8-B |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['omega_b_shift_prior_sigma']:+.0f} | {r['seed']} | {r['T_published']:.4f} | {r['T_first_order']:.4f} | {r['dT']:+.4f} | "
          f"{r['T_CPL_published']:.4f} | {r['T_CPL_first_order']:.4f} |" for r in rows]
    L += ["", "Diagnóstico sin letra para la decisión entre R8-A y R8-B. Un ΔT pequeño frente al umbral del bootstrap dice que, "
              "en estos ensayos, la elección de la compresión no movería la letra; no lo demuestra para los datos reales."]
    md_out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"máx |ΔT| = {summary['max_abs_dT']:.4f}, máx |ΔT_CPL| = {summary['max_abs_dT_CPL']:.4f}; sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
