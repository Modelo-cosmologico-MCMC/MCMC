#!/usr/bin/env python
"""R8 — el catálogo de conversión ECV–MCV frente a DESI DR2 + DES-Dovekie + CMB (plan del 11-nov-2026, decisión 8 del autor
del 13-nov y decisiones 1–4 de R8 del 14-nov).

    python scripts/run_ecv_mcv_conversion.py draft          # escribe el BORRADOR de la preinscripción; no congela nada
    python scripts/run_ecv_mcv_conversion.py prereg         # CONGELA; falla cerrado sin la aprobación escrita del autor
    python scripts/run_ecv_mcv_conversion.py run            # FALLA CERRADO sin la preinscripción congelada
    python scripts/run_ecv_mcv_conversion.py analyze        # letras, con las reglas leídas del JSON congelado
    python scripts/run_ecv_mcv_conversion.py dry-run DIR    # ensayo completo con datos SINTÉTICOS, fuera de results/

El orden lo fija la decisión 4: primero el borrador, que el autor revisa; después la congelación en un commit con los
sha256 del protocolo; y solo entonces la corrida con los datos. Nada de este guion lee un valor observado antes de eso:
«draft» y «dry-run» usan, del experimento real, solo covarianzas y redshifts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cosmology import ecv_mcv_background as B  # noqa: E402
from cosmology import ecv_mcv_inference as I  # noqa: E402
from cosmology.halo_exchange import (  # noqa: E402
    COSMO,
    F_BH,
    LAW_ONTOLOGY,
    Setup,
    code_border_table,
    law_profiles,
)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "2026-11-14_ecv_mcv_conversion"
DRAFT_JSON, DRAFT_MD = OUT / "preregistration_draft.json", OUT / "preregistration_draft.md"
PREREG, PREREG_MD = OUT / "preregistration.json", OUT / "preregistration.md"
PROFILES = OUT / "profiles.json"
DECISION_8 = ROOT / "docs" / "decisiones_autor_2026-11-13.md"
DECISIONS_R8 = ROOT / "docs" / "decisiones_autor_2026-11-14_r8.md"
APPROVAL = ROOT / "docs" / "aprobacion_autor_r8.md"
INSTRUCTION = ROOT / "docs" / "instruccion_autor_2026-12-03.md"
CAMB_CHECK = OUT / "cmb_compression_vs_camb.json"
R8B_CHECK = OUT / "alternativas_puerta_cmb" / "cmb_first_order_vs_camb.json"
R8B_DECISION = ROOT / "docs" / "seleccion_tecnica_r8_b_2026-12-05.md"
PROTOCOL_FILES = ["cosmology/ecv_mcv_background.py", "cosmology/ecv_mcv_inference.py", "scripts/run_ecv_mcv_conversion.py",
                  "cosmology/halo_exchange.py", "cosmology/extended_likelihoods.py", "cosmology/desi_bao.py",
                  "cosmology/dovekie_sn.py", "dynamics/ecv_exchange.py", "dynamics/ecv_border.py", "scripts/download_data.py",
                  "docs/seleccion_tecnica_r8_b_2026-12-05.md",
                  "results/2026-11-14_ecv_mcv_conversion/alternativas_puerta_cmb/cmb_first_order_vs_camb.json"]
DATA_MANIFESTS = ["data/manifests/desi_dr2_bao.json", "data/manifests/des_dovekie.json", "data/manifests/union3.json",
                  "data/manifests/pantheonplus.json"]
PUBLISHED = {"w0": -0.803, "wa": -0.72, "source": "DES-Dovekie + DESI DR2 + CMB, tal como lo cita el informe del 5-nov-2026"}
ALTERNATIVES = {"Press–Schechter": {"mass_function": "PS"}, "M_min = 1e6": {"M_min": 1e6}, "M_min = 1e10": {"M_min": 1e10},
                "k = 2": {"k": 2.0}, "cierre lineal": {"closure": "lineal"}, "afueras: capa del borde": {"outskirts": "codigo"},
                "afueras: entorno": {"outskirts": "entorno"}, "c = 10": {"concentration": "c10"},
                "tasas de hoy": {"rate_epoch": "z0"}, "z_ini = 20": {"z_ini": 20.0, "n_z": 801}}

RULES = {
    "alpha": 0.05,
    "constants_domain": [0.0, 1.0],
    "region": {"delta_chi2_95_2dof": I.CHI2_95_2DOF, "cpl_box": {"w0": [-3.0, 1.0], "wa": [-3.0, 2.0], "w0_plus_wa": "< 0"}},
    "projection": {"fidelity_max": 1.0},
    "bootstrap": {"B": 2000, "seed": 20261114, "max_failed_fraction": 0.01,
                  "principal_extension": {"band": [0.03, 0.07], "B": 20000}},
    "conditions": {
        "conservacion": {"cross_check_max": 1e-7, "dE2du_max": 1e-6, "closure_max": 1e-12},
        "estabilidad": {"source_ratio_min": 0.0, "f_min": 0.0, "f_max": 2.0},
        "crecimiento": {"delta_chi2_max": 3.841458820694124, "sigma8_fid": B.SIGMA8_FID},
    },
    "gates": {
        "refit_max_diff": 1e-6, "fine_grid_max_diff": 1e-3, "fine_grid_n_u": 1025, "sn_nodes": [48, 96], "sn_nodes_max_diff": 1e-3,
        "profiles_max_diff": 1e-12, "region_min_distance": -1e-6,
        "calibration": {"B": 400, "seed": 20261113, "boundary_fraction": [0.40, 0.60], "tail_2p706": [0.02, 0.09]},
        "published_point_inside_95": True,
    },
    "region_grid": {"n": 41, "half_width_sigma": 4.0},
    "extension": {"hi": 20.0, "hi_with_sweep": 1.9, "scan_points": 25},
    "diagnostics_without_letter": {
        "delta_BIC": "ΔBIC = −T + Δk·ln n frente a Q0, con n el número de datos de la combinación principal (BAO + supernovas + "
                     "CMB) y Δk la diferencia de parámetros libres; diagnóstico secundario: no cambia ninguna letra (instrucción "
                     "del autor del 3-dic)",
        "sn_sensitivity": "con cada conjunto alternativo de supernovas en lugar de DES-Dovekie (mismas BAO y mismo CMB), si al "
                          "correr sus bytes coinciden con el sha256 de su manifiesto: T, ΔBIC y la distancia de la proyección del "
                          "contacto a la región del 95 % propia de ese conjunto; sin letra, sin bootstrap y sin bloquear el "
                          "contraste principal (un conjunto no disponible se publica como tal)",
    },
}


# ------------------------------------------------------------------ utilidades
def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _protocol_sha() -> dict:
    return {f: _sha(ROOT / f) for f in PROTOCOL_FILES}


def _git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_plain(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(doc), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def growth_design() -> dict:
    """Los redshifts y los errores de la compilación de fσ8 del repositorio (11 puntos). Los valores no se devuelven."""
    from scripts.download_data import FSIGMA8_TABLE
    rows = [ln.split() for ln in FSIGMA8_TABLE.splitlines() if ln.strip() and not ln.startswith("#")]
    return {"z": [float(r[0]) for r in rows], "sigma": [float(r[2]) for r in rows]}


def growth_observed() -> list:
    """Los fσ8 medidos. FALLA CERRADO sin la preinscripción congelada."""
    if not PREREG.exists():
        raise SystemExit("FALLO CERRADO: sin la preinscripción congelada no se leen los valores de fσ8")
    from scripts.download_data import FSIGMA8_TABLE
    return [float(ln.split()[1]) for ln in FSIGMA8_TABLE.splitlines() if ln.strip() and not ln.startswith("#")]


# ------------------------------------------------------------------ lo que se declara
def arms_table() -> dict:
    cat = B.catalogue_arms()
    return {"arms": [{"name": a.name, "laws": list(a.laws), "role": a.role, "free": list(a.free), "label": a.label}
                     for a in cat["arms"]], "equivalent": cat["equivalent"]}


def camb_check_summary() -> dict | None:
    """Resumen de la verificación del CMB comprimido frente a CAMB (scripts/check_cmb_compression_camb.py; CAMB no está en
    el CI, así que el resumen se lee del JSON escrito y su sha256 queda en el borrador)."""
    if not CAMB_CHECK.exists():
        return None
    d = _read(CAMB_CHECK)
    a, pts = d["anchor"], d["points"]

    def at_anchor(r, key):
        return abs(r[key] - a[key]) < 1e-12

    late = [r for r in pts if r["family"] == "w0waCDM" or (at_anchor(r, "omega_m") and at_anchor(r, "omega_b"))]
    wb = [r for r in pts if r["family"] == "ΛCDM" and at_anchor(r, "omega_m") and at_anchor(r, "h")]
    wm = [r for r in pts if r["family"] == "ΛCDM" and at_anchor(r, "omega_b") and at_anchor(r, "h")]
    return {"file": _rel(CAMB_CHECK), "sha256": _sha(CAMB_CHECK), "camb_version": d["camb_version"], "n_points": len(pts),
            "tolerance_sigma": d["tolerance_sigma"], "worst_sigma": {k: round(v, 4) for k, v in d["worst_sigma"].items()},
            "pass": bool(d["pass"]),
            "late_time_and_h_max_sigma": round(max(max(abs(r["dR_sigma"]), abs(r["dlA_sigma"])) for r in late), 4),
            "omega_b_only_max_sigma": round(max(abs(r["dlA_sigma"]) for r in wb), 4),
            "omega_m_only_max_sigma": round(max(abs(r["dlA_sigma"]) for r in wm), 4),
            "anchor_ratio_code_over_camb": {k: round(v, 6) for k, v in d["anchor_ratio_code_over_camb"].items()}}


def r8b_check_summary() -> dict:
    """Summarise the selected R8-B CAMB validation without replacing the historical failed check."""
    if not R8B_CHECK.exists():
        raise FileNotFoundError(f"Falta evidencia CAMB R8-B: {R8B_CHECK}")
    d = _read(R8B_CHECK)
    a = d["summary"]
    if d["published_check"]["pass"] is not False or d["pass"] is not True:
        raise ValueError("R8-B necesita fallo histórico intacto y validación posterior superada")
    if a["V1"]["n"] != 64 or a["V2"]["n"] != 10:
        raise ValueError("Conjunto de validación R8-B modificado")
    return {"selected": "R8-B", "file": _rel(R8B_CHECK), "sha256": _sha(R8B_CHECK),
            "camb_version": d["camb_version"],
            "training_points": d["correction"]["n_training_points"],
            "validation_points": a["V1"]["n"] + a["V2"]["n"],
            "a_b": round(d["correction"]["a_b"], 12),
            "a_m": round(d["correction"]["a_m"], 12),
            "tolerance_sigma": d["declared_before"]["tolerance_sigma"],
            "max_sigma_validation": round(max(a["V1"]["l_A_first_order"], a["V2"]["l_A_first_order"]), 9),
            "max_sigma_validation_R": round(max(a["V1"]["R"], a["V2"]["R"]), 9),
            "pass": True, "historical_pass": False,
            "historical_max_sigma": round(d["published_check"]["worst_sigma"]["l_A"], 9),
            "source": "CAMB 2.0.5; 27 puntos de entrenamiento, 74 de validación; sin datos observacionales",
            "validated_domain": "±3σ de (ω_m, ω_b, h) alrededor del ancla de Planck (σ = 0.0013, 0.00015 y 0.006), y w0waCDM en "
                                "las esquinas ±3σ de (ω_b, ω_m); fuera de ese dominio el factor extrapola (en las esquinas a "
                                f"±4σ, {round(a['extrapolation_4sigma']['l_A_first_order'], 4)}σ, sin puerta)",
            "reading": "comprobación interna (E8): consistencia numérica de la compresión con CAMB, con sus mismos supuestos de "
                       "fondo, dentro del dominio validado; no es una validación cosmológica independiente"}


def instruction_paragraph(tag: str) -> str:
    return next(ln[2:] for ln in INSTRUCTION.read_text(encoding="utf-8").splitlines() if ln.startswith(f"> **{tag}:**"))


def declared() -> dict:
    cal = I.cmb_calibration()
    table = arms_table()
    secondary = [a["name"] for a in table["arms"] if a["role"] == "secundario"]
    return {
        "title": "R8 — el catálogo de conversión ECV–MCV frente a DESI DR2 + DES-Dovekie + CMB",
        "what": "Si una ley de conversión entre la ECV y la MCV, con sus constantes en el dominio declarado, explica mejor que "
                "ΛCDM la expansión medida y queda dentro de la región que los datos prefieren en el plano (w0, wa), sin romper "
                "la conservación, la positividad de las densidades, la estabilidad ni el crecimiento.",
        "author_decisions": {
            "selection_r8b": {"file": _rel(R8B_DECISION), "sha256": _sha(R8B_DECISION),
                              "literal": "Procede con la opción R8 B",
                              "confirmation_to_claude_code": "Vuelve a realizarlo y procede con la opción r8B",
                              "scope": "selección para preparar borrador nuevo; no es aprobación para congelar ni ejecutar",
                              "custody": "la primera frase la registró la sesión que abrió la PR #79; la segunda la escribió el "
                                         "autor en la sesión de Claude Code el 5-dic. Solo esas dos frases son del autor"},
            "decision_8": {"file": "docs/decisiones_autor_2026-11-13.md", "sha256": _sha(DECISION_8),
                           "summary": "catálogo completo, con el contacto Tc+E2 como hipótesis principal declarada antes; las nueve "
                                      "leyes como alternativas secundarias con corrección por multiplicidad; la conversión constante "
                                      "solo como control fenomenológico; todo congelado antes de consultar los datos"},
            "r8": {"file": "docs/decisiones_autor_2026-11-14_r8.md", "sha256": _sha(DECISIONS_R8),
                   "summary": ["1: constantes en [0, 1] para la letra, con extensión exploratoria sin letra",
                               "2: A, B, C e INDETERMINADO por mejora significativa frente a ΛCDM y compatibilidad con la región "
                               "conjunta del 95 % de (w0, wa); la significación se calibra para la relación real entre los modelos",
                               "3: cierre principal de las perturbaciones, la conversión traza los halos (δQ = Q·δ_M); el homogéneo, "
                               "sensibilidad sin letra",
                               "4: el borrador se revisa antes de congelar; después, commit con sha256 y solo entonces los datos"]},
            "instruction_3dic": {"file": "docs/instruccion_autor_2026-12-03.md", "sha256": _sha(INSTRUCTION),
                                 "r8": instruction_paragraph("R8"),
                                 "note": "instrucción de protocolo del autor (no un acta ontológica): confirma la decisión 2 como "
                                         "regla de letras, el ΔBIC como diagnóstico secundario sin letra y las sensibilidades a "
                                         "otras supernovas sin letra"},
        },
        "model": {
            "background": ["ρ̇_M + 3Hρ_M = +Q,  ρ̇_E = −Q,  Q = q(z)·H·ρ_E; bariones (∝ a⁻³) y radiación (∝ a⁻⁴) conservados aparte",
                           "en u = ln(1 + z) y unidades de ρ_c0: y_E(u) = Ω_E0·exp(∫₀ᵘ q du'),  M(u) = y_M·a³ = Ω_M0 − ∫₀ᵘ q·y_E·e^{−3u'} du'",
                           "E² = Ω_b·e^{3u} + Ω_r·e^{4u} + M·e^{3u} + y_E, con el cierre plano impuesto hoy: E(0) = 1 exacto",
                           "antes de z_ini, Q = 0: física estándar con la materia temprana Ω_b + M(z_ini), que es la que ve el CMB"],
            "contact": "q_contacto(z) = ξ·q_Tc(z) − q_E2(z): la condensación lleva la constante ξ; la evaporación E2 no lleva "
                       "constante (su normalización es la de la ley del borde). Con ξ = 0 queda la evaporación: el contacto no "
                       "contiene a Q = 0. Lo comprueba tests/test_ecv_mcv_background.py.",
            "profiles": "q_ley(z) de cosmology.halo_exchange.law_profiles con la configuración recomendada de PR-65; son los "
                        "mismos números que results/2026-10-24_halo_exchange/results.json dejó escritos",
            "composition": "cosmology.halo_exchange.combine: las de escape se restan; el barrido (T3) se alimenta de la acreción "
                           "y de las leyes por halo, q = s·q_acc + (1 + s)·q_halo + q_fuera, s = (ξ_s/2)/(1 − ξ_s/2); T3 y Tc "
                           "comparten constante cuando van juntos",
            "setup": asdict(Setup()), "fiducial_for_profiles": dict(COSMO), "n_u": B.N_U, "F_BH": F_BH,
            "first_order": "los perfiles se calculan una vez en el fondo fiducial de Planck 2018 y el fondo responde exactamente a "
                           "ellos; no se recalculan la función de masa ni las tasas por halo en el fondo modificado (error de "
                           "segundo orden en la conversión)",
        },
        "arms": {**table, "principal": "Tc+E2", "secondary": secondary, "control": "Q0 (sin intercambio; ΛCDM plano)",
                 "reference": "CPL (w0waCDM): w(a) = w0 + wa·(1 − a)",
                 "phenomenological_control": "conversión constante en tiempo cósmico, ρ̇_E = −κ·H0·ρ_c0 con la energía entrando en "
                                             "la MCV, κ ∈ [0, 0.6]; sin letra y fuera de la familia",
                 "equivalence_note": "E4 está acotada por F_BH = 1e-5 (mueve la materia temprana 2e-5): es indistinguible de no "
                                     "tenerla, así que E4 ≡ Q0 y X+E4 ≡ X; no se contrastan aparte ni cuentan en la multiplicidad",
                 "law_ontology": {k: {kk: v[kk] for kk in ("nombre", "donde", "encaje")} for k, v in LAW_ONTOLOGY.items()}},
        "domain": {"constants": "[0, 1] para toda constante libre (ξ, ξ_t, ξ_s, ξ_4, ξ_e): restricción operativa de la "
                                "preinscripción, no una afirmación de que sean eficiencias acotadas por la unidad",
                   "common": {n: [lo, hi] for n, lo, hi in zip(I.COMMON, I.COMMON_LO, I.COMMON_HI)},
                   "cpl": {"w0": [-3.0, 1.0], "wa": [-3.0, 2.0], "constraint": "w0 + wa < 0"}},
        "data": {
            "blocks": {"bao": "DESI DR2, vector ALL_GCcomb de 13 componentes con su covarianza (data/raw/desi_dr2)",
                       "sn": "DES-Dovekie, 1820 supernovas, covarianza inversa STAT+SYS, M marginalizada analíticamente como el "
                             "script oficial (data/raw/des_dovekie)",
                       "cmb": "Planck 2018 TT,TE,EE+lowE comprimido: R, l_A y ω_b de Chen, Huang y Wang (2019), gaussiano diagonal "
                              "como en cosmology/extended_likelihoods.py",
                       "growth": "compilación de fσ8 del repositorio (11 puntos, errores diagonales; scripts/download_data.py); "
                                 "no entra en el ajuste: es una condición"},
            "manifests": {m: _sha(ROOT / m) for m in DATA_MANIFESTS},
            "r_d": "r_d = 147.05·(ω_b/0.02236)^−0.13·(ω_m/0.1432)^−0.23·(N_eff/3.04)^−0.1 Mpc (Brieden, Gil-Marín y Verde 2023; "
                   "la que usa DESI), evaluada en la materia TEMPRANA; frente a CAMB 2.0.5, fuera de la suite: 0.02 % en el ancla",
            "cmb_definitions": "z* de Hu y Sugiyama; R = √Ω_m,temprana·χ(z*); l_A = π·χ(z*)/r_s(z*), r_s con c_s = c/√(3(1 + R_b))",
            # a 12 decimales: la integral numérica cambia el último bit según la versión de numpy/scipy (CI con 3.10)
            "cmb_calibration": {"anchor": cal["anchor"], "factor_R": round(cal["R"], 12), "factor_l_A": round(cal["l_A"], 12),
                                "why": "los priors resumen el posterior ΛCDM de Planck, así que en el ΛCDM medio de Planck (H0 = "
                                       "67.27, Ω_m·h² = 0.1432, Ω_b·h² = 0.02236; Planck 2018 VI, tabla 2) deben valer sus valores "
                                       "centrales. Este código reproduce R a 3e-5 sin tocar nada, pero l_A queda un 0.275 % por "
                                       "encima (9σ): el horizonte sonoro de quienes derivaron los priors no es el de la integral "
                                       "simple. Sin corregirlo, ΛCDM tendría que desplazar (Ω_m, h) para absorber el desajuste y "
                                       "cualquier modelo con libertad tardía mejoraría por un artefacto. Los dos factores son "
                                       "iguales para todos los modelos."},
            "sn_compression": "g(z) = 5·log10(χ/z) interpolada desde 48 nodos; exacta salvo esa interpolación (puerta: 48 frente a "
                              "96 nodos)",
            "early_physics": "hipótesis declarada: la conversión actúa solo a z < z_ini = 6, así que r_d, z* y r_s(z*) son los de "
                             "la física estándar con la materia temprana",
            "cmb_check_vs_camb": camb_check_summary(),
            "cmb_correction_r8b": r8b_check_summary(),
            "sn_sensitivity": {k: {"what": v["what"], "manifest": v["manifest"],
                                   "rule": "entra solo si al correr sus bytes coinciden con el sha256 de su manifiesto; si no, se "
                                           "publica como no disponible"} for k, v in I.SN_SENSITIVITY.items()},
        },
        "statistics": {
            "fit": "mínimos cuadrados con cotas sobre el vector blanqueado, desde 3 puntos de partida (una constante) o 5 (dos); "
                   "parámetros comunes (Ω_m, h, ω_b) más las constantes del brazo, o (w0, wa) en la referencia",
            "statistic": "T = χ²_mín(Q0) − χ²_mín(brazo), los dos sobre los mismos datos",
            "calibration": "bootstrap paramétrico bajo el mejor ajuste de Q0: cada réplica es el vector teórico del nulo más ruido "
                           "normal estándar en el espacio blanqueado, y en ella se reajustan el control y todos los brazos. "
                           "p = (1 + #{T* ≥ T_obs − 1e-6})/(B + 1). No se usa Wilks: el contacto no contiene a ΛCDM y las "
                           "constantes tienen cota.",
            "principal": "el contacto se contrasta solo, a α = 0.05, sin corrección",
            "secondary": "los secundarios se corrigen con Holm a α = 0.05 sobre su familia; un secundario significativo se anota "
                         "como vía de revisión de la teoría, nunca como predicción",
            "region": "región conjunta del 95 %: {(w0, wa): χ²_perfil(w0, wa) − χ²_mín ≤ 5.991} del ajuste w0waCDM a los mismos "
                      "datos, con (Ω_m, h, ω_b) perfilados",
            "projection": "la proyección de un brazo es el w0waCDM que mejor reproduce su vector teórico SIN RUIDO, evaluado en "
                          "su mejor ajuste, con la covarianza del diseño; se define sin datos. Su fidelidad F es el χ² de ese "
                          "ajuste.",
            "compatibility": "si F ≤ 1, el brazo está en la región si su proyección lo está; si F > 1, el plano no lo resume y "
                             "decide el criterio directo χ²_mín(brazo) − χ²_mín(w0waCDM) ≤ 5.991. Se informa siempre de los dos.",
        },
        "physical_conditions": {
            "conservacion": "la misma ley resuelta por la cuadratura y por un integrador adaptativo independiente coincide a 1e-7 "
                            "en y_E, en la masa comóvil de MCV y en E²; dE²/du sin término de Q a 1e-6; E(0) = 1 a 1e-12",
            "densidades": "ρ_E > 0 y ρ_M > 0 en todo [0, z_ini] y Ω_M,temprana > 0; los puntos que no lo cumplen quedan fuera del "
                          "ajuste",
            "closure": {"principal": "la conversión traza los halos, δQ = Q·δ_M (decisión 3): δ_M' = −Θ, sin dilución",
                        "sensitivity": "homogéneo, δQ = 0: δ_M' = −Θ − γ·δ_M (vacío interactuante geodésico); sin letra",
                        "system": "δ_b' = −Θ;  δ_M' = −Θ − (1 − b)·γ·δ_M;  ν' = −b_ν·(Q/Hρ_c0)·δ_M;  Θ' = −(2 + dlnE/dx)·Θ − "
                                  "(3/2)·(y_M·δ_M + y_b·δ_b − 2ν)/E²,  con x = ln a, Θ = θ/H, γ = Q/(Hρ_M), ν = δρ_E/ρ_c0",
                        "covariant_check": "Con la ECV como vacío puro (T = −ρ_E·g, que es lo que supone ρ̇_E = −Q), la conservación "
                                           "covariante fija el intercambio de energía y momento: Q_μ = −∇_μρ_E. Dos consecuencias. "
                                           "(1) La energía que gana la MCV en un sitio la pierde la ECV en ese sitio: con el cierre "
                                           "de halos queda un déficit de ECV ligado a cada halo, que gravita con peso −2. (2) El "
                                           "gradiente de ese déficit ejerce sobre la materia la fuerza ∇ρ_E/ρ_M. Si el déficit "
                                           "fuese un campo suave a gran escala, esa fuerza crecería como k² y borraría o "
                                           "desestabilizaría toda la estructura (es el problema conocido de la materia oscura "
                                           "unificada). La formulación que se adopta es la de halo compensado: el déficit es una "
                                           "estructura alrededor de cada halo, la fuerza es interna al sistema halo + burbuja "
                                           "(la fuerza de la ECV en el borde de PR-62 a PR-64) y no deja fuerza neta a gran "
                                           "escala. Es una hipótesis declarada, no una derivación.",
                        "deficit_variants": {"ligado": "vacío puro: el déficit queda en el halo y entra en Poisson (b_ν = 1)",
                                             "reservorio": "la ECV se rehomogeneiza (b_ν = 0); exige un flujo de energía en la ECV "
                                                           "cuyo momento la ontología no especifica"}},
            "estabilidad": "en el cierre principal, sobre [0, z_ini]: la fuente efectiva de la gravedad no cambia de signo, "
                           "(y_M·δ_M + y_b·δ_b − 2ν)/(y_M·δ_M + y_b·δ_b) > 0, y el ritmo de crecimiento f = −Θ/δ_m queda en (0, 2]",
            "crecimiento": "fσ8(z) = σ8,fid·(−Θ(z))/δ_fid(0), con σ8,fid = 0.811 y la amplitud primordial del fiducial de Planck "
                           "2018; condición: χ²_fσ8(brazo) − χ²_fσ8(Q0) ≤ 3.84 en el cierre principal, cada uno en su mejor ajuste "
                           "del fondo. Se informa también del χ² absoluto.",
            "three_valued": "estabilidad y crecimiento se evalúan con las dos variantes del déficit: se cumplen si las dos las "
                            "cumplen, se incumplen si las dos las incumplen, y quedan sin decidir si discrepan (el resultado "
                            "dependería de la física del momento que falta), lo que lleva a INDETERMINADO",
        },
        "gates": ["cada ajuste converge y, relanzado desde su mejor punto, repite su χ² a 1e-6",
                  "con la rejilla de u al doble (1025 puntos) el χ² en el mejor ajuste cambia menos de 1e-3",
                  "con 96 nodos de supernovas en vez de 48 el χ² del control cambia menos de 1e-3",
                  "los perfiles congelados coinciden a 1e-12 con los recalculados",
                  "calibración previa a los datos: con el diseño real y un nulo sintético, el bootstrap de una ley anidada de "
                  "juguete da la mezcla de frontera (fracción en la cota entre 0.40 y 0.60; P(T > 2.706) entre 0.02 y 0.09)",
                  "menos del 1 % de las réplicas del bootstrap con algún ajuste sin converger",
                  "el punto publicado (w0, wa) = (−0.803, −0.72) cae dentro de la región del 95 % propia: si no, la verosimilitud "
                  "de este repositorio no es equivalente a la publicada",
                  "ninguna distancia a la región es negativa (el ajuste w0waCDM encontró su mínimo)"],
        "letter_rule": {"A": "mejora significativa frente a Q0 (p < 0.05), dentro de la región conjunta del 95 % y todas las "
                             "condiciones físicas",
                        "B": "mejora significativa y condiciones físicas, fuera de la región",
                        "C": "sin mejora significativa, o con alguna condición física incumplida",
                        "INDETERMINADO": "falla una puerta del instrumento, no hay calibración válida o una comprobación necesaria "
                                         "queda sin decidir",
                        "order": "primero la calibración; sin mejora significativa es C sin más; con mejora, una condición "
                                 "incumplida da C, una sin decidir da INDETERMINADO, y si todas se cumplen la región decide entre A y B",
                        "scope": "la letra es del contacto, con ξ ∈ [0, 1]; los secundarios llevan la misma regla con la "
                                 "significación corregida por Holm y la etiqueta «exploratorio»"},
        "no_letter": {
            "extension": "para saber qué haría falta fuera del dominio: cada brazo se reajusta con sus constantes hasta 20 (hasta "
                         "1.9 si lleva el barrido, que diverge en ξ_s = 2) y, en los de una constante, se recorre de 1 a la cota "
                         "anotando el primer valor cuya proyección entra en la región. No lleva letra, no cambia el resultado "
                         "principal y no puede usarse para declarar validado un mecanismo que falló en [0, 1].",
            "sensitivity": {"closure": "cierre homogéneo", "data": "sin el bloque del CMB (h queda como calibración libre de la "
                            "escala de las BAO; ω_b fijo en el ancla)", "setups": dict(ALTERNATIVES)},
            "phenomenological_control": "la conversión constante: su ajuste y su proyección, sin bootstrap",
            "diagnostics": "el ΔBIC de cada brazo frente a Q0 y la sensibilidad a otras supernovas (reglas, "
                           "diagnostics_without_letter)",
        },
        "stage_2": "Cuando DESI publique el resultado de su sondeo completo, se aplicará esta misma regla con el instrumento "
                   "congelado: con la verosimilitud pública si existe o, si no, con la media y la covarianza publicadas de (w0, wa) "
                   "y las proyecciones calculadas con el nuevo diseño. Entrará como una preinscripción nueva que cite esta.",
        "known_before_freeze": [
            "El dato publicado, (w0, wa) = (−0.803, −0.72) con wa/(1 + w0) = −3.65, y que ΛCDM queda a unas 3σ de él.",
            "Las dos leyes de referencia del plan: la conversión constante da wa/(1 + w0) entre −0.67 y −1.27 (con conservación, "
            "−0.77 y −1.06 para w0 = −0.90 y −0.803) y la exponencial entre −0.52 y −0.68: con ellas la letra esperada era C.",
            "PR-65: con ξ entre 0.1 y 1 el contacto cambia la materia de hoy entre −0.6 % y +4.5 %.",
            "Del experimento real se han usado las covarianzas y los redshifts (el diseño), y los valores centrales del CMB "
            "comprimido junto con el ΛCDM medio de Planck para fijar la definición de l_A.",
            "NO se ha ajustado ninguna ley del catálogo a un dato, ni se ha hecho el ajuste w0waCDM propio, ni se ha trazado "
            "el lugar de ninguna ley en el plano. El instrumento se ha probado con datos sintéticos; los brazos del catálogo, "
            "solo sobre nulos sintéticos (un ΛCDM con ruido).",
            "En uno de esos ensayos el ruido llevó al contacto a su cota, ξ = 1, y su proyección quedó en (w0, wa) ≈ (−0.97, "
            "−0.03): es la única proyección de una ley del catálogo que se ha visto, y concuerda con la expectativa que ya daba "
            "PR-65. No se ha cambiado nada después de verla.",
            "R8-B (5-dic): la comprobación de 33 puntos con la compresión anterior sigue en pass = false (0.1018σ frente a "
            "0.1σ). El factor de primer orden de l_A se ajustó a sus 27 puntos ΛCDM y, en 74 puntos nuevos de CAMB, queda en "
            "0.0020σ con la misma tolerancia. Son cálculos de teoría, sin datos.",
            "Para decidir entre R8-A y R8-B se ajustaron Q0, el contacto y w0waCDM a 100 conjuntos SINTÉTICOS de Q0 (diseño del "
            "ensayo, ningún valor observado): la elección de la compresión movió la T del contacto como mucho 0.0052 y los "
            "mejores ajustes menos de 7·10⁻⁵ en Ω_m y h. No se ha mirado ninguna letra con datos.",
        ],
        "declared_expectation": "Con ξ ≤ 1 el contacto mueve la materia menos de un 5 %; para llegar a w0 ≈ −0.8 haría falta "
                                "convertir del orden de la mitad de la materia de hoy. Se espera C para el contacto.",
        "not_claimed": [
            "Una A diría que el contacto supera los criterios preinscritos de R8; no demostraría la ontología del MCMC ni la "
            "emergencia primordial de sus dimensiones (decisión 2).",
            "Una compatibilidad no es una señal (E13), y una comprobación interna no es una demostración física (E8).",
            "La letra no vale fuera de [0, 1]: lo que ocurra en la extensión no valida nada.",
            "Un secundario que mejore no es una predicción del MCMC: es una vía de revisión, declarada después del dato.",
            "El cierre de halos compensado, la física temprana estándar y el primer orden en la ley son hipótesis declaradas.",
        ],
        "prohibitions": {"no_data_before_freeze": True, "no_threshold_tuning": True, "no_law_selection_by_best_fit": True,
                         "changes_after_freeze_need_a_new_non_blind_round": True},
        "rules": RULES,
    }


DECIDED_3DIC = [
    ("La regla de letras",
     "Rige tu decisión 2 del 14-nov: mejora con p < 0.05 calibrada por bootstrap, región conjunta del 95 % de (w0, wa) y "
     "condiciones físicas. La regla del plan del 29-nov (ΔBIC ≤ −6, |ΔBIC| < 6, ΔBIC ≥ +6) no la sustituye: el ΔBIC = −T + "
     "Δk·ln n (n = 1836 datos) se publica para cada brazo como diagnóstico secundario, sin letra (instrucción del 3-dic)."),
    ("La sensibilidad a otras supernovas",
     "Union3, Pantheon+ y DES-SN5YR sustituyen a DES-Dovekie con las mismas BAO y el mismo CMB, sin letra, sin bootstrap y sin "
     "bloquear el contraste principal (instrucción del 3-dic). Para cada una se publican T, el ΔBIC y la distancia de la "
     "proyección del contacto a la región del 95 % propia. Cada conjunto entra solo si al correr sus bytes coinciden con su "
     "manifiesto. Union3 está en el repositorio y verificado: 22 nodos de μ(z) con su covarianza inversa. Pantheon+ se baja "
     "con scripts/download_data.py pantheon y sus sha256 están fijados; en este clon no están sus bytes. Se usa con zHD > 0.01 "
     "y sin los calibradores de SH0ES. DES-SN5YR original no está ingerido: sin manifiesto con versión, bytes y sha256 queda "
     "fuera."),
]

DECIDED_5DIC = [
    ("La compresión del CMB: R8-B",
     "Elegiste R8-B («Procede con la opción R8 B»; a Claude Code: «Vuelve a realizarlo y procede con la opción r8B»). El "
     "factor de l_A lleva el primer orden en ω_b y en la materia temprana ω_m,early, la que ve el CMB; R y ω_b no cambian. "
     "La comprobación de 33 puntos con la compresión anterior queda publicada con pass = false, y la de R8-B se añade "
     "aparte. La selección prepara este borrador: no lo aprueba ni lo congela."),
]

REVIEW_POINTS = [
    ("El cierre de halos y la conservación covariante de energía y momento",
     "Tu decisión 3 pide verificarla y deja el resultado en INDETERMINADO si no hay formulación consistente. La comprobación "
     "está en el apartado de condiciones físicas: con la ECV como vacío puro, que la conversión trace los halos obliga a un "
     "déficit de ECV ligado a cada halo, y solo es viable si ese déficit es una estructura compensada alrededor del halo y no un "
     "campo suave (un campo suave daría una fuerza que crece como k²). Adopto esa formulación como hipótesis declarada y evalúo "
     "estabilidad y crecimiento con sus dos variantes (déficit ligado y reservorio); si discrepan, INDETERMINADO. Si no aceptas "
     "la formulación de halo compensado, por tu propia regla la letra del contacto sería INDETERMINADO con cualquier dato."),
    ("El alcance de la validación de R8-B",
     "La validación compara con CAMB con sus mismos supuestos de fondo (neutrinos sin masa, N_eff = 3.046, T_CMB = 2.7255 K): "
     "dice que la compresión corregida es consistente con CAMB en ±3σ de (ω_m, ω_b, h) alrededor del ancla, no que el CMB "
     "comprimido sea una validación cosmológica independiente. Los mejores ajustes quedan anclados por los priors del CMB, "
     "pero con conversión la materia temprana se aparta de la de hoy (con el contacto y ξ = 1 en el ancla, ω_m,early queda "
     "0.0069 por debajo de Ω_m·h², unos 5σ del prior de ω_m) y en la extensión exploratoria (constantes hasta 20) puede salir "
     "del dominio validado: allí el factor extrapola, linealmente. Si lo prefieres, se puede publicar sin letra dónde cae la "
     "ω_m,early de cada mejor ajuste respecto de ese dominio."),
    ("El CMB comprimido que ya tenía el repositorio",
     "Al validar encontré que cosmology/extended_likelihoods.py integra la distancia a z* con trapecios en 3000 puntos "
     "lineales en z y la sobrestima un 0.17 % (5.7σ en l_A), además del desajuste de definición anterior. R8 no lo usa ni lo "
     "toca. Afecta a los ajustes anteriores con ese bloque y lo dejo señalado como tarea aparte."),
    ("La condición de crecimiento",
     "Es relativa al control: χ²_fσ8(brazo) − χ²_fσ8(Q0) ≤ 3.84, con la compilación de 11 puntos del repositorio (errores "
     "diagonales) y σ8 fijada por la amplitud primordial del fiducial de Planck. Una condición absoluta dependería de si la "
     "propia compilación está en tensión con ΛCDM."),
    ("La condición de estabilidad", "Fuente efectiva de la gravedad positiva y ritmo de crecimiento en (0, 2] en todo [0, z_ini]."),
    ("La proyección al plano y su fidelidad",
     "Si el w0waCDM no reproduce al brazo a mejor que χ² = 1, decide el criterio directo frente al mejor w0waCDM."),
    ("El bootstrap", "2000 réplicas con todos los brazos; si el p del contacto cae entre 0.03 y 0.07, 20 000 réplicas con el "
                     "control y el contacto, y decide ese valor."),
    ("La familia de secundarios", "26 brazos (9 leyes sueltas menos E4, el barrido con condensación y 17 combinaciones de dos "
                                  "sentidos), corregidos con Holm."),
    ("La puerta del punto publicado", "Si (−0.803, −0.72) queda fuera de la región del 95 % propia, INDETERMINADO: el CMB "
                                      "comprimido de Planck 2018 no sería equivalente a la combinación publicada."),
    ("El primer orden en la ley y z_ini = 6", "Los perfiles son los de PR-65 en el fondo fiducial; z_ini = 20 va como sensibilidad."),
    ("La segunda etapa", "La misma regla, con el instrumento congelado, cuando DESI publique su resultado final."),
]


def render_md(doc: dict, sha: str | None) -> str:
    frozen = sha is not None
    R = doc["rules"]
    L = [f"# {doc['title']}", ""]
    if frozen:
        L += [f"**Preinscripción CONGELADA.** sha256 del JSON: `{sha}`. Cualquier cambio posterior que pueda afectar al resultado "
              "exige una ronda nueva, declarada no ciega.", ""]
    else:
        L += ["**BORRADOR, sin congelar.** No se ha leído ningún dato observacional ni se ha ejecutado ningún ajuste con datos. "
              "Este documento es el que el autor revisa antes de la congelación (decisión 4 de R8).", ""]
    L += ["## 1. Qué se contrasta", "", doc["what"], "",
          "## 2. Decisiones del autor", "",
          f"- Decisión 8 (13-nov), `{doc['author_decisions']['decision_8']['file']}` (sha256 `{doc['author_decisions']['decision_8']['sha256'][:12]}…`): "
          f"{doc['author_decisions']['decision_8']['summary']}.",
          f"- Decisiones 1 a 4 de R8 (14-nov), `{doc['author_decisions']['r8']['file']}` (sha256 `{doc['author_decisions']['r8']['sha256'][:12]}…`):"]
    L += [f"  - {s}." for s in doc["author_decisions"]["r8"]["summary"]]
    selection = doc["author_decisions"].get("selection_r8b")
    if selection:
        L += [f"- Selección técnica R8-B (5-dic), `{selection['file']}` (sha256 `{selection['sha256'][:12]}…`): "
              f"«{selection['literal']}» y, a Claude Code, «{selection['confirmation_to_claude_code']}»; {selection['scope']}. "
              f"Custodia: {selection['custody']}."]
    ins = doc["author_decisions"].get("instruction_3dic")
    if ins:
        L += [f"- Instrucción del 3-dic, `{ins['file']}` (sha256 `{ins['sha256'][:12]}…`), {ins['note']}:", "", f"  > {ins['r8']}"]
    m = doc["model"]
    L += ["", "## 3. El modelo", "", "**El fondo.**", ""] + [f"- {s}" for s in m["background"]]
    L += ["", f"**El contacto.** {m['contact']}", "", f"**Los perfiles.** {m['profiles']}. Configuración: " +
          ", ".join(f"{k} = {v}" for k, v in m["setup"].items()) + ".", "", f"**La composición.** {m['composition']}.", "",
          f"**Aproximación declarada.** {m['first_order']}.", ""]
    a = doc["arms"]
    L += ["## 4. Los brazos", "", f"- **Principal:** el contacto, `{a['principal']}`, con una constante ξ.",
          f"- **Control explícito:** {a['control']}.", f"- **Referencia:** {a['reference']}.",
          f"- **Control fenomenológico:** {a['phenomenological_control']}.", f"- **Equivalencias:** {a['equivalence_note']}.", "",
          f"**Secundarios ({len(a['secondary'])}).**", "", "| brazo | leyes | constantes libres |", "|---|---|---|"]
    L += [f"| {x['name']}{' (' + x['label'] + ')' if x['label'] else ''} | {' + '.join(x['laws'])} | {', '.join(x['free']) or 'ninguna'} |"
          for x in a["arms"] if x["role"] == "secundario"]
    d = doc["domain"]
    L += ["", "## 5. Dominio", "", f"- Constantes: {d['constants']}.",
          "- Parámetros comunes: " + ", ".join(f"{k} ∈ [{v[0]}, {v[1]}]" for k, v in d["common"].items()) + ".",
          f"- Referencia: w0 ∈ {d['cpl']['w0']}, wa ∈ {d['cpl']['wa']}, {d['cpl']['constraint']}.", ""]
    dt = doc["data"]
    L += ["## 6. Datos y verosimilitud", ""] + [f"- **{k}:** {v}." for k, v in dt["blocks"].items()]
    L += ["", f"**r_d.** {dt['r_d']}.", "", f"**Definiciones del CMB.** {dt['cmb_definitions']}.", "",
          f"**Calibración del CMB.** {dt['cmb_calibration']['why']} Factores: R × {dt['cmb_calibration']['factor_R']:.6f}, "
          f"l_A × {dt['cmb_calibration']['factor_l_A']:.6f}.", "", f"**Supernovas.** {dt['sn_compression']}.", "",
          f"**Física temprana.** {dt['early_physics']}.", ""]
    cc = dt.get("cmb_check_vs_camb")
    if cc:
        L += [f"**El CMB comprimido frente a CAMB** (`{cc['file']}`, sha256 `{cc['sha256'][:12]}…`, CAMB {cc['camb_version']}, "
              f"{cc['n_points']} puntos). Variación del desajuste respecto del ancla: máx {cc['worst_sigma']['R']}σ en R y "
              f"{cc['worst_sigma']['l_A']}σ en l_A (tolerancia {cc['tolerance_sigma']}σ: {'pasa' if cc['pass'] else 'NO pasa'}); "
              f"frente a la expansión tardía y h, {cc['late_time_and_h_max_sigma']}σ; solo ω_b, {cc['omega_b_only_max_sigma']}σ; "
              f"solo ω_m, {cc['omega_m_only_max_sigma']}σ.", ""]
    r8b = dt.get("cmb_correction_r8b")
    if r8b:
        L += [f"**R8-B seleccionada para el nuevo borrador** (`{r8b['file']}`, sha256 `{r8b['sha256'][:12]}…`, "
              f"CAMB {r8b['camb_version']}). Corrección lineal de l_A sobre ω_m de materia temprana y ω_b. "
              f"Coeficientes a_b={r8b['a_b']:.9f}, a_m={r8b['a_m']:.9f}. "
              f"{r8b['training_points']} puntos de entrenamiento y {r8b['validation_points']} de validación; "
              f"máximo {r8b['max_sigma_validation']:.6f}σ en l_A y {r8b['max_sigma_validation_R']:.6f}σ en R frente al límite "
              f"{r8b['tolerance_sigma']:.1f}σ: {'pasa' if r8b['pass'] else 'NO pasa'}. Control histórico NO superado "
              f"({r8b['historical_max_sigma']:.6f}σ). Dominio validado: {r8b['validated_domain']}. Lectura: {r8b['reading']}. "
              "Esta selección no congela ni aprueba R8.", ""]
    L += ["**Sensibilidad a otras supernovas (sin letra).**", ""]
    L += [f"- **{k}:** {v['what']}; {v['rule']}." for k, v in dt["sn_sensitivity"].items()]
    L += [""]
    st = doc["statistics"]
    L += ["## 7. Estadística", ""] + [f"- **{k}:** {v}" for k, v in (
        ("Ajuste", st["fit"]), ("Estadístico", st["statistic"]), ("Calibración", st["calibration"]), ("Principal", st["principal"]),
        ("Secundarios", st["secondary"]), ("Región", st["region"]), ("Proyección", st["projection"]),
        ("Compatibilidad", st["compatibility"]))]
    L += [f"- **Réplicas:** B = {R['bootstrap']['B']}, semilla {R['bootstrap']['seed']}; si el p del contacto cae en "
          f"{R['bootstrap']['principal_extension']['band']}, se amplía a {R['bootstrap']['principal_extension']['B']} con el control y "
          "el contacto, y decide ese valor.", ""]
    pc = doc["physical_conditions"]
    L += ["## 8. Condiciones físicas obligatorias", "", f"- **Conservación del intercambio:** {pc['conservacion']}.",
          f"- **Densidades positivas:** {pc['densidades']}.", f"- **Estabilidad de las perturbaciones:** {pc['estabilidad']}.",
          f"- **Crecimiento de estructuras:** {pc['crecimiento']}", f"- **Tres valores:** {pc['three_valued']}.", "",
          "**El cierre de las perturbaciones.**", "", f"- Principal: {pc['closure']['principal']}.",
          f"- Sensibilidad: {pc['closure']['sensitivity']}.", f"- Sistema: {pc['closure']['system']}.", "",
          f"**Conservación covariante de energía y momento.** {pc['closure']['covariant_check']}", "",
          "Variantes del déficit de ECV en el cierre principal:", ""]
    L += [f"- **{k}:** {v}." for k, v in pc["closure"]["deficit_variants"].items()]
    L += ["", "## 9. Puertas del instrumento", "", "Si falla alguna, la letra es INDETERMINADO.", ""] + [f"- {g}." for g in doc["gates"]]
    lr = doc["letter_rule"]
    L += ["", "## 10. Regla de letras", "", "| letra | condición |", "|---|---|"] + [f"| **{k}** | {lr[k]} |" for k in ("A", "B", "C", "INDETERMINADO")]
    L += ["", f"Orden de aplicación: {lr['order']}.", "", f"Alcance: {lr['scope']}.", ""]
    nl = doc["no_letter"]
    L += ["## 11. Sin letra", "", f"- **Extensión exploratoria:** {nl['extension']}",
          f"- **Sensibilidad al cierre:** {nl['sensitivity']['closure']}.", f"- **Sensibilidad a los datos:** {nl['sensitivity']['data']}.",
          "- **Sensibilidad a la configuración del catálogo** (solo el contacto): " + "; ".join(nl["sensitivity"]["setups"]) + ".",
          f"- **Control fenomenológico:** {nl['phenomenological_control']}.",
          f"- **Diagnósticos:** {R['diagnostics_without_letter']['delta_BIC']}.",
          f"- **Otras supernovas:** {R['diagnostics_without_letter']['sn_sensitivity']}.", "",
          "## 12. Segunda etapa", "", doc["stage_2"], "",
          "## 13. Lo que se sabe antes de congelar", ""] + [f"- {s}" for s in doc["known_before_freeze"]]
    L += ["", f"**Expectativa declarada.** {doc['declared_expectation']}", "", "## 14. Lo que no afirmará", ""] + [f"- {s}" for s in doc["not_claimed"]]
    if not frozen:
        L += ["", "## 15. Puntos que conviene revisar antes de congelar", "", "**Decidido el 5-dic (selección del autor).**", ""]
        L += [f"- **{t}.** {body}" for t, body in DECIDED_5DIC]
        L += ["", "**Decidido el 3-dic (instrucción del autor).**", ""]
        L += [f"- **{t}.** {body}" for t, body in DECIDED_3DIC]
        L += ["", "**Por revisar.**", ""] + [f"{i}. **{t}.** {body}" for i, (t, body) in enumerate(REVIEW_POINTS, 1)]
        L += ["", "## 16. Cómo se congela", "",
              "Tu aprobación se guarda literal en `docs/aprobacion_autor_r8.md`, citando el sha256 de `preregistration_draft.json`. "
              "Entonces `python scripts/run_ecv_mcv_conversion.py prereg` comprueba que ni el protocolo ni lo declarado han cambiado "
              "desde el borrador aprobado, escribe `preregistration.json` con los sha256 del protocolo (módulos, guion, perfiles, "
              "actas y manifiestos de los datos) y retira este borrador. Ese commit va antes que ninguna lectura de datos; `run` "
              "falla cerrado sin él y también si después cambia cualquier fichero del protocolo."]
    else:
        L += ["", "## 15. Ficheros del protocolo", "", "| fichero | sha256 |", "|---|---|"]
        L += [f"| `{k}` | `{v}` |" for k, v in doc["frozen"]["protocol_sha256"].items()]
        L += ["", f"Aprobación del autor: `{doc['frozen']['approval']['file']}` (sha256 `{doc['frozen']['approval']['sha256']}`), que cita "
              f"el borrador `{doc['frozen']['approved_draft_sha256']}`. Perfiles: `{doc['frozen']['profiles']['file']}` (sha256 "
              f"`{doc['frozen']['profiles']['sha256']}`)."]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ draft y prereg
def cmd_draft(_args) -> int:
    if PREREG.exists():
        raise SystemExit("FALLO CERRADO: la preinscripción ya está congelada; el borrador no se reescribe")
    doc = {"state": "BORRADOR — sin congelar; ningún dato observacional consultado", "generator": "scripts/run_ecv_mcv_conversion.py draft",
           "protocol_sha256_when_drafted": _protocol_sha(), **declared()}
    _write(DRAFT_JSON, doc)
    DRAFT_MD.write_text(render_md(_read(DRAFT_JSON), None), encoding="utf-8")
    print(f"borrador escrito en {_rel(DRAFT_MD)} (sin congelar); sha256 del JSON: {_sha(DRAFT_JSON)}")
    return 0


def cmd_prereg(_args) -> int:
    """Congela exactamente el borrador que el autor aprobó: la aprobación debe citar el sha256 del borrador, y ni el
    protocolo ni lo declarado pueden haber cambiado desde entonces."""
    if PREREG.exists():
        raise SystemExit(f"FALLO CERRADO: la preinscripción ya existe ({_rel(PREREG)}); no se sobrescribe")
    if not APPROVAL.exists():
        raise SystemExit(f"FALLO CERRADO: falta la aprobación escrita del autor ({_rel(APPROVAL)}); la decisión 4 exige que revise "
                         "el borrador antes de congelar")
    if not DRAFT_JSON.exists():
        raise SystemExit("FALLO CERRADO: no hay borrador que congelar")
    if (OUT / "runs").exists():
        raise SystemExit("FALLO CERRADO: hay corridas anteriores a la congelación")
    draft, draft_sha = _read(DRAFT_JSON), _sha(DRAFT_JSON)
    if draft_sha not in APPROVAL.read_text(encoding="utf-8"):
        raise SystemExit(f"FALLO CERRADO: la aprobación del autor no cita el sha256 del borrador vigente ({draft_sha})")
    changed = [f for f, h in draft["protocol_sha256_when_drafted"].items() if _sha(ROOT / f) != h]
    if changed:
        raise SystemExit("FALLO CERRADO: el protocolo cambió desde el borrador aprobado: " + ", ".join(changed))
    now = json.loads(json.dumps(_plain(declared()), ensure_ascii=False))
    moved = [k for k, v in now.items() if draft.get(k) != v]
    if moved:
        raise SystemExit("FALLO CERRADO: lo declarado ya no coincide con el borrador aprobado: " + ", ".join(moved))
    profiles = law_profiles(Setup())
    _write(PROFILES, {"setup": asdict(Setup()), "profiles": {k: v for k, v in profiles.items() if isinstance(v, np.ndarray)}})
    doc = {"state": "CONGELADA", "frozen_utc": datetime.now(timezone.utc).isoformat(), "code_commit_before_freeze": _git_head(),
           **now,
           "frozen": {"protocol_sha256": _protocol_sha(), "approved_draft_sha256": draft_sha,
                      "approval": {"file": _rel(APPROVAL), "sha256": _sha(APPROVAL)},
                      "profiles": {"file": _rel(PROFILES), "sha256": _sha(PROFILES)}}}
    _write(PREREG, doc)
    PREREG_MD.write_text(render_md(_read(PREREG), _sha(PREREG)), encoding="utf-8")
    for f in (DRAFT_JSON, DRAFT_MD):
        f.unlink()
    print(f"preinscripción congelada: sha256 {_sha(PREREG)}")
    return 0


def require_frozen() -> tuple:
    """La puerta de «run» y «analyze»: preinscripción congelada y protocolo sin tocar desde entonces."""
    if not PREREG.exists():
        raise SystemExit(f"FALLO CERRADO: no existe la preinscripción congelada ({_rel(PREREG)}); nada se corre con datos")
    doc = _read(PREREG)
    changed = [f for f, h in doc["frozen"]["protocol_sha256"].items() if _sha(ROOT / f) != h]
    if changed:
        raise SystemExit("FALLO CERRADO: el protocolo cambió tras congelar: " + ", ".join(changed))
    if _sha(PROFILES) != doc["frozen"]["profiles"]["sha256"]:
        raise SystemExit("FALLO CERRADO: los perfiles congelados cambiaron")
    return doc, _sha(PREREG)


# ------------------------------------------------------------------ la corrida (la misma para los datos y para el ensayo)
def build_models(profiles: dict, arm_names=None, n_u: int = B.N_U, hi: float = 1.0) -> dict:
    prof = B.resample_profiles(profiles, n_u)
    z_ini = float(profiles["z"][-1])
    arms = [a for a in B.catalogue_arms()["arms"] if arm_names is None or a.name in arm_names]
    return {"Q0": I.NoConversionModel(z_ini, n_u), "CPL": I.CPLModel(z_ini, n_u),
            "arms": {a.name: I.ArmModel(a, prof, hi) for a in arms}, "control": I.ConstantConversionModel(z_ini, n_u)}


def _chi2_at(model, p, design, target):
    bg = model.background(np.asarray(p, dtype=float))
    return float(np.sum((I.whitened_theory(bg, design) - target) ** 2)) if bg.admissible else None


def step_calibration(design, rules: dict, workers: int, n: int | None = None) -> dict:
    """Antes de los datos: con este diseño y un nulo sintético (Q0 en el ancla de Planck), el bootstrap de una ley anidada
    de juguete debe dar la mezcla de frontera. Comprueba la maquinaria de calibración, no un brazo."""
    g = rules["gates"]["calibration"]
    q0 = I.NoConversionModel()
    a = I.PLANCK_ANCHOR
    truth = np.array([a["omega_m"] / a["h"] ** 2, a["h"], a["omega_b"]])
    toy = I.ShapeModel("juguete-anidado", [lambda z: np.exp(-0.5 * ((z - 0.8) / 0.5) ** 2)])
    null = I.fit_model(q0, design, I.whitened_theory(q0.background(truth), design), common_start=tuple(truth))
    boot = I.bootstrap_null({"juguete-anidado": toy}, q0, null, design, n=n or g["B"], seed=g["seed"], workers=workers)
    T = boot["T"]["juguete-anidado"]
    return {"B": len(T), "seed": g["seed"], "boundary_fraction": float(np.mean(T < 1e-6)), "tail_2p706": float(np.mean(T > 2.706)),
            "mean_T": float(np.mean(T)), "min_T": float(np.min(T)), "failed_fraction": float(1.0 - np.mean(boot["ok"]))}


def step_fits(models: dict, fine: dict, design, target) -> tuple:
    fits, rec = {}, {}
    todo = {"Q0": (models["Q0"], fine["Q0"]), "CPL": (models["CPL"], fine["CPL"]), "control": (models["control"], fine["control"]),
            **{k: (m, fine["arms"][k]) for k, m in models["arms"].items()}}
    for name, (m, mf) in todo.items():
        f = I.fit_model(m, design, target)
        again = I.fit_model(m, design, target, starts=(tuple(f.p[3:]),), common_start=tuple(f.p[:3]))
        fits[name] = f
        rec[name] = {**f.as_dict(), "refit_chi2": again.chi2, "chi2_fine_grid": _chi2_at(mf, f.p, design, target),
                     "multistart_spread": I.multistart_spread(f),
                     "blocks": I.block_chi2(I.whitened_theory(m.background(f.p), design), target, design)}
    return fits, rec


def step_region(models: dict, fits: dict, design, target, rules: dict) -> dict:
    cpl, best = models["CPL"], fits["CPL"]
    cov = I.gauss_newton_covariance(cpl, design, best.p)[3:, 3:]
    s0, sa = float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))
    g = rules["region_grid"]
    w0s = np.linspace(best.p[3] - g["half_width_sigma"] * s0, best.p[3] + g["half_width_sigma"] * s0, g["n"])
    was = np.linspace(best.p[4] - g["half_width_sigma"] * sa, best.p[4] + g["half_width_sigma"] * sa, g["n"])
    grid = [[I.region_distance(cpl, design, target, best, float(a), float(b)) if a + b < 0.0 and -3.0 < a < 1.0 and -3.0 < b < 2.0
             else None for a in w0s] for b in was]
    return {"best": {"w0": float(best.p[3]), "wa": float(best.p[4])}, "fisher": {"sigma_w0": s0, "sigma_wa": sa,
            "rho": float(cov[0, 1] / (s0 * sa))}, "distance_lcdm": I.region_distance(cpl, design, target, best, -1.0, 0.0),
            "distance_published": I.region_distance(cpl, design, target, best, PUBLISHED["w0"], PUBLISHED["wa"]),
            "published": PUBLISHED, "grid": {"w0": w0s, "wa": was, "distance": grid}}


def evaluate_arm(model, fit, models: dict, fits: dict, design, target, growth: dict, rules: dict) -> dict:
    """Todo lo que la regla necesita de un brazo en su mejor ajuste: T, la proyección y sus dos distancias, la conservación,
    la positividad y el crecimiento con los cierres."""
    bg = model.background(fit.p)
    out = {"T": fits["Q0"].chi2 - fit.chi2, "admissible": bool(bg.admissible), "delta_today": bg.delta_today,
           "distance_direct": fit.chi2 - fits["CPL"].chi2}
    if not bg.admissible:
        return out
    proj = I.project_to_cpl(bg, models["CPL"], design)
    out["projection"] = {**proj, "distance": I.region_distance(models["CPL"], design, target, fits["CPL"], proj["w0"], proj["wa"])
                         if proj["ok"] and proj["w0"] + proj["wa"] < 0.0 else None}
    out["conservation"] = B.conservation_residual(bg)
    if bg.kappa == 0.0:
        out["cross_check"] = B.cross_check(bg.Omega_m, bg.h, bg.omega_b, B.Conversion(u=bg.u, q=bg.q))
    out["growth"] = I.growth_checks(bg, growth["z"], growth["fs8"], growth["sigma"], rules["conditions"]["crecimiento"]["sigma8_fid"])
    return out


def step_extension(profiles: dict, models: dict, fits: dict, design, target, rules: dict, arm_names) -> dict:
    """Fuera del dominio, sin letra: el mejor ajuste con las constantes hasta la cota de la extensión y, en los brazos de una
    constante, el primer valor por encima de 1 cuya proyección entra en la región del 95 %."""
    ext, thr, out = rules["extension"], rules["region"]["delta_chi2_95_2dof"], {}
    cpl, best = models["CPL"], fits["CPL"]
    for name, base in models["arms"].items():
        if arm_names is not None and name not in arm_names or not base.arm.free:
            continue
        hi = ext["hi_with_sweep"] if "T3" in base.arm.laws else ext["hi"]
        wide = I.ArmModel(base.arm, B.resample_profiles(profiles), hi)
        f = I.fit_model(wide, design, target)
        bg = wide.background(f.p)
        proj = I.project_to_cpl(bg, cpl, design) if bg.admissible else None
        rec = {"hi": hi, **f.as_dict(), "T": fits["Q0"].chi2 - f.chi2, "delta_today": bg.delta_today, "projection": proj,
               "distance": I.region_distance(cpl, design, target, best, proj["w0"], proj["wa"]) if proj and proj["ok"] else None}
        if len(base.arm.free) == 1:
            scan, first = [], None
            for c in np.geomspace(1.0, hi, ext["scan_points"]):
                fc = I.fit_model(wide, design, target, fixed={base.arm.free[0]: float(c)}, starts=((float(c),),), common_start=tuple(f.p[:3]))
                bgc = wide.background(fc.p)
                if not (fc.ok and bgc.admissible):
                    scan.append({"constant": float(c), "admissible": False})
                    continue
                pj = I.project_to_cpl(bgc, cpl, design)
                dist = I.region_distance(cpl, design, target, best, pj["w0"], pj["wa"]) if pj["ok"] and pj["w0"] + pj["wa"] < 0.0 else None
                scan.append({"constant": float(c), "admissible": True, "chi2": fc.chi2, "w0": pj["w0"], "wa": pj["wa"],
                             "fidelity": pj["fidelity"], "distance": dist, "delta_today": bgc.delta_today})
                if first is None and dist is not None and dist <= thr:
                    first = float(c)
            rec["scan"], rec["first_constant_inside_region"] = scan, first
        out[name] = rec
    return out


def step_sn_alternative(models: dict, alt: dict) -> dict:
    """Sin letra: el contacto, el control y la referencia con otro conjunto de supernovas (mismas BAO y mismo CMB). Un
    conjunto no disponible se publica como tal y no bloquea nada."""
    if "design" not in alt:
        return {"available": False, "status": alt.get("status")}
    d_alt, t_alt = alt["design"], alt["target"]
    f0 = I.fit_model(models["Q0"], d_alt, t_alt)
    fc = I.fit_model(models["CPL"], d_alt, t_alt)
    fa = I.fit_model(models["arms"]["Tc+E2"], d_alt, t_alt)
    bg = models["arms"]["Tc+E2"].background(fa.p)
    proj = I.project_to_cpl(bg, models["CPL"], d_alt) if bg.admissible else None
    T = f0.chi2 - fa.chi2
    n = int(sum(d_alt.n_points.values()))
    return {"available": True, "status": alt.get("status"), "label": d_alt.label, "n_points": d_alt.n_points,
            "Q0": f0.as_dict(), "CPL": fc.as_dict(), "Tc+E2": fa.as_dict(), "T": T, "delta_BIC": I.delta_bic(T, len(fa.p), len(f0.p), n),
            "cpl_best": {"w0": float(fc.p[3]), "wa": float(fc.p[4])},
            "distance_lcdm": I.region_distance(models["CPL"], d_alt, t_alt, fc, -1.0, 0.0), "projection": proj,
            "distance": I.region_distance(models["CPL"], d_alt, t_alt, fc, proj["w0"], proj["wa"])
            if proj and proj["ok"] and proj["w0"] + proj["wa"] < 0.0 else None}


def step_sensitivity(models: dict, fits: dict, design, target, growth: dict, rules: dict, alternatives: dict,
                     sn_alternatives: dict | None = None) -> dict:
    """Sin letra, solo el contacto: otras configuraciones del catálogo, los datos sin el bloque del CMB y otros conjuntos de
    supernovas."""
    contact = B.catalogue_arms()["arms"][0]
    out, table = {"setups": {}}, None
    for name, kw in alternatives.items():
        s = Setup(**kw)
        if s.outskirts == "codigo" and table is None:
            table = code_border_table()
        prof = law_profiles(s, code_table=table)
        m = I.ArmModel(contact, B.resample_profiles(prof))
        f = I.fit_model(m, design, target)
        bg = m.background(f.p)
        proj = I.project_to_cpl(bg, models["CPL"], design)
        out["setups"][name] = {**f.as_dict(), "T": fits["Q0"].chi2 - f.chi2, "delta_today": bg.delta_today, "projection": proj,
                               "distance": I.region_distance(models["CPL"], design, target, fits["CPL"], proj["w0"], proj["wa"])
                               if proj["ok"] and proj["w0"] + proj["wa"] < 0.0 else None}
    d2 = I.without_cmb(design)
    fixed = {"omega_b": I.PLANCK_ANCHOR["omega_b"]}
    f0 = I.fit_model(models["Q0"], d2, target, fixed=fixed)
    fc = I.fit_model(models["CPL"], d2, target, fixed=fixed)
    fa = I.fit_model(models["arms"]["Tc+E2"], d2, target, fixed=fixed)
    out["without_cmb"] = {"Q0": f0.as_dict(), "CPL": fc.as_dict(), "Tc+E2": fa.as_dict(), "T": f0.chi2 - fa.chi2,
                          "distance_direct": fa.chi2 - fc.chi2, "distance_lcdm": f0.chi2 - fc.chi2}
    out["sn"] = {name: step_sn_alternative(models, alt) for name, alt in (sn_alternatives or {}).items()}
    return out


def pipeline(ctx: dict) -> None:
    """La corrida completa. ctx: design, target (vector blanqueado), growth, profiles, rules, runs (carpeta), sha, B, workers,
    arm_names (None = todos), synthetic, calibration_B, alternatives."""
    runs, rules, design, target = ctx["runs"], ctx["rules"], ctx["design"], ctx["target"]
    runs.mkdir(parents=True, exist_ok=True)
    head = {"preregistration_sha256": ctx["sha"], "code_commit": _git_head(), "synthetic": bool(ctx["synthetic"]),
            "written_utc": datetime.now(timezone.utc).isoformat()}
    models = build_models(ctx["profiles"], ctx["arm_names"])
    fine = build_models(ctx["profiles"], ctx["arm_names"], n_u=rules["gates"]["fine_grid_n_u"])
    _write(runs / "00_design.json", {**head, "design": {"label": design.label, "n_points": design.n_points, "n_whitened": design.n,
                                                        "provenance": design.provenance}, "cmb_calibration": I.cmb_calibration(),
                                     "arms": list(models["arms"]), "sn_nodes_check": ctx.get("sn_nodes_check")})
    _write(runs / "01_calibration.json", {**head, **step_calibration(design, rules, ctx["workers"], ctx.get("calibration_B"))})
    fits, rec = step_fits(models, fine, design, target)
    _write(runs / "02_fits.json", {**head, "fits": rec})
    _write(runs / "03_region.json", {**head, **step_region(models, fits, design, target, rules)})
    growth = ctx["growth"]
    q0_growth = I.growth_checks(models["Q0"].background(fits["Q0"].p), growth["z"], growth["fs8"], growth["sigma"],
                                rules["conditions"]["crecimiento"]["sigma8_fid"])
    arms = {name: evaluate_arm(m, fits[name], models, fits, design, target, growth, rules) for name, m in models["arms"].items()}
    arms["control"] = evaluate_arm(models["control"], fits["control"], models, fits, design, target, growth, rules)
    _write(runs / "04_arms.json", {**head, "growth_Q0": q0_growth, "arms": arms})
    boot = I.bootstrap_null(models["arms"], models["Q0"], fits["Q0"], design, n=ctx["B"], seed=rules["bootstrap"]["seed"],
                            workers=ctx["workers"])
    pvals = {name: I.p_value(arms[name]["T"], boot["T"][name]) for name in models["arms"]}
    ext_rule, extra = rules["bootstrap"]["principal_extension"], None
    if "Tc+E2" in pvals and ext_rule["band"][0] <= pvals["Tc+E2"] <= ext_rule["band"][1] and ctx["B"] < ctx["B_extended"]:
        more = I.bootstrap_null({"Tc+E2": models["arms"]["Tc+E2"]}, models["Q0"], fits["Q0"], design, n=ctx["B_extended"] - ctx["B"],
                                seed=rules["bootstrap"]["seed"], workers=ctx["workers"], first=ctx["B"])
        T_all = np.concatenate([boot["T"]["Tc+E2"], more["T"]["Tc+E2"]])
        extra = {"B": len(T_all), "p": I.p_value(arms["Tc+E2"]["T"], T_all), "failed_fraction": float(1.0 - np.mean(more["ok"]))}
        np.savez_compressed(runs / "05_bootstrap_principal_extension.npz", T=T_all)
    np.savez_compressed(runs / "05_bootstrap.npz", ok=boot["ok"], **{k.replace("+", "_"): v for k, v in boot["T"].items()})
    _write(runs / "05_bootstrap.json", {**head, "B": ctx["B"], "seed": rules["bootstrap"]["seed"], "p": pvals,
                                        "failed_fraction": float(1.0 - np.mean(boot["ok"])), "principal_extension": extra,
                                        "T_null_quantiles": {k: [float(q) for q in np.quantile(v, [0.5, 0.9, 0.95, 0.99])]
                                                             for k, v in boot["T"].items()}})
    _write(runs / "06_extension.json", {**head, "extension": step_extension(ctx["profiles"], models, fits, design, target, rules,
                                                                            ctx.get("extension_arms"))})
    _write(runs / "07_sensitivity.json", {**head, **step_sensitivity(models, fits, design, target, growth, rules, ctx["alternatives"],
                                                                       ctx.get("sn_alternatives"))})


def cmd_run(args) -> int:
    doc, sha = require_frozen()
    if (OUT / "runs").exists() and any((OUT / "runs").iterdir()):
        raise SystemExit("FALLO CERRADO: ya hay corridas; no se sobrescriben")
    rules = doc["rules"]
    stored = {k: np.asarray(v) for k, v in _read(PROFILES)["profiles"].items()}
    fresh = law_profiles(Setup())
    diff = max(float(np.max(np.abs(stored[k] - fresh[k]))) for k in stored)
    if diff > rules["gates"]["profiles_max_diff"]:
        raise SystemExit(f"FALLO CERRADO: los perfiles recalculados difieren de los congelados en {diff:.2e}")
    design = I.repo_design(rules["gates"]["sn_nodes"][0])
    target = I.observed_target(design, PREREG)                       # la primera lectura de un valor observado
    design2 = I.repo_design(rules["gates"]["sn_nodes"][1])
    target2 = I.observed_target(design2, PREREG)
    q0 = I.NoConversionModel()
    growth = {**growth_design(), "fs8": growth_observed()}
    nodes_check = {"chi2_48": I.fit_model(q0, design, target["w"]).chi2 + target["sn_const"],
                   "chi2_96": I.fit_model(q0, design2, target2["w"]).chi2 + target2["sn_const"]}
    sn_alternatives = {}
    for name in I.SN_SENSITIVITY:                                    # sin letra; solo con bytes verificados
        st = I.sn_dataset_status(name)
        if st["available"]:
            d_alt = I.sn_alternative_design(design, name, rules["gates"]["sn_nodes"][0])
            sn_alternatives[name] = {"status": st, "design": d_alt, "target": I.sn_alternative_target(d_alt, name, PREREG)["w"]}
        else:
            sn_alternatives[name] = {"status": st}
    pipeline({"design": design, "target": target["w"], "growth": growth, "profiles": stored, "rules": rules, "runs": OUT / "runs",
              "sha": sha, "B": rules["bootstrap"]["B"], "B_extended": rules["bootstrap"]["principal_extension"]["B"],
              "workers": args.workers, "arm_names": None, "synthetic": False, "alternatives": ALTERNATIVES,
              "sn_alternatives": sn_alternatives,
              "sn_nodes_check": {**nodes_check, "profiles_max_diff": diff}})
    print("corrida completa; ejecuta «analyze»")
    return 0


def cmd_dry_run(args) -> int:
    """Ensayo de TODO el recorrido con datos sintéticos: un nulo (Q0 en el ancla de Planck más ruido) sobre un diseño
    sintético, y fσ8 sintéticos en los redshifts de la compilación. No toca results/ ni lee un valor observado."""
    out = Path(args.outdir).resolve()
    if ROOT / "results" in out.parents or out == ROOT / "results":
        raise SystemExit("FALLO CERRADO: el ensayo sintético no se escribe dentro de results/")
    rules = json.loads(json.dumps(_plain(RULES)))
    rules["region_grid"]["n"], rules["extension"]["scan_points"] = args.grid, args.scan
    parts = I.synthetic_parts(args.seed)
    design = I.make_design("sintético", parts["bao_z"], parts["bao_kind"], parts["bao_cov"], parts["sn_zHD"], parts["sn_W"],
                           parts["cmb_sigma"], 24, {"kind": "sintético", "seed": args.seed})
    a = I.PLANCK_ANCHOR
    truth = np.array([a["omega_m"] / a["h"] ** 2, a["h"], a["omega_b"]])
    rng = np.random.default_rng(args.seed)
    q0 = I.NoConversionModel()
    bg = q0.background(truth)
    blocks = I.theory_blocks(bg, design)
    # valores crudos sintéticos, que entran por el mismo camino que los observados (target_from_values)
    bao_values = blocks["bao"] + np.linalg.cholesky(parts["bao_cov"]) @ rng.standard_normal(len(parts["bao_z"]))
    sn_y = (5.0 * np.log10(bg.chi_of_z(parts["sn_zHD"]) / parts["sn_zHD"]) + 43.1
            + rng.multivariate_normal(np.zeros(len(parts["sn_zHD"])), parts["sn_cov"]))
    cmb_values = blocks["cmb"] + parts["cmb_sigma"] * rng.standard_normal(3)
    target = I.target_from_values(design, bao_values, sn_y, parts["sn_W"], cmb_values)["w"]
    gd = growth_design()
    g = B.solve_growth(bg)
    fs8 = B.f_sigma8(g, np.array(gd["z"]), B.fiducial_growth_today()) + rng.normal(0.0, 1.0, len(gd["z"])) * np.array(gd["sigma"])
    arm_names = args.arms.split(",") if args.arms else None
    alternatives = {k: ALTERNATIVES[k] for k in (args.alternatives.split(",") if args.alternatives else [])}
    # otro conjunto sintético de supernovas para recorrer la sensibilidad; generador aparte, para no mover lo anterior
    rng_alt = np.random.default_rng([args.seed, 1])
    alt = I.synthetic_parts(args.seed + 1, n_sn=80)
    d_alt = I.make_design("sintético (supernovas alternativas)", parts["bao_z"], parts["bao_kind"], parts["bao_cov"], alt["sn_zHD"],
                          alt["sn_W"], parts["cmb_sigma"], 24, {"kind": "sintético", "seed": args.seed + 1})
    y_alt = (5.0 * np.log10(bg.chi_of_z(alt["sn_zHD"]) / alt["sn_zHD"]) + 43.1
             + rng_alt.multivariate_normal(np.zeros(len(alt["sn_zHD"])), alt["sn_cov"]))
    t_alt = I.target_from_values(d_alt, bao_values, y_alt, alt["sn_W"], cmb_values)["w"]
    sn_alternatives = {"sintético": {"status": {"available": True, "reason": "ensayo sintético"}, "design": d_alt, "target": t_alt},
                       "desy5": {"status": I.sn_dataset_status("desy5")}}
    pipeline({"design": design, "target": target, "growth": {**gd, "fs8": [float(v) for v in fs8]}, "profiles": law_profiles(Setup()),
              "rules": rules, "runs": out / "runs", "sha": "ENSAYO-SINTETICO", "B": args.B, "B_extended": args.B, "workers": args.workers,
              "arm_names": arm_names, "synthetic": True, "calibration_B": args.calibration_B, "alternatives": alternatives,
              "sn_alternatives": sn_alternatives,
              "extension_arms": arm_names})
    _write(out / "rules.json", rules)
    analyze(out, rules, "ENSAYO-SINTETICO", synthetic=True)
    print(f"ensayo sintético escrito en {out}")
    return 0


# ------------------------------------------------------------------ el análisis: las reglas se leen del JSON
def _both(values: dict) -> bool | None:
    s = {bool(values["ligado"]), bool(values["reservorio"])}
    return s.pop() if len(s) == 1 else None


def judge_arm(name: str, rec: dict, fit: dict, growth_q0: dict, rules: dict, significant, p, calibration_ok: bool) -> dict:
    """Aplica la regla congelada a un brazo. Todas las tolerancias salen de rules."""
    C, G = rules["conditions"], rules["gates"]
    thr, fmax = rules["region"]["delta_chi2_95_2dof"], rules["projection"]["fidelity_max"]
    gate = {"fit_ok": bool(fit["ok"]), "refit": abs(fit["refit_chi2"] - fit["chi2"]) <= G["refit_max_diff"],
            "fine_grid": fit["chi2_fine_grid"] is not None and abs(fit["chi2_fine_grid"] - fit["chi2"]) <= G["fine_grid_max_diff"]}
    cond = {"densidades": bool(rec["admissible"]), "conservacion": None, "estabilidad": None, "crecimiento": None}
    in_region, detail = None, {}
    if rec["admissible"]:
        cons, cc = rec["conservation"], rec.get("cross_check")
        cond["conservacion"] = bool(cons["dE2du"] <= C["conservacion"]["dE2du_max"] and cons["cierre_hoy"] <= C["conservacion"]["closure_max"]
                                    and (cc is None or max(cc.values()) <= C["conservacion"]["cross_check_max"]))
        gr, S, K = rec["growth"], C["estabilidad"], C["crecimiento"]
        cond["estabilidad"] = _both({k: gr[k]["source_ratio_min"] > S["source_ratio_min"] and gr[k]["f_min"] > S["f_min"]
                                     and gr[k]["f_max"] <= S["f_max"] for k in ("ligado", "reservorio")})
        dchi = {k: gr[k]["chi2"] - growth_q0[k]["chi2"] for k in ("ligado", "reservorio", "homogeneo")}
        cond["crecimiento"] = I.growth_condition({k: dchi[k] <= K["delta_chi2_max"] for k in ("ligado", "reservorio")})
        proj = rec["projection"]
        faithful = bool(proj["ok"] and proj["fidelity"] <= fmax)
        if faithful and proj["distance"] is not None:
            in_region = bool(proj["distance"] <= thr)
            gate["region_distance"] = proj["distance"] >= G["region_min_distance"]
        elif not faithful:
            in_region = bool(rec["distance_direct"] <= thr)
        detail = {"growth_delta_chi2": dchi, "projection_faithful": faithful, "homogeneous_would_pass": dchi["homogeneo"] <= K["delta_chi2_max"]}
    ok = calibration_ok and all(gate.values())
    verdict = I.assign_letter(ok, p, significant, cond, in_region)
    return {"arm": name, "letter": verdict["letter"], "reason": verdict["reason"], "T": rec["T"], "p": p, "significant": significant,
            "in_region": in_region, "conditions": cond, "gates": gate, **detail}


def analyze(out: Path, rules: dict, sha: str, synthetic: bool = False) -> dict:
    runs = out / "runs"
    need = ["00_design.json", "01_calibration.json", "02_fits.json", "03_region.json", "04_arms.json", "05_bootstrap.json",
            "06_extension.json", "07_sensitivity.json"]
    missing = [f for f in need if not (runs / f).exists()]
    if missing:
        raise SystemExit("FALLO CERRADO: faltan corridas: " + ", ".join(missing))
    R = {f[3:-5]: _read(runs / f) for f in need}
    for f, d in R.items():
        if d["preregistration_sha256"] != sha:
            raise SystemExit(f"FALLO CERRADO: la corrida {f} cita otra preinscripción")
    G, fits, region, boot = rules["gates"], R["fits"]["fits"], R["region"], R["bootstrap"]
    cal = R["calibration"]
    g_cal = G["calibration"]
    global_gates = {
        "calibracion_del_bootstrap": g_cal["boundary_fraction"][0] <= cal["boundary_fraction"] <= g_cal["boundary_fraction"][1]
        and g_cal["tail_2p706"][0] <= cal["tail_2p706"] <= g_cal["tail_2p706"][1],
        "replicas_fallidas": boot["failed_fraction"] <= rules["bootstrap"]["max_failed_fraction"],
        "control_y_referencia": all(fits[k]["ok"] and abs(fits[k]["refit_chi2"] - fits[k]["chi2"]) <= G["refit_max_diff"]
                                    and abs(fits[k]["chi2_fine_grid"] - fits[k]["chi2"]) <= G["fine_grid_max_diff"] for k in ("Q0", "CPL")),
        "region_bien_definida": region["distance_lcdm"] >= G["region_min_distance"] and region["distance_published"] >= G["region_min_distance"],
    }
    if not synthetic:
        nodes = R["design"]["sn_nodes_check"]
        global_gates["nodos_de_supernovas"] = abs(nodes["chi2_96"] - nodes["chi2_48"]) <= G["sn_nodes_max_diff"]
        global_gates["perfiles_congelados"] = nodes["profiles_max_diff"] <= G["profiles_max_diff"]
        if G["published_point_inside_95"]:
            global_gates["punto_publicado_en_la_region"] = region["distance_published"] <= rules["region"]["delta_chi2_95_2dof"]
    calibration_ok = all(global_gates.values())
    arms, growth_q0 = R["arms"]["arms"], R["arms"]["growth_Q0"]
    names = [n for n in arms if n != "control"]
    p_principal = boot["principal_extension"]["p"] if boot["principal_extension"] else boot["p"].get("Tc+E2")
    secondary = [n for n in names if n != "Tc+E2"]
    holm = I.holm({n: boot["p"][n] for n in secondary}, rules["alpha"])
    verdicts = {}
    if "Tc+E2" in arms:
        verdicts["Tc+E2"] = judge_arm("Tc+E2", arms["Tc+E2"], fits["Tc+E2"], growth_q0, rules, p_principal < rules["alpha"], p_principal,
                                      calibration_ok)
    for n in secondary:
        verdicts[n] = {**judge_arm(n, arms[n], fits[n], growth_q0, rules, holm[n]["reject"], boot["p"][n], calibration_ok),
                       "holm": holm[n], "exploratory": True}
    doc = {"title": "R8 — análisis" + (" (ENSAYO SINTÉTICO: no es un resultado)" if synthetic else ""), "prereg_sha256": sha,
           "synthetic": synthetic, "region_threshold": rules["region"]["delta_chi2_95_2dof"],
           "analysed_utc": datetime.now(timezone.utc).isoformat(), "code_commit": _git_head(),
           "global_gates": global_gates, "calibration_ok": calibration_ok,
           "reference": {"chi2_Q0": fits["Q0"]["chi2"], "chi2_CPL": fits["CPL"]["chi2"], "params_Q0": fits["Q0"]["params"],
                         "params_CPL": fits["CPL"]["params"], "region": {k: region[k] for k in ("best", "fisher", "distance_lcdm",
                                                                                                "distance_published")}},
           "principal": verdicts.get("Tc+E2"), "letter": verdicts["Tc+E2"]["letter"] if "Tc+E2" in verdicts else None,
           "secondary": {n: verdicts[n] for n in secondary}, "holm_family_size": len(secondary),
           "phenomenological_control": {"fit": fits["control"], "T": arms["control"]["T"], "projection": arms["control"].get("projection")},
           "extension_no_letter": {k: {kk: v.get(kk) for kk in ("hi", "params", "T", "distance", "first_constant_inside_region", "delta_today")}
                                   for k, v in R["extension"]["extension"].items()},
           "sensitivity_no_letter": {"setups": {k: {kk: v.get(kk) for kk in ("params", "T", "distance", "delta_today")}
                                                for k, v in R["sensitivity"]["setups"].items()},
                                     "without_cmb": {k: R["sensitivity"]["without_cmb"][k] for k in ("T", "distance_direct", "distance_lcdm")},
                                     "sn": {k: {kk: v.get(kk) for kk in ("available", "status", "n_points", "T", "delta_BIC", "cpl_best",
                                                                         "distance_lcdm", "distance")}
                                            for k, v in R["sensitivity"].get("sn", {}).items()}}}
    n_total = int(sum(R["design"]["design"]["n_points"].values()))
    k0 = len(fits["Q0"]["params"])
    doc["delta_bic_diagnostic"] = {
        "n": n_total, "formula": "ΔBIC = −T + Δk·ln n frente a Q0",
        "note": "diagnóstico secundario sin letra (instrucción del autor del 3-dic): no cambia ninguna letra",
        "by_model": {k: {"k": len(f["params"]), "delta_k": len(f["params"]) - k0, "T": fits["Q0"]["chi2"] - f["chi2"],
                         "delta_BIC": I.delta_bic(fits["Q0"]["chi2"] - f["chi2"], len(f["params"]), k0, n_total)}
                     for k, f in fits.items() if k != "Q0"}}
    _write(out / "analysis.json", doc)
    (out / "analysis.md").write_text(render_analysis(doc, arms, fits), encoding="utf-8")
    return doc


def render_analysis(doc: dict, arms: dict, fits: dict) -> str:
    def num(v, fmt="{:+.3f}"):
        return "—" if v is None else fmt.format(v)
    ref = doc["reference"]
    L = [f"# {doc['title']}", "", f"Preinscripción `{doc['prereg_sha256']}`. Commit `{doc['code_commit'][:9]}`.", "",
         "## Referencias", "", f"- Control Q0: χ² = {ref['chi2_Q0']:.3f}; referencia w0waCDM: χ² = {ref['chi2_CPL']:.3f}, en "
         f"(w0, wa) = ({ref['region']['best']['w0']:+.3f}, {ref['region']['best']['wa']:+.3f}).",
         f"- Distancia de ΛCDM al máximo: {ref['region']['distance_lcdm']:.2f}; del punto publicado: {ref['region']['distance_published']:.2f} "
         f"(la región del 95 % llega a {doc['region_threshold']:.2f}).", "", "## Puertas del instrumento", ""]
    L += [f"- {k}: {'pasa' if v else 'FALLA'}" for k, v in doc["global_gates"].items()]
    L += ["", "## El contacto (brazo principal)", ""]
    p = doc["principal"]
    if p:
        a = arms["Tc+E2"]
        L += [f"**Letra: {p['letter']}** — {p['reason']}.", "", f"- ξ = {fits['Tc+E2']['params']['xi']:.4f}; T = {p['T']:+.3f}; p = {p['p']:.4f}.",
              f"- Proyección: (w0, wa) = ({num(a.get('projection', {}).get('w0'))}, {num(a.get('projection', {}).get('wa'))}), fidelidad "
              f"{num(a.get('projection', {}).get('fidelity'), '{:.3f}')}, distancia {num(a.get('projection', {}).get('distance'), '{:.2f}')}; "
              f"distancia directa {num(a.get('distance_direct'), '{:.2f}')}.",
              "- Condiciones: " + ", ".join(f"{k} = {'sí' if v else 'sin decidir' if v is None else 'NO'}" for k, v in p["conditions"].items()) + "."]
    L += ["", "## Secundarios (exploratorio; Holm sobre " + str(doc["holm_family_size"]) + " brazos)", "",
          "| brazo | T | p | umbral de Holm | significativo | en la región | letra |", "|---|---|---|---|---|---|---|"]
    for n, v in sorted(doc["secondary"].items(), key=lambda kv: kv[1]["holm"]["rank"]):
        L.append(f"| {n} | {v['T']:+.3f} | {v['p']:.4f} | {v['holm']['threshold']:.4f} | {'sí' if v['significant'] else 'no'} | "
                 f"{'sí' if v['in_region'] else '—' if v['in_region'] is None else 'no'} | {v['letter']} |")
    L += ["", "## Sin letra", "", "| brazo (extensión) | cota | T | distancia | primera constante dentro de la región |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['hi']} | {num(v['T'])} | {num(v['distance'], '{:.2f}')} | {num(v['first_constant_inside_region'], '{:.2f}')} |"
          for k, v in doc["extension_no_letter"].items()]
    L += ["", "| configuración (contacto) | T | distancia | Δ |", "|---|---|---|---|"]
    L += [f"| {k} | {num(v['T'])} | {num(v['distance'], '{:.2f}')} | {num(v['delta_today'], '{:+.4f}')} |"
          for k, v in doc["sensitivity_no_letter"]["setups"].items()]
    dbic = doc.get("delta_bic_diagnostic")
    if dbic:
        L += ["", f"## Diagnóstico sin letra: ΔBIC frente a Q0 (n = {dbic['n']})", "", dbic["note"] + ".", "",
              "| modelo | Δk | T | ΔBIC |", "|---|---|---|---|"]
        L += [f"| {k} | {v['delta_k']} | {v['T']:+.3f} | {v['delta_BIC']:+.2f} |" for k, v in dbic["by_model"].items()]
    sn = doc["sensitivity_no_letter"].get("sn") or {}
    if sn:
        L += ["", "## Otras supernovas (sin letra)", "", "| conjunto | disponible | T | ΔBIC | distancia de la proyección | distancia de ΛCDM |",
              "|---|---|---|---|---|---|"]
        for k, v in sn.items():
            if not v.get("available"):
                L.append(f"| {k} | no: {(v.get('status') or {}).get('reason', '—')} | — | — | — | — |")
            else:
                L.append(f"| {k} | sí | {num(v['T'])} | {num(v['delta_BIC'], '{:+.2f}')} | {num(v['distance'], '{:.2f}')} | "
                         f"{num(v['distance_lcdm'], '{:.2f}')} |")
    return "\n".join(L) + "\n"


def cmd_analyze(_args) -> int:
    doc, sha = require_frozen()
    out = analyze(OUT, doc["rules"], sha)                            # las reglas, del JSON congelado
    print(f"letra del contacto: {out['letter']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("draft").set_defaults(fn=cmd_draft)
    sub.add_parser("prereg").set_defaults(fn=cmd_prereg)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=4)
    r.set_defaults(fn=cmd_run)
    sub.add_parser("analyze").set_defaults(fn=cmd_analyze)
    d = sub.add_parser("dry-run")
    d.add_argument("outdir")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--B", type=int, default=40)
    d.add_argument("--calibration-B", dest="calibration_B", type=int, default=40)
    d.add_argument("--grid", type=int, default=7)
    d.add_argument("--scan", type=int, default=4)
    d.add_argument("--workers", type=int, default=1)
    d.add_argument("--arms", default="Tc+E2,T2,E1,E2,T1+E1")
    d.add_argument("--alternatives", default="c = 10")
    d.set_defaults(fn=cmd_dry_run)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
