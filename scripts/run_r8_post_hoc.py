"""R8 (T-DARK-1): diagnósticos posteriores al conocimiento del resultado. SIN LETRA.

Acta del autor del 16-dic (docs/decisiones_autor_2026-12-16.md, §2.3): «χ² por bloques, dependencia de la cota ξ = 1,
forma de Q(z) y de w_ef, degeneraciones, origen de "afueras: entorno", condición de crecimiento, masa, concentración y
entorno de los halos, y potencia estadística». Nada de lo que sigue cambia la letra C de R8, sus reglas ni sus ficheros
congelados (results/2026-11-14_ecv_mcv_conversion), que solo se leen. La entrada a los datos es la misma puerta de R8
(inference.observed_target exige la preinscripción congelada 850d62ee…). Toda ley nueva que se inspire en estos
diagnósticos es una ronda nueva, declarada posterior al conocimiento de R8.

Uso:  python scripts/run_r8_post_hoc.py [--workers 2] [--n-power 600] [--n-null 400] [--n-curve 300]
Sale: results/2026-12-16_r8_post_hoc/{diagnostics.json, diagnostics.md, power.npz, manifest.json}
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cosmology import ecv_mcv_background as B  # noqa: E402
from cosmology import ecv_mcv_inference as I  # noqa: E402
from cosmology import r8_diagnostics as D  # noqa: E402

PREREG_SHA = "850d62eebaa62efdc918cc4826aeaa07d647bb072c60a8761d0c477307086928"
R8_DIR = ROOT / "results" / "2026-11-14_ecv_mcv_conversion"
OUT = ROOT / "results" / "2026-12-16_r8_post_hoc"
Z_TABLE = (0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0)
SEEDS = {"null": 20261216, "truth_domain": 20261217, "truth_extension": 20261218, "curve": 20261219}
CURVE_XI = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
R8_BOOT_SEED = 20261114                              # la semilla congelada del bootstrap de R8 (rules.bootstrap.seed)


def _load_r8():
    spec = importlib.util.spec_from_file_location("run_ecv_mcv_conversion", ROOT / "scripts" / "run_ecv_mcv_conversion.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_ecv_mcv_conversion"] = mod
    spec.loader.exec_module(mod)
    return mod


def _read(name: str) -> dict:
    return json.loads((R8_DIR / "runs" / name).read_text(encoding="utf-8"))


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _projection_and_distance(bg, models, fits, design, target) -> dict:
    proj = I.project_to_cpl(bg, models["CPL"], design)
    dist = (I.region_distance(models["CPL"], design, target, fits["CPL"], proj["w0"], proj["wa"])
            if proj["ok"] and proj["w0"] + proj["wa"] < 0.0 else None)
    return {"w0": proj["w0"], "wa": proj["wa"], "fidelity": proj["fidelity"], "distance": dist}


def fits_and_blocks(models, design, target, stored_fits) -> dict:
    """1. Reproducción de los mejores ajustes de R8 y descomposición de T por bloques."""
    names = ["Q0", "CPL", "control", "Tc+E2", "T1+E3"]
    get = {"Q0": models["Q0"], "CPL": models["CPL"], "control": models["control"], "Tc+E2": models["arms"]["Tc+E2"],
           "T1+E3": models["arms"]["T1+E3"]}
    out, fits = {}, {}
    for n in names:
        f = I.fit_model(get[n], design, target)
        fits[n] = f
        blocks = I.block_chi2(I.whitened_theory(get[n].background(f.p), design), target, design)
        out[n] = {"chi2": f.chi2, "chi2_stored": stored_fits[n]["chi2"], "reproduced": abs(f.chi2 - stored_fits[n]["chi2"]) < 1e-6,
                  "params": dict(zip(f.names, map(float, f.p))), "at_bound": list(f.at_bound), "blocks": blocks}
    for n in names[1:]:
        out[n]["T_by_block"] = D.block_decomposition(out["Q0"]["blocks"], out[n]["blocks"])
    return {"table": out}, fits


def xi_profile(models, fits, design, target, ext_scan) -> dict:
    """2. Perfil de T en ξ dentro del dominio [0, 1] (nuevo) unido al barrido congelado de la extensión (1 → 20)."""
    arm, cpl = models["arms"]["Tc+E2"], models["CPL"]
    rows = []
    for xi in np.linspace(0.0, 1.0, 21):
        f = I.fit_model(arm, design, target, fixed={"xi": float(xi)})
        bg = arm.background(f.p)
        proj = I.project_to_cpl(bg, cpl, design)
        dist = (I.region_distance(cpl, design, target, fits["CPL"], proj["w0"], proj["wa"])
                if proj["ok"] and proj["w0"] + proj["wa"] < 0.0 else None)
        rows.append({"xi": float(xi), "chi2": f.chi2, "T": fits["Q0"].chi2 - f.chi2, "w0": proj["w0"], "wa": proj["wa"],
                     "fidelity": proj["fidelity"], "distance": dist, "delta_today": bg.delta_today, "source": "nuevo (dominio)"})
    skipped = []
    for s in ext_scan:
        if "chi2" not in s:                      # puntos del barrido sin fondo admisible: se anotan, no se inventan
            skipped.append({k: s.get(k) for k in ("constant", "admissible")})
            continue
        rows.append({"xi": s["constant"], "chi2": s["chi2"], "T": fits["Q0"].chi2 - s["chi2"], "w0": s["w0"], "wa": s["wa"],
                     "fidelity": s["fidelity"], "distance": s["distance"], "delta_today": s["delta_today"],
                     "source": "06_extension.json (congelado)"})
    best = max(rows, key=lambda r: r["T"])
    dmin = min((r for r in rows if r["distance"] is not None), key=lambda r: r["distance"])
    return {"rows": rows, "max_T": {"xi": best["xi"], "T": best["T"]}, "min_distance": {"xi": dmin["xi"], "distance": dmin["distance"]},
            "scan_points_without_background": skipped}


def shapes(models, fits, ext, models_hi, design, target) -> dict:
    """3. Forma de la ley: w_ECV, w_ef y Δ en el mejor ajuste del dominio y en el de la extensión, para el contacto y para
    T1+E3; con el w(z) del mejor w0waCDM y las proyecciones."""
    cases = {
        "Tc+E2 (dominio, ξ = 1)": (models["arms"]["Tc+E2"], fits["Tc+E2"].p),
        "Tc+E2 (extensión, ξ libre ≤ 20)": (models_hi["arms"]["Tc+E2"], np.array(list(ext["Tc+E2"]["params"].values()))),
        "T1+E3 (dominio)": (models["arms"]["T1+E3"], fits["T1+E3"].p),
        "T1+E3 (extensión, ≤ 20)": (models_hi["arms"]["T1+E3"], np.array(list(ext["T1+E3"]["params"].values()))),
        "Q0": (models["Q0"], fits["Q0"].p),
    }
    out = {}
    for name, (m, p) in cases.items():
        bg = m.background(p)
        t = D.effective_w(bg)
        pd = _projection_and_distance(bg, models, fits, design, target)
        out[name] = {"params": [float(v) for v in p], "delta_today": bg.delta_today, "rho_eff_positive": t["rho_eff_positive"],
                     "w_ecv_check_max_diff": float(np.max(np.abs(t["w_ecv"] - t["w_ecv_check"])[2:-2])),
                     "at_z": D.sample_at(t, Z_TABLE), "projection": pd}
    w0, wa = fits["CPL"].p[3], fits["CPL"].p[4]
    out["w0waCDM (mejor ajuste)"] = {"w0": float(w0), "wa": float(wa),
                                    "w_at_z": [float(w0 + wa * z / (1.0 + z)) for z in Z_TABLE]}
    return {"z": list(Z_TABLE), "cases": out}


def degeneracies(models_hi, ext, design) -> dict:
    """4. Correlaciones de Fisher (Gauss–Newton) en el óptimo interior de la extensión: en el dominio los dos brazos tienen
    una constante en la cota y la aproximación cuadrática no vale allí."""
    out = {}
    for name in ("Tc+E2", "T1+E3"):
        m = models_hi["arms"][name]
        p = np.array(list(ext[name]["params"].values()))
        cov = I.gauss_newton_covariance(m, design, p)
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        names = list(ext[name]["params"].keys())
        out[name] = {"names": names, "sigma": dict(zip(names, map(float, sd))),
                     "corr": {f"{a}|{b}": float(corr[i, j]) for i, a in enumerate(names) for j, b in enumerate(names) if j > i}}
    return out


def environment(R, models, fits, design, target, stored_profiles) -> dict:
    """5. Origen de «afueras: entorno» (T = −41.67 en 07_sensitivity.json): amplitudes de las leyes y ξ_eq frente a la
    configuración por defecto, el ajuste por bloques en el dominio y hasta qué ξ haría falta llegar."""
    kw = R.ALTERNATIVES["afueras: entorno"]
    prof = R.law_profiles(R.Setup(**kw))
    amp = {k: {"defecto": float(np.max(np.abs(stored_profiles[k]))), "entorno": float(np.max(np.abs(prof[k])))}
           for k in ("Tc", "E2", "T1", "E3", "xi_eq")}
    for v in amp.values():
        v["cociente"] = v["entorno"] / v["defecto"] if v["defecto"] else None
    contact = B.catalogue_arms()["arms"][0]
    out = {"setup": kw, "amplitudes": amp, "fits": {}}
    prof_u = B.resample_profiles(prof)
    for hi in (1.0, 20.0):
        m = I.ArmModel(contact, prof_u, hi)
        f = I.fit_model(m, design, target)
        bg = m.background(f.p)
        row = {"chi2": f.chi2, "T": fits["Q0"].chi2 - f.chi2, "xi": float(f.p[3]), "at_bound": list(f.at_bound),
               "ok": f.ok, "admissible": bool(bg.admissible), "delta_today": bg.delta_today if bg.admissible else None,
               "blocks": I.block_chi2(I.whitened_theory(bg, design), target, design) if bg.admissible else None}
        if bg.admissible:
            row.update(_projection_and_distance(bg, models, fits, design, target))
            row["at_z"] = D.sample_at(D.effective_w(bg), Z_TABLE)
        out["fits"][f"xi_max = {hi:g}"] = row
    m = I.ArmModel(contact, prof_u, 20.0)
    scan = []
    for xi in np.geomspace(0.25, 12.0, 15):           # perfil en ξ de esta configuración (sin letra, fuera del dominio)
        f = I.fit_model(m, design, target, fixed={"xi": float(xi)})
        bg = m.background(f.p)
        r = {"xi": float(xi), "admissible": bool(bg.admissible)}
        if bg.admissible:
            r.update({"T": fits["Q0"].chi2 - f.chi2, "delta_today": bg.delta_today,
                      **_projection_and_distance(bg, models, fits, design, target)})
        scan.append(r)
    out["xi_scan"] = scan
    out["fits"]["xi_max = 1"]["T_by_block"] = D.block_decomposition(
        I.block_chi2(I.whitened_theory(models["Q0"].background(fits["Q0"].p), design), target, design),
        out["fits"]["xi_max = 1"]["blocks"])
    return out


def growth(arms_json: dict, rules: dict) -> dict:
    """6. La condición de crecimiento (Δχ²_fσ8 ≤ 3.84 frente a Q = 0, con las dos variantes del déficit) en el contacto y en
    T1+E3, y si su resultado podía cambiar la letra (no: la letra C sale de la significación)."""
    thr = rules["conditions"]["crecimiento"]["delta_chi2_max"]
    g0 = arms_json["growth_Q0"]
    out = {"threshold": thr, "Q0": {k: g0[k]["chi2"] for k in g0}}
    for name in ("Tc+E2", "T1+E3"):
        g = arms_json["arms"][name]["growth"]
        out[name] = {k: {"chi2": g[k]["chi2"], "delta_chi2": g[k]["chi2"] - g0[k]["chi2"], "passes": g[k]["chi2"] - g0[k]["chi2"] <= thr,
                         "sigma8_today": g[k]["sigma8_today"]} for k in g}
    return out


def halo_sensitivity(sens: dict) -> dict:
    """7. Masa, concentración y entorno de los halos: la tabla congelada de 07_sensitivity.json, solo leída."""
    rows = {}
    for name, s in sens["setups"].items():
        rows[name] = {"T": s["T"], "xi": s["params"].get("xi"), "at_bound": s["at_bound"], "delta_today": s["delta_today"],
                      "w0": s["projection"]["w0"], "wa": s["projection"]["wa"], "distance": s["distance"]}
    sn = {k: {kk: v.get(kk) for kk in ("T", "distance_direct")} if isinstance(v, dict) else v for k, v in sens.get("sn", {}).items()}
    return {"setups": rows, "sn_alternatives": sn}


def without_cmb(models, design, target, sens) -> dict:
    """8. Sin el bloque del CMB, recalculado con un objetivo coherente (zero_cmb_target). Los χ² de 07_sensitivity.json
    llevan una constante Σ(x_CMB/σ_CMB)² ≈ 1.14e7 porque el objetivo blanqueado conserva sus componentes del CMB mientras
    la teoría las pone a cero; por eso sus ajustes salen con ok = false. Las diferencias no dependen de la constante."""
    d2 = I.without_cmb(design)
    t2 = D.zero_cmb_target(target, design)
    offset = float(np.sum(np.asarray(target)[len(design.bao_z) + design.sn_A.shape[0]:] ** 2))
    fixed = {"omega_b": I.PLANCK_ANCHOR["omega_b"]}
    f = {n: I.fit_model(m, d2, t2, fixed=fixed) for n, m in (("Q0", models["Q0"]), ("CPL", models["CPL"]),
                                                             ("Tc+E2", models["arms"]["Tc+E2"]))}
    st = sens["without_cmb"]
    return {"offset_constant": offset, "recomputed": {n: {"chi2": v.chi2, "ok": v.ok, "params": dict(zip(v.names, map(float, v.p)))}
                                                     for n, v in f.items()},
            "T": f["Q0"].chi2 - f["Tc+E2"].chi2, "distance_direct": f["Tc+E2"].chi2 - f["CPL"].chi2,
            "distance_lcdm": f["Q0"].chi2 - f["CPL"].chi2,
            "stored": {"T": st["T"], "distance_direct": st["distance_direct"], "distance_lcdm": st["distance_lcdm"],
                       "chi2_Q0": st["Q0"]["chi2"], "ok_Q0": st["Q0"]["ok"]},
            "stored_minus_offset_Q0": st["Q0"]["chi2"] - offset}


def power(models, models_hi, fits, ext, design, target, T_null, workers: int, n_power: int, n_null: int, n_curve: int) -> tuple:
    """9. Potencia: (a) control con la verdad = mejor ajuste de Q = 0 (la tasa de p < 0.05 debe ser ≈ 0.05); (b) verdad = el
    contacto en su mejor ajuste del dominio (ξ = 1); (c) verdad = el contacto en el óptimo de la extensión (ξ ≈ 1.51),
    analizado con la prueba congelada (ξ ∈ [0, 1]); (d) curva de potencia en la amplitud ξ_v de la verdad (solo la
    significación), con la cosmología del perfil de los datos en cada ξ_v."""
    arm = models["arms"]["Tc+E2"]
    sims = {
        "null_check": D.simulate_T(models["Q0"], fits["Q0"].p, models["Q0"], arm, design, n_null, SEEDS["null"], workers),
        "truth_domain": D.simulate_T(arm, fits["Tc+E2"].p, models["Q0"], arm, design, n_power, SEEDS["truth_domain"], workers,
                                     with_region=True, cpl_model=models["CPL"]),
        "truth_extension": D.simulate_T(models_hi["arms"]["Tc+E2"], np.array(list(ext["Tc+E2"]["params"].values())),
                                        models["Q0"], arm, design, n_power, SEEDS["truth_extension"], workers,
                                        with_region=True, cpl_model=models["CPL"]),
    }
    # curva de potencia: la verdad es el contacto con amplitud ξ_v y la cosmología que mejor encaja con ella (perfil en ξ)
    curve = []
    m_hi = models_hi["arms"]["Tc+E2"]
    for j, xi in enumerate(CURVE_XI):
        f = I.fit_model(m_hi, design, target, fixed={"xi": float(xi)})
        sim = D.simulate_T(m_hi, f.p, models["Q0"], arm, design, n_curve, SEEDS["curve"] + 1000 * j, workers)
        sims[f"curve_xi_{xi:g}"] = sim
        curve.append({"xi_true": float(xi), "truth_params": [float(v) for v in f.p], "T_truth_on_data": fits["Q0"].chi2 - f.chi2,
                      **D.power_summary(sim, T_null)})
    summ = {k: D.power_summary(v, T_null) for k, v in sims.items() if not k.startswith("curve_")}
    summ["curve"] = curve
    # oráculo: las primeras réplicas del bootstrap congelado de R8 (semilla de la preinscripción) se reproducen con simulate_T
    rep = D.simulate_T(models["Q0"], fits["Q0"].p, models["Q0"], arm, design, 30, R8_BOOT_SEED, workers)
    summ["frozen_bootstrap_reproduction"] = {"n": 30, "seed": R8_BOOT_SEED,
                                             "max_abs_diff": float(np.max(np.abs(rep["T"] - np.asarray(T_null)[:30])))}
    summ["critical_T"] = D.critical_T(T_null, 0.05)
    summ["T_observed"] = fits["Q0"].chi2 - fits["Tc+E2"].chi2
    summ["p_observed_recomputed"] = float(D.p_values([summ["T_observed"]], T_null)[0])
    summ["seeds"] = SEEDS
    return summ, sims


def write_md(res: dict, path: Path) -> None:
    L = ["# R8: diagnósticos posteriores al conocimiento del resultado (sin letra)", "",
         "Generado por `scripts/run_r8_post_hoc.py`. Acta del autor del 16-dic, §2.3. No cambia la letra C de R8 ni ningún "
         "fichero congelado. Preinscripción leída: `" + PREREG_SHA + "`.", ""]
    t = res["fits"]["table"]
    L += ["## 1. Reproducción y χ² por bloques", "",
          "| modelo | χ² | guardado | reproduce | BAO | SN | CMB | T_BAO | T_SN | T_CMB | T |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, r in t.items():
        tb = r.get("T_by_block", {})
        L.append(f"| {n} | {r['chi2']:.3f} | {r['chi2_stored']:.3f} | {'sí' if r['reproduced'] else 'NO'} | "
                 f"{r['blocks']['bao']:.3f} | {r['blocks']['sn']:.3f} | {r['blocks']['cmb']:.3f} | "
                 + " | ".join(f"{tb[b]:+.3f}" if tb else "—" for b in ("bao", "sn", "cmb", "total")) + " |")
    xp = res["xi_profile"]
    L += ["", "## 2. Perfil en ξ del contacto (Tc+E2)", "",
          f"Máximo de T en todo el recorrido: T = {xp['max_T']['T']:+.3f} en ξ = {xp['max_T']['xi']:.3f}. Distancia mínima a la "
          f"región del 95 %: {xp['min_distance']['distance']:.2f} en ξ = {xp['min_distance']['xi']:.3f} (umbral 5.99).", "",
          "| ξ | T | w0 | wa | distancia | Δ hoy | fuente |", "|---|---|---|---|---|---|---|"]
    for r in xp["rows"]:
        if r["source"].startswith("nuevo") and round(r["xi"] * 20) % 4 != 0 and r["xi"] < 1.0:
            continue
        d = f"{r['distance']:.2f}" if r["distance"] is not None else "—"
        L.append(f"| {r['xi']:.3f} | {r['T']:+.3f} | {r['w0']:.4f} | {r['wa']:+.4f} | {d} | {r['delta_today']:+.4f} | {r['source']} |")
    sh = res["shapes"]
    L += ["", "## 3. Forma de la ley: w_ECV(z), w_ef(z) y Δ(z)", "", "| caso | magnitud | " + " | ".join(f"z = {z:g}" for z in sh["z"]) + " |",
          "|---|---|" + "---|" * len(sh["z"])]
    for name, c in sh["cases"].items():
        if "at_z" in c:
            for k in ("w_ecv", "w_eff", "delta"):
                L.append(f"| {name} | {k} | " + " | ".join(f"{v:+.4f}" for v in c["at_z"][k]) + " |")
        else:
            L.append(f"| {name} | w(z) | " + " | ".join(f"{v:+.4f}" for v in c["w_at_z"]) + " |")
    L += ["", "| caso | proyección (w0, wa) | fidelidad | distancia | Δ hoy |", "|---|---|---|---|---|"]
    for name, c in sh["cases"].items():
        if "projection" in c:
            pj = c["projection"]
            d = f"{pj['distance']:.2f}" if pj["distance"] is not None else "—"
            L.append(f"| {name} | ({pj['w0']:.4f}, {pj['wa']:+.4f}) | {pj['fidelity']:.4f} | {d} | {c['delta_today']:+.4f} |")
    L += ["", "## 4. Degeneraciones (Fisher en el óptimo interior de la extensión)", ""]
    for name, d in res["degeneracies"].items():
        L.append(f"- **{name}:** σ = " + ", ".join(f"{k} {v:.4g}" for k, v in d["sigma"].items()) + "; correlaciones: "
                 + ", ".join(f"{k} {v:+.3f}" for k, v in d["corr"].items()) + ".")
    e = res["environment"]
    L += ["", "## 5. Origen de «afueras: entorno»", "", "| ley | máx. por defecto | máx. entorno | cociente |", "|---|---|---|---|"]
    for k, v in e["amplitudes"].items():
        L.append(f"| {k} | {v['defecto']:.4g} | {v['entorno']:.4g} | {v['cociente']:.3g} |")
    L += ["", "| cota de ξ | ξ | T | Δ hoy | BAO | SN | CMB | (w0, wa) | distancia |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in e["fits"].items():
        if not v["admissible"]:
            L.append(f"| {k} | {v['xi']:.3f} | — | — | sin fondo admisible en el mejor punto | — | — | — | — |")
            continue
        d = f"{v['distance']:.2f}" if v.get("distance") is not None else "—"
        L.append(f"| {k} | {v['xi']:.3f} | {v['T']:+.3f} | {v['delta_today']:+.4f} | {v['blocks']['bao']:.2f} | "
                 f"{v['blocks']['sn']:.2f} | {v['blocks']['cmb']:.2f} | ({v['w0']:.3f}, {v['wa']:+.3f}) | {d} |")
    L += ["", "Perfil en ξ de esta configuración (fuera del dominio preinscrito; sin letra):", "",
          "| ξ | T | Δ hoy | (w0, wa) | distancia |", "|---|---|---|---|---|"]
    for r in e["xi_scan"]:
        if not r["admissible"]:
            L.append(f"| {r['xi']:.3f} | — | — | sin fondo admisible | — |")
            continue
        d = f"{r['distance']:.2f}" if r["distance"] is not None else "—"
        L.append(f"| {r['xi']:.3f} | {r['T']:+.3f} | {r['delta_today']:+.4f} | ({r['w0']:.3f}, {r['wa']:+.3f}) | {d} |")
    g = res["growth"]
    L += ["", "## 6. Condición de crecimiento (umbral Δχ² ≤ " + f"{g['threshold']:.3f})", "",
          "| brazo | variante | χ²_fσ8 | Δχ² frente a Q = 0 | pasa |", "|---|---|---|---|---|"]
    for name in ("Tc+E2", "T1+E3"):
        for k, v in g[name].items():
            L.append(f"| {name} | {k} | {v['chi2']:.3f} | {v['delta_chi2']:+.3f} | {'sí' if v['passes'] else 'no'} |")
    hs = res["halo_sensitivity"]["setups"]
    L += ["", "## 7. Masa, concentración y entorno de los halos (tabla congelada, solo leída)", "",
          "| configuración | T | ξ | Δ hoy | (w0, wa) | distancia |", "|---|---|---|---|---|---|"]
    for k, v in hs.items():
        d = f"{v['distance']:.2f}" if v["distance"] is not None else "—"
        L.append(f"| {k} | {v['T']:+.3f} | {v['xi']:.3f} | {v['delta_today']:+.4f} | ({v['w0']:.3f}, {v['wa']:+.3f}) | {d} |")
    wc = res["without_cmb"]
    L += ["", "## 8. Sin el bloque del CMB, recalculado", "",
          f"Constante del objetivo que 07_sensitivity.json no restó: Σ(x_CMB/σ)² = {wc['offset_constant']:.6g}. "
          f"T recalculado = {wc['T']:+.4f} (guardado {wc['stored']['T']:+.4f}); distancia directa {wc['distance_direct']:+.4f} "
          f"(guardada {wc['stored']['distance_direct']:+.4f}); ΛCDM frente a w0waCDM {wc['distance_lcdm']:+.4f} "
          f"(guardada {wc['stored']['distance_lcdm']:+.4f}). χ² de Q = 0 recalculado {wc['recomputed']['Q0']['chi2']:.4f} "
          f"frente a guardado menos la constante {wc['stored_minus_offset_Q0']:.4f}.", ""]
    pw = res["power"]
    L += ["## 9. Potencia estadística de la prueba congelada", "",
          f"Umbral: T_crítico = {pw['critical_T']:.4f} (p < 0.05 con las 20 000 réplicas nulas congeladas). T observado "
          f"{pw['T_observed']:+.4f}, p recalculado {pw['p_observed_recomputed']:.5f}. Oráculo: las réplicas 0–29 del bootstrap "
          f"congelado se reproducen con una diferencia máxima de {pw['frozen_bootstrap_reproduction']['max_abs_diff']:.1e}.", "",
          "| verdad simulada | n | p < 0.05 | error MC | mediana de T | A | B | dentro de la región |", "|---|---|---|---|---|---|---|---|"]
    for k in ("null_check", "truth_domain", "truth_extension"):
        v = pw[k]
        L.append(f"| {k} | {v['n']} | {v['power_significant']:.3f} | {v['mc_error']:.3f} | {v['T_median']:+.3f} | "
                 f"{v.get('fraction_letter_A', float('nan')):.3f} | {v.get('fraction_letter_B', float('nan')):.3f} | "
                 f"{v.get('fraction_inside_region', float('nan')):.3f} |")
    L += ["", "Curva de potencia (solo la significación; la verdad es el contacto con amplitud ξ_v y la cosmología del perfil):", "",
          "| ξ_v | T de esa verdad en los datos | n | p < 0.05 | error MC | mediana de T |", "|---|---|---|---|---|---|"]
    for c in pw["curve"]:
        L.append(f"| {c['xi_true']:g} | {c['T_truth_on_data']:+.3f} | {c['n']} | {c['power_significant']:.3f} | {c['mc_error']:.3f} | "
                 f"{c['T_median']:+.3f} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-power", type=int, default=600)
    ap.add_argument("--n-null", type=int, default=400)
    ap.add_argument("--n-curve", type=int, default=300)
    args = ap.parse_args(argv)
    R = _load_r8()
    doc, sha = R.require_frozen()
    if sha != PREREG_SHA:
        raise SystemExit(f"la preinscripción no es la de R8: {sha}")
    rules = doc["rules"]
    if rules["bootstrap"]["seed"] != R8_BOOT_SEED:
        raise SystemExit("la semilla del bootstrap congelado no es la esperada")
    stored = {k: np.asarray(v) for k, v in R._read(R.PROFILES)["profiles"].items()}
    design = I.repo_design(rules["gates"]["sn_nodes"][0])
    target = I.observed_target(design, R.PREREG)["w"]
    models = R.build_models(stored)
    models_hi = R.build_models(stored, arm_names=["Tc+E2", "T1+E3"], hi=rules["extension"]["hi"])
    stored_fits = _read("02_fits.json")["fits"]
    ext = _read("06_extension.json")["extension"]
    res = {"what": "diagnósticos de R8 posteriores al conocimiento del resultado; sin letra", "preregistration_sha256": sha,
           "acta": "docs/decisiones_autor_2026-12-16.md (§2.3)"}
    res["fits"], fits = fits_and_blocks(models, design, target, stored_fits)
    res["xi_profile"] = xi_profile(models, fits, design, target, ext["Tc+E2"]["scan"])
    res["shapes"] = shapes(models, fits, ext, models_hi, design, target)
    res["degeneracies"] = degeneracies(models_hi, ext, design)
    res["environment"] = environment(R, models, fits, design, target, stored)
    res["growth"] = growth(_read("04_arms.json"), rules)
    sens = _read("07_sensitivity.json")
    res["halo_sensitivity"] = halo_sensitivity(sens)
    res["without_cmb"] = without_cmb(models, design, target, sens)
    T_null = np.load(R8_DIR / "runs" / "05_bootstrap_principal_extension.npz")["T"]
    res["power"], sims = power(models, models_hi, fits, ext, design, target, T_null, args.workers, args.n_power, args.n_null,
                              args.n_curve)
    res["code_sha256"] = {p: _sha(ROOT / p) for p in ("cosmology/r8_diagnostics.py", "scripts/run_r8_post_hoc.py")}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnostics.json").write_text(json.dumps(_jsonable(res), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    np.savez_compressed(OUT / "power.npz", **{f"{k}_{f}": np.asarray(v[f]) for k, v in sims.items()
                                              for f in ("T", "ok", "at_bound", "distance") if f in v})
    write_md(res, OUT / "diagnostics.md")
    man = {f.name: _sha(f) for f in sorted(OUT.iterdir()) if f.name != "manifest.json"}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(_jsonable({"T_by_block": {k: v.get("T_by_block") for k, v in res["fits"]["table"].items()},
                                "xi": res["xi_profile"]["max_T"], "power": {k: res["power"][k] for k in ("critical_T", "T_observed")},
                                "without_cmb_T": res["without_cmb"]["T"]}), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
