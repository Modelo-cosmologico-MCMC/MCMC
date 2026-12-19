"""Diagnósticos de R8 posteriores al conocimiento del resultado. Sin letra.

QUÉ ES. Herramientas para entender el resultado C de la prueba preinscrita T-DARK-1 (R8), como pide el autor en el acta del
16-dic (docs/decisiones_autor_2026-12-16.md, §2.3). No forman parte de la prueba: no cambian su letra, sus reglas ni sus
resultados congelados (results/2026-11-14_ecv_mcv_conversion), y no leen nada que R8 no haya leído ya. Toda modificación
del mecanismo inspirada en ellas es una ronda nueva, declarada posterior al conocimiento de R8.

LO QUE SE MIDE (ontología del MCMC). La ley Q describe el intercambio entre la Energía Cuántica Virtual (ECV) y la Masa
Cuántica Virtual (MCV) en el borde de los halos: ρ̇_E = −Q, ρ̇_M + 3Hρ_M = +Q con Q = q(z)·H·ρ_E, y la energía total se
conserva (cosmology/ecv_mcv_background.py). Con u = ln(1 + z):

  - la ECV evoluciona con d ln y_E/du = q, de modo que su ecuación de estado es w_ECV(u) = −1 + q(u)/3. Si q > 0 en algún
    tramo, la ECV se está condensando en MCV hacia el presente; si q < 0, la MCV se evapora en ECV;
  - un observador que supone materia conservada atribuye a la «energía oscura» todo lo que no es la materia que ve el CMB:
    ρ_DE,ef(u) = E²(u) − (Ω_b + M_early)·e^{3u} − Ω_r·e^{4u} y w_ef = −1 + (1/3)·d ln ρ_DE,ef/du. Esta es la forma que la
    proyección al plano (w0, wa) intenta reproducir;
  - Δ(u) = (M(u) − M_early)/(Ω_b + M(u)) es la fracción de la materia de cada época añadida (o quitada) por la conversión
    desde z_ini; Δ(0) es el delta_today de R8.

Con Q = 0, w_ECV = w_ef = −1 y Δ = 0 exactamente (tests/test_r8_diagnostics.py).

IDENTIDAD DEL SIGNO (exacta en este fondo: plano, intercambio conservativo, el CMB ve M_early). Como d y_E/du = q·y_E y
dM/du = −q·y_E·e^{−3u}, el término de la ley se cancela al derivar ρ_DE,ef:

    dρ_DE,ef/du = 3·(M(u) − M_early)·e^{3u}   ⟹   1 + w_ef(u) = (M(u) − M_early)·e^{3u}/ρ_DE,ef(u).

Con ρ_DE,ef > 0, w_ef < −1 exactamente donde la MCV neta ganada desde z_ini es negativa (evaporación neta, Δ < 0) y
w_ef > −1 donde es positiva (condensación neta, Δ > 0). Un cruce de w_ef = −1 exige que Δ(z) cambie de signo; una ley que
solo condensa (q ≥ 0 en todo z) no puede darlo. Es la lectura ontológica de la forma que pide el plano (w0, wa).

LA POTENCIA. simulate_T genera réplicas desde una «verdad» que no es el nulo (por ejemplo, el mejor ajuste del contacto) y
aplica a cada una el procedimiento de la prueba (los mismos ajustes, los mismos puntos de partida comunes que el bootstrap
de R8 toma de la verdad). Con la distribución nula congelada de R8 (20 000 réplicas) se obtiene p para cada réplica con la
misma fórmula de inference.p_value: la potencia es la fracción con p < α. Es un cálculo condicional a la verdad elegida y
al instrumento; no es evidencia a favor ni en contra del mecanismo.
"""
from __future__ import annotations

import numpy as np

from cosmology import ecv_mcv_inference as I

BLOCKS = ("bao", "sn", "cmb")


def block_decomposition(blocks_ref: dict, blocks_arm: dict) -> dict:
    """T por bloques: T = Σ_b [χ²_b(referencia) − χ²_b(brazo)]. Positivo en un bloque = el brazo lo describe mejor."""
    out = {b: float(blocks_ref[b] - blocks_arm[b]) for b in BLOCKS}
    out["total"] = float(sum(out[b] for b in BLOCKS))
    return out


def effective_w(bg) -> dict:
    """w_ECV, w_ef y Δ sobre la rejilla de u del fondo (ver la cabecera). Solo para fondos sin el término κ del control, en
    los que Q = q·H·ρ_E. w_ecv_check es la misma magnitud por diferencias de ln y_E (comprobación interna). Si ρ_DE,ef no
    es positiva en algún punto, w_ef no está definida y se devuelve NaN con rho_eff_positive = False."""
    if bg.kappa != 0.0:
        raise ValueError("effective_w: el control con κ ≠ 0 no tiene la forma Q = q·H·ρ_E")
    u = np.asarray(bg.u, dtype=float)
    du = float(u[1] - u[0])
    e3 = np.exp(3.0 * u)
    M = np.asarray(bg.yM, dtype=float) / e3
    w_ecv = -1.0 + np.asarray(bg.q, dtype=float) / 3.0
    w_ecv_check = -1.0 + np.gradient(np.log(bg.yE), du, edge_order=2) / 3.0
    rho_eff = bg.E2 - (bg.Omega_b + bg.M_early) * e3 - bg.Omega_r * np.exp(4.0 * u)
    positive = bool(np.all(rho_eff > 0.0))
    w_eff = (-1.0 + np.gradient(np.log(rho_eff), du, edge_order=2) / 3.0) if positive else np.full_like(u, np.nan)
    delta = (M - bg.M_early) / (bg.Omega_b + M)
    return {"z": np.expm1(u), "u": u, "w_ecv": w_ecv, "w_ecv_check": w_ecv_check, "w_eff": w_eff, "rho_eff": rho_eff,
            "rho_eff_positive": positive, "delta": delta}


def sample_at(table: dict, z_points) -> dict:
    """Los campos de effective_w interpolados en unos redshifts (para las tablas)."""
    z = table["z"]
    return {k: [float(np.interp(zz, z, table[k])) for zz in z_points] for k in ("w_ecv", "w_eff", "delta")}


def p_values(T, T_null, tol: float = 1e-6) -> np.ndarray:
    """La fórmula de inference.p_value, vectorizada: p = (1 + #{T* ≥ T − tol})/(B + 1)."""
    s = np.sort(np.asarray(T_null, dtype=float))
    B = len(s)
    above = B - np.searchsorted(s, np.asarray(T, dtype=float) - tol, side="left")
    return (1.0 + above) / (B + 1.0)


def critical_T(T_null, alpha: float = 0.05, tol: float = 1e-6) -> float:
    """El menor T observado con p < α según p_values (umbral de la prueba con su distribución nula)."""
    s = np.sort(np.asarray(T_null, dtype=float))
    cand = s + tol + 1e-12
    ok = p_values(cand, s, tol) < alpha
    if not np.any(ok):
        return float("inf")
    return float(cand[np.argmax(ok)])


def zero_cmb_target(target: np.ndarray, design) -> np.ndarray:
    """El objetivo coherente con un diseño sin CMB (I.without_cmb): con σ = ∞ la teoría blanqueada del CMB es 0, así que el
    objetivo también debe serlo. Sin esto, el χ² lleva una constante Σ(x_CMB/σ)² que no depende del modelo."""
    t = np.array(target, dtype=float, copy=True)
    t[len(design.bao_z) + design.sn_A.shape[0]:] = 0.0
    return t


# ------------------------------------------------------------------ réplicas desde una verdad distinta del nulo
_SIM: dict = {}


def _sim_init(truth_w, design, null_model, arm_model, start, seed, with_region, cpl_model):
    _SIM.update(truth_w=truth_w, design=design, null=null_model, arm=arm_model, start=start, seed=seed,
                with_region=with_region, cpl=cpl_model)


def _sim_one(i: int) -> tuple:
    d = _SIM
    rng = np.random.default_rng([int(d["seed"]), int(i)])
    target = d["truth_w"] + rng.standard_normal(d["design"].n)
    f0 = I.fit_model(d["null"], d["design"], target, common_start=d["start"])
    fa = I.fit_model(d["arm"], d["design"], target, common_start=d["start"])
    row = {"T": f0.chi2 - fa.chi2, "ok": bool(f0.ok and fa.ok), "at_bound": bool(fa.at_bound)}
    if d["with_region"]:
        bg = d["arm"].background(fa.p)
        fc = I.fit_model(d["cpl"], d["design"], target, common_start=d["start"])
        proj = I.project_to_cpl(bg, d["cpl"], d["design"]) if bg.admissible else {"ok": False}
        if proj.get("ok") and proj["w0"] + proj["wa"] < 0.0:
            row["distance"] = I.region_distance(d["cpl"], d["design"], target, fc, proj["w0"], proj["wa"])
        else:
            row["distance"] = float("nan")
    return i, row


def simulate_T(truth_model, truth_p, null_model, arm_model, design, n: int, seed: int, workers: int = 1,
               with_region: bool = False, cpl_model=None) -> dict:
    """n réplicas desde la verdad (truth_model, truth_p). Devuelve T, ok, at_bound y, con with_region, la distancia de la
    proyección del brazo a la región del 95 % del w0waCDM ajustado a la misma réplica."""
    truth_w = I.whitened_theory(truth_model.background(np.asarray(truth_p, dtype=float)), design)
    args = (truth_w, design, null_model, arm_model, tuple(np.asarray(truth_p, dtype=float)[:3]), seed, with_region, cpl_model)
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers, initializer=_sim_init, initargs=args) as pool:
            rows = pool.map(_sim_one, range(n), chunksize=max(1, n // (8 * workers)))
    else:
        _sim_init(*args)
        rows = [_sim_one(i) for i in range(n)]
    rows.sort(key=lambda r: r[0])
    out = {"T": np.array([r[1]["T"] for r in rows]), "ok": np.array([r[1]["ok"] for r in rows]),
           "at_bound": np.array([r[1]["at_bound"] for r in rows]), "n": n, "seed": seed}
    if with_region:
        out["distance"] = np.array([r[1]["distance"] for r in rows])
    return out


def power_summary(sim: dict, T_null, alpha: float = 0.05, region_threshold: float = I.CHI2_95_2DOF) -> dict:
    """Fracciones de réplicas por desenlace de la regla de R8 restringida a lo que depende del ruido (las condiciones
    físicas no dependen de él): significativa (p < α), significativa y dentro de la región (A), significativa y fuera (B)."""
    p = p_values(sim["T"], T_null)
    sig = p < alpha
    out = {"n": int(sim["n"]), "seed": int(sim["seed"]), "failed_fraction": float(1.0 - np.mean(sim["ok"])),
           "power_significant": float(np.mean(sig)), "mc_error": float(np.sqrt(np.mean(sig) * (1 - np.mean(sig)) / sim["n"])),
           "T_mean": float(np.mean(sim["T"])), "T_median": float(np.median(sim["T"])),
           "T_quantiles": {q: float(np.quantile(sim["T"], float(q))) for q in ("0.05", "0.16", "0.5", "0.84", "0.95")},
           "fraction_at_bound": float(np.mean(sim["at_bound"]))}
    if "distance" in sim:
        dist = np.asarray(sim["distance"], dtype=float)
        inside = np.isfinite(dist) & (dist <= region_threshold)
        out["fraction_letter_A"] = float(np.mean(sig & inside))
        out["fraction_letter_B"] = float(np.mean(sig & ~inside))
        out["fraction_inside_region"] = float(np.mean(inside))
    return out
