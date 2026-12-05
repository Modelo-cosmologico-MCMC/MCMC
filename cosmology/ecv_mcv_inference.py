"""Contraste del catálogo de conversión ECV–MCV con los datos (R8): vector teórico, ajuste, región del plano (w0, wa),
proyección, calibración por bootstrap paramétrico, multiplicidad y regla de letras.

Decisiones del autor del 14-nov-2026 (docs/decisiones_autor_2026-11-14_r8.md). El fondo y el crecimiento están en
cosmology/ecv_mcv_background.py. Nada de este módulo lee un valor observado salvo observed_target, que falla cerrado sin
la preinscripción congelada.

EL VECTOR. Tres bloques, los que usa la combinación «DESI DR2 + DES-Dovekie + CMB»:
  - BAO de DESI DR2 (13 componentes D_M/r_d, D_H/r_d, D_V/r_d con su covarianza). r_d sale de la física temprana estándar
    con la fórmula de ajuste que usa DESI (Brieden, Gil-Marín y Verde 2023), evaluada en la materia TEMPRANA.
  - Supernovas de DES-Dovekie (covarianza inversa STAT+SYS, M marginalizada analíticamente, como el script oficial).
  - CMB comprimido de Planck 2018 (R, l_A, ω_b de Chen, Huang y Wang 2019), gaussiano diagonal como en
    cosmology/extended_likelihoods.py, con R = √Ω_m,temprana·χ(z*), l_A = π·χ(z*)/r_s(z*) y z* de Hu y Sugiyama.
  Hipótesis declarada: la conversión actúa solo a z < z_ini, así que la física anterior es la estándar.

LAS SUPERNOVAS, COMPRIMIDAS SIN PÉRDIDA. Con M marginalizada, χ̃² = Δᵀ·W̃·Δ con W̃ = W − W·1·1ᵀ·W/(1ᵀ·W·1). El modelo
solo entra por g(z) = 5·log10(χ(z)/z), que es suave: se interpola con un spline cúbico desde K nodos, g(z_i) = Σ B_ik·g_k,
y entonces χ̃² = |A·g_nodos − b|² + c con AᵀA = BᵀW̃B, b = Λ^{−1/2}Vᵀ·BᵀW̃·y y c independiente del modelo. Es exacto salvo
el error de interpolación de g (medido en los tests) y hace que una réplica de bootstrap sea un vector normal estándar.

EL AJUSTE. Mínimos cuadrados con cotas sobre el vector blanqueado, desde varios puntos de partida. Parámetros comunes
(Ω_m, h, ω_b) más las constantes del brazo, o (w0, wa) en la referencia.

LA REGIÓN Y LA PROYECCIÓN (decisión 2). La región conjunta del 95 % es {(w0, wa): χ²_perfil(w0, wa) − χ²_mín ≤ 5.991} del
ajuste w0waCDM a los mismos datos. La proyección de un brazo es el w0waCDM que mejor reproduce su vector teórico SIN RUIDO
con la covarianza del diseño: se define sin datos. Su fidelidad F es el χ² de ese ajuste.

LA SIGNIFICACIÓN (decisión 2). T = χ²_mín(Q = 0) − χ²_mín(brazo). El contacto no contiene a ΛCDM (con ξ = 0 queda la
evaporación E2), así que no se usa Wilks: p sale de un bootstrap paramétrico bajo el mejor ajuste de Q = 0, que vale igual
para brazos anidados, con cota o sin constante. Los secundarios se corrigen con Holm.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from cosmology.ecv_mcv_background import (
    C_KMS,
    DEFICITS,
    N_U,
    SIGMA8_FID,
    Arm,
    Background,
    Conversion,
    arm_conversion,
    cpl_background,
    f_sigma8,
    fiducial_growth_today,
    no_conversion,
    solve_background,
    solve_growth,
    stability_report,
)
from cosmology.extended_likelihoods import CMB_OBS, N_EFF, z_star_hu_sugiyama

COMMON = ("Omega_m", "h", "omega_b")
COMMON_LO = (0.15, 0.50, 0.019)
COMMON_HI = (0.60, 0.90, 0.026)
COMMON_START = (0.31, 0.68, 0.0224)
COMMON_SCALE = (0.02, 0.02, 0.0005)
CHI2_95_2DOF = 5.991464547107979
BIG = 1.0e3                                # residuo de un punto no admisible (densidades no positivas)
LETTER_ORDER = ("A", "B", "INDETERMINADO", "C")
# El ΛCDM medio de Planck 2018 TT,TE,EE+lowE (Planck 2018 VI, tabla 2): H0 = 67.27, Ω_m·h² = 0.1432, Ω_b·h² = 0.02236.
PLANCK_ANCHOR = {"h": 0.6727, "omega_m": 0.1432, "omega_b": 0.02236}
FIT_TOL = 1e-10


def r_drag_mpc(omega_b: float, omega_m: float) -> float:
    """r_d en Mpc con la fórmula de ajuste que usa DESI (Brieden, Gil-Marín y Verde 2023; DESI 2024 VI, ec. 2.5)."""
    return 147.05 * (omega_b / 0.02236) ** -0.13 * (omega_m / 0.1432) ** -0.23 * (N_EFF / 3.04) ** -0.1


# ------------------------------------------------------------------ el diseño (covarianzas y redshifts, sin valores)
@dataclass
class Design:
    """El diseño del experimento: dónde se mide y con qué covarianza. No contiene ningún valor observado."""
    label: str
    bao_z: np.ndarray
    bao_kind: tuple
    bao_Linv: np.ndarray
    sn_nodes: np.ndarray
    sn_A: np.ndarray
    sn_to_b: np.ndarray
    sn_n: int
    cmb_sigma: np.ndarray
    provenance: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.bao_z) + self.sn_A.shape[0] + 3

    @property
    def n_points(self) -> dict:
        return {"bao": int(len(self.bao_z)), "sn": int(self.sn_n), "cmb": 3}


def without_cmb(design: Design) -> Design:
    """El mismo diseño sin el bloque del CMB (sensibilidad): con error infinito, sus tres residuos son cero. Sin el CMB,
    h hace de calibración libre de la escala de las BAO (H0·r_d) y ω_b debe fijarse."""
    from dataclasses import replace
    return replace(design, label=design.label + " (sin CMB)", cmb_sigma=np.full(3, np.inf))


def compress_sn(zHD: np.ndarray, W: np.ndarray, n_nodes: int = 48) -> tuple:
    """Nodos, A y el operador que lleva y = μ − 5·log10(z·(1 + z_hel)) a b (ver el docstring del módulo)."""
    zHD = np.asarray(zHD, dtype=float)
    nodes = np.linspace(float(zHD.min()), float(zHD.max()), n_nodes)
    Bm = CubicSpline(nodes, np.eye(n_nodes))(zHD)
    W1 = W @ np.ones(len(zHD))
    Wt_B = W @ Bm - np.outer(W1, W1 @ Bm) / float(np.sum(W1))
    G = Bm.T @ Wt_B
    lam, V = np.linalg.eigh(0.5 * (G + G.T))
    keep = lam > lam.max() * 1e-10                                  # cae el modo constante, que M absorbe
    A = np.sqrt(lam[keep])[:, None] * V[:, keep].T
    to_b = (V[:, keep].T / np.sqrt(lam[keep])[:, None]) @ Wt_B.T
    return nodes, A, to_b


def make_design(label: str, bao_z, bao_kind, bao_cov, sn_zHD, sn_W, cmb_sigma, n_nodes: int = 48, provenance=None) -> Design:
    L = np.linalg.cholesky(np.asarray(bao_cov, dtype=float))
    nodes, A, to_b = compress_sn(sn_zHD, np.asarray(sn_W, dtype=float), n_nodes)
    return Design(label=label, bao_z=np.asarray(bao_z, dtype=float), bao_kind=tuple(bao_kind), bao_Linv=np.linalg.inv(L),
                  sn_nodes=nodes, sn_A=A, sn_to_b=to_b, sn_n=len(sn_zHD), cmb_sigma=np.asarray(cmb_sigma, dtype=float),
                  provenance=dict(provenance or {}))


def synthetic_parts(seed: int = 0, n_sn: int = 120) -> dict:
    """Las piezas de un experimento sintético pequeño: siete bins de BAO con (D_M, D_H) correlacionados, supernovas con
    error por objeto más un modo común, y los errores del CMB comprimido."""
    rng = np.random.default_rng(seed)
    zb = np.array([0.30, 0.51, 0.71, 0.93, 1.32, 1.48, 2.33])
    kinds, z = [], []
    cov = np.zeros((14, 14))
    for i, zi in enumerate(zb):
        kinds += ["DM_over_rs", "DH_over_rs"]
        z += [zi, zi]
        s1, s2 = 0.012 * (8.0 + 12.0 * zi), 0.02 * 20.0 / (1.0 + zi)
        cov[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[s1 * s1, -0.4 * s1 * s2], [-0.4 * s1 * s2, s2 * s2]]
    zs = np.sort(rng.uniform(0.02, 1.12, n_sn))
    sn_cov = np.diag(rng.uniform(0.08, 0.16, n_sn) ** 2) + 0.02 ** 2 * np.outer(1.0 + zs, 1.0 + zs)
    return {"bao_z": np.array(z), "bao_kind": tuple(kinds), "bao_cov": cov, "sn_zHD": zs, "sn_cov": sn_cov,
            "sn_W": np.linalg.inv(sn_cov), "cmb_sigma": np.array([v[1] for v in CMB_OBS.values()]), "seed": seed}


def synthetic_design(seed: int = 0, n_sn: int = 120, n_nodes: int = 24) -> Design:
    """Un diseño sintético pequeño para los tests y el ensayo (ver synthetic_parts)."""
    s = synthetic_parts(seed, n_sn)
    return make_design("sintético", s["bao_z"], s["bao_kind"], s["bao_cov"], s["sn_zHD"], s["sn_W"], s["cmb_sigma"], n_nodes,
                       {"kind": "sintético", "seed": seed})


def repo_design(n_nodes: int = 48) -> Design:
    """El diseño de la combinación real: covarianza y redshifts de DESI DR2, covarianza inversa STAT+SYS y redshifts de
    DES-Dovekie, errores del CMB comprimido. El lector de DESI devuelve también sus valores; aquí se descartan sin usarse."""
    from cosmology.desi_bao import load_desi_dr2_all
    from cosmology.dovekie_sn import load_dovekie_design, load_dovekie_inv_cov
    z, kinds, _unused_values, bins, cov = load_desi_dr2_all()
    des = load_dovekie_design()
    return make_design("DESI DR2 + DES-Dovekie + CMB comprimido", z, kinds, cov, des["zHD"], load_dovekie_inv_cov("STAT+SYS"),
                       [CMB_OBS[k][1] for k in ("R", "l_A", "omega_b")], n_nodes,
                       {"bao": "data/raw/desi_dr2 (ALL_GCcomb)", "bao_bins": list(bins), "sn": "data/raw/des_dovekie (STAT+SYS)",
                        "cmb": "Planck 2018 comprimido (Chen, Huang y Wang 2019), diagonal", "n_sn": int(des["n_sn"])})


def target_from_values(design: Design, bao_values, sn_y, sn_W, cmb_values) -> dict:
    """El vector observado, blanqueado, a partir de los valores crudos: las BAO en el orden del diseño, y_i = μ_i −
    5·log10(z_i·(1 + z_hel,i)) de las supernovas con su covarianza inversa, y (R, l_A, ω_b). sn_const es la parte del χ² de
    las supernovas que no depende del modelo: |A·g − b|² + sn_const es el χ̃² oficial con M marginalizada."""
    sn_y, sn_W = np.asarray(sn_y, dtype=float), np.asarray(sn_W, dtype=float)
    if len(sn_y) != design.sn_to_b.shape[1] or len(bao_values) != len(design.bao_z):
        raise ValueError("los valores no tienen el tamaño del diseño")
    b = design.sn_to_b @ sn_y
    Wy = sn_W @ sn_y
    const = float(sn_y @ Wy - float(np.sum(Wy)) ** 2 / float(np.sum(sn_W)) - b @ b)
    return {"w": np.concatenate([design.bao_Linv @ np.asarray(bao_values, dtype=float), b,
                                 np.asarray(cmb_values, dtype=float) / design.cmb_sigma]),
            "sn_const": const, "n_points": design.n_points}


def observed_target(design: Design, prereg_path: Path) -> dict:
    """El vector observado. FALLA CERRADO si la preinscripción no está congelada: es la única puerta por la que un valor
    medido de la expansión entra en R8."""
    if not Path(prereg_path).exists():
        raise SystemExit(f"FALLO CERRADO: no existe la preinscripción congelada {prereg_path}; los datos no se leen")
    from cosmology.desi_bao import load_desi_dr2_all
    from cosmology.dovekie_sn import load_dovekie_hd, load_dovekie_inv_cov
    _z, _kinds, values, _bins, _cov = load_desi_dr2_all()
    hd = load_dovekie_hd()
    y = hd["MU"] - 5.0 * np.log10(hd["zHD"] * (1.0 + hd["zHEL"]))
    return target_from_values(design, values, y, load_dovekie_inv_cov("STAT+SYS"), [CMB_OBS[k][0] for k in ("R", "l_A", "omega_b")])


# ------------------------------------------------------------------ supernovas alternativas (sensibilidad sin letra)
# Instrucción del autor del 3-dic (docs/instruccion_autor_2026-12-03.md): Pantheon+, DESY5 y Union3 «pueden figurar como
# sensibilidades sin letra, sujetas a la disponibilidad y verificación de sus datos». Cada conjunto sustituye al bloque de
# DES-Dovekie con las mismas BAO y el mismo CMB. Solo entra si sus bytes coinciden con el sha256 que fija su manifiesto.
REPO_ROOT = Path(__file__).resolve().parent.parent
SN_SENSITIVITY = {
    "union3": {"what": "Union3 (UNITY; Rubin et al. 2023): 22 nodos de μ(z) con su covarianza inversa (la matriz del fichero "
                       "lo es: su diagonal va de 12 a 5648 mag⁻²)",
               "manifest": "data/manifests/union3.json", "dir": "data/raw/union3", "files": ["mu_mat_union3_cosmo=2_mu.fits"]},
    "pantheonplus": {"what": "Pantheon+ (Scolnic et al. 2022; Brout et al. 2022): covarianza STAT+SYS, zHD > 0.01 y sin los "
                             "calibradores de SH0ES (IS_CALIBRATOR = 1)",
                     "manifest": "data/manifests/pantheonplus.json", "dir": "data/pantheon",
                     "files": ["PantheonPlusSH0ES.dat", "PantheonPlusSH0ES_STATSYS.cov"], "z_min": 0.01},
    "desy5": {"what": "DES-SN5YR original (DES Collaboration 2024): no ingerido en el repositorio, sin manifiesto",
              "manifest": None, "dir": None, "files": []},
}


def sn_dataset_status(name: str, root: Path = REPO_ROOT) -> dict:
    """Si un conjunto alternativo puede entrar: manifiesto presente y bytes que coinciden con sus sha256."""
    import hashlib
    import json
    meta = SN_SENSITIVITY[name]
    if not meta["manifest"]:
        return {"available": False, "reason": "no ingerido: falta un manifiesto con versión, bytes y sha256"}
    man_path = Path(root) / meta["manifest"]
    if not man_path.exists():
        return {"available": False, "reason": f"falta el manifiesto {meta['manifest']}"}
    man = json.loads(man_path.read_text(encoding="utf-8"))
    pinned = {f["file"]: f["sha256"] for f in man.get("files", [])}
    out = {"manifest": meta["manifest"], "version": man.get("version"), "files": {}}
    for f in meta["files"]:
        path = Path(root) / meta["dir"] / f
        if f not in pinned:
            return {**out, "available": False, "reason": f"el manifiesto no fija {f}"}
        if not path.exists():
            return {**out, "available": False, "reason": f"faltan los bytes de {f} en este clon"}
        if hashlib.sha256(path.read_bytes()).hexdigest() != pinned[f]:
            return {**out, "available": False, "reason": f"{f} no coincide con el sha256 de su manifiesto"}
        out["files"][f] = pinned[f]
    return {**out, "available": True, "reason": "bytes verificados contra el manifiesto"}


def _union3_matrix(root: Path) -> np.ndarray:
    from astropy.io import fits
    return np.asarray(fits.getdata(Path(root) / "data/raw/union3/mu_mat_union3_cosmo=2_mu.fits"), dtype=float)


def _pantheon_table(root: Path) -> tuple:
    rows = (Path(root) / "data/pantheon/PantheonPlusSH0ES.dat").read_text(encoding="utf-8").splitlines()
    header = rows[0].split()
    return header, [ln.split() for ln in rows[1:] if ln.strip()]


def _pantheon_mask(header: list, data: list, z_min: float) -> np.ndarray:
    z = np.array([float(r[header.index("zHD")]) for r in data])
    cal = np.array([int(float(r[header.index("IS_CALIBRATOR")])) for r in data])
    return (z > z_min) & (cal == 0)


def sn_alternative_parts(name: str, root: Path = REPO_ROOT) -> dict:
    """El diseño de un conjunto alternativo: z (CMB y heliocéntrico) y la covarianza inversa. Sin valores: el lector
    descarta μ sin usarla, como repo_design hace con DES-Dovekie."""
    st = sn_dataset_status(name, root)
    if not st["available"]:
        raise ValueError(f"{name}: {st['reason']}")
    if name == "union3":
        m = _union3_matrix(root)
        z = m[0, 1:].copy()
        return {"zHD": z, "zHEL": z.copy(), "W": m[1:, 1:].copy(), "n_sn": int(len(z))}
    if name == "pantheonplus":
        header, data = _pantheon_table(root)
        keep = _pantheon_mask(header, data, SN_SENSITIVITY[name]["z_min"])
        raw = np.loadtxt(Path(root) / "data/pantheon/PantheonPlusSH0ES_STATSYS.cov")
        n = int(raw[0])
        if n != len(data):
            raise ValueError("pantheonplus: la covarianza no tiene el tamaño de la tabla")
        cov = raw[1:].reshape(n, n)[np.ix_(keep, keep)]
        z = np.array([float(r[header.index("zHD")]) for r in data])[keep]
        zh = np.array([float(r[header.index("zHEL")]) for r in data])[keep]
        return {"zHD": z, "zHEL": zh, "W": np.linalg.inv(cov), "n_sn": int(keep.sum())}
    raise ValueError(f"{name}: sin lector")


def sn_alternative_design(base: Design, name: str, n_nodes: int = 48, root: Path = REPO_ROOT) -> Design:
    """El diseño de la combinación con el conjunto alternativo en lugar de DES-Dovekie: mismas BAO y mismo CMB."""
    from dataclasses import replace
    parts = sn_alternative_parts(name, root)
    nodes, A, to_b = compress_sn(parts["zHD"], parts["W"], n_nodes)
    return replace(base, label=f"{base.label} — sensibilidad: {name} en lugar de DES-Dovekie", sn_nodes=nodes, sn_A=A,
                   sn_to_b=to_b, sn_n=parts["n_sn"], provenance={**base.provenance, "sn": SN_SENSITIVITY[name]["what"],
                                                                   "sn_sensitivity": name})


def sn_alternative_target(design: Design, name: str, prereg_path: Path, root: Path = REPO_ROOT) -> dict:
    """El vector observado con el conjunto alternativo. FALLA CERRADO sin la preinscripción congelada."""
    if not Path(prereg_path).exists():
        raise SystemExit(f"FALLO CERRADO: no existe la preinscripción congelada {prereg_path}; los datos no se leen")
    parts = sn_alternative_parts(name, root)
    if name == "union3":
        mu = _union3_matrix(root)[1:, 0]
    else:
        header, data = _pantheon_table(root)
        keep = _pantheon_mask(header, data, SN_SENSITIVITY[name]["z_min"])
        mu = np.array([float(r[header.index("MU_SH0ES")]) for r in data])[keep]
    y = mu - 5.0 * np.log10(parts["zHD"] * (1.0 + parts["zHEL"]))
    from cosmology.desi_bao import load_desi_dr2_all
    _z, _kinds, values, _bins, _cov = load_desi_dr2_all()
    return target_from_values(design, values, y, parts["W"], [CMB_OBS[k][0] for k in ("R", "l_A", "omega_b")])


def delta_bic(T: float, k_arm: int, k_null: int, n: int) -> float:
    """ΔBIC del brazo frente al control Q0: (χ²_brazo + k_brazo·ln n) − (χ²_Q0 + k_Q0·ln n) = −T + Δk·ln n. Diagnóstico
    secundario sin letra (instrucción del autor del 3-dic): la regla de letras es la de la decisión 2."""
    return float(-T + (k_arm - k_null) * math.log(n))


# ------------------------------------------------------------------ el vector teórico
def _cmb_raw(bg: Background) -> tuple:
    """(R, l_A, z*) con las definiciones de este código: z* de Hu y Sugiyama, R = √Ω_m,temprana·χ(z*), l_A = π·χ(z*)/r_s(z*)."""
    z_star = z_star_hu_sugiyama(bg.omega_b, bg.omega_m_early)
    chi_star = float(bg.chi_of_u(math.log1p(z_star))[0])
    return math.sqrt(bg.omega_m_early) / bg.h * chi_star, math.pi * chi_star / bg.sound_horizon(z_star), z_star


@lru_cache(maxsize=1)
def cmb_calibration() -> dict:
    """Los priors comprimidos resumen el posterior ΛCDM de Planck, así que en el ΛCDM medio de Planck (PLANCK_ANCHOR) deben
    valer sus valores centrales. Con las definiciones de este código, R los reproduce a 3·10⁻⁵, pero l_A queda un 0.275 %
    por encima (9σ): el horizonte sonoro de quienes derivaron los priors no es el de la integral simple con z* de Hu y
    Sugiyama. Sin corregirlo, ΛCDM tendría que desplazar (Ω_m, h) para absorber ese desajuste y cualquier modelo con
    libertad tardía «mejoraría» por un artefacto. Estos dos factores, fijados en el ancla e iguales para todos los
    modelos (comparten la física temprana), llevan la definición de este código a la de los priors."""
    h, wm, wb = PLANCK_ANCHOR["h"], PLANCK_ANCHOR["omega_m"], PLANCK_ANCHOR["omega_b"]
    R, lA, z_star = _cmb_raw(solve_background(wm / h ** 2, h, wb, no_conversion()))
    return {"R": CMB_OBS["R"][0] / R, "l_A": CMB_OBS["l_A"][0] / lA, "R_code": R, "l_A_code": lA, "z_star": z_star,
            "anchor": dict(PLANCK_ANCHOR)}


# R8-B: corrección de primer orden validada frente a CAMB 2.0.5.
# Ajustada exclusivamente sobre los 27 puntos LCDM del diagnóstico publicado.
# Las 74 configuraciones independientes V1/V2 son la validación externa al ajuste,
# NO datos cosmológicos observados. R permanece intacto.
# Alcance: consistencia numérica con CAMB, con sus mismos supuestos de fondo, en ±3σ de (ω_m, ω_b, h) alrededor del
# ancla (a ±4σ, 0.003σ); no es una validación cosmológica independiente. Fuera de ese dominio el factor extrapola.
# Los coeficientes son los de results/2026-11-14_ecv_mcv_conversion/alternativas_puerta_cmb/cmb_first_order_vs_camb.json
# (un test exige que coincidan exactamente).
CMB_FIRST_ORDER = {
    "a_b": 0.05955477961170529,
    "a_m": 0.0008143045553429399,
    "omega_b_anchor": PLANCK_ANCHOR["omega_b"],
    "omega_m_anchor": PLANCK_ANCHOR["omega_m"],
}


def cmb_first_order_factor(omega_m_early: float, omega_b: float) -> float:
    """Factor relativo de l_A de R8-B, igual a 1 en el ancla.

    omega_m_early es la densidad física de materia ANTES de la conversión,
    no la materia actual. Esta función no altera R ni omega_b.
    """
    factor = (1.0
              + CMB_FIRST_ORDER["a_b"] * (omega_b - CMB_FIRST_ORDER["omega_b_anchor"])
              + CMB_FIRST_ORDER["a_m"] * (omega_m_early - CMB_FIRST_ORDER["omega_m_anchor"]))
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("Corrección CMB R8-B fuera de su dominio físico")
    return float(factor)


def theory_blocks(bg: Background, design: Design) -> dict:
    """Los tres bloques sin blanquear: BAO (en el orden del diseño), g(z) = 5·log10(χ/z) en los nodos y (R, l_A, ω_b), estos
    dos con la calibración de cmb_calibration; l_A lleva además el factor de primer orden de R8-B (cmb_first_order_factor)
    en ω_b y en la materia temprana ω_m,early, la que ve el CMB, no la de hoy."""
    rd = r_drag_mpc(bg.omega_b, bg.omega_m_early)
    dh0 = C_KMS / (100.0 * bg.h)
    chi, E = bg.chi_of_z(design.bao_z), bg.E_of_z(design.bao_z)
    dm, dh = dh0 * chi / rd, dh0 / (E * rd)
    bao = np.empty(len(design.bao_z))
    for i, kind in enumerate(design.bao_kind):
        if kind == "DM_over_rs":
            bao[i] = dm[i]
        elif kind == "DH_over_rs":
            bao[i] = dh[i]
        elif kind == "DV_over_rs":
            bao[i] = (design.bao_z[i] * dm[i] ** 2 * dh[i]) ** (1.0 / 3.0)
        else:
            raise ValueError(kind)
    sn = 5.0 * np.log10(bg.chi_of_z(design.sn_nodes) / design.sn_nodes)
    cal = cmb_calibration()
    R, lA, z_star = _cmb_raw(bg)
    return {"bao": bao, "sn": sn,
            "cmb": np.array([cal["R"] * R, cal["l_A"] * cmb_first_order_factor(bg.omega_m_early, bg.omega_b) * lA,
                             bg.omega_b]), "z_star": z_star, "r_d": rd}


def whiten(blocks: dict, design: Design) -> np.ndarray:
    return np.concatenate([design.bao_Linv @ blocks["bao"], design.sn_A @ blocks["sn"], blocks["cmb"] / design.cmb_sigma])


def whitened_theory(bg: Background, design: Design) -> np.ndarray:
    return whiten(theory_blocks(bg, design), design)


def block_chi2(w_model: np.ndarray, w_target: np.ndarray, design: Design) -> dict:
    r = w_model - w_target
    nb = len(design.bao_z)
    ns = design.sn_A.shape[0]
    return {"bao": float(r[:nb] @ r[:nb]), "sn": float(r[nb:nb + ns] @ r[nb:nb + ns]), "cmb": float(r[nb + ns:] @ r[nb + ns:])}


# ------------------------------------------------------------------ los modelos
class Model:
    """Un modelo del fondo: parámetros comunes (Ω_m, h, ω_b) más los suyos, con cotas y puntos de partida."""
    name = ""
    extra: tuple = ()
    lo: tuple = ()
    hi: tuple = ()
    scale: tuple = ()
    starts: tuple = ((),)

    def background(self, p) -> Background:
        raise NotImplementedError


class NoConversionModel(Model):
    """El control explícito Q = 0 (ΛCDM plano)."""
    name = "Q0"

    def __init__(self, z_ini: float = 6.0, n_u: int = N_U):
        self._conv = no_conversion(z_ini, n_u)

    def background(self, p):
        return solve_background(p[0], p[1], p[2], self._conv)


class CPLModel(Model):
    """La referencia w0waCDM: w(a) = w0 + wa·(1 − a), con w0 + wa < 0."""
    name = "CPL"
    extra = ("w0", "wa")
    lo, hi, scale = (-3.0, -3.0), (1.0, 2.0), (0.1, 0.3)
    starts = ((-1.0, 0.0), (-0.8, -0.7), (-0.6, -1.3))

    def __init__(self, z_ini: float = 6.0, n_u: int = N_U):
        self._z_ini, self._n_u = z_ini, n_u

    def background(self, p):
        return cpl_background(p[0], p[1], p[2], p[3], p[4], self._z_ini, self._n_u)


def _grid_starts(n: int) -> tuple:
    if n == 0:
        return ((),)
    if n == 1:
        return ((0.1,), (0.5,), (0.9,))
    return ((0.2, 0.2), (0.2, 0.8), (0.8, 0.2), (0.8, 0.8), (0.5, 0.5))


class ArmModel(Model):
    """Un brazo del catálogo, con sus constantes libres en [0, hi] (hi = 1 en el dominio principal de la decisión 1)."""

    def __init__(self, arm: Arm, profiles_u: dict, hi: float = 1.0):
        self.arm, self._prof = arm, profiles_u
        self.name, self.extra = arm.name, arm.free
        n = len(arm.free)
        self.lo, self.hi, self.scale = (0.0,) * n, (float(hi),) * n, (0.2 * hi,) * n
        self.starts = tuple(tuple(hi * v for v in s) for s in _grid_starts(n))

    def conversion(self, values) -> Conversion:
        return arm_conversion(self.arm, values, self._prof)

    def background(self, p):
        return solve_background(p[0], p[1], p[2], self.conversion(p[3:]))


class ShapeModel(Model):
    """Una ley sintética para los tests y para la calibración previa a los datos: q(u) = Σ c_i·forma_i(u) + fija(u). Con
    «fija» distinta de cero el modelo no contiene a Q = 0, como el contacto."""

    def __init__(self, name: str, shapes, fixed=None, hi: float = 1.0, z_ini: float = 6.0, n_u: int = N_U):
        base = no_conversion(z_ini, n_u)
        self._u = base.u
        z = np.expm1(base.u)
        self._shapes = [np.asarray(f(z), dtype=float) * np.ones_like(z) for f in shapes]
        self._fixed = np.zeros_like(z) if fixed is None else np.asarray(fixed(z), dtype=float) * np.ones_like(z)
        n = len(self._shapes)
        self.name, self.extra = name, tuple(f"c{i + 1}" for i in range(n))
        self.lo, self.hi, self.scale = (0.0,) * n, (float(hi),) * n, (0.2 * hi,) * n
        self.starts = tuple(tuple(hi * v for v in s) for s in _grid_starts(n))

    def conversion(self, values) -> Conversion:
        q = self._fixed.copy()
        for c, s in zip(values, self._shapes):
            q = q + float(c) * s
        return Conversion(u=self._u, q=q)

    def background(self, p):
        return solve_background(p[0], p[1], p[2], self.conversion(p[3:]))


class ConstantConversionModel(Model):
    """El control fenomenológico: conversión constante en tiempo cósmico, ρ̇_E = −κ·H0·ρ_c0, con la energía entrando en la
    MCV. No es una ley del catálogo y no lleva letra."""
    name = "conversion-constante"
    extra = ("kappa",)
    lo, hi, scale = (0.0,), (0.6,), (0.1,)
    starts = ((0.05,), (0.3,))

    def __init__(self, z_ini: float = 6.0, n_u: int = N_U):
        self._base = no_conversion(z_ini, n_u)

    def background(self, p):
        return solve_background(p[0], p[1], p[2], Conversion(u=self._base.u, q=self._base.q, kappa=float(p[3])))


# ------------------------------------------------------------------ el ajuste
@dataclass
class Fit:
    name: str
    chi2: float
    p: np.ndarray
    names: tuple
    ok: bool
    at_bound: tuple
    starts_chi2: tuple
    nfev: int

    def as_dict(self) -> dict:
        return {"name": self.name, "chi2": self.chi2, "params": {n: float(v) for n, v in zip(self.names, self.p)}, "ok": self.ok,
                "at_bound": list(self.at_bound), "starts_chi2": [float(v) for v in self.starts_chi2], "nfev": self.nfev}


def fit_model(model: Model, design: Design, target: np.ndarray, fixed: dict | None = None, starts=None,
              common_start=COMMON_START, max_nfev: int = 300, tol: float = FIT_TOL) -> Fit:
    """Mínimo de χ² = |w(p) − objetivo|² con cotas, desde cada punto de partida de las constantes propias. fixed fija
    parámetros por nombre (para el perfil). Un punto no admisible devuelve un residuo grande."""
    names = COMMON + tuple(model.extra)
    lo_all, hi_all = np.array(COMMON_LO + tuple(model.lo)), np.array(COMMON_HI + tuple(model.hi))
    scale_all = np.array(COMMON_SCALE + tuple(model.scale))
    fixed = dict(fixed or {})
    free = [i for i, n in enumerate(names) if n not in fixed]
    base = np.array(tuple(common_start) + tuple(model.starts[0]), dtype=float)
    for n, v in fixed.items():
        base[names.index(n)] = float(v)

    def assemble(x):
        p = base.copy()
        p[free] = x
        return p

    def resid(x):
        bg = model.background(assemble(x))
        if not bg.admissible:
            return np.full(design.n, BIG)
        return whitened_theory(bg, design) - target

    best, tried, nfev = None, [], 0
    for s in (starts if starts is not None else model.starts):
        p0 = base.copy()
        p0[3:] = np.array(s, dtype=float) if len(s) else p0[3:]
        for n, v in fixed.items():
            p0[names.index(n)] = float(v)
        x0 = np.clip(p0[free], lo_all[free] + 1e-9, hi_all[free] - 1e-9)
        if not free:
            r = resid(x0)
            sol_x, cost, ok, nf = x0, float(r @ r), True, 1
        else:
            sol = least_squares(resid, x0, bounds=(lo_all[free], hi_all[free]), method="trf", x_scale=scale_all[free],
                                ftol=tol, xtol=tol, gtol=tol, max_nfev=max_nfev)
            sol_x, cost, ok, nf = sol.x, 2.0 * float(sol.cost), bool(sol.success), int(sol.nfev)
        nfev += nf
        tried.append(cost)
        if best is None or cost < best[0]:
            best = (cost, assemble(sol_x), ok)
    chi2, p, ok = best
    span = hi_all - lo_all
    at = tuple(n for i, n in enumerate(names) if i in free and (p[i] - lo_all[i] < 1e-6 * span[i] or hi_all[i] - p[i] < 1e-6 * span[i]))
    return Fit(name=model.name, chi2=float(chi2), p=p, names=names, ok=bool(ok and chi2 < 0.5 * BIG * BIG), at_bound=at,
               starts_chi2=tuple(tried), nfev=nfev)


def multistart_spread(fit: Fit) -> float:
    """Diferencia entre los dos mejores χ² de los puntos de partida: si es grande, hay más de un mínimo."""
    s = sorted(fit.starts_chi2)
    return float(s[1] - s[0]) if len(s) > 1 else 0.0


# ------------------------------------------------------------------ la región del plano y la proyección
def cpl_profile(cpl: CPLModel, design: Design, target: np.ndarray, w0: float, wa: float, common_start=COMMON_START) -> float:
    """χ² del w0waCDM con (w0, wa) fijos, minimizado en (Ω_m, h, ω_b)."""
    return fit_model(cpl, design, target, fixed={"w0": w0, "wa": wa}, starts=((w0, wa),), common_start=common_start).chi2


def region_distance(cpl: CPLModel, design: Design, target: np.ndarray, cpl_best: Fit, w0: float, wa: float) -> float:
    """D(w0, wa) = χ²_perfil(w0, wa) − χ²_mín del w0waCDM: el punto está en la región conjunta del 95 % si D ≤ 5.991."""
    return cpl_profile(cpl, design, target, w0, wa, common_start=tuple(cpl_best.p[:3])) - cpl_best.chi2


def project_to_cpl(bg: Background, cpl: CPLModel, design: Design) -> dict:
    """La proyección de un fondo al plano: el w0waCDM que mejor reproduce su vector teórico sin ruido con la covarianza del
    diseño. No usa ningún valor observado. fidelity es el χ² de ese ajuste (0 si el fondo es un w0waCDM)."""
    fit = fit_model(cpl, design, whitened_theory(bg, design), common_start=(bg.Omega_m, bg.h, bg.omega_b))
    return {"w0": float(fit.p[3]), "wa": float(fit.p[4]), "fidelity": float(fit.chi2), "ok": fit.ok,
            "params": {n: float(v) for n, v in zip(fit.names, fit.p)}}


def gauss_newton_covariance(model: Model, design: Design, p: np.ndarray, step: float = 1e-4) -> np.ndarray:
    """(JᵀJ)⁻¹ del vector blanqueado en p, por diferencias centradas: la covarianza de Fisher de los parámetros."""
    scale = np.array(COMMON_SCALE + tuple(model.scale))
    J = np.empty((design.n, len(p)))
    for i in range(len(p)):
        dp = np.zeros(len(p))
        dp[i] = step * scale[i]
        J[:, i] = (whitened_theory(model.background(p + dp), design) - whitened_theory(model.background(p - dp), design)) / (2.0 * dp[i])
    return np.linalg.inv(J.T @ J)


# ------------------------------------------------------------------ crecimiento y estabilidad (condiciones físicas)
def growth_checks(bg: Background, z, fs8, sigma, sigma8_fid: float = SIGMA8_FID) -> dict:
    """χ² de fσ8 y las magnitudes de estabilidad del cierre principal («halos») con las dos variantes del déficit de ECV, y
    del cierre homogéneo (sensibilidad). No ajusta nada: es la predicción del fondo dado."""
    z, fs8, sigma = (np.asarray(v, dtype=float) for v in (z, fs8, sigma))
    d0 = fiducial_growth_today()
    out = {}
    for closure, deficit in [("halos", d) for d in DEFICITS] + [("homogeneo", "reservorio")]:
        g = solve_growth(bg, closure=closure, deficit=deficit)
        pred = f_sigma8(g, z, d0, sigma8_fid)
        key = deficit if closure == "halos" else "homogeneo"
        out[key] = {"chi2": float(np.sum(((pred - fs8) / sigma) ** 2)), "fsigma8": [float(v) for v in pred],
                    "sigma8_today": float(sigma8_fid * g["delta_m"][0] / d0), **stability_report(g)}
    return out


# ------------------------------------------------------------------ calibración por bootstrap paramétrico
_BOOT = {}


def _boot_init(models, null_model, design, w_null, p_null, seed):
    _BOOT.update(models=models, null=null_model, design=design, w_null=w_null, p_null=p_null, seed=seed)


def _boot_one(i: int) -> tuple:
    d = _BOOT
    rng = np.random.default_rng([int(d["seed"]), int(i)])
    target = d["w_null"] + rng.standard_normal(d["design"].n)
    start = tuple(d["p_null"][:3])
    f0 = fit_model(d["null"], d["design"], target, common_start=start)
    out, ok = {}, f0.ok
    for name, m in d["models"].items():
        fa = fit_model(m, d["design"], target, common_start=start)
        out[name] = f0.chi2 - fa.chi2
        ok = ok and fa.ok
    return i, out, ok


def bootstrap_null(models: dict, null_model: Model, null_fit: Fit, design: Design, n: int, seed: int, workers: int = 1,
                   first: int = 0) -> dict:
    """La distribución de T = χ²_mín(Q = 0) − χ²_mín(brazo) si el mejor ajuste de Q = 0 fuese la verdad. Cada réplica i
    usa el generador default_rng([seed, i]): el resultado no depende del número de procesos. Como el vector está
    blanqueado, una réplica es el vector teórico del nulo más ruido normal estándar."""
    w_null = whitened_theory(null_model.background(null_fit.p), design)
    args = (models, null_model, design, w_null, null_fit.p, seed)
    idx = range(first, first + n)
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers, initializer=_boot_init, initargs=args) as pool:
            rows = pool.map(_boot_one, idx, chunksize=max(1, n // (8 * workers)))
    else:
        _boot_init(*args)
        rows = [_boot_one(i) for i in idx]
    rows.sort(key=lambda r: r[0])
    return {"T": {name: np.array([r[1][name] for r in rows]) for name in models}, "ok": np.array([r[2] for r in rows]),
            "n": n, "seed": seed, "first": first}


def p_value(T_obs: float, T_null: np.ndarray, tol: float = 1e-6) -> float:
    """p = (1 + #{T* ≥ T_obs − tol})/(B + 1): nunca es cero y no depende de ninguna distribución asintótica. La tolerancia
    cubre el redondeo del ajuste (dos χ² iguales difieren en ~1e-12) y solo puede subir p: es conservadora."""
    return float((1 + int(np.sum(np.asarray(T_null) >= T_obs - tol))) / (len(T_null) + 1))


def holm(pvalues: dict, alpha: float = 0.05) -> dict:
    """Corrección de Holm sobre una familia: se ordenan los p de menor a mayor y se rechaza mientras p_(i) ≤ α/(m − i + 1);
    al primer fallo se detiene. Devuelve, por nombre, el umbral que le tocó y si se rechaza."""
    order = sorted(pvalues, key=lambda k: (pvalues[k], k))
    m, alive, out = len(order), True, {}
    for i, name in enumerate(order):
        thr = alpha / (m - i)
        alive = alive and pvalues[name] <= thr
        out[name] = {"p": float(pvalues[name]), "rank": i + 1, "threshold": thr, "reject": bool(alive)}
    return out


# ------------------------------------------------------------------ la regla de letras (decisión 2 del autor)
def growth_condition(passes: dict) -> bool | None:
    """La condición de crecimiento del cierre principal con sus dos variantes del déficit de ECV: se cumple si las dos la
    cumplen, se incumple si las dos la incumplen y queda sin decidir (None) si discrepan, porque entonces el resultado
    depende de una física del intercambio de momento que la ontología no especifica (decisión 3)."""
    vals = {bool(passes["ligado"]), bool(passes["reservorio"])}
    return vals.pop() if len(vals) == 1 else None


def assign_letter(calibration_ok: bool, p: float | None, significant: bool | None, conditions: dict, in_region: bool | None) -> dict:
    """A: mejora significativa, dentro de la región del 95 % y todas las condiciones físicas. B: mejora significativa y
    condiciones, fuera de la región. C: sin mejora significativa o con alguna condición física incumplida.
    INDETERMINADO: no se pudo completar una comprobación necesaria. conditions lleva True, False o None por condición."""
    if not calibration_ok or p is None or significant is None:
        return {"letter": "INDETERMINADO", "reason": "sin una calibración estadística válida"}
    if not significant:
        return {"letter": "C", "reason": "sin mejora estadísticamente significativa frente a Q = 0"}
    failed = [k for k, v in conditions.items() if v is False]
    if failed:
        return {"letter": "C", "reason": "condición física incumplida: " + ", ".join(failed)}
    open_ = [k for k, v in conditions.items() if v is None]
    if open_ or in_region is None:
        return {"letter": "INDETERMINADO", "reason": "comprobación necesaria sin completar: " + ", ".join(open_ or ["región del plano"])}
    return {"letter": "A" if in_region else "B",
            "reason": "mejora significativa y condiciones físicas; " + ("dentro" if in_region else "fuera") + " de la región del 95 %"}


__all__ = ["ArmModel", "BIG", "CHI2_95_2DOF", "COMMON", "CPLModel", "ConstantConversionModel", "Design", "Fit", "LETTER_ORDER",
           "Model", "NoConversionModel", "PLANCK_ANCHOR", "SN_SENSITIVITY", "ShapeModel", "assign_letter", "block_chi2",
           "bootstrap_null", "cmb_calibration", "compress_sn", "cpl_profile", "delta_bic", "fit_model", "gauss_newton_covariance",
           "growth_checks", "growth_condition", "holm", "make_design", "multistart_spread", "observed_target", "p_value",
           "project_to_cpl", "r_drag_mpc", "region_distance", "repo_design", "sn_alternative_design", "sn_alternative_parts",
           "sn_alternative_target", "sn_dataset_status", "synthetic_design", "synthetic_parts", "target_from_values",
           "theory_blocks", "whiten", "whitened_theory", "without_cmb"]
