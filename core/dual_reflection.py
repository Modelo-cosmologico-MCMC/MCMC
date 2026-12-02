"""La reflexión dual Mp ↔ Ep y lo que impone sobre el signo: lema de no-cruce estático, lema de no estacionariedad dual
y los dos teoremas de orientación (PR-1 del Plan de pruebas del 29-nov-2026, con los añadidos del 30-nov y del 2-dic).
Comprobación interna (E8), sin letra: son tests de teorema.

LA REFLEXIÓN (Def. 2.2). R(φ_M, φ_E) = (φ_E, φ_M). En el Plano Dual, θ = atan2(φ_E, φ_M): θ < 45° es el lado de Mp,
θ > 45° el de Ep, y χ = (φ_M − φ_E)/√2 cambia de signo con R. Todo potencial se separa en V = V_par + V_impar con
V_par(Rp) = V_par(p) y V_impar(Rp) = −V_impar(p).

LEMA DE NO-CRUCE ESTÁTICO (29-nov). Si V_impar ≥ 0 en todo el lado de Ep, entonces V(Rp) ≤ V(p) para cada punto p de
ese lado: V(p) − V(Rp) = 2·V_impar(p) ≥ 0. Así el mínimo global puede tomarse en θ ≤ 45°, y el estado de Gibbs tiene
P(Mp) ≥ 1/2 (cada punto del lado de Ep pesa menos que su imagen). La inclinación del canon, −η·χ con η > 0, el término
½μ²χ² (par), los términos angulares pares, el acoplo mixto −g·φ_M²·φ_E (su parte impar, −g·xy(x − y)/2, es ≥ 0 del lado
de Ep) y el acoplo −g·δ²·φ_M·φ_E (par: es −(g/2)δ²ρ² + gδ²χ²) cumplen la hipótesis. La circulación J∇C con C = V no
cambia los puntos fijos ((−1 + κJ) es invertible) y V sigue bajando a ritmo −|∇V|².

LEMA DE NO ESTACIONARIEDAD DUAL (30-nov). Si R|s⟩ = |s⟩ y H = H₊ + H₋ con [H₊, R] = 0 y {H₋, R} = 0, entonces
ΔE² = Var_s(H₊) + ‖H₋|s⟩‖² y ‖H₋|s⟩‖ = ‖[H, R]|s⟩‖/2: H₊|s⟩ es simétrico y H₋|s⟩ antisimétrico, así que son ortogonales.

TEOREMA DE ORIENTACIÓN EN EQUILIBRIO (2-dic). Con H(α) = H₊ − α·X, H₊ par y X impar, ⟨X⟩_Θ ≥ 0 para todo α ≥ 0 y Θ > 0:
la energía libre F(α) = −Θ·ln Tr e^{−H(α)/Θ} es cóncava y par, y F'(α) = −⟨X⟩_Θ.

TEOREMA DESDE EL FUNDAMENTAL (2-dic). Desde el fundamental |0⟩ de H₊, a primer orden en α,
⟨χ⟩(σ) = 2α·Σ_n |⟨n|χ|0⟩|²·(1 − cos ω_n σ)/ω_n ≥ 0 en todo σ. Desde un estado excitado o un paquete no estacionario el
signo no está garantizado.

EL BASAL CUÁNTICO EN C4 (30-nov). −½(ħ²/K)∇² + ρ⁶/6 en el cuadrante físico, con paredes reflectantes (Neumann) en
φ_M = 0 y φ_E = 0, y la imperfección del canon: neutra ½δ0²ρ² − ¾δ0ρ⁴ (par) y orientada −δ0³χ (impar). La malla es
de celdas centradas; la pared lejana, en L = 3, donde ρ⁶/6 ≈ 121 aísla el estado.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh

DIAGONAL_DEG = 45.0


# ------------------------------------------------------------------ la reflexión y la paridad
def reflect(phi_M, phi_E):
    """R(φ_M, φ_E) = (φ_E, φ_M) (Def. 2.2)."""
    return phi_E, phi_M


def split_even_odd(V):
    """(V_par, V_impar) de un potencial V(φ_M, φ_E): V_par = (V + V∘R)/2, V_impar = (V − V∘R)/2."""
    def even(x, y):
        return 0.5 * (V(x, y) + V(y, x))

    def odd(x, y):
        return 0.5 * (V(x, y) - V(y, x))
    return even, odd


def e_side_points(n: int, rho_max: float, rng) -> tuple:
    """n puntos al azar del lado de Ep (45° < θ ≤ 90°) con 0 < ρ ≤ ρ_max."""
    rho = rho_max * np.sqrt(rng.uniform(1e-6, 1.0, n))
    theta = np.radians(rng.uniform(45.0 + 1e-6, 90.0, n))
    return rho * np.cos(theta), rho * np.sin(theta)


def odd_sign_on_E_side(V, x, y) -> float:
    """El mínimo de V_impar en los puntos (x, y) del lado de Ep: la hipótesis del lema pide que sea ≥ 0."""
    _, odd = split_even_odd(V)
    return float(np.min(odd(np.asarray(x, float), np.asarray(y, float))))


def lemma_violation(V, x, y) -> float:
    """max[V(Rp) − V(p)] sobre los puntos p del lado de Ep: el lema dice que es ≤ 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.max(V(y, x) - V(x, y)))


def global_min_angle(V, rho_max: float, n_rho: int = 80, n_theta: int = 181, starts: int = 2, polish: bool = True) -> dict:
    """El mínimo global de V en el cuadrante físico (0 ≤ ρ ≤ ρ_max, 0 ≤ θ ≤ 90°): rejilla polar y refinado acotado en
    (ρ/ρ_max, θ) desde los mejores puntos de la rejilla, con V normalizado por la escala de la rejilla, y un pulido final
    con Nelder–Mead (junto a la diagonal el paisaje es muy plano en θ: sin normalizar y pulir, el refinado se detiene
    antes). Devuelve θ en grados, el punto y V."""
    rho = np.linspace(rho_max / n_rho, rho_max, n_rho)
    theta = np.linspace(0.0, 0.5 * math.pi, n_theta)
    R, T = np.meshgrid(rho, theta, indexing="ij")
    vals = V(R * np.cos(T), R * np.sin(T))
    scale = max(float(np.max(np.abs(vals))), 1e-300)

    def f(q):
        r = q[0] * rho_max
        return float(V(r * math.cos(q[1]), r * math.sin(q[1]))) / scale
    best = None
    for k in np.argsort(vals, axis=None)[:starts]:
        i, j = np.unravel_index(k, vals.shape)
        res = minimize(f, [R[i, j] / rho_max, T[i, j]], method="L-BFGS-B", bounds=[(0.0, 1.0), (0.0, 0.5 * math.pi)],
                       options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000})
        if polish:
            res = minimize(f, res.x, method="Nelder-Mead", options={"xatol": 1e-11, "fatol": 1e-15, "maxiter": 6000})
        q = np.clip(res.x, [0.0, 0.0], [1.0, 0.5 * math.pi])
        cand = (f(q), float(q[0]) * rho_max, float(q[1]))
        if best is None or cand[0] < best[0]:
            best = cand
    v, r, t = best
    return {"theta_deg": math.degrees(t), "phi": (r * math.cos(t), r * math.sin(t)), "V": v * scale}


def gibbs_mp_probability(V, Theta: float, rho_max: float, n: int = 241) -> float:
    """P(Mp) del estado de Gibbs e^{−V/Θ} en el cuadrado [0, ρ_max]², con una rejilla simétrica bajo R (los puntos de la
    diagonal cuentan la mitad a cada lado): el lema da P(Mp) ≥ 1/2 punto a punto, sin error de discretización en el signo."""
    g = np.linspace(0.0, rho_max, n)
    X, Y = np.meshgrid(g, g, indexing="ij")
    v = V(X, Y)
    w = np.exp(-(v - np.min(v)) / Theta)
    m = np.where(X > Y, 1.0, np.where(X == Y, 0.5, 0.0))
    return float(np.sum(w * m) / np.sum(w))


def monomial_peak_angle(a: float, b: float) -> float:
    """El ángulo, en grados, en que x^a·y^b es máximo sobre un círculo del cuadrante: tan²θ = b/a."""
    if a <= 0 or b <= 0:
        raise ValueError("a y b deben ser positivos")
    return math.degrees(math.atan(math.sqrt(b / a)))


def mixed_coupling_split(g: float, delta0: float, phi_M, phi_E) -> tuple:
    """−g·δ0²·φ_M·φ_E = −(g/2)·δ0²·ρ² + g·δ0²·χ²: el acoplo mixto de H-ORIG-INT-002 es par, una masa radial negativa
    más una masa del modo de desequilibrio. Devuelve (término, forma separada)."""
    x, y = np.asarray(phi_M, float), np.asarray(phi_E, float)
    chi = (x - y) / math.sqrt(2.0)
    return -g * delta0 ** 2 * x * y, -0.5 * g * delta0 ** 2 * (x * x + y * y) + g * delta0 ** 2 * chi * chi


# ------------------------------------------------------------------ cuántico: no estacionariedad y orientación
def _apply_R(R, v):
    R = np.asarray(R)
    return v[R] if R.ndim == 1 else R @ v


def nonstationarity_split(H, R, s) -> dict:
    """ΔE² = Var_s(H₊) + ‖H₋|s⟩‖² con H₊ = (H + RHR)/2 y H₋ = (H − RHR)/2, y ‖H₋|s⟩‖ = ‖[H, R]|s⟩‖/2. R es una
    involución (matriz o permutación por índices). Si |s⟩ no es simétrico la identidad no vale: se informa del defecto,
    no se corrige."""
    s = np.asarray(s, dtype=complex if np.iscomplexobj(s) else float)
    s = s / np.linalg.norm(s)
    Hs = H @ s
    RHRs = _apply_R(R, H @ _apply_R(R, s))
    Hp_s, Hm_s = 0.5 * (Hs + RHRs), 0.5 * (Hs - RHRs)
    E = np.vdot(s, Hs).real
    dE2 = float(np.vdot(Hs, Hs).real - E * E)
    Ep = np.vdot(s, Hp_s).real
    var_plus = float(np.vdot(Hp_s, Hp_s).real - Ep * Ep)
    minus_sq = float(np.vdot(Hm_s, Hm_s).real)
    comm_half = 0.5 * float(np.linalg.norm(Hs - _apply_R(R, Hs)))         # [H, R]|s⟩ = H|s⟩ − RH|s⟩ si R|s⟩ = |s⟩
    return {"dE2": dE2, "var_plus": var_plus, "minus_norm_sq": minus_sq, "commutator_half": comm_half,
            "identity_error": abs(dE2 - var_plus - minus_sq), "symmetry_defect": float(np.linalg.norm(_apply_R(R, s) - s))}


def gibbs_orientation(H_plus, X, alpha: float, Theta: float) -> float:
    """⟨X⟩_Θ en el estado de Gibbs de H = H₊ − α·X (matrices densas hermíticas)."""
    w, v = np.linalg.eigh(np.asarray(H_plus) - alpha * np.asarray(X))
    p = np.exp(-(w - w[0]) / Theta)
    p /= p.sum()
    xd = np.einsum("ik,ij,jk->k", v.conj(), np.asarray(X), v).real
    return float(np.dot(p, xd))


def linear_response_from_ground(H_plus, chi, sigma, alpha: float = 1.0, state: int = 0) -> np.ndarray:
    """⟨χ⟩(σ) a primer orden en α desde el autoestado `state` de H₊ (0 = fundamental):
    2α·Σ_n |⟨n|χ|m⟩|²·(1 − cos ω_nm σ)/ω_nm, con ω_nm = E_n − E_m. Desde el fundamental todos los ω son ≥ 0."""
    w, v = np.linalg.eigh(np.asarray(H_plus))
    c = v.conj().T @ np.asarray(chi) @ v[:, state]
    om = w - w[state]
    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
    keep = np.abs(om) > 1e-12 * max(1.0, float(np.max(np.abs(w))))
    terms = (np.abs(c[keep]) ** 2 / om[keep])[None, :] * (1.0 - np.cos(np.outer(sigma, om[keep])))
    return 2.0 * alpha * terms.sum(axis=1)


def evolved_expectation(H, X, psi0, sigma) -> np.ndarray:
    """⟨X⟩(σ) = ⟨ψ0|e^{iHσ} X e^{−iHσ}|ψ0⟩, exacto por diagonalización (matrices densas)."""
    w, v = np.linalg.eigh(np.asarray(H))
    a = v.conj().T @ np.asarray(psi0, dtype=complex)
    Xe = v.conj().T @ np.asarray(X) @ v
    out = []
    for s_ in np.atleast_1d(sigma):
        b = np.exp(-1j * w * s_) * a
        out.append(float(np.vdot(b, Xe @ b).real))
    return np.array(out)


# ------------------------------------------------------------------ el Basal cuántico en C4
def c4_quantum_basal(n: int, L: float = 3.0, hbar2_over_K: float = 1.0) -> dict:
    """La malla de celdas centradas del cuadrante [0, L]² con paredes reflectantes (Neumann) en φ_M = 0 y φ_E = 0.
    Devuelve el Basal perfecto −½(ħ²/K)∇² + ρ⁶/6 (disperso), las coordenadas, χ, ρ² y la reflexión R como permutación."""
    h = L / n
    x = h * (np.arange(n) + 0.5)
    main = np.full(n, 2.0)
    main[0] = 1.0                                                   # Neumann en la pared del eje
    D2 = sp.diags([np.full(n - 1, -1.0), main, np.full(n - 1, -1.0)], [-1, 0, 1]) / h ** 2
    eye = sp.identity(n)
    kin = 0.5 * hbar2_over_K * (sp.kron(D2, eye) + sp.kron(eye, D2))
    X, Y = np.meshgrid(x, x, indexing="ij")
    X, Y = X.ravel(), Y.ravel()
    rho2 = X * X + Y * Y
    idx = np.arange(n * n).reshape(n, n)
    return {"n": n, "L": L, "h": h, "X": X, "Y": Y, "rho2": rho2, "chi": (X - Y) / math.sqrt(2.0),
            "H_perfect": (kin + sp.diags(rho2 ** 3 / 6.0)).tocsc(), "R": idx.T.ravel(), "hbar2_over_K": hbar2_over_K}


def c4_imperfection(mesh: dict, delta0: float, m_bar: float = 1.0, b_bar: float = 3.0, e_bar: float = 1.0) -> dict:
    """La imperfección del canon sobre la malla: neutra ½m̄²δ0²ρ² − ¼b̄δ0ρ⁴ (par) y orientada −ēδ0³χ (impar)."""
    r2 = mesh["rho2"]
    return {"neutral": 0.5 * m_bar ** 2 * delta0 ** 2 * r2 - 0.25 * b_bar * delta0 * r2 ** 2,
            "oriented": -e_bar * delta0 ** 3 * mesh["chi"]}


def c4_ground_state(mesh: dict) -> tuple:
    """El fundamental del Basal perfecto en la malla (el estado sin forma, simétrico bajo R)."""
    w, v = eigsh(mesh["H_perfect"], k=1, sigma=0, which="LM")
    s = v[:, 0] / np.linalg.norm(v[:, 0])
    return float(w[0]), s * np.sign(s[np.argmax(np.abs(s))])


def c4_nonstationarity(mesh: dict, s, delta0: float) -> dict:
    """Las dos contribuciones del lema en el Basal cuántico: ΔE neutra = √Var_s(V_neutra) (s es propio del Basal perfecto)
    y ‖H₋|s⟩‖ = ēδ0³·√⟨χ²⟩."""
    imp = c4_imperfection(mesh, delta0)
    p = s * s
    vn = imp["neutral"]
    var_n = float(np.dot(p, vn * vn) - np.dot(p, vn) ** 2)
    chi2 = float(np.dot(p, mesh["chi"] ** 2))
    return {"dE_neutral": math.sqrt(var_n), "oriented_norm": float(np.linalg.norm(imp["oriented"] * s)), "chi2": chi2}


__all__ = ["DIAGONAL_DEG", "c4_ground_state", "c4_imperfection", "c4_nonstationarity", "c4_quantum_basal", "e_side_points",
           "evolved_expectation", "gibbs_mp_probability", "gibbs_orientation", "global_min_angle", "lemma_violation",
           "linear_response_from_ground", "mixed_coupling_split", "monomial_peak_angle", "nonstationarity_split",
           "odd_sign_on_E_side", "reflect", "split_even_odd"]
