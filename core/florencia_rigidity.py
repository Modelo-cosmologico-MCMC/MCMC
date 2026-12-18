"""E8-A de H-BRIDGE-001H (acta del autor del 18-dic, §5, «Origen de la rigidez»): ¿de dónde puede salir la forma B de la
rigidez en S de las perturbaciones, K_S = ⟨γ_S⟩/ρ² = cos 2θ, y es la única compatible con las simetrías?

El autor acepta B como hipótesis de trabajo; su incorporación al canon queda pendiente de derivación. Esto es
investigación candidata: no cambia el canon ni ningún estado.

Se revisa cada fuente que pide el acta con lo que el repositorio define hoy:

  - Simetrías del Plano Dual: Z2 × Z2 (φ_M → −φ_M, φ_E → −φ_E) y la reflexión dual R(φ_M, φ_E) = (φ_E, φ_M) (Def. 2.2),
    bajo la que B es impar (el lado de Ep tiene la rigidez del signo contrario). Se clasifican las rigideces
    K = Q(Φ)/ρ^g con Q un polinomio homogéneo de grado g (`admissible_space`, `circle_function_dim`):
      · con g ≤ 4 el espacio admisible es una recta: la de B (con g = 4, Q = φ_M⁴ − φ_E⁴ = ρ²⟨γ_S⟩);
      · con g ≥ 6 hay más: K_β = cos 2θ·(1 + β·sin² 2θ). Un solo cambio de tipo en el cuadrante físico exige β ≥ −1, y
        la pendiente en el cruce, −2(1 + β), distingue los miembros. La unicidad de B vale solo con grado ≤ 4.
  - Reflexión dual: si K es impar bajo R, K(π/4) = 0. Fija el lugar del cruce, no la forma.
  - Término cinético: el único del repositorio (el Basal cuántico, −½(ħ²/K)∇², en core/dual_reflection.py) es isótropo.
    Su rigidez no depende de θ, así que B no sale de él sin un término nuevo.
  - Potencial Basal (ec. 3.1): su hessiano no depende de θ (la parte radial es O(2)-simétrica y la inclinación −ηχ es
    lineal). La única estructura angular es la proyección radial de la inclinación, n·∇χ = (cos θ − sin θ)/√2: cambia de
    signo en el mismo θ = π/4 y es impar bajo R, pero no es par bajo φ_E → −φ_E. Es la única forma de grado 1 impar
    bajo R, y normalizada en θ = 0 tiene pendiente −√2 en el cruce (B, −2).
  - Flujo del Camino: la velocidad angular que da la inclinación, −η(cos θ + sin θ)/(√2ρ), no se anula en el cuadrante.
  - Acción del Campo de Adrián y eliminación de grados auxiliares: el repositorio no define un término en S del Campo de
    Adrián. Un multiplicador que impusiera λρ² = ⟨γ_S⟩ reproduciría B, pero sería una construcción, no una derivación
    (la ligadura es el contenido).

Estatuto: comprobación interna (E8) de un análisis de simetrías; no es una derivación de B.
"""

from __future__ import annotations

import math

import numpy as np

from .basal import V0, scaled_params

SYMMETRIES = ("Z2_M", "Z2_E", "R_odd")


def monomials(degree: int) -> list[tuple[int, int]]:
    """Los monomios φ_M^i·φ_E^j de grado i + j = degree, en orden de i creciente."""
    return [(i, degree - i) for i in range(degree + 1)]


def constraint_matrix(degree: int, symmetries=SYMMETRIES) -> np.ndarray:
    """Restricciones lineales sobre los coeficientes c_ij de Q = Σ c_ij·φ_M^i·φ_E^j:
    Z2_M ⟹ c_ij = 0 con i impar; Z2_E ⟹ c_ij = 0 con j impar; R impar ⟹ c_ij + c_ji = 0."""
    mons = monomials(degree)
    idx = {m: k for k, m in enumerate(mons)}
    rows = []
    for s in symmetries:
        if s not in SYMMETRIES:
            raise ValueError(f"simetría desconocida: {s!r}")
        for k, (i, j) in enumerate(mons):
            r = np.zeros(len(mons))
            if (s == "Z2_M" and i % 2) or (s == "Z2_E" and j % 2):
                r[k] = 1.0
            elif s == "R_odd":
                r[k] += 1.0
                r[idx[(j, i)]] += 1.0
            if r.any():
                rows.append(r)
    return np.array(rows) if rows else np.zeros((0, len(mons)))


def admissible_space(degree: int, symmetries=SYMMETRIES) -> np.ndarray:
    """Base (columnas) de los coeficientes de Q de grado `degree` que cumplen las simetrías: el núcleo de las
    restricciones."""
    A = constraint_matrix(degree, symmetries)
    n = degree + 1
    if A.shape[0] == 0:
        return np.eye(n)
    _, s, vt = np.linalg.svd(A)
    rank = int((s > 1e-12).sum())
    return vt[rank:].T


def on_circle(coeffs, degree: int, theta) -> np.ndarray:
    """K(θ) = Q(cos θ, sin θ): la rigidez normalizada por ρ^degree, en la circunferencia unidad."""
    th = np.asarray(theta, dtype=float)
    return sum(c * np.cos(th) ** i * np.sin(th) ** j for c, (i, j) in zip(coeffs, monomials(degree)))


def circle_function_dim(max_degree: int, symmetries=SYMMETRIES, parity: str = "even") -> int:
    """Dimensión del espacio de funciones de θ que dan todos los grados admisibles hasta max_degree (los grados se anidan:
    ρ²·Q tiene en la circunferencia la misma función que Q)."""
    th = np.linspace(0.0, 2.0 * math.pi, 721)[:-1]
    degrees = [g for g in range(1, max_degree + 1) if parity == "all" or g % 2 == 0]
    cols = []
    for g in degrees:
        base = admissible_space(g, symmetries)
        cols += [on_circle(base[:, k], g, th) for k in range(base.shape[1])]
    if not cols:
        return 0
    M = np.array(cols).T
    s = np.linalg.svd(M, compute_uv=False)
    return int((s > 1e-9 * s[0]).sum()) if s.size and s[0] > 0 else 0


def form_B(theta) -> np.ndarray:
    return np.cos(2.0 * np.asarray(theta, dtype=float))


def family_beta(theta, beta: float) -> np.ndarray:
    """K_β = cos 2θ·(1 + β·sin² 2θ): la familia admisible de grado 6, normalizada con K(0) = 1."""
    th = np.asarray(theta, dtype=float)
    return np.cos(2.0 * th) * (1.0 + beta * np.sin(2.0 * th) ** 2)


def sign_changes(values) -> int:
    v = np.asarray(values, dtype=float)
    s = np.sign(v[np.abs(v) > 1e-13])
    return int((s[1:] != s[:-1]).sum())


def crossing_slope(fun, h: float = 1e-6) -> float:
    """dK/dθ en θ = π/4 (diferencia central)."""
    t = math.pi / 4.0
    return float((fun(t + h) - fun(t - h)) / (2.0 * h))


def tilt_radial_projection(theta) -> np.ndarray:
    """n·∇χ con χ = (φ_M − φ_E)/√2 y n = (cos θ, sin θ): (cos θ − sin θ)/√2."""
    th = np.asarray(theta, dtype=float)
    return (np.cos(th) - np.sin(th)) / math.sqrt(2.0)


def basal_hessian(phi_M: float, phi_E: float, delta0: float, h: float = 1e-5, extra=None) -> np.ndarray:
    """Hessiano del Potencial Basal V0(ρ, χ) en (φ_M, φ_E), por diferencias centrales. `extra(φ_M, φ_E)` suma un término
    (solo para el mutante de los tests)."""
    def V(x, y):
        v = float(V0(math.hypot(x, y), (x - y) / math.sqrt(2.0), delta0))
        return v + (extra(x, y) if extra else 0.0)
    H = np.zeros((2, 2))
    p = [phi_M, phi_E]
    for a in range(2):
        for b in range(2):
            def at(da, db):
                q = list(p)
                q[a] += da
                q[b] += db
                return V(*q)
            H[a, b] = (at(h, h) - at(h, -h) - at(-h, h) + at(-h, -h)) / (4.0 * h * h)
    return 0.5 * (H + H.T)


def camino_angular_velocity(theta, rho: float, delta0: float) -> np.ndarray:
    """dθ/dσ = −(1/ρ²)·∂V/∂θ en el flujo de gradiente (G = 1): solo la inclinación depende de θ."""
    eta = scaled_params(delta0)["eta"]
    th = np.asarray(theta, dtype=float)
    return -eta * (np.cos(th) + np.sin(th)) / (math.sqrt(2.0) * rho)
