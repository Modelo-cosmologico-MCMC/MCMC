"""E8-B de H-BRIDGE-001H (acta del autor del 18-dic, §5, «Régimen degenerado»): el operador de las perturbaciones con la
forma B, K_S = cos 2θ, en el cruce θ = π/4, donde K_S = 0; y el dominio ρ → 0. Investigación candidata con B como
hipótesis de trabajo (el autor la acepta así); no cambia el canon ni ningún estado.

EL OPERADOR. Con la rigidez B, la acción euclidiana de una perturbación u es ½∫[K(S)(∂_S u)² + c²|∇u|²]. Su ecuación de
Euler-Lagrange es la forma de divergencia ∂_S(K ∂_S u) + c²∇²u = 0. Cerca del cruce K ≈ κ·z, con z = S − S* medido
desde el cruce hacia el lado elíptico, y con κ absorbido en la escala. Un modo u = f(z)·e^{ik·x} cumple

    (z f')' = λ f,   λ = c²k²/κ ≥ 0:   z f'' + f' − λ f = 0.

El coeficiente que se anula multiplica la derivada en la dirección que lo hace anularse: es una ecuación de tipo Keldysh
(no de tipo Tricomi). Lo que se comprueba:

  - Regularidad. La única solución acotada en z = 0 es F(λz) = Σ_n (λz)^n/(n!)². Es entera en z: I_0(2√(λz)) del lado
    elíptico (z > 0) y J_0(2√(λ|z|)) del hiperbólico, con todas sus derivadas continuas en el cruce. La otra solución
    diverge como ln|z| a los dos lados (K_0 e Y_0).
  - Existencia y unicidad. La energía cerca del cruce, ∫K(f')²dz, es finita solo para la solución regular; la
    logarítmica la hace divergir como ln(1/ε). Exigir acción finita deja una sola solución por modo en cada lado (salvo
    la amplitud), con flujo K·f' → 0 a los dos lados. Corrección del 19-dic: no fija el empalme; A₋ y A₊ son
    independientes y la continuidad exige una condición adicional (core/degenerate_matching.py). Mutante: en la forma sin
    divergencia (z f'' = λ f), las dos soluciones tienen energía finita y ni siquiera la de cada lado queda determinada.
  - Estabilidad del límite. Continuada por el plano complejo alrededor de z = 0 (semicírculo superior o inferior), la
    solución regular llega al mismo valor J_0; la logarítmica difiere entre las dos orientaciones en iπ·F. El límite es
    estable solo para la regular.
  - Perturbaciones. Del lado hiperbólico, las características tienen pendiente dS/dx = ±√|K|/c → 0: se hacen tangentes
    a la línea del cruce, que es la geometría de Keldysh. La velocidad local, c/√|K|, diverge en el cruce y tiende a c
    cuando |K| → 1. La solución regular no forma singularidades en el cruce: está acotada y es entera.
  - Acoplamiento fuerte. Con un acoplo no derivativo de coeficiente fijo, g·uⁿ/n!, la normalización canónica
    û = √|K|·u da ĝ = g·|K|^{−n/2}, que diverge en el cruce. Es un argumento dimensional con esa hipótesis declarada, no
    una propiedad de la dinámica completa.
  - ρ → 0. K = ⟨γ_S⟩/ρ² no tiene límite en el origen: vale cos 2θ a lo largo de cada rayo. Además, el origen es fijo
    bajo la reflexión dual y K es impar bajo ella: toda extensión continua impar vale 0 en el origen, que queda degenerado
    en todas las direcciones. La regularización K_ε = ⟨γ_S⟩/(ρ² + ε²) es continua, impar, del signo de B y converge a B
    en ρ ≥ r_0 con un error ≤ ε²/(r_0² + ε²).

Estatuto: comprobación interna (E8) con la forma B como hipótesis de trabajo.
"""

from __future__ import annotations

import math

from scipy.integrate import solve_ivp
from scipy.special import i0, i1, j0, j1, k0, k1, y0, y1


def regular_mode(z: float, lam: float) -> tuple[float, float]:
    """F(λz) = Σ (λz)ⁿ/(n!)² y su derivada en z: I_0/I_1 del lado elíptico, J_0/J_1 del hiperbólico."""
    x = lam * z
    if x > 0.0:
        u = 2.0 * math.sqrt(x)
        return float(i0(u)), float(lam * i1(u) * 2.0 / u)
    if x < 0.0:
        u = 2.0 * math.sqrt(-x)
        return float(j0(u)), float(lam * j1(u) * 2.0 / u)
    return 1.0, float(lam)


def singular_mode(z: float, lam: float) -> tuple[float, float]:
    """La segunda solución de (z f')' = λ f: K_0 del lado elíptico, Y_0 del hiperbólico (diverge como ln|z|)."""
    x = lam * z
    if x > 0.0:
        u = 2.0 * math.sqrt(x)
        return float(k0(u)), float(-k1(u) * lam * 2.0 / u)
    if x < 0.0:
        u = 2.0 * math.sqrt(-x)
        return float(y0(u)), float(y1(u) * lam * 2.0 / u)
    raise ValueError("la solución singular no está definida en z = 0")


def series_derivatives(lam: float, n_max: int = 6) -> list[float]:
    """f⁽ⁿ⁾(0) de la solución regular: λⁿ/n!. Las mismas desde los dos lados (es entera)."""
    return [lam ** n / math.factorial(n) for n in range(n_max + 1)]


def residual(f, z: float, lam: float, form: str = "divergence", h: float = 1e-5) -> float:
    """Residuo de la ecuación del modo en z, por diferencias centrales de f (una función de z que devuelve f)."""
    fm, f0, fp = f(z - h), f(z), f(z + h)
    d1, d2 = (fp - fm) / (2.0 * h), (fp - 2.0 * f0 + fm) / (h * h)
    if form == "divergence":
        return z * d2 + d1 - lam * f0
    if form == "nondivergence":
        return z * d2 - lam * f0
    raise ValueError("form: 'divergence' | 'nondivergence'")


def near_line_energy(data: tuple[float, float], lam: float, form: str, z0: float = 0.1,
                     eps_list=(1e-4, 1e-8, 1e-12)) -> list[float]:
    """∫_ε^{z0} K·(f')² dz, con K = z, para la solución con (f, f') = data en z0, integrada hacia el cruce.

    En t = ln z: la forma de divergencia es f_tt = λ·e^t·f; la otra, f_tt = f_t + λ·e^t·f. En las dos, la energía es
    ∫ (f_t)² dt."""
    f0, fp0 = data

    def rhs(t, y):
        f, ft, _ = y
        ftt = lam * math.exp(t) * f + (ft if form == "nondivergence" else 0.0)
        return [ft, ftt, -ft * ft]                 # se integra hacia t menores: la energía acumulada crece
    t0 = math.log(z0)
    out = []
    for eps in eps_list:
        sol = solve_ivp(rhs, (t0, math.log(eps)), [f0, fp0 * z0, 0.0], method="DOP853", rtol=1e-11, atol=1e-13)
        out.append(float(sol.y[2, -1]))
    return out


def continue_around(data: tuple[complex, complex], lam: float, z0: float, orientation: int) -> tuple[complex, complex]:
    """Continúa la solución de z f'' + f' − λ f = 0 desde z0 > 0 hasta −z0 por el semicírculo |z| = z0, superior
    (orientation = +1) o inferior (−1). Devuelve (f, f') en −z0."""
    def rhs(phi, y):
        z = z0 * complex(math.cos(phi), math.sin(phi))
        dz = 1j * z
        f, fp = y[0] + 1j * y[1], y[2] + 1j * y[3]
        fpp = (lam * f - fp) / z
        a, b = fp * dz, fpp * dz
        return [a.real, a.imag, b.real, b.imag]
    f, fp = complex(data[0]), complex(data[1])
    sol = solve_ivp(rhs, (0.0, orientation * math.pi), [f.real, f.imag, fp.real, fp.imag], method="DOP853",
                    rtol=1e-12, atol=1e-14)
    y = sol.y[:, -1]
    return complex(y[0], y[1]), complex(y[2], y[3])


def characteristic_slope(K: float, c: float = 1.0) -> float:
    """Pendiente dS/dx de las características de K u_SS + c² u_xx = 0 en el lado hiperbólico (K < 0)."""
    if K >= 0.0:
        raise ValueError("solo hay características reales con K < 0")
    return math.sqrt(-K) / c


def canonical_coupling(g: float, K: float, n: int) -> float:
    """ĝ = g·|K|^{−n/2}: el acoplo canónico de g·uⁿ/n! con û = √|K|·u (hipótesis: coeficiente fijo, no derivativo)."""
    return g * abs(K) ** (-n / 2.0)


def stiffness(phi_M: float, phi_E: float, eps: float = 0.0) -> float:
    """K = ⟨γ_S⟩/(ρ² + ε²) = (φ_M² − φ_E²)/(ρ² + ε²). Con ε = 0 es B, que no está definida en el origen."""
    r2 = phi_M * phi_M + phi_E * phi_E
    if r2 + eps * eps == 0.0:
        raise ValueError("B no está definida en ρ = 0 (use ε > 0)")
    return (phi_M * phi_M - phi_E * phi_E) / (r2 + eps * eps)
