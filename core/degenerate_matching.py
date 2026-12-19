"""El empalme en el cruce degenerado: revisión de E8-B (acta del autor del 19-dic, §10, «Revisión matemática de #92»).

LA OBJECIÓN. La finitud de la acción elimina la solución logarítmica en el análisis del cero simple, pero ¿impone por sí
misma la continuidad de las amplitudes a los dos lados? Respuesta: no. #92 afirmaba que la acción finita fija el empalme
(«f continua y flujo K·f' → 0 a los dos lados»); la parte «f continua» no se sigue de la acción.

EL MARCO (el de core/degenerate_transition.py). Acción ½∫[K(∂_S u)² + c²|∇u|²]; un modo u = f(z)·e^{ik·x} cumple
(K f')' = λκ f. Cerca del cruce K = κz, y con κ absorbido en la escala: (z f')' = λ f, λ = c²k²/κ. La solución regular es
F(λz) = Σ(λz)ⁿ/(n!)² (I₀ del lado elíptico, J₀ del hiperbólico); la otra, G, diverge como ln|z| (K₀ e Y₀).

LO QUE SE DEDUCE SOLO DE LA ACCIÓN.
1. En cada lado, la acción finita excluye la solución logarítmica (#92): queda f = A_−·F en z < 0 y A_+·F en z > 0.
2. El flujo K f' → 0 en 0± para cualquier A_±. La solución logarítmica tiene flujo finito no nulo (−½ con K₀).
3. El cruce tiene capacidad nula para el peso |K| ∝ |z|. La escalera logarítmica f_ε (0 hasta ε², ln(z/ε²)/ln(1/ε)
   entre ε² y ε, 1 después) tiene ∫|z|(f_ε')² = 1/ln(1/ε) → 0, y converge en L² a la función escalón. El espacio de
   energía contiene funciones con salto en z = 0 y no tiene traza allí.
4. f = A_−F | A_+F con A_− ≠ A_+ es solución débil: ∫(K f' φ' + λ f φ) = 0 para toda φ de prueba, porque los términos de
   borde, −K f' φ en 0±, son nulos. Con la solución logarítmica a un lado no lo es: queda ±½φ(0).
Conclusión: las soluciones débiles de acción finita forman un espacio de dimensión dos por modo, (A_−, A_+).

LO QUE EXIGE UNA CONDICIÓN ADICIONAL.
5. Continuidad del campo en el cruce (por ejemplo, f en H¹ sin peso, donde la escalera tiene energía (1/ε² − 1/ε)/ln²(1/ε)
   → ∞): A_− = A_+.
6. Analiticidad en S a través del cruce: F es entera y A_− = A_+ (la continuación por el plano complejo de #92).
7. Regularizaciones que quitan el cero. El empalme depende de la elegida:
   - desplazamiento complejo, K = z + iε: la solución regular, F(λ(z + iε)), es analítica en el eje real y en el límite
     da A_− = A_+; la logarítmica gana ±iπ según el signo de ε;
   - K real que cambia de signo con |K| ≥ ε (K = ±ε en (0, ε) y (−ε, 0)), con f y K f' continuos en 0: en el límite,
     A_− = A_+ y sin parte logarítmica;
   - la misma con una interfaz muy aislante, f(0+) − f(0−) = (r/ε²)·(K f')(0): el flujo de la solución regular en la
     interfaz es −λ²ε²/6 + O(ε³), y en el límite A_− = A_+·(1 + rλ²/6). Es un salto finito que depende del modo
     (λ ∝ k²). Con una resistencia r/ε, el salto se anula en el límite.
   La continuidad es el límite de las regularizaciones sin término de interfaz singular, no una consecuencia de la acción.
8. Degeneración de orden superior. Con β = −1, K_{−1} = cos³ 2θ ∝ z³ y el cruce es un punto singular irregular de
   (z³ f')' = λ f:
   - del lado elíptico, la única solución de acción finita decae como z^{−3/4}·e^{−2√(λ/z)} y se anula en el cruce con
     todas sus derivadas;
   - del lado hiperbólico, las dos soluciones oscilan con amplitud |z|^{−3/4} y su acción diverge como |z|^{−1/2}.
   Con acción finita a los dos lados, el modo no atraviesa el cruce: A_− = 0.
9. Acoplamiento fuerte. Con un acoplo g·uⁿ/n! de coeficiente fijo, el acoplo canónico g·|K|^{−n/2} pasa de 1 en
   |K| < g^{2/n}, es decir, |z| < g^{2/n}/κ. Dentro de esa franja, el análisis lineal del empalme no vale.

Estatuto: comprobación interna (E8), sin datos, con la forma B como hipótesis de trabajo. Corrige la conclusión de E8-B
de #92; no cambia el canon ni ningún estado.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad, solve_ivp

from .degenerate_transition import regular_mode, singular_mode


# ------------------------------------------------------------------ 3. capacidad nula del cruce
def log_ramp(z: float, eps: float) -> float:
    """La escalera logarítmica f_ε: 0 hasta ε², ln(z/ε²)/ln(1/ε) entre ε² y ε, 1 desde ε."""
    if z <= eps * eps:
        return 0.0
    if z >= eps:
        return 1.0
    return math.log(z / (eps * eps)) / math.log(1.0 / eps)


def ramp_energy(eps: float, weight: str = "abs_z") -> dict:
    """∫ w(z)·(f_ε')² dz, exacta y por cuadratura. Con w = |z| vale 1/ln(1/ε) → 0; con w = 1 (H¹ sin peso),
    (1/ε² − 1/ε)/ln²(1/ε) → ∞."""
    L = math.log(1.0 / eps)
    w = {"abs_z": lambda z: abs(z), "one": lambda z: 1.0}[weight]
    # en t = ln z, (f_ε')² dz = e^{−t}/L² dt
    num = quad(lambda t: w(math.exp(t)) * math.exp(-t) / L ** 2, 2.0 * math.log(eps), math.log(eps), limit=200,
               epsrel=1e-12)[0]
    exact = 1.0 / L if weight == "abs_z" else (1.0 / eps ** 2 - 1.0 / eps) / L ** 2
    return {"eps": eps, "weight": weight, "exact": exact, "quadrature": num}


def ramp_l2_distance_to_step(eps: float) -> float:
    """‖f_ε − H‖ en L²(0, 1): ≤ √ε → 0."""
    return math.sqrt(quad(lambda z: (log_ramp(z, eps) - 1.0) ** 2, 0.0, eps, points=[eps * eps], limit=200)[0])


# ------------------------------------------------------------------ 2 y 4. flujo y forma débil
def flux(mode, z: float, lam: float) -> float:
    """K f' = z·f'(z) de un modo (regular_mode o singular_mode), con κ = 1."""
    return z * mode(z, lam)[1]


def weak_residual(A_minus: float, A_plus: float, lam: float, phi, dphi, a: float = 1.0, right: str = "regular") -> float:
    """∫_{−a}^{a} (K f' φ' + λ f φ) dz con K = z, f = A_−·F en z < 0 y A_+·F (o A_+·G si right = 'log') en z > 0. La
    función de prueba φ se anula en ±a. Es cero si f es solución débil."""
    def part(A, mode, lo, hi):
        def g(z):
            f, fp = mode(z, lam)
            return A * (z * fp * dphi(z) + lam * f * phi(z))
        return quad(g, lo, hi, limit=400, epsabs=1e-13, epsrel=1e-12)[0]
    return part(A_minus, regular_mode, -a, 0.0) + part(A_plus, regular_mode if right == "regular" else singular_mode, 0.0, a)


# ------------------------------------------------------------------ 7. regularizaciones
def _decompose(z: float, lam: float, f, q) -> tuple:
    """(a, b) con f = a·F + b·G y q = K f' = a·zF' + b·zG' en z (z ≠ 0)."""
    F, Fp = regular_mode(z, lam)
    G, Gp = singular_mode(z, lam)
    M = np.array([[F, G], [z * Fp, z * Gp]], dtype=complex)
    a, b = np.linalg.solve(M, np.array([f, q], dtype=complex))
    return complex(a), complex(b)


def transfer_complex_shift(eps: float, lam: float, a: float = 0.5, sign: int = 1, data: str = "regular") -> tuple:
    """Integra ((z + i·sign·ε) f')' = λ f por el eje real desde z = a hasta −a, con los datos exactos de la solución
    regular desplazada (o de la logarítmica, data = 'log') en z = a. Devuelve (a_−, b_−) en z = −a frente a F y G sin
    desplazar."""
    w = complex(a, sign * eps)
    if data == "regular":
        f0, fp0 = _complex_regular(w, lam)
    else:
        f0, fp0 = _complex_log(w, lam)

    def rhs(z, y):
        K = complex(z, sign * eps)
        return [y[1] / K, lam * y[0]]
    sol = solve_ivp(rhs, (a, -a), [complex(f0), complex(w * fp0)], method="DOP853", rtol=1e-11, atol=1e-13)
    f, q = sol.y[0, -1], sol.y[1, -1]
    return _decompose(-a, lam, f, q - 1j * sign * eps * (q / complex(-a, sign * eps)))


def _complex_regular(w: complex, lam: float, n_max: int = 60) -> tuple:
    x = lam * w
    f = sum(x ** n / math.factorial(n) ** 2 for n in range(n_max))
    fp = lam * sum(n * x ** (n - 1) / math.factorial(n) ** 2 for n in range(1, n_max))
    return f, fp


def _complex_log(w: complex, lam: float, n_max: int = 60) -> tuple:
    """Segunda solución de Frobenius, F(x)·ln x − 2·Σ H_n xⁿ/(n!)², x = λw, con la rama principal del logaritmo."""
    x = lam * w
    H = [0.0]
    for n in range(1, n_max):
        H.append(H[-1] + 1.0 / n)
    F, Fp = _complex_regular(w, lam, n_max)
    s = sum(H[n] * x ** n / math.factorial(n) ** 2 for n in range(1, n_max))
    sp = lam * sum(H[n] * n * x ** (n - 1) / math.factorial(n) ** 2 for n in range(1, n_max))
    lx = np.log(x)
    return F * lx - 2.0 * s, Fp * lx + F / w - 2.0 * sp


def transfer_sign_jump(eps: float, lam: float, a: float = 0.5, r: float = 0.0) -> tuple:
    """Integra (K f')' = λ f desde z = a hasta −a con K = z para |z| ≥ ε y K = ±ε en (0, ε) y (−ε, 0): K real, con salto de
    signo en 0 y |K| ≥ ε. En z = 0, K f' es continuo y f(0+) − f(0−) = (r/ε²)·(K f')(0); con r = 0, f es continua. Parte
    de la solución regular en z = a y devuelve (a_−, b_−) en z = −a."""
    def K(z):
        return z if abs(z) >= eps else math.copysign(eps, z)

    def rhs(z, y):
        return [y[1] / K(z), lam * y[0]]
    f0, fp0 = regular_mode(a, lam)
    opts = {"method": "DOP853", "rtol": 1e-12, "atol": 1e-14}
    s1 = solve_ivp(rhs, (a, eps), [f0, a * fp0], **opts)
    s2 = solve_ivp(lambda z, y: [y[1] / eps, lam * y[0]], (eps, 0.0), s1.y[:, -1], **opts)
    f_plus, q0 = s2.y[0, -1], s2.y[1, -1]
    f_minus = f_plus - (r / eps ** 2) * q0
    s3 = solve_ivp(lambda z, y: [-y[1] / eps, lam * y[0]], (0.0, -eps), [f_minus, q0], **opts)
    s4 = solve_ivp(rhs, (-eps, -a), s3.y[:, -1], **opts)
    a_m, b_m = _decompose(-a, lam, s4.y[0, -1], s4.y[1, -1])
    return a_m.real, b_m.real


# ------------------------------------------------------------------ 8. cero de orden tres (β = −1)
def cubic_wkb(z: float, lam: float, branch: str) -> tuple:
    """Del lado elíptico de (z³ f')' = λ f: f ≈ z^{−3/4}·e^{∓2√(λ/z)} ('decay' o 'grow') y su derivada."""
    s = -1.0 if branch == "decay" else 1.0
    e = math.exp(s * 2.0 * math.sqrt(lam / z))
    f = z ** -0.75 * e
    fp = f * (-0.75 / z - s * math.sqrt(lam) * z ** -1.5)
    return f, fp


def cubic_residual(z: float, lam: float, branch: str, h: float = 1e-7) -> float:
    """Residuo relativo de (z³ f')' − λ f para la aproximación WKB, por diferencias centrales del flujo z³f'."""
    def q(t):
        return t ** 3 * cubic_wkb(t, lam, branch)[1]
    f = cubic_wkb(z, lam, branch)[0]
    return abs((q(z + h * z) - q(z - h * z)) / (2.0 * h * z) - lam * f) / abs(lam * f)


def cubic_elliptic_action(lam: float, branch: str, delta: float, z0: float = 0.2) -> float:
    """∫_δ^{z0} z³ (f')² dz para la aproximación WKB del lado elíptico."""
    return quad(lambda z: z ** 3 * cubic_wkb(z, lam, branch)[1] ** 2, delta, z0, limit=400)[0]


def cubic_hyperbolic_action(lam: float, deltas=(1e-2, 1e-3, 1e-4), z0: float = 0.5, data=(1.0, 0.0)) -> list:
    """Del lado hiperbólico de (K f')' = λ f con K = z³ < 0: integra desde z = −z0, con (f, K f') = data, hacia −δ y
    devuelve ∫_{−z0}^{−δ} |K| (f')² dz para cada δ."""
    def rhs(z, y):
        f, q, _ = y
        return [q / z ** 3, lam * f, (q * q) / abs(z) ** 3]          # |K|(f')² = q²/|z|³
    out = []
    for d in deltas:
        sol = solve_ivp(rhs, (-z0, -d), [data[0], data[1], 0.0], method="DOP853", rtol=1e-10, atol=1e-12)
        out.append(float(sol.y[2, -1]))
    return out


def simple_hyperbolic_action(lam: float, deltas=(1e-2, 1e-3, 1e-4), z0: float = 0.5) -> list:
    """Control: con el cero simple (K = z), la solución regular J₀ tiene acción finita del lado hiperbólico."""
    return [quad(lambda z: abs(z) * regular_mode(z, lam)[1] ** 2, -z0, -d, limit=200)[0] for d in deltas]


# ------------------------------------------------------------------ 9. acoplamiento fuerte
def strong_coupling_half_width(g: float, n: int, kappa: float = 1.0) -> float:
    """Semianchura en z de la franja con g·|K|^{−n/2} > 1, para K = κz: |z| < g^{2/n}/κ."""
    return g ** (2.0 / n) / kappa
