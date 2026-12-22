"""E8-C, el empalme: ¿lo selecciona una regularización microscópica? (acta de continuación del autor del 19-dic, §3).

LO QUE PIDE EL ACTA (literal). «Continúa E8-C e investiga si una regularización microscópica permite seleccionar una
condición de empalme sin imponerla arbitrariamente.»

EL PUNTO DE PARTIDA (#97, core/degenerate_matching.py). Cerca del cruce, un modo cumple (K f')' = λ f con K = z (el lado
elíptico es z > 0 y el hiperbólico, z < 0). La acción finita deja en cada lado un solo modo, el regular F, pero no liga
sus amplitudes: f = A_−·F en z < 0 y A_+·F en z > 0 es solución débil para todo (A_−, A_+), porque el cruce tiene
capacidad nula. La continuidad, A_− = A_+, es una condición adicional, y el acta la acepta como hipótesis auxiliar de
transmisión de memoria intrínseca, pendiente de derivación.

LA PREGUNTA, EN FORMA OPERATIVA. Una regularización microscópica cambia el cruce degenerado por un problema con una
escala pequeña (h, ε, ℓ). Se pregunta si, al quitarla, fija A_− en función de A_+, si el resultado depende del detalle y
qué hace falta para obtener un salto. Ninguna de estas regularizaciones se deriva del MCMC: son modelos auxiliares.

EL CERO SIMPLE (β ≠ −1).
R0. CRITERIO DE LA RESISTENCIA (`resistance_bound`, `floor_transfer`). Sea K_ε = z fuera de |z| < ε, y K_ε ≠ 0 dentro,
    con f y q = K_ε f' continuos. Con R_ε = ∫_{|z|<ε} dz/|K_ε|, de f' = q/K_ε y q' = λf sale, si 4λεR_ε < 1,
        |f(−ε) − f(ε)| ≤ R_ε·(|q(ε)| + 2λε·M),   M = sup|f| ≤ 2·(|f(ε)| + R_ε|q(ε)|),
    y el flujo de la solución regular es q(ε) = O(ε). Si ε·R_ε → 0, A_− = A_+ y no hay término logarítmico. Es una
    condición suficiente. Con K_ε = ±ε^m es también el umbral: ε·R_ε = 2ε^{2−m}, y con m = 2 queda un salto finito que
    depende del modo.
R1. RED EN S, CON PASO h Y DESFASE φ (`lattice_transfer`). Nodos z_j = (j + φ)·h y enlaces en z_{j+1/2}; forma de flujo,
    K_{j+1/2}(f_{j+1} − f_j) − K_{j−1/2}(f_j − f_{j−1}) = h²λ f_j. Desde la solución regular del lado elíptico, la red da
    un único valor del lado hiperbólico:
    - con δ fijo (la distancia del enlace más cercano al cruce, en unidades de h), A_− → A_+ y el término logarítmico se
      anula, los dos como h². El salto que queda es el flujo residual de ese enlace, O(h²), por su resistencia, 1/|δ|;
    - un salto finito pide δ ~ h², es decir, colocar el cruce a una distancia ~h³ de un enlace;
    - con un enlace en el cruce (δ = 0), su conductancia es nula, los dos lados se desacoplan y A_− vuelve a ser libre
      (`decoupled_lattice`).
R2. TÉRMINO DE INTERFAZ (`interface_family`). f(0+) − f(0−) = (r/ε^p)·(K f')(0) sobre la regularización con |K| ≥ ε de
    #97. El flujo de la solución regular en z = 0 es O(ε²): con p < 2 queda la continuidad, con p = 2 un salto finito
    que depende del modo, A_− = A_+·(1 + rλ²/6), y con p > 2 el salto diverge.
R3. RIGIDEZ DE ORDEN SUPERIOR (`stiff_regular`, `stiff_fast`). Con ½ℓ²(∂²_S u)² en la acción,
    ℓ² f'''' − (z f')' + λ f = 0, sin cruce degenerado. Sus soluciones son exactas,
        f(z) = (1/2πi) ∫ (dt/t)·exp(zt + λ/t − ℓ²t³/3),
    y las distingue el contorno:
    - F_ℓ, un círculo alrededor de t = 0: es entera, continua, y F_ℓ → F como ℓ²;
    - f_A, la recta Re t < 0: del lado elíptico decae y no tiene parte lenta; del hiperbólico, f_A + F_ℓ → 0, así que su
      parte lenta es −F.
    f = A_+·F_ℓ + J·f_A cumple la ecuación para todo J, y A_− = A_+ − J: la regularización sola no fija el salto. Pero
    f_A lleva modos rápidos (Airy, con escala s = ℓ^{2/3}), y del lado hiperbólico su energía por unidad de J² es
    ≈ (L/s)^{3/2}/(3π) (`fast_mode_energy`). Con energía acotada al quitar ℓ, J → 0 como s^{3/4}.
R4. De #97: con el desplazamiento complejo K = z ± iε, A_− = A_+.

EL CERO CÚBICO (β = −1, K ∝ z³), que el acta conserva «como caso excepcional independiente».
R5. Las soluciones de (z³ f')' = λ f son exactas: z^{−1}K₂(2√(λ/z)) (la de acción finita) y z^{−1}I₂ del lado elíptico;
    |z|^{−1}J₂(2√(λ/|z|)) y |z|^{−1}Y₂ del hiperbólico. La transmisión T (la amplitud WKB del lado hiperbólico sobre la del
    elíptico) depende de la regularización:
    - la red (`cubic_lattice_transmission`): T ~ √(h/λ)·e^{−c(λ/h)^{1/3}}, con c = 2^{−2/3}·B(1/3, 1/2) = 2.650;
    - |K| ≥ ε³ (`cubic_floor_transmission`): T ~ e^{−3√(λ/ε)}, con un prefactor de orden 1;
    - el desplazamiento complejo, K = (z ± iε)³ (`cubic_complex_transfer`): T → 1. El modo pasa entero, como una onda en
      un solo sentido, ±i(π/2)·|z|^{−1}(J₂ ± iY₂), que elige el signo de ε. Su acción en el lado hiperbólico diverge:
      ≈ C·(λ/ε)^{1/3}, con C = (π/4)·Γ(4/3)·2^{−1/3} = 0.557, porque la onda solo es de orden 1 para |z| ≳ (λε²)^{1/3}.
    La pared de #97 persiste con las dos regularizaciones reales, y con la compleja solo si se pide acción acotada.

LECTURA. Con el cero simple, la acción no da la continuidad (#97), pero sí la dan las regularizaciones sin modos nuevos
que se han estudiado: las locales con ε·R_ε → 0 (R0), la red con desfase genérico (R1) y el desplazamiento complejo (R4).
Con modos nuevos (R3) hace falta además que no se exciten o que su energía quede acotada. Un salto finito exige una
escala crítica elegida a mano (R0 con m = 2, R1 con δ ~ h², R2 con p = 2). Con el cero cúbico no hay esa universalidad:
el resultado depende de la regularización. La continuidad, hipótesis auxiliar del acta, se puede cambiar así por otra
sobre la microfísica del cruce, que tampoco se deriva del MCMC.

Estatuto: comprobación interna (E8), sin datos, con la forma B como hipótesis de trabajo. No cambia el canon ni ningún
estado del registro.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad, solve_ivp, trapezoid
from scipy.special import airy, beta, jv, jvp, kv, kvp, yv, yvp

from .degenerate_matching import _decompose, transfer_sign_jump
from .degenerate_transition import regular_mode

CUBIC_LATTICE_RATE = 2.0 ** (-2.0 / 3.0) * float(beta(1.0 / 3.0, 0.5))                  # c = 2.650
CUBIC_COMPLEX_ACTION = math.pi / 4.0 * math.gamma(4.0 / 3.0) * 2.0 ** (-1.0 / 3.0)      # C = 0.557


# ------------------------------------------------------------------ R0. criterio de la resistencia
def floor_transfer(lam: float, eps: float, m: float) -> dict:
    """K = z para |z| ≥ ε y K = ±ε^m dentro, con f y K f' continuos. Parte de la solución regular en z = ε, cruza las dos
    capas con sus soluciones exactas y descompone en z = −ε. Devuelve (a_−, b_−) y ε·R_ε = 2ε^{2−m}."""
    K = eps ** m
    w = math.sqrt(lam / K)
    th = w * eps
    F, Fp = regular_mode(eps, lam)
    f, q = F, eps * Fp
    f, q = f * math.cosh(th) - q / (K * w) * math.sinh(th), q * math.cosh(th) - K * w * f * math.sinh(th)
    f, q = f * math.cos(th) + q / (K * w) * math.sin(th), q * math.cos(th) - lam * f / w * math.sin(th)
    a_m, b_m = _decompose(-eps, lam, f, q)
    return {"eps": eps, "m": m, "eps_R": 2.0 * eps ** (2.0 - m), "a_minus": a_m.real, "b_minus": b_m.real}


def resistance_bound(lam: float, eps: float, R: float) -> float:
    """Cota de |f(−ε) − f(ε)| de R0, con f(ε) y q(ε) de la solución regular. Infinita si 4λεR ≥ 1."""
    if 4.0 * lam * eps * R >= 1.0:
        return math.inf
    F, Fp = regular_mode(eps, lam)
    q = eps * Fp
    M = 2.0 * (abs(F) + R * abs(q))
    return R * (abs(q) + 2.0 * lam * eps * M)


# ------------------------------------------------------------------ R1. red en S
def _nearest_link_offset(phi: float) -> float:
    """Distancia con signo del enlace más cercano al cruce, en unidades de h: los enlaces están en (j + φ + ½)·h."""
    x = phi + 0.5
    return x - round(x)


def lattice_transfer(lam: float, h: float, phi: float, a: float = 0.5) -> dict:
    """Recorre la red en forma de flujo desde la solución regular del lado elíptico (z ≈ a) hasta z ≈ −a.

    Con q_{j+1/2} = K_{j+1/2}·(f_{j+1} − f_j)/h y K = z: q_{j−1/2} = q_{j+1/2} − hλ f_j y f_{j−1} = f_j − h·q_{j−1/2}/K_{j−1/2}.
    En z ≈ −a, (f, K f') se descompone en a_−·F + b_−·G. Si un enlace cae en el cruce (δ = 0), devuelve
    decoupled = True y no recorre la red."""
    delta = _nearest_link_offset(phi)
    if abs(delta) < 1e-12:
        return {"lam": lam, "h": h, "phi": phi, "delta": 0.0, "decoupled": True}
    j_top, j_end = math.floor(a / h - phi), round(-a / h - phi)

    def z(j):
        return (j + phi) * h
    f = regular_mode(z(j_top), lam)[0]
    zl = z(j_top) + 0.5 * h
    q = zl * regular_mode(zl, lam)[1]
    for j in range(j_top, j_end, -1):
        q -= h * lam * f
        f -= h * q / (z(j) - 0.5 * h)
    a_m, b_m = _decompose(z(j_end), lam, f, q - 0.5 * h * lam * f)
    return {"lam": lam, "h": h, "phi": phi, "delta": delta, "decoupled": False,
            "a_minus": a_m.real, "b_minus": b_m.real}


def decoupled_lattice(lam: float, h: float, A_minus: float, a: float = 0.5) -> dict:
    """Red con un enlace en el cruce (φ = ½): su conductancia es nula, y el flujo por él también. Construye la solución
    con f = 1 en el primer nodo elíptico y A_minus en el primero hiperbólico, y devuelve el residuo máximo de todas las
    ecuaciones de la red y las amplitudes (a, b) de cada lado frente a F y G."""
    n = round(a / h)
    zs = (np.arange(-n, n) + 0.5) * h
    links = zs[:-1] + 0.5 * h                      # K en los enlaces
    links[n - 1] = 0.0                             # el del cruce, exacto
    f = np.zeros(2 * n)
    f[n], f[n - 1] = 1.0, A_minus
    q = 0.0
    for i in range(n, 2 * n - 1):                  # lado elíptico
        q += h * lam * f[i]
        f[i + 1] = f[i] + h * q / links[i]
    q = 0.0
    for i in range(n - 1, 0, -1):                  # lado hiperbólico
        q -= h * lam * f[i]
        f[i - 1] = f[i] - h * q / links[i - 1]
    flux = links * np.diff(f) / h
    out = {"A_minus": A_minus, "max_residual": float(np.abs(np.diff(flux) - h * lam * f[1:-1]).max())}
    for side, i in (("plus", 2 * n - 2), ("minus", 1)):
        a_, b_ = _decompose(zs[i], lam, f[i], 0.5 * (flux[i] + flux[i - 1]))
        out[f"a_{side}"], out[f"b_{side}"] = a_.real, b_.real
    return out


# ------------------------------------------------------------------ R2. término de interfaz
def interface_family(lam: float, eps: float, r: float, p: float, a: float = 0.5) -> tuple:
    """Salto f(0+) − f(0−) = (r/ε^p)·(K f')(0) sobre la regularización con |K| ≥ ε de #97. Devuelve (a_−, b_−)."""
    return transfer_sign_jump(eps, lam, a=a, r=r * eps ** (2.0 - p))


# ------------------------------------------------------------------ R3. rigidez de orden superior
def stiff_regular(z: float, lam: float, ell: float, n: int = 0, N: int = 512) -> float:
    """Derivada n-ésima de F_ℓ(z) = (1/2πi)∮(dt/t)·e^{zt + λ/t − ℓ²t³/3} en |t| = 1 (regla del trapecio, exponencial)."""
    t = np.exp(2j * np.pi * np.arange(N) / N)
    return float(np.mean(t ** n * np.exp(z * t + lam / t - ell * ell * t ** 3 / 3.0)).real)


def stiff_fast(z: float, lam: float, ell: float, n: int = 0, N: int = 200_001) -> float:
    """Derivada n-ésima de f_A(z): la misma integral sobre la recta Re t = −T₀, recorrida hacia arriba. Con z > 0,
    T₀ = √z/ℓ es el punto de silla. f_A' ≈ Ai(z/s)/s cerca del cruce, con s = ℓ^{2/3}."""
    T0 = math.sqrt(z) / ell if z > 0 else 1.0
    y = np.linspace(-9.0, 9.0, N) / (ell * math.sqrt(T0))
    t = -T0 + 1j * y
    g = t ** (n - 1) * np.exp(z * t + lam / t - ell * ell * t ** 3 / 3.0)
    return float((trapezoid(g, y) / (2.0 * np.pi)).real)


def stiff_residual(fun, z: float, lam: float, ell: float) -> float:
    """Residuo relativo de ℓ² f'''' − (z f')' + λ f, con las derivadas exactas de la integral."""
    f, f1, f2, f4 = (fun(z, lam, ell, n) for n in (0, 1, 2, 4))
    return abs(ell * ell * f4 - z * f2 - f1 + lam * f) / (abs(lam * f) + abs(z * f2) + abs(f1))


def fast_mode_energy(s: float, L: float = 1.0, side: str = "hyperbolic") -> float:
    """½∫[|K| f_z² + ℓ² f_zz²] dz del modo rápido de salto unidad, f_z = Ai(z/s)/s, en z ∈ (−L, 0) o en z > 0. En ζ = z/s
    es ½∫[|ζ|Ai² + Ai'²]dζ, con primitiva exacta. Del lado hiperbólico tiende a (L/s)^{3/2}/(3π); del elíptico es
    −½Ai(0)Ai'(0) = 0.0459."""
    a0, ap0 = (float(v) for v in airy(0.0)[:2])
    if side == "elliptic":
        return -0.5 * a0 * ap0
    Z = L / s
    ai, aip = (float(v) for v in airy(-Z)[:2])
    return (a0 * ap0 - (ai * aip - 2.0 * Z * aip ** 2 - 2.0 * Z ** 2 * ai ** 2)) / 6.0


def max_jump_bounded_energy(s: float, E0: float, L: float = 1.0, side: str = "hyperbolic") -> float:
    """Salto máximo |A_− − A_+| con la energía del modo rápido ≤ E₀."""
    return math.sqrt(E0 / fast_mode_energy(s, L, side))


# ------------------------------------------------------------------ R5. cero cúbico (β = −1)
def cubic_decaying(z: float, lam: float) -> tuple:
    """Lado elíptico: (f, f') de z^{−1}K₂(2√(λ/z)), la solución de acción finita de (z³ f')' = λ f."""
    x = 2.0 * math.sqrt(lam / z)
    f = float(kv(2, x)) / z
    return f, -f / z - float(kvp(2, x)) * x / (2.0 * z * z)


def cubic_waves(z: float, lam: float) -> tuple:
    """Lado hiperbólico (z < 0): ((f, f') de |z|^{−1}J₂(2√(λ/|z|)), (f, f') de |z|^{−1}Y₂)."""
    u = -z
    x = 2.0 * math.sqrt(lam / u)
    out = []
    for fun, der in ((jv, jvp), (yv, yvp)):
        g = float(fun(2, x)) / u
        out.append((g, g / u + float(der(2, x)) * x / (2.0 * u * u)))
    return tuple(out)


def _wave_coefficients(z: float, lam: float, f, fp) -> np.ndarray:
    (j, jp), (y, yp) = cubic_waves(z, lam)
    return np.linalg.solve(np.array([[j, y], [jp, yp]], dtype=complex), np.array([f, fp], dtype=complex))


def _transmission(c: np.ndarray, A_elliptic: float) -> float:
    """Amplitud WKB del lado hiperbólico sobre la del elíptico: K₂ ~ √(π/2x)·e^{−x}; J₂ e Y₂ ~ √(2/πx)."""
    return 2.0 / math.pi * float(np.hypot(c[0].real, c[1].real)) / abs(A_elliptic)


def cubic_lattice_transmission(lam: float, h: float, phi: float = 0.25, a: float = 0.5, order: int = 3) -> dict:
    """Red en forma de flujo con K = z^order. Parte de f = 1 en los dos nodos que rodean el cruce y la recorre hacia los
    dos lados. Con order = 3, la solución que la red construye del lado elíptico es la de acción finita (se comprueba con
    su derivada logarítmica en z ≈ a). Con order = 1 (el mutante), las amplitudes son las de F. Devuelve T."""
    def K(t):
        return t ** order

    def z(j):
        return (j + phi) * h
    j0 = math.floor(-phi)
    jt, jb = math.floor(a / h - phi), round(-a / h - phi)
    f, q = 1.0, 0.0
    for j in range(j0 + 1, jt):
        q += h * lam * f
        f += h * q / K(z(j) + 0.5 * h)
    ze, fe, qe = z(jt), f, q + 0.5 * h * lam * f
    f, q = 1.0, 0.0
    for j in range(j0, jb, -1):
        q -= h * lam * f
        f -= h * q / K(z(j) - 0.5 * h)
    zh, fh, qh = z(jb), f, q - 0.5 * h * lam * f
    if order == 1:
        T = abs(_decompose(zh, lam, fh, qh)[0].real / _decompose(ze, lam, fe, qe)[0].real)
        return {"lam": lam, "h": h, "order": order, "T": T}
    d, dp = cubic_decaying(ze, lam)
    err = abs(qe / K(ze) / fe - dp / d) / abs(dp / d)
    return {"lam": lam, "h": h, "order": order, "log_derivative_error": err,
            "T": _transmission(_wave_coefficients(zh, lam, fh, qh / K(zh)), fe / d)}


def cubic_floor_transmission(lam: float, eps: float, a: float = 0.5) -> float:
    """T con K = z³ para |z| ≥ ε y K = ±ε³ dentro, con f y K f' continuos. Parte en z = 0 de la exponencial que crece hacia
    el lado elíptico, f = 1 y K f' = √λ·ε^{3/2}."""
    K = eps ** 3
    f0, q0 = 1.0, math.sqrt(lam) * eps ** 1.5
    opts = {"method": "DOP853", "rtol": 1e-11, "atol": 1e-300}
    out = []
    for sg in (1.0, -1.0):
        s1 = solve_ivp(lambda z, y, sg=sg: [sg * y[1] / K, lam * y[0]], (0.0, sg * eps), [f0, q0], **opts)
        s2 = solve_ivp(lambda z, y: [y[1] / z ** 3, lam * y[0]], (sg * eps, sg * a), s1.y[:, -1], **opts)
        out.append((float(s2.y[0, -1]), float(s2.y[1, -1])))
    (fe, _), (fh, qh) = out
    return _transmission(_wave_coefficients(-a, lam, fh, qh / (-a) ** 3), fe / cubic_decaying(a, lam)[0])


def cubic_complex_transfer(lam: float, eps: float, sign: int = 1, a: float = 0.5) -> dict:
    """K = (z + i·sign·ε)³. La solución exacta en todo el eje real es w^{−1}K₂(2√(λ/w)), con w = z + i·sign·ε. Devuelve sus
    coeficientes en |z|^{−1}J₂ y |z|^{−1}Y₂ en z = −a, la transmisión |c_J|·2/π y la acción ½∫|K||f'|² en (−a, 0)."""
    def f_fp(z):
        w = complex(z, sign * eps)
        x = 2.0 * np.sqrt(lam / w)
        f = kv(2, x) / w
        return f, -f / w - kvp(2, x) * x / (2.0 * w * w)
    c = _wave_coefficients(-a, lam, *f_fp(-a))
    # en u = ln(|z| + ε), la escala de la acción
    lo, hi = math.log(eps), math.log(a + eps)
    act = quad(lambda u: 0.5 * abs(complex(math.exp(u) - eps, eps)) ** 3 * abs(f_fp(eps - math.exp(u))[1]) ** 2
               * math.exp(u), lo, hi, limit=2000)[0]
    return {"eps": eps, "sign": sign, "c_J": complex(c[0]), "c_Y": complex(c[1]),
            "T": 2.0 / math.pi * abs(c[0]), "action": act}
