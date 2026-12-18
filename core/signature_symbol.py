"""E8 de H-BRIDGE-001 (subexpediente H-BRIDGE-001H, «Florencia y cambio de signatura»): ¿cambia de tipo el operador de las
perturbaciones cuando la trayectoria cruza θ = π/4? Investigación candidata; no es canon.

El repositorio ya tiene dos piezas:
  - el disparador (core/crossing_routes.py): con ρ > 0, el cambio de signo de ⟨γ_S⟩ = ρ²·cos 2θ = φ_M² − φ_E² y el cruce
    de θ = π/4 son el mismo suceso;
  - la rotación de Florencia (core/florencia.py): un solo generador cambia de norma, γ⁰ = i·γ_S, y la firma pasa a
    (−,+,+,+). En el tramo euclidiano el símbolo es definido (Lema 5.2).

Lo que falta es por qué el cambio de signo de ⟨γ_S⟩ cambia el tipo del operador. Este módulo compara dos
formalizaciones candidatas de la rigidez en S de las perturbaciones δΦ alrededor de un estado de ángulo θ, escritas en
la base de modos (n, n⊥), con n = (cos θ, sin θ):

  A. Métrica dual en el espacio de campos: K_S = ½·η_ab ∂_Sδφ^a ∂_Sδφ^b, con η = diag(+1, −1) en (φ_M, φ_E). Da
     K = diag(cos 2θ, −cos 2θ): el modo transverso tiene la rigidez con el signo contrario.
  B. Coeficiente escalar igual a ⟨γ_S⟩/ρ²: K_S = ½·cos 2θ·|∂_S δΦ|². Da K = diag(cos 2θ, cos 2θ).

Con el símbolo principal σ = ℏ²(K·k_S² + c²|k|²·𝟙), cada modo m tiene la firma (sign K_mm, +, +, +). Resultado
(comprobado en los tests):
  - B es elíptico antes del cruce, degenerado en θ = π/4 e hiperbólico después, con una sola dirección temporal (S) por
    modo. Es la firma de la rotación de Florencia, compatible con el Lema 5.2 y con un solo giro (§13.5);
  - A es «mixto» para todo θ ≠ π/4: un modo elíptico y otro hiperbólico. Antes del cruce viola la elipticidad del tramo
    euclidiano (Lema 5.2), así que el propio repositorio lo descarta.

Lo que no se deriva: por qué la rigidez en S es ⟨γ_S⟩/ρ². B es una identificación candidata que toca el significado de S
y del tiempo, y por eso queda reservada a la aprobación del autor.

Estatuto: comprobación interna (E8) de dos formalizaciones candidatas.
"""

from __future__ import annotations

import math

import numpy as np

FORMS = ("dual_metric", "gamma_S")


def s_stiffness(theta: float, form: str) -> np.ndarray:
    """La rigidez en S de los modos (n, n⊥) alrededor de un estado de ángulo θ, para cada formalización."""
    c2 = math.cos(2.0 * theta)
    if form == "dual_metric":
        return np.diag([c2, -c2])
    if form == "gamma_S":
        return np.diag([c2, c2])
    raise ValueError(f"forma desconocida: {form!r} ({' | '.join(FORMS)})")


def mode_signatures(theta: float, form: str, d: int = 3, tol: float = 1e-12) -> list:
    """La firma del símbolo de cada modo: (signo del coeficiente de k_S², +1 en cada una de las d direcciones)."""
    K = s_stiffness(theta, form)
    return [[0 if abs(a) <= tol else int(math.copysign(1, a))] + [1] * d for a in np.diag(K)]


def operator_type(theta: float, form: str, d: int = 3, tol: float = 1e-12) -> str:
    """«eliptico» (todos los modos definidos), «degenerado» (algún coeficiente nulo), «hiperbolico» (todos los modos con
    una sola dirección temporal) o «mixto» (modos con tipos distintos)."""
    s = [m[0] for m in mode_signatures(theta, form, d, tol)]
    if any(v == 0 for v in s):
        return "degenerado"
    if all(v > 0 for v in s):
        return "eliptico"
    if all(v < 0 for v in s):
        return "hiperbolico"
    return "mixto"


def type_changes(S, theta, form: str) -> list:
    """Los S en que cambia el tipo del operador a lo largo de una trayectoria θ(S), con el tipo de antes y el de después.
    Los puntos degenerados aislados se saltan: cuenta el cambio entre los tipos a los dos lados."""
    S, th = np.asarray(S, dtype=float), np.asarray(theta, dtype=float)
    types = [operator_type(t, form) for t in th]
    out, prev, prev_S = [], None, None
    for s, t in zip(S, types):
        if t == "degenerado":
            continue
        if prev is not None and t != prev:
            out.append({"S_between": [prev_S, float(s)], "from": prev, "to": t})
        prev, prev_S = t, float(s)
    return out


def euclidean_ok(theta: float, form: str) -> bool:
    """Lema 5.2: antes de Florencia el símbolo debe ser definido (elíptico)."""
    return operator_type(theta, form) == "eliptico"
