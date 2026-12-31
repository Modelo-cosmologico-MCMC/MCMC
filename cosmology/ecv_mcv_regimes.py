"""ECV–MCV: el margen de estabilidad, el ritmo de relajación y los regímenes a lo largo de una historia (acta del autor
del 19-dic, §11).

Continúa `cosmology/ecv_mcv_equilibrium.py` (#94), del que toma la plantilla, las historias y T13. Investigación
posterior al conocimiento de R8:
- no usa datos, no elige K para ningún cruce y no ejecuta la R9 (acta, §11: «No ejecutes todavía R9»);
- no identifica los tres canales primordiales con las componentes cosmológicas posteriores (§11).

LO QUE PIDE EL ACTA (§11).
1. Comprobar el margen de la revisión de ChatGPT, M = 1 − p + p·f_b/(1 + K), con K = K(x_b, r).
2. Con p > 1, la condición f_b > (p − 1)(1 + K)/p.
3. El ritmo Γ_rel/H = (Γ_e/H)·(1 + K)·M.
4. Una transición determinada por el estado físico, sin época preferida externa.
5. Los regímenes lento, intermedio y rápido, sin fijar cuál es el correcto.

LO QUE SE COMPRUEBA.
1. Con K = κ·x^p y x = x_b + r, las elasticidades son ε_b = p·f_b y ε_r = p·(1 − f_b), con f_b = x_b/x la fracción de
   la materia que no se convierte. El margen de T13, 1 − ε_r − ε_b·K/(1 + K), es entonces exactamente
   M = 1 − p + p·f_b/(1 + K): la fórmula de la revisión es T13 para leyes de potencia.
2. Con p > 1, M > 0 si y solo si f_b > (p − 1)(1 + K)/p. Con p ≤ 1, M > 0 siempre.
3. La tasa lineal de T13 es −Γ_e·(1 + K)·M, así que Γ_rel/H = (Γ_e/H)·(1 + K)·M, con Γ_e/H = γ/E y
   E² = y_b + y_M + y_E + y_r. Se comprueba frente a la derivada del intercambio de #94 en estados de equilibrio.
4. A lo largo de una historia, f_b, K y M cambian con el estado. Si M cambia de signo, lo hace donde
   f_b = (p − 1)(1 + K)/p: una condición sobre el estado, no una época. `along_history` la localiza.
5. Los regímenes, con umbrales declarados y sin elegir ninguno: lento si Γ_rel/H < ⅓, intermedio entre ⅓ y 3, rápido si
   pasa de 3. Con el margen negativo, el equilibrio es inestable y la relajación no está definida.

CORRECCIÓN DEL 19-DIC, TARDE (acta de continuación del autor, §7; cosmology/ecv_mcv_branches.py). Los puntos 1–3 valen
en un equilibrio, r = K. Los puntos 4 y 5 evalúan M y Γ_rel/H a lo largo de la trayectoria, que está lejos del
equilibrio (en los cambios de signo, r/K ≈ 68 y 59). Por eso:
- el cambio de signo de M a lo largo de la trayectoria no es una transición de estabilidad: la rama estable de cada
  instante sigue estable, con margen 0.99, y la derivada instantánea del intercambio es negativa en todo el recorrido;
- los regímenes de `along_history` usan la tasa de T13 fuera de su dominio; `ecv_mcv_branches.instantaneous_regimes` los
  calcula con la tasa instantánea.
Las funciones no cambian; cambia su lectura.

Estatuto: comprobación interna (E8) sobre la plantilla de la opción C, posterior a R8, sin datos.
"""

from __future__ import annotations

import numpy as np

from . import ecv_mcv_equilibrium as Q

SLOW, FAST = 1.0 / 3.0, 3.0          # umbrales declarados de los regímenes


def margin_power_law(p: float, f_b, K):
    """La fórmula de la revisión: M = 1 − p + p·f_b/(1 + K)."""
    return 1.0 - p + p * np.asarray(f_b, dtype=float) / (1.0 + np.asarray(K, dtype=float))


def margin_bound(p: float, K):
    """Con p > 1, M > 0 si y solo si f_b pasa de (p − 1)(1 + K)/p."""
    return (p - 1.0) * (1.0 + np.asarray(K, dtype=float)) / p


def relaxation_over_H(gamma_over_E, K, M):
    """Γ_rel/H = (Γ_e/H)·(1 + K)·M."""
    return np.asarray(gamma_over_E, dtype=float) * (1.0 + np.asarray(K, dtype=float)) * np.asarray(M, dtype=float)


def regime(x) -> str:
    if not np.isfinite(x) or x <= 0.0:
        return "inestable"
    if x < SLOW:
        return "lento"
    if x <= FAST:
        return "intermedio"
    return "rápido"


def along_history(h: dict, p: float) -> dict:
    """f_b, K, M y Γ_rel/H a lo largo de una historia de Q.history con K = κ·x^p, los cambios de signo de M (donde f_b
    cruza la cota) y los tramos de cada régimen, en orden cronológico."""
    z, yb, yM, yE, yr = (np.asarray(h[k], dtype=float) for k in ("z", "yb", "yM", "yE", "yr"))
    K = np.asarray(h["K_path"], dtype=float)
    f_b = yb / (yb + yM)
    M = margin_power_law(p, f_b, K)
    E = np.sqrt(yb + yM + yE + yr)
    rel = relaxation_over_H(h["gamma"] / E, K, M)
    order = np.argsort(-z)                                   # de z mayor a z menor
    z_o, M_o, rel_o = z[order], M[order], rel[order]
    flips = [float(0.5 * (z_o[i] + z_o[i + 1])) for i in range(len(z_o) - 1) if np.sign(M_o[i]) != np.sign(M_o[i + 1])]
    labels = [regime(x) for x in rel_o]
    spans, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            spans.append({"regime": labels[start], "z_from": float(z_o[start]), "z_to": float(z_o[i - 1])})
            start = i
    return {"z": z, "f_b": f_b, "K": K, "M": M, "gamma_over_E": h["gamma"] / E, "relaxation_over_H": rel,
            "margin_sign_changes_z": flips, "regimes": spans}


def check_formula(p: float, kappa: float, states) -> list:
    """Para cada estado (y_b, y_M, y_E): el margen de T13 con elasticidades numéricas y el de la fórmula."""
    K = Q.K_power(kappa, p, "x")
    out = []
    for yb, yM, yE in states:
        eb, er = Q.elasticities(K, yb, yM, yE)
        Kv = K(0.0, yb, yM, yE, 0.0)
        out.append({"t13": Q.stability_margin(Kv, eb, er), "formula": float(margin_power_law(p, yb / (yb + yM), Kv)),
                    "eps_b": eb, "eps_r": er, "f_b": yb / (yb + yM), "K": Kv})
    return out
