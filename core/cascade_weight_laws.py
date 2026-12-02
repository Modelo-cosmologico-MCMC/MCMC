"""Leyes de pesos sin el 10 para la prueba ciega de λ (T-CASC-1 de H-CASC-1; PR-4 del Plan de pruebas del 29-nov-2026).

R6 repartió la tensión entre el Basal y las tres direcciones latentes con la ley de escala de la decisión 7 y λ = 10 del
canon, CALIBRADO: la A de su ronda 2 no es ciega y solo sale con λ entre 7 y 13. La prueba ciega cambia SOLO el reparto
(V0D, V1D, V2D, V3D) por leyes que no contienen el 10, con la misma regla de letras de R6. Este módulo da los repartos y
sus umbrales nominales; no corre el reloj.

LAS TRES LEYES DEL PLAN
(i)   Herencia en cadena, η_(k+1) = ḡ·√δ₀·x_k con ḡ declarado. PENDIENTE DE DEFINICIÓN: el plan la toma de un cálculo
      del Proyecto con guion fuera del repositorio («herencia ḡ»). Faltan qué es x_k, el valor de ḡ con su fuente y cómo
      pasa η_(k+1) a un peso. Sin eso no hay reparto que congelar.
(ii)  Cadena de Álgebras. El tramo d-dimensional vive en C(d+1, 0): d generadores espaciales más el entrópico γS
      (core/florencia.chain_generators), de dimensión real 2^(d+1). Para d = 0..3, 2, 4, 8 y 16; reparto ∝ (2, 4, 8, 16).
(iii) Marginalidad del séxtico por dimensión (Prop. H.1). El acoplo séxtico tiene dimensión [C0] = 6 − 2d
      (core/s_clock.sextic_coupling_dimension): 6, 4, 2 y 0 para d = 0..3; reparto ∝ (6, 4, 2, 0). El sector de V3D
      pesa cero: el instrumento de R6 exige cuatro pesos positivos, y cómo se lee esa celda es un punto de revisión.

UMBRALES NOMINALES. Con un reparto (s0, s1, s2, s3), los colapsos caen cerca de las fracciones acumuladas
c_k = (s0 + … + s_{k−1})/Σs, y los cocientes nominales son 1 + s1/s0 y 1 + s2/(s0 + s1). Con la ley de escala son
1 + λ y λ + 1/(1 + λ), la expectativa escrita de R6. Es aritmética, no una corrida: el reloj completo mide los gatillos
con la Tensión Primordial medida, la inclinación y la compuerta.

Estatuto: comprobación interna (E8). Ninguna ley se corre antes de congelar su preinscripción
(scripts/run_blind_lambda.py).
"""

from __future__ import annotations

import math

from mcmc_ontology import constants as C

from .florencia import chain_generators
from .s_clock import sextic_coupling_dimension

TRAMOS = ("V0D", "V1D", "V2D", "V3D")
DIMENSIONS = (0, 1, 2, 3)


class PendingDefinition(ValueError):
    """Una ley del plan que no puede escribirse con lo que hay en el repositorio."""


def algebra_chain_dimensions() -> tuple:
    """Dimensión real de C(d+1, 0) para d = 0..3: 2^(d+1). Para d = 1..3 el número de generadores sale de
    core/florencia.chain_generators (d espaciales más γS); el tramo V0D lleva solo γS, C(1, 0)."""
    n_generators = [1] + [len(chain_generators(d)) for d in DIMENSIONS[1:]]
    if n_generators != [d + 1 for d in DIMENSIONS]:
        raise ValueError(f"la Cadena de Álgebras no da d + 1 generadores por tramo: {n_generators}")
    return tuple(2 ** n for n in n_generators)


def sextic_marginality_weights() -> tuple:
    """[C0] = 6 − 2d para d = 0..3 (Prop. H.1): 6, 4, 2 y 0."""
    return tuple(sextic_coupling_dimension(d) for d in DIMENSIONS)


def normalize(weights) -> tuple:
    """Reparto normalizado, con sumas exactamente redondeadas (math.fsum): el resultado no depende de la versión de
    Python (desde 3.12, sum() compensa y cambia el último bit)."""
    w = [float(x) for x in weights]
    tot = math.fsum(w)
    if any(x < 0.0 for x in w) or tot <= 0.0:
        raise ValueError("un reparto: pesos no negativos con suma positiva")
    return tuple(x / tot for x in w)


def nominal_thresholds(shares) -> list:
    """Umbrales nominales: fracción acumulada al terminar V0D, V1D y V2D (como enabling_cascade.cumulative_thresholds, con
    math.fsum para que no dependan de la versión de Python)."""
    s = [float(x) for x in shares]
    tot = math.fsum(s)
    return [math.fsum(s[:k]) / tot for k in (1, 2, 3)]


def inheritance_shares(*_args, **_kwargs):
    """Ley (i), η_(k+1) = ḡ·√δ₀·x_k: pendiente de definición."""
    raise PendingDefinition("la ley (i) de herencia en cadena sale de un cálculo del Proyecto fuera del repositorio "
                            "(«herencia ḡ»): faltan qué es x_k, el valor de ḡ con su fuente y cómo pasa η_(k+1) a un peso")


def nominal_ratios(shares) -> list:
    """Cocientes de los umbrales nominales: 1 + s1/s0 y 1 + s2/(s0 + s1)."""
    c = nominal_thresholds(shares)
    return [c[i + 1] / c[i] for i in range(len(c) - 1) if c[i] > 0.0]


def runnable(shares) -> bool:
    """El instrumento de R6 exige cuatro pesos positivos (CascadeClock)."""
    return len(shares) == 4 and all(float(s) > 0.0 for s in shares)


def laws() -> dict:
    """Las tres leyes del plan con su estado. Ningún reparto usa C.LAMBDA_DECADE."""
    chain = algebra_chain_dimensions()
    sext = sextic_marginality_weights()
    out = {
        "herencia": {"plan": "(i) tensiones por herencia en cadena, η_(k+1) = ḡ·√δ₀·x_k con ḡ declarado",
                     "status": "pendiente de definición", "weights": None, "shares": None,
                     "source": "cálculo del Proyecto con guion fuera del repositorio («herencia ḡ», tabla de fuentes del plan)",
                     "missing": ["qué es x_k", "el valor de ḡ y su fuente", "cómo pasa η_(k+1) a un peso del tramo k + 1"]},
        "cadena": {"plan": "(ii) dimensiones de la Cadena de Álgebras (2, 4, 8, 16)", "status": "definida",
                   "weights": list(chain), "shares": list(normalize(chain)),
                   "source": "C(d+1, 0) para d = 0..3, dimensión 2^(d+1) (core/florencia.chain_generators; caps. 5-6)"},
        "marginalidad": {"plan": "(iii) marginalidad del séxtico por dimensión (Prop. H.1)", "status": "definida",
                         "weights": list(sext), "shares": list(normalize(sext)),
                         "source": "[C0] = 6 − 2d para d = 0..3 (core/s_clock.sextic_coupling_dimension; Prop. H.1)"},
    }
    for v in out.values():
        if v["shares"] is not None:
            v["runnable"] = runnable(v["shares"])
            v["nominal_thresholds"] = nominal_thresholds(v["shares"])
            v["nominal_ratios"] = nominal_ratios(v["shares"])
    return out


def scale_law_reference(lam: float = C.LAMBDA_DECADE) -> list:
    """Solo como referencia de la expectativa: los cocientes nominales de la ley de escala de R6 (1 + λ, λ + 1/(1 + λ))."""
    from .enabling_cascade import scale_law_shares
    return nominal_ratios(scale_law_shares(lam))
