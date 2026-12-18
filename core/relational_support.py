"""E6 y D-2 de H-BRIDGE-001 (acta del autor del 18-dic, §3 y §4): constitución del soporte 0D y crecimiento relacional.
Investigación de una interpretación propuesta (PP y AP como estados internos de una misma unidad); no es canon.

LA SECUENCIA QUE SE ESTUDIA (hipótesis de investigación del autor, sin demostrar):
    distinción interna → individualización → incidencia → extensión → dimensionalidad.
Cada paso se hace medible sobre el grafo de los registros que dejan los colapsos (`stages`):
  - distinción interna: estados internos por unidad (2: PP y AP);
  - diferenciación e individualidad: configuraciones distinguibles (nodos con etiqueta propia);
  - incidencia: la matriz de incidencia (aristas entre configuraciones);
  - soporte: grafo conexo (λ₂ > 0, conectividad algebraica);
  - extensión: diámetro que crece como una potencia del tamaño (no como su logaritmo) y grado acotado;
  - dimensionalidad: meseta de la dimensión espectral y dimensión de crecimiento volumétrico que coinciden y no derivan
    con el tamaño (el criterio de E6 del 17-dic, core/operational_dimension.py).

LAS REGLAS DE GENERACIÓN (`build`). Ninguna fija la conectividad para obtener una dimensión:
  - "sucesion": el mecanismo del repositorio. La cascada habilitante de R6 colapsa una dirección cada vez, y cada colapso
    deja una configuración incidente con la anterior. Con las tres direcciones latentes del canon hay 4 configuraciones;
    sin límite de etapas, una cadena.
  - "estados_internos": las configuraciones son las combinaciones de los estados internos (PP/AP) de n unidades, con
    incidencia entre las que difieren en uno. Es el hipercubo Q_n, el espacio abstracto de estados internos.
  - "ramificacion": hipótesis declarada. Cada configuración puede habilitar b siguientes (árbol b-ario).
Controles impuestos, que NO son resultados: las redes cúbicas periódicas (toros) de 2 y 3 dimensiones.

LO QUE SE MIDE (`measure`): estados internos, configuraciones, aristas, componentes, λ₂, espectro del laplaciano,
dimensión espectral en la escala intermedia, dimensión volumétrica, grado máximo y diámetro. La matriz de incidencia, en
`incidence_matrix` (L = B·Bᵀ). Por regla y tamaño (`scaling`): exponente del diámetro frente a N y deriva de las
dimensiones con N.

LA LIMITACIÓN (`orbit_bound`). Si la incidencia solo depende de los estados internos y trata igual a todas las unidades
(es simétrica bajo sus permutaciones), toda distancia es ≤ (n + 2)²/4 − 1 = O(log² N): no hay extensión. La regla más
general de esa clase está en `symmetric_rule_graph`; el mutante que rompe la simetría con un orden, en `gray_succession`.

Estatuto: comprobación interna (E8). No deriva ninguna dimensión.
"""

from __future__ import annotations

import itertools
import math
from collections import deque

import numpy as np

from .operational_dimension import spectral_dimension

RULES = ("sucesion", "estados_internos", "ramificacion")
CONTROLS = ("red_2d", "red_3d")
CANON_LATENT_DIRECTIONS = 3          # las direcciones latentes q_1..q_3 de la cascada de R6


def stages() -> list[dict]:
    """Los siete pasos que el acta separa (§3) y la magnitud que hace medible cada uno."""
    return [{"stage": "distinción interna", "measure": "internal_states ≥ 2"},
            {"stage": "diferenciación entre configuraciones", "measure": "n_configurations ≥ 2"},
            {"stage": "constitución de individualidad", "measure": "cada configuración con etiqueta propia (nodo)"},
            {"stage": "aparición de relaciones de incidencia", "measure": "n_edges ≥ 1"},
            {"stage": "constitución de soporte", "measure": "connected (λ₂ > 0)"},
            {"stage": "aparición de extensión", "measure": "exponente del diámetro estable > 0 y grado acotado"},
            {"stage": "emergencia dimensional", "measure": "d_s ≈ d_v ≥ 1 sin deriva con N"}]


def build(rule: str, size: int, branching: int = 2) -> dict:
    """El grafo de registros de una regla: aristas y número de nodos. `size` es el número de colapsos ("sucesion"), de
    unidades ("estados_internos"), de generaciones ("ramificacion") o de sitios por lado (controles)."""
    edges = []
    if rule == "sucesion":
        n = size + 1
        edges = [(i, i + 1) for i in range(size)]
        internal = 2
    elif rule == "estados_internos":
        n = 2 ** size
        edges = [(a, a ^ (1 << k)) for a in range(n) for k in range(size) if a < a ^ (1 << k)]
        internal = 2 ** size
    elif rule == "ramificacion":
        n = sum(branching ** g for g in range(size + 1))
        edges = [((i - 1) // branching, i) for i in range(1, n)]
        internal = 2
    elif rule in CONTROLS:
        d = 2 if rule == "red_2d" else 3
        idx = {c: k for k, c in enumerate(itertools.product(range(size), repeat=d))}
        n = len(idx)
        for c, k in idx.items():                     # toro: sin bordes, para que el control no mida el borde
            for ax in range(d):
                nb = list(c)
                nb[ax] = (nb[ax] + 1) % size
                edges.append((k, idx[tuple(nb)]))
        internal = 2
    else:
        raise ValueError(f"regla desconocida: {rule!r} ({' | '.join(RULES + CONTROLS)})")
    return {"rule": rule, "size": size, "n": n, "edges": edges, "internal_states": internal}


def incidence_matrix(n: int, edges) -> np.ndarray:
    """La matriz de incidencia orientada B (configuraciones × relaciones): +1 y −1 en los dos extremos de cada relación.
    Cumple L = B·Bᵀ, y su rango es N menos el número de componentes."""
    B = np.zeros((n, len(edges)))
    for k, (a, b) in enumerate(edges):
        B[a, k] = 1.0
        B[b, k] = -1.0
    return B


def laplacian(n: int, edges) -> np.ndarray:
    L = np.zeros((n, n))
    for a, b in edges:
        L[a, a] += 1.0
        L[b, b] += 1.0
        L[a, b] -= 1.0
        L[b, a] -= 1.0
    return L


def _bfs(n: int, adj, src: int) -> list[int]:
    dist = [-1] * n
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def measure(g: dict) -> dict:
    """Las magnitudes de la secuencia sobre un grafo de registros."""
    n, edges = g["n"], g["edges"]
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    eigs = np.linalg.eigvalsh(laplacian(n, edges)) if n > 1 else np.zeros(1)
    n_comp = int((eigs < 1e-9).sum())
    lam2 = float(eigs[1]) if n > 1 else 0.0
    # el centro (excentricidad mínima) para las bolas; el diámetro, desde dos barridos
    d0 = _bfs(n, adj, 0)
    far = int(np.argmax(d0))
    d1 = _bfs(n, adj, far)
    diameter = max(d1) if n > 1 else 0
    path_end = int(np.argmax(d1))
    d2 = _bfs(n, adj, path_end)
    center = min(range(n), key=lambda v: max(d1[v], d2[v])) if n > 1 else 0
    dc = np.asarray(_bfs(n, adj, center))
    radius = int(dc.max()) if n > 1 else 0
    balls = [int((dc <= r).sum()) for r in range(radius + 1)]
    d_v = None
    lo, hi = 2, radius // 2
    if hi - lo >= 3:
        r = np.arange(lo, hi + 1)
        d_v = float(np.polyfit(np.log(r), np.log([balls[k] for k in r]), 1)[0])
    d_s = None
    if diameter >= 8:
        sig = np.geomspace(3.0, max(4.0, diameter ** 2 / 30.0), 25)
        d_s = float(np.median(spectral_dimension(eigs, sig)))
    return {"rule": g["rule"], "size": g["size"], "internal_states": g["internal_states"], "n_configurations": n,
            "n_edges": len(edges), "components": n_comp, "connected": n_comp == 1, "lambda2": lam2,
            "max_degree": max((len(a) for a in adj), default=0), "diameter": int(diameter), "d_v": d_v, "d_s": d_s,
            "spectrum": eigs}


def scaling(rule: str, sizes, branching: int = 2) -> dict:
    """La misma regla a varios tamaños: exponente del diámetro frente a N (polinómico si es > 0 y estable; ~ log N si
    tiende a 0) y deriva de las dimensiones con N."""
    rows = [measure(build(rule, s, branching)) for s in sizes]
    N = np.array([r["n_configurations"] for r in rows], dtype=float)
    D = np.array([max(r["diameter"], 1) for r in rows], dtype=float)
    expo = [float(math.log(D[k + 1] / D[k]) / math.log(N[k + 1] / N[k])) for k in range(len(rows) - 1)]
    dv = [r["d_v"] for r in rows]
    ds = [r["d_s"] for r in rows]

    def drift(v):
        v = [x for x in v if x is not None]
        return float(abs(v[-1] - v[-2])) if len(v) >= 2 else None
    return {"rule": rule, "rows": [{k: v for k, v in r.items() if k != "spectrum"} for r in rows],
            "diameter_exponents": expo, "d_v": dv, "d_s": ds, "d_v_drift": drift(dv), "d_s_drift": drift(ds),
            "max_degree": [r["max_degree"] for r in rows]}


def pair_type(a: int, b: int) -> tuple[int, int, int]:
    """El tipo de un par de configuraciones bajo las permutaciones de las unidades: los pesos (unidades en el segundo
    estado interno) de las dos y su solapamiento. Dos pares son permutables entre sí si y solo si tienen el mismo tipo."""
    wa, wb = bin(a).count("1"), bin(b).count("1")
    return (min(wa, wb), max(wa, wb), bin(a & b).count("1"))


def symmetric_types(n_units: int) -> list[tuple[int, int, int]]:
    """Todos los tipos de par que existen con n unidades."""
    N = 2 ** n_units
    return sorted({pair_type(a, b) for a in range(N) for b in range(a + 1, N)})


def symmetric_rule_graph(n_units: int, types) -> dict:
    """La regla simétrica más general: las configuraciones son los estados internos de n unidades y la incidencia depende
    solo del tipo del par (`pair_type`), es decir, de nada que distinga a unas unidades de otras."""
    N = 2 ** n_units
    keep = set(types)
    edges = [(a, b) for a in range(N) for b in range(a + 1, N) if pair_type(a, b) in keep]
    return {"rule": "simetrica", "size": n_units, "n": N, "edges": edges, "internal_states": N}


def orbit_bound(n_units: int) -> int:
    """Cota de la distancia en cualquier grafo cuya incidencia sea simétrica bajo las permutaciones de las unidades.
    Las distancias desde una configuración v de peso w son constantes en las órbitas de su estabilizador, S_w × S_{n−w},
    que son (w + 1)(n − w + 1). Cada capa de la búsqueda en anchura contiene al menos una órbita entera, así que la
    excentricidad de v (dentro de su componente) es ≤ (w + 1)(n − w + 1) − 1 ≤ (n + 2)²/4 − 1 = O(log² N)."""
    return max((w + 1) * (n_units - w + 1) for w in range(n_units + 1)) - 1


def max_finite_distance(g: dict) -> int:
    """La mayor distancia entre configuraciones de una misma componente (el diámetro si el grafo es conexo)."""
    n = g["n"]
    adj = [[] for _ in range(n)]
    for a, b in g["edges"]:
        adj[a].append(b)
        adj[b].append(a)
    return max(max(_bfs(n, adj, v)) for v in range(n))


def gray_succession(n_units: int) -> dict:
    """Regla que distingue las unidades por un orden: recorre las configuraciones en el orden del código de Gray, con
    incidencia solo entre consecutivas. Es la sucesión sobre el espacio de estados internos."""
    N = 2 ** n_units
    order = [k ^ (k >> 1) for k in range(N)]
    return {"rule": "gray", "size": n_units, "n": N, "edges": list(itertools.pairwise(order)), "internal_states": N}


def hamming_graph(n_units: int, distances=(1,)) -> dict:
    """Regla simétrica bajo permutaciones de las unidades: las configuraciones son los estados internos de n unidades y
    son incidentes si difieren en un número de unidades de `distances`. Toda regla así depende solo de los estados
    internos; su diámetro es O(n) = O(log N), sin extensión."""
    N = 2 ** n_units
    ds = set(distances)
    edges = [(a, b) for a in range(N) for b in range(a + 1, N) if bin(a ^ b).count("1") in ds]
    return {"rule": f"hamming{sorted(ds)}", "size": n_units, "n": N, "edges": edges, "internal_states": N}
