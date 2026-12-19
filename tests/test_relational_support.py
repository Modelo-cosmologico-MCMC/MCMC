"""E6 y D-2 de H-BRIDGE-001 (acta del autor del 18-dic, §3 y §4): soporte 0D y crecimiento relacional con las reglas que
dan los mecanismos conocidos. Investigación de una interpretación propuesta, no canon. Cada control declara el mutante
que lo hace fallar."""

import random

import numpy as np
import pytest

from core import relational_support as R
from core.operational_dimension import spectral_dimension


@pytest.fixture(scope="module")
def S():
    return {"sucesion": R.scaling("sucesion", [64, 256, 512]),
            "estados_internos": R.scaling("estados_internos", [6, 8, 9]),
            "ramificacion": R.scaling("ramificacion", [5, 7, 8]),
            "red_2d": R.scaling("red_2d", [12, 16, 24]),
            "red_3d": R.scaling("red_3d", [6, 8, 10])}


def test_the_seven_steps_of_the_act_each_have_a_measure():
    """Los siete pasos que separa el acta (§3), en su orden, cada uno con su magnitud."""
    st = [s["stage"] for s in R.stages()]
    assert st == ["distinción interna", "diferenciación entre configuraciones", "constitución de individualidad",
                  "aparición de relaciones de incidencia", "constitución de soporte", "aparición de extensión",
                  "emergencia dimensional"]


def test_first_collapse_gives_a_0D_support_and_the_canon_cascade_stays_without_dimension_mutant_unbounded_chain():
    """Antes del primer colapso hay una sola configuración con dos estados internos: soporte 0D (d_s = 0 en toda escala).
    El primer colapso añade una configuración incidente con la anterior. La cascada del canon, con sus 3 direcciones
    latentes, deja 4 configuraciones en cadena: conexa, pero sin rango de escala para ninguna dimensión. Mutante: una
    sucesión sin límite de etapas sí da una dimensión medible (1)."""
    zero = R.measure(R.build("sucesion", 0))
    assert zero["n_configurations"] == 1 and zero["internal_states"] == 2 and zero["n_edges"] == 0
    assert np.allclose(spectral_dimension(zero["spectrum"], np.geomspace(0.1, 100, 9)), 0.0)
    first = R.measure(R.build("sucesion", 1))
    assert first["n_configurations"] == 2 and first["n_edges"] == 1 and first["connected"]
    canon = R.measure(R.build("sucesion", R.CANON_LATENT_DIRECTIONS))
    assert canon["n_configurations"] == 4 and canon["connected"] and canon["d_s"] is None and canon["d_v"] is None
    long = R.measure(R.build("sucesion", 512))
    assert long["d_s"] == pytest.approx(1.0, abs=0.05) and long["d_v"] == pytest.approx(1.0, abs=0.05)


def test_incidence_matrix_gives_the_laplacian_and_counts_components_mutant_dropped_relation():
    """La matriz de incidencia B da el laplaciano, L = B·Bᵀ, y su rango es N − componentes. Mutante: quitar una relación
    de la cadena la parte en dos componentes, y el rango baja en uno."""
    for g in (R.build("sucesion", 6), R.build("estados_internos", 3), R.build("ramificacion", 3), R.build("red_2d", 4)):
        B = R.incidence_matrix(g["n"], g["edges"])
        m = R.measure(g)
        assert np.array_equal(B @ B.T, R.laplacian(g["n"], g["edges"]))
        assert np.linalg.matrix_rank(B) == g["n"] - m["components"] == g["n"] - 1
    cut = R.build("sucesion", 6)
    cut = {**cut, "edges": cut["edges"][:2] + cut["edges"][3:]}
    assert R.measure(cut)["components"] == 2 and np.linalg.matrix_rank(R.incidence_matrix(cut["n"], cut["edges"])) == 5


def test_succession_gives_one_stable_dimension_with_bounded_degree(S):
    """La sucesión sin límite: grado ≤ 2, diámetro ∝ N (exponente → 1), d_v y d_s → 1 y sin deriva apreciable. Es la
    única regla de los mecanismos conocidos que da una dimensión, y es 1."""
    s = S["sucesion"]
    assert max(s["max_degree"]) == 2 and s["diameter_exponents"][-1] == pytest.approx(1.0, abs=0.01)
    assert s["d_s"][-1] == pytest.approx(1.0, abs=0.05) and s["d_s_drift"] < 0.05 and s["d_v_drift"] < 0.05


def test_internal_state_space_is_abstract_not_extended_mutant_lattice_control(S):
    """El espacio de estados internos (hipercubo) no es extensión: su grado crece con N (no es local) y su diámetro solo
    crece como log N (exponente en descenso, < 0.25). Mutante: los controles de red, con grado fijo y exponentes 1/2 y
    1/3 y d_s que se acerca a 2 y a 3, sí pasan."""
    h = S["estados_internos"]
    assert h["max_degree"] == [6, 8, 9]
    assert h["diameter_exponents"][-1] < 0.25 and h["diameter_exponents"][-1] < h["diameter_exponents"][0]
    for name, d in (("red_2d", 2), ("red_3d", 3)):
        c = S[name]
        assert len(set(c["max_degree"])) == 1 and c["diameter_exponents"][-1] == pytest.approx(1.0 / d, abs=0.01)
        assert c["d_s"][-1] == pytest.approx(d, abs=0.3) and c["d_s"][-1] >= c["d_s"][-2] - 0.05   # se acerca a d con L


def test_branching_is_a_small_world_without_finite_dimension(S):
    """La ramificación (hipótesis declarada, árbol binario): grado acotado (3), pero diámetro ~ log N (exponente < 0.25
    y en descenso). No deja rango para la dimensión volumétrica."""
    t = S["ramificacion"]
    assert max(t["max_degree"]) == 3
    assert t["diameter_exponents"][-1] < 0.25 and t["diameter_exponents"][-1] < t["diameter_exponents"][0]
    assert all(v is None for v in t["d_v"])


def test_rules_symmetric_among_units_cannot_give_extension_mutant_lattice():
    """Toda regla que solo mira los estados internos y trata igual a todas las unidades (incidencia según el número de
    unidades que difieren) tiene diámetro ≤ n = log₂ N. La extensión exige romper esa simetría con una relación previa de
    vecindad entre unidades. Mutante: la red 2D (vecindad impuesta) tiene diámetro ∝ √N."""
    for ds in ((1,), (1, 2), (2, 3), (3,)):
        for n in (5, 7):
            m = R.measure(R.hamming_graph(n, ds))
            assert m["connected"] and m["diameter"] <= n
    lat = R.measure(R.build("red_2d", 24))
    assert lat["diameter"] > np.log2(lat["n_configurations"])


def test_any_rule_symmetric_among_units_has_diameter_O_log2_N_mutant_gray_order():
    """La regla simétrica más general (incidencia según el tipo del par bajo las permutaciones de las unidades) cumple la
    cota de las órbitas: distancia ≤ (w + 1)(n − w + 1) − 1 = O(log² N). Se comprueba con 60 reglas al azar (semilla
    fija) y con las de Hamming. Mutante: la sucesión en el orden del código de Gray, que distingue las unidades por un
    orden, tiene diámetro N − 1 y rompe la cota."""
    rng = random.Random(20261218)
    connected = 0
    for n in (5, 7):
        types = R.symmetric_types(n)
        for p in (0.15, 0.3, 0.5):
            for _ in range(10):
                g = R.symmetric_rule_graph(n, [t for t in types if rng.random() < p])
                assert R.max_finite_distance(g) <= R.orbit_bound(n)
                connected += R.measure(g)["connected"]
        assert R.max_finite_distance(R.hamming_graph(n, (1,))) == n <= R.orbit_bound(n)
    assert connected >= 20
    for n in (5, 7):
        gray = R.gray_succession(n)
        assert R.max_finite_distance(gray) == 2 ** n - 1 > R.orbit_bound(n)
