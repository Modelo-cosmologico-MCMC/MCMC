"""Registro de controles con mutantes (PR-0b del Plan de pruebas del 29-nov-2026).

REGLA. Un control solo cuenta si puede fallar. Cada control declara la función del repositorio que comprueba (su
objetivo, por ruta) y al menos un mutante: la misma función con un signo, un coeficiente o un término cambiado. El
control debe pasar con el original, llamarlo de verdad y fallar con cada mutante (tests/test_checks_can_fail.py). Un
control sin mutante que lo tumbe, o cuya expresión no llama a la función que dice comprobar, no entra.

Los controles de corpus (textos e importaciones del propio repositorio) siguen la misma regla: su objetivo es la
función que devuelve el corpus, y el mutante es el corpus con la línea que el control debe detectar.

Contenido de este primer lote:
  - REG-MDR-001 (manual del Consejo §29 y §36): con tensión nula las tres implementaciones de la métrica recuperan el
    fondo, no una métrica nula; y la discrepancia D1 de normalización a primer orden, registrada tal como está.
  - REG-S001-002: el nacimiento del tiempo en S₁,₀₀₁, la convención LEGACY_V32 de s_to_a (a = 1/e, z = e − 1), su
    lista blanca de importación y la separación de las dos unidades de S.
  - La precondición A > 0 del mapa de Victoria (revisión del 2-dic de H-ORIG-C4-001).
"""

from __future__ import annotations

import ast
import importlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "results", "notebooks", "__pycache__", ".venv", "venv", "build", "dist"}


@dataclass(frozen=True)
class Control:
    """Un control con su objetivo y sus mutantes. check(impl) devuelve True si el control pasa con esa implementación."""
    control_id: str
    hypothesis: str
    claim: str
    target: str                                              # «paquete.módulo.función»
    check: Callable[[Callable], bool]
    mutants: tuple                                           # ((descripción, implementación mutada), ...)


def resolve(target: str) -> Callable:
    module, _, name = target.rpartition(".")
    return getattr(importlib.import_module(module), name)


def run_check(control: Control, impl: Callable) -> bool:
    """El veredicto del control con una implementación: True si pasa. Una excepción inesperada cuenta como fallo."""
    try:
        return bool(control.check(impl))
    except Exception:
        return False


# ------------------------------------------------------------------ corpus del repositorio
def _python_files() -> list[Path]:
    return [p for p in ROOT.rglob("*.py") if not (set(p.relative_to(ROOT).parts[:-1]) & SKIP_DIRS)]


def python_corpus() -> dict:
    """{ruta relativa: texto} de los ficheros .py del repositorio (sin results/ ni cuadernos)."""
    return {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in _python_files()}


def text_corpus() -> dict:
    """docs/*.md más los .py: donde un texto o un docstring podría afirmar algo."""
    out = {str(p.relative_to(ROOT)): p.read_text(encoding="utf-8") for p in (ROOT / "docs").rglob("*.md")}
    out.update(python_corpus())
    return out


S_TO_A_WHITELIST = {"mcmc_ontology/S_map.py", "validation/jax_background.py", "scripts/run_jax_crosscheck.py",
                    "tests/test_reg_s001_002.py", "validation/controls.py"}
_NULL_METRIC = re.compile(r"la m[eé]trica se anula", re.IGNORECASE)
_QUALIFIED = re.compile(r"\bno\b[^.]{0,40}la m[eé]trica se anula|la m[eé]trica se anula[^.]{0,20}\bno\b|«la m[eé]trica se anula»",
                        re.IGNORECASE)
_PROSE_EXEMPT = {"tests/test_reg_mdr_001.py", "validation/controls.py"}


def s_to_a_importers(corpus: dict) -> set:
    """Los ficheros que importan s_to_a de mcmc_ontology.S_map, o usan S_map.s_to_a."""
    out = set()
    for path, src in corpus.items():
        try:
            tree = ast.parse(src)
        except SyntaxError:
            out.add(path)
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("S_map") and any(a.name == "s_to_a" for a in node.names):
                out.add(path)
            elif isinstance(node, ast.Attribute) and node.attr == "s_to_a" and isinstance(node.value, ast.Name) and node.value.id == "S_map":
                out.add(path)
    return out


def unqualified_null_metric(corpus: dict) -> list:
    """Líneas que afirman «la métrica se anula» sin calificar (sin negación cerca ni comillas de cita)."""
    bad = []
    for path, text in corpus.items():
        if path in _PROSE_EXEMPT:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if _NULL_METRIC.search(line) and not _QUALIFIED.search(line):
                bad.append(f"{path}:{i}")
    return bad


def _calls(node: ast.AST, name: str) -> bool:
    return any(isinstance(n, ast.Call) and ((isinstance(n.func, ast.Name) and n.func.id == name)
               or (isinstance(n.func, ast.Attribute) and n.func.attr == name)) for n in ast.walk(node))


def sums_of_the_two_s_units(corpus: dict) -> list:
    """Sumas o restas en las que un lado llama a dS_pre (unidad pregeométrica, fracción de T₀) y el otro a dS_post
    (unidad tras Florencia, fracción del depósito sellado): son unidades distintas y no se suman."""
    bad = []
    for path, src in corpus.items():
        try:
            tree = ast.parse(src)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
                sides = (node.left, node.right)
                if any(_calls(s, "dS_pre") for s in sides) and any(_calls(s, "dS_post") for s in sides):
                    bad.append(f"{path}:{node.lineno}")
    return bad


# ------------------------------------------------------------------ los controles
def _check_background(g_tt) -> bool:
    return all(g_tt(0.0, zeta=z) == -1.0 for z in (0.0, 0.5, 1.0, 7.3))


def _first_order_lapse_slope(g_tt, zeta: float = 0.5, M_Pl: float = 1.0) -> float:
    eps = 1e-6
    n = lambda phi: math.sqrt(-float(g_tt(phi, zeta=zeta, M_Pl=M_Pl)))  # noqa: E731
    return (n(eps) - n(-eps)) / (2.0 * eps)


def _check_d1_mdual(g_tt) -> bool:
    """D1: el lapso de la métrica dual es N = √(−g_tt) ≈ 1 + ζΦ/(2M_Pl); el del Ap. A.7, N = e^Φ ≈ 1 + Φ. La
    discrepancia se registra tal como está: si cambia, hay que actualizar el registro."""
    return abs(_first_order_lapse_slope(g_tt) - 0.25) < 1e-6


def _check_a7_lapse(phi_from_N) -> bool:
    return float(phi_from_N(1.0)) == 0.0 and abs(math.exp(float(phi_from_N(2.0))) - 2.0) < 1e-14


def _check_cronos_lapse(lapse) -> bool:
    return all(float(lapse(r, r)) == 1.0 for r in (1e-9, 0.3, 1.0, 17.0))


def _check_time_birth(s_to_t_rel) -> bool:
    return float(s_to_t_rel(1.001)) == 0.0 and float(s_to_t_rel(0.5)) == 0.0 and float(s_to_t_rel(2.001)) > 0.0


def _check_s4_legacy(s_to_a) -> bool:
    a4 = float(s_to_a(1.001))
    return (abs(a4 - math.exp(-1.0)) < 1e-15 and abs(float(s_to_a(1.001, S_today=40.0)) - math.exp(-1.0)) < 1e-15
            and float(s_to_a(95.0)) == 1.0 and abs((1.0 / a4 - 1.0) - (math.e - 1.0)) < 1e-12)


def _check_return_map_guard(return_map) -> bool:
    ok = abs(return_map(0.02, 1.5, delta_min=1e-4, delta_sat=0.1) - 0.03) < 1e-15
    try:
        return_map(0.02, 1.5, delta_min=1e-4, delta_sat=0.1, e_bar=-1.0)
    except ValueError:
        return ok
    return False


def _old_return_map(delta, gamma_R, *, delta_min, delta_sat, m_bar=1.0, e_bar=1.0):
    """El mapa antes de la guarda (main 69c104c): con ē < 0 devuelve δ negativo."""
    if delta < delta_min:
        return 0.0
    return float(min(gamma_R * e_bar / m_bar ** 2 * delta, delta_sat))


def _with(corpus_fn, extra: dict):
    def mutated():
        return {**corpus_fn(), **extra}
    return mutated


CONTROLS = (
    Control("REG-MDR-001/g_tt", "H-ORIG-INT-002",
            "con tensión nula la métrica dual recupera el fondo, g_tt = −1, no una métrica nula",
            "quantum.mdual_metric.g_tt", _check_background,
            (("métrica nula con tensión nula: g_tt = −ζΦ/M_Pl", lambda Phi, zeta=1.0, M_Pl=1.0: -(zeta * Phi / M_Pl)),
             ("término de fondo con coeficiente cambiado: −(2 + ζΦ/M_Pl)", lambda Phi, zeta=1.0, M_Pl=1.0: -(2.0 + zeta * Phi / M_Pl)))),
    Control("REG-MDR-001/D1", "H-ORIG-INT-002",
            "D1 registrada: a primer orden el lapso de la métrica dual es 1 + ζΦ/(2M_Pl), frente a 1 + Φ del Ap. A.7",
            "quantum.mdual_metric.g_tt", _check_d1_mdual,
            (("signo del término tensorial cambiado", lambda Phi, zeta=1.0, M_Pl=1.0: -(1.0 - zeta * Phi / M_Pl)),
             ("coeficiente doble", lambda Phi, zeta=1.0, M_Pl=1.0: -(1.0 + 2.0 * zeta * Phi / M_Pl)))),
    Control("REG-MDR-001/lapse-A7", "H-ORIG-INT-002",
            "el lapso del Ap. A.7, N = e^{Φ_ten}, vale 1 con Φ_ten = 0 (core.s_clock.phi_ten_from_lapse, su inversa)",
            "core.s_clock.phi_ten_from_lapse", _check_a7_lapse,
            (("Φ_ten = N − 1 (lapso lineal)", lambda N: N - 1.0), ("Φ_ten = ln N + 1", lambda N: math.log(N) + 1.0))),
    Control("REG-MDR-001/lapse-cronos", "H-ORIG-INT-002",
            "Ley de Cronos (Def. 6.4): con la descarga local igual a la media, N = r/r̄ = 1",
            "core.s_clock.lapse_ley_de_cronos", _check_cronos_lapse,
            (("N = r − r̄", lambda r, rbar: r - rbar), ("N = r/r̄ + 1", lambda r, rbar: r / rbar + 1.0))),
    Control("REG-S001-002/t_rel", "H-FLOR-1",
            "el tiempo nace en S₁,₀₀₁: t_rel(1.001) = 0 y no antes (Fundamentos, Axioma 6)",
            "mcmc_ontology.S_map.s_to_t_rel", _check_time_birth,
            (("nacimiento en S₃ = 1.000", lambda S, alpha=1.0, C_const=1.0, S_birth=None: max(0.0, C_const * (S - 1.000)) ** alpha),
             ("tiempo antes de Florencia", lambda S, alpha=1.0, C_const=1.0, S_birth=None: C_const * S))),
    Control("REG-S001-002/s_to_a", "H-FLOR-1",
            "convención LEGACY_V32: s_to_a(1.001) = 1/e y z = e − 1 para todo S_hoy; s_to_a(S_hoy) = 1",
            "mcmc_ontology.S_map.s_to_a", _check_s4_legacy,
            (("denominador S_hoy en lugar de S_hoy − S₄", lambda S, S_today=95.0: math.exp(-(S_today - S) / S_today)),
             ("a = 1 en S₄ (lectura del apartado computacional de 2025)", lambda S, S_today=95.0: math.exp(-(S_today - S) / (S_today - 1.001) + 1.0)))),
    Control("REG-S001-002/whitelist", "H-FLOR-1",
            "s_to_a solo se importa desde la lista blanca (validación JAX y su guion): ningún ajuste la usa",
            "validation.controls.python_corpus", lambda corpus_fn: s_to_a_importers(corpus_fn()) <= S_TO_A_WHITELIST,
            (("un ajuste que importa s_to_a", _with(python_corpus, {"cosmology/ajuste_mutante.py": "from mcmc_ontology.S_map import s_to_a\n"})),)),
    Control("REG-S001-002/units", "H-FLOR-1",
            "la unidad pregeométrica (dS_pre) y la de core/s_post_unit (dS_post) no se suman en ningún sitio",
            "validation.controls.python_corpus", lambda corpus_fn: not sums_of_the_two_s_units(corpus_fn()),
            (("una suma de las dos unidades", _with(python_corpus, {"core/mutante.py": "S = dS_pre(1, 1, 1) + dS_post(1, 1, 1)\n"})),)),
    Control("REG-MDR-001/prose", "H-ORIG-INT-002",
            "ningún texto de docs/ ni docstring afirma «la métrica se anula» sin calificar",
            "validation.controls.text_corpus", lambda corpus_fn: not unqualified_null_metric(corpus_fn()),
            (("un docstring que lo afirma", _with(text_corpus, {"docs/mutante.md": "Con tensión nula la métrica se anula.\n"})),)),
    Control("VIC/return-map-precondition", "H-VIC-1",
            "el mapa de Victoria exige A = γR·ē/m̄² > 0, como lydia_exponent: con ē = −1 falla en vez de devolver δ < 0",
            "core.victoria.return_map", _check_return_map_guard,
            (("el mapa sin la guarda (main 69c104c)", _old_return_map),)),
)



# ------------------------------------------------------------------ PR-1: reflexión dual, no-cruce y orientación
_PR1_DELTAS = (0.003, 0.01, 0.0554)


def _check_no_crossing_canon(V0fn) -> bool:
    """Con la inclinación del canon (parte impar −ηχ ≥ 0 del lado de Ep), el mínimo global está en θ ≤ 45° y V(Rp) ≤ V(p)."""
    import numpy as np

    from core import dual_reflection as D
    rng = np.random.default_rng(11)
    for d in _PR1_DELTAS:
        def V(x, y, d=d):
            return V0fn(np.sqrt(x * x + y * y), (x - y) / math.sqrt(2.0), d)
        x, y = D.e_side_points(200, 2.0 * math.sqrt(d), rng)
        if D.lemma_violation(V, x, y) > 0.0 or D.global_min_angle(V, 3.0 * math.sqrt(d), polish=False)["theta_deg"] > 45.0:
            return False
    return True


def _check_mixed_coupling(split) -> bool:
    import numpy as np
    rng = np.random.default_rng(2)
    p, q = rng.uniform(0, 1, 100), rng.uniform(0, 1, 100)
    term, sep = split(1.5, 0.01, p, q)
    return bool(np.max(np.abs(term - sep)) <= 1e-18)


def _random_pairs(seed: int, k: int):
    import numpy as np
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        n = int(rng.integers(4, 13))
        perm = np.arange(n)
        m = int(rng.integers(1, n // 2 + 1))
        idx = rng.permutation(n)[:2 * m]
        for a, b in zip(idx[:m], idx[m:]):
            perm[a], perm[b] = b, a
        P = np.eye(n)[perm]
        A, B = rng.normal(size=(n, n)), rng.normal(size=(n, n))
        A, B = 0.5 * (A + A.T), 0.5 * (B + B.T)
        out.append((perm, 0.5 * (A + P @ A @ P), 0.5 * (B - P @ B @ P), rng.uniform(0.05, 1.5), 10.0 ** rng.uniform(-1.5, 0.5)))
    return out


def _check_nonstationarity(split) -> bool:
    import numpy as np
    rng = np.random.default_rng(4)
    for perm, Hp, Xo, _, _ in _random_pairs(3, 30):
        s = rng.normal(size=len(perm))
        s = s + s[perm]
        out = split(Hp + Xo, perm, s)
        if out["identity_error"] > 1e-12 * max(1.0, out["dE2"]) or abs(math.sqrt(out["minus_norm_sq"]) - out["commutator_half"]) > 1e-12:
            return False
    return True


def _nonstationarity_without_the_split(H, R, s):
    """Mutante: Var_s calculada con H entero en vez de con su parte par."""
    from core.dual_reflection import nonstationarity_split
    out = dict(nonstationarity_split(H, R, s))
    out["var_plus"] = out["dE2"]
    out["identity_error"] = abs(out["dE2"] - out["var_plus"] - out["minus_norm_sq"])
    return out


def _check_gibbs_orientation(orient) -> bool:
    return all(orient(Hp, Xo, a, T) >= 0.0 for _, Hp, Xo, a, T in _random_pairs(5, 30))


def _check_linear_response(resp) -> bool:
    import numpy as np

    from core.dual_reflection import evolved_expectation
    sigma = np.linspace(0.0, 15.0, 31)
    for _, Hp, Xo, _, _ in _random_pairs(6, 8):
        v0 = np.linalg.eigh(Hp)[1][:, 0]
        a = 1e-5
        num = 0.5 * (evolved_expectation(Hp - a * Xo, Xo, v0, sigma) - evolved_expectation(Hp + a * Xo, Xo, v0, sigma))
        form = resp(Hp, Xo, sigma, alpha=a)
        if np.min(form) < -1e-18 or np.max(np.abs(num - form)) > 1e-6 * np.max(np.abs(form)):
            return False
    return True


def _check_monomial_peaks(peak) -> bool:
    return abs(peak(2, 1) - 35.2644) < 1e-4 and abs(peak(1, 1) - 45.0) < 1e-12 and abs(peak(1, 2) - 54.7356) < 1e-4


_C4_CACHE = {}


def _c4_state():
    if not _C4_CACHE:
        from core.dual_reflection import c4_ground_state, c4_quantum_basal
        mesh = c4_quantum_basal(90)
        _C4_CACHE["mesh"], _C4_CACHE["s"] = mesh, c4_ground_state(mesh)[1]
    return _C4_CACHE["mesh"], _C4_CACHE["s"]


def _check_c4_table(nonstat) -> bool:
    """La tabla del Basal cuántico en C4 de la revisión del 30-nov (malla de 90; la de 130 coincide a 3e-4)."""
    mesh, s = _c4_state()
    table = {0.001: (1.143e-3, 3.57e-10), 0.01: (1.140e-2, 3.57e-7), 0.0554: (6.244e-2, 6.08e-5)}
    for d, (neutral, oriented) in table.items():
        out = nonstat(mesh, s, d)
        if abs(out["dE_neutral"] / neutral - 1.0) > 1.5e-3 or abs(out["oriented_norm"] / oriented - 1.0) > 3e-3:
            return False
    return abs(out["chi2"] - 0.1278) < 3e-4


def _c4_with_delta_squared(mesh, s, delta0):
    """Mutante: la parte orientada con δ0² en vez de δ0³."""
    from core.dual_reflection import c4_nonstationarity
    out = dict(c4_nonstationarity(mesh, s, delta0))
    out["oriented_norm"] = out["oriented_norm"] / delta0
    return out


CONTROLS = CONTROLS + (
    Control("PR1/no-crossing-canon", "H-CONV-1",
            "lema de no-cruce: con la inclinación del canon el mínimo global queda en θ ≤ 45° y V(Rp) ≤ V(p) del lado de Ep",
            "core.basal.V0", _check_no_crossing_canon,
            (("inclinación con el signo cambiado", lambda rho, chi, delta0, **k: __import__("core.basal", fromlist=["V0"]).V0(rho, -chi, delta0)),)),
    Control("PR1/mixed-coupling", "H-CONV-1",
            "el acoplo mixto −gδ0²φ_Mφ_E es par: −(g/2)δ0²ρ² + gδ0²χ²",
            "core.dual_reflection.mixed_coupling_split", _check_mixed_coupling,
            (("coeficiente g/2 en el término de χ²", lambda g, d, p, q: (-g * d * d * p * q,
                                                                          -0.5 * g * d * d * (p * p + q * q) + 0.5 * g * d * d * ((p - q) ** 2 / 2))),)),
    Control("PR1/nonstationarity", "H-ORIG-1",
            "lema de no estacionariedad dual: ΔE² = Var_s(H₊) + ‖H₋|s⟩‖² y ‖H₋|s⟩‖ = ‖[H, R]|s⟩‖/2",
            "core.dual_reflection.nonstationarity_split", _check_nonstationarity,
            (("Var_s con H entero en vez de H₊", _nonstationarity_without_the_split),)),
    Control("PR1/gibbs-orientation", "H-ORIG-2",
            "teorema de orientación en equilibrio: ⟨X⟩_Θ ≥ 0 con H = H₊ − αX, α ≥ 0",
            "core.dual_reflection.gibbs_orientation", _check_gibbs_orientation,
            (("signo de α cambiado", lambda Hp, X, a, T: __import__("core.dual_reflection", fromlist=["gibbs_orientation"]).gibbs_orientation(Hp, X, -a, T)),)),
    Control("PR1/linear-response", "H-ORIG-2",
            "desde el fundamental de H₊, ⟨χ⟩(σ) = 2αΣ|χ_n0|²(1 − cos ω_nσ)/ω_n ≥ 0 a primer orden",
            "core.dual_reflection.linear_response_from_ground", _check_linear_response,
            (("sin el factor 2", lambda Hp, X, s, alpha=1.0, state=0: 0.5 * __import__("core.dual_reflection", fromlist=["x"]).linear_response_from_ground(Hp, X, s, alpha=alpha, state=state)),
             ("desde el primer excitado", lambda Hp, X, s, alpha=1.0, state=0: __import__("core.dual_reflection", fromlist=["x"]).linear_response_from_ground(Hp, X, s, alpha=alpha, state=1)))),
    Control("PR1/monomial-peaks", "H-CONV-1",
            "el pico de x^a·y^b sobre un círculo está en tan²θ = b/a: 35.264°, 45° y 54.736°",
            "core.dual_reflection.monomial_peak_angle", _check_monomial_peaks,
            (("tanθ = b/a, sin la raíz", lambda a, b: math.degrees(math.atan(b / a))),)),
    Control("PR1/c4-table", "H-ORIG-1",
            "el Basal cuántico en C4 reproduce la tabla de la revisión del 30-nov (ΔE neutra y ‖H₋|s⟩‖ = δ0³√⟨χ²⟩, ⟨χ²⟩ = 0.1278)",
            "core.dual_reflection.c4_nonstationarity", _check_c4_table,
            (("parte orientada con δ0² en vez de δ0³", _c4_with_delta_squared),)),
)

# ------------------------------------------------------------------ PR-4: leyes de pesos sin el 10 (T-CASC-1)
def _check_laws_without_the_decade(laws):
    """Los repartos de las leyes de la prueba ciega son los declarados y no cambian si cambia el λ del canon."""
    from mcmc_ontology import constants as C
    old = C.LAMBDA_DECADE
    try:
        C.LAMBDA_DECADE = 7.0
        a = laws()
        C.LAMBDA_DECADE = 13.0
        b = laws()
    finally:
        C.LAMBDA_DECADE = old

    def shares(L):
        return {k: v["shares"] for k, v in L.items()}
    chain = [x / 30.0 for x in (2, 4, 8, 16)]
    marg = [x / 12.0 for x in (6, 4, 2, 0)]
    return (shares(a) == shares(b) and a["herencia"]["shares"] is None
            and all(abs(x - y) < 1e-15 for x, y in zip(a["cadena"]["shares"], chain))
            and all(abs(x - y) < 1e-15 for x, y in zip(a["marginalidad"]["shares"], marg)))


def _laws_with_the_decade():
    """Mutante: la Cadena con la ley de escala de R6 y el λ del canon."""
    from core import cascade_weight_laws as W
    from core.enabling_cascade import scale_law_shares
    from mcmc_ontology import constants as C
    out = W.laws()
    out["cadena"] = dict(out["cadena"], shares=list(scale_law_shares(C.LAMBDA_DECADE)))
    return out


def _check_nominal_ratios(nominal_ratios):
    """Cocientes nominales: 1 + λ y λ + 1/(1 + λ) con la ley de escala (la expectativa escrita de R6); 3 y 7/3 con la Cadena."""
    from core.enabling_cascade import scale_law_shares
    for lam in (5.0, 10.0, 20.0):
        r = nominal_ratios(scale_law_shares(lam))
        if abs(r[0] - (1.0 + lam)) > 1e-12 or abs(r[1] - (lam + 1.0 / (1.0 + lam))) > 1e-12:
            return False
    r = nominal_ratios((2, 4, 8, 16))
    return abs(r[0] - 3.0) < 1e-12 and abs(r[1] - 7.0 / 3.0) < 1e-12


def _inverted_ratios(shares):
    """Mutante: cocientes al revés, c_k/c_(k+1)."""
    from core.cascade_weight_laws import nominal_ratios
    return [1.0 / x for x in nominal_ratios(shares)]


CONTROLS = CONTROLS + (
    Control("PR4/laws-without-the-decade", "H-CASC-1",
            "las leyes de la prueba ciega de λ dan los repartos declarados, (2, 4, 8, 16) y (6, 4, 2, 0), sin el λ del canon",
            "core.cascade_weight_laws.laws", _check_laws_without_the_decade,
            (("la Cadena con la ley de escala y λ = 10", _laws_with_the_decade),)),
    Control("PR4/nominal-ratios", "H-CASC-1",
            "los cocientes nominales de un reparto son 1 + s1/s0 y 1 + s2/(s0 + s1): 1 + λ y λ + 1/(1 + λ) con la ley de escala",
            "core.cascade_weight_laws.nominal_ratios", _check_nominal_ratios,
            (("cocientes invertidos", _inverted_ratios),)),
)

# ------------------------------------------------------------------ PR-2: rutas de cruce (T-CONV-2)
def _check_first_crossing(first_up_crossing):
    """El detector da el cruce de θ_imp en S_diag, el PRIMER cruce hacia arriba de un perfil que sube y vuelve, y nada
    en un perfil que no llega a la diagonal."""
    import numpy as np

    from core.crossing_routes import theta_imposed
    S = np.linspace(0.0, 1.2, 12001)
    th = 0.9 * np.sin(math.pi * S / 1.2)
    want = 1.2 / math.pi * math.asin(math.pi / 4 / 0.9)
    return (abs(first_up_crossing(S, theta_imposed(S, 1.0)) - 1.0) < 1e-6 and abs(first_up_crossing(S, th) - want) < 1e-6
            and first_up_crossing(S, 0.5 * np.ones_like(S)) is None)


def _last_crossing(S, theta, level=math.pi / 4):
    """Mutante: el último cruce, en cualquier sentido."""
    from core.crossing_routes import crossings
    cr = crossings(S, theta, level)
    return cr[-1]["S"] if cr else None


def _synthetic_routes():
    grid = [0.003, 0.01, 0.0554]
    rules = {"S_window": [0.95, 1.05], "tol_identity": 1e-6, "T0_rel_tol": 0.10, "scale_grid": [1.0, 2.0]}

    def row(d, s, S_up):
        return {"delta0": d, "scale": s, "crossed": S_up is not None, "S_first_up": S_up, "identity_max_abs_diff": 1e-12,
                "theta_nuc": 0.0, "T0_over_law": 1.0, "finished": True, "diverged": False}
    two = {0.003: 1.0, 0.01: 2.0, 0.0554: 1.0}
    return grid, rules, {"two_scales": [row(d, s, 1.0 if s == two[d] else 0.8) for d in grid for s in (1.0, 2.0)],
                         "one_scale": [row(d, s, 1.0 if s == 2.0 else 0.8) for d in grid for s in (1.0, 2.0)],
                         "none": [row(d, s, None) for d in grid for s in (1.0, 2.0)]}


def _check_arm_letter(arm_letter):
    """Regla de un brazo: A solo con una escala común a los tres δ₀; dos escalas, B; sin cruce, C."""
    grid, rules, cases = _synthetic_routes()
    return (arm_letter(cases["one_scale"], rules, grid)["letter"] == "A"
            and arm_letter(cases["two_scales"], rules, grid)["letter"] == "B"
            and arm_letter(cases["none"], rules, grid)["letter"] == "C")


def _letter_without_common_scale(rows, rules, grid):
    """Mutante: A si la ventana se alcanza en cada δ₀, aunque sea con valores distintos de la escala."""
    from core.crossing_routes import arm_letter
    L = arm_letter(rows, rules, grid)
    if L["letter"] == "B" and all(L.get("in_window_by_delta0", {}).get(d) for d in grid):
        return dict(L, letter="A")
    return L


CONTROLS = CONTROLS + (
    Control("PR2/first-crossing", "H-CONV-1",
            "el detector de cruces da S_diag en θ_imp (brazo d) y el primer cruce hacia arriba de un cruce transitorio",
            "core.crossing_routes.first_up_crossing", _check_first_crossing,
            (("el último cruce, en cualquier sentido", _last_crossing),)),
    Control("PR2/arm-letter", "H-CONV-1",
            "la letra A de un brazo exige un solo valor de su escala para los tres δ₀; con dos escalas es B",
            "core.crossing_routes.arm_letter", _check_arm_letter,
            (("A con un valor distinto por δ₀", _letter_without_common_scale),)),
)


# ------------------------------------------------------------------ R8-B: el factor de primer orden de l_A (selección del 5-dic)
R8B_CHECK = ROOT / "results" / "2026-11-14_ecv_mcv_conversion" / "alternativas_puerta_cmb" / "cmb_first_order_vs_camb.json"


def _r8b_background(r: dict):
    from cosmology import ecv_mcv_background as B
    Om = r["omega_m"] / r["h"] ** 2
    if (r["w0"], r["wa"]) == (-1.0, 0.0):
        return B.solve_background(Om, r["h"], r["omega_b"], B.no_conversion())
    return B.cpl_background(Om, r["h"], r["omega_b"], r["w0"], r["wa"])


def _converting_background():
    """Un fondo con conversión (q constante, c = 0.05) en el ancla: su materia temprana se aparta de la de hoy."""
    import numpy as np

    from cosmology import ecv_mcv_inference as I
    a = I.PLANCK_ANCHOR
    return I.ShapeModel("conversión constante", [lambda z: np.ones_like(z)]).background(
        np.array([a["omega_m"] / a["h"] ** 2, a["h"], a["omega_b"], 0.05]))


def _check_r8b_lA(theory_blocks) -> bool:
    """theory_blocks da, en puntos de la validación de R8-B, la l_A corregida que se comparó con CAMB (a 1e-12 y dentro de
    la tolerancia declarada), y en un fondo con conversión aplica el factor a la materia temprana."""
    import json

    from cosmology import ecv_mcv_inference as I
    d = json.loads(R8B_CHECK.read_text(encoding="utf-8"))
    design = I.synthetic_design(seed=1)
    k_l, sig, tol = d["anchor_ratio_code_over_camb"]["l_A"], I.CMB_OBS["l_A"][1], d["declared_before"]["tolerance_sigma"]
    for r in d["points"]["V1"][:8] + d["points"]["V2"]:
        lA = theory_blocks(_r8b_background(r), design)["cmb"][1]
        if abs(lA / r["l_A_code_first_order"] - 1.0) > 1e-12 or abs(lA - k_l * r["l_A_camb"]) / sig > tol:
            return False
    bg = _converting_background()
    want = I.cmb_calibration()["l_A"] * I.cmb_first_order_factor(bg.omega_m_early, bg.omega_b) * I._cmb_raw(bg)[1]
    return abs(theory_blocks(bg, design)["cmb"][1] / want - 1.0) < 1e-12


def _r8b_mutant(scale):
    """Un mutante de theory_blocks: la l_A del instrumento multiplicada por scale(bg)."""
    def blocks(bg, design):
        import numpy as np

        from cosmology import ecv_mcv_inference as I
        out = I.theory_blocks(bg, design)
        cmb = np.array(out["cmb"], dtype=float)
        cmb[1] *= scale(bg)
        return {**out, "cmb": cmb}
    return blocks


def _without_r8b(bg):
    from cosmology import ecv_mcv_inference as I
    return 1.0 / I.cmb_first_order_factor(bg.omega_m_early, bg.omega_b)


def _with_todays_matter(bg):
    from cosmology import ecv_mcv_inference as I
    return I.cmb_first_order_factor(bg.Omega_m * bg.h ** 2, bg.omega_b) / I.cmb_first_order_factor(bg.omega_m_early, bg.omega_b)


def _with_flipped_a_b(bg):
    from cosmology import ecv_mcv_inference as I
    c = I.CMB_FIRST_ORDER
    flipped = 1.0 - c["a_b"] * (bg.omega_b - c["omega_b_anchor"]) + c["a_m"] * (bg.omega_m_early - c["omega_m_anchor"])
    return flipped / I.cmb_first_order_factor(bg.omega_m_early, bg.omega_b)


CONTROLS = CONTROLS + (
    Control("R8B/first-order-lA", "H-DARK-1",
            "el instrumento de R8 lleva el factor de primer orden de l_A seleccionado el 5-dic: reproduce la l_A comparada con "
            "CAMB en la validación de R8-B y lo aplica a la materia temprana, no a la de hoy",
            "cosmology.ecv_mcv_inference.theory_blocks", _check_r8b_lA,
            (("el instrumento anterior, sin el factor", _r8b_mutant(_without_r8b)),
             ("el factor con la materia de hoy", _r8b_mutant(_with_todays_matter)),
             ("el signo de a_b invertido", _r8b_mutant(_with_flipped_a_b)))),
)

__all__ =["CONTROLS", "Control", "S_TO_A_WHITELIST", "python_corpus", "resolve", "run_check", "s_to_a_importers",
           "sums_of_the_two_s_units", "text_corpus", "unqualified_null_metric"]
