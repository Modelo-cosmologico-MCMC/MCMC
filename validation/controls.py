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


__all__ = ["CONTROLS", "Control", "S_TO_A_WHITELIST", "python_corpus", "resolve", "run_check", "s_to_a_importers",
           "sums_of_the_two_s_units", "text_corpus", "unqualified_null_metric"]
