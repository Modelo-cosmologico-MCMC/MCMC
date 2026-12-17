#!/usr/bin/env python
"""Valida el mapa de eslabones de H-BRIDGE-001 (docs/h_bridge_001_mapa.yaml) y genera su vista.

Comprobaciones:
  1. Los eslabones forman la cadena N0 → … → N10 sin huecos ni repeticiones, y el retorno de Victoria vuelve a N0.
  2. Cada hipótesis citada existe en docs/hypotheses_registry.yaml. Cada prueba es una de las de esas hipótesis. Cada
     decisión citada sigue pendiente en alguna de ellas.
  3. Cada fila de claims citada existe en docs/claims_registry.yaml con el estado que el mapa le atribuye.
  4. Cada ruta de evidencia existe.
  5. Cada estado es del vocabulario del expediente, y cada eslabón dice qué está establecido, qué falta, cuál es el
     paso siguiente y cómo se refutaría.

Si el registro cambia (una decisión resuelta, una fila que cambia de estado), la validación falla hasta actualizar el
mapa. El guion no cambia ningún estado del registro.

Uso:
  python scripts/check_h_bridge_001.py           valida el mapa y escribe docs/h_bridge_001_mapa.md
  python scripts/check_h_bridge_001.py --check   valida el mapa y comprueba que la vista no diverge; sale con 1 si falla
"""

from __future__ import annotations

import argparse
import sys
from itertools import pairwise
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MAP = ROOT / "docs" / "h_bridge_001_mapa.yaml"
VIEW = ROOT / "docs" / "h_bridge_001_mapa.md"
STATES = ("derivado-bajo-hipotesis", "condicional", "incompleto", "contrastado")
SUBEXPEDIENTES = {   # acta del 17-dic, §2, literal
    "H-BRIDGE-001A": "Unidad dual y necesidad de imperfección", "H-BRIDGE-001B": "Inestabilidad y salida de S₀",
    "H-BRIDGE-001C": "Irreversibilidad y memoria intrínseca", "H-BRIDGE-001D": "Constitución del soporte 0D",
    "H-BRIDGE-001E": "Emergencia de libertades dimensionales", "H-BRIDGE-001F": "Cascada y origen de λ",
    "H-BRIDGE-001G": "Conversión Mp → Ep", "H-BRIDGE-001H": "Florencia y cambio de signatura",
    "H-BRIDGE-001I": "Emergencia del tiempo y Cronos", "H-BRIDGE-001J": "Conexión con Victoria"}
AUTHOR_PRIORITY = ["E4", "E6", "E7"]
TEXT_FIELDS = ("question", "established", "missing", "next", "refutation")
REQUIRED = ("id", "from", "to", "status", "hypotheses", "tests", "claims", "author_decisions", "evidence", "open_prs",
            *TEXT_FIELDS)


def load(path: Path = MAP) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _registries(root: Path) -> tuple[dict, dict, set]:
    reg = yaml.safe_load((root / "docs" / "hypotheses_registry.yaml").read_text(encoding="utf-8"))
    claims = yaml.safe_load((root / "docs" / "claims_registry.yaml").read_text(encoding="utf-8"))["claims"]
    return ({h["hypothesis_id"]: h for h in reg["hypotheses"]}, {c["claim_id"]: c for c in claims},
            set(reg.get("pending_author_decisions") or {}))


def validate(m: dict, root: Path = ROOT) -> list[str]:
    """Los errores del mapa frente al repositorio en root; lista vacía si es válido."""
    hyps, claims, decisions = _registries(root)
    errs = []
    nodes = [n["id"] for n in m.get("nodes", [])]
    if len(nodes) < 2 or len(set(nodes)) != len(nodes):
        errs.append(f"los nodos deben ser al menos dos y distintos: {nodes}")
    links = m.get("links", [])
    ids = [lk.get("id") for lk in links]
    if len(set(ids)) != len(ids):
        errs.append(f"eslabones repetidos: {ids}")
    expected = list(pairwise(nodes)) + ([(nodes[-1], nodes[0])] if nodes else [])
    got = [(lk.get("from"), lk.get("to")) for lk in links]
    if got != expected:
        errs.append(f"la cadena no es {' → '.join(nodes)} → {nodes[0] if nodes else '?'}: {got}")
    for lk in links:
        lid = lk.get("id", "?")
        absent = [k for k in REQUIRED if k not in lk]
        if absent:
            errs.append(f"{lid}: faltan los campos {absent}")
            continue
        if lk["status"] not in STATES:
            errs.append(f"{lid}: estado «{lk['status']}» fuera del vocabulario {STATES}")
        for h in lk["hypotheses"]:
            if h not in hyps:
                errs.append(f"{lid}: hipótesis desconocida {h}")
        known = [hyps[h] for h in lk["hypotheses"] if h in hyps]
        tests = {t["test_id"] for h in known for t in h["tests"]}
        for t in lk["tests"]:
            if t not in tests:
                errs.append(f"{lid}: la prueba {t} no es de {lk['hypotheses']}")
        for d in lk["author_decisions"]:
            if d not in decisions:
                errs.append(f"{lid}: decisión desconocida {d}")
            elif not any(d in h.get("pending_author_decisions", []) for h in known):
                errs.append(f"{lid}: la decisión {d} ya no está pendiente en {lk['hypotheses']}: actualiza el mapa")
        for cid, status in (lk["claims"] or {}).items():
            if cid not in claims:
                errs.append(f"{lid}: fila de claims desconocida {cid}")
            elif claims[cid]["status"] != status:
                errs.append(f"{lid}: la fila {cid} está en «{claims[cid]['status']}», no en «{status}»: actualiza el mapa")
        if not lk["evidence"]:
            errs.append(f"{lid}: sin rutas de evidencia")
        for p in lk["evidence"]:
            if not (root / p).exists():
                errs.append(f"{lid}: no existe {p}")
        for k in TEXT_FIELDS:
            if not str(lk[k] or "").strip():
                errs.append(f"{lid}: el campo «{k}» está vacío")
    errs += _subexpediente_errors(m)
    return errs


def _subexpediente_errors(m: dict) -> list[str]:
    """Los subexpedientes del autor (acta del 17-dic, §2): A–J con sus nombres literales; cada eslabón citado existe;
    todo eslabón queda cubierto o declarado fuera; las prioridades del autor están entre los eslabones incompletos."""
    errs = []
    links = {lk.get("id"): lk for lk in m.get("links", [])}
    subs = m.get("subexpedientes") or []
    got = {s.get("id"): s.get("name") for s in subs}
    if got != SUBEXPEDIENTES:
        errs.append(f"los subexpedientes no son los del acta del 17-dic: {sorted(set(got) ^ set(SUBEXPEDIENTES)) or 'nombres distintos'}")
    covered = set()
    for s in subs:
        for e in s.get("links", []):
            if e not in links:
                errs.append(f"{s.get('id')}: eslabón desconocido {e}")
            covered.add(e)
    outside = set((m.get("outside_subexpedientes") or {}))
    for e in links:
        if e not in covered and e not in outside:
            errs.append(f"{e}: ni lo cubre un subexpediente ni se declara fuera")
    if m.get("author_priority") != AUTHOR_PRIORITY:
        errs.append(f"las prioridades no son las del autor {AUTHOR_PRIORITY}")
    for e in m.get("author_priority") or []:
        if e in links and links[e].get("status") != "incompleto":
            errs.append(f"{e}: prioridad del autor que el mapa no marca como incompleto")
    return errs


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def render(m: dict) -> str:
    names = {n["id"]: n["name"] for n in m["nodes"]}
    L = ["# H-BRIDGE-001 — mapa de eslabones", "",
         "Vista generada de `docs/h_bridge_001_mapa.yaml` por `scripts/check_h_bridge_001.py`; no se edita a mano. Un test",
         "exige que coincida con la regenerada y que el mapa sea válido frente a los registros. Los estados son de este",
         "expediente y no cambian ninguno del registro de hipótesis.", "",
         f"Commit de referencia: `{m['base_commit']}`.", "",
         "| eslabón | de → a | estado | hipótesis | pruebas | decisiones pendientes | PR abiertas |", "|---|---|---|---|---|---|---|"]
    for lk in m["links"]:
        L.append(f"| {lk['id']} | {names[lk['from']]} → {names[lk['to']]} | {lk['status']} | "
                 f"{', '.join(lk['hypotheses']) or '—'} | {', '.join(lk['tests']) or '—'} | "
                 f"{', '.join(lk['author_decisions']) or '—'} | {'; '.join(lk['open_prs']) or '—'} |")
    count = {s: [lk["id"] for lk in m["links"] if lk["status"] == s] for s in STATES}
    L += ["", "**Por estado:** " + "; ".join(f"{s}: {', '.join(v) or '—'}" for s, v in count.items()) + ".", ""]
    by_link = {e: s for s in m.get("subexpedientes", []) for e in s["links"]}
    L += ["## Subexpedientes del autor y eslabones", "",
          "Nombres literales del acta del 17-dic (§2); la correspondencia es de este expediente. Prioridad del autor: "
          + ", ".join(m.get("author_priority", [])) + ".", "",
          "| subexpediente | investigación | eslabón | paso | estado |", "|---|---|---|---|---|"]
    for lk in m["links"]:
        s = by_link.get(lk["id"])
        if s:
            L.append(f"| {s['id']} | {s['name']} | {lk['id']} | {names[lk['from']]} → {names[lk['to']]} | {lk['status']} |")
        else:
            L.append(f"| — (fuera) | {m['outside_subexpedientes'][lk['id']]} | {lk['id']} | {names[lk['from']]} → "
                     f"{names[lk['to']]} | {lk['status']} |")
    L.append("")
    blocks = {}
    for lk in m["links"]:
        for d in lk["author_decisions"]:
            blocks.setdefault(d, []).append(lk["id"])
    L += ["**Decisiones pendientes del autor y eslabones que condicionan:** "
          + "; ".join(f"{d} → {', '.join(v)}" for d, v in sorted(blocks.items())) + ".", ""]
    for lk in m["links"]:
        claims = ", ".join(f"`{c}` ({s})" for c, s in (lk["claims"] or {}).items()) or "—"
        L += [f"## {lk['id']} · {names[lk['from']]} → {names[lk['to']]}", "",
              f"**Pregunta.** {lk['question']}", "",
              f"- **Establecido.** {_cap(lk['established'])}.",
              f"- **Falta.** {_cap(lk['missing'])}.",
              f"- **Paso siguiente.** {_cap(lk['next'])}.",
              f"- **Refutación.** {_cap(lk['refutation'])}.",
              f"- **Filas de claims.** {claims}.",
              "- **Evidencia.** " + ", ".join(f"`{p}`" for p in lk["evidence"]) + ".", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    m = load()
    errs = validate(m)
    for e in errs:
        print("ERROR:", e)
    view = render(m)
    if args.check:
        if VIEW.read_text(encoding="utf-8") != view:
            print("ERROR: la vista docs/h_bridge_001_mapa.md no coincide con la regenerada")
            return 1
    elif not errs:
        VIEW.write_text(view, encoding="utf-8")
        print(f"mapa válido: {len(m['links'])} eslabones; vista escrita en {VIEW.relative_to(ROOT)}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
