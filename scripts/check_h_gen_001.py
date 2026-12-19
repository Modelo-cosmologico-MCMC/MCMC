#!/usr/bin/env python
"""Valida el mapa de subexpedientes de H-GEN-001 (docs/h_gen_001_mapa.yaml) y genera su vista.

H-GEN-001, «Génesis energética del soporte dimensional», lo abre el acta del autor del 19-dic, §6.

Comprobaciones:
  1. Los subexpedientes son los diez del acta, H-GEN-001A–J, con sus nombres literales y en su orden; los nombres y la
     pregunta del expediente están en el acta (docs/decisiones_autor_2026-12-19.md).
  2. Cada hipótesis citada existe en docs/hypotheses_registry.yaml. Cada decisión citada sigue pendiente en alguna de
     esas hipótesis.
  3. Cada eslabón citado existe en docs/h_bridge_001_mapa.yaml. Cada sección del acta está entre la 1 y la 13.
  4. Cada ruta de mecanismo o de fuente histórica existe.
  5. Cada estado es del vocabulario del expediente, y cada subexpediente dice qué hay, qué falta y su primer paso.

El guion no cambia ningún estado del registro ni ninguna prueba congelada.

Uso:
  python scripts/check_h_gen_001.py           valida el mapa y escribe docs/h_gen_001_mapa.md
  python scripts/check_h_gen_001.py --check   valida el mapa y comprueba que la vista no diverge; sale con 1 si falla
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MAP = ROOT / "docs" / "h_gen_001_mapa.yaml"
VIEW = ROOT / "docs" / "h_gen_001_mapa.md"
ACTA = ROOT / "docs" / "decisiones_autor_2026-12-19.md"
STATES = ("mecanismo-parcial", "solo-cronologia", "sin-formular")
SUBEXPEDIENTES = {   # acta del 19-dic, §6, literal
    "H-GEN-001A": "Autoatracción y concentración central", "H-GEN-001B": "Polarización y colisiones PP/AP",
    "H-GEN-001C": "Balance energético y transformación", "H-GEN-001D": "Creación y sellado simultáneos",
    "H-GEN-001E": "Extensión de V1D", "H-GEN-001F": "Propagación y sello de c",
    "H-GEN-001G": "Saturación y apertura dimensional", "H-GEN-001H": "Giro, rotación y evolución de V2D",
    "H-GEN-001I": "Emergencia de V3D", "H-GEN-001J": "Condiciones iniciales del Big Bang"}
TEXT_FIELDS = ("exists", "missing", "first_step")
LIST_FIELDS = ("acta", "bridge_links", "hypotheses", "author_decisions", "mechanisms", "history")
REQUIRED = ("id", "name", "status", *LIST_FIELDS, *TEXT_FIELDS)


def load(path: Path = MAP) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _plain(text: str) -> str:
    """El acta sin las marcas de cita (> y > >) y con las líneas unidas, para buscar en ella frases partidas."""
    lines = []
    for line in text.splitlines():
        s = line.lstrip()
        while s.startswith(">"):
            s = s[1:].lstrip()
        lines.append(s)
    return " ".join(" ".join(lines).split())


def validate(m: dict, root: Path = ROOT) -> list[str]:
    """Los errores del mapa frente al repositorio en root; lista vacía si es válido."""
    reg = yaml.safe_load((root / "docs" / "hypotheses_registry.yaml").read_text(encoding="utf-8"))
    hyps = {h["hypothesis_id"]: h for h in reg["hypotheses"]}
    decisions = set(reg.get("pending_author_decisions") or {})
    bridge = {lk["id"] for lk in yaml.safe_load((root / "docs" / "h_bridge_001_mapa.yaml").read_text(encoding="utf-8"))["links"]}
    acta = _plain((root / "docs" / "decisiones_autor_2026-12-19.md").read_text(encoding="utf-8"))
    errs = []
    subs = m.get("subexpedientes") or []
    if [s.get("id") for s in subs] != list(SUBEXPEDIENTES):
        errs.append(f"los subexpedientes no son los diez del acta en su orden: {[s.get('id') for s in subs]}")
    if m.get("question", "") not in acta:
        errs.append("la pregunta del expediente no es la del acta")
    for s in subs:
        sid = s.get("id", "?")
        absent = [k for k in REQUIRED if k not in s]
        if absent:
            errs.append(f"{sid}: faltan los campos {absent}")
            continue
        if SUBEXPEDIENTES.get(sid) != s["name"]:
            errs.append(f"{sid}: el nombre «{s['name']}» no es el del acta")
        elif f"| {sid} | {s['name']} |" not in acta:
            errs.append(f"{sid}: el nombre no aparece en la tabla del acta")
        if s["status"] not in STATES:
            errs.append(f"{sid}: estado «{s['status']}» fuera del vocabulario {STATES}")
        for k in LIST_FIELDS:
            if not isinstance(s[k], list):
                errs.append(f"{sid}: «{k}» debe ser una lista")
        for n in s["acta"]:
            if not (isinstance(n, int) and 1 <= n <= 13):
                errs.append(f"{sid}: sección del acta {n} fuera de 1–13")
        for e in s["bridge_links"]:
            if e not in bridge:
                errs.append(f"{sid}: eslabón desconocido {e}")
        for h in s["hypotheses"]:
            if h not in hyps:
                errs.append(f"{sid}: hipótesis desconocida {h}")
        known = [hyps[h] for h in s["hypotheses"] if h in hyps]
        for d in s["author_decisions"]:
            if d not in decisions:
                errs.append(f"{sid}: decisión desconocida {d}")
            elif not any(d in h.get("pending_author_decisions", []) for h in known):
                errs.append(f"{sid}: la decisión {d} no está pendiente en {s['hypotheses']}")
        if not s["mechanisms"] and not s["history"]:
            errs.append(f"{sid}: sin mecanismo ni fuente histórica en el repositorio")
        for p in s["mechanisms"] + s["history"]:
            if not (root / p).exists():
                errs.append(f"{sid}: no existe {p}")
        for k in TEXT_FIELDS:
            if not str(s[k] or "").strip():
                errs.append(f"{sid}: el campo «{k}» está vacío")
    return errs


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def render(m: dict) -> str:
    L = ["# H-GEN-001 — mapa de subexpedientes", "",
         "Vista generada de `docs/h_gen_001_mapa.yaml` por `scripts/check_h_gen_001.py`; no se edita a mano. Un test exige",
         "que coincida con la regenerada y que el mapa sea válido frente a los registros. Los estados son de este expediente",
         "y no cambian ninguno del registro de hipótesis.", "",
         f"Commit de referencia: `{m['base_commit']}`.", "",
         f"**Pregunta (acta del 19-dic, §6).** {m['question']}", "",
         "| subexpediente | investigación | estado | acta | eslabones | hipótesis | decisiones |",
         "|---|---|---|---|---|---|---|"]
    for s in m["subexpedientes"]:
        L.append(f"| {s['id']} | {s['name']} | {s['status']} | {', '.join(f'§{n}' for n in s['acta'])} | "
                 f"{', '.join(s['bridge_links']) or '—'} | {', '.join(s['hypotheses']) or '—'} | "
                 f"{', '.join(s['author_decisions']) or '—'} |")
    count = {st: [s["id"][-1] for s in m["subexpedientes"] if s["status"] == st] for st in STATES}
    L += ["", "**Por estado:** " + "; ".join(f"{st}: {', '.join(v) or '—'}" for st, v in count.items()) + ".", ""]
    for s in m["subexpedientes"]:
        L += [f"## {s['id']} · {s['name']}", "",
              f"- **Lo que hay.** {_cap(s['exists'])}.",
              f"- **Lo que falta.** {_cap(s['missing'])}.",
              f"- **Primer paso.** {_cap(s['first_step'])}.",
              "- **Mecanismos.** " + (", ".join(f"`{p}`" for p in s["mechanisms"]) or "—") + ".",
              "- **Fuentes históricas.** " + (", ".join(f"`{p}`" for p in s["history"]) or "—") + ".", ""]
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
            print("ERROR: la vista docs/h_gen_001_mapa.md no coincide con la regenerada")
            return 1
    elif not errs:
        VIEW.write_text(view, encoding="utf-8")
    if errs:
        return 1
    print(f"mapa válido: {len(m['subexpedientes'])} subexpedientes" + ("" if args.check else f"; vista escrita en {VIEW.relative_to(ROOT)}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
