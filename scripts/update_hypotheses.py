#!/usr/bin/env python
"""El registro de hipótesis (PR-0a del Plan de pruebas del 29-nov-2026): valida docs/hypotheses_registry.yaml, PROPONE
los cambios de estado que piden las letras de results/*/analysis.json y regenera la vista docs/matriz_hipotesis.md.

    python scripts/update_hypotheses.py            # valida y propone (no escribe nada en el registro)
    python scripts/update_hypotheses.py --matrix   # regenera docs/matriz_hipotesis.md
    python scripts/update_hypotheses.py --json     # las propuestas en JSON, para adjuntarlas a un PR

Reglas (las del plan):
  - Una letra solo toca las dimensiones que su preinscripción declara: el campo `dimensions` de la prueba en el registro,
    con sus efectos en `letter_effects`.
  - La dimensión ontológica nunca la cambia una letra: solo un acta docs/decisiones_autor_*.md citada por su sha256.
  - Un B o un INDETERMINADO no cambia ningún estado: deja una entrada en history. Una letra sin efectos declarados
    (por ejemplo, una A no ciega) tampoco.
El autor o la sesión aceptan las propuestas en un commit aparte, editando el registro a mano.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = ROOT / "docs" / "hypotheses_registry.yaml"
CLAIMS = ROOT / "docs" / "claims_registry.yaml"
MATRIX = ROOT / "docs" / "matriz_hipotesis.md"
DIMENSIONS = ("ontologia", "matematica", "fisica", "computacion", "empiria")
LETTERS = ("A", "B", "C", "INDETERMINADO")
REQUIRED = ("hypothesis_id", "title", "author_text", "author_text_ref", "technical_form", "axioms", "status", "tests",
            "claims", "pending_author_decisions", "reopen_condition", "history")


def load_registry(path: Path = REGISTRY) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _status_errors(where: str, status: dict, vocab: dict) -> list:
    errs = []
    if set(status) != set(DIMENSIONS):
        errs.append(f"{where}: las dimensiones deben ser exactamente {DIMENSIONS}")
    for dim, cell in status.items():
        if not isinstance(cell, dict) or "estado" not in cell or not str(cell.get("detalle", "")).strip():
            errs.append(f"{where}.{dim}: cada celda lleva «estado» y «detalle»")
        elif cell["estado"] not in vocab.get(dim, []):
            errs.append(f"{where}.{dim}: «{cell['estado']}» fuera del vocabulario")
    return errs


def vocabulary_usage(reg: dict) -> dict:
    """Las celdas de estado que usan cada término, por dimensión: {dim: {término: [«H-…» o «H-….componente»]}}."""
    out = {d: {} for d in DIMENSIONS}
    for h in reg.get("hypotheses", []):
        hid = h.get("hypothesis_id", "?")
        cells = [(hid, h.get("status") or {})] + [(f"{hid}.{n}", c.get("status") or {}) for n, c in (h.get("components") or {}).items()]
        for where, status in cells:
            for dim, cell in status.items():
                if isinstance(cell, dict):
                    out.setdefault(dim, {}).setdefault(cell.get("estado"), []).append(where)
    return out


def _vocabulary_doc_errors(reg: dict) -> list:
    """La documentación de las extensiones de vocabulario (orden del 5-dic, punto 1): todo término fuera de la base está
    documentado como extensión, y las celdas que se declaran para cada extensión son las que la usan en el registro."""
    base, ext = reg.get("vocabulary_base"), reg.get("vocabulary_extensions")
    if base is None and ext is None:
        return []
    base, ext, vocab, usage, errs = base or {}, ext or {}, reg.get("vocabulary", {}), vocabulary_usage(reg), []
    for dim in DIMENSIONS:
        b, e, v = list(base.get(dim, [])), dict(ext.get(dim) or {}), list(vocab.get(dim, []))
        if not set(b) <= set(v):
            errs.append(f"vocabulary_base.{dim}: términos fuera del vocabulario {sorted(set(b) - set(v))}")
        undocumented = [t for t in v if t not in b and t not in e]
        if undocumented:
            errs.append(f"vocabulary_extensions.{dim}: extensiones sin documentar {undocumented}")
        for term, doc in e.items():
            if term in b or term not in v:
                errs.append(f"vocabulary_extensions.{dim}: «{term}» no es una extensión del vocabulario")
            elif sorted((doc or {}).get("used_by", [])) != sorted(usage[dim].get(term, [])):
                errs.append(f"vocabulary_extensions.{dim}.{term}: used_by no coincide con el registro "
                            f"({sorted(usage[dim].get(term, []))})")
    return errs


MANUAL_RELATIONS = ("igual", "el §24 añade una condición", "el registro añade un matiz", "palabra distinta",
                    "sin correspondencia automática")
NO_CORRESPONDENCE = "sin correspondencia automática"


def _manual_correspondence_errors(reg: dict, root: Path = ROOT) -> list:
    """La correspondencia del vocabulario con los estados del §24 del manual v0.7: una entrada por término del registro;
    cada estado citado es del §24 y está en su transcripción; «sin correspondencia automática», y solo ella, no apunta a
    ningún estado; y todo estado del §24 tiene algún término del registro que le corresponde. No cambia ningún estado."""
    m = reg.get("vocabulary_manual_v07") or {}
    if not m.get("available"):
        return []
    errs, vocab = [], reg.get("vocabulary", {})
    states, corr = m.get("states") or {}, m.get("correspondence") or {}
    src = root / str(m.get("source", ""))
    text = src.read_text(encoding="utf-8").lower() if src.is_file() else ""
    if not text:
        errs.append(f"vocabulary_manual_v07: no existe la transcripción del §24 ({m.get('source')})")
    for dim in DIMENSIONS:
        st, c, v = list(states.get(dim, [])), dict(corr.get(dim) or {}), list(vocab.get(dim, []))
        errs += [f"vocabulary_manual_v07.states.{dim}: «{x}» no está en {m.get('source')}" for x in st if text and x.lower() not in text]
        if sorted(c) != sorted(v):
            errs.append(f"vocabulary_manual_v07.correspondence.{dim}: no cubre exactamente el vocabulario "
                        f"({sorted(set(v) ^ set(c))})")
        for term, e in c.items():
            rel, target = (e or {}).get("relacion"), (e or {}).get("manual")
            if rel not in MANUAL_RELATIONS:
                errs.append(f"vocabulary_manual_v07.correspondence.{dim}.{term}: relación «{rel}» desconocida")
            elif (target is None) != (rel == NO_CORRESPONDENCE):
                errs.append(f"vocabulary_manual_v07.correspondence.{dim}.{term}: el estado del §24 y la relación no casan")
            elif target is not None and target not in st:
                errs.append(f"vocabulary_manual_v07.correspondence.{dim}.{term}: «{target}» no es un estado del §24")
        orphans = [x for x in st if x not in {(e or {}).get("manual") for e in c.values()}]
        if orphans:
            errs.append(f"vocabulary_manual_v07.{dim}: estados del §24 sin término del registro {orphans}")
    return errs


def cells_without_manual_correspondence(reg: dict) -> list:
    """Las celdas de estado cuyo término no tiene correspondencia automática en el §24: [(celda, dimensión, término)]."""
    m = reg.get("vocabulary_manual_v07") or {}
    if not m.get("available"):
        return []
    usage = vocabulary_usage(reg)
    return [(where, dim, term) for dim in DIMENSIONS for term, e in ((m.get("correspondence") or {}).get(dim) or {}).items()
            if (e or {}).get("manual") is None for where in usage[dim].get(term, [])]


def validate(reg: dict, root: Path = ROOT) -> list:
    """Errores de esquema, vocabulario, citas y reglas. Lista vacía = registro válido."""
    errs = []
    vocab = reg.get("vocabulary", {})
    if set(vocab) != set(DIMENSIONS):
        errs.append("el vocabulario debe cubrir exactamente las cinco dimensiones")
    errs += _vocabulary_doc_errors(reg)
    errs += _manual_correspondence_errors(reg, root)
    claims = {c["claim_id"] for c in yaml.safe_load((root / "docs" / "claims_registry.yaml").read_text(encoding="utf-8"))["claims"]}
    decisions = set(reg.get("pending_author_decisions", {}))
    ids = [h.get("hypothesis_id") for h in reg.get("hypotheses", [])]
    if len(ids) != len(set(ids)):
        errs.append("hypothesis_id duplicado")
    for h in reg.get("hypotheses", []):
        hid = h.get("hypothesis_id", "?")
        missing = [k for k in REQUIRED if k not in h]
        if missing:
            errs.append(f"{hid}: faltan campos {missing}")
            continue
        errs += _status_errors(hid, h["status"], vocab)
        for name, comp in (h.get("components") or {}).items():
            errs += _status_errors(f"{hid}.{name}", comp.get("status", {}), vocab)
        # texto del autor: literal en el fichero citado, externo declarado, o pendiente declarado
        ref = str(h["author_text_ref"])
        if h["author_text"] is None:
            if h.get("author_text_status") != "pendiente" or not ref.startswith("pendiente"):
                errs.append(f"{hid}: sin texto del autor, author_text_status y la referencia deben decir «pendiente»")
        elif ref.startswith("externo"):
            pass
        else:
            f = root / ref
            if not f.exists():
                errs.append(f"{hid}: la referencia {ref} no existe")
            elif h["author_text"] not in f.read_text(encoding="utf-8"):
                errs.append(f"{hid}: el texto del autor no aparece literalmente en {ref}")
        bad_claims = [c for c in h["claims"] if c not in claims]
        if bad_claims:
            errs.append(f"{hid}: afirmaciones inexistentes en el registro {bad_claims}")
        bad_dec = [d for d in h["pending_author_decisions"] if d not in decisions]
        if bad_dec:
            errs.append(f"{hid}: decisiones del autor no declaradas {bad_dec}")
        if not all(isinstance(a, int) for a in h["axioms"]):
            errs.append(f"{hid}: los axiomas van como enteros")
        for t in h["tests"]:
            dims = t.get("dimensions", [])
            if "ontologia" in dims:
                errs.append(f"{hid}/{t.get('test_id')}: una letra no puede tocar la ontología")
            for letter, eff in (t.get("letter_effects") or {}).items():
                if letter not in ("A", "C"):
                    errs.append(f"{hid}/{t.get('test_id')}: solo A y C cambian estados (no {letter})")
                for dim, state in eff.items():
                    if dim not in dims:
                        errs.append(f"{hid}/{t.get('test_id')}: el efecto sobre {dim} no está declarado en dimensions")
                    elif state not in vocab.get(dim, []):
                        errs.append(f"{hid}/{t.get('test_id')}: «{state}» fuera del vocabulario de {dim}")
            rd = t.get("results_dir")
            if rd:
                pre = root / rd / "preregistration.json"
                if not pre.exists():
                    errs.append(f"{hid}/{t.get('test_id')}: {rd} no tiene preinscripción")
                elif t.get("prereg_sha256") and _sha(pre) != t["prereg_sha256"]:
                    errs.append(f"{hid}/{t.get('test_id')}: el sha256 de la preinscripción no coincide")
    return errs


def read_letter(results_dir: Path) -> str | None:
    """La letra global de un análisis: letter_global (R6) o letter (R8). None si no hay análisis o es sintético."""
    f = Path(results_dir) / "analysis.json"
    if not f.exists():
        return None
    doc = json.loads(f.read_text(encoding="utf-8"))
    if doc.get("synthetic"):
        return None
    letter = doc.get("letter_global", doc.get("letter"))
    return letter if letter in LETTERS else None


def propose(reg: dict, root: Path = ROOT) -> list:
    """Las propuestas que las letras publicadas piden, sin escribir nada."""
    out = []
    recorded = {(h["hypothesis_id"], e.get("test_id"), e.get("letter")) for h in reg["hypotheses"] for e in h.get("history", [])}
    for h in reg["hypotheses"]:
        for t in h["tests"]:
            rd = t.get("results_dir")
            if not rd:
                continue
            letter = read_letter(root / rd)
            if letter is None or (h["hypothesis_id"], t["test_id"], letter) in recorded:
                continue
            effects = (t.get("letter_effects") or {}).get(letter, {})
            changes = {dim: {"de": h["status"][dim]["estado"], "a": state} for dim, state in effects.items()
                       if dim in t.get("dimensions", []) and dim != "ontologia" and h["status"][dim]["estado"] != state}
            out.append({"hypothesis_id": h["hypothesis_id"], "test_id": t["test_id"], "letter": letter, "results_dir": rd,
                        "prereg_sha256": t.get("prereg_sha256"), "changes": changes,
                        "history_entry": {"test_id": t["test_id"], "letter": letter, "results_dir": rd,
                                          "prereg_sha256": t.get("prereg_sha256"),
                                          "effect": "cambia " + ", ".join(changes) if changes else "sin cambio de estado"}})
    return out


def render_matrix(reg: dict) -> str:
    L = ["# Matriz de hipótesis", "",
         "Vista generada de `docs/hypotheses_registry.yaml` por `scripts/update_hypotheses.py --matrix`; no se edita a mano.",
         "Un test exige que coincida con la regenerada. «Texto del autor» indica si hay texto literal registrado.", "",
         "| hipótesis | título | ontología | matemática | física | computación | empiria | texto del autor | decisiones pendientes |",
         "|---|---|---|---|---|---|---|---|---|"]
    for h in reg["hypotheses"]:
        s = h["status"]
        txt = "pendiente" if h["author_text"] is None else ("externo" if str(h["author_text_ref"]).startswith("externo") else "en el repositorio")
        L.append(f"| `{h['hypothesis_id']}` | {h['title']} | " + " | ".join(s[d]["estado"] for d in DIMENSIONS)
                 + f" | {txt} | {', '.join(h['pending_author_decisions']) or '—'} |")
    comps = [(h["hypothesis_id"], n, c) for h in reg["hypotheses"] for n, c in (h.get("components") or {}).items()]
    if comps:
        L += ["", "## Componentes", "", "| hipótesis | componente | enunciado | ontología | matemática | física | computación | empiria |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| `{hid}` | {n} | {c['statement']} | " + " | ".join(c["status"][d]["estado"] for d in DIMENSIONS) + " |"
              for hid, n, c in comps]
    L += ["", "## Pruebas registradas", "", "| hipótesis | prueba | tipo | PR | dimensiones que toca su letra |", "|---|---|---|---|---|"]
    L += [f"| `{h['hypothesis_id']}` | {t['test_id']} | {t['kind']} | {t['pr']} | {', '.join(t.get('dimensions', [])) or 'ninguna'} |"
          for h in reg["hypotheses"] for t in h["tests"]]
    ext = reg.get("vocabulary_extensions")
    if ext:
        detail = {}
        for h in reg["hypotheses"]:
            for where, status in [(h["hypothesis_id"], h["status"])] + [(f"{h['hypothesis_id']}.{n}", c["status"])
                                                                         for n, c in (h.get("components") or {}).items()]:
                for dim, cell in status.items():
                    detail[(dim, where)] = cell["detalle"]
        L += ["", "## Vocabulario: extensiones sobre la lista del 29-nov", "",
              "Lo que significa cada extensión es el detalle literal de las celdas que la usan; su correspondencia con los "
              "estados del §24 del manual v0.7 está en la sección siguiente.", "",
              "| dimensión | término | celdas que lo usan (detalle literal) |", "|---|---|---|"]
        for dim in DIMENSIONS:
            for term, doc in (ext.get(dim) or {}).items():
                used = (doc or {}).get("used_by", [])
                cells = "; ".join(f"`{w}`: «{detail[(dim, w)]}»" for w in used) or "sin uso como estado"
                L.append(f"| {dim} | {term} | {cells} |")
    m = reg.get("vocabulary_manual_v07") or {}
    if m.get("available"):
        usage = vocabulary_usage(reg)
        L += ["", "## Vocabulario: correspondencia con el §24 del manual v0.7", "",
              f"Estados del §24 según `{m['source']}` (transcripción del informe del Consejo H-REPO-008). Se conserva el "
              "vocabulario histórico y ningún estado cambia: la tabla dice a qué estado del §24 corresponde cada término y "
              "cómo.", "", "| dimensión | término del registro | estado del §24 | relación | celdas que lo usan |", "|---|---|---|---|---|"]
        for dim in DIMENSIONS:
            for term, e in (m["correspondence"].get(dim) or {}).items():
                used = ", ".join(f"`{w}`" for w in usage[dim].get(term, [])) or "—"
                note = f" ({e['nota']})" if e.get("nota") else ""
                L.append(f"| {dim} | {term} | {e['manual'] or '—'} | {e['relacion']}{note} | {used} |")
        pending = cells_without_manual_correspondence(reg)
        L += ["", "**Celdas cuyo estado no tiene correspondencia automática en el §24** (siguen como están hasta que el autor "
                  "decida):", ""]
        L += [f"- `{w}`, {dim}: {term}" for w, dim, term in pending] or ["- ninguna"]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    reg = load_registry()
    errs = validate(reg)
    if errs:
        print("REGISTRO NO VÁLIDO:\n  " + "\n  ".join(errs))
        return 1
    if args.matrix:
        MATRIX.write_text(render_matrix(reg), encoding="utf-8")
        print(f"vista regenerada: {MATRIX.relative_to(ROOT)}")
        return 0
    props = propose(reg)
    if args.json:
        print(json.dumps(props, ensure_ascii=False, indent=2))
        return 0
    if not props:
        print("registro válido; ninguna letra nueva que proponer")
    for p in props:
        ch = "; ".join(f"{d}: {v['de']} → {v['a']}" for d, v in p["changes"].items()) or "sin cambio de estado (solo history)"
        print(f"{p['hypothesis_id']} ← {p['test_id']} = {p['letter']} ({p['results_dir']}): {ch}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
