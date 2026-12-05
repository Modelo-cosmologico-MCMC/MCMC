"""Los documentos del paquete del 5-dic-2026 que se copian al repositorio: copia literal tras su cabecera de custodia
(comprobada por el sha256 del manifiesto del paquete) y citas literales de la orden de continuación."""

import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ORDER = REPO / "docs" / "orden_continuacion_2026-12-05.md"
PR3 = REPO / "docs" / "procedencia_pr3.md"
README = REPO / "experiments" / "memoria_intrinseca" / "README.md"


def _after_custody(path: Path) -> str:
    return path.read_text(encoding="utf-8").split("\n---\n\n", 1)[1]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_copies_are_literal_after_the_custody_header():
    assert _sha(_after_custody(ORDER)) == "8f353389497655f231088c420cee684039c2c2376fa24f5bc2161882e5488e19"
    assert _sha(_after_custody(PR3)) == "be53b48b473a0f6effce7f2156b8655aa6f2f541d88d6b408a196439b467009a"
    for p in (ORDER, PR3):
        assert "e7d8bfef2289ea26c143940a7353d264bf7f0310a1b2dd20721588a3bbec1522" in p.read_text(encoding="utf-8")


def test_quotes_of_the_order_are_literal():
    order = _after_custody(ORDER)
    quotes = [ln[2:] for p in (PR3, README) for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith("> ")]
    assert len(quotes) == 2
    for q in quotes:
        assert q in order, q
    gates = [ln for ln in README.read_text(encoding="utf-8").split("## Puertas para un candidato H3")[1].splitlines()
             if ln.startswith("- ")]
    assert len(gates) == 6 and all(g in order for g in gates)
    assert "**No hacer:** fusiones, acciones de aprobación del autor, cambios a las preinscripciones" in order
