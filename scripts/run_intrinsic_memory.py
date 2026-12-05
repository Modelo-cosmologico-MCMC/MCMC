#!/usr/bin/env python
"""Control nulo de memoria intrínseca (T-ORIG-3a / H3): exploratorio y SIN LETRA, fuera del canon y del instrumento oficial.

    python scripts/run_intrinsic_memory.py            # regenera las cifras y dice si coinciden con el JSON publicado
    python scripts/run_intrinsic_memory.py --write    # además lo sobrescribe (el sha256 del paquete queda en PROCEDENCIA.json)

Es el guion del paquete del Consejo del 5-dic (scripts/run_intrinsic_memory.py, sha256 85b508be…), con las cifras sin
tocar. Cambia dónde vive el módulo (experiments/memoria_intrinseca) y dónde escribe (results/2026-12-05_memoria_intrinseca),
y se añade la comparación con el JSON publicado. σ es un parámetro de orden auxiliar, no tiempo físico, y no se genera
ningún soporte 0D.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "memoria_intrinseca"
DEST = ROOT / "results" / "2026-12-05_memoria_intrinseca" / "memory_mode_exploratory.json"


def _module():
    if str(EXP) not in sys.path:
        sys.path.insert(0, str(EXP))
    return importlib.import_module("intrinsic_memory")


def build() -> dict:
    """El JSON del paquete, con las mismas cuentas en el mismo orden."""
    M = _module()
    g = .2
    probe_sigma = .4 / g
    populations = []
    for n in [0, 1, 2, 4, 8, 16, 32]:
        rho = M.reduced_dephasing(n, .18, g, probe_sigma)
        rt = M.reduced_dephasing(n, .18, g, np.pi / (2 * g))
        populations.append({
            'N': n, 'coherence_modulus': float(2 * abs(rho[0, 1])),
            'I_R': M.imperfection_trace_distance(rho),
            'orientation_Z': M.signed_orientation(rho),
            'entropy_reduced_nats': M.von_neumann_entropy(rho),
            'purity_reduced': M.purity(rho),
            'coherence_at_exact_revival': float(2 * abs(rt[0, 1])),
            'full_global_swap_defect': M.global_swap_defect(n, .18, g, probe_sigma),
            'generator_odd_strength': M.odd_generator_strength(n, .18, g),
        })
    mixed = []
    for n in [0, 2, 4, 8, 16]:
        for sigma in [1.0, 3.0, 7.0, 10.0]:
            gg = .25 / max(1, n) ** .5
            mixed.append({'N': n, 'sigma': sigma, 'Z_mean': M.averaged_orientation_with_mixing(n, .55, .22, gg, sigma)})
    perfect = []
    for delta in [0., .003, .01, .0554]:
        eta, gg = M.model_scales(delta)
        perfect.append({'delta': delta, 'eta': eta, 'g': gg, 'perfect_at_zero': bool(delta == 0)})
    return {
        'title': 'Exploratory null model for internal memory: finite closed dual with N internal modes',
        'date': '2026-12-05',
        'status': 'synthetic, post-hoc exploratory; no frozen preregistration or cosmological data',
        'not_mcmc_canon': True,
        'source_commit_for_integrated_repo': 'fc3c3115ed813deae640cc40631685cca29386de',
        'definitions': {'H_dephasing': '-eta Z_s + g Z_s sum_k Z_k', 'eta_delta': 'delta**3 (illustrative e_bar=1)',
                        'g_delta': 'delta**3 (auxiliary ansatz g_bar=1)', 'sigma': 'ordering parameter, not physical time',
                        'memory_count': 'internal Hilbert factors, not spatial locations'},
        'environment': {'python': platform.python_version(), 'numpy': np.__version__},
        'fixed_exposure': {'g': g, 'sigma': probe_sigma, 'g_sigma': .4, 'eta': .18},
        'dephasing': populations, 'mixed_orientation': mixed, 'perfect_scales': perfect,
        'analytical_facts': {
            'D_N': 'cos(2*g*sigma)**N',
            'P_M': '1/2 for all sigma, n under pure dephasing',
            'recoherence': 'abs(D_N) = 1 at sigma=pi/(2*g) for all finite N',
            'global_purity': '1 under closed unitary evolution',
            'noncommuting_Z_small_sigma': '2*Delta*eta*sigma**2 + O(sigma**4) for N=0',
            'no_0D_generation': 'No operator of geometric incidence is specified; result does not constitute 0D.'
        }
    }


def max_relative_difference(a, b, path: str = "") -> float:
    """La mayor diferencia relativa entre las cifras de dos JSON con la misma forma (el bloque «environment», aparte).
    Una diferencia de forma, de texto o de tipo cuenta como infinita."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return float("inf")
        return max([max_relative_difference(a[k], b[k], f"{path}.{k}") for k in a if k != "environment"] or [0.0])
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf")
        return max([max_relative_difference(u, v, path) for u, v in zip(a, b)] or [0.0])
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return 0.0 if a == b else float("inf")
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="sobrescribe el JSON publicado")
    args = ap.parse_args(argv)
    outcome = build()
    published = json.loads(DEST.read_text(encoding="utf-8")) if DEST.exists() else None
    if published is not None:
        d = max_relative_difference(published, outcome)
        print(f"frente al JSON publicado ({DEST.relative_to(ROOT)}): mayor diferencia relativa {d:.3g}"
              f" ({'coincide' if d <= 1e-12 else 'NO coincide'})")
    if args.write:
        DEST.parent.mkdir(parents=True, exist_ok=True)
        DEST.write_text(json.dumps(outcome, indent=2, ensure_ascii=False) + '\n', encoding="utf-8")
        print(f'WROTE {DEST}')
    for x in outcome['dephasing']:
        print(f'N={x["N"]:2d} coherence={x["coherence_modulus"]:.8f} orient={x["orientation_Z"]:.2f} '
              f'revival={x["coherence_at_exact_revival"]:.8f}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
