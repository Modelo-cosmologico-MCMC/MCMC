"""E8 de H-BRIDGE-001 (H-BRIDGE-001H): el tipo del operador de perturbaciones frente al cruce de θ = π/4, con dos
formalizaciones candidatas de la rigidez en S. La del coeficiente ⟨γ_S⟩/ρ² reproduce la firma de la rotación de
Florencia y el Lema 5.2; la métrica dual en el espacio de campos los viola. Cada control declara el mutante que lo hace
fallar."""

import math

import numpy as np

from core import florencia as F
from core import signature_symbol as G

PI4 = math.pi / 4.0


def test_gamma_S_form_changes_type_exactly_at_the_crossing():
    assert G.operator_type(PI4 - 1e-3, "gamma_S") == "eliptico"
    assert G.operator_type(PI4, "gamma_S") == "degenerado"
    assert G.operator_type(PI4 + 1e-3, "gamma_S") == "hiperbolico"
    # el coeficiente es cos 2θ = ⟨γ_S⟩/ρ²: con ρ > 0 su signo es el de φ_M² − φ_E²
    for th in np.linspace(0.01, math.pi / 2 - 0.01, 37):
        rho = 1.7
        phiM, phiE = rho * math.cos(th), rho * math.sin(th)
        assert np.sign(G.s_stiffness(th, "gamma_S")[0, 0]) == np.sign(phiM ** 2 - phiE ** 2)


def test_after_the_crossing_the_symbol_has_the_florencia_signature_mutant_two_rotations():
    """Una sola dirección temporal (S) por modo: la firma de florencia_rotation sobre C(4, 0). Mutante: girar dos
    generadores da dos direcciones temporales, que el símbolo no produce (control negativo del §13.5)."""
    flor = sorted(F.signature(F.florencia_rotation(F.chain_generators(3))))
    for sig in G.mode_signatures(PI4 + 0.2, "gamma_S"):
        assert sorted(sig) == flor == [-1, 1, 1, 1]
    two = sorted(F.signature(F.florencia_rotation(F.chain_generators(3), n_rotations=2)))
    assert two != sorted(G.mode_signatures(PI4 + 0.2, "gamma_S")[0])
    before = sorted(F.signature(F.chain_generators(3)))
    assert all(sorted(s) == before == [1, 1, 1, 1] for s in G.mode_signatures(PI4 - 0.2, "gamma_S"))


def test_dual_metric_form_violates_the_euclidean_ellipticity_of_lemma_5_2():
    """La métrica dual η = diag(+1, −1) en el espacio de campos da un modo transverso con la rigidez del signo contrario:
    el operador es mixto antes del cruce, y el Lema 5.2 exige que sea elíptico."""
    for th in np.linspace(0.0, PI4 - 1e-3, 20):
        assert G.operator_type(th, "dual_metric") == "mixto"
        assert not G.euclidean_ok(th, "dual_metric") and G.euclidean_ok(th, "gamma_S")
    assert F.euclidean_symbol(1.0, np.array([0.5, 0.0, 0.0])) > 0                   # el símbolo euclidiano del repositorio


def test_transient_and_persistent_crossings_mutant_cos_theta():
    """Un cruce transitorio abre una ventana hiperbólica que se cierra; uno persistente la deja abierta. Mutante: con
    cos θ en lugar de cos 2θ, el cambio de tipo caería en θ = π/2 y no habría ninguno en estas trayectorias."""
    S = np.linspace(0.0, 1.2, 1201)
    transient = 0.9 * np.sin(np.pi * S / 1.2)
    ch = G.type_changes(S, transient, "gamma_S")
    assert [c["to"] for c in ch] == ["hiperbolico", "eliptico"]
    s1 = 1.2 / np.pi * math.asin(PI4 / 0.9)
    assert abs(np.mean(ch[0]["S_between"]) - s1) < 2e-3 and abs(np.mean(ch[1]["S_between"]) - (1.2 - s1)) < 2e-3
    persistent = np.minimum(0.9, 0.9 * S / 0.95)
    assert [c["to"] for c in G.type_changes(S, persistent, "gamma_S")] == ["hiperbolico"]
    mutant = [np.sign(math.cos(t)) for t in transient]                               # cos θ > 0 en todo θ < π/2
    assert len(set(mutant)) == 1
