"""Control nulo de memoria intrínseca (T-ORIG-3a / H3; paquete del Consejo del 5-dic-2026): experimento SIN LETRA, fuera
del canon y del instrumento oficial (orden de continuación del 5-dic, punto 6).

La primera parte es la suite del paquete (tests/test_intrinsic_memory.py, sha256 dbdd2dc0…): sus 23 funciones y 56 casos,
con los cuerpos sin tocar (un test comprueba el sha256 de ese tramo). Solo cambia la importación, porque el módulo vive
en experiments/memoria_intrinseca. La segunda parte la añade el repositorio: los controles con mutante de
memory_controls.py, la evolución cerrada frente a la exponencial del hamiltoniano construido factor a factor, la forma
cerrada del defecto reducido, la reproducción de las cifras publicadas y los candados de «sin letra». Comprobación
interna (E8) de un modelo auxiliar: σ no es tiempo físico y nada aquí genera un soporte 0D.
"""

import functools
import hashlib
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "experiments" / "memoria_intrinseca"
OUT = REPO / "results" / "2026-12-05_memoria_intrinseca"
sys.path.insert(0, str(EXP))
IM = importlib.import_module("intrinsic_memory")
MC = importlib.import_module("memory_controls")
PLUS, X = IM.PLUS, IM.X
model_scales, dephasing_overlap, reduced_dephasing = IM.model_scales, IM.dephasing_overlap, IM.reduced_dephasing
full_closed_state, partial_trace_memory = IM.full_closed_state, IM.partial_trace_memory
imperfection_trace_distance, signed_orientation = IM.imperfection_trace_distance, IM.signed_orientation
purity, von_neumann_entropy = IM.purity, IM.von_neumann_entropy
averaged_orientation_with_mixing, global_swap_defect = IM.averaged_orientation_with_mixing, IM.global_swap_defect
odd_generator_strength = IM.odd_generator_strength

# >>> suite del paquete del 5-dic, sin tocar (líneas 16 a 153 del original)
@pytest.mark.parametrize('delta', [0., .003, .01, .0554])
def test_scales_go_to_zero_at_perfect(delta):
    eta,g=model_scales(delta)
    assert np.isclose(eta, delta**3)
    assert np.isclose(g, delta**3)
    if delta==0: assert eta == g == 0

@pytest.mark.parametrize('n', [0,1,2,4,8])
def test_exact_partial_trace_matches_analytic(n):
    eta,g,sigma=.17,.31,.93
    psi=full_closed_state(n,eta,g,sigma)
    rho=partial_trace_memory(psi)
    assert np.allclose(rho,reduced_dephasing(n,eta,g,sigma),atol=2e-14)
    assert np.isclose(np.vdot(psi,psi),1,atol=2e-14)

@pytest.mark.parametrize('n', [0,1,4,8,16])
def test_primordial_perfect_stationary_at_any_sigma(n):
    eta,g=model_scales(0)
    rho=reduced_dephasing(n,eta,g,123.0)
    assert np.allclose(rho,np.outer(PLUS,PLUS.conj()),atol=1e-14)

@pytest.mark.parametrize('n', [1,2,4,8,16,32])
def test_suppression_with_n_away_from_revival(n):
    q=abs(dephasing_overlap(n,.2,1.))
    assert q<1
    assert q>abs(dephasing_overlap(n+1,.2,1.))

@pytest.mark.parametrize('n', [1,2,4,8,16])
def test_exact_revival_falsifies_permanent_decoherence(n):
    # g*sigma=pi/2: coherence goes back to one (up to a phase).
    rho=reduced_dephasing(n,.13,.2,np.pi/(2*.2))
    assert abs(abs(rho[0,1])*.2e1-1) < 2e-14
    assert purity(rho)>1-1e-13

@pytest.mark.parametrize('n', [0,1,4,16])
def test_dephasing_cannot_orient_a_balanced_dual(n):
    rho=reduced_dephasing(n,.23,.34,.8)
    assert abs(signed_orientation(rho))<1e-14
    assert abs(rho[0,0]-.5)<1e-14
    assert abs(rho[1,1]-.5)<1e-14

@pytest.mark.parametrize('eta', [.07,.17,.31])
def test_swap_signed_orientation_differs_from_magnitude(eta):
    rho=np.diag([(1+eta)/2,(1-eta)/2]).astype(complex)
    reflected=X@rho@X
    assert np.isclose(imperfection_trace_distance(reflected),imperfection_trace_distance(rho))
    assert np.isclose(signed_orientation(reflected),-signed_orientation(rho))
    assert np.isclose(imperfection_trace_distance(rho),eta)

def test_local_slope_of_imperfection_is_generating_odd_part():
    eta=.18;g=.09;n=4;t=1e-5
    rho=reduced_dephasing(n,eta,g,t)
    expected=2*eta*t
    assert np.isclose(imperfection_trace_distance(rho),expected,rtol=1e-8)

def test_no_memory_mode_does_not_dephase():
    rho=reduced_dephasing(0,.1,.2,1.6)
    assert np.isclose(purity(rho),1,atol=1e-14)

def test_memory_dephases_at_quarter_phase_but_global_is_pure():
    n=3;g=.2;eta=.11;sigma=np.pi/(4*g)
    rho=reduced_dephasing(n,eta,g,sigma)
    psi=full_closed_state(n,eta,g,sigma)
    assert np.isclose(abs(rho[0,1]),0,atol=2e-15)
    assert np.isclose(purity(rho),.5,atol=1e-14)
    assert np.isclose(von_neumann_entropy(rho),np.log(2),atol=1e-14)
    assert np.isclose(np.vdot(psi,psi),1,atol=1e-14)

def test_noncommuting_mixing_generates_positive_initial_orientation():
    t=.01;Delta=.55;eta=.22
    x=averaged_orientation_with_mixing(0,Delta,eta,0,t)
    assert x>0
    # first nonzero term: 2 Delta eta t^2
    assert np.isclose(x,2*Delta*eta*t*t,rtol=1e-4)

def test_dephasing_only_has_zero_orientation_with_no_mixing():
    assert averaged_orientation_with_mixing(8,0,.2,.3,1.25)==0

def test_eta_sign_changes_direction_but_not_absolute_defect():
    p=reduced_dephasing(4,.3,.2,.9)
    m=reduced_dephasing(4,-.3,.2,.9)
    assert np.isclose(imperfection_trace_distance(p),imperfection_trace_distance(m))
    assert np.isclose(np.imag(p[0,1]),-np.imag(m[0,1]))

def test_zero_eta_does_not_create_exchange_imperfection():
    rho=reduced_dephasing(8,0,.35,1)
    assert np.isclose(imperfection_trace_distance(rho),0,atol=1e-14)

def test_continuity_of_coherence_at_fixed_auxiliary_parameter():
    n=8;sig=200
    vals=[abs(reduced_dephasing(n,*model_scales(d),sig)[0,1]-.5) for d in [.01,.003,.001]]
    assert vals[2]<vals[1]<vals[0]

@pytest.mark.parametrize('bad', [-1,.00001+1])
def test_delta_range_is_enforced(bad):
    with pytest.raises(ValueError):model_scales(bad)

# Three deliberate perturbation checks: observational separation from specific mutants.
def test_mutant_always_on_memory_fails_perfect_limit():
    rho=reduced_dephasing(4,0,.2,1)
    reference=np.outer(PLUS,PLUS.conj())
    assert not np.allclose(rho,reference)

def test_mutant_eta_sign_is_detected_by_phase_sensitive_observable():
    p=reduced_dephasing(3,.23,.12,.87)
    mutant=reduced_dephasing(3,-.23,.12,.87)
    assert abs(np.imag(p[0,1])-np.imag(mutant[0,1]))>.1

def test_mutant_discarding_memory_fails_coherence_check():
    expected=abs(dephasing_overlap(6,.25,1.2))
    mutant=abs(dephasing_overlap(0,.25,1.2))
    assert expected<.5 and mutant==1

@pytest.mark.parametrize('n', [0,1,2,4,6])
def test_global_swap_defect_matches_exact_pure_state(n):
    eta,g,t=.17,.24,.63
    psi=full_closed_state(n,eta,g,t)
    xp=psi.reshape(2,-1)[::-1].reshape(-1)
    direct=np.sqrt(max(0.,1-abs(np.vdot(psi,xp))**2))
    assert np.isclose(global_swap_defect(n,eta,g,t),direct,atol=2e-13)

@pytest.mark.parametrize('n', [0,1,4,8])
def test_full_defect_slope_includes_internal_coupling(n):
    eta,g,t=.2,.15,1e-3
    assert np.isclose(global_swap_defect(n,eta,g,t)/t,
                      2*odd_generator_strength(n,eta,g),rtol=3e-6)

def test_reduced_swap_defect_cannot_see_generator_memory_bias_at_first_order():
    eta,g,n,t=.19,.27,5,1e-5
    rho=reduced_dephasing(n,eta,g,t)
    assert np.isclose(imperfection_trace_distance(rho)/t,2*eta,rtol=3e-7)
    assert odd_generator_strength(n,eta,g)>2*eta

def test_global_relational_defect_can_be_hidden_by_partial_trace():
    eta,g,n,t=0.,.21,4,.9
    rho=reduced_dephasing(n,eta,g,t)
    assert np.isclose(imperfection_trace_distance(rho),0,atol=1e-14)
    assert global_swap_defect(n,eta,g,t)>.5
# <<< fin de la suite del paquete


# ------------------------------------------------------------------ añadidos en el repositorio
PACKAGE_SUITE_TAIL_SHA256 = "e8de1cc8e825edbfa0e095193427d95b71b3330f87afdaf66338a79b97bb3a24"
PACKAGE_MODULE_SHA256 = "d0d006856007cf2f4e8897251ab5fcd08210ca26728ba7dbd2706e03570b4d5c"
CONTROL_IDS = [c.control_id for c in MC.CONTROLS]


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_package_suite_and_module_are_the_imported_bytes():
    """El tramo de la suite del paquete es el original byte a byte, y el módulo solo difiere en la línea en blanco que
    separa las importaciones (lint): quitándola se recupera el sha256 del manifiesto del paquete."""
    lines = Path(__file__).read_text(encoding="utf-8").splitlines(keepends=True)
    start = next(i for i, ln in enumerate(lines) if ln.startswith("# >>> suite del paquete")) + 1
    end = next(i for i, ln in enumerate(lines) if ln.startswith("# <<< fin de la suite del paquete"))
    assert _sha_text("".join(lines[start:end])) == PACKAGE_SUITE_TAIL_SHA256
    module = (EXP / "intrinsic_memory.py").read_text(encoding="utf-8")
    assert _sha_text(module.replace("from math import comb\n\nimport numpy", "from math import comb\nimport numpy", 1)) \
        == PACKAGE_MODULE_SHA256


def test_memory_controls_declare_mutants():
    assert len(CONTROL_IDS) == len(set(CONTROL_IDS))
    for c in MC.CONTROLS:
        assert c.mutants and all(len(m) == 2 and isinstance(m[0], str) and callable(m[1]) for m in c.mutants), c.control_id


@pytest.mark.parametrize("control", MC.CONTROLS, ids=CONTROL_IDS)
def test_memory_control_passes_with_the_module_and_calls_it(control):
    original = getattr(IM, control.target)
    calls = {"n": 0}

    @functools.wraps(original)
    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    assert MC.run_check(control, counted), f"{control.control_id} falla con el módulo importado"
    assert calls["n"] > 0, f"{control.control_id} no llama a {control.target}"


@pytest.mark.parametrize("control", MC.CONTROLS, ids=CONTROL_IDS)
def test_every_memory_mutant_makes_its_control_fail(control):
    survivors = [desc for desc, mutant in control.mutants if MC.run_check(control, mutant)]
    assert not survivors, f"{control.control_id}: mutantes que no lo tumban: {survivors}"


@pytest.mark.parametrize("n", [0, 1, 2, 4])
def test_closed_state_is_the_exponential_of_the_explicit_hamiltonian(n):
    """La evolución exacta del módulo (fases en la base de Z) frente a exp(−iσH)|Ψ₀⟩ con H construido factor a factor."""
    eta, g, sigma = 0.17, 0.31, 0.93
    psi = expm(-1j * sigma * MC.explicit_hamiltonian(n, eta, g)) @ MC.initial_state(n)
    assert np.allclose(full_closed_state(n, eta, g, sigma), psi, atol=1e-12)


@pytest.mark.parametrize("n", [0, 1, 3, 8])
def test_reduced_swap_defect_has_the_closed_form_of_the_report(n):
    """I_R del estado reducido = |sin 2ησ|·|cos 2gσ|^N (informe, §D2), y el global = √(1 − cos²2ησ·cos^{2N}2gσ)."""
    for eta, g, s in ((0.19, 0.27, 0.6), (-0.3, 0.2, 1.7), (0.05, 0.4, 3.1)):
        reduced = imperfection_trace_distance(reduced_dephasing(n, eta, g, s))
        assert reduced == pytest.approx(abs(math.sin(2 * eta * s)) * abs(math.cos(2 * g * s)) ** n, abs=1e-14)
        glob = math.sqrt(max(0.0, 1.0 - math.cos(2 * eta * s) ** 2 * math.cos(2 * g * s) ** (2 * n)))
        assert global_swap_defect(n, eta, g, s) == pytest.approx(glob, abs=1e-14)
        assert glob >= reduced - 1e-14                       # el reducido nunca ve más defecto que el global


def _script():
    spec = importlib.util.spec_from_file_location("run_intrinsic_memory", REPO / "scripts" / "run_intrinsic_memory.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_published_numbers_are_reproduced():
    """El guion regenera las cifras del JSON del paquete (Python 3.13.5 y NumPy 2.3.5 allí); solo cambia «environment»."""
    S = _script()
    published = json.loads((OUT / "memory_mode_exploratory.json").read_text(encoding="utf-8"))
    assert S.max_relative_difference(published, S.build()) <= 1e-12
    assert S.max_relative_difference(published, dict(published, status="otro")) == float("inf")      # el comparador falla


def test_provenance_records_the_package_and_the_changes():
    P = json.loads((EXP / "PROCEDENCIA.json").read_text(encoding="utf-8"))
    assert P["package"]["sha256"] == "e7d8bfef2289ea26c143940a7353d264bf7f0310a1b2dd20721588a3bbec1522"
    files = {f["package_path"]: f for f in P["files"]}
    assert files["src/intrinsic_memory.py"]["sha256"] == PACKAGE_MODULE_SHA256
    assert files["tests/test_intrinsic_memory.py"]["sha256"] == "dbdd2dc038dd6b0b1ed5c96603456a0ba5bb3e35c40dc9b221d3d4dc7d7f84bf"
    stored = files["results/memory_mode_exploratory.json"]
    assert stored["sha256"] == hashlib.sha256((REPO / stored["repo_path"]).read_bytes()).hexdigest()   # copiado tal cual
    for f in P["files"]:
        if f.get("repo_path"):
            assert (REPO / f["repo_path"]).exists(), f["repo_path"]


def test_no_letter_and_outside_the_canon():
    """Sin preinscripción ni análisis (el registro de hipótesis no puede leer letra) y sin fila en el registro de
    afirmaciones. Desde el 5-dic, a petición del autor, va enlazado a H-ORIG-T3-001 solo como prueba sin letra: sin
    dimensiones, sin efectos de letra y sin directorio de resultados."""
    import yaml
    assert not (OUT / "preregistration.json").exists() and not (OUT / "analysis.json").exists()
    claims = (REPO / "docs" / "claims_registry.yaml").read_text(encoding="utf-8")
    assert "memoria_intrinseca" not in claims and "intrinsic_memory" not in claims
    reg = yaml.safe_load((REPO / "docs" / "hypotheses_registry.yaml").read_text(encoding="utf-8"))
    linked = [(h["hypothesis_id"], t) for h in reg["hypotheses"] for t in h["tests"] if "memoria_intrinseca" in str(t.get("pr"))]
    assert [hid for hid, _ in linked] == ["H-ORIG-T3-001"]
    assert all(t["dimensions"] == [] and t["letter_effects"] == {} and "results_dir" not in t for _, t in linked)
