"""E6 de H-BRIDGE-001 (H-BRIDGE-001E): el criterio operativo candidato de dimensión (meseta extensiva de la dimensión
espectral) distingue una red de d dimensiones de un espacio finito de modos y de estados internos binarios. Cada control
declara el mutante que lo hace fallar."""

import numpy as np
import pytest

from core import operational_dimension as D

SIG = np.logspace(-2, 5, 351)


def test_spectral_dimension_is_the_exact_log_derivative_mutant_missing_factor():
    lam = D.lattice_eigs(32, 2)
    s = np.logspace(-1, 2, 7)
    h = 1e-6
    fd = np.array([-2.0 * (np.log(D.return_probability(lam, x * (1 + h))[0]) - np.log(D.return_probability(lam, x * (1 - h))[0]))
                   / (np.log(1 + h) - np.log(1 - h)) for x in s])
    exact = D.spectral_dimension(lam, s)
    assert np.allclose(exact, fd, rtol=1e-5)
    assert not np.allclose(exact / 2.0, fd, rtol=1e-3)                    # mutante: sin el factor 2


@pytest.mark.parametrize("d, sizes", [(1, (64, 256, 1024, 4096)), (2, (16, 32, 64, 128)), (3, (16, 32, 48, 64))])
def test_lattices_have_an_extensive_plateau_at_their_dimension(d, sizes):
    c = D.criterion({n ** d: D.lattice_eigs(n, d) for n in sizes}, d, SIG)
    assert c["extensive_plateau"], c
    assert not D.criterion({n ** d: D.lattice_eigs(n, d) for n in sizes}, d + 1, SIG)["extensive_plateau"]   # otra d no


def test_finite_mode_spaces_never_have_an_extensive_plateau():
    """Las direcciones habilitadas por la cascada forman un espacio finito de modos (3 latentes más la radial): con o
    sin modo cero, ninguna meseta crece, porque no hay sitios que añadir."""
    for zero in (False, True):
        fam = {k: D.mode_space_eigs(np.geomspace(1.0, 100.0, k), zero_mode=zero) for k in (1, 2, 3, 4)}
        for d in (1, 2, 3):
            assert not D.criterion(fam, d, SIG)["extensive_plateau"]
    ds = D.spectral_dimension(D.mode_space_eigs([1.0, 10.0, 100.0]), SIG)
    assert ds[-1] > 1e4                                                    # sin modo cero d_s crece sin meseta
    ds0 = D.spectral_dimension(D.mode_space_eigs([1.0, 10.0, 100.0], zero_mode=True), SIG)
    assert ds0[-1] < 1e-6 and ds0.max() < 1.0                              # con modo cero sube y vuelve a 0


def test_binary_internal_states_count_directions_but_do_not_scale():
    peaks = []
    for d in (1, 2, 3, 4, 6):
        ds = D.spectral_dimension(D.hypercube_eigs(d), SIG)
        peaks.append(ds.max() / d)
        assert D.plateau(SIG, ds, d)["width_decades"] < 0.2
    assert np.allclose(peaks, peaks[0], rtol=1e-3) and 0.55 < peaks[0] < 0.56   # el pico es ∝ d: un contador


def test_criterion_requires_strict_growth_and_a_decade_mutant_capped_plateau():
    lam = D.lattice_eigs(64, 1)
    capped = {64: lam, 128: lam, 256: lam}                                 # mutante: el mismo tamaño repetido
    assert not D.criterion(capped, 1, SIG)["extensive_plateau"]
    with pytest.raises(ValueError):
        D.spectral_dimension([-1.0, 1.0], SIG)                             # un hessiano inestable no es difusión
