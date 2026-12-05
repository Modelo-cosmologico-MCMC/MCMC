"""R8: las sensibilidades sin letra que pide la instrucción del autor del 3-dic (otras supernovas y ΔBIC) y la comprobación
del CMB comprimido frente a CAMB. Ningún test lee un valor observado: solo diseños (z y covarianzas) y ficheros sintéticos."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from cosmology import ecv_mcv_inference as I

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "2026-11-14_ecv_mcv_conversion"


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_dataset_status_follows_the_manifests():
    u3 = I.sn_dataset_status("union3")
    assert u3["available"] and u3["files"]["mu_mat_union3_cosmo=2_mu.fits"] == _sha(REPO / "data/raw/union3/mu_mat_union3_cosmo=2_mu.fits")
    pp = I.sn_dataset_status("pantheonplus")
    present = all((REPO / "data/pantheon" / f).exists() for f in I.SN_SENSITIVITY["pantheonplus"]["files"])
    assert pp["available"] == present or "no coincide" in pp["reason"]
    d5 = I.sn_dataset_status("desy5")
    assert not d5["available"] and "no ingerido" in d5["reason"]


def test_union3_design_has_redshifts_and_inverse_covariance_but_no_values():
    parts = I.sn_alternative_parts("union3")
    assert set(parts) == {"zHD", "zHEL", "W", "n_sn"} and parts["n_sn"] == 22
    assert parts["zHD"].min() == pytest.approx(0.05) and parts["zHD"].max() == pytest.approx(2.26226, abs=1e-4)
    W = parts["W"]
    assert np.allclose(W, W.T) and np.all(np.linalg.eigvalsh(W) > 0.0)
    assert 1.0 < np.diag(W).min() and np.diag(W).max() < 1e4          # inversa: mag⁻², no mag²
    base = I.synthetic_design()
    d = I.sn_alternative_design(base, "union3", 24)
    assert d.sn_n == 22 and d.n_points["sn"] == 22 and np.array_equal(d.bao_z, base.bao_z) and np.array_equal(d.cmb_sigma, base.cmb_sigma)


def test_alternative_values_fail_closed_without_the_frozen_preregistration(tmp_path):
    d = I.sn_alternative_design(I.synthetic_design(), "union3", 24)
    with pytest.raises(SystemExit, match="FALLO CERRADO"):
        I.sn_alternative_target(d, "union3", tmp_path / "no-existe.json")


def _fake_pantheon(root: Path, corrupt: bool = False) -> None:
    (root / "data/pantheon").mkdir(parents=True)
    (root / "data/manifests").mkdir(parents=True)
    rows = [("a", 0.005, 0.005, 33.0, 0), ("b", 0.02, 0.021, 35.0, 0), ("c", 0.05, 0.051, 36.7, 0), ("d", 0.30, 0.302, 41.0, 0),
            ("e", 0.80, 0.801, 43.6, 0), ("f", 0.015, 0.015, 34.2, 1)]
    dat = "CID zHD zHEL MU_SH0ES IS_CALIBRATOR\n" + "\n".join(f"{c} {z} {zh} {mu} {cal}" for c, z, zh, mu, cal in rows) + "\n"
    (root / "data/pantheon/PantheonPlusSH0ES.dat").write_text(dat, encoding="utf-8")
    cov = np.diag([0.04, 0.03, 0.02, 0.025, 0.03, 0.05]) + 0.001
    (root / "data/pantheon/PantheonPlusSH0ES_STATSYS.cov").write_text("6\n" + "\n".join(f"{v:.6f}" for v in cov.ravel()) + "\n",
                                                                       encoding="utf-8")
    files = [{"file": f, "sha256": _sha(root / "data/pantheon" / f)} for f in I.SN_SENSITIVITY["pantheonplus"]["files"]]
    if corrupt:
        files[1]["sha256"] = "0" * 64
    (root / "data/manifests/pantheonplus.json").write_text(json.dumps({"version": "sintética", "files": files}), encoding="utf-8")


def test_pantheon_reader_on_a_synthetic_release(tmp_path):
    _fake_pantheon(tmp_path)
    st = I.sn_dataset_status("pantheonplus", tmp_path)
    assert st["available"]
    parts = I.sn_alternative_parts("pantheonplus", tmp_path)
    assert parts["n_sn"] == 4                                           # fuera zHD ≤ 0.01 y el calibrador de SH0ES
    assert np.allclose(parts["zHD"], [0.02, 0.05, 0.30, 0.80]) and np.allclose(parts["zHEL"], [0.021, 0.051, 0.302, 0.801])
    cov = np.diag([0.04, 0.03, 0.02, 0.025, 0.03, 0.05]) + 0.001
    keep = [1, 2, 3, 4]
    assert np.allclose(parts["W"], np.linalg.inv(cov[np.ix_(keep, keep)]))


def test_pantheon_with_bytes_that_do_not_match_the_manifest_is_not_used(tmp_path):
    _fake_pantheon(tmp_path, corrupt=True)
    st = I.sn_dataset_status("pantheonplus", tmp_path)
    assert not st["available"] and "no coincide" in st["reason"]
    with pytest.raises(ValueError, match="no coincide"):
        I.sn_alternative_parts("pantheonplus", tmp_path)


def test_delta_bic_is_a_diagnostic_with_the_usual_formula():
    assert I.delta_bic(10.0, 4, 3, 1836) == pytest.approx(-10.0 + math.log(1836))
    assert I.delta_bic(0.0, 3, 3, 1836) == 0.0


def test_unavailable_alternative_is_published_as_such_and_blocks_nothing():
    spec = importlib.util.spec_from_file_location("run_ecv_mcv_conversion", REPO / "scripts" / "run_ecv_mcv_conversion.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    out = m.step_sn_alternative({}, {"status": I.sn_dataset_status("desy5")})
    assert out == {"available": False, "status": I.sn_dataset_status("desy5")}


def test_cmb_check_against_camb_is_cited_by_the_draft_and_reads_as_written():
    """La comprobación con CAMB (fuera del CI) queda escrita y el borrador cita su sha256 con sus cifras."""
    check = OUT / "cmb_compression_vs_camb.json"
    d = json.loads(check.read_text(encoding="utf-8"))
    assert d["camb_version"] and len(d["points"]) == 33 and d["tolerance_sigma"] == 0.1
    worst = {"R": max(abs(r["dR_sigma"]) for r in d["points"]), "l_A": max(abs(r["dlA_sigma"]) for r in d["points"])}
    assert worst == pytest.approx(d["worst_sigma"]) and d["pass"] == (max(worst.values()) <= 0.1)
    draft = json.loads((OUT / "preregistration_draft.json").read_text(encoding="utf-8"))
    cc = draft["data"]["cmb_check_vs_camb"]
    assert cc["sha256"] == _sha(check) and cc["pass"] == d["pass"]
    late = [r for r in d["points"] if r["family"] == "w0waCDM"]
    assert max(max(abs(r["dR_sigma"]), abs(r["dlA_sigma"])) for r in late) < 0.01     # la expansión tardía no mueve el desajuste
