#!/usr/bin/env python
"""T-CONV-2, comprobación previa a congelar con integradores adaptativos independientes (acta del autor del 17-dic, §1.5).

No corre ningún brazo: usa solo el reloj por defecto y controles sintéticos, así que T-CONV-2 sigue siendo ciega.

1. Reloj por defecto (tres δ₀). Se reescriben de forma independiente:
   - el Basal del rayo θ = 0 a partir de las formas por defecto;
   - el falso vacío, el verdadero y el punto de escape, con brentq;
   - el flujo de gradiente proyectado sobre C4: dΦ/dσ = −G⁻¹∇V, anulando la componente que sale del dominio;
   - el reloj, con dS/dσ = −∇V·(dΦ/dσ)/T₀ y parada en f = 1 − ε_res.

   Del reloj del repositorio solo se toma la configuración: δ₀, las formas, ε_res y el paso. Se integra con RK45,
   DOP853, Radau y BDF, con detección de eventos, y se compara con el RK4 de paso fijo del repositorio en sus puntos
   registrados: ρ, θ, χ, S, T = T₀·(1 − f) (la tensión que queda) y V. Se registran las tolerancias, el número de
   evaluaciones y las diferencias máximas.
2. Controles sintéticos con solución exacta:
   - una rotación uniforme, que cruza θ = π/4 en un σ conocido;
   - una excursión más estrecha que el muestreo del reloj, que el detector por muestras no ve y la detección de eventos
     sí. Es la limitación que la revisión del 17-dic declara.

Escribe results/2026-12-02_crossing_routes/pre_freeze_integrator_check.json y .md. El borrador cita ese fichero por su
sha256 y sus booleanos.

Uso: python scripts/check_crossing_integrators.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import crossing_routes as X  # noqa: E402
from core.s_clock import ClockConfig, SClock  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "2026-12-02_crossing_routes" / "pre_freeze_integrator_check.json"
DELTA0_GRID = [0.003, 0.01, 0.0554]
METHODS = ("RK45", "DOP853", "Radau", "BDF")
RTOL = 1e-10
# umbrales de acuerdo declarados antes de medir (holgados frente a la precisión de un RK4 con este paso)
AGREE = {"rho_rel": 1e-6, "theta_abs": 1e-9, "chi_rel": 1e-6, "S_abs": 1e-6, "T_rel": 1e-6, "V_rel": 1e-6}


def basal_independent(delta0: float, m_bar=1.0, b_bar=3.0, e_bar=1.0, C0=1.0) -> dict:
    """El Basal del rayo θ = 0 (χ = ρ/√2) y sus puntos notables, sin el código del reloj."""
    M0_sq, B, eta = m_bar ** 2 * delta0 ** 2, b_bar * delta0, e_bar * delta0 ** 3

    def V(r):
        x = r * r
        return 0.5 * M0_sq * x - 0.25 * B * x ** 2 + (C0 / 6.0) * x ** 3 - eta * r / math.sqrt(2.0)

    def dV(r):
        x = r * r
        return (M0_sq - B * x + C0 * x ** 2) * r - eta / math.sqrt(2.0)

    # V'(r) = R(r²)·r − η/√2 con R(x) = M0² − Bx + C0x². R·r tiene un máximo y un mínimo locales donde
    # M0² − 3Bx + 5C0x² = 0; el falso vacío queda antes del máximo, la barrera entre ambos y el vacío verdadero después
    disc = math.sqrt(9 * B * B - 20 * C0 * M0_sq)
    r_pk, r_vl = math.sqrt((3 * B - disc) / (10 * C0)), math.sqrt((3 * B + disc) / (10 * C0))
    r_fv = brentq(dV, 0.0, r_pk)
    r_bar = brentq(dV, r_pk, r_vl)
    r_tv = brentq(dV, r_vl, 10.0 * r_vl)
    V_fv, V_tv = V(r_fv), V(r_tv)
    r_esc = brentq(lambda r: V(r) - V_fv, r_bar, r_tv)
    return {"M0_sq": M0_sq, "B": B, "C0": C0, "eta": eta, "r_fv": r_fv, "r_bar": r_bar, "r_tv": r_tv, "r_esc": r_esc,
            "V_fv": V_fv, "T0": V_fv - V_tv, "V": V}


def default_clock_comparison(delta0: float) -> dict:
    clock = SClock(ClockConfig(delta0=delta0))
    out = clock.run()
    tr = {k: np.asarray(v, dtype=float) for k, v in out["trajectory"].items()}
    b = basal_independent(delta0)
    setup = {"T0_rel_diff": abs(b["T0"] - clock.T0) / clock.T0, "V_fv_abs_diff": abs(b["V_fv"] - clock.V_fv),
             "rho_esc_rel_diff": abs(b["r_esc"] - math.sqrt(clock.x_esc)) / math.sqrt(clock.x_esc),
             "params_equal": bool(np.allclose(clock.lam0, [b["M0_sq"], b["B"], b["C0"]], rtol=1e-14, atol=0.0)
                                  and abs(clock.eta0 - b["eta"]) <= 1e-18)}
    G, T0, V_fv = clock.cfg.G, b["T0"], b["V_fv"]
    M0_sq, B, C0, eta = b["M0_sq"], b["B"], b["C0"], b["eta"]
    f_stop = 1.0 - clock.cfg.eps_res

    def grad(p):
        x = p[0] ** 2 + p[1] ** 2
        rad = M0_sq - B * x + C0 * x ** 2
        return np.array([rad * p[0] - eta / math.sqrt(2.0), rad * p[1] + eta / math.sqrt(2.0)])

    def Vxy(p):
        x = p[0] ** 2 + p[1] ** 2
        chi = (p[0] - p[1]) / math.sqrt(2.0)
        return 0.5 * M0_sq * x - 0.25 * B * x ** 2 + (C0 / 6.0) * x ** 3 - eta * chi

    def rhs(_s, y):
        p = y[:2]
        g = grad(p)
        v = -g / G
        v = np.where((p <= 0.0) & (v < 0.0), 0.0, v)        # proyección sobre C4: la ligadura no trabaja
        return [v[0], v[1], float(-(g @ v)) / T0]

    def stop(_s, y):
        return (V_fv - Vxy(y[:2])) / T0 - f_stop
    stop.terminal, stop.direction = True, 1.0

    y0 = [b["r_esc"], 0.0, 0.0]
    sig = tr["sigma"]
    res = {}
    for m in METHODS:
        atol = [1e-13 * math.sqrt(delta0), 1e-13 * math.sqrt(delta0), 1e-12]
        with np.errstate(invalid="ignore", divide="ignore"):     # φ_E ≡ 0: la norma del error de RK45 divide 0/0
            sol = solve_ivp(rhs, (0.0, float(sig[-1]) * 1.5), y0, method=m, rtol=RTOL, atol=atol, dense_output=True,
                            events=stop)
        s_end = float(sol.t_events[0][0]) if sol.t_events and len(sol.t_events[0]) else None
        mask = sig <= (s_end if s_end is not None else sol.t[-1])
        Y = sol.sol(sig[mask])
        phiM, phiE, S = Y
        rho = np.hypot(phiM, phiE)
        theta = np.arctan2(phiE, phiM)
        chi = (phiM - phiE) / math.sqrt(2.0)
        V = np.array([Vxy((a, c)) for a, c in zip(phiM, phiE)])
        f = (V_fv - V) / T0
        T = T0 * (1.0 - f)
        T_repo = T0 * (1.0 - tr["clock"][mask])

        def rel(a, b_):
            return float(np.max(np.abs(a - b_) / np.maximum(np.abs(b_), 1e-300)))

        d = {"rho_rel": rel(rho, tr["rho"][mask]), "theta_abs": float(np.max(np.abs(theta - tr["theta"][mask]))),
             "chi_rel": rel(chi, tr["chi"][mask]), "S_abs": float(np.max(np.abs(S - tr["S"][mask]))),
             "T_rel": rel(T, T_repo), "V_rel": rel(V, tr["V"][mask])}
        res[m] = {"success": bool(sol.success), "message": str(sol.message), "nfev": int(sol.nfev), "njev": int(sol.njev),
                  "nlu": int(sol.nlu), "rtol": RTOL, "atol": atol, "sigma_stop": s_end,
                  "sigma_stop_repo": float(sig[-1]), "S_end": float(S[-1]) if len(S) else None,
                  "S_end_repo": float(tr["S"][-1]), "n_compared": int(mask.sum()), "max_diff": d,
                  "agree": all(d[k] <= AGREE[k] for k in AGREE),
                  "crossings_by_event": 0 if X.first_up_crossing(sig[mask], theta) is None else 1,
                  "theta_max": float(np.max(theta))}
    repo_steps = int(round(float(sig[-1]) / (clock.cfg.d_sigma_hat / delta0 ** 2)))
    return {"delta0": delta0, "setup": setup, "repo": {"method": "RK4 de paso fijo", "d_sigma_hat": clock.cfg.d_sigma_hat,
                                                         "steps": repo_steps, "rhs_evaluations": 4 * repo_steps,
                                                         "recorded_points": int(len(sig)), "record_every_steps": 5},
            "methods": res, "all_agree": all(r["agree"] and r["success"] for r in res.values())}


def synthetic_controls() -> dict:
    """Controles sintéticos con solución exacta: una rotación uniforme y una excursión más estrecha que el muestreo."""
    omega = 0.7
    ev = lambda s, y: y[0] - X.THETA_DIAGONAL  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):         # derivada constante: la norma del error es 0/0
        rot = solve_ivp(lambda s, y: [omega], (0.0, 2.0), [0.0], method="DOP853", rtol=1e-12, atol=1e-14, events=ev)
    exact = X.THETA_DIAGONAL / omega
    # excursión: θ(σ) = θ₀ + A·exp(−((σ − σ₀)/w)²), con pico por encima de π/4 y anchura menor que el muestreo
    th0, A, s0, w = 0.5, 0.3, 0.6025, 0.002            # pico entre dos muestras del detector
    dth = lambda s, y: [-2.0 * A * (s - s0) / w ** 2 * math.exp(-((s - s0) / w) ** 2)]  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        exc = solve_ivp(dth, (0.0, 1.2), [th0 + A * math.exp(-(s0 / w) ** 2)], method="DOP853", rtol=1e-12, atol=1e-14,
                        events=ev, max_step=w / 4)
    half = w * math.sqrt(math.log(A / (X.THETA_DIAGONAL - th0)))
    S = np.arange(0.0, 1.2 + 1e-12, 0.005)          # muestreo del orden del del reloj (cada cinco pasos)
    sampled = X.first_up_crossing(S, th0 + A * np.exp(-((S - s0) / w) ** 2))
    risk = X.subsample_crossing_risk(S, th0 + A * np.exp(-((S - s0) / w) ** 2))
    return {"rotation": {"event_sigma": float(rot.t_events[0][0]), "exact_sigma": exact,
                         "abs_error": float(abs(rot.t_events[0][0] - exact)), "ok": bool(abs(rot.t_events[0][0] - exact) < 1e-10)},
            "narrow_excursion": {"width": w, "sample_spacing": 0.005, "event_crossings": [float(t) for t in exc.t_events[0]],
                                 "exact_crossings": [s0 - half, s0 + half],
                                 "events_ok": bool(len(exc.t_events[0]) == 2
                                                   and max(abs(exc.t_events[0][0] - (s0 - half)),
                                                           abs(exc.t_events[0][1] - (s0 + half))) < 1e-8),
                                 "sampled_detector_sees_it": sampled is not None, "subsample_risk_flag": risk["risk"],
                                 "reading": "una excursión más estrecha que el muestreo y sin rastro en las muestras vecinas "
                                            "no se detecta desde la trayectoria registrada; la detección de eventos sí. Es la "
                                            "limitación declarada de las puertas de resolución"}}


def build() -> dict:
    clock = [default_clock_comparison(d) for d in DELTA0_GRID]
    syn = synthetic_controls()
    nulls = {}
    for d in DELTA0_GRID:
        base = SClock(ClockConfig(delta0=d)).run()["trajectory"]
        nJ = SClock(ClockConfig(delta0=d, J_circ=0.0, circulation_C="V")).run()["trajectory"]
        nK = SClock(ClockConfig(delta0=d, kappa_conv=0.0)).run()["trajectory"]
        nulls[str(d)] = all(np.array_equal(o[k], base[k]) for o in (nJ, nK) for k in ("clock", "theta", "rho", "chi", "S", "V"))
    return {"what": "comprobación previa a congelar T-CONV-2 con integradores adaptativos independientes (acta del 17-dic, "
                    "§1.5); ningún brazo corrido",
            "agreement_thresholds": AGREE, "methods": list(METHODS), "rtol": RTOL, "default_clock": clock,
            "null_controls_identical": nulls, "synthetic": syn,
            "all_pass": bool(all(c["all_agree"] and c["setup"]["params_equal"] and c["setup"]["T0_rel_diff"] < 1e-10
                                 for c in clock) and syn["rotation"]["ok"] and syn["narrow_excursion"]["events_ok"]
                             and all(nulls.values())),
            "stiffness": "Radau y BDF se corren siempre; compara sus evaluaciones con las de RK45 y DOP853 para ver si hay rigidez"}


def render(doc: dict) -> str:
    L = ["# T-CONV-2 — integradores adaptativos frente al reloj del repositorio (antes de congelar)", "",
         doc["what"] + ".", "", f"Umbrales de acuerdo declarados: {doc['agreement_thresholds']}; rtol = {doc['rtol']}.", "",
         f"**Pasa todo: {'sí' if doc['all_pass'] else 'NO'}.**", "",
         "| δ₀ | método | éxito | evaluaciones | ρ (rel) | θ (abs) | χ (rel) | S (abs) | T (rel) | V (rel) | acuerdo |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in doc["default_clock"]:
        for m, r in c["methods"].items():
            d = r["max_diff"]
            L.append(f"| {c['delta0']} | {m} | {r['success']} | {r['nfev']} | {d['rho_rel']:.1e} | {d['theta_abs']:.1e} | "
                     f"{d['chi_rel']:.1e} | {d['S_abs']:.1e} | {d['T_rel']:.1e} | {d['V_rel']:.1e} | {r['agree']} |")
        L.append(f"| {c['delta0']} | repositorio (RK4) | — | {c['repo']['rhs_evaluations']} | — | — | — | — | — | — | — |")
    L += ["", "Configuración recalculada de forma independiente: " + "; ".join(
        f"δ₀ = {c['delta0']}: T₀ {c['setup']['T0_rel_diff']:.1e} (rel), ρ_esc {c['setup']['rho_esc_rel_diff']:.1e} (rel), "
        f"parámetros iguales {c['setup']['params_equal']}" for c in doc["default_clock"]) + ".", "",
          f"Controles nulos (J = 0, κ̂ = 0) idénticos al reloj por defecto: {doc['null_controls_identical']}.", ""]
    s = doc["synthetic"]
    L += [f"- Rotación uniforme: evento en σ = {s['rotation']['event_sigma']:.12f} frente a {s['rotation']['exact_sigma']:.12f} "
          f"(error {s['rotation']['abs_error']:.1e}).",
          f"- Excursión estrecha (anchura {s['narrow_excursion']['width']}, muestreo {s['narrow_excursion']['sample_spacing']}): "
          f"eventos {['%.9f' % t for t in s['narrow_excursion']['event_crossings']]} frente a los exactos "
          f"{['%.9f' % t for t in s['narrow_excursion']['exact_crossings']]}; el detector por muestras la ve: "
          f"{s['narrow_excursion']['sampled_detector_sees_it']}; marca de riesgo: {s['narrow_excursion']['subsample_risk_flag']}. "
          f"{s['narrow_excursion']['reading']}.", "", doc["stiffness"] + "."]
    return "\n".join(L) + "\n"


def main() -> int:
    doc = build()
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT.with_suffix(".md").write_text(render(doc), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)} sha256 {hashlib.sha256(OUT.read_bytes()).hexdigest()}; pasa todo: {doc['all_pass']}")
    return 0 if doc["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
