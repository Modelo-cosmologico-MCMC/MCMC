"""H-GEN-001H: giro, rotación y colisiones en V2D (acta del autor del 19-dic, §9). Modelo mínimo, sin presuponer el resultado.

LO QUE PIDE EL ACTA. En S₀,₁₀₀ se habilitan el giro y la rotación. La masa central sigue concentrada y adquiere una
dinámica rotacional que puede cambiar la frecuencia y la intensidad de sus colisiones. La energía sigue yendo a los tres
destinos (crear, sellar, propagarse). El acta pide comparar seis casos y comprobar si la rotación aumenta de verdad la
transformación o si aparecen configuraciones que estabilizan el sistema y reducen las colisiones. «No presupongas el
resultado favorable».

EL MODELO (adimensional). Dos poblaciones, PP y AP, de igual masa, en un anillo de radio R alrededor de la masa central:
- autoatracción hacia el centro, de intensidad G;
- velocidades angulares Ω_P y Ω_A;
- frecuencia de colisión entre poblaciones ν = σn·R·|Ω_P − Ω_A|, proporcional a la velocidad tangencial relativa;
- las colisiones intercambian momento angular entre poblaciones, de modo que el total se conserva:
  dΩ_X/dt|col = −k·ν·(Ω_X − Ω̄);
- con masa ½ por población (total 1), la energía cinética relativa K_rel = R²(Ω_P − Ω_A)²/8 se transforma a ritmo
  P = 2k·ν·K_rel, exactamente lo que las colisiones quitan a la rotación. Va a la superficie creada (f_cre), a la
  energía sellada (f_sell) y a la energía dinámica (f_dyn);
- sin pares externos, R²Ω se conserva al cambiar R: dΩ/dt|R = −2Ω·Ṙ/R;
- radial: dV/dt = −G/R² + R·(Ω_P² + Ω_A²)/2, con Ṙ = V + α·f_cre·P. El término α hace que la superficie creada empuje el
  anillo hacia fuera (crecimiento del plano);
- la masa central puede alimentar la rotación relativa con una potencia W (transferencia energética).

LOS SEIS CASOS DEL ACTA (`cases()`), del 2 al 6 con la misma energía inicial de rotación, 0.5:
1. ausencia de rotación: Ω_P = Ω_A = 0;
2. corrotación: Ω_P = Ω_A = Ω₀, en órbita circular;
3. contrarrotación sin autoatracción: Ω_P = −Ω_A = Ω₀ y G = 0;
4. contrarrotación con autoatracción: la misma con G = 1;
5. el caso 4 con transferencia energética desde la masa central (W > 0);
6. el caso 4 con crecimiento y sellado simultáneos (α > 0).

Y un caso más, el genérico: 7, rotación neta con una componente relativa (Ω_P = 1.5, Ω_A = 0.5), que parte de 0.625.
Su control 7n tiene la misma forma con la energía inicial de los demás, 0.5 (Ω_P = 1.5/√1.25, Ω_A = 0.5/√1.25).

LO QUE SE MIDE. La energía transformada E_tr, la frecuencia media de colisión, el estado final (anillo estable, colapso
hacia el centro o expansión) y el reparto entre los tres destinos. Con E_rot = R²(Ω_P² + Ω_A²)/4, E_rad = ½V² y
U = −G/R, la energía mecánica cumple d(E_rot + E_rad + U)/dt = −P + W − α·f_cre·P·V̇ (`energy_balance`). El último
término es el trabajo asociado al crecimiento, W_grow; sin crecimiento (α = 0) es nulo.

CORRECCIONES DEL 19-DIC, TARDE (acta de continuación del autor, §6; docs/decisiones_autor_2026-12-19_continuacion.md).
- **El estado final es el del evento.** Cuando el anillo llega a R_min o a R_max, la integración se detiene entre dos
  muestras. La versión anterior daba la última muestra antes del evento, y la energía transformada dependía del número de
  muestras. Ahora el estado del evento (`sol.t_events`, `sol.y_events`) cierra la trayectoria, y el resultado no depende
  de n ni del integrador.
- **El trabajo del crecimiento** se integra como una variable más, W_grow = −∫α·f_cre·P·V̇ dt, y el balance cierra con él.
- **El colapso depende del corte.** En los casos que caen al centro, la energía transformada al llegar a R_min crece al
  bajar R_min (`sensitivity`): es una medida del corte numérico, no del estado físico en el centro.

Estatuto: comprobación interna (E8), sin datos, con parámetros ilustrativos. Interpretación del autor que orienta el
modelo (acta, §9), no canon.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class Params:
    G: float = 1.0           # autoatracción hacia la masa central
    R0: float = 1.0
    Omega_P: float = 1.0
    Omega_A: float = -1.0
    sigma_n: float = 1.0     # coeficiente de colisión
    k: float = 1.0           # eficacia del intercambio de momento en cada colisión
    f_cre: float = 0.5       # destinos de la energía transformada (acta, §4)
    f_sell: float = 0.3
    f_dyn: float = 0.2
    alpha: float = 0.0       # crecimiento del plano: la superficie creada empuja el anillo (caso 6)
    W: float = 0.0           # potencia que la masa central transfiere a la rotación relativa (caso 5)
    R_min: float = 0.05      # colapso hacia el centro
    R_max: float = 50.0      # expansión
    t_end: float = 40.0


def rhs(t, y, p: Params):
    R, V, wP, wA, A, Es, Ed, Etr = y
    R = max(R, 1e-12)
    d = wP - wA
    nu = p.sigma_n * R * abs(d)
    K_rel = R * R * d * d / 8.0
    P = 2.0 * p.k * nu * K_rel
    Rdot = V + p.alpha * p.f_cre * P
    wbar = 0.5 * (wP + wA)
    drive = (4.0 * p.W / (R * R * d)) if (p.W > 0 and abs(d) > 1e-9) else 0.0   # dK_rel = (R²/4)·Δ·dΔ
    dwP = -p.k * nu * (wP - wbar) - 2.0 * wP * Rdot / R + 0.5 * drive
    dwA = -p.k * nu * (wA - wbar) - 2.0 * wA * Rdot / R - 0.5 * drive
    dV = -p.G / (R * R) + R * (wP * wP + wA * wA) / 2.0
    return [Rdot, dV, dwP, dwA, p.f_cre * P, p.f_sell * P, p.f_dyn * P, P]


def _rhs_with_growth_work(t, y, p: Params):
    """rhs más el trabajo del crecimiento, dW_grow/dt = −α·f_cre·P·V̇: es lo que el crecimiento cambia la energía mecánica."""
    d = rhs(t, y[:8], p)
    R, wP, wA = max(y[0], 1e-12), y[2], y[3]
    delta = wP - wA
    P = 2.0 * p.k * p.sigma_n * R * abs(delta) * R * R * delta * delta / 8.0
    return [*d, -p.alpha * p.f_cre * P * d[1]]


def simulate(p: Params, n: int = 4001, method: str = "DOP853") -> dict:
    """Integra hasta t_end o hasta el evento terminal (colapso en R_min o expansión en R_max). El estado del evento cierra la
    trayectoria, de modo que el estado final no depende de n (corrección del 19-dic, tarde)."""
    def collapse(t, y, p):
        return y[0] - p.R_min
    collapse.terminal, collapse.direction = True, -1

    def escape(t, y, p):
        return y[0] - p.R_max
    escape.terminal, escape.direction = True, 1

    t = np.linspace(0.0, p.t_end, n)
    sol = solve_ivp(_rhs_with_growth_work, (0.0, p.t_end), [p.R0, 0.0, p.Omega_P, p.Omega_A, 0.0, 0.0, 0.0, 0.0, 0.0],
                    t_eval=t, args=(p,), events=(collapse, escape), method=method, rtol=1e-9, atol=1e-12)
    ts, ys = sol.t, sol.y
    event = None
    for k, kind in ((0, "colapso hacia el centro"), (1, "expansión")):
        if sol.t_events[k].size:
            event = {"kind": kind, "t": float(sol.t_events[k][0])}
            if ts.size == 0 or sol.t_events[k][0] > ts[-1]:
                ts = np.append(ts, sol.t_events[k][0])
                ys = np.column_stack([ys, sol.y_events[k][0]])
    R, V, wP, wA, A, Es, Ed, Etr, Wg = ys
    nu = p.sigma_n * R * np.abs(wP - wA)
    state = event["kind"] if event else "anillo ligado"
    return {"t": ts, "R": R, "V": V, "Omega_P": wP, "Omega_A": wA, "nu": nu, "A": A, "Es": Es, "Ed": Ed, "Etr": Etr,
            "W_grow": Wg, "state": state, "event": event, "t_stop": float(ts[-1]), "ok": bool(sol.success)}


def summary(run: dict, p: Params) -> dict:
    t, nu = run["t"], run["nu"]
    E_rot0 = p.R0 ** 2 * (p.Omega_P ** 2 + p.Omega_A ** 2) / 4.0
    L_tot = [float(r * r * (a + b) / 2.0) for r, a, b in zip(run["R"][[0, -1]], run["Omega_P"][[0, -1]],
                                                                run["Omega_A"][[0, -1]], strict=True)]
    span = max(float(t[-1] - t[0]), 1e-12)
    return {"state": run["state"], "t_stop": run["t_stop"], "E_transformed": float(run["Etr"][-1]),
            "growth_work": float(run["W_grow"][-1]), "E_rot0": E_rot0, "mean_collision_rate": float(np.trapezoid(nu, t) / span) if t.size > 1 else 0.0,
            "max_collision_rate": float(nu.max()), "final_collision_rate": float(nu[-1]),
            "destinations": {"creada": float(run["A"][-1]), "sellada": float(run["Es"][-1]), "dinamica": float(run["Ed"][-1])},
            "angular_momentum_initial_final": L_tot, "R_final": float(run["R"][-1])}


def cases(base: Params | None = None) -> dict:
    """Los seis casos del acta, §9, del 2 al 6 con la misma energía inicial de rotación (0.5); el 7, con 0.625, y su
    control 7n con 0.5 (acta de continuación del 19-dic, §6)."""
    b = base or Params()
    frames = {
        "1_sin_rotacion": replace(b, Omega_P=0.0, Omega_A=0.0),
        "2_corrotacion": replace(b, Omega_P=1.0, Omega_A=1.0),
        "3_contrarrotacion_sin_autoatraccion": replace(b, G=0.0),
        "4_contrarrotacion_con_autoatraccion": b,
        "5_con_transferencia_energetica": replace(b, W=0.2),
        "6_con_crecimiento_y_sellado": replace(b, alpha=1.0),
        "7_mixta_rotacion_neta_y_relativa": replace(b, Omega_P=1.5, Omega_A=0.5),
        "7n_mixta_con_la_misma_energia": replace(b, Omega_P=1.5 / np.sqrt(1.25), Omega_A=0.5 / np.sqrt(1.25)),
    }
    return {k: {"params": asdict(p), **summary(simulate(p), p)} for k, p in frames.items()}


def energy_balance(run: dict, p: Params) -> dict:
    """La energía mecánica E_mec = E_rot + E_rad + U al final, frente a la inicial − E_tr + W·t + W_grow. W_grow es el trabajo
    del crecimiento, −∫α·f_cre·P·V̇ dt; sin crecimiento es nulo y el balance es el de antes."""
    R, V, wP, wA, t = run["R"], run["V"], run["Omega_P"], run["Omega_A"], run["t"]
    E = R * R * (wP * wP + wA * wA) / 4.0 + 0.5 * V * V - p.G / R
    E0 = p.R0 ** 2 * (p.Omega_P ** 2 + p.Omega_A ** 2) / 4.0 - p.G / p.R0
    Wg = float(run["W_grow"][-1])
    return {"E_mec_final": float(E[-1]), "expected": float(E0 - run["Etr"][-1] + p.W * t[-1] + Wg),
            "expected_without_growth_work": float(E0 - run["Etr"][-1] + p.W * t[-1]), "growth_work": Wg,
            "E_mec_initial": float(E0)}


def sensitivity(p: Params, R_mins=(0.1, 0.05, 0.02, 0.01), ns=(401, 4001, 40001)) -> dict:
    """La energía transformada en el evento frente al corte R_min y al número de muestras n, y la última muestra antes del
    evento (lo que daba la versión anterior) frente a n."""
    by_rmin = {f"{r:g}": float(simulate(replace(p, R_min=r))["Etr"][-1]) for r in R_mins}
    by_n, last_sample = {}, {}
    for n in ns:
        run = simulate(p, n=n)
        by_n[str(n)] = float(run["Etr"][-1])
        last_sample[str(n)] = float(run["Etr"][-2] if run["event"] else run["Etr"][-1])
    return {"E_transformed_by_R_min": by_rmin, "E_transformed_by_n": by_n, "last_sample_before_event_by_n": last_sample}


def steady_counter_rotation(p: Params) -> float:
    """Con transferencia W y R fijo, la rotación relativa estacionaria cumple W = P = k·σn·R³·|Δ|³/4."""
    return (4.0 * p.W / (p.k * p.sigma_n * p.R0 ** 3)) ** (1.0 / 3.0) if p.W > 0 else 0.0
