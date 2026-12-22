"""T-CONV-2-R2: integración independiente de los brazos b (circulación J∇C, C = V) y c (corriente κ·Σ̇·ê_E), con métodos
adaptativos y rígidos y detección de eventos (acta de continuación del autor del 19-dic, §1).

LO QUE PIDE EL ACTA (literal). «Estudia integradores adaptativos y rígidos, convergencia, detección de eventos y
persistencia de los cruces.»

Posterior y no ciega, sin letra. No usa core/s_clock.py: reescribe el paisaje, el flujo, las ligaduras y el reloj.

VARIABLES REDUCIDAS. Con x = Φ/√δ₀, s = σ·δ₀² y v = V/δ₀³, el Basal es v = ½m̄²r² − ¼b̄r⁴ + C0·r⁶/6 − ε·(x_M − x_E)/√2, y
δ₀ solo queda en ε = ē·√δ₀. La circulación y la corriente de conversión no llevan más δ₀:
    b: dx/ds = −g + J·(g_E, −g_M);      c: dx/ds = −g + k·|g|²·ê_E, con k = κ̂·r₊/t₀;      g = ∇v.
El reloj es f = (v_fv − v)/t₀ y el descenso se detiene en f = 1 − ε_res, como en T-CONV-2.

SISTEMA HÍBRIDO. El dominio físico es x_M ≥ 0, x_E ≥ 0. Sobre la frontera, la componente saliente se anula. Aquí la
ligadura es un estado discreto con eventos de entrada y salida: interior ('I'), x_E = 0 ('E0', el polo de masa, θ = 0) y
x_M = 0 ('M0', el polo de espacio, θ = π/2). Un cruce es una raíz de x_M − x_E. Se buscan también los extremos de esa
diferencia, para no perder un cruce doble dentro de un paso.

LO QUE EXPLICA.
1. Brazo b. En el interior, J∇v ⊥ ∇v y v baja siempre: no hay giro sostenido. Con |J| grande, la trayectoria acaba en un
   punto fijo de la frontera θ = 0, donde −g_M + J·g_E = 0 y la ligadura anula la otra componente
   (`boundary_fixed_point`). Está más allá del vacío, y su f* < 1 baja con |J|. Si f* < 1 − ε_res, la parada congelada no
   se alcanza nunca. En ese punto el trabajo W_J del libro del reloj crece con σ, pero la velocidad total es nula.
2. Brazo c. Con r grande, dx_E/ds ≈ k·C0²·r¹⁰ y el campo diverge en un s finito, r ~ (s* − s)^{−1/9}. Hay un umbral de κ̂
   por debajo del cual la trayectoria vuelve al polo de masa.

Estatuto: comprobación interna (E8). No cambia la letra congelada de T-CONV-2 ni ninguna de sus reglas.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

RT2 = math.sqrt(2.0)
METHODS = ("DOP853", "LSODA", "Radau", "BDF")
R_BLOWUP = 1e3            # r a partir del cual se da por divergente (la cola que falta en s es 1/(9·k·C0²·r⁹))
V_FIXED = 1e-9            # velocidad (reducida) por debajo de la cual un punto de la frontera se da por fijo


class ReducedLandscape:
    """El Basal en variables reducidas, sobre el rayo θ = 0 y en el plano, con el término no gradiente del brazo."""

    def __init__(self, delta0: float, arm: str, scale: float, m_bar=1.0, b_bar=3.0, e_bar=1.0, C0=1.0, eps_res=1e-3):
        if arm not in ("b", "c"):
            raise ValueError(f"brazo desconocido: {arm}")
        self.m2, self.b, self.C0, self.eps = m_bar ** 2, b_bar, C0, e_bar * math.sqrt(delta0)
        disc = math.sqrt(9 * b_bar ** 2 - 20 * C0 * self.m2)
        r_pk, r_vl = math.sqrt((3 * b_bar - disc) / (10 * C0)), math.sqrt((3 * b_bar + disc) / (10 * C0))

        def dv(r):
            return self.g(r, 0.0)[0]
        self.r_fv = brentq(dv, 0.0, r_pk, xtol=1e-15)
        r_bar = brentq(dv, r_pk, r_vl, xtol=1e-15)
        self.r_tv = brentq(dv, r_vl, 10.0 * r_vl, xtol=1e-15)
        self.v_fv = self.v(self.r_fv, 0.0)
        self.t0 = self.v_fv - self.v(self.r_tv, 0.0)
        self.r_esc = brentq(lambda r: self.v(r, 0.0) - self.v_fv, r_bar, self.r_tv, xtol=1e-15)
        self.J = float(scale) if arm == "b" else 0.0
        self.k = float(scale) * self.r_tv / self.t0 if arm == "c" else 0.0
        self.f_stop = 1.0 - eps_res

    def v(self, M, E):
        x = M * M + E * E
        return 0.5 * self.m2 * x - 0.25 * self.b * x * x + self.C0 * x ** 3 / 6.0 - self.eps * (M - E) / RT2

    def g(self, M, E):
        x = M * M + E * E
        R = self.m2 - self.b * x + self.C0 * x * x
        return R * M - self.eps / RT2, R * E + self.eps / RT2

    def velocity(self, M, E, mode="I"):
        """dx/ds, con la componente saliente anulada en la frontera del modo."""
        gM, gE = self.g(M, E)
        a, b = -gM + self.J * gE, -gE - self.J * gM + self.k * (gM * gM + gE * gE)
        return (a, 0.0) if mode == "E0" else (0.0, b) if mode == "M0" else (a, b)

    def f(self, M, E):
        return (self.v_fv - self.v(M, E)) / self.t0


def _roots(sol, fun, nodes) -> list:
    """Raíces de fun(y(τ)) entre nodos consecutivos con cambio de signo, sobre la salida densa: (τ, sentido)."""
    vals = [fun(sol.sol(t)) for t in nodes]
    out = []
    for t1, t2, a, b in zip(nodes[:-1], nodes[1:], vals[:-1], vals[1:], strict=True):
        if a * b < 0.0:
            out.append((brentq(lambda t: fun(sol.sol(t)), t1, t2, xtol=1e-14, rtol=1e-14), 1 if b > a else -1))
    return out


def integrate(arm: str, delta0: float, scale: float, method: str = "DOP853", rtol: float = 1e-10, atol: float = 1e-13,
              find_extrema: bool = True, tau_max: float = 1e6) -> dict:
    """Integra un brazo desde el punto de escape hasta la parada (f = 1 − ε_res), un punto fijo de la frontera o la
    divergencia. El parámetro es τ, con ds/dτ = 1/(1 + |dx/ds|), que hace finita la divergencia. Con find_extrema = False
    los cruces se buscan solo entre los pasos del integrador (el mutante del test)."""
    P = ReducedLandscape(delta0, arm, scale)
    M, E, s, S_int, tau = P.r_esc, 0.0, 0.0, 0.0, 0.0
    mode = "E0" if P.velocity(M, E)[1] <= 0.0 else "I"
    ups, downs, modes, nfev, chi_min = [], [], [], 0, M - E

    def result(outcome):
        f_end = P.f(M, E)
        return {"arm": arm, "delta0": delta0, "scale": scale, "method": method, "outcome": outcome,
                "S_ups": ups, "S_downs": downs, "S_end": float(f_end), "s_end": float(s), "modes": modes, "nfev": nfev,
                "theta_end": math.atan2(max(E, 0.0), max(M, 0.0)), "chi_min": float(chi_min / RT2),
                # la entropía producida menos el trabajo del término no gradiente, frente a f − f₀
                "closure": None if outcome == "divergencia" else float(abs(f_end - P.f(P.r_esc, 0.0) - S_int))}

    for _ in range(100):
        modes.append(mode)

        def rhs(_t, y, mode=mode):
            m, e = (y[0], 0.0) if mode == "E0" else (0.0, y[1]) if mode == "M0" else (y[0], y[1])
            a, b = P.velocity(m, e, mode)
            n = 1.0 + math.hypot(a, b)
            gM, gE = P.g(m, e)
            return [a / n, b / n, 1.0 / n, -(gM * a + gE * b) / (P.t0 * n)]

        def stop(_t, y):
            return P.f(y[0], y[1]) - P.f_stop

        def blow(_t, y):
            return math.hypot(y[0], y[1]) - R_BLOWUP
        if mode == "I":
            def e1(_t, y):                                  # llega a θ = 0
                return y[1]

            def e2(_t, y):                                  # llega a θ = π/2
                return y[0]

            def e3(_t, y):                                  # extremo de x_M − x_E
                a, b = P.velocity(y[0], y[1])
                return a - b
            spec = ((e1, True, -1), (e2, True, -1), (e3, False, 0))
        else:
            def e1(_t, y, mode=mode):                       # la componente anulada cambia de signo: sale de la frontera
                return P.velocity(y[0], 0.0)[1] if mode == "E0" else P.velocity(0.0, y[1])[0]

            def e2(_t, y, mode=mode):                       # punto fijo de la frontera
                return max(abs(c) for c in P.velocity(y[0], y[1], mode)) - V_FIXED
            spec = ((e1, True, 1), (e2, True, -1))
        events = [stop, blow]
        stop.terminal, stop.direction = True, 1
        blow.terminal, blow.direction = True, 1
        for ev, terminal, direction in spec:
            ev.terminal, ev.direction = terminal, direction
            events.append(ev)
        sol = solve_ivp(rhs, (tau, tau_max), [M, E, s, S_int], method=method, rtol=rtol, atol=atol, events=events,
                        dense_output=True)
        nfev += int(sol.nfev)
        if mode == "I":
            ext = list(sol.t_events[4]) if find_extrema else []
            nodes = sorted({float(t) for t in sol.t} | {float(t) for t in ext if sol.t[0] < t < sol.t[-1]})
            for t, sense in _roots(sol, lambda y: y[0] - y[1], nodes):
                y = sol.sol(t)
                (downs if sense > 0 else ups).append(float(P.f(y[0], y[1])))
            chi_min = min([chi_min] + [float(np.subtract(*sol.sol(t)[:2])) for t in nodes])
        tau, (M, E, s, S_int) = sol.t[-1], (float(q) for q in sol.y[:, -1])
        if len(sol.t_events[0]):
            return result("descarga")
        if len(sol.t_events[1]):
            return result("divergencia")
        if mode == "I" and len(sol.t_events[2]):
            mode, E = "E0", 0.0
        elif mode == "I" and len(sol.t_events[3]):
            mode, M = "M0", 0.0
        elif mode != "I" and len(sol.t_events[3]):
            return result("punto fijo en θ = 0" if mode == "E0" else "punto fijo en θ = π/2")
        elif mode != "I" and len(sol.t_events[2]):
            mode = "I"
        else:
            return result("sin final")
    return result("demasiados tramos")


# ------------------------------------------------------------------ formas cerradas y umbrales
def boundary_fixed_point(delta0: float, J: float) -> dict:
    """El punto fijo del brazo b en θ = 0: g_M = J·g_E con g_E = ε/√2. Devuelve r* y su f*. La ligadura lo sostiene porque
    la otra componente, −g_E − J·g_M = −(ε/√2)(1 + J²), apunta hacia fuera."""
    P = ReducedLandscape(delta0, "b", J)
    target = J * P.eps / RT2
    r = brentq(lambda q: P.g(q, 0.0)[0] - target, P.r_tv, 100.0, xtol=1e-15)
    return {"r": r, "r_over_r_tv": r / P.r_tv, "f": P.f(r, 0.0), "outward": P.velocity(r, 0.0)[1]}


def boundary_threshold(delta0: float, eps_res: float = 1e-3) -> float:
    """|J| a partir del cual f* < 1 − ε_res: por encima, la parada del reloj no se alcanza si se llega al punto fijo."""
    return brentq(lambda J: boundary_fixed_point(delta0, J)["f"] - (1.0 - eps_res), 1e-3, 1e3)


def _bisect(cond, lo: float, hi: float, rel: float = 1e-8) -> tuple:
    """Bisección en escala logarítmica de una condición falsa en lo y cierta en hi."""
    if cond(lo) or not cond(hi):
        raise ValueError("la condición no cambia en el intervalo")
    while hi / lo - 1.0 > rel:
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if cond(mid) else (mid, hi)
    return lo, hi


def crossing_threshold(arm: str, delta0: float, lo: float = 0.05, hi: float = 20.0) -> dict:
    """La menor escala con la que la trayectoria cruza la diagonal, y el S de ese primer cruce, tangente."""
    s = _bisect(lambda q: bool(integrate(arm, delta0, q)["S_ups"]), lo, hi)[1]
    return {"scale": s, "S_first_up": integrate(arm, delta0, s)["S_ups"][0]}


def divergence_threshold(delta0: float, lo: float = 0.05, hi: float = 20.0) -> float:
    """El κ̂ del brazo c a partir del cual el campo diverge en un σ finito."""
    return _bisect(lambda q: integrate("c", delta0, q)["outcome"] == "divergencia", lo, hi, rel=1e-6)[1]
