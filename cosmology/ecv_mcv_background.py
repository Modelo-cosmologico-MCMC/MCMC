"""Fondo cosmológico y crecimiento lineal con conversión ECV–MCV (R8 del plan del 11-nov-2026). Sin datos y sin letra.

QUÉ ES. El instrumento físico de la prueba «ley Q frente a (w0, wa)»: el fondo que responde a una ley de conversión entre
la Energía Cuántica Virtual (ECV) y la Masa Cuántica Virtual (MCV) conservando la energía total, los brazos del catálogo
de cosmology/halo_exchange.py y el crecimiento lineal con los cierres de la decisión 3 del autor (14-nov-2026). Este módulo
no lee ningún dato observacional. La estadística vive en cosmology/ecv_mcv_inference.py y la letra es de la preinscripción.

EL FONDO (ec. 7 del bloque del 24-oct, la de cosmology/halo_exchange.py):

    ρ̇_M + 3Hρ_M = +Q,    ρ̇_E = −Q,    Q = q(z)·H·ρ_E   (+ κ·H0·ρ_c0 en el control fenomenológico),

con los bariones (∝ a⁻³) y la radiación (∝ a⁻⁴) conservados aparte. En u = ln(1 + z) y en unidades de ρ_c0 (y = ρ/ρ_c0),
H se cancela y con κ = 0 el fondo es una cuadratura exacta:

    y_E(u) = Ω_E0·exp(∫₀ᵘ q du'),    M(u) ≡ y_M·a³ = Ω_M0 − ∫₀ᵘ q·y_E·e^{−3u'} du',
    E² = Ω_b·e^{3u} + Ω_r·e^{4u} + M·e^{3u} + y_E,

con el cierre plano impuesto HOY (Ω_E0 = 1 − Ω_m − Ω_r, Ω_M0 = Ω_m − Ω_b), de modo que E(0) = 1 exactamente. La ley actúa
desde z_ini; antes, Q = 0 y la física es la estándar con la materia temprana Ω_b + M(z_ini), que es la que ve el CMB. La
conservación hace que dE²/du = 3(y_b + y_M) + 4y_r no contenga a Q. El integrador de EDO (obligatorio con κ ≠ 0, donde H no
se cancela) sirve además de comprobación independiente de la cuadratura.

APROXIMACIÓN DECLARADA (primer orden en la ley). Los perfiles q_ley(z) se calculan una vez en el fondo fiducial de Planck
2018, como en PR-65, y el fondo responde exactamente a ellos: no se recalculan la función de masa ni las tasas por halo en
el fondo modificado. El error es de segundo orden en la conversión.

LOS BRAZOS. El principal es el contacto, q = ξ·q_Tc − q_E2: la condensación lleva la constante ξ y la evaporación E2 no
lleva constante (su normalización la fija la ley del borde). Los secundarios son las leyes sueltas y las combinaciones de
dos sentidos del catálogo, sin duplicar las equivalentes: E4 está acotada por F_BH = 10⁻⁵ y es indistinguible de Q = 0, así
que X+E4 ≡ X. El control fenomenológico es la conversión constante en tiempo cósmico (ρ̇_E = −κ·H0·ρ_c0) con la energía
entrando en la MCV; no es una ley del catálogo y no lleva letra.

EL CRECIMIENTO (x = ln a, Θ = θ/H, ν = δV/ρ_c0 con V la densidad de ECV):

    δ_b' = −Θ,    δ_M' = −Θ − (1 − b)·γ·δ_M,    ν' = −b_ν·(Q/Hρ_c0)·δ_M,    γ = Q/(Hρ_M),
    Θ' = −(2 + dlnE/dx)·Θ − (3/2)·(y_M·δ_M + y_b·δ_b − 2ν)/E².

  - Cierre «halos» (principal, decisión 3): δQ = Q·δ_M, b = 1. La masa convertida aparece donde están los halos y el
    contraste no se diluye.
  - Cierre «homogeneo» (sensibilidad): δQ = 0, b = 0. Es el vacío interactuante geodésico de la literatura.
  - El déficit de ECV. Con el vacío puro (T = −V·g) la conservación covariante fija el intercambio, Q_μ = −∇_μV: la energía
    que gana la MCV en un sitio la pierde la ECV en ese mismo sitio. Con el cierre «halos» queda un déficit δV ligado a
    cada halo, que gravita con peso −2 (ρ + 3p de la ECV): es la variante «ligado» (b_ν = 1). La variante «reservorio»
    (b_ν = 0) supone que la ECV se rehomogeneiza, lo que exige un flujo de energía en la ECV cuyo momento la ontología no
    especifica. La condición de crecimiento de la preinscripción se evalúa con las dos.
  - Lo que NO se resuelve. Si el déficit δV fuera un campo suave a gran escala y no una estructura compensada alrededor
    de cada halo, su gradiente ejercería sobre la materia la fuerza ∇V/ρ_M, que crece como k²: gradient_force_scale da el
    número de onda por encima del cual superaría a la gravedad. La formulación de halo compensado supone que esa fuerza es
    interna al sistema halo + burbuja y no deja fuerza neta a gran escala; es una hipótesis declarada, no una derivación.

fσ8 se lee de la velocidad, que es lo que miden las distorsiones en el espacio de redshifts: fσ8(z) = σ8,fid·(−Θ(z))/δ_fid(0),
con la misma amplitud primordial que el fiducial de Planck 2018 (σ8,fid = 0.811) y las mismas condiciones iniciales.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

from cosmology.extended_likelihoods import N_EFF, OMEGA_GAMMA_H2
from cosmology.halo_exchange import COSMO, combine, two_way_catalogue

N_U = 513                                  # rejilla uniforme en u = ln(1 + z) ∈ [0, ln(1 + z_ini)]; impar (Simpson)
C_KMS = 299792.458
OMEGA_R_H2 = OMEGA_GAMMA_H2 * (1.0 + 0.2271 * N_EFF)      # fotones + neutrinos sin masa, como en extended_likelihoods
SIGMA8_FID = COSMO["sigma8"]
CLOSURES = ("halos", "homogeneo")
DEFICITS = ("ligado", "reservorio")
_GL_X, _GL_W = np.polynomial.legendre.leggauss(48)
TRAP_CONSTANT = {"T1": "xi_t", "T2": "xi_t", "T3": "xi_s", "T4": "xi_4", "Tc": "xi"}
ESCAPE_CONSTANT = {"E1": "xi_e", "E2": None, "E3": "xi_e", "E4": None}


def _cumsimpson(f: np.ndarray, h: float) -> np.ndarray:
    """Integral acumulada O(h⁴) en una rejilla uniforme de tamaño impar: Simpson por pares y (5, 8, −1)/12 en los impares."""
    out = np.empty_like(f, dtype=float)
    out[0] = 0.0
    e0, mid, e2 = f[0:-1:2], f[1::2], f[2::2]
    out[2::2] = np.cumsum(h / 3.0 * (e0 + 4.0 * mid + e2))
    out[1::2] = out[0:-1:2] + h / 12.0 * (5.0 * e0 + 8.0 * mid - e2)
    return out


def _gauss(f, a: float, b: float) -> float:
    half, mid = 0.5 * (b - a), 0.5 * (b + a)
    return float(half * np.sum(_GL_W * f(mid + half * _GL_X)))


def _hermite(u0: float, du: float, f: np.ndarray, df: np.ndarray, uq: np.ndarray) -> np.ndarray:
    """Interpolación cúbica de Hermite en una rejilla uniforme, con los valores f y las derivadas df en los nodos."""
    s = (uq - u0) / du
    i = np.clip(np.floor(s).astype(int), 0, len(f) - 2)
    t = s - i
    t2, t3 = t * t, t * t * t
    return ((2.0 * t3 - 3.0 * t2 + 1.0) * f[i] + (t3 - 2.0 * t2 + t) * du * df[i]
            + (-2.0 * t3 + 3.0 * t2) * f[i + 1] + (t3 - t2) * du * df[i + 1])


# ------------------------------------------------------------------ la ley de conversión en la rejilla
@dataclass(frozen=True)
class Conversion:
    """q(u) = Q/(Hρ_E) en la rejilla uniforme de u y la tasa constante κ = Q/(H0ρ_c0) del control fenomenológico."""
    u: np.ndarray
    q: np.ndarray
    kappa: float = 0.0

    @property
    def z_ini(self) -> float:
        return float(math.expm1(self.u[-1]))


def u_grid(z_ini: float, n_u: int = N_U) -> np.ndarray:
    if n_u % 2 == 0 or n_u < 5:
        raise ValueError("n_u debe ser impar y al menos 5")
    return np.linspace(0.0, math.log1p(z_ini), n_u)


def no_conversion(z_ini: float = 6.0, n_u: int = N_U) -> Conversion:
    u = u_grid(z_ini, n_u)
    return Conversion(u=u, q=np.zeros_like(u))


def conversion_from_callable(q_of_z, z_ini: float = 6.0, kappa: float = 0.0, n_u: int = N_U) -> Conversion:
    u = u_grid(z_ini, n_u)
    return Conversion(u=u, q=np.asarray(q_of_z(np.expm1(u)), dtype=float) * np.ones_like(u), kappa=float(kappa))


def resample_profiles(profiles: dict, n_u: int = N_U) -> dict:
    """Los perfiles de cosmology.halo_exchange.law_profiles, de su rejilla uniforme en z a la uniforme en u, con un
    interpolador monótono (sin sobreoscilación). Conserva las claves que usa combine."""
    z = np.asarray(profiles["z"], dtype=float)
    u = u_grid(float(z[-1]), n_u)
    zu = np.expm1(u)
    zu[-1] = z[-1]
    out = {k: PchipInterpolator(z, np.asarray(v, dtype=float))(zu) for k, v in profiles.items()
           if isinstance(v, np.ndarray) and k != "z"}
    out["z"], out["u"] = zu, u
    return out


# ------------------------------------------------------------------ los brazos del catálogo
@dataclass(frozen=True)
class Arm:
    """Un brazo de la prueba: sus leyes, su papel y sus constantes libres (las que la preinscripción acota en [0, 1])."""
    name: str
    laws: tuple[str, ...]
    role: str                                   # «principal» o «secundario»
    free: tuple[str, ...]
    label: str = ""


def _free_constants(laws: tuple[str, ...]) -> tuple[str, ...]:
    trap = [x for x in laws if x in TRAP_CONSTANT]
    esc = [x for x in laws if x in ESCAPE_CONSTANT]
    out = []
    if trap:                                    # T3 y Tc comparten ξ_s = ξ (decisión 3 del documento del 24-oct)
        out.append("xi" if "Tc" in trap else TRAP_CONSTANT[trap[0]])
    out += [ESCAPE_CONSTANT[e] for e in esc if ESCAPE_CONSTANT[e]]
    return tuple(out)


def catalogue_arms() -> dict:
    """Los brazos de R8 y las equivalencias registradas. El principal es el contacto (Tc + E2). Los secundarios son las
    leyes sueltas y las combinaciones de dos sentidos de two_way_catalogue; las que llevan E4 no se contrastan aparte,
    porque E4 está acotada por F_BH y es indistinguible de no tenerla."""
    arms = [Arm("Tc+E2", ("Tc", "E2"), "principal", ("xi",), "contacto")]
    equivalent = {"E4": "Q0"}
    for t in ("T1", "T2", "T3", "T4", "Tc"):
        arms.append(Arm(t, (t,), "secundario", _free_constants((t,))))
    arms.append(Arm("T3+Tc", ("T3", "Tc"), "secundario", ("xi",), "barrido y condensación"))
    for e in ("E1", "E2", "E3"):
        arms.append(Arm(e, (e,), "secundario", _free_constants((e,))))
    for combo in two_way_catalogue():
        laws = tuple(combo["laws"])
        if laws == ("Tc", "E2"):
            continue
        if laws[-1] == "E4":
            equivalent[combo["name"]] = "+".join(laws[:-1])
            continue
        arms.append(Arm(combo["name"], laws, "secundario", _free_constants(laws), combo["label"] or ""))
    names = [a.name for a in arms]
    if len(set(names)) != len(names):
        raise RuntimeError("brazos duplicados en el catálogo")
    return {"arms": arms, "equivalent": equivalent}


def arm_constants(arm: Arm, values) -> dict:
    """Las constantes de combine para un brazo: las de atrapamiento comparten el primer valor libre, E1 y E3 llevan el de
    escape y E2 va siempre con 1 (no tiene constante: su normalización es la de la ley del borde)."""
    values = tuple(float(v) for v in values)
    if len(values) != len(arm.free):
        raise ValueError(f"{arm.name} lleva {len(arm.free)} constantes libres, no {len(values)}")
    has_trap = any(x in TRAP_CONSTANT for x in arm.laws)
    out = {}
    for law in arm.laws:
        if law in TRAP_CONSTANT:
            out[law] = values[0]
        elif law in ("E1", "E3"):
            out[law] = values[1 if has_trap else 0]
        elif law == "E2":
            out[law] = 1.0
        else:
            raise ValueError(f"la ley {law} no se contrasta como brazo (E4 es equivalente a no tenerla)")
    return out


def arm_conversion(arm: Arm, values, profiles_u: dict) -> Conversion:
    """La ley q(u) de un brazo, con la composición de cosmology.halo_exchange.combine (el barrido se alimenta de las leyes
    por halo). profiles_u son los perfiles de resample_profiles."""
    return Conversion(u=profiles_u["u"], q=combine(profiles_u, arm_constants(arm, values), sweep_feeds=True))


# ------------------------------------------------------------------ el fondo
@dataclass
class Background:
    """Un fondo resuelto: densidades en unidades de ρ_c0 sobre la rejilla de u y la física estándar antes de z_ini."""
    Omega_m: float
    h: float
    omega_b: float
    u: np.ndarray
    q: np.ndarray
    kappa: float
    yE: np.ndarray
    yM: np.ndarray
    E2: np.ndarray
    dE2du: np.ndarray
    chi: np.ndarray
    Omega_b: float
    Omega_r: float
    M_early: float
    admissible: bool
    w0wa: tuple | None = None
    _splines: dict = field(default_factory=dict, repr=False)

    @property
    def u_ini(self) -> float:
        return float(self.u[-1])

    @property
    def omega_m_early(self) -> float:
        """ω_m que ve el CMB: bariones más la MCV anterior a la conversión."""
        return (self.Omega_b + self.M_early) * self.h ** 2

    @property
    def delta_today(self) -> float:
        """Δ = (ρ_m(0) − ρ_m,CMB(0))/ρ_m(0): la fracción de la materia de hoy que la conversión ha añadido (o quitado)."""
        return (self.Omega_m - self.Omega_b - self.M_early) / self.Omega_m

    def _dark_energy_beyond(self, u):
        if self.w0wa is None:
            return np.full_like(np.asarray(u, dtype=float), self.yE[-1])
        w0, wa = self.w0wa
        u = np.asarray(u, dtype=float)
        return self.yE[0] * np.exp(3.0 * (1.0 + w0 + wa) * u - 3.0 * wa * (1.0 - np.exp(-u)))

    def E2_beyond(self, u):
        u = np.asarray(u, dtype=float)
        return (self.Omega_b + self.M_early) * np.exp(3.0 * u) + self.Omega_r * np.exp(4.0 * u) + self._dark_energy_beyond(u)

    def E2_of_u(self, u):
        """E² en cualquier u ≥ 0: interpolación de Hermite con la derivada exacta dentro de la rejilla y la forma analítica
        más allá de z_ini."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        out = np.empty_like(u)
        inside = u <= self.u_ini
        out[inside] = _hermite(0.0, float(self.u[1] - self.u[0]), self.E2, self.dE2du, u[inside])
        out[~inside] = self.E2_beyond(u[~inside])
        return out

    def E_of_z(self, z):
        return np.sqrt(self.E2_of_u(np.log1p(np.asarray(z, dtype=float))))

    def chi_of_u(self, u):
        """χ = H0·D_M/c = ∫₀ᶻ dz'/E: Hermite sobre la acumulada de Simpson dentro de la rejilla y Gauss–Legendre más allá."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        out = np.empty_like(u)
        inside = u <= self.u_ini
        if "dchi" not in self._splines:
            self._splines["dchi"] = np.exp(self.u) / np.sqrt(self.E2)
        out[inside] = _hermite(0.0, float(self.u[1] - self.u[0]), self.chi, self._splines["dchi"], u[inside])
        for i in np.flatnonzero(~inside):
            out[i] = self.chi[-1] + _gauss(lambda t: np.exp(t) / np.sqrt(self.E2_beyond(t)), self.u_ini, float(u[i]))
        return out

    def chi_of_z(self, z):
        return self.chi_of_u(np.log1p(np.asarray(z, dtype=float)))

    def sound_horizon(self, z_star: float) -> float:
        """H0·r_s(z*)/c = ∫_{z*}^∞ c_s dz/(c·E), con c_s = c/√(3(1 + R_b)) y R_b = (3ω_b/4ω_γ)/(1 + z). Exige z* > z_ini."""
        u0 = math.log1p(z_star)
        if u0 <= self.u_ini:
            raise ValueError("el horizonte sonoro se integra en la física estándar: z* debe quedar por encima de z_ini")
        r_b0 = 3.0 * self.omega_b / (4.0 * OMEGA_GAMMA_H2)

        def f(t):
            return np.exp(t) / np.sqrt(self.E2_beyond(t) * 3.0 * (1.0 + r_b0 * np.exp(-t)))
        cuts = np.array([u0, u0 + 3.0, u0 + 8.0, u0 + 16.0])
        half, mid = 0.5 * np.diff(cuts), 0.5 * (cuts[1:] + cuts[:-1])
        nodes = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
        total = float(np.sum((half[:, None] * _GL_W[None, :]).ravel() * f(nodes)))
        return total + float(f(cuts[-1:])[0])                       # la cola decae como e^{−u}


def solve_background(Omega_m: float, h: float, omega_b: float, conversion: Conversion, method: str = "auto") -> Background:
    """Resuelve el fondo con el cierre plano hoy. method: «cuadratura» (exacta con κ = 0), «edo» (integrador adaptativo,
    obligatorio con κ ≠ 0) o «auto». No lanza excepción si el fondo no es admisible: lo marca (densidades positivas)."""
    if method not in ("auto", "cuadratura", "edo"):
        raise ValueError("method debe ser «auto», «cuadratura» o «edo»")
    u, q = conversion.u, np.asarray(conversion.q, dtype=float)
    if q.shape != u.shape:
        raise ValueError("q debe venir en la rejilla de u")
    Omega_b, Omega_r = omega_b / h ** 2, OMEGA_R_H2 / h ** 2
    oE0, oM0 = 1.0 - Omega_m - Omega_r, Omega_m - Omega_b
    du = float(u[1] - u[0])
    if method == "cuadratura" and conversion.kappa != 0.0:
        raise ValueError("con κ ≠ 0 el fondo no es una cuadratura: usa method = «edo»")
    if method == "edo" or conversion.kappa != 0.0:
        yE, M = _solve_ode(u, q, conversion.kappa, oE0, oM0, Omega_b, Omega_r)
    else:
        yE = oE0 * np.exp(_cumsimpson(q, du))
        M = oM0 - _cumsimpson(q * yE * np.exp(-3.0 * u), du)
    e3 = np.exp(3.0 * u)
    yM = M * e3
    E2 = Omega_b * e3 + Omega_r * np.exp(4.0 * u) + yM + yE
    ok = bool(oE0 > 0.0 and oM0 > 0.0 and np.all(np.isfinite(E2)) and np.min(M) > 0.0 and np.min(yE) > 0.0 and np.min(E2) > 0.0)
    safe = np.where(E2 > 0.0, E2, 1.0)
    return Background(Omega_m=float(Omega_m), h=float(h), omega_b=float(omega_b), u=u, q=q, kappa=float(conversion.kappa),
                      yE=yE, yM=yM, E2=E2, dE2du=3.0 * (Omega_b * e3 + yM) + 4.0 * Omega_r * np.exp(4.0 * u),
                      chi=_cumsimpson(np.exp(u) / np.sqrt(safe), du), Omega_b=Omega_b, Omega_r=Omega_r,
                      M_early=float(M[-1]), admissible=ok)


def _solve_ode(u, q, kappa, oE0, oM0, Omega_b, Omega_r):
    """Las dos ecuaciones del fondo en u, con E del propio estado: dy_E/du = q·y_E + κ/E, dM/du = −(q·y_E + κ/E)·e^{−3u}."""
    q_of_u = PchipInterpolator(u, q)

    def rhs(t, y):
        e2 = Omega_b * math.exp(3.0 * t) + Omega_r * math.exp(4.0 * t) + y[1] * math.exp(3.0 * t) + y[0]
        rate = float(q_of_u(t)) * y[0] + (kappa / math.sqrt(e2) if e2 > 0.0 else 0.0)
        return [rate, -rate * math.exp(-3.0 * t)]
    sol = solve_ivp(rhs, (0.0, float(u[-1])), [oE0, oM0], t_eval=u, method="DOP853", rtol=1e-12, atol=1e-14)
    if not sol.success:
        raise RuntimeError(f"el integrador del fondo no terminó: {sol.message}")
    return sol.y[0], sol.y[1]


def cpl_background(Omega_m: float, h: float, omega_b: float, w0: float, wa: float, z_ini: float = 6.0,
                   n_u: int = N_U) -> Background:
    """El fondo de referencia w0waCDM (CPL), w(a) = w0 + wa·(1 − a), con la materia conservada y la misma interfaz."""
    u = u_grid(z_ini, n_u)
    Omega_b, Omega_r = omega_b / h ** 2, OMEGA_R_H2 / h ** 2
    oE0, oM0 = 1.0 - Omega_m - Omega_r, Omega_m - Omega_b
    a = np.exp(-u)
    yE = oE0 * np.exp(3.0 * (1.0 + w0 + wa) * u - 3.0 * wa * (1.0 - a))
    e3 = np.exp(3.0 * u)
    yM = oM0 * e3
    E2 = Omega_b * e3 + Omega_r * np.exp(4.0 * u) + yM + yE
    ok = bool(oE0 > 0.0 and oM0 > 0.0 and np.all(np.isfinite(E2)) and np.min(E2) > 0.0 and w0 + wa < 0.0)
    safe = np.where(E2 > 0.0, E2, 1.0)
    dE2 = 3.0 * (Omega_b * e3 + yM) + 4.0 * Omega_r * np.exp(4.0 * u) + 3.0 * (1.0 + w0 + wa * (1.0 - a)) * yE
    return Background(Omega_m=float(Omega_m), h=float(h), omega_b=float(omega_b), u=u, q=np.zeros_like(u), kappa=0.0,
                      yE=yE, yM=yM, E2=E2, dE2du=dE2, chi=_cumsimpson(np.exp(u) / np.sqrt(safe), float(u[1] - u[0])),
                      Omega_b=Omega_b, Omega_r=Omega_r, M_early=float(oM0), admissible=ok, w0wa=(float(w0), float(wa)))


def conservation_residual(bg: Background) -> dict:
    """Comprueba la conservación sobre la solución: el balance integral de la MCV y de la ECV, la identidad dE²/du sin Q
    (frente a la derivada numérica de cuarto orden de la propia E²) y el cierre de hoy. Residuos relativos máximos."""
    if bg.w0wa is not None:
        raise ValueError("la comprobación es del fondo con conversión, no del de referencia CPL")
    u, du = bg.u, float(bg.u[1] - bg.u[0])
    rate = bg.q * bg.yE + bg.kappa / np.sqrt(bg.E2)                 # Q/(Hρ_c0)
    gain = _cumsimpson(rate * np.exp(-3.0 * u), du)                 # lo que entra en la MCV, en masa comóvil
    loss = _cumsimpson(rate, du)                                    # lo que sale de la ECV
    M = bg.yM * np.exp(-3.0 * u)
    scale = max(float(np.max(np.abs(gain))), float(np.max(np.abs(loss))), 1e-300)
    fd = (-bg.E2[4:] + 8.0 * bg.E2[3:-1] - 8.0 * bg.E2[1:-3] + bg.E2[:-4]) / (12.0 * du)
    return {"mcv": float(np.max(np.abs((M[0] - M) - gain)) / scale), "ecv": float(np.max(np.abs((bg.yE - bg.yE[0]) - loss)) / scale),
            "dE2du": float(np.max(np.abs(fd / bg.dE2du[2:-2] - 1.0))), "cierre_hoy": float(abs(bg.E2[0] - 1.0)),
            "transferido": scale}


def cross_check(Omega_m: float, h: float, omega_b: float, conversion: Conversion) -> dict:
    """La misma ley resuelta por la cuadratura y por el integrador adaptativo de EDO: diferencias relativas máximas de
    y_E, de la masa comóvil de MCV y de E². Es la comprobación independiente de que la implementación conserva."""
    if conversion.kappa != 0.0:
        raise ValueError("la cuadratura solo existe con κ = 0")
    a = solve_background(Omega_m, h, omega_b, conversion, method="cuadratura")
    b = solve_background(Omega_m, h, omega_b, conversion, method="edo")
    e3 = np.exp(-3.0 * a.u)
    return {"yE": float(np.max(np.abs(a.yE / b.yE - 1.0))), "M": float(np.max(np.abs((a.yM - b.yM) * e3)) / abs(a.M_early)),
            "E2": float(np.max(np.abs(a.E2 / b.E2 - 1.0))), "chi": float(np.max(np.abs(a.chi[1:] / b.chi[1:] - 1.0)))}


# ------------------------------------------------------------------ crecimiento lineal
def solve_growth(bg: Background, closure: str = "halos", deficit: str = "ligado", a_ini: float = 1e-3, n_early: int = 512) -> dict:
    """Integra (δ_b, δ_M, ν, Θ) desde a_ini con δ_b = δ_M = a_ini y Θ = −a_ini (modo creciente de la era de materia), con
    RK4 de paso fijo: en la rejilla de u los nodos pares son los pasos y los impares sus puntos medios, sin interpolar."""
    if closure not in CLOSURES or deficit not in DEFICITS:
        raise ValueError(f"closure ∈ {CLOSURES}, deficit ∈ {DEFICITS}")
    if not bg.admissible:
        raise ValueError("el fondo no es admisible: no se integra el crecimiento")
    b = 1.0 if closure == "halos" else 0.0
    b_nu = 1.0 if (closure == "halos" and deficit == "ligado") else 0.0
    x_early = np.linspace(math.log(a_ini), -bg.u_ini, 2 * n_early + 1)
    ue = -x_early
    E2e = bg.E2_beyond(ue)
    yMe, ybe = bg.M_early * np.exp(3.0 * ue), bg.Omega_b * np.exp(3.0 * ue)
    yre = bg.Omega_r * np.exp(4.0 * ue)
    ug = bg.u[::-1]
    ybg, yrg = bg.Omega_b * np.exp(3.0 * ug), bg.Omega_r * np.exp(4.0 * ug)
    rate_g = (bg.q * bg.yE + bg.kappa / np.sqrt(bg.E2))[::-1]
    X = np.concatenate([x_early, -ug[1:]])
    E2 = np.concatenate([E2e, bg.E2[::-1][1:]])
    yM = np.concatenate([yMe, bg.yM[::-1][1:]])
    yb = np.concatenate([ybe, ybg[1:]])
    yr = np.concatenate([yre, yrg[1:]])
    rate = np.concatenate([np.zeros_like(x_early), rate_g[1:]])
    if bg.w0wa is not None:                                         # CPL: E² y su derivada llevan la energía oscura
        dlnE = -0.5 * np.concatenate([_cpl_dE2du(bg, ue), bg.dE2du[::-1][1:]]) / E2
    else:
        dlnE = -(3.0 * (yb + yM) + 4.0 * yr) / (2.0 * E2)
    A = 2.0 + dlnE
    gM, gb, gnu, gam = 1.5 * yM / E2, 1.5 * yb / E2, 3.0 / E2, (1.0 - b) * rate / yM

    def rhs(i, y):
        return np.array([-y[3], -y[3] - gam[i] * y[1], -b_nu * rate[i] * y[1],
                         -A[i] * y[3] - (gM[i] * y[1] + gb[i] * y[0] - gnu[i] * y[2])])
    y = np.array([a_ini, a_ini, 0.0, -a_ini])
    n_steps = (len(X) - 1) // 2
    hist = np.empty((n_steps + 1, 4))
    hist[0] = y
    for s in range(n_steps):
        i = 2 * s
        hs = X[i + 2] - X[i]
        k1 = rhs(i, y)
        k2 = rhs(i + 1, y + 0.5 * hs * k1)
        k3 = rhs(i + 1, y + 0.5 * hs * k2)
        k4 = rhs(i + 2, y + hs * k3)
        y = y + hs / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        hist[s + 1] = y
    xs = X[::2]
    late = xs >= -bg.u_ini - 1e-12
    uu = -xs[late][::-1]                                            # u ascendente desde hoy hasta z_ini
    H = hist[late][::-1]
    yM_l, yb_l, E2_l = yM[::2][late][::-1], yb[::2][late][::-1], E2[::2][late][::-1]
    dm = (yM_l * H[:, 1] + yb_l * H[:, 0]) / (yM_l + yb_l)
    return {"closure": closure, "deficit": deficit, "u": uu, "z": np.expm1(uu), "delta_b": H[:, 0], "delta_M": H[:, 1],
            "nu": H[:, 2], "Theta": H[:, 3], "delta_m": dm, "f": -H[:, 3] / dm,
            "source_ratio": (yM_l * H[:, 1] + yb_l * H[:, 0] - 2.0 * H[:, 2]) / (yM_l * H[:, 1] + yb_l * H[:, 0]),
            "yM": yM_l, "yb": yb_l, "E2": E2_l}


def _cpl_dE2du(bg: Background, u):
    w0, wa = bg.w0wa
    yE = bg._dark_energy_beyond(u)
    return (3.0 * (bg.Omega_b + bg.M_early) * np.exp(3.0 * u) + 4.0 * bg.Omega_r * np.exp(4.0 * u)
            + 3.0 * (1.0 + w0 + wa * (1.0 - np.exp(-u))) * yE)


@lru_cache(maxsize=1)
def fiducial_growth_today() -> float:
    """δ(0) del fiducial de Planck 2018 (el de cosmology.halo_exchange.COSMO) con las mismas condiciones iniciales: la
    referencia que fija la amplitud primordial común."""
    h = COSMO["h"]
    bg = solve_background(COSMO["Omega_m"], h, COSMO["Omega_b"] * h * h, no_conversion())
    return float(solve_growth(bg)["delta_m"][0])


def f_sigma8(growth: dict, z, delta_fid_today: float, sigma8_fid: float = SIGMA8_FID) -> np.ndarray:
    """fσ8(z) = σ8,fid·(−Θ(z))/δ_fid(0): la velocidad, con la amplitud primordial del fiducial."""
    z = np.asarray(z, dtype=float)
    if np.any(z > growth["z"][-1]) or np.any(z < 0.0):
        raise ValueError("z fuera del intervalo resuelto")
    return sigma8_fid * np.interp(np.log1p(z), growth["u"], -growth["Theta"]) / delta_fid_today


def stability_report(growth: dict) -> dict:
    """Las dos magnitudes de la condición de estabilidad sobre [0, z_ini]: el cociente de la fuente efectiva de la gravedad
    (y_M·δ_M + y_b·δ_b − 2ν) frente a la de la materia sola, y el ritmo de crecimiento f = −Θ/δ_m."""
    return {"source_ratio_min": float(np.min(growth["source_ratio"])), "source_ratio_max": float(np.max(growth["source_ratio"])),
            "f_min": float(np.min(growth["f"])), "f_max": float(np.max(growth["f"]))}


def gradient_force_scale(growth: dict) -> dict:
    """Diagnóstico, no condición. Si el déficit de ECV fuese un campo suave y no una estructura compensada ligada a cada
    halo, su gradiente daría a la ecuación de Euler el término −(k·c/aH)²·ν/y_M. Devuelve, hoy, el número de onda comóvil
    k_J (en h/Mpc) por encima del cual ese término superaría a la gravedad, y su signo: «restaurador» (frena el
    crecimiento, ν < 0) o «inestable» (lo amplifica sin cota, ν > 0). Sin déficit, k_J es infinito."""
    nu, yM = float(growth["nu"][0]), float(growth["yM"][0])
    grav = 1.5 * float(growth["yM"][0] * growth["delta_M"][0] + growth["yb"][0] * growth["delta_b"][0]) / float(growth["E2"][0])
    if nu == 0.0:
        return {"k_J_h_per_Mpc": math.inf, "sign": "sin déficit"}
    aH_over_c = 100.0 * math.sqrt(float(growth["E2"][0])) / C_KMS      # en h/Mpc, hoy (a = 1)
    return {"k_J_h_per_Mpc": aH_over_c * math.sqrt(grav * yM / abs(nu)), "sign": "restaurador" if nu < 0.0 else "inestable"}


__all__ = ["Arm", "Background", "CLOSURES", "Conversion", "C_KMS", "DEFICITS", "N_U", "OMEGA_R_H2", "SIGMA8_FID",
           "arm_constants", "arm_conversion", "catalogue_arms", "conservation_residual", "conversion_from_callable",
           "cpl_background", "cross_check", "f_sigma8", "fiducial_growth_today", "gradient_force_scale", "no_conversion",
           "resample_profiles", "solve_background", "solve_growth", "stability_report", "u_grid"]
