# Tensión Primordial completa: serie en √δ₀, definiciones y dependencias (PR-B, 16-dic-2026)

**Expediente.** PR-B del estudio H-GLOBAL-001 (16-dic-2026), bloque P0, con la autorización del autor del 16-dic
(`docs/decisiones_autor_2026-12-16.md`, copia idéntica en las cuatro ramas del bloque; §12 de la primera respuesta:
«Desarrollo matemático… Creación de ramas y PR»). Base: `main` en `e11730c`. Modalidad M2. Principal: físico matemático (III);
revisor: computacional (IV). Una sola IA: los papeles no son revisiones independientes (manual v0.7, §10).

**Estatuto.** Derivación matemática cerrada con verificación numérica (E8). Sin datos, sin letra y sin cambiar ninguna
cifra publicada: el reloj S ya usa la T₀ del paisaje completo y la decisión A del autor (22-sep) ya nombra esa T₀ en el
Lema 10.3.

## 1. Qué decía el corpus y qué había ya en el repositorio

| Pieza | Tratado de Fundamentos (jun-2026) | Repositorio en `e11730c` |
|---|---|---|
| Ley de la Tensión Primordial | Prop. 3.4: T₀ = c̄·δ₀³ | `core.basal.T0_analytic`; exacta sin inclinación (`T0_scaling_3_4`, error < 10⁻⁹) |
| Inclinación −η·χ | «subdominante, O(δ₀^{7/2})» | κ₁·√δ₀ relativa a T₀, κ₁ = 1.361 (`core.s_clock.kappa1_tilt`, errata 2 de la v36) |
| T₀ del reloj S y del Lema 10.3 | — | la del paisaje completo, V_fv − V_tv (decisión A del autor, 22-sep) |
| Residuo del falso vacío | Prop. 3.4: ⟨χ⟩ ≃ (ē/m̄²)·δ₀ | la mitad dentro de C4, (ē/2m̄²)·δ₀, con su primer orden 1.5·δ₀ (errata 1, `chi_residue_c4`) |
| Dominio metastable | — | δ₀ < δ₀_max = 2·g_max²/ē² = 0.10278 (forma cerrada y bisección) |

El estudio H-GLOBAL-001 presenta el factor dos del residuo y la desviación de T₀ como hallazgos de su revisión: ya
estaban en el repositorio desde noviembre y septiembre. Lo que este PR añade es lo que faltaba: la serie completa con
coeficientes cerrados, su dominio de validez, una tabla única de las «tensiones» y el mapa de qué resultados dependen de
cuál.

## 2. Derivación

En el rayo θ y con ρ = √δ₀·u, el Basal con la inclinación es

    V(u) = δ₀³·[f(u) − a·u],   f(u) = ½m̄²u² − ¼b̄u⁴ + (C0/6)u⁶,   a = ē_θ·√δ₀/√2,   ē_θ = ē·(cos θ − sin θ).

Para cada mínimo u* de f, el mínimo de f(u) − a·u junto a u* vale (teorema de la envolvente, dG/da = −u(a))

    G(a) = f(u*) − a·u* − a²/(2f₂) + f₃·a³/(6f₂³) − (f₃²/(8f₂⁵) − f₄/(24f₂⁴))·a⁴ + O(a⁵),

con f₂, f₃, f₄ las derivadas de f en u*. El falso vacío nace en u* = 0 (f₂ = m̄², f₃ = 0, f₄ = −6b̄) y el vacío
verdadero en u₊ = √κ₊, con f(u₊) = −c̄. Restando, T₀ = δ₀³·(G_fv − G_tv):

    T₀/(c̄δ₀³) = 1 + κ₁√δ₀ + κ₂δ₀ + κ₃δ₀^{3/2} + κ₄δ₀² + O(δ₀^{5/2})

| Coeficiente | Forma cerrada | Formas por defecto |
|---|---|---|
| κ₁ | ē_θ·u₊/(√2·c̄) | +1.36068 |
| κ₂ | ē_θ²·(1/f₂ − 1/m̄²)/(4c̄) | −0.27192 |
| κ₃ | −ē_θ³·f₃/(12√2·c̄·f₂³) | −0.00243 |
| κ₄ | ē_θ⁴·(f₃²/(8f₂⁵) − f₄/(24f₂⁴) − b̄/(4m̄⁸))/(4c̄) | −0.22256 |

f₂ = 11.708, f₃ = 55.597 y f₄ = 139.08 en u₊ con las formas por defecto. El falso vacío aporta −a²/(2m̄²) − b̄a⁴/(4m̄⁸)
al numerador; el resto viene del desplazamiento del vacío verdadero. La serie del falso vacío tiene radio de
convergencia a_c = g_max (la espinodal): converge en todo el dominio metastable y más despacio al acercarse a δ₀_max.

El residuo del falso vacío sale de invertir f′(u) = m̄²u − b̄u³ + C0u⁵ = a:

    χ_fv = (ē/2m̄²)·δ₀·[1 + (b̄ē²/2m̄⁶)·δ₀ + ((3b̄² − C0m̄²)ē⁴/4m̄¹²)·δ₀² + O(δ₀³)] = (ē/2m̄²)·δ₀·[1 + 1.5·δ₀ + 6.5·δ₀² + …]

Los coeficientes crecen como 1/δ₀_max: la serie converge con razón ≈ δ₀/δ₀_max (0.54 en δ_H = 0.0554).

## 3. Comprobación numérica

`python scripts/run_primordial_tension.py` → `results/2026-12-16_primordial_tension/tabla.md` (determinista):

| δ₀ | T₀ completa / ley 3.4 | error de la serie con orden 1 / 2 / 4 | barrera / T₀ |
|---|---|---|---|
| 0.001 | 1.042756 | 2.6×10⁻⁴ / 2.9×10⁻⁷ / 6.2×10⁻¹⁰ | 0.088 |
| 0.003 | 1.073709 | 7.6×10⁻⁴ / 2.3×10⁻⁶ / 1.7×10⁻⁸ | 0.075 |
| 0.01 | 1.133323 | 2.4×10⁻³ / 2.2×10⁻⁵ / 6.0×10⁻⁷ | 0.054 |
| 0.0554 | 1.304339 | 1.2×10⁻² / 6.6×10⁻⁴ / 1.1×10⁻⁴ | 0.011 |
| 0.1027 | 1.404085 | 2.3×10⁻² / 2.9×10⁻³ / 1.2×10⁻³ | 0.000 |

Las cifras 1.073709 / 1.133323 / 1.304339 son las del borrador de T-CONV-2 (reloj por defecto): la serie las explica
hasta 10⁻⁴. Hacia δ₀ → 0⁺ el error del orden 4 baja como δ₀³ (pendiente medida > 2.4, test). Por encima de δ₀_max
no hay falso vacío.

## 4. Las «tensiones» del programa

Todas son diferencias del Potencial Basal entre puntos del Plano Dual en C4. Ninguna presupone energía clásica antes
de Florencia: son la medida de la tensión que el Camino descarga, en las unidades del Basal.

| Nombre | Definición operativa | Dónde vive | Valor en δ_H = 0.0554 |
|---|---|---|---|
| Canónica (ley 3.4) | c̄·δ₀³; exacta para la parte neutra (η = 0) | `core.basal.T0_analytic` | 1.430×10⁻⁴ |
| Completa | V_fv − V_tv con la inclinación | `core.s_clock.radial_landscape`, `core.primordial_tension.T0_exact` | 1.865×10⁻⁴ (+30.4 %) |
| Disponible para el Camino | V(ρ_esc) − V_tv desde el punto de escape | ídem | = completa (diferencia < 10⁻¹⁹) |
| Barrera | V_barrera − V_fv; no se descarga | ídem | 1.1 % de la completa |
| Trabajo de los acoplos que fluyen | W_J + W_conv + W_tilt de una corrida | identidad del reloj S = f − f₀ + W/T₀ | depende de la corrida |
| Residual | V(estado final) − V_tv al terminar un descenso | estado entregado por el reloj | 0 si el descenso termina |
| Presupuesto por colapso | fracción de la descarga en cada sello | pesos de la cascada (R6, T-CASC-1) | calibrado, no derivado |

## 5. Mapa de dependencias

| Sector | Qué T₀ usa | ¿Hay que repetir algo? |
|---|---|---|
| Reloj S (`core/s_clock.py`) | completa como unidad de S; publica la ley y κ₁ | No |
| R6 (cascada, #71) | `tension_reference = measured` (completa) en las corridas con letra; la ley solo en 10 corridas de sensibilidad | No |
| T-CASC-1 (borrador) | `measured` | No |
| T-CONV-2 (borrador) | criterio frente al reloj por defecto (completa); la desviación de la ley se publica aparte | PR-C añade la serie como tercera referencia, sin letra |
| Florencia (`S_flip_first_order`) | no usa T₀ | No |
| Ley de Cronos (`cronos/`) | no usa T₀ | No |
| Victoria (`core/delta0_circle.py`) | W_max con la completa (decisión A); `W_max_required` conserva la ley | No en W_max. El cociente T₀(δ_H)/T₀(0.012) de las consecuencias de la ronda 4 usa la ley (113.7); con la completa es 130.2. Propuesta: publicar los dos, como `W_max_required_both` |
| Imperfección heredada | W_max con la completa | No |

Ningún experimento congelado usa la ley donde debía usar la completa. La única cifra que conviene publicar doble es el
cociente de la ronda 4.

## 6. Objeciones y contraejemplos

1. **¿Es la serie un artefacto del rayo θ = 0?** No: los coeficientes llevan ē_θ = ē·(cos θ − sin θ) y se anulan sobre
   la diagonal, donde el origen es el falso vacío exacto (test). En C4 el falso vacío está sobre la frontera φ_E = 0
   (condición de Karush–Kuhn–Tucker: ∂V/∂φ_E = η/√2 > 0 allí), así que el rayo θ = 0 es el del dominio físico.
2. **¿Converge cerca de δ₀_max?** Sí, pero despacio: el orden 4 deja 1.2×10⁻³ en δ₀ = 0.1027. La razón es la
   espinodal, que es un punto de rama de la serie del falso vacío.
3. **¿Cambia algo si el Basal tiene el término angular ½μ²χ²?** El término es par y suma ½μ²(cos θ − sin θ)²ρ²/2 a
   la masa del rayo: cambia m̄² por m̄² + μ̂²/2 en el falso vacío. La serie de este PR es la del Basal sin término
   angular (la del reloj por defecto); con `angular_A ≠ 0` hay que rehacer κ₂ y κ₄ con esa masa.
4. **¿«Disponible para el Camino» podría ser menor que la completa?** Solo si el Camino no parte del punto de escape. El
   reloj por defecto parte de él; una salida cuántica (PR-3) partiría del falso vacío y tendría que atravesar la barrera:
   1.1 % de T₀ en δ_H, 7.5 % en δ₀ = 0.003.

## 7. Estados por dimensión

| Dimensión | Estado |
|---|---|
| Ontología | Definida: la tensión es la de la Def. 3.3; este PR no cambia su significado |
| Matemática | Demostrada bajo hipótesis (Basal séxtico con −η·χ en C4, rayo θ, sin término angular) |
| Física | Consistente en el dominio del Basal clásico; la salida cuántica queda para PR-3 |
| Computación | Verificada: forma cerrada frente al paisaje exacto en 11 valores de δ₀, 12 tests |
| Empiria | Sin contrastar (no hay observable) |

## 8. Recomendaciones para la v36

- Prop. 3.4: escribir T₀ = c̄·δ₀³·[1 + κ₁√δ₀ + κ₂δ₀ + O(δ₀^{3/2})] y decir que c̄·δ₀³ es la parte neutra. La errata 2
  de la lista v36 ya da κ₁; este PR añade κ₂ (y κ₃, κ₄ en el apéndice).
- Prop. 3.4, residuo: añadir el segundo orden, (ē/2m̄²)·δ₀·[1 + 1.5·δ₀ + 6.5·δ₀²], a la errata 1.
- Es una decisión editorial del autor (manuscritos), no ontológica.

## 9. Revisión cruzada por Claude Code

1. **Hipótesis.** T₀ completa = c̄δ₀³·[1 + κ₁√δ₀ + κ₂δ₀ + κ₃δ₀^{3/2} + κ₄δ₀² + O(δ₀^{5/2})] con los κ de la §2.
2. **Fundamento ontológico.** Axiomas 2 y 3: la tensión nace de la imperfección y se anula con ella (T₀ → 0 con δ₀).
3. **Ecuaciones.** §2; código en `core/primordial_tension.py`.
4. **Supuestos auxiliares.** Formas O(1) del Basal (m̄, b̄, C0, ē), dominio C4, sin término angular, Basal clásico.
5. **Archivos.** `core/primordial_tension.py`, `tests/test_primordial_tension.py`, `scripts/run_primordial_tension.py`,
   `results/2026-12-16_primordial_tension/`, este documento, la fila `tension-primordial-serie-completa` y el CHANGELOG.
6. **Reproducción.** `pytest tests/test_primordial_tension.py` y `python scripts/run_primordial_tension.py` (sha256 de
   `tabla.json`: `ac367b8d5e3bc8a7c027c2e0a5710b42e0e0a31078b417fc99d1e15a49190a1a`).
7. **Resultados.** §3.
8. **Incertidumbres.** El orden siguiente es O(δ₀^{5/2}) (κ₅ no calculado); el término angular no está incluido.
9. **Errores que buscar.** Signo de f₄ en el falso vacío; el factor 1/√2 de χ en el rayo; la convención de θ.
10. **Experimentos alternativos.** Derivar κ₂ con sympy por otra vía (expandir las raíces de V′); repetir con
    `angular_A = 1`; comprobar la serie con otras formas (b̄ = 2.5, C0 = 2).
11. **Consecuencias.** Ninguna cifra publicada cambia; el cociente de la ronda 4 de Victoria debería publicarse doble.
12. **Refutación.** Un κ₂ cerrado que no reduzca el error en la rejilla, o una T₀ completa que el reloj mida distinta de
    `radial_landscape`.
