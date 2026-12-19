# E8-B revisado: el empalme en el cruce degenerado (19-dic-2026)

**Expediente.** H-BRIDGE-001H (E8). Es la revisión matemática de #92 que pide el acta del autor del 19-dic, §10
(`docs/decisiones_autor_2026-12-19.md`).
- **Naturaleza.** Comprobación interna (E8), sin datos, con la forma B como hipótesis de trabajo.
- **Alcance.** Corrige una conclusión de #92; no cambia el canon ni ningún estado del registro.
- **Código.** `core/degenerate_matching.py`; tests en `tests/test_degenerate_matching.py`, con mutantes.

## 1. Lo que pide el acta (literal)

> La PR #92 ya está integrada. Abre una nueva PR correctiva para investigar la objeción de ChatGPT sobre el empalme.
>
> La finitud de la acción elimina la solución logarítmica en el análisis del cero simple, pero debe demostrarse si impone
> por sí misma la continuidad de las amplitudes a ambos lados.

> Separa los resultados que requieren continuidad o analiticidad adicional de aquellos que se deducen exclusivamente de
> la acción.

## 2. Respuesta

**La acción no impone la continuidad.** #92 afirmaba que la acción finita fija el empalme: «f continua y flujo K·f' → 0
a los dos lados». La segunda parte es cierta; la primera, no.

**El marco** es el de #92 (`core/degenerate_transition.py`):
- La acción es ½∫[K(∂_S u)² + c²|∇u|²], con K ≈ κz cerca del cruce.
- Un modo cumple (z f')' = λ f, con λ = c²k²/κ.
- La solución regular es F(λz): I₀ del lado elíptico, J₀ del hiperbólico.
- La otra solución, G, diverge como ln|z|.

## 3. Lo que se deduce solo de la acción

| Resultado | Cómo | Test |
|---|---|---|
| En cada lado queda un solo modo, el regular | La acción de G diverge como ¼·ln(1/ε) (#92) | `test_finite_action…` (#92) |
| El flujo K f' → 0 a los dos lados, para cualquier amplitud | z·F'(λz) → 0. G tiene flujo finito: −½ con K₀, 1/π con Y₀ | `test_the_flux_vanishes…` |
| **El cruce tiene capacidad nula** para el peso \|K\| | La escalera logarítmica (de 0 a 1 entre ε² y ε) tiene ∫\|z\|(f')² = 1/ln(1/ε): 0.217, 0.109 y 0.054 para ε = 10⁻², 10⁻⁴ y 10⁻⁸, y tiende en L² al escalón. El espacio de energía admite saltos en z = 0 y no tiene traza allí. **Mutante:** sin peso (H¹), la misma escalera tiene energía 4.7·10², 1.2·10⁶ y 2.9·10¹³ | `test_the_crossing_has_zero_capacity…` |
| **Un salto de amplitudes es solución débil** | A₋·F en z < 0 y A₊·F en z > 0 anula ∫(K f' φ' + λ f φ), con residuo < 10⁻¹⁰, para (1, 1), (0.3, 1.7), (−2, 0.5) y (0, 1), con dos funciones de prueba: los términos de borde, −K f' φ en 0±, son nulos. **Mutante:** con G en z > 0 queda φ(0)/2 | `test_a_jump_of_regular_amplitudes…` |
| Ninguna extensión queda fijada | La forma de borde en 0± se anula sobre las soluciones de acción finita, porque su flujo es nulo. Ninguna condición liga los dos lados, y toda ley A₋ = t·A₊ es compatible con la acción | (de las dos filas anteriores) |

**Conclusión.** Las soluciones débiles de acción finita forman un espacio de dimensión dos por modo: (A₋, A₊).

## 4. Lo que exige una condición adicional

| Condición añadida | Empalme | Test |
|---|---|---|
| Continuidad del campo (f en H¹ sin peso) | A₋ = A₊ | (fila de la capacidad) |
| Analiticidad en S a través del cruce | A₋ = A₊: F es entera (la continuación de #92) | `test_the_regular_continuation…` (#92) |
| Regularización compleja, K = z ± iε | A₋ → A₊ (\|a₋ − 1\| ≈ 1.03·ε) y sin parte logarítmica. La solución logarítmica gana ±iπ según el signo de ε | `test_neutral_regularizations…`, `test_the_log_solution_gains…` |
| K real con cambio de signo y \|K\| ≥ ε, con f y K f' continuos | a₋ = 1.0100, 1.0010 y 1.0001 para ε = 10⁻², 10⁻³ y 10⁻⁴; b₋ → 0. En el límite, A₋ = A₊ | `test_neutral_regularizations…` |
| **Mutante:** la misma, con una interfaz muy aislante, f(0+) − f(0−) = (r/ε²)·K f' | A₋ = A₊·(1 + rλ²/6): 1.0501 (λ = 1) y 1.2002 (λ = 2) con r = 0.3. Es un salto finito que depende del modo | `test_neutral_regularizations…` |

**Por qué hace falta r/ε².** El flujo de la solución regular en la interfaz es −λ²ε²/6 + O(ε³). Con una resistencia r/ε,
el salto se anula en el límite.

**Lectura.** La continuidad es el límite de las regularizaciones sin término de interfaz singular. Es la elección
natural, pero no una consecuencia de la acción.

## 5. Degeneración de orden superior: β = −1

Con K_{−1} = cos³ 2θ ∝ z³, el cruce es un punto singular irregular de (z³ f')' = λ f. Para β ≠ −1 el cero es simple,
K_β ≈ −2(1 + β)(θ − π/4), como en B.

| Lado | Soluciones cerca del cruce | Acción hasta δ |
|---|---|---|
| Elíptico | WKB z^{−3/4}·e^{∓2√(λ/z)}, con residuo relativo ≈ 0.94·z | la que decae, 3.16·10⁻⁵, convergida; la que crece, 1.4·10¹⁷ (δ = 10⁻²) y 4.5·10⁵⁴ (δ = 10⁻³) |
| Hiperbólico | las dos oscilan con amplitud \|z\|^{−3/4} | diverge como δ^{−1/2}: 3.15, 11.07 y 36.46 para δ = 10⁻², 10⁻³ y 10⁻⁴ |
| Control: cero simple, lado hiperbólico | J₀ | 0.08922, 0.08927 y 0.08927: converge |

**Conclusión.** Con acción finita a los dos lados, el modo no atraviesa el cruce:
- del lado elíptico se anula en el cruce con todas sus derivadas;
- del lado hiperbólico, la única solución de acción finita es la nula, A₋ = 0.

El cruce se vuelve una pared para los modos de acción finita. Test: `test_cubic_zero…`.

## 6. Acoplamiento fuerte

Con un acoplo g·uⁿ/n! de coeficiente fijo, el acoplo canónico g·|K|^{−n/2} pasa de 1 en una franja de semianchura
|z| < g^{2/n}/κ: con g = 0.01 y n = 4, |z| < 0.1/κ.

Dentro de esa franja el análisis lineal del empalme no vale, con cualquier condición de las anteriores. Haría falta el
problema no lineal, que no se estudia. Test: `test_strong_coupling_strip…`.

## 7. Qué cambia en #92

**El documento de E8-A y E8-B** (`docs/h_bridge_001h_e8ab_rigidez_y_degenerado_2026-12-18.md`) cambia en:
- las filas «Existencia y unicidad», «Condiciones de empalme», «Continuidad de los campos» y «Estabilidad del límite»;
- la conclusión de E8-B, con la corrección marcada;
- los resultados adversos;
- la decisión pendiente sobre la acción en S.

**Otros cambios.**
- El docstring de `core/degenerate_transition.py`.
- El mapa H-BRIDGE-001, eslabón E8, en lo establecido y lo que falta.

**No cambian los tests de #92.** Comprueban la selección de cada lado y la continuación analítica, y las dos son
correctas.

## 8. Lo que no se hace y limitaciones

- **No se elige la condición de empalme.** Continuidad del campo, analiticidad o una regularización concreta es una
  decisión sobre la física del cruce. Corresponde al autor.
- **No se estudia el empalme no lineal** dentro de la franja de acoplamiento fuerte.
- **Solo hay comprobaciones numéricas de modos lineales,** con λ = 1 y 2. Las afirmaciones de capacidad y de forma débil
  son, además, cuentas exactas.
- **E8-C y E8-D siguen pendientes.** E8-D usa las trayectorias de T-CONV-2.

## 9. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | B, hipótesis de trabajo del autor; la condición de empalme, sin decidir |
| Matemática | Capacidad nula, soluciones débiles con salto y el caso cúbico, demostrados o comprobados; el empalme, condicionado a una hipótesis adicional |
| Física | Pendiente: qué condición física rige el cruce |
| Computación | 10 tests con mutantes (`tests/test_degenerate_matching.py`) |
| Empiria | No aplica |

## 10. Decisiones pendientes del autor

- **La condición de empalme en el cruce.** ¿Continuidad del campo, analiticidad en S, o una regularización concreta? Si es
  una regularización, ¿cuál?
- **β = −1.** Si cos³ 2θ entra como candidato, el cruce es una pared para los modos de acción finita: ningún modo lo
  atraviesa.
