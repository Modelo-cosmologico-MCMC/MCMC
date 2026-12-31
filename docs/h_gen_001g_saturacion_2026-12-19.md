# H-GEN-001G — Saturación y apertura dimensional: una realización auxiliar (19-dic-2026)

**Expediente.** H-GEN-001G, «Saturación y apertura dimensional», del expediente H-GEN-001 que abre el acta del autor
del 19-dic, §6. El acta lo trata en su §8.
- **Naturaleza.** Realización auxiliar, como la pide el acta, y comprobación interna (E8), sin datos.
- **Separación.** Va aparte del protocolo ciego T-CASC-1, que está congelado.
- **Estatuto.** No entra en el canon ni cambia ningún estado.
- **Código.** `core/saturation_opening.py`; tests en `tests/test_saturation_opening.py`, con mutantes.
- **Corregido el 19-dic por la tarde** (acta de continuación del autor, §5). La fuente puede apagarse antes de la
  apertura, y el diagnóstico dividía por dS = 0. La continuación está en `docs/h_gen_001g_memoria_y_sello_2026-12-19.md`.

## 1. Lo que pide el acta (literal)

> Quiero investigar si el mecanismo de apertura de nuevas dimensiones puede proceder de la saturación del régimen
> anterior.

> Investiga si esta combinación puede producir una pérdida de estabilidad que habilite una libertad adicional.

> Compara esta realización con el mecanismo actual de R6.

> La nueva dimensión debe aparecer por una condición dinámica justificable.
>
> Investiga además si las separaciones entre saturaciones explican la Ley de la Década sin introducir previamente el
> número diez.

## 2. El modelo

Es mínimo y adimensional, con parámetros ilustrativos; τ es el tiempo de la dinámica.

**La energía.** La masa central entrega energía por colisiones con potencia J(τ), que se reparte como pide el §4 del
acta:
- creación y sellado simultáneos: dL/dτ = a·J·(1 − (L/L_max)^m), al coste (κ + ρ_s)·dL;
- capacidad de propagación: dc/dτ = b·J·(1 − (c/c_max)^m), al coste ε_c·dc;
- lo que no cabe queda como tensión residual T, que reabsorbe la masa central (r), se sella aparte (σ_s) o toma la
  libertad nueva (γ).

Con a·(κ + ρ_s) + b·ε_c = 1, los canales absorben toda la energía mientras no se saturan. Con m = 6, la saturación es
nítida.

**La libertad nueva.** Es la realización auxiliar del acta, V(q) = ½μ²q² + ¼λq⁴ (+ ⅙λ₆q⁶ en la variante subcrítica),
con μ² = μ₀² − g·T. El umbral de apertura es T = μ₀²/g = 1.

**El reloj.** S es la fracción entregada de un presupuesto fijo: crece mientras hay colisiones y se detiene cuando
paran.

## 3. Las cuatro condiciones del acta en la apertura (caso de referencia)

| | Valor |
|---|---|
| T pasa del umbral | S = 0.162 |
| La libertad se abre | S = 0.271 |
| L/L_max y c/c_max | 0.9997 y 0.9997 |
| dL/dS y dc/dS | 0.024 y 0.012 (al principio, 15 y 7.5) |
| J_col | 1 (> 0) |
| T_res | 4.13 (> 1) |

La apertura ocurre con la extensión y la propagación saturadas, la fuente activa y la tensión residual por encima del
umbral: las cuatro condiciones a la vez. **Mutante:** sin saturación (capacidades enormes), T no pasa de 10⁻⁴ y la
libertad no se abre.

## 4. Los seis controles del acta

| Control | Qué cambia | Resultado |
|---|---|---|
| 1. Acumulación sin apertura | g = 0 | T crece hasta 26; no se abre |
| 2. Reabsorción por la masa central | r = 2 | T se estanca en J/r = 0.5, bajo el umbral; no se abre |
| 3. Más densidad sellada | σ_s = 2 | T se estanca en 0.5 y la energía sellada pasa de 1.0 a 26.5; no se abre |
| 4. Menos colisiones | δ_J = 1 | J se apaga antes de saturar; T_max ≈ 0; no se abre |
| 5. Retorno a un estado anterior | las colisiones paran en τ = 15 y r = 0.1 | Se abre y vuelve a cerrarse: la supercrítica en τ = 35.7, la subcrítica en τ = 39.4 |
| 6. Apertura de una libertad nueva | referencia | Se abre en S = 0.271 y sigue abierta |

**El retorno, en detalle.** Cuando T baja a 0.85, la supercrítica ya se cierra (\|q\| = 0.11) y la subcrítica sigue en
su rama abierta (\|q\| = 0.915, con q* = 0.903): es histéresis. Ninguna variante es irreversible por sí sola. La
irreversibilidad de la apertura exigiría un sello que el modelo no tiene, por ejemplo que la extensión del régimen
nuevo lo estabilice. **Mutante:** sin reabsorción, T no baja y la libertad sigue abierta.

## 5. Frente a R6

R6 abre cada dirección con una compuerta postulada sobre el avance del tramo anterior,
m_k² = −tanh((Y_{k−1} − θ_g)/Δ_g) (`core/enabling_cascade.py`). Aquí se compara con su análogo,
μ² = −tanh((L/L_max − θ_g)/Δ_g).

| | Saturación (acta, §8) | Compuerta de tipo R6 |
|---|---|---|
| Umbral libre | μ₀²/g | θ_g |
| Las colisiones paran cerca de la saturación (L/L_max = 0.95) | **no se abre** (T_max = 0.71) | se abre (S = 0.15) |
| Con la fuente activa | se abre | se abre |
| Reabsorción o sellado del exceso | impiden la apertura | no tienen dónde actuar |

**Lectura.**
- ~~La apertura por saturación es una condición dinámica: necesita que la fuente central siga activa después de
  saturar.~~ Corregido: necesita que la fuente siga activa después de saturar **hasta que la tensión residual pase el
  umbral**. Después, si nada la reabsorbe, la libertad se abre aunque la fuente se haya apagado: con τ_off = 5.5, 6 y 7,
  en τ = 14.18, 10.30 y 8.45. Lo que hace falta es una fuente que genere el presupuesto y una memoria que guarde la
  tensión (`docs/h_gen_001g_memoria_y_sello_2026-12-19.md`).
- La compuerta de R6 es una condición sobre el estado: se cumple aunque la fuente pare.
- Ninguna de las dos deriva su umbral.

## 6. La Década

`chain_openings` encadena tres regímenes. Cada uno se abre cuando el anterior se satura y su tensión pasa el umbral, y
la tensión se gasta al abrir.

| Capacidades de los tres regímenes | Cocientes entre aperturas sucesivas |
|---|---|
| iguales | 2 y 1.5 |
| ℓ, ℓ², ℓ³ con ℓ = 7 | 7.99 y 7.12 |
| ℓ, ℓ², ℓ³ con ℓ = 10 | 10.99 y 10.09 |

Con ℓ = 10 sale el patrón de los sellos (0.009 → 0.099 → 0.999, cocientes 11.0 y 10.09), pero solo porque el diez está
en las capacidades.

**Resultado adverso.** Las separaciones entre saturaciones no explican la Década sin introducir el diez. El mecanismo
traslada la pregunta: la Década equivale a que la capacidad crezca un factor diez por dimensión. Si la capacidad de V_d
es la medida de una región de lado ℓ, eso es que la línea saturada mida diez longitudes mínimas.

## 7. Lo que no se hace y limitaciones

- **Modelo mínimo con parámetros ilustrativos.** No deriva μ₀², g, las capacidades ni el reparto de la energía. T_res es
  una variable de balance, no una cantidad derivada del Basal.
- **Reloj distinto.** El S de este modelo es la fracción de energía entregada; el de R6, la de tensión descargada.
- **Solo la apertura simple es dinámica.** La cadena de tres regímenes es algebraica.
- **Sin datos ni contraste.** No toca T-CASC-1, R6 ni ninguna preinscripción.

## 8. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | La saturación como origen de la apertura, propuesta del autor (acta, §8); no entra en el canon |
| Matemática | Las cuatro condiciones, los seis controles y la histéresis, comprobados en el modelo; la Década, no derivada |
| Física | Pendiente: qué fija el umbral, las capacidades y el sello de la apertura |
| Computación | 10 tests con mutantes (`tests/test_saturation_opening.py`) |
| Empiria | No aplica |

## 9. Decisiones pendientes del autor

- **¿Exige la apertura una fuente central activa después de saturar?** No hasta la apertura: basta con que haya
  generado la tensión y que esta no se reabsorba (corrección del 19-dic por la tarde). Lo que separa la saturación de la
  compuerta de R6 es el canal de tensión residual.
- **¿Qué hace irreversible la apertura?** En el modelo no lo es: hace falta un sello.
- **La escala de capacidad.** ¿Tiene sentido en el modelo que la línea saturada mida diez longitudes mínimas, que es lo
  que equivale a la Década en este mecanismo?
