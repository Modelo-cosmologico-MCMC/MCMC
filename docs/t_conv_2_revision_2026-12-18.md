# T-CONV-2: revisión del 18-dic (hallazgo del revisor sobre el borrador `f068611b…`)

Acta: `docs/decisiones_autor_2026-12-18.md`. Rama: `theory/crossing-routes-review` (PR #84, PR-C de H-GLOBAL-001).
Sin congelar y sin correr ningún brazo.

| Borrador | sha256 |
|---|---|
| 3-dic | `540f624a35e8b55c3242869cdf19adcf45e8017c33333c116376dfb0e8a11a83` |
| 16-dic | `0b1a79b278b5fdef5c6e7d34c90130f9dade9d2c24d21e27ce4ecc61edee09ac` |
| 17-dic (revisión final, `cdd5e00`) | `f068611b4d8dd6154a91df29196986f60c09d50cbd54180332b9974b95cee738` |
| **18-dic (esta revisión)** | **`b866b73632fb3dfd6def005449c18126c16ebbcb3b1c17a69ee52825752671fe`** |

## 1. El hallazgo, comprobado

El revisor (acta, §1) señaló que `subsample_crossing_risk` omite el tramo inmediatamente anterior al primer cruce
detectado, aunque su propia cota lo marque. Su ejemplo: con h y h/2 el primer cruce aparente cae en 0.9510 y 0.9504,
dentro de la ventana; una muestra intermedia de h/4 revela un cruce anterior en 0.94875, fuera.

- **El código.** En `cdd5e00` el alcance del control era `np.arange(len(below)) < max(k - 1, 0)`, con k el tramo del
  primer cruce hacia arriba. Quedaban fuera el tramo k (el del cruce) y el k − 1 (el anterior), que el docstring llamaba
  «su aproximación».
- **La reproducción.** `reviewer_case_samples` construye el ejemplo con sus cifras exactas. Usa una malla de paso 0.001 en
  S, la de h/4; sus submallas cada dos y cada cuatro muestras hacen de h/2 y de h. θ sube por tramos rectos, y una
  excursión estrecha, que solo ve la muestra de h/4 en S = 0.949, cruza π/4 antes que la rampa.

| | h | h/2 | h/4 |
|---|---|---|---|
| primer cruce | 0.9510 | 0.9504 | 0.94875 |
| clase | dentro | dentro | antes |

- **Con la regla del 17-dic.** h y h/2 difieren en 6e-4 (≤ 1e-3) y tienen la misma clase. El control de h/2 no marca
  riesgo, porque la excursión cae en el tramo excluido [0.948, 0.950], donde la cota da max(θ) + ½·v_loc = π/4 + 0.009.
  El resultado es `estable_h2` y la fila adopta S = 0.9510, «dentro», sin correr h/4.
- **El mismo perfil en el centro de la ventana** (desplazado 0.05: 1.0010, 1.0004 y 0.99875). La clase no cambia, pero el
  primer cruce verdadero queda 2.25e-3 antes del adoptado, más que la tolerancia. La regla del 17-dic lo daba también por
  `estable_h2`.

Es un caso sintético, no una corrida del reloj. Ningún brazo se ha corrido.

## 2. La corrección

1. **El tramo anterior al primer cruce cuenta** en el riesgo de cruce entre muestras, con la misma cota. Solo queda fuera
   el tramo del propio cruce, que no tiene sus dos muestras por debajo del nivel.
   - `subsample_crossing_risk` lo publica además aparte, en `pre_crossing`: si la cota lo marca, el rango de S en que
     caería ese cruce anterior (de su comienzo al cruce detectado) y el margen.
   - Publica también, en `risk_before_pre_crossing`, el riesgo de los tramos anteriores con el alcance del 17-dic.
   - Con esto, el ejemplo del revisor pide h/4 y queda INDETERMINADO.
2. **h/4 es la última resolución.** Sus tramos anteriores al de su aproximación no pueden tener riesgo, como el 17-dic.
   - El tramo anterior a su primer cruce lleva a INDETERMINADO (`cruce_previo_posible_en_el_borde`) solo si la cota lo
     marca y un borde de la ventana cae entre su comienzo y el cruce detectado.
   - Si no, se publica como riesgo residual (`residual_pre_crossing_h4`).
3. **Etiqueta propia.** Cuando h/4 adelanta el primer cruce más que la tolerancia, el fallo se llama
   `cruce_anterior_en_h4`. Con la regla del 17-dic caía en `clasificacion_ambigua`; los dos son INDETERMINADO.
4. **Sensibilidad sin letra.** Cada celda publica `sensitivity_same_side_near_edge`: h y h/2 cumplen la tolerancia y
   tienen la misma clase, pero S(h/2) dista del borde menos de 2·|S(h) − S(h/2)|. Es la limitación que señala la
   revisión de ChatGPT del 18-dic, que recomienda «estudiarla posteriormente como sensibilidad adicional, conservando el
   protocolo actual». Por eso no pide h/4, no es puerta y no cambia ninguna letra. El ejemplo del revisor la marca, pero
   lo que lo lleva a h/4 es el punto 1.
5. **Resumen de niveles.** El análisis publica los niveles de resultado también contando solo las celdas cuya puerta de
   resolución pasa, con el número de celdas sin resolver. Sin esto, la celda del revisor contaría como «cruce en la
   ventana» en el resumen, aunque su puerta no la resuelve y lleva el brazo a INDETERMINADO.

## 3. Por qué el tramo de h/4 se juzga contra los bordes

Con pendiente constante, la cota marca el tramo anterior al cruce cuando la última muestra queda a menos de medio paso
del nivel. Les pasa a la mitad de las fases en h/2 y, de esas, a la mitad en h/4. Exigir que h/4 no tenga ningún riesgo
en ese tramo haría INDETERMINADO, por construcción, a la mitad de las celdas lisas que llegan a h/4 por él. Eso es una
cuarta parte de todas las que cruzan, y con 228 configuraciones dejaría casi seguro todos los brazos en INDETERMINADO.

- **Test con 40 fases lineales.** `test_strict_residual_would_block_half_of_the_smooth_crossings_that_reach_h4`: 50 %
  marcadas en h/2; de ellas, 50 % en h/4. Ninguna queda INDETERMINADO lejos de los bordes.
- **Rampas lisas con curvatura** (comprobación de esta sesión, no guardada en el repositorio): 3158 aproximaciones
  monótonas aleatorias, con paso de h/4 entre 1e-4 y 5e-4 en S.
  - 49.1 % marcan el tramo en h/2;
  - de las que llegan a h/4, el 50.9 % lo marca también;
  - con el juicio contra los bordes, 1 de 3158 queda INDETERMINADO;
  - el mutante estricto dejaría 790.

**El precio.** Una celda lisa con el cruce a menos de unos dos pasos de muestreo de h/4 de un borde queda INDETERMINADO:
la regla no puede excluir un cruce anterior al otro lado. `muestras_rampa_junto_al_borde` lo muestra con una rampa
lineal que cruza en 0.9502.

## 4. Controles y mutantes

| Control | Mutante que lo hace fallar | Test |
|---|---|---|
| tramo anterior al cruce en el riesgo de h/2 | la función del 17-dic, copiada: el ejemplo del revisor queda `estable_h2` dentro de la ventana | `test_reviewer_case_has_its_numbers_and_now_fails_closed_mutant_17dic_rule` |
| el mismo, aislado del borde | la función del 17-dic adopta 1.0010 cuando h/4 muestra 0.99875 | `test_centred_case_isolates_the_pre_crossing_interval_mutant_17dic_rule` |
| riesgo residual de h/4 contra los bordes | estricto: una rampa lisa lejos de los bordes queda INDETERMINADO; ciego: una rampa a 2e-4 del borde pasa | `test_residual_at_h4_is_judged_against_the_edges_mutants_strict_and_blind` |
| tasas con fases lineales | estricto: la mitad de las que llegan a h/4 | `test_strict_residual_would_block_half_of_the_smooth_crossings_that_reach_h4` |
| sensibilidad «mismo lado, cerca del borde» | K = 0: no marca nunca | `test_same_side_near_edge_is_published_without_letter_mutant_zero_K` |
| niveles solo de celdas resueltas | contar todas las filas cuenta la celda del revisor como cruce en la ventana | `test_level_summary_also_counts_resolved_cells_only_mutant_all_rows` |

Los 13 casos del 17-dic dan el mismo desenlace con la regla del 18-dic. Los 10 casos nuevos
(`pre_freeze_oracles.resolution_rule_2026_12_18`) coinciden todos; cuatro de ellos («muestras_…») pasan por el detector
y el control de riesgo reales.

## 5. Lo que no cambia

- La pregunta, la ventana S ∈ [0.95, 1.05], la rejilla de δ₀, los brazos a–d, sus mallas y la regla de letras.
- Las puertas del 16-dic y del 17-dic, vinculantes, con la tolerancia de 1e-3 en S.
- El reloj por defecto: sin cruce y `sin_cruce_estable` en los tres δ₀, sin riesgo en h/2.
- La comprobación con integradores adaptativos. Se regeneró y sale idéntica, con el mismo sha256
  `63874ec932bda01f10740294006044f0fb3a763d6de9533327927baa7fc523d6`: solo llama al control de riesgo sobre una
  trayectoria sin cruce, que la corrección no toca.
- El presupuesto cambia en las celdas que cruzan: con aproximaciones lisas, cerca de la mitad pedirán h/4. Cada una
  cuesta entonces unas siete veces una corrida con h, frente a tres.

## 6. Estado de la congelación

- **La aprobación de `f068611b…` no se usa.** El autor transmitió el 18-dic su aprobación, con la condición «Comprueba
  que el borrador regenerado coincide exactamente con la huella aprobada antes de congelarlo». El mismo mensaje pedía
  corregir el borrador antes de generar la huella definitiva. El borrador corregido es `b866b736…`, no `f068611b…`. Por
  la propia condición del autor, esa aprobación no sirve para congelarlo.
- **`docs/aprobacion_autor_t_conv_2.md` no se ha escrito.** Es el fichero que desbloquea `prereg` y solo debe contener la
  aprobación del borrador que se congele.
- **`prereg` falla cerrado.** `freeze_blockers()` da un único bloqueo: falta la aprobación del autor citando el sha256 del
  borrador. El borrador se regenera idéntico al del disco y la comprobación con integradores pasa.
- **Lo que falta.** La aprobación del autor citando `b866b73632fb3dfd6def005449c18126c16ebbcb3b1c17a69ee52825752671fe`.
  Si el autor prefiere congelar `f068611b…` tal cual, esa versión sigue en `cdd5e00`; congelarla exigiría volver a ella y
  una decisión expresa, porque el hallazgo del revisor quedaría sin corregir.

## 7. Limitaciones

- **La cota sigue siendo heurística.** Una excursión más estrecha que el muestreo de h/4, sin rastro en las muestras
  vecinas, no se detecta desde la trayectoria registrada. Es la limitación declarada el 17-dic
  (`pre_freeze_integrator_check`).
- **El tramo anterior al primer cruce de h/4 no se refina más.** Su riesgo residual se publica y solo bloquea junto a un
  borde.
- **Revisión no independiente.** La revisión cruzada entre esta sesión y las del bloque P0 no es independiente de modelo
  (manual v0.7, §10).
