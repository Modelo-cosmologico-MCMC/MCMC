# Matriz de hipótesis

Vista generada de `docs/hypotheses_registry.yaml` por `scripts/update_hypotheses.py --matrix`; no se edita a mano.
Un test exige que coincida con la regenerada. «Texto del autor» indica si hay texto literal registrado.

| hipótesis | título | ontología | matemática | física | computación | empiria | texto del autor | decisiones pendientes |
|---|---|---|---|---|---|---|---|---|
| `H-ORIG-0` | Necesidad de imperfección | definida | demostrada bajo hipótesis | sin contenido propio | no requerida | sin contrastar | externo | D-6 |
| `H-ORIG-1` | Salida de S₀ (primer colapso) | definida | condicional | pendiente | implementada | sin contrastar | externo | D-1, D-6 |
| `H-ORIG-2` | Orientación hacia Mp | definida | demostrada bajo hipótesis | pendiente | test sintético | sin contrastar | pendiente | opcion-C, D-4 |
| `H-ORIG-3` | Soporte 0D | ambigua | condicional | pendiente | implementada | sin contrastar | pendiente | D-2 |
| `H-CONV-1` | Cruce de la diagonal (conversión Mp → Ep en S ≃ 1) | definida | incompleta | pendiente | implementada | sin contrastar | pendiente | D-3, D-4 |
| `H-CASC-1` | Cascada de colapsos y Década | definida | condicional | pendiente | test sintético | sin contrastar | en el repositorio | D-5 |
| `H-DIM-1` | Libertades dimensionales | ambigua | condicional | pendiente | implementada | sin contrastar | en el repositorio | D-2 |
| `H-FLOR-1` | Disparador de Florencia | definida | demostrada | pendiente | verificada | sin contrastar | pendiente | D-3 |
| `H-VIC-1` | Victoria y retorno | definida | condicional | pendiente | implementada | sin contrastar | pendiente | opcion-C |
| `H-DARK-1` | Ley de conversión ECV ↔ MCV (ley Q): predicción Tc+E2 de R8 (la hipótesis general es 1a) | definida | condicional | pendiente | implementada | excluida | en el repositorio | — |
| `H-DARK-2` | MCV (c) en SPARC | definida | condicional | equivalente | implementada | sin contrastar | pendiente | — |
| `H-CRON-1` | Forma saturante y escalón de la RAR | condicional | demostrada bajo hipótesis | pendiente | implementada | sin contrastar | pendiente | — |
| `H-ORIG-INT-002` | Campo de Adrián, estado perfecto, Victoria y tiempo (expediente H-ORIG-INT-002) | ambigua | demostrada bajo hipótesis | pendiente | test sintético | sin contrastar | pendiente | D-4, D-6 |
| `H-ORIG-C4-001` | Basal cuántico en C4 (expediente H-ORIG-C4-001) | definida | demostrada bajo hipótesis | pendiente | test sintético | sin contrastar | pendiente | opcion-C, D-2, D-4 |
| `H-ORIG-T3-001` | Historias e incidencia (T-ORIG-3) | definida | incompleta | pendiente | test sintético | sin contrastar | pendiente | D-2 |

## Componentes

| hipótesis | componente | enunciado | ontología | matemática | física | computación | empiria |
|---|---|---|---|---|---|---|---|
| `H-ORIG-1` | C1a | El estado sin forma no puede permanecer | definida | demostrada bajo hipótesis | pendiente | test sintético | sin contrastar |
| `H-ORIG-1` | C1b | La tensión se descarga de forma irreversible (salida del falso vacío hasta el anillo) | ambigua | condicional | pendiente | implementada fuera del repositorio | sin contrastar |
| `H-ORIG-1` | C1c | Se constituye el soporte 0D | ambigua | incompleta | pendiente | no implementada | sin contrastar |
| `H-DARK-1` | 1a | Hipótesis ontológica de conversión ECV–MCV | definida | condicional | pendiente | implementada | sin contrastar |
| `H-DARK-1` | 1b | Mecanismo físico de contacto en el borde de los halos | definida | condicional | pendiente | implementada | sin contrastar |
| `H-DARK-1` | 1c | Realización matemática Tc+E2 con ξ ∈ [0, 1] | definida | condicional | consistente | verificada | sin contrastar |
| `H-DARK-1` | 1d | Predicción observacional preinscrita de R8 (T-DARK-1): mejora significativa frente a Q = 0 y compatibilidad conjunta al 95 % | definida | condicional | consistente | verificada | excluida |

## Pruebas registradas

| hipótesis | prueba | tipo | PR | dimensiones que toca su letra |
|---|---|---|---|---|
| `H-ORIG-1` | T-ORIG-1 | planificado | PR-3 origin/s0-bench | matematica, computacion |
| `H-ORIG-2` | T-ORIG-1 | planificado | PR-3 origin/s0-bench | matematica, computacion |
| `H-ORIG-3` | T-ORIG-3 | exploratorio | PR-7 origin/support-0d-exploratory (espera la D-2) | ninguna |
| `H-CONV-1` | T-CONV-1 | teorema | PR-1 theory/no-crossing-lemma (#74) | ninguna |
| `H-CONV-1` | T-CONV-2 | preinscrito | results/t-conv-2-freeze-run (borrador; congelada y corrida el 19-dic) | matematica, computacion |
| `H-CASC-1` | R6-ronda-1 | preinscrito | #71 (fusionado) | ninguna |
| `H-CASC-1` | R6-ronda-2 | preinscrito-no-ciego | #71 (fusionado) | ninguna |
| `H-CASC-1` | T-CASC-1 | preinscrito-en-borrador | PR-4 clock/cascade-close-and-blind-lambda (borrador) | matematica |
| `H-DIM-1` | T-DIM-1 | planificado | PR-6 pregeometry/dimensional-growth (espera la D-2) | matematica |
| `H-FLOR-1` | T-CONV-2 | preinscrito | results/t-conv-2-freeze-run (borrador; congelada y corrida el 19-dic) | ninguna |
| `H-DARK-1` | T-DARK-1 | preinscrito | #72 y #79 (R8 con R8-B), congelada (#81) y corrida el 6-dic | empiria |
| `H-DARK-2` | dia-de-bytes | planificado | PR-S (rama mcv/pr-s-sparc-instrument) y Sculptor | empiria |
| `H-CRON-1` | dia-de-bytes | planificado | PR-S (letras del escalón) | empiria |
| `H-ORIG-T3-001` | T-ORIG-3a | exploratorio | H3 del 23-nov: historias con registro intrínseco (criterios a congelar antes) | ninguna |
| `H-ORIG-T3-001` | T-ORIG-3a-control-nulo | control-nulo-sin-letra | #78 (experiments/memoria_intrinseca) | ninguna |

## Vocabulario: extensiones sobre la lista del 29-nov

Lo que significa cada extensión es el detalle literal de las celdas que la usan; su correspondencia con los estados del §24 del manual v0.7 está en la sección siguiente.

| dimensión | término | celdas que lo usan (detalle literal) |
|---|---|---|
| ontologia | condicional | `H-CRON-1`: «Condicional» |
| ontologia | sustituida | sin uso como estado |
| matematica | demostrada | `H-FLOR-1`: «Demostrada como álgebra; giro declarado, no disparado» |
| matematica | refutada en su formulación | sin uso como estado |
| matematica | calibrada | sin uso como estado |
| matematica | ilustrativa | sin uso como estado |
| fisica | sin contenido propio | `H-ORIG-0`: «Sin contenido físico propio» |
| fisica | equivalente | `H-DARK-2`: «Equivalente a SIDM» |
| fisica | no aplica | sin uso como estado |
| computacion | no requerida | `H-ORIG-0`: «No requerida» |
| computacion | no implementada | `H-ORIG-1.C1c`: «No implementada» |
| computacion | hueco declarado | sin uso como estado |
| computacion | implementada fuera del repositorio | `H-ORIG-1.C1b`: «Implementada fuera del repositorio» |
| empiria | no aplica | sin uso como estado |

## Vocabulario: correspondencia con el §24 del manual v0.7

Estados del §24 según `docs/manual_v07_seccion_24.md` (transcripción del informe del Consejo H-REPO-008). Se conserva el vocabulario histórico y ningún estado cambia: la tabla dice a qué estado del §24 corresponde cada término y cómo.

| dimensión | término del registro | estado del §24 | relación | celdas que lo usan |
|---|---|---|---|---|
| ontologia | definida | definido | igual | `H-ORIG-0`, `H-ORIG-1`, `H-ORIG-1.C1a`, `H-ORIG-2`, `H-CONV-1`, `H-CASC-1`, `H-FLOR-1`, `H-VIC-1`, `H-DARK-1`, `H-DARK-1.1a`, `H-DARK-1.1b`, `H-DARK-1.1c`, `H-DARK-1.1d`, `H-DARK-2`, `H-ORIG-C4-001`, `H-ORIG-T3-001` |
| ontologia | ambigua | ambiguo | igual | `H-ORIG-1.C1b`, `H-ORIG-1.C1c`, `H-ORIG-3`, `H-DIM-1`, `H-ORIG-INT-002` |
| ontologia | contradictoria | contradictorio | igual | — |
| ontologia | condicional | — | sin correspondencia automática (en el §24, «condicional» es un estado de la matemática, no de la ontología) | `H-CRON-1` |
| ontologia | sustituida | — | sin correspondencia automática | — |
| matematica | demostrada bajo hipótesis | demostrado bajo hipótesis | igual | `H-ORIG-0`, `H-ORIG-1.C1a`, `H-ORIG-2`, `H-CRON-1`, `H-ORIG-INT-002`, `H-ORIG-C4-001` |
| matematica | condicional | condicional | igual | `H-ORIG-1`, `H-ORIG-1.C1b`, `H-ORIG-3`, `H-CASC-1`, `H-DIM-1`, `H-VIC-1`, `H-DARK-1`, `H-DARK-1.1a`, `H-DARK-1.1b`, `H-DARK-1.1c`, `H-DARK-1.1d`, `H-DARK-2` |
| matematica | incompleta | incompleto | igual | `H-ORIG-1.C1c`, `H-CONV-1`, `H-ORIG-T3-001` |
| matematica | refutada | refutado | igual | — |
| matematica | demostrada | — | sin correspondencia automática (el §24 no tiene «demostrado» sin hipótesis y pide no convertir automáticamente en demostraciones lo que los tratados clasifican así) | `H-FLOR-1` |
| matematica | refutada en su formulación | — | sin correspondencia automática (el §24 tiene «refutado», sin el matiz de la formulación) | — |
| matematica | calibrada | — | sin correspondencia automática | — |
| matematica | ilustrativa | — | sin correspondencia automática | — |
| fisica | consistente | consistente en dominio delimitado | el §24 añade una condición (el detalle de la celda tendría que delimitar el dominio) | `H-DARK-1.1c`, `H-DARK-1.1d` |
| fisica | pendiente | pendiente | igual | `H-ORIG-1`, `H-ORIG-1.C1a`, `H-ORIG-1.C1b`, `H-ORIG-1.C1c`, `H-ORIG-2`, `H-ORIG-3`, `H-CONV-1`, `H-CASC-1`, `H-DIM-1`, `H-FLOR-1`, `H-VIC-1`, `H-DARK-1`, `H-DARK-1.1a`, `H-DARK-1.1b`, `H-CRON-1`, `H-ORIG-INT-002`, `H-ORIG-C4-001`, `H-ORIG-T3-001` |
| fisica | incompatible | inconsistente | palabra distinta | — |
| fisica | sin contenido propio | — | sin correspondencia automática (condición de aplicabilidad, no un grado de evidencia) | `H-ORIG-0` |
| fisica | equivalente | — | sin correspondencia automática | `H-DARK-2` |
| fisica | no aplica | — | sin correspondencia automática (condición de aplicabilidad) | — |
| computacion | sin ejecutar | — | sin correspondencia automática (el §24 tiene «no implementado», que no es lo mismo que implementado y sin ejecutar) | — |
| computacion | no requerida | — | sin correspondencia automática (condición de aplicabilidad) | `H-ORIG-0` |
| computacion | no implementada | no implementado | igual | `H-ORIG-1.C1c` |
| computacion | hueco declarado | — | sin correspondencia automática | — |
| computacion | implementada | implementado | igual | `H-ORIG-1`, `H-ORIG-3`, `H-CONV-1`, `H-DIM-1`, `H-VIC-1`, `H-DARK-1`, `H-DARK-1.1a`, `H-DARK-1.1b`, `H-DARK-2`, `H-CRON-1` |
| computacion | implementada fuera del repositorio | implementado | el registro añade un matiz | `H-ORIG-1.C1b` |
| computacion | test sintético | test sintético | igual | `H-ORIG-1.C1a`, `H-ORIG-2`, `H-CASC-1`, `H-ORIG-INT-002`, `H-ORIG-C4-001`, `H-ORIG-T3-001` |
| computacion | verificada | verificado | igual | `H-FLOR-1`, `H-DARK-1.1c`, `H-DARK-1.1d` |
| computacion | reproducida | reproducido independientemente | el §24 añade una condición | — |
| empiria | sin contrastar | no contrastado | igual | `H-ORIG-0`, `H-ORIG-1`, `H-ORIG-1.C1a`, `H-ORIG-1.C1b`, `H-ORIG-1.C1c`, `H-ORIG-2`, `H-ORIG-3`, `H-CONV-1`, `H-CASC-1`, `H-DIM-1`, `H-FLOR-1`, `H-VIC-1`, `H-DARK-1.1a`, `H-DARK-1.1b`, `H-DARK-1.1c`, `H-DARK-2`, `H-CRON-1`, `H-ORIG-INT-002`, `H-ORIG-C4-001`, `H-ORIG-T3-001` |
| empiria | compatible | compatible en datos examinados | el §24 añade una condición | — |
| empiria | favorecida | favorecido en comparación definida | el §24 añade una condición | — |
| empiria | excluida | excluido bajo condiciones definidas | el §24 añade una condición | `H-DARK-1`, `H-DARK-1.1d` |
| empiria | no aplica | — | sin correspondencia automática (condición de aplicabilidad) | — |

**Celdas cuyo estado no tiene correspondencia automática en el §24** (siguen como están hasta que el autor decida):

- `H-CRON-1`, ontologia: condicional
- `H-FLOR-1`, matematica: demostrada
- `H-ORIG-0`, fisica: sin contenido propio
- `H-DARK-2`, fisica: equivalente
- `H-ORIG-0`, computacion: no requerida
