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
| `H-DARK-1` | Ley de conversión ECV ↔ MCV (ley Q) | definida | condicional | pendiente | implementada | sin contrastar | en el repositorio | — |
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

## Pruebas registradas

| hipótesis | prueba | tipo | PR | dimensiones que toca su letra |
|---|---|---|---|---|
| `H-ORIG-1` | T-ORIG-1 | planificado | PR-3 origin/s0-bench | matematica, computacion |
| `H-ORIG-2` | T-ORIG-1 | planificado | PR-3 origin/s0-bench | matematica, computacion |
| `H-ORIG-3` | T-ORIG-3 | exploratorio | PR-7 origin/support-0d-exploratory (espera la D-2) | ninguna |
| `H-CONV-1` | T-CONV-1 | teorema | PR-1 theory/no-crossing-lemma (#74) | ninguna |
| `H-CONV-1` | T-CONV-2 | preinscrito-en-borrador | PR-2 theory/crossing-routes (borrador) | matematica, computacion |
| `H-CASC-1` | R6-ronda-1 | preinscrito | #71 (fusionado) | ninguna |
| `H-CASC-1` | R6-ronda-2 | preinscrito-no-ciego | #71 (fusionado) | ninguna |
| `H-CASC-1` | T-CASC-1 | preinscrito-en-borrador | PR-4 clock/cascade-close-and-blind-lambda (borrador) | matematica |
| `H-DIM-1` | T-DIM-1 | planificado | PR-6 pregeometry/dimensional-growth (espera la D-2) | matematica |
| `H-FLOR-1` | T-CONV-2 | preinscrito-en-borrador | PR-2 theory/crossing-routes (borrador) | ninguna |
| `H-DARK-1` | T-DARK-1 | preinscrito-en-borrador | #72 y #79 (R8 con R8-B, borrador) | empiria |
| `H-DARK-2` | dia-de-bytes | planificado | PR-S (rama mcv/pr-s-sparc-instrument) y Sculptor | empiria |
| `H-CRON-1` | dia-de-bytes | planificado | PR-S (letras del escalón) | empiria |
| `H-ORIG-T3-001` | T-ORIG-3a | exploratorio | H3 del 23-nov: historias con registro intrínseco (criterios a congelar antes) | ninguna |

## Vocabulario: extensiones sobre la lista del 29-nov

Lo que significa cada extensión es el detalle literal de las celdas que la usan; el §24 del manual v0.7 no está en el repositorio y no se le atribuye ninguna definición.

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
