# T-CASC-1 — Resultados con la preinscripción congelada 3b3c7460… (19-dic-2026, tarde)

**Qué es.** La ejecución de las leyes ciegas de T-CASC-1 que aprueba el acta de continuación del autor del 19-dic, §2
(`docs/decisiones_autor_2026-12-19_continuacion.md`; aprobación literal en
`docs/aprobacion_autor_t_casc_1_ejecucion.md`).

**Letra: C.**
- **Por ley.** «cadena», C; «marginalidad», C por la lectura fijada antes de congelar.
- **Lectura congelada.** «Con C en todas, la Década queda como postulado y la decisión 7 como hipótesis sin derivar»
  (`analysis.json`, campo `reading`).

**Naturaleza.** Comprobación interna (E8) con reglas congeladas, sin datos.
- **Lo que no entra.** La prueba no usa nada de la saturación, el giro ni H-GEN-001 (acta, §2).
- **Registro.** No cambia ningún estado: `update_hypotheses.py` propone solo una entrada de historia (§5). Según el
  registro, solo una A cambiaría estados de H-CASC-1.

## 1. Lo hecho, en orden

| Commit | Qué |
|---|---|
| `e48f637` | El acta de continuación, la aprobación de la ejecución y su comprobación en `tests/freeze_state.py`, con mutantes: las corridas solo valen si la aprobación cita la preinscripción congelada |
| `e41df6c` | `run`: 30 corridas de la ley «cadena» en 64 s |
| este commit | `analyze`, este documento, la fila de claims, E5 del mapa de H-BRIDGE-001 y el CHANGELOG |

**El código del cálculo es el congelado.** Entre el `code_commit` de la preinscripción (`284303e`) y la corrida no
cambia ninguno de estos ficheros:
- `core/enabling_cascade.py` y `core/cascade_weight_laws.py`;
- `scripts/run_blind_lambda.py` y `scripts/run_enabling_cascade.py`.

En `core/` solo hay módulos nuevos que la prueba no importa (`degenerate_matching.py`, `saturation_opening.py`) y un
docstring de `degenerate_transition.py`.

## 2. La letra, con las reglas congeladas

**Ley «cadena».** Los pesos de V0D, V1D, V2D y V3D son 1/15, 2/15, 4/15 y 8/15: cada tramo dobla al anterior.

| δ₀ | S de los tres gatillos | Cocientes | Letra |
|---|---|---|---|
| 0.003 | 0.06445, 0.19816, 0.46362 | 3.075 y 2.340 | C |
| 0.01 | 0.06455, 0.19819, 0.46364 | 3.071 y 2.339 | C |
| 0.0554 | 0.06477, 0.19827, 0.46369 | 3.061 y 2.339 | C |

- **Por qué C.** Hay tres colapsos completos y en orden en los tres δ₀, pero ninguno de los dos cocientes cae en
  [7, 14] («0 de 2 cocientes en [7, 14]»).
- **La Década.** Los sellos de la Década están en 0.009, 0.099 y 0.999. Los gatillos caen a 7.2, 2.0 y 0.46 veces esas
  posiciones.
- **Puertas y controles.**
  - Las siete puertas de R6 y sus siete controles se cumplen en los tres δ₀.
  - El mayor ΔV/T_total es 4.3e-16, y la identidad de la Monotonía se cumple a 8.7e-11.
  - Las cinco puertas añadidas el 18-dic también se cumplen: corrida con h/2 válida, la misma secuencia de colapsos,
    sin subdesbordamiento, acuerdo de las dos representaciones y estabilidad frente a la ventana.
  - Ninguna celda pidió el brazo condicional con h/4.
- **El control «pesos iguales»** da 2.05 y 1.50.

**Ley «marginalidad»** (pesos 6, 4, 2 y 0). No se corre. Su tramo V3D tiene peso cero, y la lectura fijada antes de
congelar es C por construcción, sin poner un peso artificial.

**La ley (i)** quedó aplazada antes de congelar, hasta recuperar su definición original, y no forma parte de la prueba.

**T-CASC-1: C.** Es la mejor letra de las dos leyes, con el orden A > B > INDETERMINADO > C.

## 3. Lo que dice y lo que no

- **Con las dos leyes congeladas, la Década no sale de la dinámica.** Los cocientes los fija el reparto de pesos:
  - con R6 y λ = 10, 11.2–11.3 y 10.1;
  - con la ley «cadena», 3.07 y 2.34.
- **Alcance.** Es un resultado negativo para estas leyes. No dice que ninguna ley sin el 10 pueda dar la Década.
- **La lectura congelada** se cumple tal como estaba escrita: la Década queda como postulado del Axioma 5, y la
  decisión 7 como hipótesis sin derivar.
- **Comparación posterior, fuera de la prueba.** La apertura por saturación de H-GEN-001G (#99) tampoco deriva la
  Década: la da solo si el diez está en las capacidades. Las dos realizaciones llevan la Década a un número de entrada,
  pesos en un caso y capacidades en el otro.

## 4. Limitaciones

- **Comprobación interna (E8).** Sin datos y sin valor de contraste (E13).
- **El docstring de `scripts/run_blind_lambda.py`** describe todavía el estado de borrador («Ninguna ley se ha corrido»).
  Es código congelado y no se edita después de congelar; el estado vigente está en este documento.
- **Revisión no independiente.** La revisión entre sesiones no es independiente de modelo (manual v0.7, §10).

## 5. Diff propuesto de estados (`scripts/update_hypotheses.py`)

Ningún cambio de estado; solo historia, que no se escribe:

```
H-CASC-1 ← R6-ronda-1 = INDETERMINADO (results/2026-11-13_enabling_cascade): sin cambio de estado (solo history)
H-CASC-1 ← R6-ronda-2 = A (results/2026-11-13_enabling_cascade_round2): sin cambio de estado (solo history)
H-CASC-1 ← T-CASC-1 = C (results/2026-12-02_blind_lambda): sin cambio de estado (solo history)
```

## 6. Decisiones pendientes del autor

- **La Década.** ¿Se registra como postulado del Axioma 5, que es la lectura congelada, o se busca otra ley sin el 10
  en una prueba nueva?
- **La ley (i).** ¿Se recupera su definición original para una preinscripción nueva?
- **La D-5,** sin cambios: si los colapsos son nucleados o espinodales.
