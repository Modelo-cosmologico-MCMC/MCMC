# T-CASC-1: revisión del borrador del 18-dic (opción C ampliada)

**Estado.** Borrador nuevo, sin congelar. No se ha corrido ninguna ley. Para congelarlo falta solo la aprobación del
autor, que debe citar el sha256 de abajo en `docs/aprobacion_autor_t_casc_1.md`.

| | sha256 |
|---|---|
| Borrador nuevo (18-dic) | `1fe02631e4fe315f6f21f6c22332795937dc24026987bdee819590c72e023303` |
| Borrador anterior (3-dic, nunca aprobado) | `5a277fe0c0fd3b77f025f83f6aeca414c4ea8dbd06cc9e290a74273a64df785e` |
| Acta del autor del 18-dic (`docs/decisiones_autor_2026-12-18.md`) | `c588f463a5d3f04dc53a423a114f3dda48447337c77612300372f14c0df256cd` |
| Comprobación del integrador independiente | `d1255cfec4967a4acd6938dca8440e1ec6a4c1d2859dffc49f0048bfdc7c38a4` |

## Qué pidió el autor

Acta del 18-dic, §2 (literal):

> Elijo la opción C ampliada. Autorizo revisar el borrador de T-CASC-1 incorporando las dos puertas numéricas
> adicionales de la opción B y la comprobación independiente de la opción C.

Siguen ocho puntos. Abajo se dice dónde está cada uno en el borrador. El acta pide además tres cosas:

- «Mantén intactos los resultados históricos de R6.»
- «No ejecutes las leyes ciegas durante esta preparación.»
- «Genera una nueva versión del borrador, documenta las diferencias y entrégame su SHA-256 definitivo para aprobarlo
  antes de congelar.»

## Diferencias con el borrador 5a277fe0…

Comparación por claves de los dos JSON: `+` es una clave añadida, `~` una cambiada y `−` una quitada.

| | Clave | Qué es |
|---|---|---|
| + | `revision_2026_12_18` | El acta y su sha256, el texto del autor, qué cambia, qué no cambia y qué hace falta para congelar. |
| + | `additional_gates_2026_12_18` | Las puertas nuevas. Solo pueden dar INDETERMINADO (tabla de abajo). |
| + | `declared.additional_arms`, `_always`, `_conditional` | Dos brazos más por ley. `amplitudes_lineales` se corre siempre. `convergencia_h4` (dS_step 5·10⁻⁵, d_sigma_hat 1.25·10⁻⁴) solo se corre si hay ambigüedad. |
| + | `aggregation.additional_gates` | Si falla una puerta del 18-dic, la letra de ese δ₀ es INDETERMINADO. La letra no cambia de ningún otro modo. |
| + | `pre_freeze_checks` | La comprobación del integrador independiente, citada por su sha256. |
| + | `r6_reference.runs_manifest` | Huella de los resultados históricos de R6: 57 ficheros, sha256 `ce17958d…`. |
| + | `prohibitions.r6_rules_verbatim`, `additional_gates_only_indeterminate`, `r6_results_untouched` | Sustituyen a `rules_identical_to_r6`. La regla de R6 se copia byte a byte y lo añadido va aparte. |
| − | `prohibitions.rules_identical_to_r6` | Ver la fila anterior. |
| ~ | `status`, `decided`, `review_points`, `freeze_requirements` | Versión del 18-dic. Se añade la cita del acta, los cinco puntos nuevos de revisión y el requisito del integrador. |

Lo que no cambia:

- el bloque `rules`, idéntico al congelado de R6 (comprobado por el test de alcance);
- la pregunta, las leyes y sus pesos;
- la lectura C del peso cero;
- la rejilla de δ₀, la base y los brazos de R6;
- la agregación: la peor letra sobre δ₀ por ley y la mejor de las leyes congeladas;
- la expectativa E13.

## Las puertas del 18-dic

Todas se aplican a la celda de cada δ₀ de cada ley. Ninguna puede cambiar ni mejorar una letra A, B o C: si falla
alguna, el δ₀ es INDETERMINADO.

| Puerta | Comprueba |
|---|---|
| `refined_run_valid` | La corrida con h/2, y la de h/4 si se corre, pasa las seis puertas propias de R6. |
| `collapse_sequence` | h y h/2 dan los mismos colapsos en el mismo orden en σ̂. Las apariciones y las desapariciones se registran aparte. |
| `event_order` | El orden en σ̂ de los gatillos y las habilitaciones es el mismo con h y con h/2. |
| `classification` | h y h/2 dan la misma letra y el mismo número de cocientes en [7, 14]. |
| `ratio_stability` | Cada cociente cambia ≤ 10⁻⁴ en relativo entre h y h/2. |
| `edge_separation` | Cada cociente de la base dista de los dos bordes de [7, 14] al menos 2·\|ρ(h) − ρ(h/2)\|. |
| `refinement_h4` | Solo si hay ambigüedad (la refinada es válida y da los mismos colapsos, pero falla otra puerta). Si h y h/2 clasifican distinto, el resultado es INDETERMINADO siempre. h/4 se publica sin letra. |
| `underflow_log` | La base, h/2 y h/4 se integran en logaritmos y registran el mínimo de ln q̂_k. Ninguna dirección sembrada se pierde. |
| `representations` | Si la corrida en amplitudes es numéricamente utilizable, da los mismos colapsos y la misma lectura, y los S de gatillo coinciden. Es utilizable si termina, pasa las seis puertas, no lleva ninguna dirección a cero y ninguna amplitud baja del menor flotante normal. |

## Los ocho puntos del acta, uno a uno

| Punto del acta (literal) | Dónde |
|---|---|
| Estabilidad de clasificación en los extremos del intervalo [7,14]. | `classification`, `edge_separation` (K = 2) y `refinement_h4` |
| Comprobación de la validez completa de las corridas refinadas. | `refined_run_valid` |
| Integrador independiente sobre los resultados públicos de R6. | `pre_freeze_checks.integrator`, exigido para congelar |
| Refinamiento adicional cuando exista ambigüedad. | `refinement_h4` (brazo `convergencia_h4`, condicional) |
| Detección de cambios de orden entre colapsos. | `collapse_sequence` y `event_order` |
| Verificación de la estabilidad de los cocientes. | `ratio_stability`, también entre h/2 y h/4 |
| Control de subdesbordamiento mediante las variables logarítmicas. | `underflow_log`. El núcleo registra `amplitude_floor`. |
| Comparación entre amplitudes y sus logaritmos cuando ambas representaciones sean numéricamente utilizables. | `representations` (brazo `amplitudes_lineales`, siempre) |

## El cambio del núcleo es aditivo

`core/enabling_cascade.py` solo añade el registro `amplitude_floor`: para cada dirección sembrada, el mínimo de
ln q̂_k, si llegó a cero y si bajó del menor flotante normal (ln ≈ −708.4).

`scripts/check_t_casc_1_readiness.py` corre en este mismo entorno dos núcleos:

- el núcleo con que se corrieron los registros de la ronda 2 de R6, leído de git (commit `47677562`);
- el núcleo de hoy.

Los corre en tres celdas: base a 0.01, amplitudes lineales a 0.01 y convergencia a 0.0554. En las tres, la salida
completa de `run_cascade`, trayectoria incluida, es **idéntica bit a bit**. La única clave nueva es `amplitude_floor`.

## Reproducción de R6 con el λ del canon

Se rehicieron nueve corridas públicas de R6: base, convergencia y amplitudes lineales en las tres δ₀. Ninguna es una
ley de T-CASC-1, y no se escribió nada en el directorio de R6.

- **Bit a bit, cinco de las nueve:** base en las tres δ₀ y convergencia a 0.003 y 0.01.
- **Último bit, las otras cuatro.** Difieren a lo sumo 1.42 ulp en relativo, sin diferencias de estructura (mismos
  eventos, colapsos y fin):

  | Corrida | Diferencia |
  |---|---|
  | Amplitudes lineales a 0.003 | 0.90 ulp |
  | Amplitudes lineales a 0.01 | 0.82 ulp |
  | Convergencia a 0.0554 | 0.79 ulp, en un σ̂ de evento |
  | Amplitudes lineales a 0.0554 | 1.42 ulp. Su corrida histórica, de la ronda 1, no terminó, y se informa sin exigirse. |

  Las corridas en amplitudes se comparan con la base de la ronda 1. Las dos rondas solo difieren en la representación.

- **Por qué difieren.** El mismo código da hoy las cifras de hoy (la comparación de núcleos de arriba). La diferencia
  viene, por tanto, del entorno de aritmética, no del cambio. No se ha identificado más en concreto.
- **Tolerancia.** La comprobación exige ≤ 4 ulp (`REPRO_REL_TOL`) y ninguna diferencia de estructura.

**Las puertas del 18-dic sobre R6.** Las letras siguen siendo A, A, A y pasan todas las puertas. En las tres δ₀ el
resultado es «estable con h/2», así que no hace falta h/4. Los cocientes de la base distan de los bordes ≥ 2.7, y el
error h − h/2 es ≤ 1.5·10⁻⁵.

La comparación entre representaciones es aplicable a 0.003 (cambio de S 1.0·10⁻⁹) y a 0.01 (2.5·10⁻⁸). No es aplicable
a 0.0554: allí ln q̂_2 baja a −1168.6, por debajo del menor flotante normal, y la corrida en amplitudes no termina.

## Integrador independiente

`scripts/check_t_casc_1_integrator.py` vuelve a escribir el potencial desde las formas declaradas:

- el gradiente se calcula por paso complejo;
- el hessiano reducido, por la regla de la cadena;
- el mínimo, por Newton;
- el flujo se integra en (φ̂_M, ln q̂_1..3, S) con φ̂_E = 0, comprobado paso a paso (`boundary_ok`);
- se usan DOP853 y RK45 con rtol 10⁻¹⁰.

Lo integra sobre las corridas públicas de la ronda 2.

| δ₀ | S de gatillo frente a la base de R6 | frente a h/2 | Lectura | min ln q̂ (1, 2, 3) |
|---|---|---|---|---|
| 0.003 | 2.0·10⁻⁶ | 5.8·10⁻⁷ | A | −33.9, −603.4, −15.2 |
| 0.01 | 1.4·10⁻⁷ | 4.8·10⁻⁸ | A | −37.6, −680.8, −15.3 |
| 0.0554 | 2.2·10⁻⁶ | 8.1·10⁻⁷ | A | −61.4, −1168.6, −16.5 |

Las constantes (T₀, x₊, x_esc, T_total, W, reparto y mínimo) coinciden a ≤ 2.2·10⁻¹⁴. Los dos métodos dan lo mismo a
la precisión mostrada. `all_pass = true`.

Límites declarados en el propio JSON:

- Las constantes de configuración se leen de las corridas públicas.
- La definición del gatillo es la declarada. Un error en esa definición no lo detecta esta comprobación.
- Radau y LSODA fallan en la apertura rápida de V2D, así que solo hay dos métodos explícitos.

## Tests (todos con su mutante)

| Fichero | Tests | Qué cubren |
|---|---|---|
| `tests/test_t_casc_1_gates.py` | 15 | Cada puerta. Que las puertas solo dan INDETERMINADO: propiedad con semilla 18, 60 casos. Que h/4 solo se corre con ambigüedad. Que congelar exige el integrador. La huella de R6 frente a un byte cambiado. |
| `tests/test_t_casc_1_readiness.py` | 5 nuevos | Los ocho puntos con las palabras del acta. La separación del último bit frente a cambios reales. La salida guardada. El núcleo anterior frente al de hoy, bit a bit. Una corrida barata de R6 rehecha en vivo. |
| `tests/test_t_casc_1_integrator.py` | 4 | La comprobación guardada y su cita en el borrador. Las constantes. Un tramo corto del flujo. Que la comparación falla con otro orden de colapsos o con otra lectura. |
| `tests/test_enabling_cascade.py` | 1 nuevo | El suelo de las amplitudes en las dos representaciones. |
| `tests/test_blind_lambda.py` | — | El sha256 nuevo del borrador. El anterior queda en el historial. |

El test del núcleo anterior frente al de hoy se salta si el clon no tiene el commit `47677562` (clon superficial de la
CI). La salida guardada de la comprobación sí se comprueba siempre.

## Qué falta y qué no se hace

- **Para congelar,** el autor aprueba el sha256 `1fe02631…` en `docs/aprobacion_autor_t_casc_1.md`. Cualquier cambio
  posterior del borrador abre una ronda nueva, declarada no ciega.
- **No se ha hecho nada de esto:** congelar, correr ninguna ley, tocar los resultados ni la preinscripción de R6.
