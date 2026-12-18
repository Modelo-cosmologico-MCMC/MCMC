# T-CASC-1 — Preparación para congelar, sin alterar su carácter ciego (17-dic-2026)

> **18-dic.** El autor eligió la opción C ampliada (`docs/decisiones_autor_2026-12-18.md`, §2). El borrador nuevo,
> sha256 `1fe02631…`, y sus diferencias con `5a277fe0…` están en `docs/t_casc_1_revision_2026-12-18.md`. Este documento
> queda como registro del 17-dic. Su salida, `results/2026-12-17_t_casc_1_preparacion/readiness.json`, no se toca; la
> versión del 18-dic de la comprobación escribe en `results/2026-12-18_t_casc_1_revision/`.

**Prueba.** T-CASC-1 de H-CASC-1, la prueba ciega de λ (`scripts/run_blind_lambda.py`, PR-4 del Plan de pruebas del
29-nov). Es el paso 7 del orden que autorizó el autor el 17-dic (`docs/decisiones_autor_2026-12-17.md`, §4).
- **Base.** `main` en `e11730c`.
- **Naturaleza.** Solo lectura. No cambia el borrador (sha256 `5a277fe0…`), no congela nada, no corre ninguna ley y no
  cambia ningún estado ni el canon.
- **Por qué no se toca el borrador.** La orden del 5-dic prohíbe cambiar las preinscripciones sin consentimiento
  explícito, y el acta del 16-dic reserva al autor la congelación de T-CASC-1. Lo que la revisión propone se deja como
  opciones para él (§4).
- **Código.** `scripts/check_t_casc_1_readiness.py` escribe `results/2026-12-17_t_casc_1_preparacion/readiness.json`.
  Los tests están en `tests/test_t_casc_1_readiness.py`: 5 tests con mutantes.

## 1. Ceguera y candados

| Comprobación | Resultado |
|---|---|
| Borrador del disco | `results/2026-12-02_blind_lambda/preregistration_draft.json`, sha256 `5a277fe0c0fd3b77f025f83f6aeca414c4ea8dbd06cc9e290a74273a64df785e` |
| ¿Lo regenera igual el generador? | Sí: el protocolo no ha cambiado desde que se escribió |
| Corridas de T-CASC-1 | Ninguna |
| Preinscripción congelada | No existe |
| Ronda 2 de R6 | Es la congelada (`629cf13a…`) |
| Bloqueos para congelar | Solo uno: falta la aprobación del autor (`docs/aprobacion_autor_t_casc_1.md`) citando el sha256 del borrador |

La prueba sigue ciega: ningún test ni esta comprobación corre una ley. Las únicas cifras de las leyes que se citan son
las nominales que ya fija el borrador (cocientes 3 y 7/3 de la Cadena), escritas antes como expectativa E13.

## 2. Correspondencia con la revisión del 17-dic de T-CONV-2

T-CASC-1 hereda sin tocar la regla de la ronda 2 de R6 (prohibición `rules_identical_to_r6` del borrador). Frente a los
puntos que el autor pidió para T-CONV-2 (acta del 17-dic, §1):

| Punto del 17-dic | ¿Lo cubre la regla de R6? | Cómo |
|---|---|---|
| 1. Puertas vinculantes con INDETERMINADO | Sí | Cualquier puerta o control que falle da INDETERMINADO |
| 2. Estabilidad de la clasificación respecto a la ventana [7, 14] | **No** | La letra se lee solo de la base; un cociente a menos de ~2·10⁻⁴ de un borde puede clasificar distinto con h/2 y pasar la puerta de convergencia (≤ 10⁻⁴). No hay paso a h/4 ni separación exigida del borde |
| 3. Falsos negativos | Sí, en parte | Con h/2 tiene que salir el mismo número de colapsos; si no, INDETERMINADO. No se registran aparte apariciones y desapariciones |
| 4. Validez de la corrida refinada | **No** | De la corrida con h/2 solo se comparan los S de gatillo; sus propias puertas no se comprueban |
| 5. Integrador independiente | **No** | El descenso de la cascada no se ha comparado con un integrador adaptativo |

**Las lagunas 2 y 4 son reales.** Los tests las muestran con ejemplos construidos sobre una corrida pública de R6:
- **Punto 2.** Un primer cociente en 7.0001 con la base y en 6.9999 con h/2 cambia la letra de A a B. El cambio
  relativo, 2.9·10⁻⁵, pasa la puerta de convergencia.
- **Punto 4.** Una corrida refinada que no termina, pero da los mismos gatillos, también la pasa.

## 3. Auditoría de las corridas públicas de R6

Estas corridas ya están analizadas, con el λ del canon y letra A en las tres celdas.

| δ₀ | Cocientes (base) | Puertas propias de la refinada | Misma clasificación con h/2 | Error relativo con h/2 | Separación del borde |
|---|---|---|---|---|---|
| 0.003 | 11.295, 10.120 | todas pasan | sí | 1.5·10⁻⁶ | 19.3 % |
| 0.01 | 11.279, 10.118 | todas pasan | sí | 8.8·10⁻⁸ | 19.4 % |
| 0.0554 | 11.242, 10.116 | todas pasan | sí | 1.4·10⁻⁶ | 19.7 % |

En R6, las lagunas no actuaron: la separación del borde supera en más de 10⁵ veces el error estimado. Esto dice algo del
instrumento, no de las leyes de T-CASC-1, cuyos cocientes dinámicos nadie ha calculado.

## 4. Opciones para el autor

**(a) Congelar el borrador tal como está** (sha256 `5a277fe0…`).
- La regla sigue idéntica a la de R6.
- Las lagunas 2, 4 y 5 quedan declaradas por este documento.
- La auditoría muestra que en R6 no actuaron.

**(b) Añadir dos puertas que solo pueden dar INDETERMINADO**, nunca mejorar una letra:
- la validez de la corrida refinada (sus propias puertas);
- la estabilidad de la clasificación (h/4 si cambia, separación del borde frente al error).

Consecuencias:
- cambia el borrador (sha256 nuevo) y rompe la identidad literal con R6, que el borrador declara;
- la letra A/B/C no cambia;
- exige que el autor apruebe el cambio y después el sha256 nuevo.

**(c) Además de (a) o (b), un integrador independiente sobre los brazos públicos de R6**, como el de T-CONV-2.
- No corre ninguna ley de T-CASC-1, así que no rompe la ceguera.
- Es una comprobación del instrumento, no de la prueba.

**Valoración de esta sesión.**
- **Por uniformidad.** (b) pondría T-CASC-1 al nivel que el autor exigió el 17-dic para T-CONV-2.
- **Por coste y riesgo.** (a) es suficiente:
  - la expectativa escrita antes es C;
  - los cocientes nominales (3 y 7/3) quedan lejos de [7, 14];
  - las dos lagunas solo podrían convertir en A o B un caso que debería ser INDETERMINADO, y solo con un cociente pegado
    a un borde.

Decide el autor.

## 5. Lo que falta para congelar

**Con (a).** Que el autor escriba `docs/aprobacion_autor_t_casc_1.md` citando
`5a277fe0c0fd3b77f025f83f6aeca414c4ea8dbd06cc9e290a74273a64df785e`. Después, `python scripts/run_blind_lambda.py prereg`
congela, y `run` y `analyze` siguen cerrados hasta entonces.

**Con (b).** Primero hay que cambiar el generador. Después, el autor aprueba el sha256 nuevo.

En los dos casos, cualquier cambio posterior a la aprobación abre una ronda nueva, declarada no ciega (requisito del
borrador).

## 6. 12 puntos para la revisión cruzada

1. **Hipótesis.** T-CASC-1 está lista para congelar salvo la aprobación del autor, y su regla tiene dos lagunas
   numéricas frente al estándar del 17-dic.
2. **Fundamento.** El borrador de T-CASC-1, la preinscripción congelada de la ronda 2 de R6 y el acta del 17-dic.
3. **Ecuaciones.** La regla de R6: cocientes S_{k+1}/S_k en [7, 14], con puertas y controles antes.
4. **Supuestos.** Las corridas públicas de R6 son las de su análisis. La comprobación no escribe en el directorio de
   T-CASC-1.
5. **Archivos.** `scripts/check_t_casc_1_readiness.py`, `tests/test_t_casc_1_readiness.py`,
   `results/2026-12-17_t_casc_1_preparacion/readiness.json`, este documento, la copia del acta y el CHANGELOG.
6. **Comandos.** `python scripts/check_t_casc_1_readiness.py` y `pytest tests/test_t_casc_1_readiness.py
   tests/test_blind_lambda.py`.
7. **Resultados.** Las §1–§3.
8. **Incertidumbres.**
   - La auditoría cubre las tres celdas de R6, no las leyes.
   - El integrador independiente no está hecho.
9. **Errores que buscar.**
   - Que la comprobación escriba algo en `results/2026-12-02_blind_lambda/`.
   - Que la puerta de convergencia se aplique a la refinada consigo misma (se quita).
10. **Experimentos alternativos.** El integrador independiente (c), y el registro aparte de apariciones y desapariciones
    de colapsos.
11. **Consecuencias.** Con (a), la congelación solo espera la aprobación; con (b), un sha256 nuevo.
12. **Refutación.**
    - Una corrida de T-CASC-1 en el disco.
    - Un borrador que el generador no regenere igual.
    - Una corrida refinada de R6 que no pase sus puertas.
