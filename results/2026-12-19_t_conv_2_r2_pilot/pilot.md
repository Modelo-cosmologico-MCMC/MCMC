# T-CONV-2-R2 — piloto de convergencia (sin letra)

Commit `9c18c63`.

Las lecturas se rehicieron el 22-dic; las corridas no cambian.

## Brazo b, δ₀ = 0.003, escala 3.16228 (identidad de la Monotonía)

| Paso | max_steps | Termina | Diverge | Identidad | S del primer cruce | S final | s |
|---|---|---|---|---|---|---|---|
| h×1 | 4000000 | True | False | 2.10e-05 | 0.2793722487435139 | 0.999009 | 1.0 |
| h×0.5 | 4000000 | True | False | 5.15e-06 | 0.27936707440043745 | 0.999004 | 2.16 |
| h×0.25 | 4000000 | True | False | 2.49e-06 | 0.27936660206219804 | 0.999002 | 3.7 |
| h×0.125 | 4000000 | True | False | 1.18e-06 | 0.27936636589357505 | 0.999001 | 7.75 |
| h×0.0625 | 4000000 | True | False | 5.16e-07 | 0.27936629275358027 | 0.999001 | 15.43 |
| h×0.03125 | 4000000 | True | False | 1.88e-07 | 0.27936628151764387 | 0.999000 | 33.34 |

**Lectura.** resuelta en R2.

## Brazo b, δ₀ = 0.0554, escala 1.07828 (max_steps agotado)

| Paso | max_steps | Termina | Diverge | Identidad | S del primer cruce | S final | s |
|---|---|---|---|---|---|---|---|
| h×1 | 400000 | False | False | 1.27e-05 | None | 0.998873 | 37.1 |
| h×1 | 1600000 | False | False | 1.27e-05 | None | 0.998873 | 135.95 |

**Lectura.** acaba en un punto fijo de la frontera θ = 0, por debajo de la parada: S se queda en el f* de la forma cerrada y el trabajo crece con los pasos.

## Brazo c, δ₀ = 0.003, escala 7.36806 (divergencia numérica)

| Paso | max_steps | Termina | Diverge | Identidad | S del primer cruce | S final | s |
|---|---|---|---|---|---|---|---|
| h×1 | 4000000 | False | True | 1.65e-06 | 0.5382171996404701 | 0.827388 | 0.21 |
| h×0.5 | 4000000 | False | True | 4.91e-06 | 0.5376499057450476 | 0.703629 | 0.37 |
| h×0.125 | 4000000 | False | True | 2.32e-03 | 0.5372855284732787 | -1.547266 | 1.38 |
| h×0.0625 | 4000000 | False | True | 2.58e-04 | 0.537275842775698 | -1.547758 | 3.32 |

**Lectura.** diverge con todos los pasos en el mismo punto: divergencia de la dinámica.

