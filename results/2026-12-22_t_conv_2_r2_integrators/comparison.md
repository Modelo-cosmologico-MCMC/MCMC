# T-CONV-2-R2 — integradores independientes (sin letra)

Commit `2f8a37b`.

## Las 150 configuraciones de b y c

| Brazo, estado en T-CONV-2, final y cruces hacia arriba | n |
|---|---|
| b, identidad_o_refinada, descarga, cruces 1 | 2 |
| b, max_steps, punto fijo en θ = 0, cruces 0 | 2 |
| b, max_steps, punto fijo en θ = 0, cruces 1 | 44 |
| b, válida, descarga, cruces 0 | 19 |
| b, válida, descarga, cruces 1 | 8 |
| c, divergencia, divergencia, cruces 1 | 22 |
| c, identidad_o_refinada, descarga, cruces 0 | 2 |
| c, identidad_o_refinada, descarga, cruces 1 | 1 |
| c, válida, descarga, cruces 0 | 42 |
| c, válida, descarga, cruces 1 | 8 |

- Los cuatro métodos coinciden en el final y en el número de cruces: sí.
- Coinciden con el reloj en si cruza o no: sí.
- S del primer cruce, dispersión máxima entre métodos: 1.4e-09; diferencia máxima con el reloj: 1.7e-04 ({'arm': 'c', 'delta0': 0.01, 'scale': 3.48414, 'valid': True}).
- Puntos fijos en la frontera: 46; diferencia máxima de S con la forma cerrada, 1.2e-10 (independiente) y 2.8e-14 (reloj).
- σ de la divergencia, diferencia máxima con R2 (h/16): 4.5e-05 en σ̂.
- Cierre del balance de entropía: 3.1e-09.
- Primeros cruces en la ventana: 0; el más tardío, S = 0.8860.

## Barrido continuo de la escala

| Brazo | δ₀ | Cruza desde | Techo del S del primer cruce | Decreciente | En la ventana | Último regreso a Mp | Umbral siguiente |
|---|---|---|---|---|---|---|---|
| b | 0.003 | 1.36240 | 0.93044 | sí | 0 | 0.9037–0.9304 | punto fijo por debajo de la parada desde 3.8563 |
| b | 0.01 | 1.36800 | 0.87947 | sí | 0 | 0.8220–0.8795 | punto fijo por debajo de la parada desde 2.1843 |
| b | 0.0554 | 1.44113 | 0.75232 | sí | 0 | 0.6073–0.7529 | punto fijo por debajo de la parada desde 1.0145 |
| c | 0.003 | 1.73993 | 0.92944 | sí | 0 | 0.9294–0.9305 | divergencia desde 6.5042 |
| c | 0.01 | 1.67360 | 0.87784 | sí | 0 | 0.8778–0.8797 | divergencia desde 3.8536 |
| c | 0.0554 | 1.63988 | 0.74998 | sí | 0 | 0.7500–0.7534 | divergencia desde 2.0162 |

## Exploratorio: δ₀ menores que los de la malla congelada

| Brazo | δ₀ | Cruza desde | Techo del S del primer cruce | (1 − S)/√δ₀ | Banda de escalas con el cruce en la ventana |
|---|---|---|---|---|---|
| b | 0.0002 | 1.35334 | 0.98111 | 1.336 | 7.3 %; en su borde cruza en 0.9500 y vuelve en 0.9811 |
| b | 0.0005 | 1.35610 | 0.97044 | 1.322 | 5.2 %; en su borde cruza en 0.9500 y vuelve en 0.9704 |
| b | 0.001 | 1.35844 | 0.95868 | 1.306 | 2.7 %; en su borde cruza en 0.9500 y vuelve en 0.9586 |
| b | 0.0015 | 1.35988 | 0.94984 | 1.295 | ninguna |
| b | 0.002 | 1.36091 | 0.94251 | 1.286 | ninguna |
| c | 0.0002 | 1.81971 | 0.98083 | 1.356 | 12.9 %; en su borde cruza en 0.9500 y vuelve en 0.9811 |
| c | 0.0005 | 1.80241 | 0.97001 | 1.341 | 8.0 %; en su borde cruza en 0.9500 y vuelve en 0.9705 |
| c | 0.001 | 1.78344 | 0.95808 | 1.326 | 3.0 %; en su borde cruza en 0.9500 y vuelve en 0.9587 |
| c | 0.0015 | 1.76944 | 0.94911 | 1.314 | ninguna |
| c | 0.002 | 1.75806 | 0.94168 | 1.304 | ninguna |
