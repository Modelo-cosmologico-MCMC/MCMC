# T-CONV-2 — Las salidas que se publican aparte, sin letra (acta del 19-dic, §1)

**Qué fija este documento.** El acta del autor del 19-dic (`docs/decisiones_autor_2026-12-19.md`, §1) pide: «Conserva las
reglas de clasificación y publica separadamente» once salidas, y «No modifiques los criterios después de observar los
resultados».

- **Cuándo.** Se escribe después de congelar (preinscripción `06467813…`, commit `23ef74c`) y antes de correr ningún
  brazo. El commit que lo añade precede al de las corridas.
- **Qué no cambia.** Ninguna salida cambia ni añade una letra, una puerta o un criterio. La letra de cada brazo sale solo
  de `python scripts/run_crossing_routes.py analyze`, con las reglas congeladas.
- **De dónde sale cada salida.** La mayoría ya está en la preinscripción congelada como diagnóstico sin letra. Tres
  necesitan una definición que la preinscripción no tiene, y se fijan aquí (N1–N3).

## Las once salidas

| Salida del acta | Fuente | Qué se publica |
|---|---|---|
| Existencia del cruce | congelada, `diagnostics_without_letter_2026_12_16` 4.1 | por brazo y δ₀: configuraciones con algún cruce hacia arriba de θ = π/4; cruces por dirección; acuerdo con el detector independiente |
| Primer y último cruce | congelada, 4.1 (la lista completa de cruces) | por configuración: S y dirección del primero y del último, y número de cruces |
| Posición respecto a S=1 y S=1.001 | **N1** | ver abajo |
| Monotonía angular | congelada, 4.2 | tramos de bajada de θ, bajada total, retroceso tras el máximo y monotonía del reloj |
| Persistencia | congelada, 4.3 | longitud en S del lado de Ep, su fracción tras el primer cruce, regresos y lado final |
| Retrocesos | congelada, 4.2 y 4.3 | cruces hacia abajo, tramos de bajada posteriores al primer cruce y bajada tras el máximo |
| Tensión primordial completa | congelada, 4.4, más **N2** | T₀ frente al reloj por defecto (el criterio) y frente a c̄δ₀³ (aparte), más N2 |
| Balance de trabajo | congelada, 4.4 y la identidad de la Monotonía | W_J/T₀, W_conv/T₀, W_tilt/T₀, su suma, el residual 1 − f y la desviación máxima de la identidad (puerta `tol_identity`) |
| Dependencia con la imperfección inicial | congelada, la rejilla de δ₀ | por brazo, una tabla por δ₀: configuraciones que cruzan, escalas que cruzan y rango del S del primer cruce |
| Robustez numérica | congelada, puertas del 16, 17 y 18-dic | desenlaces de la puerta de resolución, corridas con h/4, refinamiento, detector, identidad; más la reproducción de N1–N3 |
| Comportamiento de la rigidez de Florencia | congelada, 4.5, más **N3** | la clasificación de los cambios de signo de ⟨γ_S⟩ = ρ²·cos 2θ, más N3 |

## Las tres definiciones nuevas

**N1. Posición respecto a S = 1 y S = 1.001.** Para cada configuración que cruza:
- **Primer cruce hacia arriba y último cruce.** S_c − 1 y S_c − 1.001, y si el cruce cae antes, en o después de cada
  valor (a menos de 1e-12).
- **Lado de la trayectoria en S = 1 y en S = 1.001.** Mp si θ < π/4, Ep si θ ≥ π/4, con interpolación lineal en la
  trayectoria adoptada. Si el recorrido termina antes, «fuera del recorrido».

**N2. Tensión primordial completa.** Para cada configuración, T₀ de la corrida, que es T0_over_law·c̄δ₀³, frente a:
- la T₀ completa del paisaje por defecto en su δ₀, `T0_exact(δ₀)` de `core/primordial_tension.py`, que es la del reloj
  por defecto;
- la serie de PR-B hasta δ₀², `T0_series(δ₀, 4)`.

Se publica también el error relativo de la serie truncada en cada δ₀. El criterio de T₀ de la preinscripción no cambia.

**N3. Rigidez de Florencia a lo largo de la trayectoria adoptada.** La forma B, K_S = cos 2θ, es la hipótesis principal
de trabajo (acta del 18-dic, §5; acta del 19-dic, §10). Junto a ella se miden, sin elegir ninguna:
- la familia K_β = cos 2θ·(1 + β·sin² 2θ) con β = −1 (el caso degenerado K = cos³ 2θ) y β = 1 (`family_beta`);
- el candidato del Basal normalizado, K = cos θ − sin θ = √2·`tilt_radial_projection`.

Las definiciones son las de `core/florencia_rigidity.py`. Se publica:
- en cada cruce, dθ/dS con las dos muestras que lo encierran, y dK/dS = (dK/dθ)·dθ/dS para cada forma. En θ = π/4,
  dK/dθ vale −2 (B), 0 (β = −1), −4 (β = 1) y −√2 (Basal);
- el valor de cada K en S = 1 y en S = 1.001, y |K|^(−1/2) donde K < 0: el factor de velocidad local de la E8-D (#92).

## Cómo se calculan

`scripts/t_conv_2_descriptive.py`, sin letra:
- **Lee** la preinscripción congelada y las corridas, y comprueba que cada corrida cita su sha256.
- **N1 y N3** necesitan la trayectoria, que las corridas no guardan. El script rehace cada configuración con el paso
  adoptado (h, o h/4 si la puerta lo adoptó), con el mismo código y la misma llamada que `run`. Comprueba que la corrida
  rehecha da, bit a bit, la misma extracción que la fila guardada: cruces, θ, tensiones, identidad y diagnósticos. Si
  alguna no la reproduce, se señala y esa configuración no publica N1 ni N3.
- **Escribe** `results/2026-12-02_crossing_routes/descriptive_2026_12_19.json` y su vista `.md`. El fichero cita la
  preinscripción y este documento por su sha256.

Tests: `tests/test_t_conv_2_descriptive.py`, con mutantes.
