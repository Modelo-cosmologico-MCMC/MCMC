# Cierre científico de R8 y diagnósticos posteriores (PR-A, 16-dic-2026)

**Expediente.** PR-A del estudio H-GLOBAL-001 (16-dic-2026), bloque P0, con la autorización del autor de ese día
(`docs/decisiones_autor_2026-12-16.md`, §2 de la primera respuesta). Base: `main` en `e11730c`. Modalidad M2. Principal:
computacional y estadístico (IV); revisor: cosmólogo observacional (V). Una sola IA: los papeles no son revisiones
independientes (manual v0.7, §10).

**Estatuto.** Este PR no cambia la letra C de R8, sus reglas ni ningún fichero de `results/2026-11-14_ecv_mcv_conversion`,
que solo se leen. Hace dos cosas: aplica al registro la decisión del autor sobre H-DARK-1 con el alcance que él fija, y
publica diagnósticos **posteriores al conocimiento del resultado y sin letra**. Toda modificación del mecanismo que se
inspire en ellos sería una ronda nueva, declarada posterior a R8 (acta, §2.3).

## 1. Lo que se conserva (acta, §2.1)

Contacto Tc+E2 con ξ ∈ [0, 1]: letra C; T = +2.214635; p = 0.0537473 con 20 000 réplicas; ξ = 1 en la cota; proyección
(w0, wa) = (−0.973, −0.020) a distancia 9.06 de la región del 95 % (umbral 5.99); cuatro condiciones físicas y siete
puertas del instrumento cumplidas. La preinscripción (`850d62ee…`) y sus resultados quedan íntegros.

## 2. El registro (acta, §2.2)

`docs/hypotheses_registry.yaml`, fila H-DARK-1:

| Componente | Enunciado | Empiria | Por qué |
|---|---|---|---|
| 1a | Hipótesis ontológica de conversión ECV–MCV | sin contrastar | R8 contrasta una realización por su predicción, no la hipótesis general |
| 1b | Mecanismo de contacto en el borde de los halos | sin contrastar | Como mecanismo general; la evidencia de R8 se cuenta en 1d |
| 1c | Realización Tc+E2 con ξ ∈ [0, 1] | sin contrastar | Su contenido empírico es 1d; no se cuenta dos veces |
| 1d | Predicción preinscrita de R8 (T-DARK-1) | **excluida** | Letra C bajo las condiciones preinscritas; solo esta predicción conjunta y en su dominio |

La fila conserva su identificador y su historia (aceptación del 16-dic con el acta y su sha256), y el detalle de la
empiria de la fila dice literalmente que no es una exclusión estadística general de la interacción ECV–MCV.
`scripts/update_hypotheses.py` ya no propone nada para R8. La condición de reapertura es «una ronda nueva, declarada
posterior al conocimiento de R8, con un mecanismo justificado desde los principios del MCMC».

## 3. Diagnósticos posteriores (acta, §2.3)

`python scripts/run_r8_post_hoc.py --workers 2 --n-power 1000 --n-null 1000 --n-curve 400` →
`results/2026-12-16_r8_post_hoc/` (`diagnostics.md`, `diagnostics.json`, `power.npz`, `manifest.json`). La entrada a
los datos es la misma puerta de R8 (`observed_target` exige la preinscripción congelada). Los cinco mejores ajustes de
R8 se reproducen al 1e-6.

### 3.1 Contribución de BAO, supernovas y CMB

| Modelo | T_BAO | T_SN | T_CMB | T |
|---|---|---|---|---|
| Contacto Tc+E2 | +0.900 | +2.636 | −1.321 | +2.215 |
| T1+E3 | +2.263 | +4.746 | +0.082 | +7.091 |
| Control (conversión constante) | +1.454 | +4.237 | −2.444 | +3.247 |
| w0waCDM | +3.144 | +5.534 | +2.540 | +11.217 |

El contacto gana sobre todo en las supernovas y lo devuelve en parte en el CMB: la conversión añade materia después de
z_ini, el CMB ve la materia temprana M_early y el ajuste paga la diferencia. El w0waCDM mejora los tres bloques a la vez.

### 3.2 Dependencia de la frontera ξ = 1

Perfil en ξ (nuevo en [0, 1], unido al barrido congelado de la extensión): T sube de −0.89 en ξ = 0 (solo evaporación:
el contacto no contiene a ΛCDM) a +2.215 en ξ = 1 y alcanza su máximo, **+2.61 en ξ ≈ 1.45**; desde ξ ≈ 3 empeora a
ΛCDM y es inadmisible desde 12.1. La distancia a la región no baja de **8.70**. Soltar la cota vale 0.40 en χ²: la letra
no depende de ella, y la proyección no entra en la región con ningún ξ.

### 3.3 Forma temporal de Q(z) y una identidad exacta

Con u = ln(1 + z), la ECV tiene w_ECV = −1 + q/3, y el observador que supone materia conservada ve una «energía oscura»
ρ_DE,ef = E² − (Ω_b + M_early)e^{3u} − Ω_r e^{4u}. Al derivar, el término de la ley se cancela:

  **1 + w_ef(u) = (M(u) − M_early)·e^{3u} / ρ_DE,ef(u).**

Es exacta en este fondo (plano, intercambio conservativo, el CMB ve M_early) y se comprueba en
`tests/test_r8_diagnostics.py`. Consecuencia: **w_ef cruza −1 solo si la MCV neta ganada desde z_ini, Δ(z), cambia de
signo**. Una ley que solo condensa (Δ ≥ 0 en todo z) da w_ef ≥ −1 en todas las épocas y no puede dar el cruce que
prefiere el w0waCDM (w > −1 hoy, w < −1 a z ≳ 0.4).

| Caso | Δ(0) | w_ef(0) | w_ef(1) | ¿Δ cambia de signo? | Proyección | Distancia |
|---|---|---|---|---|---|---|
| Contacto, ξ = 1 | +0.047 | −0.978 | −0.983 | no | (−0.973, −0.020) | 9.06 |
| Contacto, ξ ≈ 1.51 (extensión) | +0.075 | −0.964 | −0.973 | no | (−0.955, −0.033) | 8.69 |
| T1+E3, dominio | +0.159 | −0.916 | −1.048 | sí (Δ < 0 en z ≈ 0.5–2.5) | (−0.918, −0.236) | 3.66 |
| T1+E3, extensión | +0.274 | −0.829 | −1.161 | sí | (−0.826, −0.617) | 0.03 |
| w0waCDM (mejor ajuste) | — | −0.818 | −1.145 | — | (−0.818, −0.655) | 0 |

**El fallo del contacto es de forma, no de amplitud**: con las afueras por defecto, la condensación Tc domina a la
evaporación E2 en todo z desde que ξ > ξ_eq ≈ 0.21, Δ(z) ≥ 0 y su trayectoria en el plano es casi horizontal
(wa ≈ 0).

### 3.4 Degeneraciones

Fisher (Gauss–Newton) en el óptimo interior de la extensión: corr(ξ, Ω_m) = +0.98 y corr(ξ, h) = −0.88 en el contacto;
corr(ξ_t, Ω_m) = +0.94 y corr(ξ_e, Ω_m) = +0.86 en T1+E3. Los datos fijan sobre todo la combinación «materia de hoy frente
a materia temprana»: la amplitud de la conversión y Ω_m son casi la misma dirección.

### 3.5 Origen de «afueras: entorno»

| Ley | Máx. por defecto | Máx. entorno | Cociente |
|---|---|---|---|
| Tc | 0.1105 | 0.2542 | 2.3 |
| E2 | 0.02231 | 2.091 | **93.7** |
| ξ_eq | 0.2108 | 157.7 | 748 |

Con la media del entorno como afueras, la evaporación E2 (que no lleva constante) crece dos órdenes de magnitud y la
condensación solo ×2.3. Con ξ ≤ 1 el contacto no puede compensarla: Δ_hoy = −0.13 y T = −41.67 (SN 88.75 y BAO 29.22
frente a 64.19 y 12.87 de Q0). **Fuera del dominio el resultado cambia de signo**: con ξ libre hasta 20, el óptimo está
en ξ ≈ 4.29 con T = +11.39, Δ_hoy = +0.174 y proyección (−0.827, −0.615), a distancia 0.03 de la región; en el perfil,
la distancia baja de 8.23 (ξ = 3.0) a 0.54 (ξ = 4.0) y vuelve a 4.67 (ξ = 5.2). Con esta afuera la evaporación domina a
z intermedio y la condensación al final: en el óptimo Δ(z) es +0.174 hoy, +0.006 en z = 0.5 y −0.057 en z = 1, y w_ef
cruza −1 cerca de z ≈ 0.5, como exige la identidad de 3.3.

**Lectura.** Es una observación a posteriori, fuera del dominio preinscrito (ξ ∈ [0, 1], decisión 1 del 14-nov) y en una
configuración de sensibilidad elegida entre diez y con 27 brazos posibles: no es evidencia a favor de nada. Muestra que la
conducta empírica del contacto depende de una hipótesis auxiliar astrofísica (el modelo de las afueras, decisión 6) tanto
como de la ley.

### 3.6 Condición de crecimiento

Δχ²_fσ8 frente a Q0 (umbral 3.84): contacto +0.454 / +0.019 / −0.025 (ligado / reservorio / homogéneo); T1+E3 −0.385 /
−0.306 / −0.212. Pasa en todas las variantes: la letra C (falta de significación) no depende del crecimiento.

### 3.7 Masa, concentración y abundancia de halos

Tabla congelada de `07_sensitivity.json`, solo leída: Press–Schechter T = +2.63; M_min = 1e6 / 1e10: +2.41 / +1.84;
k = 2: +3.17; cierre lineal +2.31; capa del borde +2.18; c = 10: +2.23; tasas de hoy +2.22; z_ini = 20: +2.21. En todas
ξ = 1 en la cota y la distancia está entre 8.07 y 9.43. El resultado es robusto a la masa, la concentración, la función
de masa y el arranque; solo la definición del entorno lo cambia cualitativamente (3.5).

### 3.8 Sin el bloque del CMB

Recalculado con un objetivo coherente: T = +2.7035, el contacto a 4.505 del mejor w0waCDM y ΛCDM a 7.208. Coinciden con
los guardados. **Hallazgo menor de contabilidad**: en `07_sensitivity.json` los χ² sin CMB llevan una constante
Σ(x_CMB/σ)² = 1.1387×10⁷, porque el objetivo blanqueado conserva sus tres componentes del CMB mientras la teoría las
pone a cero (σ = ∞). Por eso esos ajustes salen con `ok = false`. Las diferencias (T y distancias) no cambian, y nada
de esto entra en la letra. Arreglarlo en el script congelado es una decisión aparte; aquí se documenta y se recalcula.

### 3.9 Capacidad estadística

Réplicas desde una «verdad» distinta del nulo, analizadas con la prueba congelada (mismos ajustes y puntos de partida;
p con las 20 000 réplicas nulas congeladas; T_crítico = 2.297, frente al T observado 2.215). Oráculo: las réplicas 0–29
del bootstrap congelado de R8 se reproducen con su semilla a 7.2×10⁻⁹.

| Verdad simulada | n | p < 0.05 | A (significativa y en la región) | B | Proyección en la región |
|---|---|---|---|---|---|
| Q0 (control nulo) | 1000 | 0.038 ± 0.006 | — | — | — |
| Contacto, ξ = 1 (mejor ajuste del dominio) | 1000 | **0.224 ± 0.013** | 0.204 | 0.020 | 0.967 |
| Contacto, ξ ≈ 1.45 (óptimo de la extensión) | 1000 | **0.474 ± 0.016** | 0.405 | 0.069 | 0.926 |

Curva de potencia (solo la significación; en cada ξ_v la cosmología es la del perfil de los datos), n = 400 por punto:

| ξ_v | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
|---|---|---|---|---|---|---|
| T de esa verdad en los datos | +1.05 | +2.21 | +2.62 | +2.25 | +1.13 | −0.75 |
| Potencia (p < 0.05) | 0.10 | 0.29 | 0.50 | 0.68 | 0.86 | 0.96 |

**Lectura.** (i) Para las amplitudes que los datos prefieren dentro del modelo (ξ ≈ 1–1.5) la prueba tenía una
potencia del 22–50 %: la falta de significación, por sí sola, informa poco sobre ellas. Para ξ ≳ 2.5 la potencia supera
el 85 %, pero esas amplitudes ya empeoran el ajuste. (ii) La parte fuerte del resultado es la región: si el contacto con
ξ = 1 fuera la verdad, su proyección caería dentro de la región del 95 % en el 96.7 % de las réplicas, y a una distancia
≥ 9.06 (la de los datos) solo en el **0.5 %** (2.1 % con ξ ≈ 1.45). Es otra forma de decir 3.3: los datos no tienen la
forma que este contacto produce. (iii) El control nulo da 0.038 ± 0.006 frente al 0.05 nominal: dentro de 2σ, y la
reproducción exacta del bootstrap congelado descarta un error del procedimiento. Todo esto es posterior al conocimiento
del resultado y no cambia la letra.

### 3.10 Diferencias físicas entre Tc+E2 y T1+E3

- **Estructura.** El contacto tiene una constante (ξ); E2 no lleva constante porque su normalización la fija la ley del
  borde, y el balance lo fija ξ_eq. T1+E3 tiene dos (ξ_t, ξ_e): la condensación T1 ∝ f_h (fracción de materia en halos) y
  la evaporación E3 ∝ (1 − k·f_h). Cuando f_h es pequeña domina la evaporación; cuando crece, la condensación.
- **Consecuencia.** Por la identidad de 3.3, esa alternancia hace que Δ(z) cambie de signo y que w_ef cruce −1. El
  contacto por defecto no alterna.
- **¿Hay una razón física independiente para estudiar T1+E3?** El catálogo la contenía antes de R8 (decisión 1), pero
  elegirla ahora es a posteriori. Una razón independiente tendría que salir de la ontología antes de mirar los datos: por
  ejemplo, una derivación desde el Campo de Adrián o desde el borde de gravedad nula de que la evaporación domina mientras
  los halos son minoritarios y la condensación cuando dominan, con una predicción del redshift del cambio de signo de Δ
  (z ≈ 0.4–0.5 en el ajuste del dominio). Sin eso, T1+E3 es una regularidad encontrada en los datos. Además pide
  Δ_hoy = 0.16 en el dominio (0.27 con Ω_m = 0.43 en la extensión): una fracción grande de la materia de hoy convertida
  después de z = 6.
- **No se promociona** (acta, §2.3). Su p = 0.009 queda por encima del umbral de Holm (0.0019 para el primero de 26).

## 4. Estados por dimensión

| | 1a | 1b | 1c | 1d |
|---|---|---|---|---|
| Ontología | definida | definida | definida | definida |
| Matemática | condicional | condicional | condicional | condicional a las reglas congeladas |
| Física | pendiente | pendiente | consistente en el dominio de R8 | consistente |
| Computación | implementada | implementada | verificada | verificada |
| Empiria | sin contrastar | sin contrastar | sin contrastar | **excluida (solo esta predicción y dominio)** |

## 5. Hallazgos de este PR

1. Identidad del signo de 1 + w_ef (3.3): derivada y comprobada; explica por qué el contacto no llega a la región.
2. Dependencia de la hipótesis auxiliar de las afueras (3.5): ξ_eq cambia ×748 con la definición del entorno.
3. Contabilidad del caso sin CMB (3.8): constante no restada; resultados sin cambio.
4. Potencia (3.9): baja para las amplitudes preferidas (22–50 %); el fallo de la región sería muy raro si el contacto
   fuera la verdad (0.5 % de las réplicas con ξ = 1).

## 6. Decisión que requiere al autor

**¿Se prepara una ronda nueva de la conversión ECV–MCV, declarada posterior al conocimiento de R8?** Alternativas:
(a) cerrar aquí la línea de la ley Q de halos y conservar R8 como resultado negativo de la predicción; (b) preparar una
ronda R9 que fije antes de mirar los datos el modelo de las afueras y el dominio de ξ desde la ontología, con la
penalización por la búsqueda declarada; (c) preparar primero una derivación ontológica del cambio de signo de Δ(z)
(¿cuándo evapora y cuándo condensa la MCV?) y solo con ella una ronda nueva. Ninguna congela nada sin su aprobación, y
en (b) y (c) los datos de R8 ya no son ciegos: haría falta un conjunto nuevo o una penalización explícita.

## 7. Revisión cruzada por Claude Code

1. **Hipótesis.** (i) El registro refleja la decisión del autor sin ampliar ni recortar su alcance. (ii) Los diagnósticos
   reproducen R8 y no tocan su letra. (iii) La identidad 1 + w_ef = (M − M_early)e^{3u}/ρ_DE,ef es exacta en este fondo.
2. **Fundamento ontológico.** Conversión ECV ↔ MCV en el borde de los halos (decisión c y decisión 8 del 13-nov), con la
   energía total conservada.
3. **Ecuaciones.** §3.3; `cosmology/r8_diagnostics.py` (cabecera).
4. **Supuestos.** Los de R8 (fondo plano, primer orden en la ley, perfiles en el fiducial de Planck, CMB comprimido R8-B).
5. **Archivos.** `docs/hypotheses_registry.yaml`, `docs/matriz_hipotesis.md`, `tests/test_hypotheses_registry.py`,
   `cosmology/r8_diagnostics.py`, `scripts/run_r8_post_hoc.py`, `tests/test_r8_diagnostics.py`,
   `results/2026-12-16_r8_post_hoc/`, este documento, el acta, la fila `ley-q-catalogo-r8` y el CHANGELOG.
6. **Comandos.** `pytest tests/test_hypotheses_registry.py tests/test_r8_diagnostics.py`;
   `python scripts/update_hypotheses.py` (sin propuestas para R8); `python scripts/run_r8_post_hoc.py --workers 2
   --n-power 1000 --n-null 1000 --n-curve 400` (sha256 de las salidas en `manifest.json`).
7. **Resultados.** §3.
8. **Incertidumbres.** Error de Monte Carlo de la potencia (en la tabla); Fisher solo en óptimos interiores; el primer
   orden en la ley (los perfiles no se recalculan en el fondo modificado).
9. **Errores que buscar.** Que el detalle de «excluida» diga más de lo que dice el acta; doble conteo de R8 entre 1a–1d;
   el signo de q (q > 0 condensa ECV en MCV); el borde de la rejilla en las derivadas numéricas de w_ef; que la
   reproducción del bootstrap congelado use su semilla y su orden de ajustes.
10. **Experimentos alternativos.** Repetir 3.3 con el integrador de EDO en vez de la cuadratura; recalcular la potencia
    con la región (letra A) en la curva completa; una ronda sintética con un Δ(z) que cambie de signo como control positivo.
11. **Consecuencias.** H-DARK-1d excluida con alcance limitado; la hipótesis general sigue abierta; la forma que exigen
    los datos queda traducida a la ontología (Δ(z) debe cambiar de signo).
12. **Refutación.** Un fondo de este modelo con Δ ≥ 0 en todo z y w_ef < −1 en algún z refutaría la identidad; una
    réplica del bootstrap congelado que no se reproduzca invalidaría la potencia.
