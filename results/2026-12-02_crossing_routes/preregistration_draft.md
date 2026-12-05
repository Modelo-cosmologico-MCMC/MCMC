# Borrador de preinscripción — Las cuatro salidas del lema de no-cruce: rutas de cruce de la diagonal en el reloj S (T-CONV-2)

**BORRADOR, sin congelar y sin corridas.** sha256 de `preregistration_draft.json`: `540f624a35e8b55c3242869cdf19adcf45e8017c33333c116376dfb0e8a11a83`. La aprobación del autor debe citar este sha256.

**Pregunta**: ¿Cruza alguno de los brazos a–c la diagonal θ = π/4 en S ∈ [0.95, 1.05] con una sola escala, la misma en los tres δ₀, cumpliendo la Monotonía con trabajo, la salida hacia Mp y la tolerancia de T₀?

**Encargo**: «Plan de pruebas para Claude Code: de los avances a las hipótesis del MCMC» (29-nov-2026, con los añadidos del 30-nov y del 2-dic), PR-2 theory/crossing-routes: T-CONV-2, las cuatro salidas del lema (H-CONV-1, H-FLOR-1).

> Criterio común, congelado antes de correr. Cruce de θ = π/4 con S en [0,95; 1,05], una sola escala calibrada, Monotonía en la forma S = (W − ΔF)/Θ cuando los acoplos fluyen, P(Mp) > 0,5 a la salida de S₀ y T₀ dentro del 10 % de c̄δ₀³. Rejilla δ₀ ∈ {0,003; 0,01; 0,0554}.
>
> Letras. A: un brazo a–c cumple todo en los tres δ₀. B: cruza fuera de la ventana o con dos escalas. C: ningún brazo cruza. INDETERMINADO: puertas numéricas. Letra por brazo; el brazo a lleva la marca «pendiente de D-4».
>
> Lectura sin letra para Florencia. Publicar el S en que ⟨γ_S⟩ = ρ²·cos 2θ cambia de signo: es el candidato natural al disparador de Florencia (H4 del Ap. J). Si no hay cruce, no hay disparador.
>
> Qué alimenta. A en b o c da a H-CONV-1 un mecanismo y fija κ, la entrada que falta a la unidad de S tras Florencia (E3 de core/s_post_unit). C en todos lleva la Prop. 3.5 a definición (decisión D-3).

## Brazos

| brazo | qué rompe del lema | opciones del reloj | escala | malla | fijo | marca |
|---|---|---|---|---|---|---|
| a | el signo fijo | tilt_cross_f = f_× (η_eff = η₀·(1 − f/f_×)) y angular_A = A | f_× | 26 valores en [0.5, 1] | {"angular_A": 1.0} | pendiente de D-4 |
| b | que el estado final sea el que cuenta | J_circ = \|J\|, circulation_C = 'V' | \|J\| | 25 valores en [0.5, 20] | — | — |
| c | que la dinámica sea de gradiente | kappa_conv = κ̂ (κ = κ̂·ρ₊/T₀) | κ̂ | 25 valores en [0.05, 20] | — | — |
| d | todo (control, sin letra) | perfil θ_imp(S) = (π/4)·min(1, S/S_diag), S_diag = S_V3D | — | — | — | — |

- **delta0_grid**: [0.003, 0.01, 0.0554]
- **clock**: reloj por defecto (core/s_clock.py): rayo θ_nuc = 0, punto de escape, acoplos fijos, con la inclinación (ē = 1), G = 1, d_sigma_hat = 5e-4; cada brazo añade sus opciones
- **T₀/c̄δ₀³ del reloj por defecto (medido antes de congelar)**: {'0.003': 1.073709, '0.01': 1.133323, '0.0554': 1.304339}
- **referencia de T₀ para el criterio**: default_clock (la desviación respecto de c̄δ₀³ se publica aparte)
- **presupuesto**: 76 valores × 3 δ₀ = 228 corridas del reloj

**Instrucción del autor del 3-dic** (`docs/instruccion_autor_2026-12-03.md`, sha256 `a91d6759d91ff4ec067b4308f80521ad4006fbca4a6fdb08de601020d12edf2a`):

> **PR-2:** mantén `angular_A = 1` fijo y registra tanto la variación relativa de T₀ frente al reloj por defecto como su desviación respecto de la ley canónica. La D-4 permanece abierta.

## Reglas

- **S_window**: [0.95, 1.05]
- **tol_identity**: 1e-06
- **T0_rel_tol**: 0.1
- **T0_criterion**: T₀ de cada corrida frente a la del reloj por defecto en su δ₀: |cociente − 1| ≤ T0_rel_tol (que el brazo no deforme la Tensión Primordial más de un 10 %)
- **T0_published_without_letter**: la desviación de T₀ respecto de la ley canónica c̄δ₀³ se publica aparte en cada corrida; el reloj por defecto ya se aparta de ella (inclinación del canon), y cumplir el criterio no es cumplir la ley canónica
- **letters**:
    - A: un valor de la única escala del brazo, el mismo en los tres δ₀, cruza θ = π/4 en la ventana y cumple la identidad de la Monotonía con trabajo, la salida hacia Mp y T₀ dentro de la tolerancia
    - B: cruza fuera de la ventana, o con un valor distinto de la escala en cada δ₀ (dos escalas), o sin alguna otra condición del criterio común
    - C: ninguna corrida del brazo cruza θ = π/4
    - INDETERMINADO: alguna puerta numérica (identidad > tol_identity, descenso sin terminar, divergencia) o falta alguna corrida
- **crossing**: el primer cruce hacia arriba de θ = π/4 (interpolación lineal en S); un cruce transitorio cuenta, y se publica si vuelve
- **monotonia_form**: S = (W − ΔF)/Θ cuando los acoplos fluyen: en el reloj, la identidad S = f − f₀ + (W_J + W_conv + W_tilt)/T₀ a tol_identity (Θ ≡ T₀, ΔF ≡ ΔV). Es puerta numérica
- **mp_exit**: P(Mp) > 0.5 a la salida de S₀: en el reloj clásico la salida es determinista por el rayo θ_nuc = 0 y la inclinación inicial η₀ > 0, así que se comprueba como θ_nuc < π/4 (P(Mp) = 1)
- **per_arm**: letra por brazo con la regla; el brazo a lleva la marca «pendiente de D-4»
- **global**: la de T-CONV-2 es la mejor de los brazos b y c (A > B > INDETERMINADO > C); el brazo a se publica aparte
- **control_d**: θ_imp(S) = (π/4)·min(1, S/S_diag), S_diag = S_V3D: el detector debe dar el cruce en S_diag; sin letra
- **florencia_without_letter**: S en que ρ²·cos 2θ cambia de signo en cada corrida (candidato a disparador de Florencia, H4 del Ap. J); si no hay cruce, no hay disparador

## Lo que ya se sabe (no es ciego en todo)

- lema de no-cruce (PR-1): con la parte impar ≥ 0 del lado de Ep el estado final queda del lado de Mp; ½μ²χ², los términos angulares pares, el acoplo mixto y J∇C con C = V cumplen sus hipótesis
- vacío 2D (22-sep, results/2026-09-22_vacuum_2d, desenlace INDETERMINADO): en el piloto, la corriente de conversión cruza solo con κ̂ ≥ 2 (S 0.81 y 0.66) y vuelve al polo; la rotación de la inclinación con un empujón |J| = 0.1 cruza en S = 0.880 para f_× ≤ 0.8 y no cruza para f_× ≥ 0.9
- §3.25: con C = V, J∇C cruza solo si |J| ≥ |J|_min (≈ 1.36–1.39 para δ₀ = 0.003–0.03), el cruce tiene un S máximo < 1 y subir |J| lo adelanta
- término angular (23-oct, results/2026-10-23_angular_term): con η fija ninguna A de la ventana [t/4, 1 + t/√2] cruza; con A = 1 el vacío 2D queda a 0.026 rad de la diagonal en δ₀ = 0.003
- plan del 29-nov: los intentos que rompen el lema cruzaron solo de forma transitoria, en S = 0.75–0.93, y volvieron al polo

## Comprobaciones antes de congelar

sin correr ningún brazo: las configuraciones de los tres brazos se construyen en los tres δ₀ (el reloj encuentra punto de escape con A = 1), el detector da el cruce de θ_imp en S_diag, y T₀/c̄δ₀³ del reloj por defecto se mide en la rejilla.

## Expectativa (E13, escrita antes de congelar)

Ninguna A en b ni en c: por lo ya publicado, J∇C y la corriente de conversión cruzan de forma transitoria antes de la ventana (S ≈ 0.66–0.93) y vuelven al polo. Se espera B en b y en c si cruzan en los tres δ₀, y C en algún δ₀ donde la escala de la malla no baste. En el brazo a el cruce sigue al cambio de signo de η_eff en f = f_×, así que con f_× cerca de 1 puede caer en la ventana por construcción: una A ahí no sería un mecanismo, y por eso queda pendiente de la D-4. La desviación de T₀ respecto de c̄δ₀³ (7–30 % ya en el reloj por defecto) se publica aparte y no es un cumplimiento de la ley canónica. Con C o B en b y c, la Prop. 3.5 queda para la D-3 («se acerca con residuo» o definición).

## Consecuencias declaradas antes

Qué alimenta. A en b o c da a H-CONV-1 un mecanismo y fija κ, la entrada que falta a la unidad de S tras Florencia (E3 de core/s_post_unit). C en todos lleva la Prop. 3.5 a definición (decisión D-3).

## Decidido antes de congelar

- T₀: el criterio compara la T₀ de cada corrida con la del reloj por defecto en su δ₀ (≤ 10 %), y la desviación respecto de la ley canónica c̄δ₀³ se publica aparte. El reloj por defecto ya da T₀/c̄δ₀³ = 1.0737 (δ₀ = 0.003), 1.1333 (δ₀ = 0.01), 1.3043 (δ₀ = 0.0554): con la lectura literal ningún brazo podría dar A en δ₀ = 0.01 y 0.0554 (instrucción del autor del 3-dic).
- Brazo a: angular_A = 1 fija, sin calibrar; su única escala calibrada es f_× (instrucción del autor del 3-dic). La D-4 sigue abierta y ninguna letra la decide.

## Elecciones declaradas que conviene revisar

1. Brazo a, u(S): el reloj usa f del paisaje de referencia, no S; en el flujo de gradiente S = f − f₀ + W/T₀. Además, el mínimo cruza la diagonal cuando η_eff = 0, es decir en f = f_×: con f_× cerca de 1 el cruce puede caer en la ventana por construcción. Es la razón de la marca «pendiente de D-4»: el signo de la parte orientada cambia a mano.
2. Cruce transitorio: cuenta el primer cruce hacia arriba, vuelva o no (brazo b: «la Prop. 3.5 dice cruza, no termina en»). El regreso se publica sin letra.
3. Monotonía con trabajo: se lee como la identidad S = f − f₀ + (W_J + W_conv + W_tilt)/T₀ que el reloj ya comprueba (Θ ≡ T₀, ΔF ≡ ΔV), como puerta numérica.
4. P(Mp) > 0.5 a la salida: en el reloj clásico la salida es determinista (rayo θ_nuc = 0 con η₀ > 0), así que se cumple por construcción. La salida cuántica es la de PR-3.
5. Otra condición fallida con cruce en la ventana (T₀, salida): se lee B. El plan no lo escribe.
6. Agregación: la letra de T-CONV-2 es la mejor de b y c; el brazo a se publica con su marca y no entra hasta la D-4.
7. Mallas de la escala: f_× en [0.5, 1] (26 valores), |J| en [0.5, 20] y κ̂ en [0.05, 20] (25 valores, geométricas), en la línea de las del vacío 2D. Una escala «única» es un valor de la malla común a los tres δ₀.

## Para congelar

- la aprobación del autor en docs/aprobacion_autor_t_conv_2.md, citando el sha256 de este borrador
- ninguna corrida en el directorio de resultados
- el borrador regenerado idéntico al aprobado; cualquier cambio posterior abre una ronda nueva, declarada no ciega

## Lo que no puede decidir

- que un brazo sea el mecanismo del tratado: la letra dice si sitúa el cruce con una escala, no si es verdadero
- el signo de la parte orientada a lo largo de S (D-4): el brazo a lo cambia a mano
- la sede cuántica de la salida de S₀ (PR-3)
- nada observable: recorrido interno del reloj (E8)
