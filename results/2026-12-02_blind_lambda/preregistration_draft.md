# Borrador de preinscripción — Prueba ciega de λ: la cascada de habilitación de R6 con pesos de leyes sin el 10 (T-CASC-1)

**BORRADOR, sin congelar y sin corridas.** sha256 de `preregistration_draft.json`: `d3a0560d3b465385f98761799dcd9252988bd23b825cadabdb8381075b2a1824`. La aprobación del autor debe citar este sha256.

**Pregunta**: Con el instrumento, las puertas, los controles y la regla de letras de la ronda 2 de R6, y los pesos del Basal y de las tres direcciones latentes dados por una ley que no contiene el 10, ¿hay tres colapsos completos, en orden, con los dos cocientes de gatillos en [7, 14] en los tres δ₀?

**Encargo**: «Plan de pruebas para Claude Code: de los avances a las hipótesis del MCMC» (29-nov-2026, con los añadidos del 30-nov y del 2-dic), PR-4 clock/cascade-close-and-blind-lambda: T-CASC-1 (H-CASC-1).

> Prueba ciega de λ. Misma regla de letras que R6 (cocientes de gatillos en [7, 14]), con pesos que no contienen el 10. Tres leyes, congeladas antes de correr: (i) tensiones por herencia en cadena, η_(k+1) = ḡ·√δ₀·x_k con ḡ declarado; (ii) dimensiones de la Cadena de Álgebras (2, 4, 8, 16); (iii) marginalidad del séxtico por dimensión (Prop. H.1).
>
> Expectativa E13, escrita antes. C en las tres: la Cadena duplica (razón 2) y la marginalidad sugiere 4:2:0.
>
> Qué alimenta. Con C en las tres, la v36 declara la Década postulado del Axioma 5, y la decisión 7 queda como hipótesis sin derivar. Una A en alguna sería la primera derivación candidata de λ.

## Lo que se toma de R6

Ronda 2: `results/2026-11-13_enabling_cascade_round2`, preinscripción `629cf13a25d66f6187361e992d7e7f8d14a6a7742cfdd6da24023902610d5a24`, letra global A (A no ciega, con λ = 10 calibrado; en la sensibilidad la A solo sale con λ entre 7 y 13. R6 no deriva λ).
Se reutiliza: la regla de letras, las puertas y sus tolerancias, los brazos de puerta y de control, la rejilla de δ₀, la base del modelo (amplitudes en logaritmo) y la función de celda del análisis.

## Las leyes

| ley | estado | pesos (V0D, V1D, V2D, V3D) | umbrales nominales | cocientes nominales | se puede correr | fuente |
|---|---|---|---|---|---|---|
| (i) tensiones por herencia en cadena, η_(k+1) = ḡ·√δ₀·x_k con ḡ declarado | pendiente de definición | — | — | — | — | cálculo del Proyecto con guion fuera del repositorio («herencia ḡ», tabla de fuentes del plan) |
| (ii) dimensiones de la Cadena de Álgebras (2, 4, 8, 16) | definida | 2, 4, 8, 16 | 0.067, 0.200, 0.467 | 3.00, 2.33 | sí | C(d+1, 0) para d = 0..3, dimensión 2^(d+1) (core/florencia.chain_generators; caps. 5-6) |
| (iii) marginalidad del séxtico por dimensión (Prop. H.1) | definida | 6, 4, 2, 0 | 0.500, 0.833, 1.000 | 1.67, 1.20 | no (un peso cero) | [C0] = 6 − 2d para d = 0..3 (core/s_clock.sextic_coupling_dimension; Prop. H.1) |

Leyes que se congelan: herencia, cadena, marginalidad. Lectura de un sector de peso cero: PENDIENTE de la decisión del autor.

## Declarado

- **delta0_grid**: [0.003, 0.01, 0.0554]
- **clock**: reloj por defecto (core/s_clock.py): rayo θ_nuc = 0, punto de escape, acoplos fijos, con la inclinación (ē = 1), G = 1, d_sigma_hat = 5e-4
- **model**: V̂ = V̂0 + Σ_k W_k·[½·m_k²·q̂_k² + ¼·q̂_k⁴], m_k² = −tanh((Y_{k−1} − θ_g)/Δ_g), Y_0 = ρ̂²/ρ̂₊², Y_k = q̂_k² (core/enabling_cascade.py); flujo de gradiente puro en las cinco variables con la rigidez G del reloj
- **base** (la de la ronda 2 de R6 sin λ): {"gate_theta": 0.9, "gate_Delta": 0.05, "seeds": [1e-06, 1e-06, 1e-06], "dS_step": 0.0002, "noise_floor": 0.0, "tension_reference": "measured", "gated": true, "amplitude_representation": "log"}
- **base_clock**: {"d_sigma_hat": 0.0005}
- **weights**: W_k = 4·(profundidad nominal), respecto de la T₀ MEDIDA, con el reparto de cada ley (como R6)
- **brazos por ley**: base, convergencia, sin_semilla, semilla_1e-3, semilla_1e-9, suelo_1e-18, sin_compuerta, jerarquia_rota, pesos_iguales (los de R6, con el reparto de la ley; pesos_iguales conserva su 1:1:1:1); sin brazos de sensibilidad

## Reglas (las de la ronda 2 de R6, sin tocar)

- **evaluated_on**: los S de los gatillos de los tres colapsos completos (gatillo y habilitación) del brazo base, por δ₀
- **A_interval**: [7.0, 14.0]
- **n_collapses_required**: 3
- **letters**:
    - A: los dos cocientes S_{k+1}/S_k en [7, 14]
    - B: uno de los dos en [7, 14]
    - C: ninguno en [7, 14], o menos de tres colapsos completos
    - INDETERMINADO: alguna puerta numérica o algún control obligatorio falla
- **order**: puertas → controles → C → B → A
- **per_cell**: letra por δ₀; la global es la peor con el orden A < B < INDETERMINADO < C
- **gates**:
    - finished: el descenso del brazo base termina (velocidad proyectada ≈ 0, ninguna dirección sembrada inestable), sin divergencia y sin subdesbordamiento de una dirección sembrada
    - monotonia_max_dV_over_T_total: 1e-12
    - identity_max_abs_diff: 1e-06
    - trigger_is_min_eigenvalue: en cada colapso el autovalor que cruza cero es el mínimo del hessiano reducido
    - hierarchy: los colapsos salen en el orden V1D, V2D, V3D
    - final_state: hessiano reducido definido positivo al final y |V_final − V_mín| ≤ final_V_tol·T_total
    - final_V_tol: 1e-09
    - convergence_rel: 0.0001
    - convergence: con el paso a la mitad (d_sigma_hat y dS_step) hay el mismo número de colapsos y cada S de gatillo cambia ≤ convergence_rel en valor relativo
- **controls**:
    - sin_semilla: con las tres semillas a cero no hay ningún colapso completo y f final coincide con la parte del Basal, T₀/T_total, a no_seed_rel
    - no_seed_rel: 1e-06
    - semilla: con semilla 1e-3 y 1e-9 hay los mismos colapsos y cada S de gatillo cambia ≤ seed_rel respecto de 1e-6
    - seed_rel: 0.001
    - suelo: con un suelo de ruido de 1e-18 (fuente continua en lugar de semilla inicial) cada S de gatillo cambia ≤ seed_rel
    - sin_compuerta: sin compuerta (m_k² ≡ +1) no hay ningún gatillo ni colapso
    - jerarquia_rota: con q_1 sin sembrar y q_2, q_3 sembradas no hay ningún colapso completo
    - pesos_iguales: con el reparto 1:1:1:1 la regla de letras da C (la A no sale por construcción)
- **sensitivity_without_letter**: barrido de λ (5, 7, 14, 20; con el suelo de 1e-18 para que el flotante no apague q_2), referencia de los pesos c̄·δ₀³ en lugar de la T₀ medida, y compuerta (θ_g = 0.8 y 0.95; Δ_g = 0.02 y 0.1): se publican con la lectura de la regla, sin letra
- **published_without_letter**:
    - desviación de cada gatillo respecto de 0.009 / 0.099 / 0.999
    - recuento de números elegidos: con la ley de escala, λ, θ_g y Δ_g; con pesos independientes, tres pesos, θ_g y Δ_g
    - el juguete radial del oráculo (sin inclinación), como referencia ya pública
- **no_letter_on_lambda**: True

## Agregación

- **per_law**: letra por δ₀ con la regla de R6; la de cada ley es la peor sobre δ₀ (A < B < INDETERMINADO < C)
- **test_letter**: la de T-CASC-1 es la mejor de las leyes congeladas (A > B > INDETERMINADO > C)
- **zero_weight_law**: una ley con un tramo de peso cero no se corre; su letra es la lectura que fije el autor antes de congelar
- **r6_items_not_applicable**: sensitivity_without_letter, published_without_letter y no_letter_on_lambda describen los brazos de R6 y se copian sin tocar para que la regla sea la congelada byte a byte; aquí no hay brazos de sensibilidad ni λ

## Expectativa (E13, escrita antes de congelar)

C en las dos leyes definidas y, con lo que se sabe, en las tres. Cadena (2, 4, 8, 16): umbrales nominales 0.067, 0.200, 0.467 y cocientes 3.00, 2.33, lejos de [7, 14]: la Cadena duplica. En R6 los gatillos medidos se apartaron de los cocientes nominales un 3 % como mucho (11.24–11.30 y 10.12 frente a 11 y 10.09), así que la C solo cambiaría si el reloj completo se alejara del reparto mucho más que allí. Marginalidad (6, 4, 2, 0): V3D pesa cero y no hay tercer colapso posible; los dos primeros cocientes nominales son 1.67, 1.20. Es C, o INDETERMINADO según la lectura que el autor fije para un sector de peso cero. Herencia: sin definir no hay expectativa numérica. Lo que puede fallar y añadiría contenido son las puertas y los controles con estos repartos (el Basal pesa 6.7 % con la Cadena frente al 0.9 % de R6). Una A en alguna ley sería la primera derivación candidata de λ.

## Consecuencias declaradas antes

Qué alimenta. Con C en las tres, la v36 declara la Década postulado del Axioma 5, y la decisión 7 queda como hipótesis sin derivar. Una A en alguna sería la primera derivación candidata de λ.

## Puntos de revisión para el autor

1. Ley (i), herencia en cadena: PENDIENTE DE DEFINICIÓN. El plan la toma de un cálculo del Proyecto con guion fuera del repositorio («herencia ḡ»). Hacen falta qué es x_k, el valor de ḡ con su fuente y cómo pasa η_(k+1) a un peso del tramo k + 1. Sin eso no se congela; si el autor prefiere congelar (ii) y (iii) ya, la ley (i) quedaría para una ronda aparte, que seguiría siendo ciega mientras no se corra.
2. Ley (i) y la rejilla: si el cociente que da es ∝ 1/√δ₀, la rejilla de R6 contiene δ₀ = 0.01, donde 1/√δ₀ = 10. El 10 entraría por la rejilla y no por los pesos. La rejilla de esa ley debe declararse con eso a la vista.
3. Ley (ii), correspondencia: (V0D, V1D, V2D, V3D) ↔ C(1,0), C(2,0), C(3,0), C(4,0), de dimensión 2, 4, 8 y 16, con pesos proporcionales a la dimensión. La alternativa, la forma de la decisión 7 con razón 2, da (1/8, 1/4, 1/2, 1/8) y los mismos cocientes nominales (3 y 7/3); solo cambia el peso residual de V3D.
4. Ley (iii), sector de peso cero: [C0] = 6 − 2d da (6, 4, 2, 0) y V3D pesa cero. El instrumento de R6 exige cuatro pesos positivos: con W_3 = 0 la dirección q_3 es plana, no hay tercer gatillo y la puerta del estado final (hessiano definido positivo) no puede pasar. Dos lecturas: C por construcción, sin corrida (la ley no da tercer colapso: es la cláusula «menos de tres colapsos completos»); o INDETERMINADO (el instrumento no evalúa la ley). Un peso ε > 0 en lugar del cero sería un número nuevo y no se propone. Recomendación: C por construcción.
5. Ley (iii), correspondencia: la Prop. H.1 da 4:2:0 para V1D, V2D y V3D; el 6 de V0D sale de la misma fórmula con d = 0. Con otra elección para el Basal cambian los umbrales nominales, no la ausencia del tercer colapso.
6. Agregación: la letra de T-CASC-1 es la mejor de las leyes congeladas (una A en alguna, como dice el plan). Tres leyes son tres oportunidades; queda declarado aquí y no se corrige.
7. Sin brazos de sensibilidad: las leyes no tienen λ, y el barrido de la compuerta (θ_g y Δ_g) ya está publicado en R6. Si el autor lo quiere, se añade antes de congelar.

## Para congelar

- la aprobación del autor en docs/aprobacion_autor_t_casc_1.md, citando el sha256 de este borrador
- ninguna ley pendiente de definición entre las que se congelan
- la lectura de un sector de peso cero fijada por el autor
- ninguna corrida en el directorio de resultados
- el borrador regenerado idéntico al aprobado; cualquier cambio posterior abre una ronda nueva, declarada no ciega

## Lo que no puede decidir

- la Década como ley física: una A sería una derivación candidata de λ dentro del modelo efectivo de R6, con su compuerta postulada y sus dos números elegidos, no una derivación de la Década desde la Unidad Dual
- que un parámetro de orden q_k sea una dimensión espacial (decisión 5 del autor)
- si el colapso es nucleado o espinodal (R7, espera la D-5)
- nada observable: recorrido interno del reloj (E8)
