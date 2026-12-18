# Borrador de preinscripción — Las cuatro salidas del lema de no-cruce: rutas de cruce de la diagonal en el reloj S (T-CONV-2)

**BORRADOR, sin congelar y sin corridas.** sha256 de `preregistration_draft.json`: `b866b73632fb3dfd6def005449c18126c16ebbcb3b1c17a69ee52825752671fe`. La aprobación del autor debe citar este sha256.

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
- **presupuesto**: 76 valores × 3 δ₀ = 228 configuraciones, cada una con h y h/2 (más h/4 cuando la regla lo pide): unas tres veces el coste de correrlas solo con h. Desde el 18-dic, con aproximaciones lisas, cerca de la mitad de las que cruzan piden h/4 por el tramo anterior al cruce: unas siete veces el coste de h en esas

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
- **numeric_gates_2026_12_16**:
    - independent_detector: el primer cruce hacia arriba según θ y según el signo de χ = (φ_M − φ_E)/√2 (que se anula en θ = π/4 con ρ > 0) existe en los dos o en ninguno y difiere como mucho en el paso local de S; si no, INDETERMINADO
    - step_refinement: las celdas con el primer cruce en [0.95 − 0.1, 1.05 + 0.1] se repiten con d_sigma_hat × 0.5; si el primer cruce se mueve más de 0.001 o desaparece, INDETERMINADO
    - effect: solo pueden llevar a INDETERMINADO: no crean ni quitan cruces y no cambian A, B ni C
- **diagnostics_without_letter_2026_12_16**:
    - 4.1_existencia: todos los cruces de θ = π/4 con su dirección, y los del detector independiente
    - 4.2_monotonia_angular: tramos en que θ baja mientras el reloj avanza, bajada total, retroceso tras el máximo y monotonía del propio reloj (sin ella, el S del cruce no está bien definido)
    - 4.3_persistencia: longitud en S del lado de Ep (θ ≥ π/4), su fracción del recorrido posterior al primer cruce, número de regresos y lado final
    - 4.4_tensiones: T₀ frente al reloj por defecto (criterio) y frente a c̄δ₀³ (aparte), trabajo de los acoplos (W_J + W_conv + W_tilt)/T₀ y residual 1 − f al final del descenso
    - 4.5_florencia: cada cambio de signo de ⟨γ_S⟩ = ρ²·cos 2θ se clasifica como coincidente con un cruce de θ o no; con ρ > 0 y θ en [0, π/2] el cruce es necesario y suficiente, y otra clasificación señala un fallo del detector o de la trayectoria
    - 4.6_controles: control d (θ_imp), controles nulos (J = 0, κ̂ = 0: idénticos al reloj por defecto), refinamiento del paso y detector independiente, medidos antes de congelar en el reloj por defecto y en perfiles sintéticos (pre_freeze_oracles)
- **numeric_gates_2026_12_17**:
    - binding: las dos puertas del 16-dic siguen siendo vinculantes y solo llevan a INDETERMINADO (decisión del autor del 17-dic); la tolerancia del primer cruce sigue en 1e-3 en S
    - refine_all: todas las configuraciones se repiten con d_sigma_hat × 0.5, también las que no cruzan; la regla del 16-dic (|S(h) − S(h/2)| ≤ 1e-3, sin que el cruce aparezca ni desaparezca) se aplica a todas
    - classification_stability: si h y h/2 cumplen la tolerancia pero el primer cruce cambia de clase respecto de la ventana (antes / dentro / después, por los dos extremos), se corre h/4; supera la puerta si h/4 tiene la clase de h/2, cumple la tolerancia con ella y su S dista del borde más cercano al menos 2·|S(h/2) − S(h/4)| (el error estimado); entonces la fila adopta h/4. Si no, INDETERMINADO
    - false_negatives: el reloj registra la trayectoria cada cinco pasos: si la corrida con h/2 tiene un tramo de riesgo de cruce entre muestras (max(θ_i, θ_{i+1}) + ½·v_loc ≥ π/4, cota heurística declarada) antes de su primer cruce o sin cruce, se corre h/4, que no puede mostrar un cruce nuevo ni seguir con riesgo; si no, INDETERMINADO. Toda aparición o desaparición de un cruce entre resoluciones se registra aparte
    - refined_validity: cada corrida refinada pasa sus propias comprobaciones (finalización, sin divergencia, balance de trabajo, valores finitos, acuerdo de detectores y dominio C4); si no, INDETERMINADO
    - limitation: una excursión más estrecha que el muestreo de h/2 y sin rastro en las muestras vecinas no se detecta desde la trayectoria registrada; el control sintético con detección de eventos lo muestra (pre_freeze_integrator_check)
    - effect: llevan a INDETERMINADO; en el caso recuperado la fila usa el primer cruce de h/4, nunca el de h cuando h discrepa de h/2 y h/4. No cambian la regla de letras
- **numeric_gates_2026_12_18**:
    - source: hallazgo del revisor sobre el borrador f068611b… (docs/decisiones_autor_2026-12-18.md, §1): el control de cruces entre muestras omitía el tramo inmediatamente anterior al primer cruce detectado, aunque su propia cota lo marcara
    - pre_crossing_interval: el riesgo de cruce entre muestras de h/2 incluye ese tramo, con la misma cota (max(θ_i, θ_{i+1}) + ½·v_loc ≥ π/4); si lo marca, se corre h/4. Solo queda fuera el tramo del propio cruce, que no tiene sus dos muestras por debajo
    - earlier_crossing_h4: si h/4 adelanta el primer cruce más de 0.001 respecto de h/2, el fallo se etiqueta cruce_anterior_en_h4 (había un cruce entre muestras); sigue siendo INDETERMINADO, como con la regla del 17-dic
    - residual_at_h4: h/4 es la última resolución: sus tramos anteriores al de su aproximación no pueden tener riesgo (17-dic). El tramo anterior a su primer cruce, si la cota lo marca, lleva a INDETERMINADO cuando un borde de la ventana cae entre su comienzo y el cruce detectado (cruce_previo_posible_en_el_borde); si no, se publica como riesgo residual (rango en S y margen). Exigirlo sin condición haría INDETERMINADO, por construcción, a la mitad de las celdas que llegan a h/4 por ese tramo
    - effect: solo pueden pedir h/4 o llevar a INDETERMINADO; no cambian la regla de letras, la ventana, la tolerancia, las mallas ni los brazos. Las demás puertas del 16-dic y del 17-dic siguen como estaban
- **sensitivity_without_letter_2026_12_18**:
    - same_side_near_edge: por celda: h y h/2 cumplen la tolerancia y tienen la misma clase, pero S(h/2) dista del borde más cercano menos de 2·|S(h) − S(h/2)|. Es la limitación que señala la revisión de ChatGPT del 18-dic, que recomienda estudiarla como sensibilidad adicional conservando el protocolo: no pide h/4, no es puerta y no cambia ninguna letra
    - levels_resolved_only: el resumen de los niveles de resultado se publica también contando solo las celdas cuya puerta de resolución pasa, con el número de celdas sin resolver
- **result_levels_2026_12_17**:
    - levels: ['1_existencia_de_cruce', '2_cruce_en_la_ventana', '3_conversion_persistente', '4_conversion_monotona', '5_irreversibilidad', '6_disparador_fisico_de_florencia', '7_emergencia_del_regimen_temporal']
    - rule: se publican por separado y sin letra: que uno se cumpla no implica los siguientes; la letra sigue siendo la de la existencia del cruce en la ventana con el criterio común
    - not_evaluable: {'5_irreversibilidad': 'no evaluable en el reloj clásico: es determinista y no registra historias (H-BRIDGE-001C)', '6_disparador_fisico_de_florencia': 'no evaluable: el reloj da solo la condición geométrica (el cambio de signo de ⟨γ_S⟩ coincide con el cruce), no el cambio de signatura (H-BRIDGE-001H)', '7_emergencia_del_regimen_temporal': 'no evaluable en T-CONV-2 (H-BRIDGE-001I)'}

## Lo que ya se sabe (no es ciego en todo)

- lema de no-cruce (PR-1): con la parte impar ≥ 0 del lado de Ep el estado final queda del lado de Mp; ½μ²χ², los términos angulares pares, el acoplo mixto y J∇C con C = V cumplen sus hipótesis
- vacío 2D (22-sep, results/2026-09-22_vacuum_2d, desenlace INDETERMINADO): en el piloto, la corriente de conversión cruza solo con κ̂ ≥ 2 (S 0.81 y 0.66) y vuelve al polo; la rotación de la inclinación con un empujón |J| = 0.1 cruza en S = 0.880 para f_× ≤ 0.8 y no cruza para f_× ≥ 0.9
- §3.25: con C = V, J∇C cruza solo si |J| ≥ |J|_min (≈ 1.36–1.39 para δ₀ = 0.003–0.03), el cruce tiene un S máximo < 1 y subir |J| lo adelanta
- término angular (23-oct, results/2026-10-23_angular_term): con η fija ninguna A de la ventana [t/4, 1 + t/√2] cruza; con A = 1 el vacío 2D queda a 0.026 rad de la diagonal en δ₀ = 0.003
- plan del 29-nov: los intentos que rompen el lema cruzaron solo de forma transitoria, en S = 0.75–0.93, y volvieron al polo

## Comprobaciones antes de congelar

sin correr ningún brazo: las configuraciones de los tres brazos se construyen en los tres δ₀ (el reloj encuentra punto de escape con A = 1), el detector da el cruce de θ_imp en S_diag, T₀/c̄δ₀³ del reloj por defecto se mide en la rejilla, y los oráculos de la revisión del 16-dic (pre_freeze_oracles) pasan.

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
8. Revisión del 16-dic: las dos puertas nuevas (detector independiente y refinamiento del paso) son vinculantes por decisión del autor del 17-dic: un fallo de convergencia o de detección es una insuficiencia computacional (INDETERMINADO), no una conclusión física.
9. Revisión del 17-dic: la protección frente a cruces entre muestras es heurística (cota con la velocidad local) y se apoya en h/2 para todas las configuraciones y h/4 cuando hace falta; una excursión más estrecha que el muestreo de h/2 sin rastro en las muestras vecinas no se puede excluir sin cambiar el registro del reloj, que fijan otras preinscripciones. Correr h/4 en todas costaría unas siete veces el presupuesto de h.
10. Revisión del 16-dic: la clasificación de Florencia es una comprobación de coherencia (con ρ > 0 en C4 el cambio de signo de ⟨γ_S⟩ y el cruce de θ = π/4 son el mismo suceso); no decide si el cruce ES el disparador (H4 del Ap. J).
11. Revisión del 18-dic: el tramo anterior al primer cruce cuenta en el riesgo de h/2. En h/4, la última resolución, su riesgo residual solo bloquea si un borde cae en su rango: exigirlo siempre haría INDETERMINADO a la mitad de las celdas que llegan a h/4 por ese tramo (con pendiente constante la cota lo marca cuando la última muestra queda a menos de medio paso del nivel). El precio es que una celda lisa con el cruce muy cerca de un borde (a menos de unos dos pasos de muestreo de h/4) queda INDETERMINADO (muestras_rampa_junto_al_borde). La sensibilidad «mismo lado, cerca del borde» se publica sin letra y no es puerta, como recomienda la revisión de ChatGPT del 18-dic.

## Para congelar

- la aprobación del autor en docs/aprobacion_autor_t_conv_2.md, citando el sha256 de este borrador
- ninguna corrida en el directorio de resultados
- el borrador regenerado idéntico al aprobado; cualquier cambio posterior abre una ronda nueva, declarada no ciega

## Revisión del 16-dic (PR-C de H-GLOBAL-001)

Acta: `docs/decisiones_autor_2026-12-16.md` (sha256 `fbc320b49e4589f9e4eb5c34900f757ac379124e3b66bf199d0a7652bc448660`). Sustituye al borrador `540f624a35e8b55c3242869cdf19adcf45e8017c33333c116376dfb0e8a11a83`.

Cambia:
- seis diagnósticos sin letra por corrida (rules.diagnostics_without_letter_2026_12_16)
- dos puertas numéricas que solo llevan a INDETERMINADO: detector independiente y refinamiento del paso (rules.numeric_gates_2026_12_16)
- oráculos previos a congelar sin correr ningún brazo (pre_freeze_oracles)

No cambia:
- la pregunta, los brazos, las mallas, la ventana S ∈ [0.95, 1.05]
- las letras A, B, C
- angular_A = 1 fija y el criterio de T₀ frente al reloj por defecto (instrucción del 3-dic)
- la agregación (la mejor de b y c) y la marca «pendiente de D-4» del brazo a

**este borrador no está aprobado: congelarlo exige la aprobación del autor citando su sha256 (acta, §12).**

## Revisión del 18-dic (hallazgo del revisor)

Acta: `docs/decisiones_autor_2026-12-18.md` (sha256 `c588f463a5d3f04dc53a423a114f3dda48447337c77612300372f14c0df256cd`). Sustituye al borrador `f068611b4d8dd6154a91df29196986f60c09d50cbd54180332b9974b95cee738`; historia: `540f624a…` → `0b1a79b2…` → `f068611b…`.

Hallazgo: el control de cruces entre muestras omitía el tramo inmediatamente anterior al primer cruce detectado, aunque su cota lo marcara (el revisor, acta del 18-dic, §1). Con la regla del 17-dic, el ejemplo del revisor (0.9510 con h, 0.9504 con h/2) queda estable_h2 dentro de la ventana sin correr h/4, que muestra 0.94875 (muestras_revisor_borde).

Cambia:
- el riesgo de cruce entre muestras de h/2 incluye el tramo inmediatamente anterior a su primer cruce (rules.numeric_gates_2026_12_18)
- en h/4, la última resolución, el riesgo de ese tramo lleva a INDETERMINADO solo si un borde de la ventana cae en su rango de S; si no, se publica como riesgo residual
- etiqueta propia (cruce_anterior_en_h4) cuando h/4 adelanta el primer cruce más que la tolerancia; con la regla del 17-dic era clasificacion_ambigua, también INDETERMINADO
- sensibilidad sin letra «mismo lado, cerca del borde» por celda y resumen de los niveles también solo sobre las celdas resueltas (rules.sensitivity_without_letter_2026_12_18)
- los casos sintéticos del 18-dic, con desenlace conocido, entre los oráculos previos (pre_freeze_oracles.resolution_rule_2026_12_18), cuatro de ellos con el detector real

No cambia:
- la pregunta, la ventana S ∈ [0.95, 1.05], la rejilla de δ₀, los brazos a–d, sus mallas y la regla de letras
- las puertas del 16-dic y del 17-dic, vinculantes, con la tolerancia de 1e-3 en S
- los 13 casos del 17-dic dan el mismo desenlace con la regla del 18-dic
- el reloj por defecto y la comprobación con integradores adaptativos (el mismo fichero, con el mismo sha256)

La aprobación transmitida el 18-dic cita f068611b…; no se usa para congelar este borrador, que es otro (acta del 18-dic, «Qué se hace con estas decisiones»).

**Congelar y correr esperan la aprobación del autor citando el sha256 de este borrador.**

## Revisión final del 17-dic (decisión del autor)

Acta: `docs/decisiones_autor_2026-12-17.md` (sha256 `6e3b1c0026332d2f029f071e547365b6dec1f804cc3f3a8fbbd8840ed0ae0ad8`). Sustituye al borrador `0b1a79b278b5fdef5c6e7d34c90130f9dade9d2c24d21e27ce4ecc61edee09ac`; historia: `540f624a…` → `0b1a79b2…`.

Cambia:
- las dos puertas del 16-dic son vinculantes (decisión del autor) y se aplican a todas las configuraciones: h/2 en todas, también en las que no cruzan
- estabilidad de la clasificación respecto de la ventana por los dos extremos, con h/4 y separación del borde según el error estimado
- protección frente a cruces entre muestras (h/4 cuando h/2 tiene riesgo) y registro aparte de cada aparición o desaparición de un cruce
- validez propia de cada corrida refinada
- siete niveles de resultado publicados por separado y sin letra (rules.result_levels_2026_12_17)
- comprobación previa con integradores adaptativos independientes sobre el reloj por defecto y controles sintéticos (independent_integrator_check)

No cambia:
- la pregunta, la ventana S ∈ [0.95, 1.05], la rejilla de δ₀, los brazos a–d y sus mallas
- la regla de letras y el criterio de una única escala común
- angular_A = 1 fija y el criterio de T₀ frente al reloj por defecto (instrucción del 3-dic)
- la separación entre cruce, monotonía, persistencia y Florencia
- la agregación (la mejor de b y c) y la marca «pendiente de D-4» del brazo a

**congelar y correr esperan la aprobación del autor citando el sha256 de este borrador (acta del 17-dic, §1.7).**

## Integradores adaptativos independientes (antes de congelar, sin brazos)

`results/2026-12-02_crossing_routes/pre_freeze_integrator_check.json` (sha256 `63874ec932bda01f10740294006044f0fb3a763d6de9533327927baa7fc523d6`). Métodos: RK45, DOP853, Radau, BDF. Pasa todo: **sí**; acuerdo con el reloj por δ₀: {'0.003': True, '0.01': True, '0.0554': True}. Excursión sintética más estrecha que el muestreo: la ve el detector por muestras False; la encuentran los eventos True.

## Oráculos previos a congelar (sin correr ningún brazo)

Pasan todos: **sí**. ningún brazo corrido: J = 0 y κ̂ = 0 no están en las mallas y deben reproducir el reloj por defecto.

- sintéticos: control_d_S_cross = 1.0, control_d_expected = 1.0, transient_detectors_agree = True, transient_persistence_error = 1.02e-08, transient_returns = 1, florencia_coincide_all = True

| δ₀ | cruza | θ_max | detectores | identidad | reloj monótono | residual/T₀ | nulos idénticos | ΔS_fin con paso/2 |
|---|---|---|---|---|---|---|---|---|
| 0.003 | False | 0 | True | True | True | 0.000993962 | True | 5.6986e-06 |
| 0.01 | False | 0 | True | True | True | 0.000997566 | True | 0 |
| 0.0554 | False | 0 | True | True | True | 0.00099803 | True | 0 |

Regla de resolución del 17-dic sobre 13 casos sintéticos (los dos extremos de la ventana): coinciden todos **sí**.

| caso | desenlace esperado | obtenido |
|---|---|---|
| estable_dentro | estable_h2 | estable_h2 |
| borde_bajo_sin_h4 | falta_h4 | falta_h4 |
| borde_bajo_recuperada | recuperada_h4 | recuperada_h4 |
| borde_bajo_demasiado_cerca | demasiado_cerca_del_borde | demasiado_cerca_del_borde |
| borde_bajo_ambigua | clasificacion_ambigua | clasificacion_ambigua |
| borde_alto_recuperada | recuperada_h4 | recuperada_h4 |
| borde_alto_ambigua | clasificacion_ambigua | clasificacion_ambigua |
| desaparece | cruce_aparece_o_desaparece | cruce_aparece_o_desaparece |
| deriva | deriva_del_primer_cruce | deriva_del_primer_cruce |
| sin_cruce | sin_cruce_estable | sin_cruce_estable |
| riesgo_confirmado | sin_cruce_confirmado_h4 | sin_cruce_confirmado_h4 |
| riesgo_aparece | cruce_aparece_en_h4 | cruce_aparece_en_h4 |
| refinada_invalida | corrida_refinada_invalida | corrida_refinada_invalida |

Revisión del 18-dic, 10 casos sintéticos más (los «muestras_…» pasan por el detector y el control de riesgo reales): coinciden todos **sí**.

| caso | desenlace esperado | obtenido | primer cruce con h, h/2, h/4 |
|---|---|---|---|
| revisor_sin_h4 | falta_h4 | falta_h4 | marcas fijadas |
| revisor_h4_adelanta | cruce_anterior_en_h4 | cruce_anterior_en_h4 | marcas fijadas |
| residuo_h4_lejos_del_borde | estable_h4 | estable_h4 | marcas fijadas |
| residuo_h4_en_el_borde | cruce_previo_posible_en_el_borde | cruce_previo_posible_en_el_borde | marcas fijadas |
| riesgo_anterior_en_h4 | cercania_no_resuelta | cercania_no_resuelta | marcas fijadas |
| mismo_lado_cerca_del_borde | estable_h2 | estable_h2 | marcas fijadas |
| muestras_revisor_borde | cruce_anterior_en_h4 | cruce_anterior_en_h4 | 0.951, 0.9504, 0.94875 |
| muestras_revisor_centro | cruce_anterior_en_h4 | cruce_anterior_en_h4 | 1.001, 1.0004, 0.99875 |
| muestras_rampa_lisa | estable_h4 | estable_h4 | 1.0003, 1.0003, 1.0003 |
| muestras_rampa_junto_al_borde | cruce_previo_posible_en_el_borde | cruce_previo_posible_en_el_borde | 0.9502, 0.9502, 0.9502 |

Sensibilidad sin letra «mismo lado, cerca del borde»: residuo_h4_lejos_del_borde = False, mismo_lado_cerca_del_borde = True.

Reloj por defecto con h, h/2 y, si hace falta, h/4: δ₀ = 0.003: sin_cruce_estable (h/4 corrida: False, riesgo en h/2: False); δ₀ = 0.01: sin_cruce_estable (h/4 corrida: False, riesgo en h/2: False); δ₀ = 0.0554: sin_cruce_estable (h/4 corrida: False, riesgo en h/2: False).

## Lo que no puede decidir

- que un brazo sea el mecanismo del tratado: la letra dice si sitúa el cruce con una escala, no si es verdadero
- el signo de la parte orientada a lo largo de S (D-4): el brazo a lo cambia a mano
- la sede cuántica de la salida de S₀ (PR-3)
- nada observable: recorrido interno del reloj (E8)
