# Matriz compacta de claims del programa MCMC

<!-- GENERADO por scripts/make_claim_matrix.py desde docs/claims_registry.yaml y la tabla de puentes — NO editar a mano: tests/test_claim_matrix.py falla si este fichero difiere de la regeneración. -->

Supuestos, derivaciones completadas, calibraciones, falsadores y huecos, en una página. Cada celda se genera desde el registro canónico (`docs/claims_registry.yaml`) y la tabla de puentes del diccionario (`docs/diccionario_puentes.md`): lo que se muestra es el registro, no una narrativa. Los estatutos siguen la fe de erratas epistemológica FE-08-2026: «interno» es una comprobación interna superada (E8), nunca demostración física.

Fuente: `docs/claims_registry.yaml`, sha256 `567a1faffb92a9cac889513c40df267a78af3f616aba0a8257ebfcdbe06e6fce`; 98 filas.

## 1. Matriz por categoría

| Categoría | Filas | Claims |
|---|---|---|
| Derivaciones y comprobaciones internas superadas (E8: comprobación interna, no demostración física) | 57 | `axiomas`, `constantes-estatuto`, `plano-dual`, `potencial-basal`, `residuo-falso-vacio-c4`, `tension-primordial-serie-completa`, `monotonia-exclusion`, `florencia`, `rp-escalar`, `rp-camino-onsager-machlup`, `cruce-victoria-retorno`, `cascada-habilitacion-latente`, `beta-un-lazo-sextico`, `residuos`, `naturalidad-priors`, `suite-apendice-h`, `jax-crosscheck`, `fondo-cosmologico`, `cmb-fsigma8`, `canales-oscuros`, `mass-gap-reticulo`, `qudit-decoherencia`, `qudit-d5`, `dovekie-mocks-pipeline`, `perturbaciones-fsigma8-oos`, `mu-eta-atlas`, `dovekie-real-primera-aplicacion`, `bbn-g-empress`, `atlas-ppn`, `atlas-gauge-invariant`, `cronos-amplitud-unica`, `phi-ten-fondo-ley-cronos`, `diccionario-epsilon-c-saturante`, `gravotermico-1d-borde-ecv`, `criterio-cronos-jeans`, `test-criterio-cronos-jeans`, `test-criterio-cronos-jeans-ronda2`, `criterio-cronos-jeans-ronda3`, `criterio-cronos-jeans-ronda3b`, `halo-serie-resolucion-campo`, `nucleacion-salida-s0`, `nucleacion-gamma0`, `diagonal-j-requerido`, `vacio-2d-conversion-y-rotacion`, `cuarta-ecuacion-termino-angular`, `cuarta-ecuacion-collado`, `halo-capas-ronda2`, `cualificacion-laminas-e8q`, `cualificacion-capas-e8q`, `halo-capas-ronda3`, `lecturas-rondas3-3b`, `s-clock-simulador-consistencia`, `nivel-a-halo-aislado`, `regresiones-manual-y-mutantes`, `no-cruce-y-orientacion-dual`, `registro-de-hipotesis`, `rutas-de-cruce-t-conv-2` |
| Supuestos: resultados condicionales a hipótesis declaradas | 21 | `rp-no-estacionaria`, `kls-flujo`, `matriz-estabilidad`, `gea-newton-atlas`, `ciclo-victoria`, `circulo-delta0`, `fertilidad`, `cronos-v3`, `ciclo-pm`, `perfil-compuerta`, `jeans-dsph`, `5c-estructural`, `empalme-wkb`, `mu-eta-cronos`, `contenido-materia-lectura-operativa`, `mcv-equilibrio-c`, `radio-aceleracion-nula-ecv`, `gravotermico-fuerza-ecv-borde-libre`, `intercambio-masa-borde-ecv`, `brazo-dos-sentidos-todas-las-posibilidades`, `oort-kz-cota-cronos` |
| Calibraciones: números ajustados o anclados fuera, con estatuto declarado | 4 | `funcional-masas`, `higgs-auditoria`, `wkb-calibrado`, `mapa-s-z-convencion` |
| Preinscritos: protocolos congelados todavía sin desenlace | 1 | `sculptor-mcv-c` |
| Resultados negativos: experimentos ejecutados con desenlace nulo o contrario, publicados como tales | 7 | `beta-extra-cribado`, `beta-candidato3-sentido-flujo`, `fp-beta-desenlace-a`, `desi-dr2-6a`, `ajustes-produccion`, `ley-q-catalogo-r8`, `lambda-ciega-t-casc-1` |
| Huecos: huecos declarados, afirmaciones sin derivación y experimentos sin ejecutar (datos ausentes, fallo cerrado) | 8 | `decada-discriminante`, `5e-falsacion-cruzada`, `ngen-3`, `c-lieb-robinson-identificacion`, `diccionario-primordial-cosmologico`, `diccionario-unidad-S-post-florencia`, `sculptor-perfil-sigma-los`, `umbrales-retraccion-maestro` |

## 2. Puentes del diccionario primordial → cosmológico

Estatuto de cada puente leído de sus filas (`scripts/make_dictionary_bridges.py`). Huecos distintos entre los puentes ausentes: **1**.

| Estatuto | Puentes | Cuáles |
|---|---|---|
| derivado | 2 | f (fracción descargada) y T₀; Φ_ten (Florencia, fondo) |
| condicional | 3 | δ₀; Φ_ten (perturbaciones); ε_K = λ_K − 1 (Residuos) |
| calibrado | 6 | ξ; λ_K, α_a; A (amplitud de Cronos) y ρ*; Ω_id,0, ε_Λ, z_trans; α_n, S_n^post (escalones); κ_lat, η_lat |
| convencional | 2 | T(S) = dt_rel/dS; S_hoy |
| ausente | 2 | S_post (unidad de S tras Florencia); C(S) = d ln a/dS |

## 3. Falsadores

Lo que refutaría o acotaría cada claim, tal como lo declara el registro, agrupado por categoría.

### Derivaciones y comprobaciones internas superadas (E8: comprobación interna, no demostración física)

| Claim | Estatuto | Falsador | Artefacto |
|---|---|---|---|
| `axiomas` | interno | inconsistencia interna entre axiomas y cualquier bloque derivado | — |
| `constantes-estatuto` | interno | uso de una constante fuera de su estatuto declarado | — |
| `plano-dual` | interno | fallo de las identidades del plano en la suite | — |
| `potencial-basal` | interno | exponente medido incompatible con 3 | — |
| `residuo-falso-vacio-c4` | interno | un falso vacío del cuadrante físico fuera de φ_E = 0, o un cociente medido/C4 que se aparte de 1 en más de 3·δ₀ con las formas por defecto. Si la Prop. 3.4 quiso dar el mínimo sin restringir, su fórmula es correcta pero no describe un estado del dominio (suposición S5 de la revisión) | — |
| `tension-primordial-serie-completa` | interno | un κ₂ cerrado que no reduzca el error de la serie en la rejilla δ₀ ∈ {0.003, 0.01, 0.0554}, un error del orden 4 que no baje al menos como δ₀^{5/2} hacia δ₀ → 0⁺, o una T₀ del reloj S distinta de la del paisaje del rayo | results/2026-12-16_primordial_tension/tabla.md |
| `monotonia-exclusion` | interno | contraejemplo numérico de la monotonía | — |
| `florencia` | interno | firma distinta de −+++ en la cadena | — |
| `rp-escalar` | interno | violación de RP en el juguete | — |
| `rp-camino-onsager-machlup` | interno | un autovalor negativo de H_FP o del núcleo de transferencia con balance detallado, o una brecha que no siga la tasa de Kramers al bajar Θ. Fuera del alcance comprobado quedan dos dimensiones (el enunciado general es un teorema conocido de procesos reversibles y no se rehace aquí), el ruido multiplicativo o una rigidez no constante (suposición S4 de la revisión, que cambia la forma de U_FP) y los acoplos en movimiento (sin estacionariedad no hay un H_FP independiente de S) | — |
| `cruce-victoria-retorno` | interno | un flujo de acoplos derivado que lleve el estado ocupado a D = 0 sin subir su energía, o un potencial distinto en cada tramo dimensional (suposición S1 de la revisión), en cuyo caso el resultado pasa a decir que cada tramo necesita su propia tensión. Dónde vive el Cruce de Victoria (reinicio del ciclo, gatillo con fuente declarada, un Basal por tramo o cascada latente) es la decisión 1 del autor | — |
| `cascada-habilitacion-latente` | interno | con una representación que no agote la semilla, menos de tres colapsos completos, un orden distinto de V1D, V2D, V3D, un cociente de gatillos fuera de [7, 14] con λ = 10, una subida de V mayor que el redondeo, o una cascada sin semilla o sin compuerta. Ninguna letra puede decidir λ, que entra a mano (la coincidencia con la Ley de la Década es una hipótesis pendiente de derivación, decisión 7), ni que un parámetro de orden q_k sea una dimensión espacial (decisión 5). La compuerta es un acople postulado con dos números elegidos | results/2026-11-13_enabling_cascade + results/2026-11-13_enabling_cascade_round2 |
| `beta-un-lazo-sextico` | interno | un error en el teorema de signo (un m̃² con F < 0 para R > R_c) o en las β frente al lado derecho exacto lo refutaría; la conclusión no cubre formas iniciales con R₀ < 25/12, truncamientos más altos, el sector de la inclinación η·χ ni esquemas con anomalía distinta de la LPA | results/2026-10-18_beta_one_loop_sextic |
| `residuos` | interno | residuo fuera de la banda declarada; exclusión del −1.8 % por BBN al 95 % | results/2026-09-14_bbn_g |
| `naturalidad-priors` | interno | cota violada bajo priors alternativos declarados | results/2026-08-04_landscape_priors |
| `suite-apendice-h` | interno | cualquier comprobación del Ap. H en rojo | — |
| `jax-crosscheck` | interno | puertas de equivalencia violadas al re-ejecutar | results/2026-08-19_jax_crosscheck |
| `fondo-cosmologico` | interno | H(0) ≠ H0 o pérdida del límite ΛCDM exacto | — |
| `cmb-fsigma8` | interno | incompatibilidad de la geometría comprimida con el fondo ajustado | — |
| `canales-oscuros` | interno | — | — |
| `mass-gap-reticulo` | interno | piso espectral que desaparezca al refinar el retículo | — |
| `qudit-decoherencia` | interno | — | — |
| `qudit-d5` | interno | — | — |
| `dovekie-mocks-pipeline` | interno | cualquier puerta fuera de su cota congelada habría mantenido vedado el HD real; el ajuste real es trabajo posterior | results/2026-09-12_dovekie_mocks |
| `perturbaciones-fsigma8-oos` | interno | una desviación de R(z) mayor que la envolvente del prior habría sido error de implementación o física nueva, a discriminar por el procedimiento enumerado | results/2026-09-12_perturbations_fsigma8 |
| `mu-eta-atlas` | interno | una firma sub-horizonte escala-independiente en (µ, η) medida respecto de la G local refutaría la cancelación; cotas PPN de marco preferido INGERIDAS (fila atlas-ppn): α_a ≤ 8e-7; una medida de η_N − 1 ≠ 0 a gran escala (estrés anisótropo) refutaría el cierre gauge-invariante (fila atlas-gauge-invariant); la cola +4.6·(aH/k)² de E4 era de gauge y ya no es falsador | results/2026-09-13_mu_eta_atlas + results/2026-09-13_mu_eta_atlas_tail + results/2026-09-15_mu_eta_atlas_ppn + results/2026-09-15_mu_eta_atlas_gauge |
| `dovekie-real-primera-aplicacion` | interno | la regla preinscrita enumeraba tensión (C: \|ΔΩ_m\| ≥ 3σ oficial o χ²_ν > 1.30) y preferencia (B: ΔBIC ≤ −2 con 0 ∉ CI95(ε)); ninguna se dio. Recalibrar la puerta σ(ε) es materia de una preinscripción futura y distinta, nunca de esta corrida | results/2026-09-13_dovekie_real |
| `bbn-g-empress` | interno | C: −1.8 % ∉ CI95(δ_G) por BBN (exclusión; prohibido reparametrizar ε_K o invocar α_a a posteriori); B: 0 ∉ CI95 (identificación: sospecha de error primero). Ninguno se dio. Recalibrar priors o errores teóricos es materia de una preinscripción futura, nunca de esta corrida | results/2026-09-14_bbn_g |
| `atlas-ppn` | interno | C: alguna identidad del mapeo falla (no se dio); una cota PPN nueva que empujara α_a por debajo del acoplamiento fuerte declarado. La cola +4.6·(aH/k)² ya no es falsador (era de gauge, E5) | results/2026-09-15_mu_eta_atlas_ppn |
| `atlas-gauge-invariant` | interno | C preinscrito (coef η_N ≠ 0 en algún punto) no se dio; una medida de η_N ≠ 1 a gran escala respecto de la G local refutaría el teorema; una derivación que muestre estrés anisótropo lineal en la clase khronométrica con β = 0 lo refutaría desde la teoría. La forma cerrada de µ_Δ en α_a ≪ λ_K − 1 queda abierta (no se retoca la de E5) | results/2026-09-15_mu_eta_atlas_gauge |
| `cronos-amplitud-unica` | interno | una derivación del tratado que fijara ρ_c de forma independiente y compatible con 200·ρ̄_m dentro de halos refutaría la exclusión; una A_Sculptor revisada por 5E con datos oficiales desplazaría la amplitud única. FALSADOR OORT–K_z (añadido el 21-sep, fila criterio-cronos-jeans): la misma A_Sculptor en la vecindad solar predice un límite de Oort efectivo de Cronos ≈ 0.75 M☉/pc³ (medido 0.10 ± 0.01) y g_C/K_z ≈ 2–7 entre 50 y 300 pc; la cota g_C ≤ 0.1·K_z en 300 pc exige A ≤ 0.048·A_Sculptor — A_req(Sculptor)/A_max(K_z) ≳ 20, incompatibilidad interna de la ley local a amplitud única, pendiente de la preinscripción observacional «Oort–K_z» (frente 5 refundado) | results/2026-09-17_cronos_amplitude_validity |
| `phi-ten-fondo-ley-cronos` | interno | un fondo con r ≠ r̄ en algún punto (inhomogéneo) o una definición de r̄ que no sea la media de r sobre la misma hipersuperficie daría N ≠ 1; dentro del fondo FRW homogéneo no hay falsador observacional porque es una identidad de la definición | — |
| `diccionario-epsilon-c-saturante` | interno | con SPARC ingerido, una desviación g_obs − g_bar continua en g_bar (sin escalón localizado) falsa la forma para todo (ε_max, ρ*) de la región permitida; el perfil σ_los(R) de Sculptor decide si la inestabilidad q_S > 1 es real, si σ_los no es la σ del medio, o si A_S no es la fuerza de Sculptor | results/2026-09-22_dictionary_eps_c |
| `gravotermico-1d-borde-ecv` | interno | sin letra. Como instrumento lo invalidaría cualquiera de tres resultados, y no se da ninguno. Uno, un C·σ̂·t_c fuera de [120, 180] en el régimen LMFP. Otro, una pendiente autosemejante fuera de [−2.3, −2.1]. El tercero, un borde por defecto cuya duplicación moviera t_c más de 10⁻³. No pone a prueba la MCV (c): eso lo hacen las preinscripciones con datos (fila sculptor-mcv-c y el banco de SPARC) | results/2026-10-24_gravothermal |
| `criterio-cronos-jeans` | interno | un N-cuerpos con la ley local que mostrara convergencia del ritmo con q > 1 refutaría el criterio; una v_LR o una escala de no localidad derivadas que cortaran k > 1/L lo acotarían; las preinscripciones Oort–K_z (desenlace C si g_C/K_z > 1 donde el modelo pone ×2–7) y perfil de Sculptor (C si el χ² excluye el pico central a > 3σ) deciden la amplitud única contra datos | results/2026-09-21_cronos_jeans |
| `test-criterio-cronos-jeans` | interno | en una ronda resuelta, γ/k fuera de la tolerancia de la predicción cinética (desenlace B) o crecimiento con q < 1 (C) refutarían la derivación del criterio; esta ronda no decide | results/2026-09-21_cj_criterion_test |
| `test-criterio-cronos-jeans-ronda2` | interno | bajo una preinscripción que resuelva la celda (q = 2, n = 4), una tasa fuera del 25 % de γ_cin(q, k)·W(k) o una dispersión entre modos > 25 % falsaría la predicción cinética del criterio; crecimiento con q = 0.8 falsaría el umbral | results/2026-09-22_cj_criterion_round2 |
| `criterio-cronos-jeans-ronda3` | interno | un instrumento independiente (Vlasov euleriano con banda declarada, o láminas con otro filtro cualificado) que, bajo su propia preinscripción, midiera tasas fuera del 25 % de γ_cin(q, k)·W(k) o crecimiento con q = 0.8 falsaría la reproducción; el criterio mismo solo lo deciden los datos (filas oort-kz y sculptor-perfil) | results/2026-09-28_cj_criterion_round3 |
| `criterio-cronos-jeans-ronda3b` | interno | bajo una preinscripción con la banda inestable por debajo de k_c cualificada, una tasa en q = 1.5 fuera del 25 % de γ_cin(q, k)·W(k) o una dispersión entre modos > 25 % contradiría la ronda 3; el criterio mismo solo lo deciden los datos (filas oort-kz y sculptor-perfil) | results/2026-10-18_cj_criterion_round3b_q1p5 |
| `halo-serie-resolucion-campo` | interno | en una ronda con las puertas superadas y el interior resuelto: la convergencia de la serie a A_Sculptor refutaría la lectura ultravioleta del criterio (letra B); la no convergencia también a 0.05·A_Sculptor señalaría el instrumento (C) | results/2026-09-21_halo_resolution |
| `nucleacion-salida-s0` | interno | una derivación del tratado que fije d, el prefactor o D_ent convertiría Γ₀(δ₀) en predicción del ciclo (Teo. 10.6, frente 4); hasta entonces lo refutable son las leyes de escala medidas y el hecho de que, con pared gruesa, la descarga cae dentro de la nucleación — un Basal con barrera ≫ T₀ (otras formas O(1)) devolvería la descarga al Flujo del Camino | results/2026-09-21_nucleation |
| `nucleacion-gamma0` | interno | condicional a n_dim: con n = 1 la ley lineal se rompería si el prefactor no fuera la frecuencia de intento o si B₁ no escalara como δ₀²; con n = 4 si B no divergiera como δ₀⁻¹; la deformación cambiaría el veredicto C si un término no radial del Basal (fuera de −η·χ) favoreciera caminos curvos | results/2026-09-21_nucleation_gamma0 |
| `diagonal-j-requerido` | interno | una derivación de J desde la ontología (frente 2) que no reproduzca \|J\|_min ≈ 1.36–1.45 (con C = V, G = 1, formas por defecto) o que exija otro generador C; un término del programa que mueva el vacío 2D fuera del polo de masa cambiaría la letra F y el S_max | results/2026-09-21_j_circulation |
| `vacio-2d-conversion-y-rotacion` | interno | una preinscripción nueva con d_sigma y max_steps que superen las puertas en toda la rejilla y sitúen el cruce en S = 1 ± 0.05 con alguno de los dos términos (letra A); o una derivación de κ̂ o f_× desde la ontología (frente 2) que fije su valor sin calibración | results/2026-09-22_vacuum_2d |
| `cuarta-ecuacion-termino-angular` | interno | sin letra. Lo que haría cruzar la diagonal es que la inclinación cambie de signo (brazo (i) del 22-sep, fila vacio-2d-conversion-y-rotacion) o un término que no se anule en ella; una derivación de A desde la ontología fijaría su valor | results/2026-10-23_angular_term |
| `cuarta-ecuacion-collado` | interno | sin letra. Lo refutaría un punto crítico interior fuera de los anillos κ₊ y κ₋, o un collado más bajo sobre el rayo del polo con A > A_c. Si el rayo θ = 0 forma parte de la ontología como condición impuesta (suposición S3 de la revisión), las cifras del 23-oct valen tal cual y esta fila solo dice que esa condición no sale de la dinámica. Qué mitad de la Prop. 3.5 se conserva (salida por el polo, llegada a la diagonal o un segundo colapso angular) es la decisión 2 del autor | results/2026-11-12_angular_saddle |
| `halo-capas-ronda2` | interno | una ronda 3 preinscrita con rango M(<r) actualizado en los subpasos (o suelo de dt menor y presupuesto de pared mayor) que supere las puertas en las seis celdas de Cronos y clasifique con letra; o una forma de ε_c(ρ) del diccionario (saturante) bajo la que la cúspide no salga del régimen débil | results/2026-09-22_halo_shells |
| `cualificacion-laminas-e8q` | interno | una ronda 3 cuya celda excluida a priori resolviera la fase lineal, o cuya celda no excluida fallara por la banda UV, refutaría el criterio de exclusión como predictor del instrumento (E8-Q, no física) | results/2026-09-28_qualification_sheets |
| `cualificacion-capas-e8q` | interno | una ronda 3 cuyos brazos de Cronos cumplieran la puerta newtoniana (6.8e-6) refutaría el suelo medido; una serie que midiera t_weak distinto de 0.15 Myr con dt_max = 0.15 en ε_soft ≤ 0.05 refutaría la cuantización declarada (E8-Q, no física) | results/2026-09-28_qualification_shells |
| `halo-capas-ronda3` | interno | con condiciones iniciales en equilibrio Newton + Cronos, una contracción de M(<r_u) del brazo saturante sub-umbral frente al newtoniano de la misma celda retiraría la candidatura de la forma saturante; t_weak independiente de ε_soft a A_Sculptor (\|p\| ≤ 0.10) bajo una preinscripción con puertas alcanzables retiraría la lectura de la adenda del autor. Reescrito el 18-oct: el falsador anterior («el brazo saturante sub-umbral saliendo del régimen débil») describía un suceso imposible, porque ε_max = 5.41e-9 < 1e-3 | results/2026-09-28_halo_round3 |
| `lecturas-rondas3-3b` | interno | una ronda 3c con el k_c de cada celda fijado por la regla de banda en la que una celda no excluida cerrara su ventana con la banda bajo k_c por encima de A_nl refutaría la regla como predictor del instrumento (E8-Q); un punto saturante viable con q_eq > 1 en r ≥ 3·ε_soft refutaría L2 | results/2026-10-18_lecturas_rondas3_3b |
| `s-clock-simulador-consistencia` | interno | el simulador se vuelve EMERGENTE (y contrastable como tal) solo cuando el frente 2 entregue τ(S) y el diccionario primordial → cosmológico exista; hasta entonces lo refutable son sus identidades internas (S ≡ f, T₀, álgebras, firma) y el hallazgo δ₀_max(m̄, b̄, ē, C₀), que una derivación de las formas O(1) podría desplazar | results/2026-09-21_s_clock |
| `nivel-a-halo-aislado` | interno | una ronda con preinscripción NUEVA (criterio de c′ compatible con la regla de parada; campo sin retardo o τ_avg ≤ t_dyn interior; serie de convergencia k_inner 64/128/256 como puerta; zoom del interior) que dé A, B o C decide lo que esta ronda retiene. Si el interior contraído resultara convergido, el modelo operativo (ΛCDM + Cronos a A_Sculptor) predeciría enanas más concentradas que ΛCDM en ≲ 1 kpc; si resultara un vaciado convergido, predeciría lo contrario: hoy ninguna de las dos es afirmable | results/2026-09-17_cronos_halo_nivelA |
| `regresiones-manual-y-mutantes` | interno | comprobación interna. La invalidaría un control que pasara con alguno de sus mutantes, o una implementación de la métrica que con tensión nula diera una métrica nula | — |
| `no-cruce-y-orientacion-dual` | interno | teoremas, sin letra. Un potencial con parte impar ≥ 0 del lado de Ep cuyo mínimo global cayera en θ > 45°, o un generador con H₊ par y X impar con ⟨X⟩_Θ < 0, retirarían el lema o el teorema | — |
| `registro-de-hipotesis` | interno | infraestructura, sin letra. Un texto del autor que no aparezca literalmente en su fuente, un estado fuera del vocabulario, una afirmación inexistente o una letra que toque la ontología o una dimensión no declarada hacen fallar los tests | — |
| `rutas-de-cruce-t-conv-2` | interno | la propia prueba, tras congelar. A en b o c daría a H-CONV-1 un mecanismo y fijaría κ; C o B en ambos deja la Prop. 3.5 para la D-3 («se acerca con residuo» o definición). Corrida el 19-dic, el INDETERMINADO no da ni lo uno ni lo otro. Una ronda que resolviera los acoplos fuertes sería posterior a estos resultados, y por tanto no ciega | results/2026-12-02_crossing_routes/preregistration.json + results/2026-12-02_crossing_routes/analysis.json + results/2026-12-02_crossing_routes/descriptive_2026_12_19.json |

### Supuestos: resultados condicionales a hipótesis declaradas

| Claim | Estatuto | Falsador | Artefacto |
|---|---|---|---|
| `rp-no-estacionaria` | condicional | contraejemplo de suficiencia; Wilson (frente 1) decidiría necesidad | results/2026-08-02_rp_nonstationary |
| `kls-flujo` | condicional | exponente distinto de −1/2 al refinar la integración | results/2026-08-02_kls_flow |
| `matriz-estabilidad` | condicional | espectro incompatible al sustituir el ansatz por derivación | results/2026-08-05_victoria_exponent |
| `gea-newton-atlas` | condicional | ruptura del sello exacto en la suite | — |
| `ciclo-victoria` | condicional | signo de ν contrario al requerido | — |
| `circulo-delta0` | condicional | W_max incompatible con el círculo (W_max ≠ T₀_full(δ_H_full) = 1.869e-4 con las formas fiduciales) | results/2026-08-02_delta0_circle + results/2026-09-21_s_clock |
| `fertilidad` | condicional | γ_max fuera del rango declarado al refinar | results/2026-08-01_fertility |
| `cronos-v3` | condicional | incapacidad de reproducir la compuerta declarada | — |
| `ciclo-pm` | condicional | — | — |
| `perfil-compuerta` | condicional | núcleo de producción incompatible con la compuerta | results/2026-08-02_profile_shape |
| `jeans-dsph` | condicional | σ_los binada incompatible con la predicción del montaje — en concreto, con la forma congelada (pico central ≈ 2× lo observado, exterior ÷3–4; brazo de sensibilidad β ∈ [−0.5, 0.3]); desenlace C si el χ² de la forma excluye el pico a > 3σ (preinscripción «perfil de Sculptor», frente 5 refundado) | results/2026-08-10_jeans_dsph |
| `5c-estructural` | condicional | forma medida incompatible con shape_x5 ≈ 5 | results/2026-08-14_sparc_structural |
| `empalme-wkb` | condicional | δ_H incompatible al refinar el empalme | results/2026-08-01_empalme_wkb |
| `mu-eta-cronos` | condicional | firma cerrada sin parámetros adicionales — µ − 1 = 2(Σ − 1), η < 1, cola k² — pero con amplitud ~1e-12 a la A única del modelo: ningún contraste RSD+lensing previsto la alcanza; una medida de µ − 1 ≠ 0 escala-dependiente a gran escala NO podría atribuirse al canal Cronos con A_Sculptor. Atlas queda falsable vía el mismo ε_K que BBN | results/2026-09-13_mu_eta_cronos + results/2026-09-17_cronos_amplitude_validity |
| `contenido-materia-lectura-operativa` | condicional | un ajuste del fondo o de halos que exigiera Ω_cdm → 0 con Cronos a A_Sculptor refutaría la lectura operativa a favor de la fuerte; hoy no hay tal ajuste. El Nivel A (halo CDM + Cronos a A_Sculptor) puede refutar la operativa si el interior colapsa de forma incompatible con las enanas observadas — ejecutado el 17/18-sep con desenlace INDETERMINADO (fila nivel-a-halo-aislado), sin veredicto sobre la operativa. Derivación del 21-sep (fila criterio-cronos-jeans): con la ley local ε_c = A·ρ^(3/2) y A_Sculptor, el halo NFW de 1e11 M☉ es INESTABLE dentro de r_CJ = 0.71 kpc (q = (3/2)c²ε_c/σ² > 1, tasa ∝ k): la lectura operativa conserva la CDM para las curvas pero desestabiliza los centros y rompe K_z en la vecindad solar | — |
| `mcv-equilibrio-c` | condicional | la preinscripción de Sculptor con la MCV (c), cuya letra C es que el perfil no quepa con ningún σ_x/m ≤ 50 cm²/g, y el brazo MCV (c) del banco de mecanismos de SPARC, con σ_x/m calibrado en media muestra y probado en la otra; un σ_x/m global que no sirviera a la vez para enanas y espirales refutaría su carácter global | — |
| `radio-aceleracion-nula-ecv` | condicional | las identidades son exactas dada la gravedad del bloque; cambiarían con otra ecuación de Poisson para la ECV. Dónde está el borde lo fija la decisión 1 del autor (R₀ con M200, R₀ autoconsistente o la pared fija de control) | — |
| `gravotermico-fuerza-ecv-borde-libre` | condicional | sin letra. Como instrumento lo invalidaría cualquiera de tres resultados, y no se da ninguno: que con q_E = 0 no reprodujera #61, que la fuerza neta en la pared no fuera nula, o que la comprobación de resolución fallara con el espaciado de referencia. No pone a prueba la MCV (c); el borde en R₀ depende de las decisiones 1 y 2 del autor | results/2026-10-24_gravothermal_ecv |
| `intercambio-masa-borde-ecv` | condicional | sin letra. Como instrumento lo invalidaría cualquiera de tres resultados, y no se da ninguno: que la masa o la energía del intercambio no cerraran, que el flujo no se anulara en el equilibrio del contacto, o que los cambios de t_c dependieran de la resolución. La ley se elige por la ontología; aquí se prueban todas las del borde (decisión del autor del 24-oct), y la letra es de la preinscripción del ajuste del fondo | results/2026-10-24_gravothermal_exchange |
| `brazo-dos-sentidos-todas-las-posibilidades` | condicional | sin letra. Ninguna cifra elige la ley: la letra es de la preinscripción del ajuste del fondo, con las letras del 21-oct sobre Δ y todos los brazos congelados antes de los datos. Como instrumento lo invalidaría no reproducir la tabla del documento con su propio modelo, o que la suma sobre la función de masa no recuperara f_h | results/2026-10-24_halo_exchange |
| `oort-kz-cota-cronos` | condicional | condicional a la losa declarada (banda ×4) y a la forma ε_c = A·ρ^{3/2} (diccionario); los valores ya verificados no movieron ninguna letra; la exclusión de A_Sculptor (z ≈ 51) sobrevive a cualquier altura de la losa en la banda (z ≥ 11.9 con h×2) | results/2026-09-21_oort_kz |

### Calibraciones: números ajustados o anclados fuera, con estatuto declarado

| Claim | Estatuto | Falsador | Artefacto |
|---|---|---|---|
| `funcional-masas` | calibrado | incapacidad de acomodar una masa medida dentro del esquema calibrado | — |
| `higgs-auditoria` | calibrado | — | — |
| `wkb-calibrado` | calibrado | — | — |
| `mapa-s-z-convencion` | calibrado | una C(S) derivada que desplace los umbrales post-Florencia fuera de los escalones calibrados obligaría a recalibrar los canales | — |

### Preinscritos: protocolos congelados todavía sin desenlace

| Claim | Estatuto | Falsador | Artefacto |
|---|---|---|---|
| `sculptor-mcv-c` | preinscrito | C: el perfil binado no cabe con ningún σ_x/m ≤ 50 cm²/g, ninguna rama ni envoltura de la caja; una B señalaría que solo cabe forzando el modelo. Ninguna letra calibra σ_x/m global: eso se prueba fuera de la muestra en SPARC | results/2026-10-23_mcv_sculptor |

### Resultados negativos: experimentos ejecutados con desenlace nulo o contrario, publicados como tales

| Claim | Estatuto | Falsador | Artefacto |
|---|---|---|---|
| `beta-extra-cribado` | resultado-negativo | un candidato, o un cierre de proyección derivado del tratado (no declarado), que pase (i)–(ii) en la ventana plausible; entonces la fila decada-discriminante se revisa. El cribado no excluye el término κΣ̇ê_E como término del Camino (vacío 2D): excluye que su contribución a las β, bajo estos cierres, produzca la Década | results/2026-09-28_beta_screening |
| `beta-candidato3-sentido-flujo` | resultado-negativo | unas β, un sentido del flujo o un escalón del potencial derivados del tratado que den tres cruces con los dos cocientes en [7, 14]; la C no decide el sentido del flujo (decisión 1 del autor) ni λ, y vale para el séxtico truncado (hacia el UV la ecuación de Polchinski completa es una difusión hacia atrás) | results/2026-10-23_beta_candidate3 |
| `fp-beta-desenlace-a` | resultado-negativo | la preinscripción enumeraba desenlaces; A se decidió con el espectro del punto preinscrito | results/2026-08-19_front2_fp_beta |
| `desi-dr2-6a` | resultado-negativo | la señal exigiría ΔAIC/ΔBIC pro-MCMC con ε identificada; se observó lo contrario | results/2026-08-18_desi_dr2_background |
| `ajustes-produccion` | resultado-negativo | la ventaja del corpus (A.6) exigía ΔBIC pro-MCMC; se midió lo contrario | results/2026-08-10_production_fit_v2 |
| `ley-q-catalogo-r8` | resultado-negativo | tras la corrida con los datos, con la preinscripción ya congelada, la letra C del contacto con ξ en [0, 1] (sin mejora significativa frente a Q = 0 o con una condición física incumplida). La corrida del 6-dic dio esa C por la primera razón (p = 0.0537). Como instrumento lo invalidaría no reproducir la Δ de PR-65, que la cuadratura y el integrador independiente discrepen, o que el bootstrap no dé la mezcla de frontera en la ley anidada de juguete | results/2026-11-14_ecv_mcv_conversion/analysis.json + results/2026-11-14_ecv_mcv_conversion/preregistration.json |
| `lambda-ciega-t-casc-1` | resultado-negativo | la propia prueba, tras congelar. Una A en alguna ley sería la primera derivación candidata de λ dentro del modelo efectivo de R6; con C en todas, la Década queda como postulado del Axioma 5 y la decisión 7 como hipótesis sin derivar | results/2026-12-02_blind_lambda/preregistration.json + results/2026-12-02_blind_lambda/analysis.json + docs/t_casc_1_resultados_2026-12-19.md |

### Huecos: huecos declarados, afirmaciones sin derivación y experimentos sin ejecutar (datos ausentes, fallo cerrado)

| Claim | Estatuto | Falsador | Artefacto |
|---|---|---|---|
| `decada-discriminante` | claim-no-derivado | una derivación de τ(S) que produjera λ ≠ 10 refutaría la selección | results/2026-09-21_s_clock |
| `5e-falsacion-cruzada` | experimento-no-ejecutado | mediana(Δχ²) > 0 con CI95 excluyendo 0 y frac_improved < 1/3 (camino A preinscrito) | results/2026-08-16_front5e_sparc |
| `ngen-3` | hueco-declarado | construcción explícita con Ngen ≠ 3 en la misma álgebra | — |
| `c-lieb-robinson-identificacion` | claim-no-derivado | una v_LR calculada sobre la cadena discretizada distinta de la c_eff del flujo (5.3) refutaría la identificación | — |
| `diccionario-primordial-cosmologico` | hueco-declarado | — (no hay afirmación contrastable hasta que exista la fórmula) | results/2026-09-21_s_clock |
| `diccionario-unidad-S-post-florencia` | hueco-declarado | — (no hay afirmación contrastable hasta que Σ̇_post y T_sellada se deriven) | results/2026-09-21_s_clock |
| `sculptor-perfil-sigma-los` | experimento-no-ejecutado | C si los dos bins internos del perfil binado excluyen el pico central predicho a > 3σ para todo β del brazo (la expectativa declarada, E13: el perfil observado es plano) | results/2026-09-21_sculptor_profile |
| `umbrales-retraccion-maestro` | hueco-declarado | — (hueco de coherencia del texto, no afirmación contrastable; lo cierra una decisión del autor sobre (708) frente al Cuadro 19 y sobre los VEV) | — |
