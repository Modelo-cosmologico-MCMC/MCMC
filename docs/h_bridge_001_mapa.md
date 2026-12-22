# H-BRIDGE-001 — mapa de eslabones

Vista generada de `docs/h_bridge_001_mapa.yaml` por `scripts/check_h_bridge_001.py`; no se edita a mano. Un test
exige que coincida con la regenerada y que el mapa sea válido frente a los registros. Los estados son de este
expediente y no cambian ninguno del registro de hipótesis.

Commit de referencia: `1a3d1dee09c27371c93f5b17dd08ebf5165739d8`.

| eslabón | de → a | estado | hipótesis | pruebas | decisiones pendientes | PR abiertas |
|---|---|---|---|---|---|---|
| E1 | unidad dual imperfecta (Mp/Ep con δ₀) → Tensión Primordial T₀ | derivado-bajo-hipotesis | H-ORIG-0, H-ORIG-INT-002, H-ORIG-C4-001 | — | D-6 | — |
| E2 | Tensión Primordial T₀ → salida de S₀ orientada hacia Mp | derivado-bajo-hipotesis | H-ORIG-1, H-ORIG-2 | T-ORIG-1 | D-1, opcion-C, D-4 | — |
| E3 | salida de S₀ orientada hacia Mp → descarga irreversible | condicional | H-ORIG-1, H-ORIG-T3-001 | T-ORIG-3a-control-nulo | D-6 | — |
| E4 | descarga irreversible → soporte 0D (V0D) | incompleto | H-ORIG-1, H-ORIG-3, H-ORIG-T3-001 | T-ORIG-3, T-ORIG-3a | D-2 | — |
| E5 | soporte 0D (V0D) → cascada de habilitaciones V1D–V3D | condicional | H-CASC-1 | R6-ronda-1, R6-ronda-2, T-CASC-1 | D-5 | #104 (T-CASC-1 corrida: C) |
| E6 | cascada de habilitaciones V1D–V3D → libertades dimensionales (dimensión operativa) | incompleto | H-DIM-1 | T-DIM-1 | D-2 | — |
| E7 | libertades dimensionales (dimensión operativa) → cruce de la diagonal (conversión Mp → Ep) | incompleto | H-CONV-1 | T-CONV-1, T-CONV-2 | D-3, D-4 | #102 (T-CONV-2, congelada y corrida) |
| E8 | cruce de la diagonal (conversión Mp → Ep) → Florencia (S₁,₀₀₁ y signatura lorentziana) | condicional | H-FLOR-1 | T-CONV-2 | D-3 | #97 (revisión del empalme de E8-B, 19-dic: la acción finita no fija la continuidad) |
| E9 | Florencia (S₁,₀₀₁ y signatura lorentziana) → tiempo físico y Ley de Cronos | condicional | H-FLOR-1, H-CRON-1 | — | — | — |
| E10 | tiempo físico y Ley de Cronos → cosmología y estructura observables | contrastado | H-DARK-1, H-DARK-2, H-CRON-1 | T-DARK-1, dia-de-bytes | — | — |
| E11 | cosmología y estructura observables → unidad dual imperfecta (Mp/Ep con δ₀) | condicional | H-VIC-1 | — | opcion-C | — |

**Por estado:** derivado-bajo-hipotesis: E1, E2; condicional: E3, E5, E8, E9, E11; incompleto: E4, E6, E7; contrastado: E10.

## Subexpedientes del autor y eslabones

Nombres literales del acta del 17-dic (§2); la correspondencia es de este expediente. Prioridad del autor: E4, E6, E7.

| subexpediente | investigación | eslabón | paso | estado |
|---|---|---|---|---|
| H-BRIDGE-001A | Unidad dual y necesidad de imperfección | E1 | unidad dual imperfecta (Mp/Ep con δ₀) → Tensión Primordial T₀ | derivado-bajo-hipotesis |
| H-BRIDGE-001B | Inestabilidad y salida de S₀ | E2 | Tensión Primordial T₀ → salida de S₀ orientada hacia Mp | derivado-bajo-hipotesis |
| H-BRIDGE-001C | Irreversibilidad y memoria intrínseca | E3 | salida de S₀ orientada hacia Mp → descarga irreversible | condicional |
| H-BRIDGE-001D | Constitución del soporte 0D | E4 | descarga irreversible → soporte 0D (V0D) | incompleto |
| H-BRIDGE-001F | Cascada y origen de λ | E5 | soporte 0D (V0D) → cascada de habilitaciones V1D–V3D | condicional |
| H-BRIDGE-001E | Emergencia de libertades dimensionales | E6 | cascada de habilitaciones V1D–V3D → libertades dimensionales (dimensión operativa) | incompleto |
| H-BRIDGE-001G | Conversión Mp → Ep | E7 | libertades dimensionales (dimensión operativa) → cruce de la diagonal (conversión Mp → Ep) | incompleto |
| H-BRIDGE-001H | Florencia y cambio de signatura | E8 | cruce de la diagonal (conversión Mp → Ep) → Florencia (S₁,₀₀₁ y signatura lorentziana) | condicional |
| H-BRIDGE-001I | Emergencia del tiempo y Cronos | E9 | Florencia (S₁,₀₀₁ y signatura lorentziana) → tiempo físico y Ley de Cronos | condicional |
| — (fuera) | la cosmología observable queda fuera de los subexpedientes del puente: la cubren la línea observacional (SPARC y Sculptor), la derivación ECV–MCV de la opción C (acta del 17-dic, §3) y su equilibrio (acta del 18-dic, §6) | E10 | tiempo físico y Ley de Cronos → cosmología y estructura observables | contrastado |
| H-BRIDGE-001J | Conexión con Victoria | E11 | cosmología y estructura observables → unidad dual imperfecta (Mp/Ep con δ₀) | condicional |

**Decisiones pendientes del autor y eslabones que condicionan:** D-1 → E2; D-2 → E4, E6; D-3 → E7, E8; D-4 → E2, E7; D-5 → E5; D-6 → E1, E3; opcion-C → E2, E11.

## E1 · unidad dual imperfecta (Mp/Ep con δ₀) → Tensión Primordial T₀

**Pregunta.** ¿Fija la imperfección δ₀ la tensión de la unidad dual sin escala externa?

- **Establecido.** T₀ = c̄δ₀³ como ley asintótica (Def. 3.3, Prop. 3.4) y la T₀ del paisaje completo en el reloj S; la serie completa de T₀ en √δ₀, con κ₁…κ₄ cerrados (PR-B, #83, fusionada en main el 18-dic); el factor 2 del residuo y κ₁ = 1.361 son erratas ya registradas para la v36.
- **Falta.** El origen de δ₀ (H-ORIG-0 no tiene contenido físico propio) y el dominio de validez de la ley cúbica frente a la completa.
- **Paso siguiente.** Propagar la serie completa de PR-B a los eslabones que usan T₀ (reloj, cascada, T-CONV-2, Victoria).
- **Refutación.** Una T₀ completa que el reloj mida distinta de la serie de PR-B, o una dependencia de T₀ con una escala que no salga del Basal.
- **Filas de claims.** —.
- **Evidencia.** `core/basal.py`, `core/s_clock.py`, `results/2026-09-21_s_clock`, `docs/erratas_v36_lista_2026-11-12.md`, `core/primordial_tension.py`, `results/2026-12-16_primordial_tension`.

## E2 · Tensión Primordial T₀ → salida de S₀ orientada hacia Mp

**Pregunta.** ¿Abandona la unidad el estado sin forma S₀, y lo hace hacia el polo Mp?

- **Establecido.** C1a (el estado sin forma no puede permanecer) demostrado bajo hipótesis; la orientación hacia Mp, demostrada bajo hipótesis por reflexión dual (PR #74).
- **Falta.** La sede de la inestabilidad de S₀ (D-1) y si el signo de ē es un principio (opción C).
- **Paso siguiente.** T-ORIG-1 (planificado): banco de pruebas de la salida con las tres sedes de la D-1.
- **Refutación.** Un S₀ estable en la sede que elija el autor, o una orientación hacia Ep con ē > 0 en equilibrio.
- **Filas de claims.** `nucleacion-salida-s0` (interno), `nucleacion-gamma0` (interno), `no-cruce-y-orientacion-dual` (interno).
- **Evidencia.** `core/nucleation.py`, `results/2026-09-21_nucleation`, `core/dual_reflection.py`.

## E3 · salida de S₀ orientada hacia Mp → descarga irreversible

**Pregunta.** ¿Por qué la descarga de la tensión es irreversible?

- **Establecido.** El control nulo de memoria intrínseca: el desfase puro entre grados internos recupera la coherencia completa en σ = π/(2g), así que no basta para una memoria irreversible.
- **Falta.** Un mecanismo interno, sin tiempo físico, que haga irreversible C1b: registros persistentes, amplificación de correlaciones o una recurrencia demostrablemente más lenta que la estructuración.
- **Paso siguiente.** T-ORIG-3a con registro intrínseco, con el criterio ya registrado (interferencia M/E < 0,05 desde algún N* sin retocar umbrales).
- **Refutación.** Que todo mecanismo interno admisible recupere la coherencia en una escala comparable a la de estructuración.
- **Filas de claims.** —.
- **Evidencia.** `experiments/memoria_intrinseca/README.md`, `experiments/memoria_intrinseca/intrinsic_memory.py`.

## E4 · descarga irreversible → soporte 0D (V0D)

**Pregunta.** ¿Cómo se constituye el primer soporte 0D?

- **Establecido.** C1c separado de C1a y C1b en el registro; ninguna realización produce incidencia sin escribirla en su definición. Con la D-2 como interpretación propuesta (acta del 18-dic, §3: PP y AP, dos estados internos de una misma unidad), el primer colapso deja dos configuraciones incidentes y la sucesión de R6, un soporte conexo (#93, en main desde el 19-dic).
- **Falta.** Que el autor confirme o corrija la D-2 (hoy, interpretación propuesta), un registro persistente de cada colapso (la individualidad depende de E3) y una incidencia que no se escriba en la definición del soporte.
- **Paso siguiente.** La decisión del autor sobre la D-2 a la vista de #93; después, una realización de C1c con registro intrínseco.
- **Refutación.** Que la incidencia solo aparezca cuando se escribe en la definición del soporte.
- **Filas de claims.** —.
- **Evidencia.** `docs/hypotheses_registry.yaml`, `core/relational_support.py`, `docs/h_bridge_001e_e6_soporte_0d_2026-12-18.md`.

## E5 · soporte 0D (V0D) → cascada de habilitaciones V1D–V3D

**Pregunta.** ¿Produce la dinámica una cascada ordenada de habilitaciones con la Década sin introducirla?

- **Establecido.** R6 ronda 2, A no ciega en los tres δ₀ (cocientes 11.2–11.3 y 10.1), con pesos que contienen la Década: consistencia interna, no derivación del 10. T-CASC-1, congelada (3b3c7460…) y corrida el 19-dic con la aprobación del autor, da C: la ley cadena tiene cocientes 3.07 y 2.34 con todas las puertas y controles superados, y la ley marginalidad es C por construcción.
- **Falta.** Una ley de pesos sin el 10 que dé A ciega, y si los colapsos son nucleados o espinodales (D-5).
- **Paso siguiente.** La decisión del autor tras la C de T-CASC-1: la Década como postulado del Axioma 5, que es la lectura congelada, u otra ley sin el 10 en una prueba nueva; la D-5.
- **Refutación.** Una C ciega de T-CASC-1 con las leyes que no contienen el 10; se cumplió el 19-dic con las dos leyes congeladas.
- **Filas de claims.** `cascada-habilitacion-latente` (interno), `decada-discriminante` (claim-no-derivado), `lambda-ciega-t-casc-1` (resultado-negativo).
- **Evidencia.** `core/enabling_cascade.py`, `results/2026-11-13_enabling_cascade_round2`, `core/cascade_weight_laws.py`, `results/2026-12-02_blind_lambda/preregistration_draft.json`, `results/2026-12-18_t_casc_1_revision/readiness.json`, `results/2026-12-02_blind_lambda/preregistration.json`, `results/2026-12-02_blind_lambda/analysis.json`, `docs/t_casc_1_resultados_2026-12-19.md`.

## E6 · cascada de habilitaciones V1D–V3D → libertades dimensionales (dimensión operativa)

**Pregunta.** ¿Qué hace que una habilitación sea una libertad dimensional y no solo una amplitud nueva?

- **Establecido.** Un criterio operativo candidato, la meseta extensiva de la dimensión espectral d_s = 2σ⟨λ⟩_σ (#87): las redes lo cumplen y los espacios finitos de modos y de estados internos no. Con la D-2 como interpretación propuesta, los mecanismos conocidos dan como mucho una dimensión (la sucesión) y ninguna regla simétrica entre unidades da extensión: toda distancia es O(log² N) (#93, en main desde el 19-dic).
- **Falta.** Una regla del MCMC que genere, sin darla de entrada, una relación entre unidades con grado acotado y crecimiento r^d con d > 1.
- **Paso siguiente.** La decisión del autor sobre el origen de esa relación (#93): el orden de los colapsos, una regla local nueva u otra.
- **Refutación.** Que toda regla admisible del MCMC sea simétrica entre unidades o solo produzca la cadena, o una d_s que solo cambie con un operador elegido a mano.
- **Filas de claims.** —.
- **Evidencia.** `docs/hypotheses_registry.yaml`, `core/operational_dimension.py`, `docs/h_bridge_001e_dimension_operativa_2026-12-17.md`, `core/relational_support.py`, `docs/h_bridge_001e_e6_soporte_0d_2026-12-18.md`.

## E7 · libertades dimensionales (dimensión operativa) → cruce de la diagonal (conversión Mp → Ep)

**Pregunta.** ¿Cruza la trayectoria la diagonal dual hacia Ep cerca de S ≃ 1?

- **Establecido.** El lema de no-cruce estático: si la parte impar conserva el signo en el lado de Ep, el mínimo global no pasa a Ep; la misma inclinación que orienta hacia Mp dificulta el cruce. T-CONV-2, congelada (06467813…) y corrida el 19-dic, da INDETERMINADO: a C («pendiente de D-4»); b y c INDETERMINADO por puertas numéricas en los acoplos fuertes. Ningún primer cruce cae en la ventana. En las configuraciones resueltas, todo cruce hacia arriba ocurre entre S = 0.35 y 0.89 y vuelve a Mp antes de S = 0.931.
- **Falta.** Un mecanismo dinámico (inclinación con cambio de signo, circulación J∇C o corriente de conversión) que cruce en la ventana con una escala común para los tres δ₀. Los acoplos fuertes de b y c no se resolvieron con el instrumento congelado, y el reloj se detiene en S = 0.999.
- **Paso siguiente.** La decisión del autor sobre el INDETERMINADO de T-CONV-2 (dejarlo, o una ronda nueva y no ciega para los acoplos fuertes); después, la D-3 y la D-4.
- **Refutación.** Ningún brazo de T-CONV-2 cruza en la ventana, lo que pasa la decisión a la D-3.
- **Filas de claims.** `no-cruce-y-orientacion-dual` (interno), `diagonal-j-requerido` (interno), `cuarta-ecuacion-collado` (interno), `rutas-de-cruce-t-conv-2` (interno).
- **Evidencia.** `core/dual_reflection.py`, `core/path_flow.py`, `core/angular_term.py`, `core/crossing_routes.py`, `results/2026-12-02_crossing_routes/preregistration_draft.json`, `results/2026-12-02_crossing_routes/preregistration.json`, `results/2026-12-02_crossing_routes/analysis.json`, `results/2026-12-02_crossing_routes/descriptive_2026_12_19.json`, `docs/t_conv_2_resultados_2026-12-19.md`.

## E8 · cruce de la diagonal (conversión Mp → Ep) → Florencia (S₁,₀₀₁ y signatura lorentziana)

**Pregunta.** ¿Por qué el cambio de signo de ⟨γ_S⟩ = ρ² cos 2θ produce el cambio de signatura física?

- **Establecido.** Con ρ > 0, el cruce de θ = π/4 y el cambio de signo de ⟨γ_S⟩ son el mismo suceso (disparador); positividad por reflexión en el sector escalar estudiado (PR #69). Con la rigidez B, K_S = cos 2θ, el operador cambia de tipo exactamente en el cruce, con una sola dirección temporal después (#88); el autor acepta B como hipótesis de trabajo (acta del 18-dic, §5). E8-A: B no se deriva de lo que el repositorio define y es única solo hasta grado 4. E8-B: la acción finita deja un modo regular en cada lado, pero no fija el empalme; la continuidad exige una condición adicional (#92, corregida el 19-dic).
- **Falta.** Una derivación de la rigidez en S (B o un miembro de la familia de grado mayor) desde una acción del Campo de Adrián; la condición de empalme en el cruce, que la acción no fija; E8-C (régimen hiperbólico) y E8-D (S = 1 frente a S = 1.001).
- **Paso siguiente.** E8-C; E8-D cuando se corra T-CONV-2.
- **Refutación.** Un operador de perturbaciones cuyo tipo no cambie al cruzar θ = π/4.
- **Filas de claims.** `florencia` (interno), `diccionario-unidad-S-post-florencia` (hueco-declarado).
- **Evidencia.** `core/florencia.py`, `core/reflection_positivity.py`, `core/s_post_unit.py`, `core/signature_symbol.py`, `docs/h_bridge_001h_cambio_de_tipo_2026-12-17.md`, `core/florencia_rigidity.py`, `core/degenerate_transition.py`, `docs/h_bridge_001h_e8ab_rigidez_y_degenerado_2026-12-18.md`, `core/degenerate_matching.py`, `docs/h_bridge_001h_e8b_empalme_revision_2026-12-19.md`.

## E9 · Florencia (S₁,₀₀₁ y signatura lorentziana) → tiempo físico y Ley de Cronos

**Pregunta.** ¿Se deriva el tiempo físico, y la Ley de Cronos, del reloj S después de Florencia?

- **Establecido.** El mapa S → z es una convención calibrada, no una derivación; la forma saturante de Cronos está demostrada bajo hipótesis.
- **Falta.** La unidad de S después de Florencia (hueco declarado) y la conexión entre la tasa local de Cronos y el potencial gravitatorio.
- **Paso siguiente.** Derivar la unidad post-Florencia o declarar la convención con su coste en parámetros.
- **Refutación.** Que la Ley de Cronos exija un parámetro libre por sistema en lugar de uno global.
- **Filas de claims.** `mapa-s-z-convencion` (calibrado), `diccionario-unidad-S-post-florencia` (hueco-declarado), `diccionario-epsilon-c-saturante` (interno).
- **Evidencia.** `mcmc_ontology/S_map.py`, `core/s_post_unit.py`, `dynamics/epsilon_c_saturating.py`.

## E10 · tiempo físico y Ley de Cronos → cosmología y estructura observables

**Pregunta.** ¿Reproduce la dinámica resultante la cosmología y la estructura observadas?

- **Establecido.** R8: la realización Tc+E2 con ξ ∈ [0, 1] da la letra C (p = 0.0537 con 20 000 réplicas, proyección fuera de la región del 95 %); SPARC y Sculptor siguen pendientes de sus bytes.
- **Falta.** Una realización de la conversión ECV–MCV justificada desde los principios (la forma de K no se deriva: las condiciones de equilibrio, estabilidad, potencial y balance fijan su estructura; sin escala nueva, su variable mínima es x = ρ_m/ρ_E, #94), y los contrastes galácticos (H-DARK-2, H-CRON-1).
- **Paso siguiente.** PR-I (SPARC y Sculptor con datos reales) como línea independiente; una ronda nueva de conversión solo tras derivar K, y clasificada como posterior a R8.
- **Refutación.** Una C en SPARC con el instrumento congelado, o una ronda nueva de conversión que también dé C.
- **Filas de claims.** `ley-q-catalogo-r8` (resultado-negativo), `mcv-equilibrio-c` (condicional).
- **Evidencia.** `results/2026-11-14_ecv_mcv_conversion/analysis.json`, `cosmology/ecv_mcv_direction.py`, `results/2026-12-17_ecv_mcv_direction/tablas.json`, `cosmology/ecv_mcv_equilibrium.py`, `docs/ecv_mcv_equilibrio_2026-12-18.md`, `results/2026-12-18_ecv_mcv_equilibrio/tablas.json`.

## E11 · cosmología y estructura observables → unidad dual imperfecta (Mp/Ep con δ₀)

**Pregunta.** ¿Devuelve Victoria la imperfección del ciclo siguiente, con un punto fijo atractivo δ* = 𝒱(δ*) y |𝒱′(δ*)| < 1?

- **Establecido.** Con un único Basal séxtico, la desaparición del vacío exterior lleva el campo al origen (reinterpretación como retorno, PR #67).
- **Falta.** Γ_R, W_max y el signo del exponente de Lydia derivados de la microdinámica.
- **Paso siguiente.** PR-K (mapa de residuos de Victoria) cuando haya una derivación de W_max.
- **Refutación.** Un 𝒱 derivado sin punto fijo, o con |𝒱′(δ*)| ≥ 1.
- **Filas de claims.** `ciclo-victoria` (condicional), `cruce-victoria-retorno` (interno), `circulo-delta0` (condicional).
- **Evidencia.** `core/victoria.py`, `core/victoria_exponent.py`, `core/delta0_circle.py`, `results/2026-08-02_delta0_circle`.
