# H-BRIDGE-001 — mapa de eslabones

Vista generada de `docs/h_bridge_001_mapa.yaml` por `scripts/check_h_bridge_001.py`; no se edita a mano. Un test
exige que coincida con la regenerada y que el mapa sea válido frente a los registros. Los estados son de este
expediente y no cambian ninguno del registro de hipótesis.

Commit de referencia: `e11730ca0abb5685dca5584e1612f89f2ba7fb9d`.

| eslabón | de → a | estado | hipótesis | pruebas | decisiones pendientes | PR abiertas |
|---|---|---|---|---|---|---|
| E1 | unidad dual imperfecta (Mp/Ep con δ₀) → Tensión Primordial T₀ | derivado-bajo-hipotesis | H-ORIG-0, H-ORIG-INT-002, H-ORIG-C4-001 | — | D-6 | #83 (PR-B: serie completa de T₀ en √δ₀ y residuo a segundo orden) |
| E2 | Tensión Primordial T₀ → salida de S₀ orientada hacia Mp | derivado-bajo-hipotesis | H-ORIG-1, H-ORIG-2 | T-ORIG-1 | D-1, opcion-C, D-4 | — |
| E3 | salida de S₀ orientada hacia Mp → descarga irreversible | condicional | H-ORIG-1, H-ORIG-T3-001 | T-ORIG-3a-control-nulo | D-6 | — |
| E4 | descarga irreversible → soporte 0D (V0D) | incompleto | H-ORIG-1, H-ORIG-3, H-ORIG-T3-001 | T-ORIG-3, T-ORIG-3a | D-2 | — |
| E5 | soporte 0D (V0D) → cascada de habilitaciones V1D–V3D | condicional | H-CASC-1 | R6-ronda-1, R6-ronda-2, T-CASC-1 | D-5 | — |
| E6 | cascada de habilitaciones V1D–V3D → libertades dimensionales (dimensión operativa) | incompleto | H-DIM-1 | T-DIM-1 | D-2 | — |
| E7 | libertades dimensionales (dimensión operativa) → cruce de la diagonal (conversión Mp → Ep) | incompleto | H-CONV-1 | T-CONV-1, T-CONV-2 | D-3, D-4 | #84 (PR-C: revisión final de T-CONV-2 del 17-dic, borrador sha256 f068611b…) |
| E8 | cruce de la diagonal (conversión Mp → Ep) → Florencia (S₁,₀₀₁ y signatura lorentziana) | condicional | H-FLOR-1 | T-CONV-2 | D-3 | — |
| E9 | Florencia (S₁,₀₀₁ y signatura lorentziana) → tiempo físico y Ley de Cronos | condicional | H-FLOR-1, H-CRON-1 | — | — | — |
| E10 | tiempo físico y Ley de Cronos → cosmología y estructura observables | contrastado | H-DARK-1, H-DARK-2, H-CRON-1 | T-DARK-1, dia-de-bytes | — | PR-A (rama registry/r8-scientific-closure: cierre científico de R8) |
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
| — (fuera) | la cosmología observable queda fuera de los subexpedientes del puente: la cubren la línea observacional (SPARC y Sculptor) y la derivación ECV–MCV de la opción C (acta del 17-dic, §3) | E10 | tiempo físico y Ley de Cronos → cosmología y estructura observables | contrastado |
| H-BRIDGE-001J | Conexión con Victoria | E11 | cosmología y estructura observables → unidad dual imperfecta (Mp/Ep con δ₀) | condicional |

**Decisiones pendientes del autor y eslabones que condicionan:** D-1 → E2; D-2 → E4, E6; D-3 → E7, E8; D-4 → E2, E7; D-5 → E5; D-6 → E1, E3; opcion-C → E2, E11.

## E1 · unidad dual imperfecta (Mp/Ep con δ₀) → Tensión Primordial T₀

**Pregunta.** ¿Fija la imperfección δ₀ la tensión de la unidad dual sin escala externa?

- **Establecido.** T₀ = c̄δ₀³ como ley asintótica (Def. 3.3, Prop. 3.4) y la T₀ del paisaje completo en el reloj S; el factor 2 del residuo y κ₁ = 1.361 son erratas ya registradas para la v36.
- **Falta.** El origen de δ₀ (H-ORIG-0 no tiene contenido físico propio) y el dominio de validez de la ley cúbica frente a la completa.
- **Paso siguiente.** Revisar PR-B (#83) y propagar la serie completa a los eslabones que usan T₀ (reloj, cascada, T-CONV-2, Victoria).
- **Refutación.** Una T₀ completa que el reloj mida distinta de la serie de PR-B, o una dependencia de T₀ con una escala que no salga del Basal.
- **Filas de claims.** —.
- **Evidencia.** `core/basal.py`, `core/s_clock.py`, `results/2026-09-21_s_clock`, `docs/erratas_v36_lista_2026-11-12.md`.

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

- **Establecido.** C1c separado de C1a y C1b en el registro; ninguna realización produce incidencia sin escribirla en su definición.
- **Falta.** La definición operativa de soporte 0D, que depende de la D-2 (¿PP y AP son dos lugares o dos estados de un mismo punto?).
- **Paso siguiente.** Tras la D-2, una realización de C1c que produzca incidencia sin escribirla en la definición.
- **Refutación.** Que la incidencia solo aparezca cuando se escribe en la definición del soporte.
- **Filas de claims.** —.
- **Evidencia.** `docs/hypotheses_registry.yaml`.

## E5 · soporte 0D (V0D) → cascada de habilitaciones V1D–V3D

**Pregunta.** ¿Produce la dinámica una cascada ordenada de habilitaciones con la Década sin introducirla?

- **Establecido.** R6 ronda 2, A no ciega en los tres δ₀ (cocientes 11.2–11.3 y 10.1), con pesos que contienen la Década: consistencia interna, no derivación del 10.
- **Falta.** Una ley de pesos sin el 10 que dé A ciega, y si los colapsos son nucleados o espinodales (D-5).
- **Paso siguiente.** T-CASC-1 (borrador, a falta de la aprobación del autor para congelarlo).
- **Refutación.** Una C ciega de T-CASC-1 con las leyes que no contienen el 10.
- **Filas de claims.** `cascada-habilitacion-latente` (interno), `decada-discriminante` (claim-no-derivado), `lambda-ciega-t-casc-1` (experimento-no-ejecutado).
- **Evidencia.** `core/enabling_cascade.py`, `results/2026-11-13_enabling_cascade_round2`, `core/cascade_weight_laws.py`, `results/2026-12-02_blind_lambda/preregistration_draft.json`.

## E6 · cascada de habilitaciones V1D–V3D → libertades dimensionales (dimensión operativa)

**Pregunta.** ¿Qué hace que una habilitación sea una libertad dimensional y no solo una amplitud nueva?

- **Establecido.** Nada derivado: H-DIM-1 es ambigua en ontología y T-DIM-1 está planificado.
- **Falta.** Un criterio operativo de dimensión (candidato: la dimensión espectral d_s(σ) = −2 d ln P/d ln σ de un operador de difusión derivado del propio modelo, no impuesto).
- **Paso siguiente.** Formular el operador de difusión sobre la estructura de la cascada y medir d_s en sus tres etapas.
- **Refutación.** Una d_s que no cambie entre habilitaciones, o que solo lo haga con un operador elegido a mano.
- **Filas de claims.** —.
- **Evidencia.** `docs/hypotheses_registry.yaml`.

## E7 · libertades dimensionales (dimensión operativa) → cruce de la diagonal (conversión Mp → Ep)

**Pregunta.** ¿Cruza la trayectoria la diagonal dual hacia Ep cerca de S ≃ 1?

- **Establecido.** El lema de no-cruce estático: si la parte impar conserva el signo en el lado de Ep, el mínimo global no pasa a Ep; la misma inclinación que orienta hacia Mp dificulta el cruce.
- **Falta.** Un mecanismo dinámico (inclinación con cambio de signo, circulación J∇C o corriente de conversión) que cruce en la ventana con una escala común para los tres δ₀.
- **Paso siguiente.** Aprobar o corregir el borrador de T-CONV-2 (PR-C) y correrlo.
- **Refutación.** Ningún brazo de T-CONV-2 cruza en la ventana, lo que pasa la decisión a la D-3.
- **Filas de claims.** `no-cruce-y-orientacion-dual` (interno), `diagonal-j-requerido` (interno), `cuarta-ecuacion-collado` (interno), `rutas-de-cruce-t-conv-2` (experimento-no-ejecutado).
- **Evidencia.** `core/dual_reflection.py`, `core/path_flow.py`, `core/angular_term.py`, `core/crossing_routes.py`, `results/2026-12-02_crossing_routes/preregistration_draft.json`.

## E8 · cruce de la diagonal (conversión Mp → Ep) → Florencia (S₁,₀₀₁ y signatura lorentziana)

**Pregunta.** ¿Por qué el cambio de signo de ⟨γ_S⟩ = ρ² cos 2θ produce el cambio de signatura física?

- **Establecido.** Con ρ > 0, el cruce de θ = π/4 y el cambio de signo de ⟨γ_S⟩ son el mismo suceso (disparador); positividad por reflexión en el sector escalar estudiado (PR #69).
- **Falta.** Una relación de dispersión o un símbolo principal de las perturbaciones cuyo signo dependa de cos 2θ, que convierta la coincidencia algebraica en cambio de signatura.
- **Paso siguiente.** Formular el operador de perturbaciones alrededor del cruce y comprobar el cambio de tipo (elíptico → hiperbólico).
- **Refutación.** Un operador de perturbaciones cuyo tipo no cambie al cruzar θ = π/4.
- **Filas de claims.** `florencia` (interno), `diccionario-unidad-S-post-florencia` (hueco-declarado).
- **Evidencia.** `core/florencia.py`, `core/reflection_positivity.py`, `core/s_post_unit.py`.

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
- **Falta.** Una realización de la conversión ECV–MCV justificada desde los principios, y los contrastes galácticos (H-DARK-2, H-CRON-1).
- **Paso siguiente.** PR-I (SPARC y Sculptor con datos reales) como línea independiente.
- **Refutación.** Una C en SPARC con el instrumento congelado, o una ronda nueva de conversión que también dé C.
- **Filas de claims.** `ley-q-catalogo-r8` (resultado-negativo), `mcv-equilibrio-c` (condicional).
- **Evidencia.** `results/2026-11-14_ecv_mcv_conversion/analysis.json`.

## E11 · cosmología y estructura observables → unidad dual imperfecta (Mp/Ep con δ₀)

**Pregunta.** ¿Devuelve Victoria la imperfección del ciclo siguiente, con un punto fijo atractivo δ* = 𝒱(δ*) y |𝒱′(δ*)| < 1?

- **Establecido.** Con un único Basal séxtico, la desaparición del vacío exterior lleva el campo al origen (reinterpretación como retorno, PR #67).
- **Falta.** Γ_R, W_max y el signo del exponente de Lydia derivados de la microdinámica.
- **Paso siguiente.** PR-K (mapa de residuos de Victoria) cuando haya una derivación de W_max.
- **Refutación.** Un 𝒱 derivado sin punto fijo, o con |𝒱′(δ*)| ≥ 1.
- **Filas de claims.** `ciclo-victoria` (condicional), `cruce-victoria-retorno` (interno), `circulo-delta0` (condicional).
- **Evidencia.** `core/victoria.py`, `core/victoria_exponent.py`, `core/delta0_circle.py`, `results/2026-08-02_delta0_circle`.
