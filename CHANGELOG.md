# Historial de versiones

Formato: cada versión lista lo que el repositorio AFIRMA tras ella —
el contrato de honestidad manda («cada commit deja el repositorio en un
estado en que afirme exactamente lo que hace»).

## Sin publicar — diciembre de 2026

- **E8-C: el régimen hiperbólico y la regularización del empalme (acta de continuación del autor del 19-dic, §3; acta
  del 18-dic, §5).** Comprobación interna, sin datos. No cambia el canon, ninguna prueba ni ningún estado.
  - **La pregunta del acta.** ¿Selecciona una regularización microscópica la condición de empalme sin imponerla? Está en
    `core/matching_regularization.py`.
  - **Con el cero simple, sí.** Dan la continuidad, A_− = A_+:
    - toda zona microscópica local sin modos nuevos cuya resistencia crezca menos que 1/ε (demostrado);
    - la red en S con desfase genérico;
    - el desplazamiento complejo de #97.
  - **Un salto finito** exige una escala crítica elegida a mano, o un enlace de la red justo en el cruce.
  - **Con modos nuevos.** Una rigidez de orden superior, resuelta de forma exacta, deja el salto libre. Lo cierra que la
    energía de los modos rápidos quede acotada.
  - **Con β = −1 no hay un resultado único.** Las regularizaciones reales mantienen la pared. El desplazamiento complejo
    deja pasar el modo entero, con una acción que diverge como ε^(−1/3).
  - **La hipótesis no desaparece.** Pasa de la continuidad a la microfísica del cruce, que tampoco se deriva del MCMC.
  - **El régimen hiperbólico** (`core/hyperbolic_regime.py`), en el modelo lineal y lejos del cruce:
    - hay una dirección temporal, valores iniciales bien puestos, horizonte finito y estabilidad si |K| crece;
    - no hay fantasmas si todos los sectores ven el mismo K, una condición que no se deriva;
    - la compatibilidad dinámica con la Rotación de Florencia pide un cruce que persista, y ninguna trayectoria válida de
      T-CONV-2 termina del lado de Ep;
    - de la Métrica Dual Relativa solo coincide el fondo.
  - **Documento.** `docs/h_bridge_001h_e8c_regimen_hiperbolico_2026-12-22.md`; 19 tests con mutantes.

- **H-GEN-001G, continuación (acta de continuación del autor del 19-dic, §5 y §8): memoria, reloj S, límites y
  sello.** Realización auxiliar sin datos, aparte de T-CASC-1; no cambia la definición de S.
  - **La fuente puede apagarse antes de la apertura.** Se reproducen las cifras de la revisión: con τ_off = 5.5, 6 y 7 la
    libertad se abre en τ = 14.18, 10.30 y 8.45. Lo que la abre es la tensión guardada (la memoria). Con reabsorción
    r = 0.1 solo se abre con τ_off = 7, y con r = 0.5 no se abre con ninguno. Se corrige la frase de #99 sobre la
    fuente persistente.
  - **El reloj S se detiene** mientras q evoluciona. El diagnóstico ya no divide por dS = 0 (daba nan con un aviso):
    dL/dS queda sin definir y se publica dL/dτ. Las salidas que cambiarían S quedan para el autor.
  - **Los límites no emergen sin una escala.** Sin L_max ni c_max, con un coste de crecer que aumenta con lo creado, la
    libertad se abre en un S que fija la escala ℓ: el máximo se sustituye por otra escala.
  - **El sello.** Un mecanismo postulado de sellado distingue, con un protocolo de retirada de la fuente, inversión y
    perturbación, la apertura transitoria, la estable y la sellada. El presupuesto cierra a 10⁻¹³ en todos los casos.
  - **El reservorio (§8).** La fracción sellada del presupuesto es del 3.3 % en la referencia, y sellar el exceso impide
    abrir. Para dar una condición inicial cosmológica faltan la unidad física, el volumen del empalme y la fracción que
    se conserva.

  Documento en `docs/h_gen_001g_memoria_y_sello_2026-12-19.md`; código en `core/saturation_memory.py`; 6 tests con
  mutantes.

- **ECV–MCV, corrección de #100 (acta de continuación del autor del 19-dic, §7): equilibrio frente a trayectoria.**
  Posterior a R8, sin datos, sin elegir K y sin la R9.
  - **Lo que se mantiene.** El margen M = 1 − p + p·f_b/(1 + K), la cota y el ritmo de relajación son identidades en un
    equilibrio (r = K).
  - **Lo que se rectifica.** Los ceros del margen a lo largo de la trayectoria (z ≈ 2.43 y 5.01) no son transiciones de
    estabilidad.
    - En esos puntos la trayectoria está lejos del equilibrio, con r/K ≈ 67.8 y 59.1.
    - La derivada instantánea del intercambio vale −0.9787 y −0.9689, las cifras de la revisión.
    - La rama estable de ese instante sigue estable, con margen 0.99.
  - **Las ramas** (`cosmology/ecv_mcv_branches.py`). Con p > 1, la rama baja es estable y la alta, inestable, en todo
    z ∈ [0, 6]. La trayectoria queda a r/r* ≥ 69 de la rama estable; en el régimen rápido sí la sigue.
  - **El jacobiano acoplado** tiene rango uno. Su autovalor no nulo, −0.248 y −1.156 por unidad de ln(1 + z), es la
    relajación a lo largo del intercambio. No es rápido frente a la expansión, así que la lectura cuasiestática no vale.
  - **Los regímenes con la tasa instantánea** cambian respecto de #100 y siguen abiertos. Con K = x^0.5 y Γ_e = H₀, la
    tasa cambia de signo en z < 0.12 aunque el equilibrio sea estable.

  Documento: `docs/ecv_mcv_regimenes_2026-12-19.md`, §2b; 6 tests con mutantes.

- **T-CASC-1, corrida con la aprobación del autor (acta de continuación del 19-dic, §2): C.** Comprobación interna con
  reglas congeladas, sin datos. No cambia ningún estado del registro de hipótesis ni el canon.
  - **Aprobación.** El acta de continuación se registra literalmente, con las comprobaciones que afirma la revisión de
    ChatGPT separadas del acta (`docs/decisiones_autor_2026-12-19_continuacion.md`).
  - **Control del estado.** La aprobación de la ejecución está en un fichero aparte que cita la preinscripción congelada
    `3b3c7460…`, y `tests/freeze_state.py` exige que exista y la cite antes de aceptar ninguna corrida.
  - **Código congelado.** El código del cálculo es el del `code_commit` congelado.
  - **Ley «cadena».** Tres colapsos completos y en orden en los tres δ₀, con cocientes 3.06–3.08 y 2.34, ninguno en
    [7, 14]. Todas las puertas y controles se superan: letra C.
  - **Ley «marginalidad».** C por la lectura fijada antes de congelar (peso cero en V3D).
  - **Lectura congelada.** La Década queda como postulado del Axioma 5, y la decisión 7 como hipótesis sin derivar. Es un
    resultado negativo para estas leyes, no para toda ley sin el 10.
  - **Registros.** La fila de claims `lambda-ciega-t-casc-1` pasa a «resultado-negativo». E5 del mapa de H-BRIDGE-001
    recoge la C y sigue «condicional». `update_hypotheses.py` propone solo historia para H-CASC-1.

  Documento en `docs/t_casc_1_resultados_2026-12-19.md`; 2 tests nuevos con mutantes y 2 adaptados.

- **H-BRIDGE-001 y H-GEN-001, al día tras las dos actas del 19-dic (acta, §13, paso 10; acta de continuación, §9).**
  Cambian los dos mapas, sus vistas y el expediente de H-GEN-001. Ningún eslabón cambia de estado y el registro de
  hipótesis no se toca. En H-GEN-001, H pasa de «solo-cronologia» a «mecanismo-parcial», porque el modelo de giro
  (`core/rotation_collisions.py`, #101) está ya en main; G y H citan sus módulos (#99 y #101).
  - **Commit de referencia.** `c1cf1ba`, main tras #101 y #102. Las PR abiertas (#104–#109) se citan como abiertas y no
    como evidencia: sus archivos no están en main.
  - **E4.** La D-2 como interpretación de trabajo (acta, §5), con PP y AP como configuraciones diferenciadas de la masa
    primordial y su representación sin distancia espacial previa pendiente (acta de continuación, §4).
  - **E5.** Lo actualiza #104 (T-CASC-1 = C); esta PR lo deja como en main.
  - **E7.** T-CONV-2 en main (#102): INDETERMINADO, con la cobertura del reloj (§5b). La ronda R2 (#107),
    abierta. La D-3 no se activa y la D-4 sigue pendiente.
  - **E8.** El acta de continuación (§3) acepta #97: la continuidad de las amplitudes es una hipótesis auxiliar, y
    β = −1 un caso excepcional. La E8-C está en #109, abierta.
  - **E10.** El margen de #100 vale en el equilibrio; los ceros publicados no son transiciones demostradas (corrección en
    #105, abierta). La R9 no se ejecuta.
  - **H-GEN-001.**
    - B: la D-2 del acta de continuación (§4).
    - G: los contraejemplos del apagado de la fuente (§5) y la continuación de #106.
    - H: el modelo corregido de #101, con su dependencia del corte, y la continuación de #108.
    - J: lo que le falta al reservorio de #106 para dar una condición inicial.

- **T-CONV-2, congelada y corrida (19-dic, acta del autor, §1): INDETERMINADO.** Comprobación interna con reglas
  congeladas, sin datos. No cambia ningún estado del registro de hipótesis ni el canon.
  - **Congelación.** El borrador aprobado `b866b736…`, regenerado idéntico, se congela en la preinscripción
    `06467813…` (`code_commit` `7ecc28c`). `tests/freeze_state.py` comprueba, con mutantes, que cada preinscripción
    está en el estado que el autor aprobó.
  - **Las once salidas sin letra** del acta se declaran antes de correr
    (`docs/t_conv_2_salidas_sin_letra_2026-12-19.md`) y se publican en
    `results/2026-12-02_crossing_routes/descriptive_2026_12_19.json`.
  - **Letra.**
    - a: C («pendiente de D-4»), sin cruce en ninguna configuración.
    - b: INDETERMINADO, con 48 de 75 configuraciones con puertas fallidas (46 agotan `max_steps`).
    - c: INDETERMINADO, con 25 de 75 (22 divergencias numéricas).
    - Ningún primer cruce cae en la ventana. Las configuraciones resueltas que cruzan (8 en b y 8 en c) lo hacen
      entre S = 0.35 y 0.89, y vuelven a Mp antes de S = 0.931.
  - **Dos correcciones de escritura después de congelar.** El `run` congelado y el guion de las salidas fallaban al
    escribir un `np.int64`. Las correcciones (`3a9570e`, `0acc1fb`) solo convierten los escalares de numpy. No cambian
    ningún cálculo ni regla, y el brazo a no se rehízo.
  - **Limitaciones.** El reloj se detiene en S = 0.999, así que S = 1 y S = 1.001 quedan fuera de todas las
    trayectorias. El reloj es la fracción descargada y no pasa de 1 por construcción. Resolver las configuraciones
    pendientes no lo cambia: convergencia y cobertura son dos problemas distintos (acta de continuación, §1). La
    revisión no es independiente.
  - **Registros.** La fila de claims `rutas-de-cruce-t-conv-2` pasa a «interno». E7 del mapa de H-BRIDGE-001 recoge el
    resultado y sigue «incompleto». `update_hypotheses.py` propone solo historia para H-CONV-1 y H-FLOR-1.

  Documento en `docs/t_conv_2_resultados_2026-12-19.md`; 16 tests nuevos, con mutantes.
- **H-GEN-001H, giro y colisiones en V2D (acta del autor del 19-dic, §9): un modelo mínimo, sin presuponer el
  resultado.** Está en `core/rotation_collisions.py` y `docs/h_gen_001h_giro_2026-12-19.md`.
  - **El modelo.** PP y AP son dos poblaciones en un anillo alrededor de la masa central, con autoatracción y colisiones
    proporcionales a su velocidad relativa. La energía transformada va a los tres destinos. El balance de energía cierra
    a 10⁻⁶ con el trabajo del crecimiento.
  - **Corregido el 19-dic por la tarde (acta de continuación, §6).**
    - El estado final es el del evento de parada. Las energías de los casos 4, 5 y 6 pasan a 1.23649, 2.38743 y
      1.96050, sin depender del muestreo ni del integrador.
    - La energía al colapsar depende del corte R_min.
    - El trabajo del crecimiento en el caso 6 vale 107, cien veces la energía destinada a crear: el empuje no es
      coherente con el presupuesto energético.
    - El control 7n del caso mixto se hace con la misma energía inicial.
  - **La corrotación estabiliza y no transforma.** Es un anillo ligado sin colisiones.
  - **La rotación relativa transforma de forma transitoria.** Las colisiones la disipan y el caso genérico relaja hacia
    la corrotación.
  - **Contrarrotación con autoatracción.** Sin momento angular neto, el anillo cae al centro en t ≈ 1.4. El exceso de
    energía transformada sale de la caída, no del giro.
  - **Transferencia y crecimiento.** La transferencia desde la masa central aumenta lo transformado con todos los cortes
    estudiados. El crecimiento retrasa el colapso con una energía que el modelo no tiene, y ninguno de los dos lo evita.
  - **Conclusión.** Una transformación sostenida exige una fuente persistente, como en la saturación (H-GEN-001G).
  - **Tests.** 11 en `tests/test_rotation_collisions.py`, con mutantes.
- **ECV–MCV: margen, relajación y regímenes (acta del autor del 19-dic, §11).** Es posterior a R8, sin datos y sin la
  R9. Está en `cosmology/ecv_mcv_regimes.py` y `docs/ecv_mcv_regimenes_2026-12-19.md`.
  - **El margen de la revisión es T13.** Con K = κ·x^p, M = 1 − p + p·f_b/(1 + K) es exactamente el margen de T13
    (ε_b = p·f_b, ε_r = p(1 − f_b)). Con p > 1, M > 0 si y solo si f_b > (p − 1)(1 + K)/p.
  - **El ritmo.** Γ_rel/H = (Γ_e/H)(1 + K)·M coincide con la derivada del intercambio de #94 en los equilibrios.
  - **Una transición que fija el estado.** Con K = 0.01·x^1.2, el margen cambia de signo donde f_b cruza la cota: en
    z ≈ 2.4 con Γ_e = H₀ y en z ≈ 5.0 con 10·H₀. Es la misma condición sobre el estado, en épocas distintas.
  - **Los tres regímenes aparecen según Γ_e/H₀.** Lento, intermedio y rápido, y con 10·H₀ cambia de régimen a lo largo
    de la historia; no se elige ninguno.
  - **El reservorio sellado.** Queda como candidato: su valor inicial y la interacción que fija K siguen sin derivar.
  - **Tests.** 7 en `tests/test_ecv_mcv_regimes.py`, con mutantes.
- **H-GEN-001G, la apertura dimensional por saturación (acta del autor del 19-dic, §8): una realización auxiliar.**
  Está en `core/saturation_opening.py` y `docs/h_gen_001g_saturacion_2026-12-19.md`, separada de T-CASC-1.
  - **La apertura.** La masa central reparte su energía entre crear extensión, sellar y propagarse; lo que no cabe queda
    como tensión residual T, y la libertad nueva tiene μ² = μ₀² − g·T. Se abre con las cuatro condiciones del acta a la
    vez: L y c_eff saturadas, dL/dS y dc/dS al 0.2 % de su ritmo inicial, J > 0 y T > umbral.
  - **Los seis controles del acta.**
    - Acumulación con g = 0, reabsorción, sellado del exceso y colisiones que se apagan: la libertad no se abre.
    - El retorno: si las colisiones paran y la tensión se reabsorbe, la libertad vuelve a cerrarse, la subcrítica más
      tarde (histéresis). Ninguna variante es irreversible sin un sello.
  - **Frente a R6.** Si las colisiones paran cerca de la saturación, la saturación no abre y una compuerta de tipo R6 sí:
    la saturación exige una fuente central persistente.
  - **Resultado adverso sobre la Década.** Sale (cocientes 10.99 y 10.09) solo si las capacidades crecen un factor 10
    por dimensión. El mecanismo traslada el diez a las capacidades; no lo deriva.
  - **Tests.** 10 en `tests/test_saturation_opening.py`, con mutantes.
- **H-GEN-001 abierto (acta del autor del 19-dic, §6): génesis energética del soporte dimensional.** Es un expediente
  complementario a H-BRIDGE-001.
  - **Mapa.** Los diez subexpedientes del acta, A–J, con sus hipótesis del registro, eslabones de H-BRIDGE-001,
    decisiones pendientes, mecanismos y fuentes históricas del repositorio, lo que hay, lo que falta y el primer paso.
    Está en `docs/h_gen_001_mapa.yaml`; lo valida `scripts/check_h_gen_001.py` y su vista es `docs/h_gen_001_mapa.md`.
  - **Estados del expediente.** Mecanismo parcial: A, C, E, G e I. Solo cronología: B, F y H. Sin formular: D y J.
  - **El expediente** (`docs/h_gen_001_expediente.md`). Recoge la cronología del repositorio (`S_SEALS` y las frases del
    storyboard original) y las discrepancias sobre PP y AP que pide el §5. Ningún fichero del repositorio las pone en
    los extremos, y el storyboard es ambiguo sobre el giro de V2D.
  - **Tests.** 16 en `tests/test_h_gen_001.py`, con un mutante por comprobación.
  - **Lo que no hace.** No propone ni implementa ningún mecanismo, ni cambia estados, pruebas o el canon. El acta del
    19-dic va en `docs/decisiones_autor_2026-12-19.md`, idéntica en las PR de ese día.
- **E8-B, el empalme en el cruce degenerado, revisado (acta del autor del 19-dic, §10): la acción finita no fija el
  empalme.** Corrige una conclusión de #92 (`docs/h_bridge_001h_e8b_empalme_revision_2026-12-19.md`,
  `core/degenerate_matching.py`).
  - **Solo de la acción.** Queda un modo regular en cada lado, con flujo K f' → 0. El cruce tiene capacidad nula para el
    peso |K|: la escalera logarítmica tiene energía 1/ln(1/ε) → 0. Un salto de amplitudes, A₋ ≠ A₊, es solución débil
    de acción finita.
  - **Con una condición adicional, A₋ = A₊.** Basta continuidad del campo, analiticidad en S o una regularización
    neutra (z ± iε, o |K| ≥ ε con cambio de signo). Una interfaz muy aislante deja un salto finito que depende del modo,
    A₋ = A₊·(1 + rλ²/6).
  - **β = −1 (cos³ 2θ).** El cruce es singular irregular y, con acción finita, ningún modo lo atraviesa.
  - **Acoplamiento fuerte.** El análisis lineal no vale en |z| < g^{2/n}/κ.
  - **Corregido.** El documento de E8-A y E8-B y el docstring de `core/degenerate_transition.py` decían que el modo «se
    empalma sin ambigüedad». El mapa, en E8, también se corrige.
  - **Tests.** 10 en `tests/test_degenerate_matching.py`, con mutantes. Los de #92 no cambian: son correctos.
- **T-CASC-1, congelada sin correr ninguna ley (acta del autor del 19-dic, §2): preinscripción `3b3c7460…`.**
  - **Congelación.** `python scripts/run_blind_lambda.py prereg` congela el borrador `1fe02631…`, regenerado idéntico,
    con la aprobación literal del autor (`docs/aprobacion_autor_t_casc_1.md`). El acta del 19-dic está en
    `docs/decisiones_autor_2026-12-19.md`.
  - **Antes de congelar.** `freeze_blockers` vacío. La comprobación con integrador independiente se regenera idéntica
    (`d1255cfe…`). Los 86 tests de T-CASC-1 y de R6, con sus mutantes, pasan, y los resultados de R6 no cambian.
  - **Tests.** El estado aprobado (`tests/freeze_state.py`) sustituye a las comprobaciones «sin congelar». En T-CASC-1,
    cualquier corrida o análisis es un fallo.
  - **Lo que no se hace.** Correr las leyes ciegas: el acta lo reserva a una autorización posterior.

- **H-BRIDGE-001, el mapa tras el acta del 18-dic (§8, punto 8).** Cambian solo el mapa
  (`docs/h_bridge_001_mapa.yaml`) y su vista regenerada (`docs/h_bridge_001_mapa.md`). Ningún eslabón cambia de
  estado y el registro de hipótesis no se toca.
  - **Commit de referencia.** `1a3d1dee…`, main tras la fusión de #94 (19-dic), con #84–#94.
  - **PR abiertas.** Salen las ya fusionadas, #84–#94: el mapa no cita ninguna PR abierta. Los ficheros de #92 (E8),
    #93 (E4 y E6) y #94 (E10) pasan a la evidencia.
  - **E1.** PR-B (#83), fusionada en main el 18-dic, sale de las PR abiertas; la serie completa de T₀ pasa a lo
    establecido.
  - **E4 y E6.** Los resultados de #87 y #93 con la D-2 como interpretación propuesta: con los mecanismos conocidos,
    como mucho una dimensión, y la relación entre unidades que faltaría.
  - **E5 y E7.** Los borradores vigentes, sin congelar: T-CASC-1 `1fe02631…` (#90) y T-CONV-2 `b866b736…` (#84).
    La huella aprobada `f068611b…` ya no coincide.
  - **E8.** El cambio de tipo de #88, la rigidez B como hipótesis de trabajo (acta del 18-dic, §5) y E8-A y E8-B
    (#92, en main desde el 19-dic).
  - **E10.** La opción C (#89) y el equilibrio de #94, posterior a R8: K no se deriva, y una ronda nueva de conversión
    queda clasificada como posterior a R8.
  - **Sin cambios.** La prioridad del autor sigue siendo E4, E6 y E7, y los tres siguen como «incompleto».

- **El equilibrio ECV–MCV (18-dic, acta del autor, §6): un mismo proceso en dos sentidos, como
  interpretación propuesta.** Investigación posterior al conocimiento de R8: sin datos, sin elegir K y sin
  contraste; no cambia el canon ni R8.
  - **Una misma dinámica** (`cosmology/ecv_mcv_equilibrium.py`). La relajación de un potencial da los dos
    sentidos con tasas distintas, K = (n_M/n_E)·e^ψ, y la estabilidad es la convexidad. Pero toda K sale de
    algún potencial: las condiciones del acta fijan la estructura, no K.
  - **El conjunto mínimo.** Sin escala nueva, K solo depende de x = ρ_m/ρ_E: curvatura y expansión se
    reducen a x, y las variables locales traen escalas nuevas.
  - **T12–T16.**
    - Tras un cero, el flujo condensa si la elasticidad ε < 1 y evapora si ε > 1.
    - El equilibrio es estable si 1 − ε_r − ε_b·K/(1 + K) > 0.
    - En el régimen rápido, el flujo no depende de Γ_e.
    - Sin época preferida, se invierte una vez como mucho.
    - El orden del acta con equilibrio estable exige que K dependa de la materia que no se convierte.
  - **Resultados adversos.** K no se deriva. Con ε > 1, la condensación puede agotar la ECV antes de hoy.

  Documento en `docs/ecv_mcv_equilibrio_2026-12-18.md`; tablas en
  `results/2026-12-18_ecv_mcv_equilibrio/tablas.json`; 7 tests con mutantes.

- **E6 y D-2 de H-BRIDGE-001E (18-dic, acta del autor, §3 y §4): soporte 0D y crecimiento relacional,
  con la D-2 como interpretación propuesta.** Investigación candidata; no cambia el canon.
  - **Método** (`core/relational_support.py`). El grafo de los registros de los colapsos, con una magnitud
    para cada uno de los siete pasos del acta. Se mide sobre la sucesión de R6, el espacio de estados
    internos, una ramificación declarada y las reglas simétricas, con toros de 2 y 3 dimensiones como
    controles.
  - **Con los mecanismos conocidos, la dimensión máxima es 1.** La sucesión da una cadena (d_s y d_v → 1).
    La cascada V1D–V3D deja 4 configuraciones, sin dimensión medible.
  - **La limitación, demostrada.** Si la incidencia es simétrica bajo las permutaciones de las unidades,
    toda distancia es ≤ (n + 2)²/4 − 1 = O(log² N): los estados internos solos no dan extensión.
  - **Lo que haría falta.** Una relación que distinga a las unidades, con grado acotado y crecimiento r^d,
    d > 1. Ninguna regla del repositorio la genera; queda como pregunta abierta para el autor.

  Documento en `docs/h_bridge_001e_e6_soporte_0d_2026-12-18.md`; 8 tests con mutantes.

- **E8-A y E8-B de H-BRIDGE-001H (18-dic, acta del autor, §5): origen de la rigidez B y régimen
  degenerado, con B como hipótesis de trabajo.** Investigación candidata; no cambia el canon.
  - **E8-A** (`core/florencia_rigidity.py`). Con Z2 × Z2 y la imparidad bajo la reflexión dual, B es la
    única rigidez admisible de grado ≤ 4. Desde grado 6 hay una familia, cos 2θ·(1 + β sin² 2θ), que
    cambia de tipo una sola vez si β ≥ −1, y su pendiente en el cruce, −2(1 + β), la distingue.
  - **Las fuentes del acta.** Ninguna de las que el repositorio define deriva B. El término cinético
    del repositorio es isótropo. El hessiano del Basal no depende de θ. La inclinación da otra forma,
    cos θ − sin θ, con el mismo cero. No hay término en S del Campo de Adrián.
  - **E8-B** (`core/degenerate_transition.py`). En el cruce, el operador de la acción es de tipo
    Keldysh. El modo de acción finita es único, entero en z (I₀ | J₀) y estable bajo continuación. Sin
    la forma de divergencia, el empalme es ambiguo.
  - **Advertencias.** Con acoplos de coeficiente fijo, el acoplo canónico diverge como |K|^{−n/2}. En
    ρ = 0, toda extensión continua e impar de B vale 0.
  - **Pendientes.** E8-C y E8-D quedan sin hacer; E8-D depende de T-CONV-2.

  Documento en `docs/h_bridge_001h_e8ab_rigidez_y_degenerado_2026-12-18.md`; 11 tests con mutantes.

- **T-CONV-2, revisión del 18-dic (hallazgo del revisor): borrador `b866b736…`, sin congelar y
  sin correr ningún brazo.** Sustituye a `f068611b…`, que queda en su historia. El acta, con los
  pasajes literales del mensaje del 18-dic, está en `docs/decisiones_autor_2026-12-18.md`.
  - **Hallazgo.** El control de cruces entre muestras omitía el tramo inmediatamente anterior al
    primer cruce detectado. Con el ejemplo del revisor (0.9510 con h, 0.9504 con h/2, 0.94875 con
    h/4), la regla del 17-dic daba `estable_h2` dentro de la ventana sin pedir h/4.
  - **Corrección.** El tramo cuenta en el riesgo de h/2. En h/4, la última resolución, su riesgo
    residual bloquea solo si un borde de la ventana cae en su rango. Exigirlo siempre dejaría
    INDETERMINADO a la mitad de las celdas lisas que llegan a h/4.
  - **Sensibilidad sin letra.** «Mismo lado, cerca del borde», la limitación que señala la
    revisión de ChatGPT, se publica por celda y no es puerta.
  - **Congelación.** La aprobación transmitida para `f068611b…` no se usa: exige que el borrador
    regenerado coincida con esa huella y el corregido es otro. Congelar espera la aprobación del
    autor citando `b866b736…`.
  - **Documentación y tests.** `docs/t_conv_2_revision_2026-12-18.md` y
    `tests/test_crossing_pre_crossing.py`, con mutantes.

- **T-CONV-2, revisión final del 17-dic (decisión del autor): borrador `f068611b…`, sin congelar
  y sin correr ningún brazo.** Sustituye a `0b1a79b2…`, que queda en su historia; el acta está
  en `docs/decisiones_autor_2026-12-17.md`.
  - **Puertas.** Las dos del 16-dic son vinculantes y se aplican a todas las configuraciones, que
    se repiten con h/2 también si no cruzan.
  - **Clasificación.** Si el primer cruce cambia de clase respecto de la ventana por cualquiera
    de los dos extremos, decide h/4, que debe quedar separado del borde según el error estimado.
  - **Cruces entre muestras.** El reloj registra cada cinco pasos; h/4 se corre cuando h/2 tiene
    riesgo. Las apariciones y desapariciones se registran aparte.
  - **Validez.** Cada corrida refinada pasa sus propias comprobaciones.
  - **Siete niveles de resultado.** Se publican sin letra; tres no son medibles en este
    instrumento.
  - **Integradores independientes.** RK45, DOP853, Radau y BDF reproducen el reloj por defecto por
    debajo de 1e-6, sin rigidez (`scripts/check_crossing_integrators.py`).
  - **Limitación declarada.** Una excursión sintética más estrecha que el muestreo la ve la
    detección de eventos y no el detector por muestras.
  - **Documentación y tests.** `docs/t_conv_2_revision_final_2026-12-17.md` y
    `tests/test_crossing_resolution.py`, con mutantes.

- **PR-C del bloque P0 (H-GLOBAL-001, 16-dic): revisión del borrador de T-CONV-2,
  sin congelar y sin correr ningún brazo.** Borrador nuevo `0b1a79b2…` (sustituye a
  `540f624a…`, que queda registrado en él). Añade seis diagnósticos sin letra por corrida
  (existencia con un detector independiente por el signo de χ, monotonía angular y del
  reloj, persistencia del lado de Ep, tensiones completa, cúbica, de trabajo y residual,
  y clasificación de Florencia), dos puertas numéricas que solo llevan a INDETERMINADO
  (acuerdo de detectores y refinamiento del paso) y oráculos previos a congelar en el
  reloj por defecto (sin cruce en los tres δ₀; J = 0 y κ̂ = 0 idénticos al reloj por
  defecto; paso/2 mueve el S final 5.7e-6 como mucho). Pregunta, brazos, mallas,
  ventana y letras no cambian. Congelar exige la aprobación del autor citando el sha256
  nuevo (`docs/t_conv_2_revision_2026-12-16.md`).

- **T-CASC-1, borrador nuevo del 18-dic (opción C ampliada del acta del autor, §2): sha256
  `1fe02631…`, sin congelar y sin correr ninguna ley.** El anterior, `5a277fe0…`, no llegó a aprobarse.
  - **La regla.** La de R6 se copia byte a byte.
  - **Las puertas nuevas.** Solo pueden dar INDETERMINADO. Comprueban la validez de la refinada,
    los mismos colapsos y eventos en el mismo orden, la misma clasificación, los cocientes estables
    a 10⁻⁴ y a dos errores de los bordes de [7, 14], el suelo de ln q̂_k, y la corrida en
    amplitudes frente a la logarítmica donde aquella es utilizable.
  - **Los brazos nuevos.** `amplitudes_lineales` siempre; `convergencia_h4` solo si hay ambigüedad.
    Un cambio de clase da INDETERMINADO.
  - **Requisito para congelar.** El integrador independiente sobre las corridas públicas de R6
    (`scripts/check_t_casc_1_integrator.py`; DOP853 y RK45; sha256 `d1255cfe…`). Reproduce sus S de
    gatillo a ≤ 2.3·10⁻⁶ y su lectura.
  - **El núcleo.** Solo registra `amplitude_floor`. Su salida es idéntica bit a bit a la del núcleo
    de la ronda 2.
  - **R6 rehecha con el λ del canon.** Cinco corridas son idénticas bit a bit; las otras cuatro
    difieren a lo sumo 1.42 ulp, por el entorno de aritmética. Con las puertas nuevas, las letras de
    R6 siguen siendo A, A, A.

  Diferencias y cobertura de los ocho puntos del acta en `docs/t_casc_1_revision_2026-12-18.md`;
  25 tests nuevos con mutantes.

- **T-CASC-1, preparación para congelar sin alterar su carácter ciego (17-dic).** Solo lectura: el
  borrador sigue en sha256 `5a277fe0…` y ninguna ley se ha corrido.
  - **Ceguera.** `scripts/check_t_casc_1_readiness.py` comprueba que no hay corridas ni preinscripción,
    que el borrador se regenera igual y que la ronda 2 de R6 es la congelada. Lo único que falta
    para congelar es la aprobación del autor.
  - **Frente a la revisión del 17-dic de T-CONV-2.** La regla de R6, que T-CASC-1 hereda sin tocar,
    no comprueba la estabilidad de la clasificación en los bordes de [7, 14] ni la validez de la
    corrida refinada, y no hay integrador independiente. Los tests muestran las dos primeras lagunas
    con ejemplos.
  - **Auditoría de R6 (pública).** Las corridas refinadas pasan sus propias puertas, clasifican igual
    y los cocientes quedan a ≥ 19 % de los bordes, con errores ≤ 1.5·10⁻⁶.
  - **Opciones para el autor.** (a) Congelar tal cual; (b) añadir dos puertas que solo dan
    INDETERMINADO, con un sha256 nuevo; (c) un integrador independiente sobre los brazos de R6.

  Documento en `docs/t_casc_1_preparacion_2026-12-17.md`; 5 tests con mutantes.

- **ECV–MCV, opción C (17-dic): cuándo condensa y cuándo evapora la MCV, y qué cambio de signo
  decide el cruce de w = −1. Derivación sin datos y sin ley Q elegida.**
  `cosmology/ecv_mcv_direction.py` deriva la identidad de PR-A de nuevo y la estudia con una
  plantilla de equilibrio detallado, Q = Γ_e·ρ_E·(K − r).
  - **Flujo frente a conversión acumulada.** El cruce de w = −1 lo decide el signo de la conversión
    acumulada (T3). El cambio de signo del flujo es necesario (T4), pero no suficiente (T5).
  - **Sentido del flujo (T7).** En un cero del flujo, r se diluye como la materia. El flujo pasa a
    condensación si d ln K/du < 3 y a evaporación si es mayor. Con K constante, el único cruce
    posible es de fantasma a quintaesencia.
  - **Dependencias (T8).** La tabla cubre K ∝ (1 + z)^p, H^p, R^p y ρ_m^p, y la activación en
    halos. Una evaporación activada en halos solo invierte el flujo medio mientras los halos del
    umbral son raros (ν ≳ 1.5).
  - **Régimen lento (T10) y coste de la evaporación temprana (T11).** La región «el flujo cambia y
    w no cruza» es r_0 < K < K_c. La ECV creada por evaporación crece como (1 + z_ini)^{3/2}.
  - **Lo que no se deriva.** Si condensación y evaporación son un solo proceso y de qué depende K
    quedan para el autor. Cualquier ley que saliera de aquí sería una ronda posterior a R8.

  Documento en `docs/ecv_mcv_direccion_opcion_c_2026-12-17.md`; 11 tests con mutantes; tablas en
  `results/2026-12-17_ecv_mcv_direction/tablas.json`.

- **E8 de H-BRIDGE-001 (H-BRIDGE-001H, 17-dic): el tipo del operador de perturbaciones frente al
  cruce, con dos formalizaciones candidatas y sin cambiar ningún estado.** `core/signature_symbol.py`
  da la rigidez en S de los modos (n, n⊥).
  - **El coeficiente escalar ⟨γ_S⟩/ρ² (B).** Cambia de tipo exactamente en θ = π/4: elíptico,
    degenerado, hiperbólico. Después del cruce tiene una sola dirección temporal, la firma de
    `florencia_rotation`, y cumple el Lema 5.2.
  - **La métrica dual η = diag(+1, −1) en el espacio de campos (A).** Es mixta para todo θ ≠ π/4 y
    viola el Lema 5.2: el repositorio la descarta.
  - **Trayectorias.** Un cruce transitorio abre una ventana hiperbólica que se cierra; uno
    persistente la deja abierta.
  - **Lo que no se deriva.** B queda como identificación candidata, reservada al autor porque toca
    el significado de S y del tiempo.

  Documento en `docs/h_bridge_001h_cambio_de_tipo_2026-12-17.md`; 4 tests con mutantes.

- **E6 de H-BRIDGE-001 (H-BRIDGE-001E, 17-dic): un criterio operativo de dimensión, candidato
  y sin cambiar ningún estado.** `core/operational_dimension.py` calcula la dimensión espectral
  d_s(σ) = 2σ⟨λ⟩_σ de forma exacta. Una estructura tiene d dimensiones si da una meseta
  d_s ≈ d que se ensancha con el número de sitios.
  - **Redes.** Las de 1, 2 y 3 dimensiones lo cumplen; en 3D, hasta 1.5 décadas con 262 144
    sitios.
  - **Espacios finitos de modos.** No lo cumplen. Es el caso de la cascada, que habilita
    amplitudes.
  - **Estados internos binarios.** Dan un pico 0.557·d: cuentan direcciones internas, pero no
    escalan.

  Consecuencia: una dimensión espacial exige un soporte que crezca en número de sitios, lo que
  vincula E6 con E4 y con la D-2. Documento en `docs/h_bridge_001e_dimension_operativa_2026-12-17.md`;
  7 tests con mutantes.

- **H-BRIDGE-001 con la guía del autor (17-dic): subexpedientes A–J y prioridad de E4, E6 y E7.**
  El acta es `docs/decisiones_autor_2026-12-17.md`, sha256 `6e3b1c00…`, con copia idéntica a la
  de la rama de T-CONV-2.
  - **El mapa.** Lleva los diez subexpedientes con sus nombres literales y su correspondencia
    con los eslabones (A→E1, B→E2, C→E3, D→E4, E→E6, F→E5, G→E7, H→E8, I→E9, J→E11). E10 se
    declara fuera: lo cubren la línea observacional y la derivación ECV–MCV de la opción C.
  - **El validador.** Comprueba que A–J son los del acta, que cada eslabón queda cubierto o
    declarado fuera y que las prioridades del autor son eslabones incompletos. Lo prueban cinco
    mutantes nuevos.
  - **El expediente.** Recoge la tabla y el orden de trabajo autorizado: T-CONV-2, integrador,
    este expediente, E6, E8, ECV–MCV y T-CASC-1.

- **H-BRIDGE-001 abierto (17-dic): la cadena de la unidad dual a la
  cosmología como once eslabones comprobables, sin congelar nada ni
  cambiar ningún estado.** Lo autorizó el autor el 16-dic
  (`docs/decisiones_autor_2026-12-16.md`, sha256 `fbc320b4…`; copia
  idéntica a la de las ramas del bloque P0).
  - **El expediente.** `docs/h_bridge_001_expediente.md` recoge la pregunta
    central en la formulación del estudio H-GLOBAL-001, que no se atribuye
    al autor. Propone un criterio candidato de eslabón derivado y el estado
    de cada eslabón. Incluye un programa de trabajo con refutaciones, las
    decisiones D-1 a D-6 y la opción C (literales del registro) con los
    eslabones que condicionan, y los 12 puntos de la revisión cruzada.
  - **El mapa.** `docs/h_bridge_001_mapa.yaml` y su vista generada
    `docs/h_bridge_001_mapa.md` describen once eslabones: dos derivados bajo
    hipótesis (E1 y E2), cinco condicionales, tres incompletos (E4, E6 y
    E7) y uno contrastado (E10, R8).
  - **El candado.** `scripts/check_h_bridge_001.py` valida el mapa frente
    a los registros de hipótesis y de claims y frente al árbol.
    `tests/test_h_bridge_001.py` comprueba que es válido, que la vista no
    diverge y que el validador falla con ocho mutantes. Si una decisión se
    resuelve o una fila cambia de estado, el validador falla hasta que se
    actualice el mapa.

- **PR-A del bloque P0 (H-GLOBAL-001, 16-dic): cierre de R8 en el registro con el
  alcance del autor y diagnósticos posteriores sin letra.**
  - **Registro.** El autor aceptó el 16-dic la propuesta de `update_hypotheses.py`
    para H-DARK-1 con un alcance limitado (`docs/decisiones_autor_2026-12-16.md`,
    §2.2): «excluida» vale solo para la predicción conjunta de R8 y su dominio. La
    fila se divide en 1a (hipótesis ontológica), 1b (mecanismo de contacto), 1c
    (realización Tc+E2) y 1d (predicción de R8); la evidencia se cuenta una vez, en
    1d. La hipótesis general sigue abierta.
  - **Diagnósticos** (`cosmology/r8_diagnostics.py`, `scripts/run_r8_post_hoc.py`,
    `results/2026-12-16_r8_post_hoc/`): T por bloques (el contacto gana en las
    supernovas, +2.64, y pierde en el CMB, −1.32); perfil en ξ (máximo +2.61 en
    ξ ≈ 1.45; distancia nunca menor que 8.70); identidad exacta
    1 + w_ef = (M − M_early)e^{3u}/ρ_DE,ef, de modo que el cruce de w = −1 exige que
    la MCV neta desde z_ini cambie de signo, y el contacto por defecto no lo hace;
    «afueras: entorno» multiplica E2 por 94 y, fuera del dominio (ξ ≈ 4.3), daría
    T = +11.4 dentro de la región, lectura a posteriori sin valor de evidencia;
    potencia 0.22 con ξ = 1 y 0.47 con ξ ≈ 1.45, y una distancia como la de los datos
    en solo el 0.5 % de las réplicas si el contacto fuera la verdad. Hallazgo menor:
    los χ² sin CMB de `07_sensitivity.json` llevan una constante de 1.1387e7 (las
    diferencias no cambian). Nada de esto cambia la letra C.

- **PR-B de H-GLOBAL-001 (16-dic): la Tensión Primordial completa en serie
  de √δ₀, con coeficientes cerrados.** Sin datos y sin letra; ninguna cifra
  publicada cambia.
  - **La serie.** T₀/(c̄δ₀³) = 1 + κ₁√δ₀ + κ₂δ₀ + κ₃δ₀^{3/2} + κ₄δ₀² +
    O(δ₀^{5/2}), por la transformada de Legendre del Basal en el rayo θ:
    κ = +1.36068 / −0.27192 / −0.00243 / −0.22256 con las formas por
    defecto. κ₁ es el de `kappa1_tilt` (errata 2 de la v36); κ₂…κ₄ son
    nuevos. El orden 4 deja 1.1e-4 en δ_H = 0.0554 y explica las cifras del
    borrador de T-CONV-2 (1.073709 / 1.133323 / 1.304339).
  - **El residuo.** χ_fv = (ē/2m̄²)δ₀·[1 + 1.5δ₀ + 6.5δ₀² + O(δ₀³)] en C4:
    el segundo orden se añade a la errata 1.
  - **Las tensiones.** Una tabla separa la ley 3.4, la completa, la
    disponible para el Camino (igual a la completa), la barrera, el trabajo
    de los acoplos que fluyen, la residual y el presupuesto por colapso.
  - **Las dependencias.** Ningún experimento congelado usa la ley donde
    debía usar la completa. El cociente T₀(δ_H)/T₀(0.012) de las
    consecuencias de la ronda 4 de Victoria usa la ley (113.7); con la
    completa es 130.2, y conviene publicar los dos.
  - Ficheros: `core/primordial_tension.py`, `tests/test_primordial_tension.py`
    (12 tests, con mutantes), `scripts/run_primordial_tension.py`,
    `results/2026-12-16_primordial_tension/`,
    `docs/tension_primordial_completa_2026-12-16.md` y la fila
    `tension-primordial-serie-completa`.
  - **Revisión cruzada (17-dic).** Un cálculo independiente busca los dos
    mínimos con findroot a 60 dígitos y deriva numéricamente, sin la
    fórmula de la envolvente (`scripts/check_primordial_tension_mpmath.py`).
    Reproduce κ₁…κ₄ por debajo de 1e-10, el residuo (1.5 y 6.5; el término
    siguiente es 37.5δ₀³) y las tres cifras de T₀.
    `tests/test_primordial_tension_independent.py` compara el resultado
    guardado con las formas cerradas, con un mutante (κ₂ con el signo
    cambiado). El redondeo de κ₂ en la cabecera del módulo pasa de −0.27193
    a −0.27192, el de la tabla. Es el mismo modelo que escribió PR-B: es
    reproducibilidad computacional, no una revisión independiente.

- **R8 corrida con los datos (6-dic), con el consentimiento literal del
  autor: letra C del contacto.**
  - **El consentimiento.** «Procede con la siguiente parte». Respondía al
    mensaje de Claude Code que decía que la siguiente parte era la corrida
    con los datos y que no la ejecutaría sin una petición expresa. Está en
    `docs/consentimiento_autor_corrida_r8.md`, con su custodia.
  - **La corrida.** `python scripts/run_ecv_mcv_conversion.py run` se
    lanzó desde `main` en `dee2af6`, sin cambiar ningún fichero del
    protocolo, y después `analyze`. Los ficheros están en
    `results/2026-11-14_ecv_mcv_conversion/runs/`, y el análisis, en
    `analysis.json` y `analysis.md`.
  - **La letra.** Es C. El contacto Tc+E2 da T = +2.215 con ξ = 1, la cota
    del dominio, y p = 0.0537 con las 20 000 réplicas de la ampliación
    declarada (0.0615 con 2000). No mejora significativamente a Q = 0.
    Pasan las siete puertas del instrumento y las cuatro condiciones
    físicas. La proyección, (w0, wa) = (−0.973, −0.020), queda fuera de la
    región del 95 % (distancia 9.06; ΛCDM, a 11.22). Ningún secundario es
    significativo con Holm.
  - **Lo que no lleva letra.** El ΔBIC frente a Q0 es positivo en todos los
    modelos. Con Union3, el contacto da T = +1.48; Pantheon+ y DES-SN5YR no
    están disponibles. La extensión fuera del dominio y las demás
    configuraciones se publican sin letra. Que algunos brazos de dos
    constantes entren en la región fuera del dominio es una lectura a
    posteriori: usarla exigiría una ronda nueva y no ciega.
  - **Los candados.** Tests nuevos exigen tres cosas:
    - que cada corrida cite la preinscripción congelada y salga de
      `dee2af6`, después de congelar y del consentimiento;
    - que el análisis guardado sea el que dan las reglas congeladas sobre
      las corridas;
    - que los p salgan de las réplicas guardadas.

    Dos mutantes los hacen fallar: una corrida que cita otra preinscripción
    y un p alterado.
  - **Los registros.** La fila `ley-q-catalogo-r8` pasa a
    `resultado-negativo`, el desenlace que declaraba su falsador. En
    H-DARK-1 no cambia ningún estado: `scripts/update_hypotheses.py` propone
    empiria «excluida», y la propuesta espera la decisión del autor.

- **R8 congelada (6-dic), con la aprobación literal del autor y sin leer
  ningún dato.**
  - **La aprobación.** «Apruebo el borrador de R8 con sha256
    0b18178ab8d40ba872e45525a961ccfbb614656d21d209e5108474f83fddc67d para
    congelarlo». Está en `docs/aprobacion_autor_r8.md`, con su custodia: el
    autor la escribió en la sesión de Claude Code porque el fichero que
    intentó guardar en GitHub no llegó.
  - **La congelación.** `python scripts/run_ecv_mcv_conversion.py prereg`
    comprobó la aprobación, el protocolo y lo declarado, escribió
    `results/2026-11-14_ecv_mcv_conversion/preregistration.json` (sha256
    `850d62ee…`), su `.md` y los perfiles (`profiles.json`), y retiró el
    borrador. El commit anterior a la congelación es el de la aprobación.
  - **Los candados.** Rigen los de la preinscripción congelada: un test
    nuevo exige que sea el borrador aprobado, que el protocolo y los perfiles
    no hayan cambiado y que no se pueda volver a congelar.
  - **Los tests y los registros.** Los que leían el borrador leen ahora la
    preinscripción. T-DARK-1 pasa a «preinscrito», con su directorio y su
    sha256, y sin letra mientras no haya corrida.
  - **Lo que falta.** La corrida con los datos es un paso aparte.

- **El vocabulario de estados frente al §24 del manual v0.7, y el control
  nulo de memoria intrínseca enlazado a H-ORIG-T3-001 (petición del autor
  del 5-dic: «Completa el vocabulario con el §24 y enlaza la memoria
  intrínseca»).**
  - **El §24.** `docs/manual_v07_seccion_24.md` copia literalmente la tabla
    de estados que transcribe el informe del Consejo H-REPO-008. El texto
    íntegro del §24 no está en el repositorio.
  - **La correspondencia.** En `docs/hypotheses_registry.yaml`, cada uno de
    los 33 términos del registro lleva su estado del §24 y la relación
    entre los dos: 13 iguales, 5 en que el §24 añade una condición, 1 en que
    el registro añade un matiz, 1 con palabra distinta y 13 sin
    correspondencia automática. Se conserva el vocabulario histórico y
    ningún estado cambia.
  - **La validación.** `scripts/update_hypotheses.py` exige que la
    correspondencia cubra el vocabulario, que cada estado citado sea del §24
    y esté en la transcripción, y que todo estado del §24 tenga término. Los
    tests lo prueban con registros mutados.
  - **Lo que decide el autor.** La vista lista las cinco celdas sin
    correspondencia automática: H-CRON-1 en ontología, H-FLOR-1 en
    matemática, H-ORIG-0 en física y en computación, y H-DARK-2 en física.
  - **La memoria intrínseca.** `experiments/memoria_intrinseca` entra en
    H-ORIG-T3-001 como prueba `T-ORIG-3a-control-nulo`, sin dimensiones,
    sin efectos de letra y sin resultados que leer. Su nota dice lo que
    muestra: la coherencia reducida se pierde, pero vuelve, y no hay
    orientación ni 0D. Dice también lo que no: un colapso irreversible.

- **R8-B: el CMB comprimido de R8 con un factor de primer orden en l_A, en
  un borrador nuevo sin congelar (selección del autor del 5-dic).** El autor
  eligió R8-B («Procede con la opción R8 B»; a Claude Code: «Vuelve a
  realizarlo y procede con la opción r8B»). Las dos frases y su custodia
  están en `docs/seleccion_tecnica_r8_b_2026-12-05.md`, que es fichero del
  protocolo.
  - **El instrumento.** `cosmology/ecv_mcv_inference.py` multiplica la l_A
    calibrada en el ancla por 1 + a_b·Δω_b + a_m·Δω_m,early, con los
    coeficientes de la comprobación de R8-B (a_b = 0.0595548, a_m =
    0.000814305). La corrección se aplica a la materia temprana, la que ve el
    CMB. R y ω_b no cambian.
  - **Lo comprobado.** El instrumento reproduce a 1e-12 la l_A comparada con
    CAMB en los 115 puntos de la comprobación, y la puerta rehecha con él en
    los 74 puntos nuevos da 0.0020σ frente a 0.1σ. El control
    `R8B/first-order-lA` falla con sus tres mutantes: sin el factor, con la
    materia de hoy y con el signo de a_b invertido.
  - **Lo que no cambia.** La comprobación anterior, de 33 puntos, sigue
    publicada con pass = false.
  - **El borrador.** El de R8 se regenera con el guion: cita las dos
    comprobaciones y la selección, el alcance de la validación (consistencia
    numérica con CAMB en ±3σ del ancla, no una validación cosmológica
    independiente) y, entre lo sabido antes de congelar, la validación y los
    100 ensayos sintéticos.
  - **Qué falta.** Nada se congela sin la aprobación del autor que cite su
    nuevo sha256, y nada lee un dato observado.
  - **El guion de impacto.** Ahora fija el factor a 1 para la compresión
    publicada, y reproduce su JSON salvo 2·10⁻¹⁰ en T.

- **Orden de continuación del 5-dic: acciones preparatorias sin congelar,
  alternativas para la puerta del CMB comprimido y el control nulo de
  memoria intrínseca como experimento sin letra.**
  `docs/orden_continuacion_2026-12-05.md` copia literalmente la orden que
  traía el paquete del Consejo, que el autor subió sin texto propio (sha256
  del paquete `e7d8bfef…`). Su redacción técnica no se atribuye al autor.
  Nada se congela, nada se contrasta con datos y ninguna letra se asigna.
  - **Vocabulario (punto 1).** `docs/hypotheses_registry.yaml` separa la
    lista base del 29-nov de sus 14 extensiones, 7 en uso y 7 sin uso. Cada
    extensión lleva las celdas que la usan, y el validador exige que
    coincidan. El §24 del manual v0.7 no está en el repositorio ni en el
    paquete, así que la comparación queda pendiente y no se le atribuye
    ninguna definición. Ningún estado cambia.
  - **CMB comprimido (punto 2).** La comprobación frente a CAMB sigue en
    pass = false (0.1018σ frente a 0.1σ), y el borrador de R8 (`2b9beebd…`)
    y su protocolo no cambian.
    - R8-B añade al factor de l_A un primer orden en ω_b y ω_m, ajustado a
      los 27 puntos publicados. En 74 puntos nuevos de CAMB queda en 0.0020σ
      y pasa. El primer diseño de la validación repetía dos puntos del
      entrenamiento, y se corrigió al detectarlo un test.
    - Para R8-A, 100 ensayos sintéticos: la elección de la compresión mueve
      la T del contacto como mucho 0.0052.
    - Ninguno de los dos lee un dato observado. Los dos esperan la decisión
      del autor (`results/2026-11-14_ecv_mcv_conversion/alternativas_puerta_cmb/`).
  - **T-CASC-1 (punto 3).** La nota de alcance de la ley (iii) va literal
    en el documento del borrador. El JSON y su sha256 (`5a277fe0…`) no
    cambian.
  - **T-CONV-2 (punto 4).** El análisis publica, corrida a corrida, la
    desviación de T₀ respecto de c̄δ₀³ junto a la variación frente al reloj
    por defecto que usa la puerta. El borrador (`540f624a…`) no cambia.
  - **PR-3 (punto 5).** `docs/procedencia_pr3.md` registra que los cuatro
    guiones originales y el cálculo «herencia ḡ» no están. PR-3 no se monta
    hasta tener sus bytes y sus sha256.
  - **Memoria intrínseca (punto 6).** `experiments/memoria_intrinseca/`
    queda fuera de los paquetes instalados y de los registros. Contiene:
    - el módulo del paquete, con una línea en blanco de diferencia;
    - su suite de 56 casos, sin tocar;
    - ocho controles con mutante;
    - la evolución cerrada comprobada frente a exp(−iσH);
    - el JSON publicado, que el guion reproduce (aquí, bit a bit).

    Es una comprobación interna (E8) de un modelo auxiliar: σ no es tiempo
    físico y no se genera ningún soporte 0D.

- **R8, el catálogo de conversión ECV–MCV frente a DESI DR2, DES-Dovekie y el
  CMB comprimido (PR-5 del Plan de pruebas del 29-nov): instrumento y
  preinscripción en borrador, sin congelar ni datos.**
  `docs/decisiones_autor_2026-11-14_r8.md` recoge literalmente las cuatro
  decisiones de R8 del 14-nov: constantes en [0, 1] con extensión sin letra,
  letra por mejora significativa (p < 0.05) y compatibilidad con la región
  conjunta del 95 % de (w0, wa), cierre de perturbaciones que traza los halos,
  y revisión del borrador antes de congelar. `cosmology/ecv_mcv_background.py`
  resuelve el fondo con la energía conservada (cuadratura exacta con el cierre
  plano hoy, comprobada por un integrador independiente). El contacto es
  q = ξ·q_Tc − q_E2, con la evaporación sin constante, y lleva 26 brazos
  secundarios sin duplicados (E4 equivale a no tenerla). El crecimiento lineal
  tiene dos cierres, cada uno con las dos variantes del déficit de ECV.
  `cosmology/ecv_mcv_inference.py` contiene el vector teórico con el CMB
  anclado en el ΛCDM medio de Planck (l_A × 0.99726), la región del w0waCDM,
  la proyección sin datos, el bootstrap paramétrico bajo Q = 0 (sin Wilks) y
  la corrección de Holm. `scripts/run_ecv_mcv_conversion.py` no congela sin
  la aprobación escrita del autor que cite el sha256 del borrador, y no corre
  sin la preinscripción. El borrador
  (`results/2026-11-14_ecv_mcv_conversion/preregistration_draft.md`) va en su
  versión del 3-dic, con la instrucción del autor
  (`docs/instruccion_autor_2026-12-03.md`):
  - rige la decisión 2, y el ΔBIC del plan se publica como diagnóstico
    secundario sin letra;
  - Union3 (en el repositorio, verificado), Pantheon+ (con sus bytes
    verificados) y DES-SN5YR (no ingerido) son sensibilidades sin letra que no
    bloquean el contraste principal;
  - `scripts/check_cmb_compression_camb.py` compara el CMB comprimido con
    CAMB 2.0.5 en 33 puntos. El desajuste no varía con la expansión tardía
    (≤ 0.001σ), pero llega a 0.102σ en l_A en las esquinas ±3σ de ω_b y ω_m,
    por encima de la tolerancia de 0.1σ fijada antes: la comprobación no pasa
    por 0.002σ y queda como punto de revisión.

  Fila `ley-q-catalogo-r8` (experimento-no-ejecutado). Lo escrito el 14-nov se
  perdió con el contenedor antes de subirse y se ha reconstruido; el ensayo
  sintético reproduce las cifras de entonces.

- **Rutas de cruce de la diagonal en borrador (PR-2 del Plan de pruebas del
  29-nov): las cuatro salidas del lema de no-cruce como brazos de una
  preinscripción, sin congelar y sin corridas.** `core/crossing_routes.py`:
  detector del primer cruce de θ = π/4, lectura de Florencia (cambio de
  signo de ρ²·cos 2θ), opciones del reloj S por brazo (a, signo de la parte
  orientada que depende de S con ½μ²χ²; b, J∇C; c, corriente κΣ̇ê_E; d, θ_imp
  como control) y regla de letras: A con una sola escala común a los tres δ₀.
  `scripts/run_crossing_routes.py` escribe el borrador, con el brazo a
  marcado «pendiente de D-4». Hallazgo antes de congelar: con la inclinación
  del canon, el reloj por defecto ya da T₀/c̄δ₀³ = 1.074, 1.133 y 1.304 en la
  rejilla, así que el criterio literal del 10 % impediría la A en dos δ₀.
  Versión del 3-dic, con la instrucción del autor: el criterio compara T₀ con
  el reloj por defecto y la desviación respecto de c̄δ₀³ se publica aparte;
  angular_A = 1 queda fija y la D-4 sigue abierta. La preinscripción solo
  falla cerrado ya por la aprobación del autor, que debe citar el sha256 del
  borrador nuevo. Dos controles nuevos con mutantes. Fila
  `rutas-de-cruce-t-conv-2` (experimento-no-ejecutado).

- **Prueba ciega de λ en borrador (PR-4 del Plan de pruebas del 29-nov):
  la cascada de R6 con pesos de leyes que no contienen el 10, sin congelar y
  sin corridas.** `core/cascade_weight_laws.py`: la Cadena de Álgebras da
  (2, 4, 8, 16), con cocientes nominales 3 y 7/3; la marginalidad del
  séxtico (Prop. H.1) da (6, 4, 2, 0), con V3D a peso cero; la herencia en
  cadena queda pendiente de definición (sale de un cálculo del Proyecto fuera
  del repositorio). `scripts/run_blind_lambda.py` escribe el borrador con la
  regla, las puertas, los brazos y la rejilla de la ronda 2 de R6, leídos de
  su preinscripción congelada (629cf13a…). Su análisis aplica la misma
  función de celda, que da las letras publicadas de R6 sobre sus corridas.
  Expectativa escrita antes: C. Versión del 3-dic, con la instrucción del
  autor (`docs/instruccion_autor_2026-12-03.md`): se congelarán (ii) y (iii),
  con el peso cero de V3D leído C por construcción y sin peso artificial; la
  (i) queda aplazada hasta recuperar su definición original. La preinscripción
  solo falla cerrado ya por la aprobación del autor, que debe citar el sha256
  del borrador nuevo. Dos controles nuevos con mutantes. Fila
  `lambda-ciega-t-casc-1` (experimento-no-ejecutado). R6 queda cerrado con su
  lectura: no deriva λ.

- **Registro de hipótesis con estados por dimensión y un guion que propone
  sin escribir (PR-0a del Plan de pruebas del 29-nov).**
  `docs/hypotheses_registry.yaml`: quince filas, del origen (H-ORIG-0 a
  H-ORIG-3) a la materia y la energía oscuras (H-DARK-1, H-DARK-2), el reloj
  (H-CRON-1) y los expedientes H-ORIG-INT-002, H-ORIG-C4-001 y H-ORIG-T3-001.
  Cada una separa el texto del autor (literal en el repositorio en tres
  filas, externo en dos, pendiente en diez) de la forma técnica, y lleva el
  estado por ontología, matemática, física, computación y empiria con los
  términos del Informe de avances del 29-nov. `scripts/update_hypotheses.py`
  valida el registro y PROPONE lo que piden las letras de
  `results/*/analysis.json`: una letra solo toca las dimensiones declaradas,
  la ontología nunca, y un B o un INDETERMINADO solo deja history. Hoy propone
  dos entradas de history para H-CASC-1 (R6) y ningún cambio de estado. Vista
  `docs/matriz_hipotesis.md` con test de no divergencia. Fila
  `registro-de-hipotesis` (interno). Ningún estado sube.

- **La reflexión dual fija el signo: lema de no-cruce, lema de no
  estacionariedad dual y teoremas de orientación (PR-1 del Plan de pruebas,
  con los añadidos del 30-nov y del 2-dic).** `core/dual_reflection.py`. Si la
  parte impar de V es ≥ 0 del lado de Ep, el mínimo global está en θ ≤ 45° y
  P(Mp) ≥ 1/2: se cumple en 400 potenciales aleatorios propios, y con la
  parte impar de signo cambiado los mínimos pasan al lado de Ep (en el canon,
  de 0° a 90°). Cumplen la hipótesis ½μ²χ², las potencias pares de χ, el
  acoplo −gφ_M²φ_E y el −gδ0²φ_Mφ_E, cuyos ángulos de la revisión de
  H-ORIG-INT-002 se reproducen; la circulación J∇C con C = V no cambia los
  puntos fijos; el armónico ρ⁶cos 6θ no la cumple. ΔE² = Var_s(H₊) + ‖H₋|s⟩‖²
  a 1e-12, y el Basal cuántico en C4 reproduce la tabla del 30-nov
  (⟨χ²⟩ = 0.1278; pendientes 0.997 y 3.000). En equilibrio ⟨X⟩_Θ ≥ 0 con
  H = H₊ − αX; desde el fundamental de H₊ la respuesta lineal es ≥ 0 en todo σ,
  y desde un excitado no. Siete controles nuevos con sus mutantes. Fila
  `no-cruce-y-orientacion-dual` (interno). Comprobación interna (E8): son
  teoremas bajo hipótesis, no un cruce ni una orientación demostrados en la
  física.

- **Regresiones del manual como tests reales, guarda de mutantes y
  precondición del mapa de Victoria (PR-0b del Plan de pruebas del 29-nov).**
  `tests/test_reg_mdr_001.py`: con tensión nula las tres implementaciones de
  la métrica recuperan el fondo (g_tt(0) = −1; N = e^{Φ_ten} = 1; N = r/r̄ = 1),
  y queda registrada la discrepancia D1 de normalización a primer orden
  (1 + ζΦ/(2M_Pl) frente a 1 + Φ). `tests/test_reg_s001_002.py`: el tiempo
  nace en S₁,₀₀₁; s_to_a(1.001) = 1/e y z = e − 1 son convención LEGACY_V32,
  iguales con cualquier S_hoy; las tres lecturas de S₄ quedan escritas y
  ninguna derivada; s_to_a solo se importa desde la lista blanca; las dos
  unidades de S no se suman. `validation/controls.py` registra cada control
  con su objetivo y sus mutantes, y `tests/test_checks_can_fail.py` exige que
  pase con el repositorio, que lo llame y que falle con cada mutante.
  `core.victoria.return_map` falla con A = γR·ē/m̄² ≤ 0, como
  `lydia_exponent`: antes, con ē = −1, devolvía δ negativo sin aviso. Con
  ē = 1 ninguna cifra cambia. Fila `regresiones-manual-y-mutantes` (interno).

## Sin publicar — noviembre de 2026

- **Cascada de habilitación con direcciones latentes (R6 del plan del 11-nov;
  decisiones 4, 5 y 7 del autor del 13-nov): ronda 1 INDETERMINADO por el
  instrumento; ronda 2, con las amplitudes en logaritmo y no ciega, A en los
  tres δ₀.** `docs/decisiones_autor_2026-11-13.md` recoge literalmente las
  decisiones 4, 5, 7 y 8. `core/enabling_cascade.py` añade al Basal completo
  del reloj tres amplitudes q_k (parámetros de orden de modos de
  estructuración emergente; descripción efectiva, no demostración de
  emergencia dimensional) con sectores cuárticos, una compuerta que abre cada
  dirección cuando el tramo anterior ha avanzado θ_g = 0.9, y pesos por la ley
  de escala de un número (con λ = 10: 0.9 %, 9 %, 90 % y 0.1 %). Un solo
  potencial y acoplos fijos: la Monotonía se comprueba paso a paso.
  `core.s_clock.cascade_clock` es el atajo; el reloj por defecto no cambia y,
  sin semilla, el modo reproduce su descenso a 1e-13. El instrumento reproduce
  el juguete de la revisión del 11-nov (gatillos 0.008643 / 0.097822 /
  0.990063, tensión total 93.20, retraso por semilla 1.29 / 1.51 / 1.72). Dos
  precisiones sobre ese oráculo: su tercer gatillo (σ̂ = 1.675) dependía de un
  suelo numérico de su integrador (con la dinámica exacta cae en σ̂ = 3.18, y
  en S el umbral es el mismo), y sus 0.9916 y 0.7924 están leídos una muestra
  tarde (convergidos, 0.99006 y 0.7737). Cribado bajo preinscripción congelada
  (`results/2026-11-13_enabling_cascade`, sha256 9040df79900a…): A si los dos
  cocientes de gatillos caen en [7, 14], con siete puertas y siete controles.
  **Letra global: INDETERMINADO.** En δ₀ = 0.003, A (cocientes 11.295 y
  10.120; todas las puertas y controles superados). En δ₀ = 0.01 falla el
  control de la semilla 1e-9 y en δ₀ = 0.0554 el brazo base no termina. La
  causa es del instrumento: con la inclinación los pesos crecen (W_2 = 361,
  381 y 439 frente a 336 en el juguete) y la semilla de q_2 decae por debajo
  de 4.9e-324, el menor número que el flotante representa, mientras su
  compuerta está cerrada. Lectura a posteriori, sin letra
  (`lectura_a_posteriori.md`): con una fuente continua (suelo de 1e-18) la
  cascada se completa en los tres δ₀ con cocientes 11.24–11.30 y 10.12; y los
  cocientes siguen a λ (la A solo sale para λ entre 7 y 13). **Ronda 2**,
  abierta por el autor el mismo día
  (`docs/decision_autor_2026-11-13_r6_ronda2.md`) con una única modificación
  admitida: integrar y_k = ln q_k, que no agota la semilla
  (`amplitude_representation="log"`; la ruta lineal no cambia). Antes de
  ejecutar se verificaron con juguetes sin inclinación la equivalencia de las
  ecuaciones, la conservación de los estados nulos y la convergencia.
  Preinscripción nueva (`results/2026-11-13_enabling_cascade_round2`, sha256
  629cf13a25d6…) con las reglas, los controles y los brazos de la ronda 1 sin
  tocar. **Letra global: A.** Tres colapsos completos y en orden en los tres
  δ₀, con cocientes 11.295 y 10.120, 11.279 y 10.118, 11.242 y 10.116; las
  siete puertas y los siete controles superados; las 55 celdas terminan. No es
  ciega (sus cocientes ya se conocían por la ronda 1) y no vale como
  confirmación independiente. Fila nueva `cascada-habilitacion-latente`
  (interno). No afirma que λ = 10 esté derivado ni que q_k sea una dimensión
  espacial.

- **Lista de erratas para la v36 (PR R5 del plan del 11-nov), solo
  documentación.** `docs/erratas_v36_lista_2026-11-12.md` reúne las erratas
  del Tratado v35 que la revisión del 10 y 11-nov dejó señaladas y que no
  requieren decisión del autor. No es una fe de erratas: la FE-08-2026 sigue
  vigente y nada de la lista es canon hasta que el autor lo adopte.
  - Cinco sin decisión: el residuo de la Prop. 3.4 dentro de C4, su
    inclinación «subdominante», la hipótesis «con acoplos fijos» del Teo.
    4.5, los dos papeles del Lema 7.3 y el balance del Ap. B.3, que no
    conserva el total.
  - Tres pendientes del informe del 5-nov: el Modo de Memoria (Prop. 10.2)
    evaluado fuera de C4, las dos normalizaciones de β₃ y la frase de A.6
    sobre w frente a la Λ_rel de A.3.
  - Cinco fórmulas atribuidas a los tratados de 2025, con su álgebra
    rehecha, como «pendiente de confirmar la cita»: ninguna es una errata
    hasta entonces.
  - Aparte, lo que espera las decisiones 1, 2 y 3 y lo que señalan otros
    informes sin desarrollarse aquí.

  `tests/test_erratas_v36.py` fija las cifras que el documento da por
  comprobadas en el repositorio. Sin fila nueva en el registro.

- **Positividad por reflexión del propio Camino con difusión (revisión
  profunda del 10-nov, hallazgo 3; PR R4 del plan del 11-nov), comprobación
  interna.** El Camino es de primer orden con difusión; el Teo. 7.1 se prueba
  para una acción de segundo orden. El puente es la acción de
  Onsager–Machlup: el generador de Fokker–Planck simetrizado es H_FP =
  (Θ/G)·a†a ≥ 0, con modo cero e^(−V/2Θ), y su núcleo de transferencia es
  semidefinido positivo. `core/reflection_positivity.py` lo comprueba en el
  corte del polo de masa (δ_H = 0.0554, Θ entre ΔV_b/6 y ΔV_b):
  - autovalor mínimo nulo a 1e-11 y residuo relativo del modo cero de 1e-16;
  - el potencial de sitio es U_FP, no V₀: vale −0.348 / +0.432 / −6.243 en
    falso vacío, barrera y vacío, y con Θ = ΔV_b/6 tiene un pozo junto a los
    tres;
  - la brecha es la tasa de Kramers (cociente 0.94 / 0.91 / 0.93 / 1.09) y va
    como δ₀², no como δ₀;
  - control negativo: con el balance detallado roto la simetrización falla.

  Θ es la D_ent declarada de la nucleación, que nada fija. Vale en una
  dimensión y no es el Teo. 7.1 ni lo sustituye: sobre qué acción se enuncia
  es la decisión 3 del autor. El juguete escalar que ya existía no cambia.
  Fila nueva `rp-camino-onsager-machlup` (interno) y nota en `rp-escalar`,
  que conserva su estatuto.

- **El collado de la cuarta ecuación y el umbral A_c (revisión profunda del
  10-nov, hallazgo 2; PR R2 del plan del 11-nov), comprobación interna sin
  letra.** Con el término angular ½μ²χ², salir de S₀ por el polo de masa y
  llegar junto a la diagonal se excluyen. `core/angular_term.py` da las
  formas cerradas (`results/2026-11-12_angular_saddle/`):
  - los puntos críticos interiores están en los anillos κ₊ y κ₋ con χ = η/μ².
    El de κ₊ es el vacío, a arcsin(t/4A) de la diagonal (el θ* del registro);
    el de κ₋ es el collado, que existe si A ≥ A_c = (t/4)·√(2κ₊/κ₋) = 0.098 /
    0.178 / 0.419 para δ₀ = 0.003 / 0.01 / 0.0554;
  - con A = 1 el collado está a 0.069 / 0.126 / 0.301 rad de la diagonal y
    la barrera del rayo del polo es 2.58 / 2.34 / 1.78 veces la suya;
  - con salida por el polo (A ≤ A_c) el vacío queda a 0.2735 rad (15.7°) o
    más de la diagonal, sea cual sea δ₀;
  - corrida de consistencia con `theta_nuc` en el collado: de la rotación
    desde el polo queda el último 5.6 / 10.6 / 27.9 %. Con A = 0.8·A_c el
    descenso desde el polo acaba a 0.3444 rad de la diagonal.

  El rayo declarado del reloj sigue siendo θ = 0 y las cifras del 23-oct no
  cambian: valen como descenso desde ese rayo. Qué mitad de la Prop. 3.5 se
  conserva es la decisión 2 del autor. Fila nueva `cuarta-ecuacion-collado`
  (interno) y nota en `cuarta-ecuacion-termino-angular`, que conserva su
  estatuto.

- **El Cruce de Victoria del estado ocupado es un retorno (revisión profunda
  del 10-nov, hallazgo 1; PR R3 del plan del 11-nov), comprobación interna.**
  Con un solo Potencial Basal séxtico, la espinodal D = 0 no dispara un
  colapso hacia fuera: destruye el vacío exterior y devuelve el campo al
  origen. `core/decade.py` lo expone con forma cerrada:
  - `outer_vacuum_energy(r)` = −t(r), con r = B²/(4C₀M₀²) y t(r) = r^(3/2)/3
    − √r/2 + (r − 1)^(3/2)/3. t(9/4) = c̄ = 0.840847, t(4/3) = 0 y t(1) =
    −1/6: en D = 0 el vacío ocupado vale +E₀/6, por encima del origen;
  - `retension_cost(r0, camino)`: llegar a D = 0 desde el estado que dejó la
    salida de S₀ cuesta 1.198 / 1.669 / 1.132·T₀ si solo baja B, solo sube
    M₀² o solo sube C₀. Siempre más de una Tensión Primordial;
  - `adiabatic_B_ramp()`: bajando B despacio con el campo en el vacío
    ocupado, V/E₀ sube de −0.8408 a +0.1678 y el campo cae a ρ = 0.

  El docstring del modo emergente del reloj S dice ahora que el evento D = 0
  del estado ocupado es un retorno. El comportamiento del reloj no cambia y
  la decisión C del 22-sep sigue declarada tal cual. No elige dónde vive el
  Cruce de Victoria: es la decisión 1 del autor. Fila nueva
  `cruce-victoria-retorno` (interno) y nota en `decada-discriminante`, que
  conserva su estatuto.

- **Residuo del falso vacío dentro del dominio físico C4 (revisión profunda
  del 10-nov, hallazgo 4; PR R1 del plan del 11-nov), comprobación interna.**
  La Prop. 3.4 y `core.basal.chi_residue` dan ⟨χ⟩ ≃ (ē/m̄²)·δ₀. Ese es el
  mínimo sin restringir, que cae en φ_E < 0. Dentro del dominio físico C4
  (el primer cuadrante del Plano Dual) el falso vacío está sobre la frontera
  φ_E = 0 y el residuo es la mitad, (ē/2m̄²)·δ₀:
  - `core.basal.chi_residue_c4` da el valor de C4. `chi_residue` conserva su
    valor, y su docstring dice ahora que es el mínimo sin restringir;
  - la comprobación `chi_residue_3_4` del reloj S compara el falso vacío que
    mide con el valor de C4 y la pasa: cociente 1.005 / 1.016 / 1.113 en δ₀ =
    0.003 / 0.01 / 0.0554, con tolerancia 3·δ₀. Antes publicaba los dos
    números juntos sin compararlos;
  - el estado entregado lleva también `chi_residue_c4`;
  - el mínimo sin restringir solo existe por debajo de δ₀ = 0.0514, la mitad
    del δ₀ máximo de C4: en δ_H = 0.0554 no existe.

  Ninguna cifra publicada se mueve y el comportamiento por defecto del reloj
  no cambia. Es una errata de factor 2 propuesta para la v36, no un resultado
  físico. Fila nueva `residuo-falso-vacio-c4` (interno).

## Sin publicar — octubre de 2026

- **Todas las posibilidades del brazo de dos sentidos, con sus consecuencias
  para la ontología (24-oct, decisión del autor y PR-65 del documento vivo),
  sin datos ni letra.** `cosmology/halo_exchange.py` suma cada ley por halo
  sobre la función de masa de Sheth–Tormen, solo donde la burbuja toca
  océano libre (porosidad e^(−N_b)), y combina cada atrapamiento (T1, T2,
  T3, T4, Tc y barrido con condensación) con cada escape (E1, E2, E3, E4).
  Son 24 combinaciones (`results/2026-10-24_halo_exchange/`):
  - con el modelo del documento se reproduce su tabla de Δ (5·10⁻⁵);
  - de cada combinación se publican sus consecuencias, Δ en una rejilla de
    constantes, su equilibrio, los signos que alcanza y cuándo actúa;
  - hay dos consecuencias que la integración desde z = 6 ocultaba. E3
    literal vaciaría la materia de la edad oscura (un 30 % en z = 20 desde el
    CMB con ξ_e = 0.3). Las afueras del entorno tienen un equilibrio que se
    mueve con z;
  - con la ley de borde completa, el barrido se alimenta también del
    contacto: +0.070 frente a la suma simple del documento, +0.0625.

  Ninguna cifra elige la ley; la letra es de la preinscripción del ajuste del
  fondo. Fila nueva `brazo-dos-sentidos-todas-las-posibilidades` (condicional).

- **Intercambio de masa en el borde de ECV (24-oct, documento vivo del autor,
  PR-64), sin letra.** `dynamics/ecv_exchange.py` da la ley de borde por
  halo: barrido autoalimentado, y condensación y evaporación de
  Hertz–Knudsen o de Onsager lineal. En el código gravotérmico, la capa del
  borde gana o pierde masa con ella, con todas sus combinaciones en el borde
  (decisión del autor del 24-oct sobre el brazo de dos sentidos). Masa y
  energía cierran (`results/2026-10-24_gravothermal_exchange/`):
  - con el NFW prolongado se reproducen las tasas del documento (evaporación
    0.051·H; neto +0.21·H con ξ = 1 y +0.08·H con ξ = 0.5 para c = 10);
  - con la fuerza de la ECV, la capa del borde del propio código es más densa
    y más caliente: ξ_eq = 0.33 y evaporación 0.10·H. La decisión 6 del
    documento mezcla las dos afueras;
  - en el halo del autor, t_c cambia entre −2.0 % (barrido y evaporación) y
    +3.0 % (brazo A con ξ = 1, 3.7 veces la masa), y los cambios convergen.

  Fila nueva `intercambio-masa-borde-ecv` (condicional).

- **La fuerza de la ECV en el código gravotérmico y la pared en R₀ (24-oct,
  documento vivo del autor, PR-63), sin letra.** El equilibrio hidrostático
  suma la repulsión de la ECV, con masa efectiva m − (2/3)·q_E·r³, y la pared
  puede seguir al R₀ de la masa del propio código (`ecv_config`). Con q_E = 0
  el código es el de #61. Resultados (`results/2026-10-24_gravothermal_ecv/`):
  - t_c baja un 7.6 / 2.9 / 1.5 / 1.0 % para c = 5 / 10 / 15 / 20, las cifras
    del documento, y el cambio no depende de la resolución;
  - la comprobación de resolución del documento (duplicar las capas mueve t_c
    menos de 10⁻³) no pasa con 150 capas (6.5·10⁻³) y pasa con 600 (4·10⁻⁴);
  - una pared más allá de R₀ falla cerrado; la fuerza neta en la pared es nula.

  Fila nueva `gravotermico-fuerza-ecv-borde-libre` (condicional).

- **Radio de aceleración nula de la ECV, el borde estático (24-oct, documento
  vivo del autor, PR-62), sin datos.** Con la gravedad del bloque, la ECV
  repele, y la aceleración neta junto a un halo se anula en
  R₀ = (3M/8πρ_E)^(1/3), la cima de la barrera entre el halo y el océano
  (`dynamics/ecv_border.py`). Identidades exactas:
  - la ECV dentro de R₀ es M/2;
  - R₀/r200 = (100·E²(z)/Ω_Λ)^(1/3) para todas las masas: 5.27 hoy y 7.76
    en z = 1;
  - con toda la materia en burbujas, estas llenarían el espacio en
    z_acc = 0.632.

  El R₀ autoconsistente del NFW prolongado es 37.0 / 68.3 / 99.0 / 129.4 r_s
  para c = 5 / 10 / 15 / 20. Su uso como borde es la decisión 1 del autor.
  Fila nueva `radio-aceleracion-nula-ecv` (condicional).

- **Código gravotérmico 1D de la MCV (c) con borde de ECV, sin letra (24-oct,
  bloque P1 del autor; borde definido por el autor el 24-oct).**
  `dynamics/gravothermal.py` trata la MCV de un halo aislado como fluido
  conductivo con autointercambio: σ_x/m constante, regímenes SMFP y LMFP,
  conducción implícita y relajación hidrostática. El borde de ECV es una
  pared en r_b con dos brazos, cerrado e intercambio térmico. El autor lo
  define como «el punto de intercambio entre la burbuja de MCV y la ECV fuera
  de la influencia del punto gravitacional y térmico», y que esté fuera de la
  influencia se comprueba en cada corrida. Resultados de
  `scripts/run_gravothermal.py` (`results/2026-10-24_gravothermal/`):
  - C·σ̂·t_c = 151.9, frente a los 150 de Essig et al. (2019). Queda dentro
    de la banda [120, 180] declarada antes de correr y es universal en el
    régimen LMFP;
  - la pendiente autosemejante lejos del núcleo es −2.18 (Balberg et al.
    2002: −2.19);
  - duplicar el borde mueve t_c 7.6·10⁻⁵ con el borde en 100 r_s y un 5.3 %
    con el borde en r200 de un halo con c = 10 (10 r_s), donde además llega
    flujo. El primer borde fuera de la influencia de la serie está en 80 r_s.

  El intercambio de masa con la ECV no está implementado. Fila nueva
  `gravotermico-1d-borde-ecv` (interno).

- **Cuarta ecuación, brazo «término angular», en el reloj y sin letra (23-oct,
  bloque P1 del autor).** `ClockConfig.angular_A` añade V_ang = ½μ²χ², con
  μ² = 4A(c̄/κ₊)δ₀², como cierre declarado junto a los dos del vacío 2D.
  Por defecto está apagado y nada cambia. T₀ y ρ₊ pasan a ser los del
  paisaje completo. `scripts/run_angular_term.py` barre A en la ventana
  [t/4, 1 + t/√2] para δ₀ ∈ {0.003, 0.01, 0.0554}, con 30 celdas
  (`results/2026-10-23_angular_term/`):
  - ninguna cruza la diagonal, θ es monótona en todas y todos los
    descensos terminan;
  - con A = 1 reproduce las cifras del autor: θ* = 0.759 / 0.737 / 0.672
    y S con medio giro 0.73 / 0.75 / 0.80;
  - el borde superior exacto de la ventana es un 7 % mayor que su primer
    orden 1 + t/√2.

  La Prop. 3.5 es la decisión 2 del autor. Fila nueva
  `cuarta-ecuacion-termino-angular` (interno).

- **Candidato 3 del cribado de β, «sentido del flujo»: C en los dos
  sub-brazos (23-oct, bloque P1 del autor; preinscripción congelada antes de
  correr).** Las β canónicas del reloj se recorren hacia el UV (τ < 0) en el
  flujo de acoplos, autónomo en S, hasta tres cruces D = 0 o S·|τ| = 50,
  con δ₀ ∈ {0.003, 0.01, 0.0554} (`core/beta_candidate3.py`,
  `scripts/run_beta_candidate3.py`, `results/2026-10-23_beta_candidate3/`).
  - Sin escalón del potencial: un cruce (s ≈ 0.18) y después M₀² diverge.
  - Con escalón: tres cruces con cocientes 1.41–1.44 y 1.15–1.16, fuera de
    [3, 30].
  - La variante cuártica mueve los cocientes un 3–5 % (puerta superada).
  - El criterio (i) integral de PR-6 se cumple en las seis celdas; con el
    escalón también se cumple (ii). La fila `decada-discriminante` recibe
    una frase fechada.

  Ninguna letra decide λ ni el sentido del flujo (decisión 1 del autor). La
  preinscripción del frente 2 no se toca. Fila nueva
  `beta-candidato3-sentido-flujo` (resultado-negativo).

- **Umbrales de pérdida de dimensión del Maestro: hueco declarado con test
  (23-oct, bloque P1 del autor; sin corridas del interior).**
  `core/retraction_thresholds.py` y `tests/test_retraction_thresholds.py`
  reproducen las tres incoherencias del guion p1_comprobaciones.py:
  - orden: la ec. (708) exige T_crit decrecientes y el Cuadro 19 las da
    crecientes;
  - valores: la ec. (709) con los VEV del Cuadro 32 da 0–0.38 en los tres
    primeros tramos con cualquier asignación de índices (también leyendo
    v_n en lugar de v_n²), donde el Cuadro 19 pone 10⁻³, 0.002 y 0.9;
  - época: la ec. (699) con Ω_m = 0.315 da T_eff(hoy) = −0.370 y el umbral
    10⁻³ de S_mx en z = 0.2964 (hace 3.5 Gyr), contra la ec. (556).

  Sin letra: la lectura del lapso pone el giro del Cuadro 19 literal en
  r = 10 r_s. Fila nueva `umbrales-retraccion-maestro` (hueco-declarado).
  El interior espera a las decisiones 3–5 del autor.

- **MCV-b: la MCV (c) en Sculptor, preinscrita antes de los bytes (23-oct,
  bloque P0 del autor).** El perfil σ_los(R) binado con PR-W se compara con
  el Jeans isotermo con autointercambio de la MCV (c), con las estrellas de
  Plummer (Υ⋆ ∈ {1, 2, 3}) en el potencial y σ_x/m global
  (`dynamics/mcv_sculptor.py`, `scripts/run_mcv_sculptor.py`).
  - La envoltura (M200, c) es de molestia: c200 de Dutton y Macciò 2014,
    con previas declaradas.
  - Banco de 13 275 modelos con todas las ramas del empalme, congelado con
    su sha256 antes de los bytes.
  - `jeans_match(prefilter=True)`, opcional: sin diferencias frente a la
    búsqueda exhaustiva dentro del dominio en 240 puntos al azar.
  - Letras A/B/C/INDETERMINADO del autor; «cabe» es una prueba χ² al 5 %.
  - Expectativa E13: A con σ_x/m pequeño.
  - Reproduce sin letra el dato previo del autor: 2.02×10⁷ M☉ con
    σ_x/m = 0.3.

  Fila nueva `sculptor-mcv-c` (preinscrito). La preinscripción de la ley
  local no se toca: las dos corren el mismo día.

- **PR-W: binning de Walker et al. 2009 y anexo congelado antes de los bytes
  (23-oct, bloque P0 del autor; sin bytes).** El stub «binning no
  implementado» de `scripts/run_sculptor_profile.py` se sustituye por el
  binning de la regla congelada de «perfil σ_los(R) de Sculptor»
  (`dynamics/walker_binning.py`):
  - el esquema se lee de la descripción byte a byte del ReadMe de CDS, y
    toda ambigüedad en los papeles (posición, velocidad heliocéntrica y su
    error, probabilidad de pertenencia) falla cerrado como «esquema no
    confirmado»;
  - las épocas repetidas se combinan en una fila por estrella (mismo
    identificador o < 1″);
  - bins de igual número ⌊N/150 + ½⌋ en R ≤ 1 kpc, con σ = √(s² − ⟨e²⟩)
    y σ_err = σ/√(2N);
  - letras con el orden puertas → C → B → A → INDETERMINADO.

  El anexo (`results/2026-09-21_sculptor_profile/binning_annex.json`,
  sha256 2a067315…) se congeló en un commit posterior al generador, con
  walker2009 sin manifest ni bytes. Fija lo que la regla no fijaba:
  - el centro J2000 y D = 79 kpc (la distancia de R_half = 260 pc), ambos
    con verificación del autor pendiente antes de los bytes;
  - R_bin = mediana y el reparto del resto;
  - las puertas de reproducción de la predicción y del centroide;
  - lo que se publica sin letra: la columna newtoniana y D = 75 y 83 kpc.

  La preinscripción (sha256 604f9c25…) no se toca.
  `scripts/download_data.py` pasa de «walker09» (un TSV de VizieR en
  `data/dsph`) a «walker2009» con los ficheros de `data/sources.yaml`:
  ReadMe y table2–5.dat de cdsarc en `data/raw/walker2009`, con el
  manifest de la capa de datos en SCHEMA_UNVERIFIED. El modo `schema`
  prepara el schema_report del día de los bytes.

- **MCV (c), módulo de equilibrio (23-oct, bloque P0 del autor, MCV-a; sin
  datos).** Por decisión del autor, la materia oscura de los halos es la
  MCV: energía sellada atrapada en los pozos, en equilibrio por
  autointercambio e intercambio con la ECV. La fuerza local +c²∇ε_c(ρ_m)
  de la Cor. 11.3(c) deja de ser la MCV. `dynamics/mcv_equilibrium.py`
  contiene:
  - envoltura NFW;
  - núcleo isotermo con bariones de Plummer y la ECV (−2ρ_E) en el
    potencial;
  - r₁ por la tasa de autointercambio con ⟨v_rel⟩ = 4σ/√π;
  - empalme de Kaplinghat, Tulin y Yu que devuelve todas las ramas («con
    núcleo» y «densas»);
  - r_c, t_c de Essig et al. y la cúspide junto a un agujero negro de
    Shapiro y Paschalidis.

  Reproduce las cifras de referencia del autor: σ₀ = 10.99 km/s, ρ₀ =
  0.0693 M☉/pc³, r₁ = 0.878 kpc y r_c = 0.408 kpc para 1e9 M☉ (c = 15,
  σ_x/m = 2 cm²/g); t_c = 44.9 Gyr para 1e12 M☉ (c = 10, σ_x/m = 10
  cm²/g). Las ramas coinciden con una solución autosemejante independiente
  (`tests/test_mcv_equilibrium.py`). Fila nueva `mcv-equilibrio-c`
  (condicional); `contenido-materia-lectura-operativa` registra que la
  lectura fuerte ya tiene módulo. Vistas regeneradas (77 claims).

- **Lecturas a posteriori de las rondas 3 y 3b, sin letra y sin corridas
  (decisiones del autor del 18-oct sobre #51–#53).** Tres decisiones:
  - la ronda 4 del halo no se corre;
  - para medir (q = 1.5, n = 4), un k_c por celda elegido con una regla de
    banda nueva;
  - la fila `criterio-cronos-jeans` no cambia de estatus.

  En `validation/qualification.py`, para preinscripciones nuevas y sin
  efecto retroactivo: `band_growth_rate`, `window_close_time`,
  `band_rule_cell` (excluida si γ_banda·t_cierre > ln(A_nl/(10·A_suelo))),
  `admissible_k_cut`, `sheet_cell_excluded_at_close` (la regla UV de #46
  con el cierre de la ventana) y `assert_letters_reachable` (candado de
  letras). La cualificación por réplica queda escrita como regla del
  programa para el código dinámico de la MCV.

  `scripts/lecturas_rondas3_3b.py` porta los guiones del autor y escribe
  `results/2026-10-18_lecturas_rondas3_3b/` con las mismas cifras:
  - la regla marca exactamente (1.2, 4), (1.5, 4), (2.0, 4) y (2.0, 8);
  - n_c admisible 21 / 19 / 19 / 44;
  - sin esas dos celdas de la ronda 3, las otras nueve cumplen los
    criterios de A;
  - halo, L1–L6: el saturante responde a una fuerza añadida; ningún
    punto viable es inestable en la zona resuelta; t_weak no es un hito
    común; η_E ordena al revés que la puerta global; el newtoniano
    respira; firma UV a A_S.

  Fila nueva `lecturas-rondas3-3b` y frases fechadas en
  `criterio-cronos-jeans` (robustez, cobertura, alcance),
  `criterio-cronos-jeans-ronda3b`, `cualificacion-laminas-e8q` (los dos
  huecos de la regla de #46) y `halo-capas-ronda3`. Nota I §3.41; tests
  `tests/test_band_rule.py` y `tests/test_lecturas_rondas3_3b.py`; vistas
  regeneradas (76 claims).

- **Frente 5 (b), ronda 3 del halo (segunda ejecución, 18-oct, PR-5):
  desenlace INDETERMINADO bajo la regla congelada** (sha256 de la
  preinscripción `6fba6b53d929…`, congelada el 30-sep). La primera
  ejecución se perdió con el contenedor. La declaración previa a la
  segunda declaró, sin tocar la regla, dos defectos: D1, A inalcanzable
  por construcción, y D2, las cuatro salidas a 0.05·A_S no cualificadas.
  También anunció una tabla por celda sin letra, cuyo código
  (`scripts/run_halo_round3.py cells`) se confirmó antes de que
  terminara ninguna corrida. Resultado de las 17 corridas:
  - La puerta de energía falla en los cinco brazos de la clase
    0.05·A_Sculptor: |ΔE_self/E| de 1.4e-3 a 7.9e-2, frente a la puerta
    8.3e-4.
  - El barrido a 0.05·A_S solo tiene dos salidas de cuatro; ε_soft = 0.2
    y 0.1 agotan la pared en 40.0 y 10.4 Myr.
  - Las demás puertas se cumplen: estacionariedad 0.029 dex y control de
    N a A_S 0.93.

  Sin letra (E13):
  - A_Sculptor: t_weak = 2.932 / 0.599 / 0.076 / 0.0106 Myr en ε_soft =
    0.2 / 0.1 / 0.05 / 0.025, con p = 2.73 y r² = 0.997.
  - Serie ds: 1.172 / 0.599 / 0.136 Myr, decreciente al refinar.
  - Control saturante: «sub» no sale y converge con ds (0.015 dex);
    «above» no sale (D1) y acaba con M(<0.4) = 7.61e7 frente a 5.69e7 del
    newtoniano.
  - Tabla por celda: 1 configuración de 17 con celda cualificada.

  Fila nueva `halo-capas-ronda3`; Nota I §3.38; artefacto
  `results/2026-09-28_halo_round3/` (corridas, análisis, tabla por celda,
  registro de ejecución). Candado `tests/test_halo_round3_lock.py`.

  **Errata del 18-oct (revisión del autor):** la letra B también era
  inalcanzable por construcción. «sub» tiene ε_max = 5.41e-9 < 1e-3 y no
  puede salir del régimen débil, así que bajo `6fba6b53` solo eran
  alcanzables C e INDETERMINADO. La errata va fechada en la Nota I §3.38 y
  en la fila; la declaración previa no se edita. El falsador de la fila se
  reescribe: contracción de M(<r_u) frente al newtoniano de la misma
  celda, con condiciones iniciales en equilibrio Newton + Cronos. La
  ronda 4 no se corre.

- **Test del criterio de Cronos–Jeans, ronda 3b (18-oct, revisión del
  autor del 30-sep): q = 1.5, desenlace INDETERMINADO bajo la regla
  congelada.** Adenda de cualificación E8-Q en q = 1.5 (perfil `q1p5` de
  `scripts/qualify_sheets.py`; sha256 `1a3283f3d200…`; γ_UV 50.1 / 43.5,
  t_uv_nonlinear 0.632 / 0.723, ninguna celda excluida). Preinscripción
  (sha256 `d0c16affe650…`) congelada antes de toda corrida, con el
  instrumento, las tolerancias y las puertas de la ronda 3. La puerta de
  fase lineal falla en (q = 1.5, n = 4): r² = 0.932 < 0.98. Las otras tres
  celdas quedan a −0.1 / −0.3 / −1.5 % de la predicción del instrumento
  (r² = 1.0000) y el control de haces a 0.01 %. Diagnóstico a posteriori
  sin letra (`scripts/run_cj_round3b.py diagnose`): la puerta UV solo mide
  k ≥ k_c, pero con q·W(k) > 1 crecen también los modos n ≤ 88, por debajo
  de k_c. Esa banda supera 1e-2 en t = 0.254 y la ventana de n = 4 cierra
  en t = 0.294 con la banda en 0.11. Matiz con el mismo peso: en la ronda 3,
  (q = 1.2, n = 4) y (q = 2.0, n = 8) cerraron su ventana con esa banda en
  2.0e-2 y 1.3e-2. Sus tasas no se movieron (+0.9 %, −0.15 %) y la letra A
  no cambia, pero la cobertura de su puerta queda declarada incompleta.
  Fila nueva `criterio-cronos-jeans-ronda3b`; matiz fechado en
  `criterio-cronos-jeans-ronda3` y `criterio-cronos-jeans`; Nota I §3.39;
  artefactos `results/2026-10-18_qualification_sheets_q1p5/` y
  `results/2026-10-18_cj_criterion_round3b_q1p5/`. Qué cambiar en el
  instrumento lo decide el autor.

- **Cribado de β: criterio (i) en forma integral y candidato 2 excluido por
  derivación (18-oct, revisión del autor del 30-sep).**
  `core.beta_candidates.integral_criterion` escribe el criterio (i) como
  número: I(S) = ln R(S) − ln R(S₀), con R = B²/(4C₀M₀²), debe llegar a
  −ln R(S₀) (−0.811 con las formas por defecto) antes de M₀² = 0. Se
  publican la fracción alcanzada y los S de T₀ = 0 (R = 4/3), D = 0 (R = 1)
  y M₀² = 0; el candidato 1 conserva su criterio congelado.
  `core/beta_one_loop.py` deriva las β a un lazo (LPA) del séxtico O(N) en
  dimensión d en dos esquemas declarados. Wetterich con regulador de Litim
  reproduce 3λ²/(16π²) en d = 4; Polchinski con N = 2 y sin escala es el
  flujo canónico del reloj. R es invariante bajo toda reescala, así que d
  no entra en su flujo instantáneo. Teorema de signo: con B, C₀ > 0, R solo
  crece si R > R_c(N) = (13N + 74)/(12(N + 2)) (Wetterich; N = 2: 25/12) o
  si R > (N + 4)/(N + 2) con M₀² > 0 (Polchinski). Con las formas por
  defecto (R₀ = 9/4) y el campo del reloj (N = 2) el candidato 2 no puede
  producir D = 0 en ninguna d; 24 flujos de verificación llegan a M₀² = 0 con
  R creciente. El candidato 1, re-corrido en su ventana con el criterio
  nuevo, tampoco baja R (informativo; su letra no cambia). Fila nueva
  `beta-un-lazo-sextico` (interno); `decada-discriminante` y
  `beta-extra-cribado` lo registran; Nota I §3.40; artefacto
  `results/2026-10-18_beta_one_loop_sextic/`. Sin letra sobre λ.

- **Diccionario: Φ_ten del fondo derivado por la Def. 6.4, un solo hueco
  post-Florencia, y matriz compacta de claims en español e inglés (18-oct,
  revisión del autor del 30-sep).** La Ley de Cronos da N = r/r̄; en el fondo
  homogéneo r = r̄ en todo punto, luego N ≡ 1 y Φ_ten = 0 exactamente. El
  reloj S lo calcula ahora así (`phi_ten_background`, `lapse_ley_de_cronos`,
  `phi_ten_from_lapse`) en lugar de declararlo como normalización; el valor
  entregado no cambia (0). Fila nueva `phi-ten-fondo-ley-cronos` (interno).
  La tabla de puentes separa Φ_ten en fondo (derivado) y perturbaciones
  (condicional, canal Atlas), y marca S_post y C(S) como un solo hueco
  («ecuación 4»; la ecuación 4 sigue sin ejecutarse). La nota de C(S) cita
  el cribado de β: κ no ganó estatuto. Recuento: derivado 2, condicional 3,
  calibrado 6, convencional 2, ausente 2, con un solo hueco distinto.
  `scripts/make_claim_matrix.py` genera `docs/matriz_claims.md` y
  `docs/claim_matrix_en.md` desde el registro y los puentes: matriz por
  categoría, puentes y falsadores; la edición inglesa traduce el marco y el
  vocabulario de estatutos y cita en español los textos de cada fila. Tests
  de no divergencia, de cobertura de filas, de fallo cerrado y de lenguaje
  del marco. README actualizado.

- **Regla de puertas por celda (18-oct, revisión del autor del 30-sep a #46)**,
  para las preinscripciones nuevas y no retroactiva: la ronda 3 del halo se
  congeló el 30-sep con la regla por clase y la conserva. En
  `validation/qualification.py`, la puerta de energía de una celda es ≥ 3 ×
  el suelo de la misma celda (brazo, N, ds, ε_soft, rango), evaluado en
  t_weak para los brazos de Cronos (`assert_cell_gate_attainable`). El
  presupuesto de pared se declara por celda (`assert_wall_budget_attainable`)
  y la estacionariedad newtoniana se exige por celda
  (`assert_cell_stationarity_attainable`). Todo falla cerrado si ninguna
  corrida de la celda llega al instante de evaluación; `cell_report` da el
  diagnóstico sin fallar. Sobre la cualificación de capas del 28-sep, la regla
  cualifica 1 de las 17 configuraciones de la ronda 3 (el control de N a
  A_Sculptor): una ronda 4 necesita antes una cualificación en sus propias
  celdas. Erratas: el ε_c máximo a 0.05·A_Sculptor en esa cualificación es
  4.6e-4, no 4.9e-4 (Nota I §3.36 y fila `cualificacion-capas-e8q`). Nota I
  §3.36, adenda del 18-oct; tests nuevos, incluidos los que fijan la
  consecuencia sobre el artefacto congelado.

- **Criterio de Cronos–Jeans: r_min como argumento (18-oct, revisión del autor del
  30-sep).** `dynamics.cronos_jeans.nfw_jeans_table` busca r_CJ en
  [r_min, 5] kpc con r_min = ε_soft/10 por defecto (0.01 kpc con el suavizado
  de producción de 0.1 kpc) o el `r_min_kpc` dado, y publica la horquilla
  (`r_search_kpc`, `r_min_rule`). Si q ≤ 1 ya en r_min devuelve None, nunca un
  valor extrapolado. Antes la horquilla empezaba en 0.2 kpc para la amplitud
  principal y en 0.02 kpc para las fracciones. Con la nueva, r_CJ(10⁻⁴·A_S) =
  0.0115 kpc reproduce el valor del autor (0.011), que la adenda del informe
  integral daba como no reproducible; r_CJ(A_S) = 0.709 kpc no cambia. Nota
  fechada en el informe integral §18; tests nuevos.

## Sin publicar — septiembre de 2026

- **Test del criterio de Cronos–Jeans, ronda 3 (30-sep, PR-4): desenlace A
  bajo la regla congelada** (sha256 de la preinscripción `ae9abba01c26…`,
  congelada tras fusionar PR-3 y antes de toda corrida). Instrumento de la
  ronda 2 (ng 512, 1024 haces, retículo exacto, modo propio sembrado) con
  filtro declarado k_c = ½ k_Nyquist, predicción del instrumento
  γ_cin(q·W(k)), T acotado por t_uv_nonlinear y la celda (q = 2, n = 4)
  excluida a priori por la cualificación de láminas; tolerancias idénticas
  a las rondas 1–2 más las puertas uv_controlled (uv_rms < 1e-2 hasta el
  cierre de la ventana) y filter_declared. Once celdas + control de haces:
  q = 0.8 estable (4/4); q = 1.2 γ/k = 0.1498 / 0.1462 / 0.1376 / 0.1034
  frente a 0.1485 / 0.1465 / 0.1384 / 0.1062 (dispersión 3.6 %); q = 2.0
  0.6080 / 0.5978 / 0.5560 frente a 0.6089 / 0.5994 / 0.5619 (n = 8 / 16 /
  32; dispersión 0.9 %); r² ≥ 0.9998; UV en ventana ≤ 1e-3; haces 0.04 %.
  Consecuencia congelada: la fila `criterio-cronos-jeans` pasa a «derivado
  y confirmado por el test numérico» (comprobación interna E8, no
  demostración física; E13: A era el desenlace esperado). Nada sobre
  datos, A_Sculptor, el halo ni la validez física de la ley. Fila nueva
  `criterio-cronos-jeans-ronda3`; Nota I §3.37; artefacto
  `results/2026-09-28_cj_criterion_round3/` (12 corridas).

- **Cualificación de instrumentos E8-Q (28-sep, PR-3): tipo de artefacto
  nuevo sin letras y regla nueva del programa — una preinscripción solo
  puede congelar puertas que una cualificación haya mostrado alcanzables**
  (`validation/qualification.py`: `write_qualification`,
  `load_qualification`, `assert_gate_attainable` con factor 3, claves de
  desenlace prohibidas; fallo cerrado). Instrumentos extendidos sin
  cambiar los valores por defecto: láminas con banda UV publicada y filtro
  espectral declarado k_c; capas con rango M(<r) actualizado en los
  subpasos (`rank_update`). **Láminas** (`scripts/qualify_sheets.py`, 30
  corridas sin siembra): γ_UV crece con q y ng, no con las celdas por haz;
  con el instrumento de la ronda 2 (ng 512, 1024 haces) γ_UV = 8.3 / 10.2 /
  152 (q = 0.8 / 1.2 / 2.0) y 4.8 / 5.8 / 129 con k_c = ½ k_Nyq; el criterio
  de exclusión γ_UV·t_ventana > ln(A_nl/A_ruido_ef) excluye a priori una
  celda, q = 2.0 n = 4 — la que falló la fase lineal en la ronda 2.
  **Capas** (`scripts/qualify_shells.py`, 69 corridas): suelos de |ΔE/E|
  newtoniano 1.0e-5 → 2.3e-6 con rango actualizado, 0.05·A_S 6.8e-3 →
  2.8e-4, A_Sculptor 7.7e-2 → 3.0e-2 (peor caso; 2.5e-3–8.5e-3 típico): el
  rango actualizado no baja el suelo durante el colapso de la cúspide, y la
  puerta «3 × suelo newtoniano» es inalcanzable para Cronos por 3–4
  órdenes; estacionariedad newtoniana a N = 1e5 en 50 Myr 0.008 → 0.099 dex
  al bajar ε_soft de 0.2 a 0.025; t_weak(A_S) por ε_soft publicado, con la
  salida en el primer paso global (dt_max 0.15 Myr) para ε_soft ≤ 0.05:
  cuantizado, no medido; dt_min ≤ 1e-5 para que salgan las celdas finas.
  Filas nuevas `cualificacion-laminas-e8q` y `cualificacion-capas-e8q`
  (interno, sin letra); Nota I §3.36; artefactos
  `results/2026-09-28_qualification_sheets/` y
  `results/2026-09-28_qualification_shells/`. Ninguna letra ni tolerancia
  se decide; las rondas 3 (PR-4, PR-5) heredan de aquí sus puertas.

- **Reloj S, frente 2 (28-sep, PR-6): cribado preinscrito de candidatos a β
  — el candidato «corriente de conversión» NO PASA** (sha256 de la
  preinscripción `41fd300c006e…`; sin letra sobre λ). Regla nueva del
  programa: cualquier candidato a segundo nivel del Camino que entre en el
  flujo de acoplos se somete, antes de discutir λ, a (i) reducir D de forma
  monótona sin llevar M₀² a cero antes del primer cruce, (ii) producir tres
  cruces D = 0 y (iii) publicar los S de los cruces frente a
  0.009/0.099/0.999 y sus cocientes (la Década sería 10). Instrumento:
  `ClockConfig.beta_extra` (Δβ declarada sumada a las β canónicas,
  `core/beta_candidates.py`), escalón del potencial opcional en cada cruce,
  regla de parada en la frontera del modo emergente (antes agotaba
  max_steps con S parado). Candidato 1: la deriva del Polchinski acompaña a
  Σ̇_total = (∇V)² − ∇V·κΣ̇ê_E ⟹ Δ(dV/dt) = b·κ·r(x)³·x·φ_E, impar en φ_E,
  proyectado con dos cierres declarados ('plane' ⟹ Δβ ≡ 0, control;
  'quadrant'). 147 corridas (δ₀ ∈ {0.01, 0.03} × τ ∈ {0.01, 0.1, 1} × κ̂ ∈
  [0.1, 1e4] × escalón): ningún cruce D = 0 en la ventana κ̂ ∈ [0.5, 5] ni en
  toda la malla; Δβ_C₀/β_C₀ = −0.21·κ̂ pero Δβ_{M₀²}/β_{M₀²} = −2.5e-7·κ̂,
  y M₀² cruza cero antes que D como en la canónica. Con la corriente
  también en la trayectoria (κ_conv = κ̂ ≥ 1) el reloj diverge (publicado
  como límite del instrumento). Fila nueva `beta-extra-cribado`
  (resultado-negativo); `decada-discriminante` no cambia. Nota I §3.35;
  artefacto `results/2026-09-28_beta_screening/`.

- **Diccionario (28-sep, PR-7): la tabla de puentes fundamental →
  cosmología pasa de nota a vista regenerable** —
  `scripts/make_dictionary_bridges.py` genera `docs/diccionario_puentes.md`
  desde `docs/claims_registry.yaml`: 14 puentes (δ₀; f y T₀; Φ_ten; ε_K; ξ;
  λ_K y α_a; A y ρ*; S_post; C(S); T(S); S_hoy; Ω_id,0/ε_Λ/z_trans;
  escalones; κ_lat/η_lat) clasificados por una regla declarada sobre
  `status`, `evidence_level` y `dataset` de las filas que los sostienen
  (ausente ≻ convencional ≻ calibrado ≻ condicional ≻ derivado). Recuento
  vigente: derivado 1, condicional 2, calibrado 6, convencional 2,
  ausente 3. `tests/test_dictionary_bridges.py` falla si la vista
  difiere de la regeneración o cita filas inexistentes. La unidad de S de
  Florencia queda CONECTADA EN MODO DECLARADO a la cosmología:
  `cosmology.dark_channels.S_of_z_declared` devuelve S(z) con la
  procedencia de su unidad (convención S_hoy = 95, LEGACY_V32; STATUS de
  `core/s_post_unit`: E2 y E3 declaradas, Σ̇_post y T_sellada no derivadas,
  κ pendiente) — el número no cambia, cambia lo que el artefacto dice de
  él. Filas tocadas: `diccionario-unidad-S-post-florencia` (conexión
  declarada, implementación y test añadidos) y `cronos-amplitud-unica`
  (evidence_level explicita que A_Sculptor es calibrada, 5E congelado, no
  derivada). Ecuación 4 del diccionario sin ejecutar (sin orden).

- **Etiqueta «v35.1» retirada (28-sep, decisión del autor: esa versión intermedia no existirá; la siguiente será la v36)**. La fe de erratas epistemológica del 4-ago-2026 se cita como **FE-08-2026** con sus códigos E1–E14 intactos; `docs/erratas_v35.1.md` pasa a `docs/erratas_epistemologicas_2026-08-04.md` (redirección en el README); README, docstrings de `core/`, `cosmology/`, `quantum/`, `mass_program/`, `validation/`, `mcmc_ontology/constants.py`, scripts, tests y el cuaderno de la cadena deductiva sustituyen la etiqueta; la guarda de lenguaje del CI apunta al fichero renombrado. Guarda nueva `tests/test_no_v351_label.py`: la cadena solo puede aparecer en CHANGELOG, Nota I y `results/` (historia). Sin cambio científico; sin depósito.

- **Informe integral del autor (22-sep, con adenda) en `docs/informe_integral_2026-09-22.md`**: lectura del estado computacional de cada parte del modelo frente a su ontología. Se integra con advertencia de cabecera (las palabras interpretativas son del informe, no del registro; lo citable es la fila), anexo de citas a filas y nota de verificación de la sesión de código (r_CJ(0.05·A_S) y r_CJ(0.01·A_S) reproducidos; el exponente 2/5 es aproximado; r_CJ(1e-4·A_S) no verificable con el módulo). No cambia ningún claim ni artefacto.

- **Frente 5 (b), ronda 2 (22-sep): serie de resolución del campo de
  Cronos con capas esféricas bajo preinscripción congelada (sha256
  `1d6682f968fa…`) — INDETERMINADO** por puertas del instrumento: energía en los
  brazos a 0.05·A_Sculptor (5.6e-02, 1.8e-01) y suelo de dt (1e-4 Myr)
  en los brazos finos a A_Sculptor antes de salir del régimen débil.
  Publicado sin letra: a A_Sculptor la cúspide sale del régimen débil en
  3.83 Myr (ds = 0.08) y colapsa más deprisa cuanto más fina la malla;
  a 0.05·A_Sculptor en 28.28 Myr (ds = 0.02); r_exit = 0 en todas las
  salidas (celda central, bajo ε_soft). Control newtoniano: energía
  2.2e-06, M(<0.4) dentro de 0.028 dex en 100 Myr. Corridas y
  análisis (`scripts/run_halo_shells.py run/analyze`), fila
  `halo-capas-ronda2`, Nota I §3.34, artefacto
  `results/2026-09-22_halo_shells/` (código y preinscripción ya en #40).

- **Vacío 2D fuera del polo de masa (22-sep): brazos corriente de
  conversión κΣ̇ê_E y rotación de la inclinación η_eff = η₀(1 − f/f_×) en
  el reloj S, con J∇C de control, bajo preinscripción congelada (sha256
  `3990f7bcaee7…`) — INDETERMINADO en los dos brazos y los cuatro δ₀** por
  puertas falladas dentro de la rejilla (κ̂ ≥ 4.5–7.4 no integrable con el
  d_sigma declarado; f_× ≥ 0.75–0.87 sin terminar el descenso; identidad
  > 1e-6 en celdas de f_× pequeño). Publicado sin letra: la corriente
  cruza solo con κ̂ ≥ 2.11 (1.65 en δ₀ ≥ 0.03), siempre con S_cross ≤ 0.87
  y retorno al polo de masa; la rotación cruza en el mismo S que el
  control J∇C (0.931 / 0.880 / 0.807 / 0.753): el S del cruce lo fija la
  descarga, no el término; para f_× ≤ 0.72 el campo se queda en el polo
  de espacio. `ClockConfig.kappa_conv`, `tilt_cross_f`; W_conv y W_tilt
  en la identidad S = f − f₀ + (W_J + W_conv + W_tilt)/T₀; panel Mp/Ep
  derivado; guarda de divergencia del integrador (arreglo del instrumento
  posterior a la preinscripción, declarado; publica `diverged`, no
  reescala). `scripts/run_vacuum_2d.py`, `tests/test_vacuum_2d_lock.py`,
  fila `vacio-2d-conversion-y-rotacion`, Nota I §3.33, artefacto
  `results/2026-09-22_vacuum_2d/`.

- **Test del criterio de Cronos–Jeans, ronda 2 (22-sep): siembra del
  modo propio exacto, retículo exacto, modos 4/8/16/32 — INDETERMINADO
  por una celda; once celdas al 1–2 % de la cinética exacta**. Tres
  commits (instrumento + generador · congelación · corridas). Dos
  pilotos declarados mostraron la causa de la ronda 1: no la proyección
  sobre el continuo de van Kampen (la siembra del modo propio,
  `eigenmode_beam_amplitudes`, mejora pero no resuelve) sino el batido
  retículo/malla del arranque silencioso — con N/n_beams no múltiplo
  entero de ng el depósito CIC siembra un modo alto que, con γ ∝ k, se
  traga al bajo; con N/n_beams = p·ng el depósito es exactamente uniforme
  (`lattice_exact`). Preinscripción nueva (sha256 3fd12bf24888…), la
  ronda 1 intacta. Resultado: q = 0.8 estable (4/4); q = 1.2 las cuatro
  celdas dentro de tolerancia (0.1498 / 0.1462 / 0.1376 / 0.1034 frente
  a 0.1485 / 0.1465 / 0.1384 / 0.1062; dispersión 3.6 %); q = 2.0 tres de
  cuatro (0.6080 / 0.5978 / 0.5560 frente a 0.6089 / 0.5994 / 0.5619) y
  la celda n = 4 no resuelta (r² = 0.806): la regla congelada devuelve
  INDETERMINADO. Haces 0.04 %. Diagnóstico: con ng = 512 la banda
  ultravioleta del instrumento crece más deprisa que la del piloto (ng =
  256) y se traga la ventana del modo más lento — la catástrofe
  ultravioleta de la ley sobre el ruido de redondeo; el paso siguiente
  (limitar la banda) exige preinscripción nueva. Fila nueva
  `test-criterio-cronos-jeans-ronda2`; Nota I §3.32.

- **Diccionario, ecuaciones 1–3 (22-sep)**. (1) Forma saturante
  ε_c(ρ) = ε_max·ρ^{3/2}/(ρ^{3/2} + ρ*^{3/2}) (Def. 6.4, §11.4) DECLARADA y
  acotada sin ajuste por tres ligaduras ya derivadas
  (`dynamics/epsilon_c_saturating.py`, `scripts/run_dictionary_eq1.py`,
  `results/2026-09-22_dictionary_eps_c/`): Oort–K_z (ε_c'(ρ₀) ≤ 1.74e-8,
  el 0.060·A_S de §3.26 en la ley débil), estabilidad q = c²ρε_c'/σ² < 1
  en una tabla declarada de sistemas, y el perfil de Sculptor (fallo
  cerrado). Región permitida 58 %. Calibrar la FUERZA del 5E en Sculptor
  fija ε_c'(ρ_S): con Υ⋆ = 1 hay ρ* que pasan Oort y el resto de sistemas
  (la ley débil pura no podía), con Υ⋆ = 3 ninguno; pero q_S bajo su
  propia calibración es independiente de la forma (1.98 / 5.60 / 10.29 >
  1): Sculptor es Cronos–Jeans-inestable bajo la amplitud del 5E sea cual
  sea ε_c(ρ). Predicción CONGELADA del escalón en la RAR (sha256
  9566a2ac0457…) para discos exponenciales declarados, a contrastar con
  SPARC bajo preinscripción propia cuando haya bytes. (2) Unidad de S
  post-Florencia declarada como dS_post = Σ̇_post·dσ/T_sellada
  (`core/s_post_unit.py`): el hueco se estrecha a dos magnitudes
  nombradas, no se cierra. (3) C(S) = d ln a/dS como continuación de la
  corriente de conversión κΣ̇ê_E, pendiente de κ (preinscripción del vacío
  2D); S_hoy = 95 sigue siendo convención. Fila nueva
  `diccionario-epsilon-c-saturante`; fila `diccionario-unidad-S-post-florencia`
  actualizada; Nota I §3.31. 64 claims.

- **Oort–K_z (22-sep): erratum de cita y verificación de los cinco
  valores de `local_kz_bounds`, con preinscripción v2 por erratum**. El
  autor verificó los valores contra los resúmenes de arXiv
  (astro-ph/9812404, 1509.05334, 1309.0809): todos exactos; ρ_bar(0)
  declarado como resta total − DM de MPH2015. La cifra Σ(<1.1 kpc) =
  68 ± 4 M☉/pc² es de Bovy & Rix 2013 (ApJ 779, 115), no de Bovy &
  Tremaine 2012: cita corregida en dataset (clave `Sigma_1p1_BR2013`),
  manifiesto, `sources.yaml` y preinscripción. `run_oort_kz.py prereg
  --erratum-of` copia reglas, piloto y límites verbatim de la v1
  (archivada con su sha) y el analizador falla cerrado si difieren o si
  algún número difiere de las corridas v1. Re-ejecutado: desviación
  máxima 0.0, letras idénticas. `official_bytes_verified` sigue en false
  (bytes de las tablas no descargados); el aviso se propaga con la
  verificación añadida. Fila `oort-kz-cota-cronos` actualizada.

- **Decisiones A, B y C del autor (22-sep), derivadas del tratado y
  ejecutadas por el reloj S**. **A** — la T₀ que el Lema 10.3 iguala a
  W_max es la del paisaje completo (el contenido del Lema es T₀ ≤ W_max;
  c̄δ³ es la expresión de la Prop. 3.4, que declara la inclinación como
  corrección). Con la inclinación en los dos lados, δ_H se recalcula como
  raíz de λ_Ad_full(δ) = λ_H (`B7_empalme.sealed_curvature_lambda_full`,
  `delta0_required_full`; espejo `core.delta0_circle.delta0_H_full`):
  δ_H_full = 0.05544 (−4.6 %; la curvatura sellada sube ×1.050 en δ_H) y
  el Techo decidido es W_max = T₀_full(δ_H_full) = 1.869e-4, entre la ley
  3.4 en δ_H_ley (1.652e-4) y el paisaje completo en δ_H_ley (2.167e-4);
  las tres cadenas se publican (`W_max_required_decided`, `DECISION_A`).
  **B** — la nucleación de S₀ es de un grado de libertad (n = 1: sin
  soporte espacial en S₀; el bounce O(4) entrega f₀ = 0.9996 y se traga
  la descarga): `nucleation='kramers'` (Axioma 4, D_ent DECLARADA como
  fracción de la barrera) y `'gamow'` como cota; `'bounce'` queda como
  control negativo etiquetado. Corridas: Γ_K = 8.4e-10 / 6.8e-6 / 1.7e-5
  en δ₀ = 0.01 y 1.7e-8 / 1.4e-4 / 3.4e-4 en δ_H_full para D_ent/ΔV_b =
  0.1 / 1 / 10 (Gamow 1.6e-3 / 7.4e-3), identidad S ≡ f a 2e-13. Lo
  abierto no es n_dim sino D_ent (frente 2). **C** — «el colapso» es
  D = 0 (Cruce de Victoria, Def. 8.4 / Obs. 8.6), el gatillo del estado
  ocupado; M0² = 0 es la desaparición del falso vacío que el campo ya
  abandonó: diagnóstico (`DECLARED_FORMS['collapse_trigger']`). Bajo el
  cierre canónico D no cruza cero en ninguna corrida (M0² = 0 ocurre en
  5): el colapso del tratado exige β del frente 2 y los umbrales siguen
  impuestos. El código ejecuta las decisiones, no las demuestra (E8).
  Artefacto `results/2026-09-21_s_clock/` regenerado con la sección v2;
  filas `circulo-delta0`, `nucleacion-gamma0`, `s-clock-simulador-consistencia`
  y `diagonal-j-requerido` actualizadas; Nota I §3.30; tests nuevos.

- **Frente 5 (b) (21-sep, tarde): serie de resolución del campo de
  Cronos (k_inner 64/128/256) a A_Sculptor y 0.05·A_Sculptor con campo
  instantáneo y balance K + W + (2/5)U_C + W_fric, bajo preinscripción
  congelada — desenlace INDETERMINADO por la puerta de energía**. Tres
  commits (instrumento + generador · congelación · corridas).
  `cronos/halo_nbody.py`: `follow_particles` (malla del campo
  reconstruida de las partículas en cada actualización, sin malla fija
  ni media móvil), `U_self = (2/5)·Σm(−c²ε_c)` (el funcional del que
  deriva la fuerza) y `W_fric` (trabajo de la fricción); la instantánea
  publica `E_self`. Preinscripción (sha256 18c5344d9d0b…): N = 2e5,
  1 Gyr, 7 brazos, convergencia si los dos saltos |log10 M(<0.4 kpc)| ≤
  0.15, letras A/B/C/D/INDETERMINADO con la predicción del criterio
  (A). **Resultado**: INDETERMINADO — |ΔE_self/E| = 2.4 % y 4.0 % en los
  brazos de A_Sculptor con k = 64 y 128 (tolerancia 2 %): con A_Sculptor
  el campo dinámico inyecta energía. Publicado como tabla: la serie a
  A_Sculptor no converge (salto +0.44 dex en 128→256) y la de
  0.05·A_Sculptor converge (−0.05, +0.006 dex), como predice el
  criterio, pero con 18–87 partículas dentro de 0.4 kpc el métrico está
  dominado por el conteo (el newtoniano fluctúa 4.2 → 3.1 ×1e7 M☉) y el
  radio interior del campo cae en 0.41–0.75 kpc. Fricción irrelevante
  (W_fric/|E| ≤ 6e-6). Ronda siguiente: preinscripción nueva con N ≥
  1e6 y métrico resuelto. Fila nueva `halo-serie-resolucion-campo`
  (interno). Nota I §3.29. Registro: 57 claims (sobre main).

- **Test preinscrito del criterio de Cronos–Jeans (frente 5a, 21-sep):
  desenlace INDETERMINADO bajo la regla congelada; donde la fase lineal
  se resuelve, γ/k coincide con la predicción cinética exacta al 1 %**.
  Tres commits (instrumento + predicción · congelación · corridas).
  `cronos/cronos_jeans_kinetic.py`: relación de dispersión de Vlasov con
  la fuerza local, 1 = q[1 + ζZ(ζ)]; modo creciente √π·y·e^{y²}·erfc(y) =
  1 − 1/q, γ = √2kσy(q) (0.149 en q = 1.2 frente a 0.447 del fluido;
  0.612 en q = 2); función de transferencia del instrumento W(k).
  `cronos/cronos_jeans_1d.py`: arranque silencioso multihaz
  (Denavit–Walsh) y siembra de un modo. Preinscripción (sha256
  3dcd7417db06…): q ∈ {0.5, 0.8, 1.2, 2.0} × modos {4, 8, 16}, N = 2e6,
  1024 haces, ventana [3e-5, 3e-4], tolerancias 25 %/25 %/10 %, puertas,
  C/B/A/INDETERMINADO; tres rondas de pilotos declaradas. **Resultado**:
  INDETERMINADO — la puerta «fase lineal resuelta» (≥ 8 puntos con r² ≥
  0.98) falla en q = 1.2 n = 4, q = 2.0 n = 4 y q = 2.0 n = 8 (modos bajos
  a q > 1: batido con modos amortiguados); se retiene sin tocar nada.
  Publicado como tabla: q < 1 estable en los seis modos; q = 1.2: γ/k =
  0.1459 / 0.1375 (n = 8 / 16) frente a 0.1465 / 0.1384 cinético; q = 2,
  n = 16: 0.5976 frente a 0.5994; convergencia en haces 0.7 %. Ronda
  siguiente: preinscripción nueva para los modos bajos. Fila nueva
  `test-criterio-cronos-jeans` (interno). Nota I §3.28. Registro: 57
  claims (sobre la base de esta rama).

- **Frente 5 (c) y (d) (21-sep, tarde): preinscripciones «Oort–K_z» y
  «perfil σ_los(R) de Sculptor» congeladas; la vecindad solar EXCLUYE la
  amplitud única del 5E en el plano y deja A ≲ 0.06·A_Sculptor (banda
  ×4 por la losa); Sculptor queda en fallo cerrado hasta la ingesta**.
  Tres commits (dataset + módulo + generadores · congelación · corridas).
  Dataset `local_kz_bounds` (cinco valores publicados TRANSCRITOS —
  Holmberg & Flynn 2000, McKee, Parravano & Hollenbach 2015, Bovy &
  Tremaine 2012 — bytes oficiales no verificados, aviso propagado).
  `dynamics/local_kz.py`: el término de Cronos como densidad dinámica
  efectiva Δρ_eff(0) = (1/4πG)dg_C/dz|₀ y ΔΣ_eff(1.1) = g_C(1.1 kpc)/(2πG)
  frente al margen ρ_dyn − ρ_bar = 0.016 ± 0.014 M☉/pc³ y Σ_dyn − Σ_bar =
  20.9 ± 5.2 M☉/pc² (todo el margen para Cronos). Resultado bajo la regla
  congelada (`results/2026-09-21_oort_kz/`): A_Sculptor → Δρ_eff(0) =
  0.747 M☉/pc³, z = +50.8, **excluido**; 0.05·A_Sculptor → z = +1.5,
  **compatible**; A_2σ = 0.060·A_Sculptor (banda 0.015 / 0.060 / 0.240 con
  alturas ×½ / ×1 / ×2); la columna a 1.1 kpc no constriñe. Coincide con
  la cota del criterio de Cronos–Jeans (A ≲ 0.048·A_S). Perfil de
  Sculptor (`results/2026-09-21_sculptor_profile/`): predicción congelada
  para β ∈ {−0.5, 0, 0.3} (pico 14–25 km/s, exterior ≈ 2 km/s frente a
  ≈ 9–10 plano), regla A/B/C, **INDETERMINADO por fallo cerrado**
  (walker2009 DATA_UNAVAILABLE: CDS/VizieR 403 vía proxy). Filas nuevas
  `oort-kz-cota-cronos` (condicional) y `sculptor-perfil-sigma-los`
  (experimento-no-ejecutado). Nota I §3.26–3.27. Registro: 58 claims
  (sobre main).

- **La diagonal y el |J| requerido (21-sep, tarde): circulación J∇C del
  Camino de dos niveles en `path_flow` y en el reloj S, bajo
  preinscripción congelada — veredicto MIXTO**. Punto (3) del orden del
  21-sep (tarde), tres commits (generador · congelación · corridas).
  `core/path_flow.py`: `circulation(φ, ∇V, |J|, C)` con J = |J|·ε
  antisimétrica; C = 'V' (J∇V ⊥ ∇V: Monotonía 4.5 exacta) o 'rho2'
  (rotación rígida); `flow(..., J, circulation_C)` devuelve W_J.
  `core/s_clock.py`: `J_circ`/`circulation_C`, identidad S = f − f₀ +
  W_J/T₀, `diagonal_crossing_S`, `J_min_threshold`, `J_required`,
  `DECLARED_FORMS["J_circulation"]`. HALLAZGO: con C = V el término se
  anula en los puntos críticos y el vacío 2D está en el polo de masa —
  θ cruza la diagonal solo si |J| ≥ |J|_min y vuelve a 0: el cruce tiene
  un S máximo (subir |J| lo adelanta). Resultado: |J|_min = 1.358–1.451
  para δ₀ ∈ {0.001, 0.003, 0.01, 0.03, δ_H} (invariante de escala al
  6.8 %), S_max = 0.959 / 0.930 / 0.879 / 0.806 / 0.746 ⟹ **A** en 0.001
  (ventana 1 ± 0.05 alcanzable con |J| ∈ [1.358, 1.396]), **B** en 0.003 y
  0.01, **F** en 0.03 y δ_H (retorno a la frontera φ_E = 0 con W_J/T₀ =
  5.5 / 10.9 y descenso sin completar). La alternativa rígida cruza pero
  con W_J/T₀ = 2–10 y Monotonía rota (coste). La expectativa E13 |J| ≈
  (π/4)/∫|∇V|dσ sobreestima ×2.2–25 (publicado). |J| es calibración
  declarada, no derivación (frente 2). 3 tests + candado. Fila nueva
  `diagonal-j-requerido` (interno). Nota I §3.25. Registro: 58 claims
  (sobre la rama del reloj v1).

- **Nucleación ronda 2 (21-sep, tarde): Γ₀(δ₀) condicional a n_dim ∈
  {1, 3, 4} bajo preinscripción congelada — veredicto (A sí, B sí, C
  no)**. Punto (2) del orden del 21-sep (tarde), tres commits
  (generador · congelación · corridas). `core/nucleation.py`:
  `N_DIM_DECLARED`, `gamow_tunnel` (n = 1: B₁ = 2∫√(2G(V − V_fv))dρ con
  cuadratura adaptativa, prefactor de Gamow ω_fv/2π = m̄δ₀/2π),
  `b1_no_tilt` (0.5178), `gamma0(δ₀, n_dim)`, `path_deformation` (el
  camino de túnel libre de curvarse en (ρ, χ), Nelder–Mead desde el rayo
  θ = 0); `s_clock` con `nucleation='gamow'` (el reloj arranca desde Γ₀:
  publica Γ₀ y σ_nuc = 1/Γ₀). Preinscripción (sha256 46f486e1cc84…):
  ē ∈ {0.5, 1, 2}, δ₀ ∈ [1e-4, 0.9·δ₀_max(ē)], ajuste en los tres puntos
  más bajos, A/B/C/INDETERMINADO con tolerancias a priori. Resultado:
  **A sí** (exponente de Γ₀ con n = 1: 0.9998 / 0.9993 / 0.9978; B₁/δ₀² →
  0.507 / 0.497 / 0.476 frente a b₁ = 0.518), **B sí** (exponente de B
  con n = 4: −1.03 / −1.06 / −1.11), **C no** (B_min/B_ray = 1.0000 en los
  seis casos); n = 3 publicado (B → constante). Las tres leyes cumplen
  Γ₀(0) = 0 por mecanismos distintos: cuál es la del tratado es la
  decisión B del autor (E13). 4 tests + candado. Fila nueva
  `nucleacion-gamma0` (interno-condicional). Nota I §3.24. Registro: 58
  claims.

- **Reloj S v1 (21-sep, tarde): las mejoras que el v0 ya pedía —
  κ₁ en forma cerrada, el Techo con las dos T₀, la raíz del origen,
  δ₀_max ∝ ē⁻² y su naturalidad, la inestabilidad de masa como evento
  del modo diagnóstico, la unidad de S tras Florencia declarada como
  hueco, y el guion v32 archivado**. Punto (1), (4) y (5) del orden del
  21-sep (tarde). `T0_tilt_first_order`: T₀_full/T₀_ley − 1 = κ₁√δ₀ +
  O(δ₀) con κ₁ = ē√κ₊/(√2c̄) = 1.361 (formas por defecto; cociente
  medido/primer orden 0.98 en δ₀ = 0.01, 0.95 en δ_H; residuo ≈
  −0.27·δ₀ publicado). `W_max_required_both`: el Techo del círculo
  publicado con la ley 3.4 (1.652e-4 en δ_H) y con el paisaje completo
  (2.167e-4, +31 %) — cuál nombra el Lema 10.3 es la decisión A del
  autor; la fila `circulo-delta0` hereda la corrección como condicional.
  `radial_landscape` restituye la raíz del origen (sin inclinación el
  origen es el falso vacío exacto y δ₀_max = ∞; la malla de la v0
  arrancaba en 1e-9 y no la veía). δ₀_max en forma cerrada,
  2·g_max(m̄, b̄, C0)²/ē² = 0.1028·ē⁻² (bisección a 3e-8; ē ∈ {0.5, 1,
  2} comprobados) y barrido de naturalidad sobre `landscape_priors`
  (tres priors, n = 4000): la metastabilidad en δ_H la admite una
  minoría de paisajes viables (0.21–0.38 según el prior; 0.51–0.74 en
  0.012) — cartografía publicada sin veredicto.
  Modo emergente: el cruce M0² = 0 ya no detiene el bucle — evento
  `inestabilidad_masa` con S_flip medido frente a la forma cerrada
  δ₀·[b̄ − √(b̄² − 6C0m̄²)]/(24aτC0) = 0.1057·δ₀/τ (cociente 0.94–1.00) y
  continuación hasta C0 ≤ 0; tabla τ_k = S_flip(τ = 1)·δ₀/S_k ≈
  11.8·δ₀·10⁻ᵏ («Década ⟺ τ_k») etiquetada E13: reformulación del
  diccionario τ desde los umbrales calibrados, no derivación; hipótesis
  declarada `tau_per_dim` (τ por dimensión, M0² repuesto en cada
  inestabilidad) publicada como opción sin estatuto. Formas declaradas
  nuevas: `S_post_unit` (la unidad de S tras Florencia no se deriva de
  T₀: fila nueva `diccionario-unidad-S-post-florencia`, hueco),
  `mass_instability`, `tau_per_dim`. `viewer/legacy_v3_storyboard.html`:
  el guion v32 del autor archivado como contrato de interfaz (no
  cálculo), enlazado con esa advertencia desde `viewer/s_clock.html`.
  7 tests nuevos (+1 en el círculo). Filas revisadas
  `s-clock-simulador-consistencia` y `circulo-delta0`. Nota I §3.23.
  Registro: 57 claims.

- **La salida de S₀ (21-sep): `core/nucleation.py` — bounce de Coleman
  O(d) sobre el Basal completo, escape de Kramers del Flujo del Camino
  y el reloj S arrancando en el estado nucleado; hallazgo: con pared
  gruesa la descarga cae dentro de la nucleación**. Punto (3) del orden
  del 21-sep. Instantón O(d) del campo radial sobre el corte θ = 0
  (salida al polo de masa) por disparo overshoot/undershoot con la
  inclinación incluida; acción B y Γ₀/A = e^{−B} (prefactor A
  declarado); ley de escala medida B ∝ δ₀^{−1.49} (d = 4; argumento
  3 − d = −1: Γ₀(0) = 0 sin prefactor) y δ₀^{−0.40} (d = 3; argumento
  0: B → constante, el axioma exige A(δ₀) → 0). Como la barrera vale
  1–8 % de T₀ (pared gruesa; la estimación de pared delgada no es
  aplicable y va solo como referencia), el bounce entrega el campo casi
  en el vacío verdadero: f₀ = 0.9996 (d = 4) y 0.97 (d = 3) en δ₀ =
  0.01, así que los umbrales 0.009/0.099(/0.999) caen DENTRO de la
  nucleación y el reloj S los dispara en σ = 0 con esa nota — la
  descarga no ocurre a lo largo del Flujo del Camino. Escape de
  Kramers (la nucleación propia de la dinámica disipativa de primer
  orden del Axioma 4, con la difusión entrópica de la Def. 4.4 y D_ent
  declarada): prefactor ∝ δ₀^{1.85} (argumento 2), barrera ∝ δ₀^{2.44}
  (argumento 3, erosionado por la inclinación) ⟹ Γ_K(0) = 0 por el
  prefactor, mecanismo opuesto al bounce. Integración conjunta Φ_Ad ⊗
  λ_i desde el bounce (modo emergente): D no cruza cero; S_emergent
  publicado vacío. `s_clock`: `nucleation='bounce'`, f₀ (entropía de
  nucleación) publicada, S ≡ f − f₀ comprobada (2e-13). Convenciones
  declaradas: d, A, normalización de la acción, D_ent, corte θ = 0;
  cuál es la nucleación del tratado es del diccionario. 8 tests. Fila
  nueva `nucleacion-salida-s0` (interno); revisada
  `s-clock-simulador-consistencia`. Nota I §3.22. Registro: 56 claims.

- **Ronda de registro H1 (21-sep): el criterio de Cronos–Jeans — la ley
  local ε_c = A·ρ^{3/2} es ultravioleta-inestable donde q ≡
  (3/2)c²ε_c/σ² > 1, y con A_Sculptor el halo del Nivel A, el propio
  Sculptor y la vecindad solar caen dentro**. Derivación del autor
  (sesión de verificación del 21-sep), reproducida número a número
  (`dynamics/cronos_jeans.py`, `cronos/cronos_jeans_1d.py`,
  `results/2026-09-21_cronos_jeans/`): la respuesta de Boltzmann de un
  medio colisionless isotermo al potencial local −c²ε_c(ρ) admite una
  perturbación estática autoconsistente cuando ρc²ε_c'/σ² ≥ 1; en el
  límite fluido ω² = (σ² − (3/2)c²ε_c)k² − 4πGρ, así que la fuerza de
  Cronos es ultravioleta (tasa ∝ k) y un N-cuerpos con q > 1 no puede
  converger: refinar el campo aumenta la tasa. (1) Halo del Nivel A con
  A_Sculptor: r_CJ = 0.71 kpc, M(<r_CJ) = 1.6e8 M☉, q = 74 en 0.1 kpc y
  3.5 en 0.4 — **no existe solución convergida** del estado inicial; la
  no convergencia de b_res es la predicción, no un fallo del
  instrumento. (2) Vecindad solar: g_C/K_z = 2–7 entre 50 y 300 pc,
  límite de Oort efectivo 0.75 M☉/pc³ frente a 0.10 ± 0.01 (referencia,
  no ingerida); cotas A ≤ 0.048·A_S y A < 0.16·A_S. (3) Sculptor con el
  montaje congelado del 5E: q = 2–2.4 dentro de ≈ 430 pc y σ_los(R)
  predicha 19.1 → 2.6 km/s de 10 a 500 pc (pico central y exterior
  newtoniano; el promedio da 9.2 por construcción) — forma congelada
  ANTES de la ingesta en la fila `jeans-dsph`. Test 1D del umbral
  (láminas sin gravedad): q = 0.8 se queda en el ruido de Poisson, 1.2
  crece, 2 satura en ~2 % del tiempo de cruce, 4 es no lineal desde el
  inicio; la ley ∝ k no se mide aquí. Lectura añadida al Nivel A (fila
  `nivel-a-halo-aislado`): el mecanismo del vaciado y de la ganancia de
  energía es el estimador del campo (malla fija en la primera llamada y
  recorte de la pendiente a 1e-3: el pozo se retira cuando la ley exige
  que se profundice), el retardo modula el ritmo; la fricción y el lapso
  no frenan nada a esta amplitud; con campo autoconsistente instantáneo
  se conserva K + W + (2/5)U_C. Consecuencia: el Nivel A-2 contratado
  (convergencia k_inner, zoom) se retira; lo sustituye el frente 5
  refundado (test del criterio con predicción convergida, halo con A_S
  y 0.05·A_S con balance 2/5, preinscripciones Oort–K_z y perfil de
  Sculptor, ingesta SPARC oficial sin tocar A_Sculptor). Filas: nueva
  `criterio-cronos-jeans` (interno); revisadas `cronos-amplitud-unica`
  (falsador Oort–K_z, A_req/A_Kz ≳ 20), `contenido-materia-lectura-
  operativa` (inestable dentro de r_CJ), `jeans-dsph` (forma predicha
  congelada), `nivel-a-halo-aislado` (estimador; mal puesto dentro de
  r_CJ). Cita de la RAR para futuras preinscripciones: 1609.05917
  (McGaugh, Lelli & Schombert 2016) y **1610.08981** (Lelli et al. 2017;
  1610.06183 es Keller & Wadsley 2017, línea base ΛCDM). Las vistas de
  trazabilidad ya no citan «v35.1» (fe de erratas E1–E13). Registro: 55
  claims. Nada toca A_Sculptor ni ningún umbral; el Nivel A sigue
  INDETERMINADO.

- **El reloj S (21-sep): `core/s_clock.py`, orquestador de la
  trayectoria S₀ → S_{1,001} como SIMULADOR DE CONSISTENCIA — umbrales
  impuestos, cada eslabón no derivado etiquetado; hallazgo: la
  metastabilidad del falso vacío tiene un δ₀ máximo**. Tercer paso del
  orden confirmado (registro → Nivel A → `s_clock`). Un solo bucle en σ
  integra el Flujo del Camino (4.2) sobre el Basal completo (con la
  inclinación −η·χ) desde el punto de escape de Coleman, contabiliza la
  descarga f = (V_fv − V)/T₀ y el índice S = ∫Σ̇dσ/T₀ (normalización
  declarada: S = 1 ⟺ descarga completa), lleva los acoplos por las β de
  Fokker–Planck (opcional), evalúa D(S), dispara los colapsos como
  eventos d → d+1 con el álgebra C(d+1,0), integra los sellados por
  congelación de c_eff (§5.3) y m_eff (§5.4) con FORMA DECLARADA
  (`DECLARED_FORMS`: la ec. 5.3 no está transcrita), sigue θ y en 1,001
  aplica la Rotación de Florencia y ENTREGA el estado inicial
  cosmológico, declarándolo ilegible (diccionario ausente). Derivado y
  superado: T₀ = c̄δ₀³ (1e-15 sin inclinación), monotonía, producción
  entrópica ≥ 0, exclusión, salida al polo de masa, S ≡ f a 2e-13 (el
  flujo se proyecta sobre φ_E ≥ 0 y la ligadura no trabaja: Teo. 4.5
  sobre el dominio físico), álgebras euclidianas anticonmutantes en cada
  colapso, séxtico marginal en d = 3, firma −+++ con control negativo de
  dos giros, RP en la loncha con control J < 0, identidad m_H =
  √(2β₃)v₃, Sello de Newton y recuperación de ΛCDM exactos. Impuesto o
  declarado: los umbrales 0.009/0.099/0.999 (Prop. 8.1, λ = 10 es el
  frente 2), la nucleación (Γ₀ no calculada; σ = 0 en el punto de
  escape), las formas de sellado, el cruce de la diagonal (el flujo del
  Basal NO lo produce: θ → 0 y se queda), los cuantos V3D/Florencia tras
  el residuo de descarga ε_res, Φ_ten = 0, el δ₀ del ciclo siguiente
  (γ_R, frente 4). **Hallazgo**: con η = ē·δ₀³ el falso vacío deja de
  existir por encima de δ₀_max = 0.1028 (formas por defecto) — la Obs.
  8.6 (D > 0) es necesaria, no suficiente — y T₀ medida supera la ley
  c̄δ₀³ en 13 % (δ₀ = 0.01) a 40 % (δ₀ = 0.1) por la inclinación
  (O(δ₀^{1/2}) relativa, Prop. 3.4). **Modo emergente (diagnóstico, sin
  estatuto)**: con las β canónicas y τ ∈ [1e-3, 1] declarado, D se hunde
  pero no cruza cero antes del fin del recorrido (M0² cruza cero antes
  que D para τ grande): los colapsos no emergen del Cruce de Victoria en
  el rango explorado. m_H(δ₀) publicado como dependiente del input (52
  GeV en δ₀ = 0.01; 125.4 en δ_H por construcción). LEDGER obligatorio
  en el artefacto (cada comprobación y evento con su insignia: 16
  derivadas, 4 impuestas, 4 declaradas, 1 publicada, 1 hueco; ninguna
  derivada fallida) y cada colapso con sus dos lecturas S_imposed /
  S_emergent (esta última vacía: D no cruza cero con acoplos
  congelados). Visor `viewer/s_clock.html` (HTML estático, sin
  dependencias) que lee el artefacto y muestra trayectoria, eventos y
  ledger con insignias de estatuto. 12 tests. Fila
  nueva `s-clock-simulador-consistencia` (interno); revisadas
  `c-lieb-robinson-identificacion` (forma declarada integrada; la
  ecuación sigue ausente), `diccionario-primordial-cosmologico` (el
  hueco es ahora un campo vacío en el artefacto) y
  `decada-discriminante` (diagnóstico emergente). Nota I §3.20.
  Registro: 54 claims. Lo que NO afirma: ningún umbral emerge; nada de
  esto es simulación del modelo ni demostración física.

- **Nivel A del frente 5 (17/18-sep): halo aislado NFW de 10¹¹ M☉ con y
  sin Cronos v3 a A_Sculptor — desenlace INDETERMINADO; lo único robusto
  es una contracción inicial del interior de amplitud no convergida**.
  Preinscripción congelada ANTES de generar ninguna condición inicial
  (`72c534dc1c09`, en un commit que contiene su generador), con pilotos
  de desarrollo declarados (N ≤ 5e4 y cortes de 0.1 Gyr a N = 4e5 que
  fijaron el estimador del campo y Δt_min, ningún umbral). Maquinaria
  nueva (`cronos/halo_nbody.py`): condiciones iniciales de Eddington
  para un NFW truncado, campo medio esférico de Cronos con promedio
  temporal, los tres términos del Cor. 11.3 (fuerza +c²∇ε_c, fricción
  con compuerta, lapso), árbol Barnes–Hut (pytreegrav, extra `nbody`),
  pasos individuales y reglas de parada. Seis brazos, diez corridas
  (~14 h de pared): a (newtoniano ×3, 2 Gyr), b (Cronos completo ×3, 2
  Gyr), b_static (campo congelado: |ΔE/E| = 2.6e-4, puerta superada),
  b_res (k_inner = 128), c (cierre cosmológico: parado en t = 0 con
  ε_c,max = 3.5, como la regla exigía — la exclusión del 17-sep queda
  registrada dinámicamente) y c′ (10·A_Sculptor). Puertas superadas:
  energía de a (≤ 1.4e-4), equilibrio de a (0.019 dex), régimen débil en
  b (ε_c ≤ 8e-7). **INDETERMINADO por la letra de la regla**: c′ debía
  desplazar ρ en [0.4, 1) kpc ≥ 0.10 dex a 0.5 Gyr, pero la regla de
  parada (v_well > 1000 km/s, también congelada) lo detuvo en 0.055
  Gyr, cuando esa banda había cambiado +0.05 dex — dos reglas
  congeladas colisionaron y el resultado se retiene entero, sin tocar
  umbrales. c′ sí responde donde la regla no miraba: M(<0.4 kpc) ×7.1,
  v_well 306 → 1000 km/s, ε_c(ε_soft) ×11 en 55 Myr. Números
  descriptivos de b frente a a en 2 Gyr (publicados, sin veredicto):
  log10(ρ_b/ρ_a) = −0.28 dex en [0.4, 1) kpc (−0.39, −0.01, −0.45 por
  semilla), −0.10 en [1, 2.3), ~0 fuera de 2.3 kpc; M_b/M_a(<0.4 kpc)
  1.0 → 4.3 (0.25 Gyr) → 0.68 → 1.08 (2 Gyr). Robusto en todos los
  brazos Cronos: contracción del interior en los primeros 0.25 Gyr
  (×8.4, ×1.3, ×3.3 por semilla; ×2.6 con k_inner = 128; ×2.2 con el
  campo congelado; ×7.1 a 10·A_S) — dirección conforme a la expectativa
  E13 declarada, amplitud dispersa ×1.3–×8. NO convergido: b_res difiere
  de b en +0.83 dex en M(<0.4 kpc) (umbral 0.15) y las corridas con
  campo dinámico ganan energía (+1.7 %, +0.5 %, +1.4 %; b_res +0.25 %)
  que no es U_Cronos (~3e-3 de E): sospecha de trabajo del campo medio
  retardado (τ_avg = 50 Myr frente a t_dyn ≲ 10 Myr dentro de 0.4 kpc),
  declarada como hipótesis para la ronda siguiente. Ajuste de forma: la
  media de b prefiere cored por 0.02 dex (< 0.05: no es C); a prefiere
  NFW. Dos correcciones de código declaradas tras la primera pasada del
  análisis, sin efecto sobre umbrales ni desenlace: el retorno temprano
  del brazo c no escribía la lista de eventos (c se re-ejecutó, 3 s,
  determinista) y la máscara de bandas daba −inf con un bin vacío en
  una semilla (ahora cada par se promedia sobre sus bins poblados y se
  publica el número de bins vacíos). El primer lanzamiento murió con un
  reinicio del contenedor antes de escribir ninguna corrida y se
  relanzó entero. Fila nueva `nivel-a-halo-aislado` (interno,
  INDETERMINADO); revisadas `cronos-v3`, `perfil-compuerta` (el núcleo
  kpc sigue sin veredicto) y `contenido-materia-lectura-operativa`.
  Nota I §3.19. Registro: 53 claims. Lo que NO afirma: ni núcleo ni
  contracción convergida; ninguna predicción del modelo operativo para
  el interior de las enanas sale de esta ronda.

- **Ronda de registro del 17-sep: la amplitud de Cronos es UNA
  (A_Sculptor) y cuatro huecos reciben nombre**. Hallazgo de
  consistencia del autor (sesión de verificación), reproducido en el
  repo (`dynamics/cronos_amplitude_validity.py`,
  `results/2026-09-17_cronos_amplitude_validity/`): (α₀⁻¹, ρ_c) entran
  en toda la dinámica solo por A = α₀⁻¹/ρ_c^(3/2), y el repositorio
  llevaba dos cierres incompatibles — el galáctico A_Sculptor = 6.2e-7
  (5E, congelado) y el cosmológico ρ_c = 200·ρ̄_m de µ/η (A ≈ 41.5;
  elección de la nota de teoría del 13-sep) — que difieren en 6.7e7.
  Dentro de un halo NFW de 1e11 M☉ el cosmológico viola la
  subdominancia c²ε_c ≲ |Φ_N| de la que nace (11.5) en todo el halo
  (D = 5.4 en r200, 1e4 en r_s, 3e5 en 2.3 kpc; y por debajo de ~r_s
  rompe también el régimen débil: ε_c = 2.2 en 0.38 kpc) — EXCLUIDO. El
  galáctico la cumple EN POTENCIAL en r ≥ 0.1 kpc y coincide con
  A_max = 1.3·A_S; en un enano de 1e10 M☉ (suavizado 50 pc) deja de
  ser subdominante bajo 0.14 kpc. Corrección de la sesión de código
  (piloto del Nivel A): la subdominancia en potencial NO es
  subdominancia en fuerza — en la cúspide D_F = |c²dε_c/dr|/g_N es
  20–600 veces D_Φ y con A_S vale 0.73 en 1 kpc, 7.4 en 0.4 kpc, 230 en
  0.1 kpc (D_F = 1 en ≈ 0.9 kpc): +c²∇ε_c domina la gravedad dentro de
  ~0.9 kpc del halo de 1e11 M☉, coherente con que A_S se calibró en
  5A/5B para sustituir a la materia oscura en Sculptor con bariones
  solos. Consecuencias: (i) la amplitud operativa es
  A_Sculptor, reutilizada entre frentes; (ii) el sector µ/η de Cronos
  (E1) se computó con el cierre excluido — sus identidades siguen
  exactas para el cierre que declaran (artefacto intacto), pero con
  A_Sculptor ε̄_c(hoy) = 5.3e-18 y µ − 1 = 5.8e-12 en k = 0.2 h/Mpc: la
  cola k² muere por consistencia interna y la cota k² sobre full-shape
  sale de la hoja de ruta; (iii) `mu_eta_cronos` conserva el 200 solo
  para reproducir E1 y documenta el cierre superado. Filas nuevas:
  `cronos-amplitud-unica` (interno), `c-lieb-robinson-identificacion`
  (claim-no-derivado: c ≡ v_LR no tenía fila), `mapa-s-z-convencion`
  (calibrado: S_today = 95, α = 1, declarado en código y ahora en el
  registro), `diccionario-primordial-cosmologico` (hueco-declarado: no
  hay fórmula de (δ₀, m̄, b̄, C₀, ē, f) a (Ω_id,0, ε_Λ, z_trans, α_n,
  κ_lat, η_lat) ni Λ_ten desde V₀), `contenido-materia-lectura-operativa`
  (condicional: el repo es ΛCDM + canales + Cronos; la lectura fuerte sin
  CDM es hipótesis distinta, no implementada). Filas revisadas:
  `mu-eta-cronos` (cierre superado, amplitud ~1e-12),
  `perfil-compuerta` (el medio paso del 2-ago es INDETERMINADO POR
  RESOLUCIÓN, no «cúspide observada»; y usó el cierre excluido),
  `cronos-v3` y `5e-falsacion-cruzada` (amplitud única), `canales-oscuros`
  (fondo con ρ_cdm; mapa S(z) por convención). Sin datos; cálculo de
  consistencia (E8). Registro: 52 claims.

- **Cierre gauge-invariante de las colas del sector Atlas (15-sep,
  noche, E5_Atlas): η_N ≡ 1 — la cola de η que E4 halló viva era de
  GAUGE UNITARIO; la única cola observable (µ_Δ) es inobservable en la
  cota PPN. E5a = B (la forma cerrada preinscrita falla en α_a ≪ λ_K −
  1: la cola es de primer orden en α_a, no de segundo); E5b = A (primera
  confirmación numérica de la escalera, en invariantes)**. Corrección
  del autor (verificación del 15-sep) que alcanza a E3 y E4: los seis
  campos de la escalera son de gauge unitario y la reparametrización
  temporal al gauge newtoniano (ψ → ψ − Ṫ, b → b + T, φ → φ + HT, δ →
  δ + 3HT, l1 → l1 + mT; derivada de δg → δg − L_ξ ḡ sobre el ansatz
  del módulo) actúa al MISMO orden e²: b arranca en n = 1 y ḃ, Hb caen
  en n = 4. Preinscripción congelada ANTES de ejecutar
  (`e81883295dd2`, en un commit que contiene su generador) con el
  control externo del autor declarado (valores calculados fuera del
  repo antes de la congelación; no fijó umbrales). Invariantes Ψ_N = ψ
  + ḃ, Φ_N = φ − Hb, Δ = δ − 3H l1. **E5a**: en los nueve puntos el
  coeficiente de e² de η_N − 1 es exactamente 0 y η_N,0 = 1; identidad
  de torre Φ_N,n = Ψ_N,n hasta n = 8 (prof 16) en (1.05, 0.3) y (1.012,
  1e-6): teorema «sin estrés anisótropo lineal (a_i a^i cuadrático en
  ∂N; (1−λ_K)K² pura traza) ⟹ η_N ≡ 1» fijado; el «µ_loc·η = 1 +
  O(e⁴)» de E4 era la firma de la reparametrización. La cola de µ_Δ
  (respecto de la G local) sigue −α_a e²/c_s² en α_a ≳ λ_K − 1
  (cocientes 1.0002 y 1.025 en α_a = λ_K − 1; 0.52/0.38 en α_a = 0.3)
  pero NO en α_a ≪ λ_K − 1, donde vale −0.752/−0.774/−0.852·α_a·e² en
  λ_K = 1.001/1.012/1.05 (PRIMER orden en α_a; cocientes 751–39648) →
  **B** por la regla, publicado sin retocar; en la cota PPN (1.012,
  1e-6): µ_Δ − 1 = −2.2×10⁻¹⁰ en k = 0.02 h/Mpc, inobservable (umbral
  1e-5 cumplido). **E5b** (arnés adiabático en invariantes; brazo 66.7
  retirado y ventana a ≥ 0.3, calibrados sobre las pendientes
  UNITARIAS publicadas): max|η_N − 1| = 2.5×10⁻¹⁴ sobre la trayectoria
  en los cuatro brazos (k/H0 = 133–400) y s_µΔ/escalera =
  1.026/0.944/0.976/0.986 → **A**: la escalera queda confirmada
  numéricamente (el control unitario da 0.98–1.01 en η y 0.96–1.02 en
  µ_loc). Consecuencias: la lectura física de E4a = B («cola de η viva
  en la cota») queda SUPERADA — el registro se conserva bajo su
  definición preinscrita —; E3b = C y E4b = C permanecen (arneses en
  gauge unitario); «cancelación de Atlas» en pie y «colas inobservables»
  se restaura con más fuerza: η_N ≡ 1 en el sector Atlas y la firma
  sub-horizonte de (µ, η) es solo la del canal Cronos. Lo que el control
  externo NO anticipó: el orden α_a¹ de µ_Δ en α_a ≪ λ_K − 1 (sus puntos
  pequeños tenían α_a = λ_K − 1); sin forma cerrada aquí. Módulo:
  mu_delta_tail_leading (con su régimen de validez); fila nueva
  `atlas-gauge-invariant`, filas `atlas-ppn` (status → interno,
  observable corregido) y `mu-eta-atlas` actualizadas; ATLAS_STATUS de
  dos módulos y docstrings de E3 marcados «gauge unitario». Sin datos.
  Estatuto: derivación interna (E8)
  (`results/2026-09-15_mu_eta_atlas_gauge/`).

- **Verificación del autor de #21 (BBN-G, 15-sep)**: las dos
  transcripciones observacionales (EMPRESS XV Y_P = 0.2402 ± 0.0040,
  arXiv 2506.24050; Cooke+2018 D/H = (2.527 ± 0.030)×10⁻⁵, arXiv
  1710.11129) comprobadas exactas contra los resúmenes primarios y las
  cifras reproducidas de forma independiente (solo Y_P −7.6 ± 4.5 %
  frente a −7.2 ± 4.3 %; pulls −1.67σ/+1.26σ idénticos). El
  «provisional» se levanta en cuanto a valores publicados; los bytes
  oficiales siguen sin ingerir (`official_bytes_verified: false` en el
  dataset, aviso en manifest y artefacto). Fila `bbn-g-empress`
  actualizada; artefacto intacto.

- **PPN del sector Atlas (15-sep, E4_Atlas): α_a ≤ 8×10⁻⁷ desde el giro
  solar y los Residuos en forma limpia — pero la cola O(e²) de η NO se
  apaga: E4a = B (hallazgo estructural); E4b = C (el cierre de E3b sigue
  abierto)**. Preinscripción congelada ANTES de ejecutar
  (`39b9f56b8eae`, en un commit que contiene su generador; una
  congelación previa inválida y su corrida se deshicieron y quedan
  declaradas en el commit 2/3). α₁, α₂ de Einstein-aether (Foster &
  Jacobson 2006) en el límite khronométrico c_ω → ∞, con el mapeo al
  sector del tratado α_a = α, λ_K = 1 + λ, ξ = 1 ⇔ β = 0 verificado en
  diez identidades (c_s² y G_cosmo/G_N de #18 reproducidos):
  **α₁ = −4α_a, α₂ = −α_a/2 + O(α_a²)**. Cotas de campo débil (LLR
  |α₁| < 1e-4, giro solar |α₂| < 4e-7; TRANSCRITAS, con aviso de
  procedencia): **α_a ≤ 8.0×10⁻⁷** (gobierna α₂; de α₁: 2.5e-5), casi
  independiente de λ; la corrección −α_a/2 a G_cosmo/G_N − 1 es 2×10⁻⁵
  relativa a −(3/2)ε_K: los Residuos quedan en forma limpia. PERO la
  escalera exacta en (λ_K, α_a) = (1.012, 1e-6) da un coeficiente
  COMPLETO de e² en η − 1 de **4.58**, frente a 3.5×10⁻⁸ del residuo del
  polo: la cola no se apaga con α_a → 0 (4.58/4.59/4.71 en α_a =
  1e-6/1e-4/1e-3; 4.51/4.58/4.84 en λ_K = 1.001/1.012/1.05 a α_a =
  1e-6) y µ_loc − 1 = −(η − 1) a cuatro cifras, es decir µ_loc·η = 1 +
  O(e⁴): la cola vive en Ψ y Φ obedece Poisson a O(e²). Magnitud
  (z = 0, e = (H0/c)/k): η − 1 = 1.3×10⁻³ en k = 0.02 h/Mpc, 2.0×10⁻⁴
  en 0.05, 5×10⁻⁵ en 0.1 — alcanza el umbral preinscrito de
  observabilidad (1e-3) → **E4a = B**. La expectativa del mapa («colas
  de sonido inobservables, η − 1 ~ 3×10⁻⁸») usaba solo el residuo del
  polo, que en α_a ≪ λ_K − 1 no es el término dominante (la expansión
  P/(λ−1) + Q de E3 no aplica ahí). CONDICIONADO: el hallazgo descansa
  en la escalera, cuya confirmación numérica independiente sigue
  abierta (E3b/E4b = C); el orden de límites (α_a → 0 con c_s → ∞ y
  después λ_K → 1) no restaura η = 1 de GR — estructura de la clase
  khronométrica que queda declarada, no explicada. E4b (E3b
  re-preinscrito con ajuste e² + e⁴): k/H0 = 133.3 y 200 pasan (s_η
  ×0.945/0.973, s_µ ×0.902/0.952), pero k = 66.7 (e ∈ [0.01, 0.02]) no
  separa e² de e⁴ (s_η ×0.82, s_µ ×0.69) → **C** por la regla; no se
  retoca (lección para una preinscripción futura: ese brazo no sirve
  para un ajuste de dos parámetros). Módulo: ppn_alpha1, ppn_alpha2,
  alpha_a_max_from_ppn; fila `mu-eta-atlas` actualizada (PPN ingerido)
  y fila nueva `atlas-ppn`. Sin datos observacionales nuevos; Λ_sc ~
  M_P√α_a ~ 1e-3 M_P en la cota (H.2.2). Estatuto: derivación interna
  (E8) (`results/2026-09-15_mu_eta_atlas_ppn/`).

- **Contraste de los Residuos vía BBN (14-sep, frente 6): G_cosmo/G_N
  libre sobre Y_P de EMPRESS XV + D/H — DESENLACE A (banda compatible,
  sin identificación), PROVISIONAL hasta verificar la procedencia de
  los datos**. Preinscripción congelada ANTES de leer los valores
  (`ec3c8f48597c`, en un commit que contiene su generador). Respuesta
  de las abundancias DERIVADA con PRyMordial (código BBN público,
  clone @ 725d8a8): G_cosmo entra SOLO en la tasa de expansión (masa
  de Planck reescalada con η_b fijo); Y_P ∝ G^0.358, D/H ∝ G^0.977;
  sistemático nuclear NACRE II − PRIMAT en D/H = +0.059e-5, usado como
  σ_th. Predicción: δ_G = (2ξ−α_a)/(3λ_K−1) − 1 = −1.77 % (ε_K = 0.012,
  α_a = 0, ξ = 1). Datos: Y_P = 0.2402 ± 0.0040 (EMPRESS XV), D/H =
  (2.527 ± 0.030)e-5 (Cooke+2018), priors ω_b (Planck 2018) y τ_n
  (PDG) — CINCO VALORES PUBLICADOS TRANSCRITOS: arXiv, INSPIRE, DOI y
  revistas están denegados desde el entorno, los bytes oficiales no se
  han verificado, y el manifest, el schema_report y el artefacto lo
  declaran; la verificación es tarea del autor y hasta entonces el
  desenlace es provisional. Brazo principal (δ_G libre, N_eff = 3.044,
  ω_b y τ_n marginalizados de forma exacta): **δ_G = +0.003 ± 0.025,
  CI95 [−0.045, +0.053]** — el −1.8 % ∈ CI95 (a −0.8 sd del central) y
  0 ∈ CI95 → A. Brazo 0 (SM): pulls Y_P −1.67σ y D/H +1.26σ, χ² =
  4.0 con 2 datos. Brazo 4 (una sonda): solo Y_P da −0.072 ± 0.043 y
  solo D/H +0.036 ± 0.031 — tensión interna de 2.0σ (la conocida entre
  el helio bajo de EMPRESS y el deuterio con tasas PRIMAT): el Y_P bajo
  «apunta» al signo del modelo, pero el conjunto no favorece signo
  alguno y el signo del central no es señal (E13). Brazo 2
  (degeneración G ↔ N_eff, solo informa): cresta dΔN_eff/dδ_G = −6.5
  (la correspondencia por época, 6.1–7.4, reproducida), marginal
  δ_G = +0.11 ± 0.13. Control con Y_P de Aver+2021: +0.016 ± 0.024.
  Lo que cambia en el frente 6: el dato vigente pasa de la cota de
  Alvey+2020 (0.99 +0.06/−0.05) a una banda propia bajo preinscripción
  con la misma conclusión (compatible, sin detección); (9.5) y
  residues_test no cambian. Fronteras: ξ_e no modelada; N_eff casi
  degenerado con G; α_a = 0 en la predicción; transcripción pendiente
  de verificación. Estatuto: contraste interno bajo preinscripción
  (E8) sobre valores publicados transcritos — no demostración física
  (`results/2026-09-14_bbn_g/`).

- **Canal Atlas, cola O(e²) CON el sector de velocidades (13-sep, noche
  2, E3_Atlas): residuos del polo DERIVADOS (E3a = A); confirmación
  numérica E3b = C bajo la regla congelada — publicado sin reajuste**.
  Preinscripción congelada ANTES de ejecutar (`7fb31910a086`, en un
  commit que contiene su generador), con la predicción independiente
  del autor citada (17.07·e² en el punto del arnés). Escalera exacta
  del modo creciente, t^g·Σ c_n t^{−n/3}, sobre el sistema lineal
  completo (ξ = 1; sin truncación cuasi-estática): orden dominante
  µ₀ = 1/(1−α_a/2) y η₀ = 1 exactos en toda la malla; coeficiente de
  e² en (1.05, 0.3): η − 1 → 17.0735 (predicho 17.07), µ_loc − 1 →
  −11.361. Residuos del polo 1/(λ_K−1) por extrapolación cúbica en
  h = λ_K − 1: **P_η = 3α_a/(2−α_a)** (a 4e-16) y **P_µ =
  −P_η·p(2p−1)/3** (a 1e-8) en α_a = 0.1/0.3/0.6; partes regulares
  Q_η = 4.97/6.09/8.36, Q_µ = −4.98/−6.23/−9.42. Lectura revisada
  respecto de #18: el polo es FÍSICO (horizonte de sonido del khronon,
  parámetro pequeño aH/(c_s k)); la truncación QS exagera su residuo
  (2 frente a P_η: ×3.8 en α_a = 0.3) y pierde la dependencia en α_a; el
  «×28» de #18 era un cociente ventana-promediado frente a un arnés
  cuyas ICs QS-consistentes excitan los modos oscilatorios del khronon
  — el control lo muestra: η − 1 oscila entre −4.6e-2 y +5.4e-2 en la
  ventana; el arnés E2 no medía la cola. Arnés con ICs ADIABÁTICAS
  tomadas de la escalera: pendientes s_η = 17.80/17.41/17.23 y s_µ =
  −12.13/−11.72/−11.53 (k/H0 = 66.7/133.3/200), al 0.9–6.8 % de la
  escalera y ninguna compatible con la QS truncada (46.2, −3.79); dos
  brazos PASS, pero el de mayor e (e ≤ 0.02) da exponente log-log 2.14
  ∉ [1.9, 2.1] — curvatura O(e⁴) que el umbral congelado no calibró —
  y la regla clasifica **E3b = C**. No se retoca: estatuto «derivación
  exacta de la escalera, pendiente de confirmación numérica
  independiente»; recalibrar e_fit_max o ajustar con término e⁴ es
  materia de una preinscripción futura. Módulo: tail_pole_residues,
  eta_tail_physical y mu_local_tail_physical (SOLO el residuo del polo;
  Q no es despreciable: en α_a ≈ λ_K − 1 domina); eta_tail_coefficient
  marcada como QS truncada, no física. Magnitudes ilustrativas (z = 0,
  e = (H0/c)/k): (1.05, 0.3) → η − 1 = 7.6e-4 en k = 0.05 h/Mpc;
  (1.012, 0.012) → 2.7e-4 (solo polo: 6.7e-5). Fila `mu-eta-atlas`
  actualizada («colas pendientes» → «residuo del polo derivado; partes
  regulares y confirmación numérica pendientes»). Sin datos; ξ = 1;
  fronteras declaradas. Estatuto: derivación interna (E8)
  (`results/2026-09-13_mu_eta_atlas_tail/`).

- **Primera aplicación del pipeline SN a Dovekie REAL (13-sep):
  DESENLACE INDETERMINADO bajo la regla congelada — publicado sin
  reajuste**. Preinscripción congelada ANTES de la primera lectura de
  la columna MU (`f630834326c0`, en un commit que contiene su
  generador), citando por sha256 el PASS de mocks de #15 como
  precondición; doble barrera ejecutable en el ejecutor. Cinco brazos:
  (1) benchmark SN-only ΛCDM like-for-like con el chain oficial
  nautilus de DES-Dovekie (ingerido con manifest: 16384 filas, mismo
  soporte de prior [0.10, 0.50]): Ω_m propio = 0.3305 (+0.0154
  −0.0150) frente a 0.3306 ± 0.0154 oficial, **Δ = −0.005σ** — el
  pipeline reproduce el número oficial sobre los bytes oficiales;
  (2–5) ΛCDM y MCMC sobre Dovekie + CC (31) + BAO DESI DR2 (6), n =
  1857, con STAT+SYS principal y STATONLY de robustez, emcee 32×3000
  semilla 42, convergidos. STAT+SYS: χ²_ν(ΛCDM) = 0.893, Ω_m = 0.3295 ±
  0.0137, H0 = 67.77 ± 0.61; MCMC gana Δχ²_min = 0.04 con dos
  parámetros más → ΔAIC = +3.96, ΔBIC = +15.01 pro-ΛCDM; ε_Λ = +0.018 ±
  0.037, CI95 [−0.044, +0.091] ∋ 0. STATONLY: ΔAIC = +3.85, ΔBIC =
  +14.90, ε_Λ = +0.012 ± 0.037. La regla preinscrita (orden C → B → A →
  INDETERMINADO) descarta C (sin tensión) y B (sin preferencia); A
  exigía además σ(ε) ≥ 0.04 (posterior dominado por el prior de σ =
  0.05) y se obtiene 0.0371 — el ÚNICO criterio de A que no se cumple;
  el umbral se fijó sin calibración conjunta previa (los mocks de #15
  eran SN-only). La regla no se retoca: el desenlace es INDETERMINADO
  y se publica con el mismo peso que cualquier otro; una futura
  preinscripción distinta podrá recalibrar esa puerta, esta corrida
  no. Lectura honesta de los números (no del veredicto): las SNe
  Dovekie no identifican ε_Λ y el fondo MCMC no es preferido —
  coherente con la nota estructural de 6A (z_trans ≈ 9). Roles
  intactos: Dovekie real = primera aplicación · Unite = benchmark
  armonizado, NO replicación independiente · Union3 = contraste
  externo · Pantheon+ = disección. Estatuto: comprobación interna del
  pipeline sobre datos reales bajo preinscripción (E8) — no
  demostración física (`results/2026-09-13_dovekie_real/`).

- **Validación por mocks del pipeline SN Dovekie (12-sep, PR #15):
  las cuatro puertas preinscritas en PASS y la barrera de datos
  reales armada**. Preinscripción congelada ANTES de ejecutar puerta
  alguna (`d7cbabdc6d9f`), en un commit que contiene su generador
  (lección del 5E v1). Alcance DECLARADO: nuestro pipeline entra a
  nivel HD + covarianza; los 25 mocks fotométricos DES
  (1_SIMULATIONS @ c9a4fcaf) validan las etapas DES aguas arriba
  (SALT3 + BBC) y quedan registrados sin ingerir; la validación
  propia usa 25 realizaciones a nivel HD con la cosmología inyectada
  de los mocks DES (Ω_m = 0.315, ε = 0), los z del HD real
  (N = 1820, VERIFICADO POR BYTES — la cifra 1828 del traspaso era
  errónea) y la covarianza oficial, sin leer jamás la columna MU
  real. Resultados: (1a) fórmula χ² equivalente a la oficial
  ejecutada desde los bytes del release (max |Δχ²| = 1.5e-9;
  conteo 1820 idéntico en ambos parsers y ambos npz); (1b)
  integrador de producción O(h⁴) vs cuadratura independiente
  (max |Δμ| = 1.9e-6 mag); (2) media de pulls de Ω_m = +0.051
  (cota 0.6 = 3·SEM); (3) cobertura k68 = 17/25 ∈ [12, 21],
  k95 = 23/25 ∈ [21, 25] — no se detecta una descalibración
  incompatible con el tamaño de la muestra de mocks; (4) sin falsa
  preferencia: mediana ΔAIC = +3.94 y ΔBIC = +14.95 pro-ΛCDM con
  n(Δ<0) = 0, 0 ∈ CI95(ε) en 25/25, mediana p50(ε) = +0.015 (el
  centro del prior, como preinscribía la nota). BARRERA EJECUTABLE:
  el HD real (columna MU) solo es accesible tras este PASS citando
  la preinscripción por sha256 — vigilada por candado en la suite.
  Roles declarados: mocks = validación · Dovekie real = primera
  aplicación · Unite = benchmark armonizado, NO replicación
  independiente · Union3 = comprobación externa · Pantheon+ =
  disección de Unite. Estatuto: validación interna del pipeline
  (E8) — habilita consumir el dato real, no afirma nada sobre él
  (`results/2026-09-12_dovekie_mocks/`).

- **Sector perturbativo (12-sep): primera predicción out-of-sample
  del crecimiento — DESENLACE A, el aburrido preinscrito**. Con la
  preinscripción congelada ANTES de computar (desenlace esperado:
  fσ8^MCMC ≈ fσ8^ΛCDM dentro de la banda del prior de ε_Λ — control
  de consistencia, NO fracaso), el crecimiento lineal integrado
  EXACTO (extended_likelihoods.growth_D_f, no Linder) propagado
  sobre el posterior de fondo CC+BAO+SNe (ajuste v1 corregido, SIN
  crecimiento — la comparación RSD es out-of-sample y aquí no se
  ajusta nada, guardia ejecutable) da max_z |R_p50(z) − 1| = 4.3e-8
  frente a la envolvente del prior 6.4e-7, y Δχ²_oos = −8.5e-7 sobre
  11 puntos RSD (σ8 externa declarada, idéntica en ambos brazos). La
  predicción con cero parámetros nuevos es la razón R(z) (σ8 se
  cancela). NOTA ESTRUCTURAL heredada de 6A: con z_trans ≈ 9 y la
  transición normalizada hoy, ni el fondo ni el crecimiento lineal
  sondean ε en esta parametrización. El orden epistemológico del
  objetivo discriminante queda declarado, no ejecutado (ε_c/Atlas →
  µ, η → observables → datos; PROHIBIDO elegir µ, η desde lensing).
  Artefacto versionado con banda, semilla y sha256 de la
  preinscripción: `results/2026-09-12_perturbations_fsigma8/`.
  Estatuto: control de consistencia interna del sector lineal sobre
  el fondo (E8) — no validación del modelo frente a ΛCDM.

- **Registro canónico de claims (12-sep): la trazabilidad se GENERA,
  no se duplica**. `docs/claims_registry.yaml` pasa a ser la fuente
  única (39 claims: entidad, ley, derivación, implementación, test,
  observable, dataset, falsador, estatuto v35.1, categoría,
  artefacto); `scripts/make_traceability.py` genera la matriz
  clásica y la vista entidad → ley → observable → evidencia para la
  v36, y el test de no-divergencia hace imposible que un cambio de
  estatuto (#13, #15, 5E) deje dos documentos contradictorios. Las
  filas negativas llevan TRES categorías diferenciadas y fijadas por
  test — resultado-negativo (6A; #13 desenlace A; ajustes v1/v2) ≠
  claim-no-derivado (λ = 10, depende de τ(S)) ≠
  experimento-no-ejecutado (5E, fallo cerrado) — y FRB queda
  excluido de forma ejecutable hasta tener dataset con DOI,
  observable consumido y relación con el parámetro bariónico.

- **Sector perturbativo (13-sep): µ(k,a), η(k,a), Σ(k,a) DERIVADOS del
  canal Cronos, canal Atlas declarado, E1 = A y un hallazgo estructural
  sobre el cierre 'physical'**. Desde los objetos declarados del tratado
  (Ley de Cronos débil 11.1, geodésica 11.2, Gea 9.3), con tres cierres
  nombrados y sin campos ni parámetros nuevos: µ − 1 = ε̄_c(a)·(ck/aH)²/
  Ω_m(a), η = 1/µ (η − 1 = −(µ−1) a segundo orden), Σ = (1+µ)/2
  (Σ − 1 = (µ−1)/2 exacto), cola k², amplitud ∝ α₀⁻¹, límite GR exacto —
  identidades verificadas a precisión de máquina; ε̄_c sale de la
  función CANÓNICA cronos_v3.epsilon_c (una sola fuente para fórmula y
  cota) y la linealización es su derivada (d ln ε_c/d ln ρ = 3/2,
  testeado). Preinscripción congelada ANTES de computar: E1 aburrido
  (≤ 1e-3, cierre comoving), E2 identidades, E3 cadena halos → α₀⁻¹ →
  µ → observables DECLARADA y NO EJECUTADA, tabla a mano de la nota de
  teoría «a verificar». Resultados con α₀⁻¹ = 1e-6 (la COTA 11.5
  saturada — límite superior, no medida): **E1 = A**, max |R_µ − 1| =
  1.55e-4 en k ≤ 0.2 h/Mpc, z ≤ 2 — el sector lineal no inventa señal
  (µ − 1 = 9.7e-5 en z = 0, k = 0.1). La tabla de la nota se recomputó:
  z = 0 y z = 1 correctas (×0.8–1.1); la columna z = 3 del cierre
  physical estaba SOBREESTIMADA ×3–4 (5e-2 → 1.25e-2 en k = 0.1) — las
  cifras citables son las calculadas. HALLAZGO ESTRUCTURAL no previsto:
  el cierre 'physical' (ρ_c = 200·ρ̄_m(0)) con α₀⁻¹ en la cota NO es
  perturbativo — µ − 1 ∝ (1+z)^{7/2} alcanza 1 en z = 8.4 (k = 0.2) …
  51 (k = 0.01), ε̄_c ≥ 1 para z ≳ 125, el propio fondo supera ρ_c para
  z > 4.85 y la ODE de crecimiento diverge (el código FALLA CERRADO,
  nunca publica NaN). Consecuencia enunciable sin datos: bajo 2b una
  amplitud viable exige α₀⁻¹ ≪ 1e-6 — la consistencia del sector lineal
  acota 2b por debajo de la cota galáctica, discriminador interno más
  fuerte de lo que la nota estimaba; el criterio «200× la media»
  favorece conceptualmente el cierre comoving. Atlas: gancho con
  coeficientes O(1) PENDIENTES (frente 3), contribución no computada.
  Sin datos: la prohibición «µ, η nunca desde lensing» es ejecutable
  (test); growth_D_f acepta µ(a) y con µ ≡ 1 es idéntico bit a bit;
  perturbations.mu_modifier/eta_modifier quedan declarados placeholders
  no derivados. Artefacto: `results/2026-09-13_mu_eta_cronos/`.
  Estatuto: derivación interna con cierres declarados (E8) y predicción
  sin contraste — no detección, no validación; amplitud = límite
  superior.

- **Canal Atlas de µ/η DERIVADO desde la acción (13-sep, frente 3):
  desenlace A — la firma sub-horizonte se cancela**. Re-derivación
  simbólica (sympy) desde la Acción de Gea (9.1) + Término de Cronos
  (9.4) en gauge unitario con polvo, sin objetos ajenos, bajo
  preinscripción congelada: las ONCE identidades E1 reproducidas (Sello
  G_cosmo = 2G_B/(3λ_K−1); δ = j0+3φ; µ_QS = 2ξ/[(2ξ−α_a)+3(3λ_K−1)e²];
  η_QS racional; µ_sub = 1/(1−α_a/2ξ); η_sub = 1; GR; G_growth = G_local
  = G_B/(ξ−α_a/2) — la G estática calculada de forma independiente en
  Minkowski con fondo vacío, registrando el residual de Jeans de un
  fondo uniforme no autoconsistente; c_s² = ξ(2ξ−α_a)(λ_K−1)/(α_a(3λ_K−1));
  coef. cinético ∝ (3λ_K−1)/(λ_K−1); c_T² = ξ — sector tensorial añadido
  a los scripts originales). E2, integración del sistema lineal COMPLETO
  con relajación al modo creciente (a_start = 1e-3, pureza por
  constancia de p): µ_num/µ_QS − 1 = +2.8e-04/-5.3e-04/+5.9e-05, η_num − 1 = +3.0e-04/+4.6e-04/-3.3e-05,
  p_num = p_QS = 1.1342 a 6e-04 (k/H0 = 66.7/200/600; umbrales 1 %).
  RESULTADO: el offset α_a/(2ξ) se CANCELA exactamente contra la
  renormalización de la G local — el canal Atlas no deja firma
  sub-horizonte en (µ, η) al orden dominante y la cola k² del canal
  Cronos queda como la ÚNICA firma sub-horizonte del sector
  perturbativo; la expectativa previa «µ_Atlas − 1 = O(1)·ε_K» queda
  SUPERADA (ε_K entra en el fondo: G_cosmo/G_local = (2ξ−α_a)/(3λ_K−1)
  ≈ 1 − (3/2)ε_K − α_a/2, que BBN acota como combinación — fila de los
  Residuos refinada). Dos precisiones: (i) η_QS es 0/0 en λ_K = 1 exacto
  (a e finito daría 1/3): el límite GR toma e → 0 primero; (ii) la cola
  QS de η lleva el polo 1/(λ_K−1) (~170 con ε_K = 0.012), pero el
  sistema completo la da ×~28 menor a e = 0.01 (3.0e-4 frente a
  8.3e-3): el polo es un artefacto de la truncación QS al nivel medido
  y los coeficientes reales de las colas siguen siendo frontera
  declarada (sector de velocidades), junto con el régimen
  superhorizonte, las cotas PPN sobre (ε_K, α_a) y el acoplamiento
  fuerte. Erratum candidata para la v36 (H.2.2): c_s² diverge, no se
  anula, cuando α_a → 0 a λ_K fijo (decisión del autor). Artefacto:
  `results/2026-09-13_mu_eta_atlas/`. Estatuto: derivación interna
  verificada (E8); teoría pura, sin datos.

## Sin publicar — agosto de 2026

- **Crosscheck JAX del fondo (19-ago, 6A prioridad 3): equivalencia
  bajo puertas predeclaradas, y un integrador de producción cazado y
  corregido**. Implementación INDEPENDIENTE en JAX (float64,
  Gauss-Legendre espectral; cero imports de las implementaciones
  NumPy — regla vigilada por test; solo fórmulas declaradas del
  Ap. A + constantes físicas explícitas) de E, H, D_H, D_M, D_V,
  D_L, μ, el mapa S↔z y el vector DESI + χ². Puertas predeclaradas:
  max |ΔX/X| < 1e-8, RMS < 1e-10, |Δχ²| < 1e-8. La PRIMERA ejecución
  (registro en crosscheck_pre_fix.json, con su nota de procedencia:
  se generó con el runner aún sin commitear — declarado) midió el
  integrador DESI de producción (trapecio + interp lineal) en 4.9e-8
  — sobre la puerta — con efecto ≤ 2.8e-6 en los χ² de los argmin
  publicados (veredicto 6A robusto); en vez de relajar la puerta se
  corrigió el integrador a O(h⁴) — verificación contra scipy.quad
  REGISTRADA en el artefacto (integrator_vs_quad: 5.8e-15 en DM,
  fiducial y rincón, con candado < 1e-13) — y se regeneraron los
  artefactos DESI: números publicados idénticos a 3 decimales.
  Resultado final: bloques E/H/D_H y S↔z a precisión de máquina
  (4e-16), vector DESI a 1.2e-14, |Δχ²| ≤ 2.2e-12 en los argmin
  PUBLICADOS (≤ 6.9e-11 incluyendo el rincón de estrés, que no es un
  argmin publicado) — TODAS las puertas PASS. El integrador SNe de
  producción (trapecio 2048 puntos, rondas v1/v2 ya publicadas) se
  midió en 3.0e-6 relativo (≤ 6.6e-6 mag en μ — despreciable frente
  a σ_μ ~ 0.1): publicado como medición sin puerta, sin tocar una
  ronda fusionada (results/2026-08-19_jax_crosscheck/). La ronda pasó
  su revisión adversarial (15 confirmados + 1 parcial, 0 refutados,
  todos aplicados: guard del borde z = 0, test del integrador real,
  independencia por AST, procedencia del registro pre-fix, cotas «≤»
  redondeadas hacia arriba, atribución del |Δχ²| corregida).
  Estatuto: validación interna de implementación (E8) — equivalencia
  numérica entre dos implementaciones, no validación física.

- **Frente 2 (19-ago): las β de Fokker-Planck derivadas — desenlace A
  en el punto preinscrito, y la revisión adversarial destapa la
  cascada en el régimen físico (adenda δ0)**. La reducción canónica
  de la jerarquía de la Def. 4.4 (Polchinski d = 0 con cierres
  DECLARADOS: a = b = ½, truncamiento cúbico con sistemático
  cuártico, sector η O(δ0⁶), diccionario τ no derivable del corpus
  recogido) produce β_M0² = −8aB − 2bM0⁴, β_B = −24aC0 − 8bM0²B,
  β_C0 = −6b(B²+2M0²C0), validadas de punta a punta (jacobiano
  numérico, suavizado gaussiano exacto, FP exacta vía Hopf-Cole; el
  control de deriva prometido, publicado — sustitución
  Langevin→exacto declarada). Los CUATRO desenlaces se
  preinscribieron antes del primer autovalor; en el punto preinscrito
  salió A: espectro de M = ∂β/∂λ enteramente real (silla, sin
  cascada) con dD/dt = +28 > 0 (el signo cambia en g = 2.75 —
  negativo en 6/21 puntos —, el par complejo solo existe para
  g > g* = 8.19, y la conjunción rotación + hundimiento de D
  (Obs. 8.6) vive solo en ese borde; en g = 10, τ* = 0.233 publicado
  como dato). **La revisión adversarial (14 hallazgos confirmados, 0
  refutados) encontró el HIGH: el punto preinscrito escondía
  δ0 ≈ 1** — por la covarianza exacta β(D_s·λ) = σ·D_s·β(λ; b·k), el
  eje g del barrido ES el eje δ0 del escalado (3.2), g_ef = δ0⁻³ — y
  en el régimen perturbativo del corpus (δ0 < δ0* = 0.496) la misma
  reducción canónica SÍ rota y hunde D a la vez. Punto físico
  δ0 = 0.1: s0(τ=1) = 4.946, τ* = 0.276; contrafactual con las
  reglas preinscritas: **B** (declarado como contrafactual — el
  desenlace A preinscrito no se reclasifica; el defecto de diseño de
  la preinscripción se corrige por adenda, no reescribiéndola). El
  mecanismo de la cascada DSI tiene por primera vez una realización
  DERIVADA en el régimen del corpus; **λ = 10 sigue siendo
  calibración** (s0 depende del diccionario τ, no derivable aún).
  Todo con candados de preinscripción, no-ajuste y recomputación
  (results/2026-08-19_front2_fp_beta/).

- **Frente 6A (18/19-ago): DESI DR2 BAO — likelihood validada,
  benchmark superado a 0.04σ y contraste uniforme pro-ΛCDM**. El
  contrato «datos ≠ likelihood ≠ modelo» cruzado con artefactos:
  guard runtime require_available (manifest + estado + esquema +
  sha256 en cada carga científica); equivalencia de χ² contra Cobaya
  3.6.2 (max |Δχ²| = 1.85e-13, identidad de datos COMPUTADA por
  sha256: 16/16 ficheros idénticos a bao_data @ v2.6, el pin de
  Cobaya); benchmark ΛCDM propio vs oficial ANTES del MCMC — con el
  fondo normalizado, Ω_m ES la fracción de materia del ΛCDM plano:
  0.2971 vs 0.2975 ± 0.0086 = 0.04σ, puerta predeclarada PASS; y el
  contraste con r_d como calibración COMÚN (el MCMC no deriva la
  física pre-recombinación): en DESI_ALL y los 7 leave-one-bin-out,
  Δχ² ∈ [−0.33, −0.06] y ΔBIC ∈ [+4.47, +4.90] pro-ΛCDM — veredicto
  UNIFORME, χ²_M como mínimo VERDADERO sobre el cierre del soporte
  del prior (argmin en la frontera ε = −0.05, z_trans = 1 en las 8,
  publicado), ningún bin decisivo en ninguno de los dos modelos
  (incluido lrg-z1 ≡ LRG2), ε_Λ dominado por el prior TRUNCADO
  (cociente de anchuras ≥ 0.99). Razón estructural computada en el
  artefacto: con z_trans = 8.9 y la transición normalizada hoy,
  ε = 0.05 altera E(z ≤ 2.33) en ≤ 4.3e-7 relativo sobre TODO el
  rango, y el residuo χ² tras reabsorber (Ω_m, H0·rd) es 7.6e-11 —
  BAO DR2 no es el test sensible de ε_Λ en esta parametrización; lo
  que castiga es la parsimonia. Mismo veredicto que la repetición
  v1/v2 con el fondo corregido. Candados que ATAN artefacto a código
  (χ² recomputado offline en cada argmin publicado, ancla oficial
  literal, estructural y prior truncado recomputados)
  (results/2026-08-18_desi_dr2_background/).

- **Revisión adversarial del frente 6A aplicada (19-ago)**: seis
  lentes + un verificador independiente por hallazgo — 36
  confirmados, 1 parcial, 0 refutados; el veredicto pro-ΛCDM
  sobrevivió a todos, los números publicados no. Corregido: (1) la
  ronda afirmaba correr sobre el fondo normalizado sin contenerlo —
  la corrección (a29e89f) vivía en una rama sin fusionar; fusionada
  aquí con su suite de invariantes (H(0) = H0 vigilado); (2) los
  χ²_M publicados no eran mínimos del modelo (el refinado sin cotas
  escapaba del soporte del prior) — ahora multistart acotado con
  argmin y frontera publicados; (3) «semilla 42» no reproducía las
  cadenas (emcee 3 usa el estado global de numpy, sin sembrar) —
  ahora cadenas bit-idénticas y test de determinismo; (4) la «razón
  estructural» publicaba el valor de UN punto (z = 2.33) como cota
  del rango, y CHANGELOG/nota citaban un «≤ 3e-5» que no salía de
  ningún cómputo — ahora máximo sobre la malla + residuo tras
  reabsorber, en el artefacto y con candado; (5) la identidad de
  datos y el «logpdf = 0 exacto» eran cadenas fijas — ahora
  computados; (6) el packages path de Cobaya era una ruta efímera de
  sesión — ahora COBAYA_PACKAGES_PATH + script de recreación
  documentado y ejecutable.


- **Frente 5E preinscrito y bloqueado por datos (16/17-ago)**. La
  falsación cruzada Sculptor ↔ SPARC queda CONGELADA antes de tocar
  SPARC: preinscripción computacional (A = 6.201589e-7 (M⊙/pc³)^(-3/2)
  calculada por la función canónica en el commit del merge del PR #9,
  con hipótesis, estadísticos, cortes, subconjuntos y alcance del
  veredicto precomprometidos), configuración inmutable
  (dataclass frozen) que el análisis recibe y no puede estimar,
  candados ejecutables contra tuning (sin fit de A, sin A por
  galaxia, sin selección por Δχ²), pipeline completo de funciones
  puras (cuadratura, χ², B_inner/F_outer/ley ×5, bootstrap
  congelado, A_fitted = False vigilado) testeado con fixtures
  sintéticos sin red, e ingesta reproducible con manifest de
  procedencia y checksum abierto. El reintento de las fuentes
  (astroweb.cwru.edu, VizieR) devolvió CONNECT 403: **el 5E
  observacional queda ABIERTO por ausencia de datos ingeridos**
  (regla de fallo preinscrita — sin fixtures, sin mirrors, sin
  veredicto observacional; el 5C estructural no se eleva).

- **Frente 5, paso 5C estructural + objetivo ρ_id (14-ago)**. La
  mitad del 5C que no necesita datos: en discos exponenciales el
  término de Cronos tiene forma fija v_cronos² ∝ x·e^(−3x/2) (pico en
  x = 2/3), así que aportar V km/s donde la discrepancia de masa vive
  (x ≳ 3) cuesta ×5·V en x = 2/3, PARA CUALQUIER amplitud A — un
  bulto interior incompatible con el carácter bariónico de los discos
  internos densos que la literatura reporta (hipótesis declarada, sin
  ingesta; la confrontación por galaxia es el pendiente). Con la A
  concreta que Sculptor exige, la malla declarada (Σ0 ∈ [50, 800]
  M⊙/pc² × R_d × ζ; los LSB reales bajan más — allí el término se
  hace despreciable y no explica nada) da v_cronos/v_bar hasta ×6.3
  en el pico y 2-82 km/s en x = 4: bultos donde el disco es denso,
  nada donde no lo es. Veredicto estructural 5E (parcial): el término
  débil no puede ser el mecanismo galáctico común; la carga queda en
  ρ_id, y Sculptor la fija como CURVA de degeneración ρ0(r_c)
  medible (M_id(<347 pc) = 1.78e7 M⊙; en el r_c = 0.30 kpc del
  corpus: ρ0 = 0.176 M⊙/pc³). Instrumento de perfiles binados listo
  con autoprueba sintética (la ingesta de Walker+09 y del catálogo
  SPARC sigue bloqueada por el proxy — pendiente declarado con el
  hueco de checksum abierto).

- **Frente 5, medio paso 2 (10-ago): Sculptor contra el potencial
  débil (5A/5B/5D)**. Una sola Φ_eff = Φ_N − c²·ε_c desde la Ley de
  Cronos (Def. 11.1 + Prop. 11.2), Jeans esférico con β constante y
  proyección validados contra la identidad analítica del Plummer
  (error < 2e-3). El resultado, publicado tal cual bajo las DOS
  lecturas declaradas de la ec. (11.5) (literal: solo α₀⁻¹, ρ_c
  libre; subdominancia: c²ε_c ≲ |Φ_N|, de la que la cota nace): solo
  estrellas dan σ_N = 2.1-3.6 km/s; bajo subdominancia el término
  débil de Cronos queda falsado como explicación de Sculptor
  (techo √2·σ_N ≤ 5.1 frente a σ_obs ≈ 9-10); bajo la literal no hay
  violación numérica, pero el término solo alcanza σ_obs como
  potencial DOMINANTE (c²ε_c = ×8-×26·|Φ_N|), el régimen que la
  justificación de la cota excluye. Sculptor no mide ρ_c: mide
  A = α₀⁻¹/ρ_c^(3/2) (con α₀⁻¹ en su cota, ρ_c ≲ 1-2 M⊙/pc³,
  desigualdad unilateral — 5E sigue abierto). La carga explicativa
  queda cuantificada en ρ_id (M_1/2 ≈ 2e7 M⊙ dentro de r_1/2 ≈ 347
  pc), sin perfil derivado a escala dSph — hueco declarado. Datos
  globales de Walker et al. 2009 con procedencia y pendientes
  declarados (`dynamics/dsph_data.py`).

- **Corrección de normalización del fondo (10-ago)**: la forma legacy
  de Λ_rel anclaba Λ0 en el punto medio de la transición (sin dividir
  por F(0)) y congelaba Ω_Λ0 con Ω_m = 0.300 a nivel de módulo —
  H(0) ≈ 1.0042·H0 en el punto fiducial (validate_all imprimía 70.09
  con H0 = 69.8) y clausura no plana al variar Ω_m; en las corridas
  legacy el sesgo de F(0) era SOLO del brazo MCMC (ε hacía doble
  papel). Hoy: transición normalizada hoy (Ω_Λ_rel = Ω_Λ0·F(z)/F(0)) y
  clausura plana por llamada ⟹ H(0) = H0 exacto para todo parámetro
  admisible (dz > 0 declarado).
- **Nivel 3 del CI — invariantes físicos**: suite
  `tests/test_physical_invariants.py` sobre mallas de (Ω_m, ε, z_trans,
  dz) que cubren los priors de los ajustes (ε negativos incluidos), y
  `validate_all` ahora FALLA si H(0) ≠ H0 (el canal que estuvo verde
  durante el bug).
- **Repetición de los ajustes v1 y v2 con el fondo corregido**
  (mismas semillas, datos y configuración): el veredicto diferencial
  se confirma — ΔAIC = +4.00/+4.08, ΔBIC = +14.50/+14.60 pro-ΛCDM,
  ε compatible con 0 — con posteriores absolutos ya sin sesgo
  (`results/2026-08-10_production_fit{,_v2}/`); las corridas
  originales quedan etiquetadas `legacy_pre_normalization` con la
  asimetría del sesgo declarada.

## v0.2.0 — 2 de agosto de 2026 (rondas 2–5)

- **Cadena deductiva ejecutable** (`core/`, caps. 2–10): cada módulo
  implementa las definiciones de su capítulo y sus tests verifican
  identidades, límites y consecuencias numéricas de los teoremas y
  ansätze implementados (comprobación interna, no demostración física —
  v35.1, E8); condicionales expuestos, nunca resueltos en silencio.
  Suite espejo del apéndice H con controles negativos (`validation/`).
- **Ajustes de producción v1 y v2** sobre datos públicos con checksums:
  ΔBIC = +14.5 a favor de ΛCDM en ambos, publicado en portada;
  ε = 0.015 −0.039/+0.043 (compatible con 0); la ventaja del corpus no
  reaparece (la reconciliación respondida).
- **Frente 6 (Residuos), consistencia superada**: −1.8 % dentro de la
  cota BBN (Alvey et al. 2020), a 0.32σ — sin significancia de signo
  (v35.1, E13); refutable (vivo).
- **Frente 7 ejecutado**: empalme C¹ no circular (δ_H ≈ 0.0581 medido
  sin m_H como entrada) + WKB ab initio (una sola κ cubre 13 órdenes).
- **El círculo de δ₀ (ronda 5)**: el atractor de Victoria es el Techo;
  ecuación de cierre W_max = c̄·δ_H³ ≈ 1.65×10⁻⁴ — los ingredientes
  están en el tratado (Lema 10.3 + H.8); la aportación del programa es
  la conexión δ_sat = δ_H y que γR desaparece del punto fijo;
  naturalidad de δ_H (mediana 0.054) y cota δ_H ≳ 0.033.
- **Regla canónica**: retirada la identificación δ₀ ≡ ε_Λ de todo el
  código (los cuatro épsilon del convenio C6 — v35.1, E9 — separados).
- **Medio paso del frente 5**: compuerta H.2.5 con mediana Γ = 0 exacta
  en el halo virializado aislado y control negativo; el veredicto del
  núcleo queda declarado como inaccesible a esta resolución.
- **Cronos v3** (cap. 11), lattice/quantum alineados con apéndices C-D,
  simulación PM mínima del apéndice B con par A/B reproducible.
- Notebook en inglés con salidas ejecutadas; orientación en inglés en el
  README; nota computacional I en `docs/`.
- **Frente E (flujo KLS)**: la ley del walking medida (el «≃» de la
  ec. 8.4 cuantificado; divergencia −1/2), el Cruce de Victoria como
  bifurcación dinámica y el retraso ∝ ritmo^(−1/3) (resultado del
  programa); λ = 10 sigue calibrado (frente 2).
- **Frente 2 instrumentado** (ec. 14.2): dos rutas coincidentes al
  exponente de Victoria (espectro ⟺ walking integrado, error ~1e-14);
  con ansatz O(1), la cascada DSI es genérica (~67 %) pero λ = 10 es
  una selección medible — las β de Fokker-Planck (Def. 4.4) son el
  hueco declarado.
- **Frente F (RP no estacionaria)**: la simetría especular del perfil
  es condición SUFICIENTE para la RP en el juguete (necesidad no
  demostrada) — el running monótono viola la reflexión ingenua y la
  reflexión modificada restaura la positividad exacta; el sector de
  Wilson sigue abierto (frente 1).
- **Matriz de trazabilidad ejecutable** (manuscrito ↔ código ↔ test ↔
  estatuto, con huecos declarados) verificada por test; guardias de
  lenguaje v35.1 en el CI (E4/E6/E8/E13); Lema de Precedencia
  reformulado K(S)=K(ϑS) como condición ejecutable y correspondencias
  E.18/E.19 propuestas para la v36.
- CI con guardias de honestidad y contrato de lint declarado (reglas en
  `pyproject.toml`, versión de ruff fijada).
- 189 tests en verde.

## v0.1.0 — 30 de julio de 2026 (migración v32 → v35)

- Repositorio alineado con el *Tratado de Fundamentos* (v35, DOI
  10.5281/zenodo.20765373): constantes por estatuto epistémico
  (apéndice F), ocho axiomas ejecutables (§1.2), Tabla F.1, transición
  tanh (A.3), Cronos v3 (cap. 11), citas v32 etiquetadas.
- Retiradas las sobreafirmaciones: eliminada la fórmula que negaba la
  existencia de parámetros libres (hoy es guardia de CI),
  auditoría de circularidad del Higgs (Obs. 12.2) recogida, valores del
  corpus separados de las salidas del código, suite declarada como
  regresión interna, test del límite de recuperación (Prop. A.1).
- Descarga de catálogos públicos con SHA-256; likelihoods SNe+BAO+CC;
  CITATION.cff.
