# ECV–MCV — El equilibrio: un mismo proceso en dos sentidos (18-dic-2026)

**Expediente.** Línea ECV–MCV, punto 7 de las prioridades del acta del autor del 18-dic («Derivación del equilibrio
ECV–MCV»). Lo pide el §6 del acta (`docs/decisiones_autor_2026-12-18.md`).
- **Base.** Rama de integración `integration/p0-2026-12-18`. Parte de la opción C del 17-dic (#89,
  `cosmology/ecv_mcv_direction.py`, teoremas T1–T11).
- **Naturaleza.** Investigación posterior al conocimiento de R8.
  - No usa datos, no elige K para obtener ningún cruce y no diseña ningún contraste.
  - La futura R9 queda clasificada como posterior a R8, como pide el acta.

**La interpretación del §6 se trata como propuesta.** El acta la registra así: la ECV y la MCV son una misma realidad
energética, y la condensación y la evaporación, dos direcciones de un mismo proceso. Orienta esta línea; no entra en el
canon.

## 1. Lo que pide el acta (literal)

> Investiga si ambas pueden derivarse de una misma dinámica subyacente.

> No introduzcas simultáneamente todas estas variables como parámetros libres. Investiga cuál es el conjunto mínimo de
> variables independientes que permite derivar el proceso, respetando las dimensiones, la covariancia aplicable y la
> conservación.

> Estudia también si el cociente K = ρ_MCV^eq/ρ_ECV^eq puede obtenerse mediante una condición de equilibrio, estabilidad,
> potencial efectivo o balance microscópico. Distingue claramente entre el cociente de equilibrio y el cociente
> instantáneo de densidades.

> Determinar si la propia evolución del universo puede generar de forma natural: 1. Una fase de predominio de
> condensación. 2. Una fase de equilibrio. 3. Una fase de predominio de evaporación. 4. Una inversión del flujo neto.
> 5. Una inversión de la conversión acumulada. 6. Un posible cruce efectivo de w = −1. Investiga igualmente el orden
> inverso si la dinámica lo exige. No ajustes K para obtener deliberadamente el cruce observado.

## 2. Una misma dinámica en los dos sentidos (`potential_model`)

**La plantilla de la opción C.** Q_neto = Q_cond − Q_evap = Γ_c·ρ_E − Γ_e·ρ_M = Γ_e·ρ_E·(K − r), con r = ρ_M/ρ_E y
K = Γ_c/Γ_e.

**Una sola dinámica la produce.** Basta que el intercambio relaje un único potencial f(ρ_M, ρ_E; ρ_b) a lo largo de la
línea de intercambio (ρ_M + ρ_E fijo).
- **El flujo.** El flujo neto tiene el signo de la afinidad A = μ_E − μ_M, con μ_X = ∂f/∂ρ_X.
- **El potencial.** f = τ·Σ ρ_X(ln(ρ_X/n_X) − 1) − F_int.
- **Las tasas.** Con la cinética de De Donder, Q_cond = k·e^{μ_E/τ} y Q_evap = k·e^{μ_M/τ}.
  - Las dos direcciones son los dos signos de A.
  - **Las dos tasas no tienen la misma expresión,** como admite el acta: cada una lleva su factor de interacción.
- **K.** Sale K = (n_M/n_E)·e^ψ, con ψ = (∂_M − ∂_E)F_int/τ.
  - **La dependencia de K del estado es la interacción:** sin F_int, K es constante.
- **Equilibrio y estabilidad.** El equilibrio es A = 0, es decir, r = K. La estabilidad es la convexidad de f a lo largo
  del intercambio, que equivale al criterio cinético de T13 (§5).

**Lo que no da.** La condición de potencial no fija K. Toda K positiva sale de algún F_int: basta ψ = ln(K·n_E/n_M). Lo
mismo pasa con el balance microscópico: K = Γ_c/Γ_e es una definición mientras la física no dé las tasas.

**Las cuatro condiciones del acta fijan la estructura, no K:**
- el equilibrio, como punto fijo;
- la estabilidad, como desigualdad;
- el potencial, como convexidad;
- el balance, como cociente de tasas.

El contenido está en F_int, y el MCMC no lo define.

**Comprobación** (`test_one_dynamics…`).
- El signo del flujo de De Donder coincide con el de K − r en 180 estados al azar.
- El flujo se anula en el equilibrio.
- En cada equilibrio, la convexidad, la tasa lineal de relajación y el margen de T13 dan el mismo veredicto, también en
  los inestables. Con una interacción que favorece la MCV (c > 0), cada línea comprobada tiene un equilibrio estable
  y otro inestable.
- **Mutante.** La K de la parte ideal sola, n_M/n_E, no es el cociente del equilibrio.

## 3. El conjunto mínimo de variables (`background_scalars`)

**Las tres restricciones.**
- **Dimensiones.** K es un cociente de densidades, así que es adimensional.
- **Covariancia.** Es un escalar.
- **Conservación.** La da la forma de intercambio: lo que pierde una componente lo gana la otra. Con la ECV como vacío,
  la conservación covariante fija el intercambio, Q_μ = −∇_μV (`cosmology/ecv_mcv_background.py`).

**Sin una escala nueva, en el fondo FLRW, toda K así es función de los cocientes** x_b = ρ_b/ρ_E, r = ρ_M/ρ_E y x_r.

| Candidata del acta | En el fondo | ¿Variable independiente? |
|---|---|---|
| Densidad de materia | x = ρ_m/ρ_E = x_b + r | **la mínima** |
| Densidad local de ECV | el denominador de los cocientes | no |
| Densidad de MCV | r, parte de x | no, si K depende de x |
| Curvatura | R/(8πGρ_E) = x + 4 | no: es función de x |
| Expansión | H²/(8πGρ_E/3) = 1 + x + x_r | no: es función de x y x_r |
| Estado dinámico del halo | solo como promedio, con un umbral de masa o de potencial | sí, con una escala nueva |
| Gradientes de densidad | se anulan en FLRW; solo como promedios | sí, con una escala nueva |
| Condiciones de contorno del halo | promedio sobre bordes (la ley de contacto de R8) | sí, con una escala nueva |
| Tasa local de Cronos | N ≡ 1 en el fondo (Def. 6.4, `core/s_clock.py`); la ley débil trae la escala ρ_c (`cronos/cronos_v3.py`) | no con la Def. 6.4; sí con la débil |
| Campo de Adrián tras Florencia | sin evolución definida: hueco declarado (`diccionario-unidad-S-post-florencia`) | no evaluable hoy |

**Comprobación** (`test_minimal_set…`).
- Las K de los cocientes, H² y R no cambian si todas las densidades se multiplican por el mismo factor.
- **Mutante.** Las familias de T8 normalizadas con el fondo de hoy (K ∝ ρ_m/ρ_m,0) sí cambian: esconden la escala de
  hoy.

**Conclusión.**
- El conjunto mínimo es **una variable, x = ρ_m/ρ_E**.
- Las leyes de potencia K = κ·x^p son las únicas sin un valor preferido de x, es decir, sin una época preferida.
- Cualquier otra forma introduce al menos un número adimensional nuevo, que marca una época.

## 4. Cociente de equilibrio y cociente instantáneo

| Magnitud | Qué es |
|---|---|
| r = ρ_M/ρ_E | el cociente instantáneo |
| K(estado) = Γ_c/Γ_e | el cociente de equilibrio que fija el estado presente: r tiende a él |
| r_eq | el punto fijo r = K(x_b, r) a x_b dado; distinto de K(estado) si K depende de la propia MCV |
| b = (K − r)/(K + r) | el balance, (Q_cond − Q_evap)/(Q_cond + Q_evap), en (−1, 1) |

**Las fases** (`phases`), con la tolerancia declarada b_tol = 0.1:
- **predominio de condensación:** b > 0.1;
- **equilibrio:** |b| ≤ 0.1;
- **predominio de evaporación:** b < −0.1.

**La distancia entre los dos cocientes la fija el régimen.**
- **Régimen rápido (Γ_e ≫ H).** r sigue a K, con K − r = q·H/Γ_e. Con Γ_e = 300·H0, |r/K − 1| ≤ 0.023 a z ≤ 2.
- **Régimen lento.** r y K difieren en orden uno, y el equilibrio solo se cruza. Con Γ_e = 0.03·H0, |b| supera 0.5.

## 5. Teoremas

Elasticidades: ε_b = ∂ln K/∂ln x_b, ε_r = ∂ln K/∂ln r y ε = ε_b + ε_r. Para K = κ·x^p, ε = p.

- **T12 (sentido del cambio; generaliza T7).** En un cero del flujo no hay conversión, así que x_b y r se diluyen como
  e^{3u} y d ln K/du = 3ε. Después del cero, el flujo es condensación si ε < 1 y evaporación si ε > 1.
- **T13 (estabilidad).** El equilibrio es estable a lo largo del intercambio si y solo si el margen
  1 − ε_r − ε_b·K/(1 + K) es positivo.
  - La tasa lineal de la relajación es −Γ_e·(1 + K)·(margen).
  - Equivale a la convexidad del potencial del §2.
- **T14 (régimen de equilibrio: Γ_e ≫ H y equilibrio estable).** El flujo tiende a
  q_eq = 3(1 − ε)/[(1 + K)(1 − ε_r)/K − ε_b], **que no depende de Γ_e**.
  - El denominador es positivo si y solo si se cumple T13, así que el signo del flujo es el de 1 − ε.
  - El flujo se invierte justo donde ε cruza 1.
  - Con K constante (ε = 0) da 3K/(1 + K), el límite de T9.
- **T15 (sin época preferida, ε constante).**
  - El flujo se invierte como mucho una vez: de evaporación a condensación si ε < 1, y de condensación a evaporación si
    ε > 1.
  - La conversión acumulada cambia de signo como mucho una vez, y w cruza −1 como mucho una vez: de fantasma a
    quintaesencia si ε < 1, y de quintaesencia a fantasma si ε > 1.
  - En el régimen de equilibrio no hay inversión.
  - **Con ε > 1 y condensación, la ECV se agota en un tiempo finito.** Al vaciarse, x y r crecen como 1/ρ_E y K como
    ρ_E^{−ε}, así que dρ_E/dt ∝ −ρ_E^{1−ε}.
- **T16 (el orden del acta con un equilibrio estable).** Condensación → equilibrio → evaporación con un equilibrio estable
  en el cero exige ε > 1 y margen positivo, es decir, ε_b > (ε − 1)(1 + K) > 0.
  - **K tiene que depender de materia que no se convierte.**
  - Si K depende solo de la MCV (ε_b = 0), ese equilibrio es inestable.
  - El orden inverso (ε < 1, con elasticidades ≥ 0) es siempre estable.

**El sentido del cruce, en general** (sin suponer ε constante). Δ disminuye hacia el futuro solo con evaporación. Por eso:
- un cruce de quintaesencia a fantasma exige que antes el flujo haya pasado de condensación a evaporación, el orden del
  acta;
- un cruce de fantasma a quintaesencia exige el orden inverso (T6).

## 6. Resultados numéricos

Todos salen de `results/2026-12-18_ecv_mcv_equilibrio/tablas.json`, generado por `scripts/ecv_mcv_equilibrium_tables.py`.
- **Datos.** Ninguno: fondo fiducial con Ω_m = 0.31 y h = 0.68.
- **Arranque.** La conversión empieza en z_ini = 6, como en R8.
- **Las familias de K** ilustran los teoremas; no se proponen.

**A. Leyes de potencia K = κ·x^p.** El flujo y los cruces de w llevan su z; las fases van en orden cronológico.

| p | κ | γ = Γ_e/H0 | Ceros del flujo (z, sentido) | Cruce de w (z) | Fases |
|---|---|---|---|---|---|
| 0.5 | 0.1 | 0.03 y 0.3 | ninguno | ninguno | evaporación |
| 0.5 | 1 | 0.03 | 0.54, evaporación → condensación | ninguno | evaporación, equilibrio, condensación |
| 0.5 | 1 | 0.3 | 1.00, evaporación → condensación | 0.21, fantasma → quintaesencia | evaporación, equilibrio, condensación |
| 0.5 | 10 | 0.03 | 5.79, evaporación → condensación | 5.59, fantasma → quintaesencia | equilibrio, condensación |
| 0.5 | 10 | 0.3 | 5.79, evaporación → condensación | 5.60, fantasma → quintaesencia | equilibrio, condensación, equilibrio |
| 1.5 | 0.1 | 0.03 | 4.38, condensación → evaporación | 3.27, quintaesencia → fantasma | condensación, equilibrio, evaporación |
| 1.5 | 0.1 | 0.3 | 3.79, condensación → evaporación | 2.66, quintaesencia → fantasma | condensación, equilibrio, evaporación |
| 1.5 | 1 y 10 | 0.03 y 0.3 | — | — | **la ECV se agota** entre z = 5.99 y z = 4.97 |

- **T12 acierta en todos los ceros.** Su margen de T13 está entre +0.50 y +0.54 con p = 0.5, y es −0.50 con p = 1.5.
  Con p = 1.5, el equilibrio que se cruza es inestable, como predice T16.
- **Una sola inversión.** Ninguna ley de potencia se invierte más de una vez.
- **Muchas historias no son correcciones pequeñas del fondo fiducial.** Con κ = 10 y p = 0.5, Δ_hoy/M_early llega a 0.18
  y, con γ = 0.3, w_hoy a −0.09.

**B. Una época preferida** (K saturante, K_max = 5, p = 3, x_s = 2, γ = 1). Su elasticidad cruza 1.
- **Flujo.** Se invierte dos veces:
  - de evaporación a condensación en z = 2.83, con ε = 0.12 y margen +0.88;
  - de condensación a evaporación en z = 1.20, con ε = 2.33 y margen −1.16.
- **w.** Cruza dos veces: de fantasma a quintaesencia en z = 1.56 y de quintaesencia a fantasma en z = 0.92.
- **Fases.** Evaporación, equilibrio, condensación, equilibrio, evaporación.

**C. Régimen de equilibrio** (K = x^0.5, z ≤ 2).

| γ | Error de q frente a q_eq | Error de la fórmula de K constante | max \|r/K − 1\| |
|---|---|---|---|
| 30 | 0.110 | 0.165 | 0.212 |
| 100 | 0.0055 | 0.054 | 0.068 |
| 300 | 0.00095 | 0.047 | 0.022 |

El flujo converge a q_eq, que no depende de γ. La fórmula de K constante no converge (mutante).

**D. Estabilidad** (relajación sin expansión a lo largo del intercambio, perturbación 1e-4, t = 4/Γ_e).

| K | ε_b, ε_r | Margen (T13) | Tasa lineal | Perturbación final / inicial | Criterio mutante 1 − ε_r |
|---|---|---|---|---|---|
| r^0.5 | 0, 0.5 | +0.50 | −1.0 | 0.018 | +0.5 |
| r^1.5 | 0, 1.5 | −0.50 | +1.0 | 55 | −0.5 |
| 2·x_b² | 2, 0 | −0.33 | +1.0 | 56 | **+1.0** (falla: lo da por estable) |
| 0.5·x_b² | 2, 0 | +0.33 | −0.5 | 0.135 | +1.0 |

## 7. Qué puede generar la propia evolución

| Objetivo del acta | Respuesta |
|---|---|
| 1. Fase de condensación | Sí. Antes del cero si ε > 1 (orden del acta), o después si ε < 1 (orden inverso). |
| 2. Fase de equilibrio | Extendida, solo en el régimen rápido y con equilibrio estable (T13, T14). En el lento, solo el paso por el cero. |
| 3. Fase de evaporación | Sí, en el lado opuesto del cero. Con K finita y ε < 1, el pasado lejano siempre evapora. |
| 4. Inversión del flujo neto | Sí, como mucho una sin época preferida (T15). Más de una exige que ε cruce 1, es decir, un número adimensional nuevo. |
| 5. Inversión de la conversión acumulada | Sí, como mucho una sin época preferida, en el sentido que fija el orden. |
| 6. Cruce efectivo de w = −1 | Sí, si Δ cambia de signo (T3). Con el orden del acta, de quintaesencia a fantasma; con el inverso, de fantasma a quintaesencia. |

**El orden inverso es el que la dinámica permite con menos supuestos.**
- Basta ε < 1: incluye K constante, que es T7a.
- Es siempre estable.

**El orden del acta exige más.**
- Necesita ε > 1.
- Para que el equilibrio sea estable, K debe depender de materia que no se convierte (T16).
- Con K muy por encima de r al empezar, la condensación se desboca y agota la ECV.

## 8. Resultados adversos

- **K no se deriva.** Las condiciones de equilibrio, estabilidad, potencial y balance fijan su estructura, no su forma.
  Toda K sale de algún potencial, y el MCMC no define la interacción F_int que la fijaría.
- **La mayoría de las candidatas del acta no son variables independientes en el fondo.**
  - Curvatura, expansión y densidades se reducen a x.
  - Las locales necesitan una escala nueva.
  - La tasa de Cronos de la Def. 6.4 vale 1 en el fondo.
  - El Campo de Adrián tras Florencia no está definido.
- **El orden del acta con un equilibrio estable exige que K dependa de la materia que no se convierte.** Si K depende
  solo de la MCV, es inestable.
- **Con ε > 1 la condensación puede desbocarse** y agotar la ECV antes de hoy: 4 de las 6 historias con p = 1.5.
- **Sin época preferida, el flujo se invierte una vez como mucho.** Secuencias más ricas exigen un número adimensional
  nuevo.
- **Varias historias no son correcciones pequeñas** del fondo fiducial; servirían para un contraste solo con el fondo
  recalculado.

## 9. Lo que no se hace

- **No se elige K.** Las familias ilustran los teoremas.
- **No se compara con ningún dato.** No se diseña la R9, que es posterior a R8.
- **No se toca R8** ni su preinscripción congelada, ni H-DARK-1, ni el canon.
- **No se estudian las perturbaciones**: la elección de δQ y su estabilidad.
- **No se resuelve si la ECV y la MCV son una misma realidad.** Es una interpretación propuesta; aquí solo se estudia
  qué exige y qué permite la forma de un solo proceso.

## 10. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | Un solo proceso en dos sentidos, como interpretación propuesta; la interacción que fijaría K, sin definir |
| Matemática | T12–T16 demostrados, con comprobación numérica; la equivalencia potencial ↔ estabilidad, comprobada |
| Física | El conjunto mínimo es x; la forma de K sigue sin derivar |
| Computación | 7 tests con mutantes (`tests/test_ecv_mcv_equilibrium.py`); tablas regenerables |
| Empiria | No aplica: sin datos, por decisión del autor; posterior a R8 |

## 11. Decisiones pendientes del autor

- **Un potencial común.** ¿Se adopta la forma de un solo potencial, con flujo según la afinidad A = μ_E − μ_M? Si es así,
  K es la interacción F_int, y la pregunta pasa a ser qué interacción.
- **La variable de K.** ¿Materia total, la materia que no se convierte o la propia MCV? Fija la estabilidad y el orden
  posible (T16).
- **Una época preferida.** ¿Hay un número adimensional que marque una época, como x_s? Hace falta para más de una
  inversión.
- **El régimen.** ¿Es Γ_e/H grande, con una fase de equilibrio extendida, o pequeño?
