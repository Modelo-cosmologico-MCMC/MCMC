# ECV–MCV, opción C — ¿Cuándo condensa y cuándo evapora la MCV? (17-dic-2026)

**Línea.** ECV–MCV, opción C que eligió el autor el 17-dic (`docs/decisiones_autor_2026-12-17.md`, §3). Es el paso 6 del
orden autorizado (§4 del acta).
- **Base.** `main` en `e11730c`.
- **Naturaleza.** Derivación interna sin datos. No ajusta ni elige ninguna ley Q, no congela nada y no cambia ningún
  estado, la preinscripción de R8 ni el canon.
- **Posterior a R8.** Se hace conociendo el resultado de R8. El acta del 16-dic (`docs/decisiones_autor_2026-12-16.md`,
  en las PR #84–#86) pide que toda modificación del mecanismo sea una ronda nueva identificada como posterior a R8, y
  así habría que identificar cualquier ley que saliera de aquí.
- **Código.** `cosmology/ecv_mcv_direction.py`, `tests/test_ecv_mcv_direction.py` (11 tests con mutantes) y
  `scripts/ecv_mcv_direction_tables.py`, que escribe `results/2026-12-17_ecv_mcv_direction/tablas.json`.

## 1. Objetivo y formulación original

**Lo que pide el autor (acta del 17-dic, §3, literal).**

> Determina específicamente la diferencia entre un cambio de signo del flujo instantáneo de conversión y un cambio de
> signo de la conversión acumulada respecto a la referencia inicial.
>
> Quiero saber qué condiciones físicas permiten ambos fenómenos y cuál de ellos determina realmente el cruce de
> \(w=-1\).
>
> No selecciones una nueva ley Q por su capacidad para reproducir los datos ya observados. Primero deriva el mecanismo
> y después diseña el contraste.

La lista de dependencias que acompaña a la respuesta (densidad local, potencial gravitatorio, curvatura, estado dinámico
del halo, expansión, equilibrio y estabilidad, conservación covariante e inversión del flujo) es guía de trabajo y no se
atribuye al autor como decisión ontológica (acta, «Autoría»).

**Respuesta corta.**
1. **Qué decide el cruce.** El cruce de w = −1 lo decide el signo de la conversión acumulada Δ, no el del flujo q (T3).
   Que el flujo cambie de signo es necesario (T4) pero no suficiente (T5).
2. **Qué decide el sentido del flujo.** Si la condensación es proporcional a la ECV y la evaporación a la MCV, el
   sentido de cada cambio de signo del flujo lo decide una sola comparación (T7). Hay que ver si la razón de equilibrio
   K cae, hacia el futuro, más despacio o más deprisa que la dilución de la materia, es decir, si d ln K/du es menor o
   mayor que 3.
3. **Con K constante.** Solo hay un orden posible: evaporación temprana y condensación tardía. El cruce, si lo hay, va de
   fantasma a quintaesencia (T7a). El paso de quintaesencia a fantasma exige que K caiga más deprisa que se diluye la
   materia (T7b).
4. **Qué dependencias físicas lo permiten.** La tabla de T8 da, para cada candidata, la condición de cada sentido. Una
   evaporación activada en halos por encima de un umbral solo invierte el flujo mientras esos halos son raros.

## 2. Flujo instantáneo y conversión acumulada

**Convenciones** (las de R8, `cosmology/ecv_mcv_background.py`). La variable es u = ln(1 + z), que crece hacia el
pasado, y la conversión es Q = q·H·ρ_E:
- q > 0 es condensación (ECV → MCV);
- q < 0 es evaporación (MCV → ECV).

En unidades de ρ_c0, con y_E la densidad de ECV y M la MCV comóvil (ρ_M = M·e^{3u}):

    dy_E/du = q·y_E,   dM/du = −q·y_E·e^{−3u},   Δ(u) = M(u) − M_early = ∫_u^{u_ini} q·y_E·e^{−3u'} du'.

**La identidad de PR-A.** Un observador que supone la materia conservada desde el CMB atribuye el exceso Δ·e^{3u} a la
energía oscura, ρ_DE,ef = y_E + Δ·e^{3u}. De la continuidad se sigue:

    1 + w_ef = Δ·e^{3u}/ρ_DE,ef.

El módulo la deriva de nuevo y el test la contrasta con la derivada numérica de ρ_DE,ef, sin depender del código de
PR-A (#85, sin fusionar).

**Teoremas cinemáticos.** Valen para cualquier ley, con ρ_DE,ef > 0.

| | Enunciado |
|---|---|
| T1 | Si q ≥ 0 siempre, Δ ≥ 0 y w_ef ≥ −1 |
| T2 | Si q ≤ 0 siempre, w_ef ≤ −1 |
| T3 | w_ef cruza −1 en u* si y solo si Δ cambia de signo en u* |
| T4 | Un cambio de signo de Δ en u* exige que q haya cambiado de signo antes (en (u*, u_ini)), porque Δ(u_ini) = 0 |
| T5 | El recíproco es falso: q puede cambiar de signo sin que Δ lo haga |
| T6 | El paso de w < −1 a w > −1 exige evaporación neta temprana y una condensación posterior que la supere. La evaporación acumulada es máxima justo en el cero del flujo |

**La diferencia entre los dos cambios de signo.**
- **El flujo.** Su cambio de signo dice que, en ese instante, la conversión cambia de sentido.
- **La conversión acumulada.** Su cambio de signo dice que la masa convertida en un sentido desde el CMB ya compensa la
  convertida en el otro, y es lo único que ve el observador.

Entre los dos hay un retraso: en el ejemplo sintético del test, el flujo cambia en z = 2 y w cruza en z ≈ 1.4. Puede
haber también una ausencia: el flujo cambia de signo y w no cruza nunca (T5).

**La referencia importa.** El signo de 1 + w_ef depende de con qué materia se compare. Con la materia de hoy como
referencia, una condensación pura parecería fantasma: es el mutante del test de T1. La referencia de R8 es la del CMB.

## 3. El mecanismo: equilibrio detallado

**La forma.** Si la condensación es proporcional a la ECV y la evaporación a la MCV, con tasas específicas Γ_c y Γ_e > 0
(por unidad de densidad de la fuente), entonces

    Q = Γ_c·ρ_E − Γ_e·ρ_M = Γ_e·ρ_E·(K − r),   r = ρ_M/ρ_E,   K = Γ_c/Γ_e,
    q = (Γ_e/H)·(K − r),   dr/dt = Γ_e·(K − r)·(1 + r) − 3H·r.

K es la razón de equilibrio: el valor de r en el que condensación y evaporación se compensan.
- **Cuándo condensa.** Cuando hay menos MCV de la que pide el equilibrio, r < K.
- **Cuándo evapora.** Cuando hay más, r > K.

**T7 (sentido del cambio).** En un cero del flujo, r = K y la conversión se anula, así que r se diluye exactamente como
la materia: d ln r/du = 3. Después del cero:
- el flujo es condensación si d ln K/du < 3, es decir, si K cae hacia el futuro más despacio que la dilución;
- es evaporación si d ln K/du > 3.

Vale para cualquier Γ_e(t) > 0.

**Consecuencias.**
- **T7a.** Con K constante, q cambia de signo como mucho una vez, de evaporación a condensación, y Δ cruza el cero como
  mucho una vez, hacia arriba. Todo cruce de w = −1 va de fantasma a quintaesencia.
- **T7b.** El paso de quintaesencia a fantasma exige que, en algún cero del flujo, d ln K/du ≥ 3.
- **T7′.** Si la ley usa una razón local r_loc en lugar de la media, el 3 se sustituye por d ln r_loc/du, que fija la
  estructura y no la dilución. La ley de contacto de R8 tiene esta forma en el borde: su equilibrio es ξ = ρ_b/ρ_E, con
  ρ_b la densidad del borde (`cosmology/halo_exchange.py`). Para ella, el sentido lo fija cómo evoluciona la densidad
  del borde, y no se calcula aquí.

**Por qué el pasado lejano evapora.** Sin conversión, r ∝ (1 + z)³ crece sin límite hacia el pasado. Con la conversión
activa y K finita, el pasado lejano siempre tiene r > K, es decir, evaporación.

## 4. Qué condiciones físicas permiten cada fenómeno

### 4.1 El cambio de signo del flujo (T8)

T8 da d ln K/du en el cero para K ∝ X^p. En el cero no hay conversión, así que solo cuentan la dilución y la
conservación de la energía total.

| Dependencia de K | d ln K/du en el cero | La condensación pasa a evaporación si… |
|---|---|---|
| Ninguna (constante) | 0 | nunca (T7a) |
| Tiempo, (1 + z)^p | p | p > 3 |
| Expansión, H^p | p·(3Ω_m + 4Ω_r)/2 | p > 6/(3Ω_m + 4Ω_r): p > 2 en la era de materia, p > 6.45 hoy (Ω_m = 0.31) |
| Curvatura escalar, R^p con R ∝ ρ − 3P | 3p·Ω_m/(Ω_m + 4Ω_E) | p > 1 + 4ρ_E/ρ_m; nunca con p ≤ 1 |
| Densidad media de materia, ρ_m^p | 3p | p > 1 (con p = 1 el cero es asintótico y no se cruza) |
| Evaporación activada en halos por encima de un umbral | d ln f_coll/d ln a | la fracción colapsada crece más deprisa que a³ |
| Condensación activada en halos | −d ln f_coll/d ln a < 0 | nunca |

Las Ω se evalúan en el cero del flujo. Con R, la ECV entra cuatro veces en la traza; el mutante del test que usa ρ en
lugar de ρ − 3P da otro valor en el cero tardío.

**Densidad local, potencial y estado del halo.** Si la evaporación solo actúa en halos por encima de un umbral de masa
o de profundidad de potencial (que, para halos, es un umbral de masa), su tasa media es Γ_e,ef ∝ f_coll y K_ef ∝ 1/f_coll.

**En Press–Schechter.** d ln f_coll/d ln a = ν·f_D·√(2/π)·e^{−ν²/2}/erfc(ν/√2), con f_D = d ln D/d ln a.
- Supera 3 solo para ν > 1.53 si f_D = 1, y para ν > 2.21 si f_D = 0.53, que es el valor de hoy.
- Es decir, solo mientras los halos del umbral son raros.

**Con la función de masa del repositorio** (Sheth–Tormen, fondo fiducial), d ln f_h/d ln a vale:

| M_min [M☉] | z = 0 | z = 1 | z = 2 | z = 4 | z = 6 |
|---|---|---|---|---|---|
| 10⁸ | 0.18 | 0.49 | 0.81 | 1.57 | 2.56 |
| 10¹⁰ | 0.27 | 0.78 | 1.36 | 2.89 | 4.99 |
| 10¹² | 0.50 | 1.59 | 3.04 | 7.26 | 13.39 |
| 10¹⁴ | 1.46 | 5.50 | 11.78 | 31.35 | 60.54 |

**Qué umbrales lo permiten.** Una evaporación activada por encima de 10¹² M☉ puede invertir el flujo medio hacia la
evaporación solo a z ≳ 2. Por encima de 10¹⁴ M☉, a z ≳ 0.5. Con 10⁸ M☉ no puede hasta z = 6.

Cualquier otra dependencia del estado dinámico (por ejemplo, una activación por fusiones) entra igual, como un K_ef(t),
y el criterio es el mismo. No se calcula aquí.

### 4.2 El cambio de signo de la conversión acumulada (T6, T10, T11)

**T10 (régimen lento, a primer orden en γ = Γ_e/H0, K constante).** La conversión acumulada a primer orden es

    Δ(u)/γ = ∫_u^{u_ini} (K·y_E0·e^{−3u'} − M0)/E du',

que no depende de γ. Con ella:
- el flujo cambia de signo antes de hoy si K > r_0 = M0/y_E0 = 0.379;
- w cruza −1 antes de hoy si K > K_c.

| z_ini | 3 | 6 | 20 | 1100 |
|---|---|---|---|---|
| K_c | 1.142 | 1.258 | 1.331 | 1.348 |

Entre r_0 y K_c está la región de T5: el flujo cambia de signo y w no cruza −1. El test comprueba la frontera: con
γ = 10⁻³, K = 0.97·K_c no cruza y K = 1.03·K_c sí.

**T11 (coste de la evaporación temprana).** La MCV que se evapora a redshift z se convierte en ECV con su densidad
física, (1 + z)³ veces la comóvil, y la ECV no se diluye. Con Γ_e constante, la ECV creada desde z_ini crece como
(2/3)·γ·(M0/√Ω_m)·(1 + z_ini)^{3/2}. A primer orden y por unidad de γ:

| z_ini | 3 | 6 | 20 | 100 | 1100 |
|---|---|---|---|---|---|
| ECV creada / γ (en ρ_c0) | 1.99 | 5.25 | 29.5 | 315 | 10496 |

Para que la historia siga siendo una corrección pequeña del fondo fiducial hace falta γ ≪ 0.13 si z_ini = 6, y
γ ≪ 7·10⁻⁵ si la conversión empezara en el CMB. Por tanto, hay tres posibilidades:
- la conversión empieza tarde (R8 la activa en z_ini = 6);
- Γ_e/H cae hacia el pasado más deprisa que (1 + z)^{−3/2}, por ejemplo si la evaporación necesita halos;
- la ECV creada domina el fondo.

## 5. Equilibrio, estabilidad y conservación

**T9 (régimen rápido, Γ_e ≫ H, K constante).** Después del transitorio, r sigue el punto fijo r* ∈ (0, K) de
Γ_e·(K − r)·(1 + r) = 3H·r.
- **Por qué r* < K.** Por la dilución: el mutante del test que la ignora pondría el punto fijo en K.
- **Estabilidad.** La derivada del lado derecho en r* es −Γ_e·(1 + r*) − 3H/(1 + r*) < 0, así que el punto fijo es
  estable.
- **Sentido del flujo.** q > 0: condensación.
- **Comprobación numérica.** Con γ = 100, r sigue r* con un error < 1 % a z < 3.

**Conservación.**
- **En el fondo.** La conversión conserva la energía total: dρ_total/du = 3(ρ_b + ρ_M) + 4ρ_r, sin Q. El test lo
  comprueba en la plantilla y lo hace fallar con el mutante que transfiere solo la mitad.
- **Covariante.** Con el vacío puro (T = −V·g), la conservación fija el intercambio, Q_μ = −∇_μV
  (`cosmology/ecv_mcv_background.py`).
- **Lo que queda fuera.** La elección de δQ (cierre «halos» u «homogéneo») y la estabilidad de las perturbaciones; esta
  derivación es solo de fondo.

**Inversión del flujo.** Es T7: el flujo se invierte cuando r cruza K, y el sentido lo fija d ln K/du frente a 3.

## 6. Resultados numéricos

Todos salen de `results/2026-12-17_ecv_mcv_direction/tablas.json`, sin datos, con el fondo fiducial Ω_m = 0.31 y
h = 0.68, y con la conversión activa desde z_ini = 6 como en R8.

**A. K constante.** Cada celda da el z del cambio del flujo (siempre de evaporación a condensación) y el z del cruce de
w (siempre de fantasma a quintaesencia). «—» indica que no hay cambio.

| γ \ K | 0.2 | 0.5 | 1 | 2 | 20 |
|---|---|---|---|---|---|
| 0.001 | — | 0.10 / — | 0.39 / — | 0.75 / 0.20 | 2.75 / 1.85 |
| 0.03 | — | 0.18 / — | 0.47 / — | 0.85 / 0.27 | 2.86 / 1.94 |
| 0.3 | 0.22 / — | 0.61 / 0.03 | 0.98 / 0.32 | 1.43 / 0.68 | 3.46 / 2.44 |
| 3 | 1.32 / 0.38 | 1.90 / 0.87 | 2.40 / 1.32 | 2.95 / 1.81 | 4.76 / 3.58 |

**A′. Tamaño de la corrección, Δ_hoy/M_early.**

| γ \ K | 0.2 | 0.5 | 1 | 2 | 20 |
|---|---|---|---|---|---|
| 0.001 | −0.0007 | −0.0005 | −0.0002 | 0.0005 | 0.013 |
| 0.03 | −0.021 | −0.0135 | −0.0015 | 0.022 | 0.33 |
| 0.3 | −0.11 | 0.014 | 0.20 | 0.51 | 0.61 |
| 3 | 1.03 | 2.92 | 4.49 | 4.37 | 0.30 |

Con γ ≥ 0.3, la MCV de hoy difiere de la del CMB en más de un 10 % en la mayoría de los casos. Esas historias ilustran
la estructura de signos, pero no son correcciones pequeñas del fondo fiducial (§8).

**B. K variable (γ = 0.3).** El d ln K/du numérico en el cero coincide con la tabla de T8, y T7 acierta el sentido en
todos los ceros.

| K ∝ | K0, p | d ln K/du en el cero | Cambio del flujo (z) | Cruce de w (z) |
|---|---|---|---|---|
| constante | 2 | 0 | evaporación → condensación (1.43) | fantasma → quintaesencia (0.68) |
| (1 + z)^p | 0.5, 2.5 | 2.5 | evaporación → condensación (2.51) | fantasma → quintaesencia (1.22) |
| (1 + z)^p | 0.05, 6 | 6.0 | condensación → evaporación (5.66) | quintaesencia → fantasma (2.00) |
| H^p | 0.3, 3 | 4.47 | condensación → evaporación (4.37) | quintaesencia → fantasma (2.70) |
| R^p | 0.3, 1 | 0.625 | evaporación → condensación (0.85) | fantasma → quintaesencia (0.21) |
| R^p | 0.3, 3 | 9.00 | condensación → evaporación (5.83) | quintaesencia → fantasma (2.59) |
| ρ_m^p | 0.3, 1 | 3 (marginal) | ninguno | ninguno |
| ρ_m^p | 0.3, 2 | 6.0 | condensación → evaporación (5.92) | quintaesencia → fantasma (1.30) |

## 7. Lo que no se deriva

- **Un proceso o dos.** Si condensación y evaporación son el mismo proceso en dos sentidos (equilibrio detallado, una
  sola K) o dos mecanismos independientes toca el significado de Mp y Ep. Además, sería un mecanismo nuevo en el canon.
  Las dos cosas están reservadas al autor (acta del 16-dic, §12).
- **La dependencia de K.** T8 da las candidatas y sus consecuencias, no elige ninguna.
- **Los valores.** Ni Γ_e, ni K, ni el instante en que empieza la conversión.
- **Las perturbaciones.** La elección de δQ, su estabilidad y el crecimiento.
- **El diseño del contraste.** Va después de la decisión del autor, como pide el acta.

## 8. Objeciones y contraejemplos

- **Es una reparametrización.** Toda ley con las dos partes no negativas se puede escribir como Γ_e·ρ_E·(K − r),
  definiendo K = r·Q_cond/Q_evap. T7 solo tiene contenido si Γ_c y Γ_e los da la física independientemente de las
  densidades, que es lo que supone la tabla de T8.
- **La condición inicial.** La plantilla empieza en z_ini con el fondo fiducial, donde r ≈ 130 ≫ K.
  - **No es un artefacto.** Con la conversión activa, el pasado lejano siempre evapora (§3).
  - **Lo que sí depende de cuándo empieza.** La cantidad evaporada (T11), y con ella la posición de los cruces fuera
    del régimen lento.
- **Los casos no perturbativos.** Con γ ≥ 0.3, el fondo se aleja mucho del fiducial (tabla A′).
  - Para un contraste haría falta el régimen lento o recalcular el fondo completo, como hace R8 con su aproximación de
    primer orden declarada.
  - Los teoremas no dependen del tamaño; las posiciones de los cruces, sí.
- **La MCV sin presión.** El 3 de T7 es la dilución de la materia sin presión. Si la MCV tuviera presión, sería
  3(1 + w_M).
- **El campo medio.** La agrupación solo entra a través de la activación en halos (§4.1). Una ley lineal en ρ_M local
  promedia exactamente a la ley media. Una no lineal, no.

## 9. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | Depende de si condensación y evaporación son un solo proceso y de qué depende K; reservado al autor |
| Matemática | T1–T7 demostrados analíticamente; T8–T11, analíticos con comprobación numérica |
| Física | Plantilla candidata; las dependencias de T8 son candidatas |
| Computación | Implementada; 11 tests con mutantes |
| Empiria | No aplica: sin datos, por decisión del autor |

## 10. Impacto y recomendaciones

**Impacto.**
- No cambia ningún estado, ni la preinscripción congelada de R8, ni H-DARK-1, ni el canon.
- Separa las dos preguntas que el autor distinguió:
  - qué hace cambiar de signo el flujo (T7, T8);
  - qué hace cruzar w (T3–T6, T10).
- Da el sentido del cruce como propiedad del mecanismo, antes de mirar ningún dato:
  - con K constante o lenta, el cruce solo puede ir de fantasma a quintaesencia;
  - el sentido contrario exige que K caiga más deprisa que la dilución de la materia.

**Recomendaciones para el contraste**, que es un paso posterior:
- elegir primero el mecanismo (§11);
- preinscribir después, antes de los datos:
  - el sentido del cruce que predice;
  - la región de T5;
  - el régimen (lento o no) en que se evalúa.

## 11. Decisión del autor

1. **¿Un proceso o dos?** ¿Son la condensación y la evaporación el mismo proceso en dos sentidos (equilibrio detallado,
   una sola razón K) o dos mecanismos independientes, como las dos leyes del contacto de R8?
   - **Si es uno.** T7 se aplica y el sentido del cruce queda fijado por la dependencia de K.
   - **Si son dos.** Solo valen los teoremas cinemáticos T1–T6, y el sentido depende de las dos leyes por separado.
2. **¿De qué depende K?** Si es un proceso, ¿depende K de algo en la ontología?
   - **De nada.** Solo es posible el cruce de fantasma a quintaesencia.
   - **De la expansión, la curvatura o la densidad.** La tabla de T8 da la potencia que haría falta para el sentido
     contrario.
   - **De los halos** (umbral de masa o de potencial). El flujo medio solo puede invertirse hacia la evaporación mientras
     los halos del umbral son raros.

## 12. 12 puntos para la revisión cruzada

1. **Hipótesis.** El cruce de w = −1 lo decide la conversión acumulada. Con la forma de equilibrio detallado, el sentido
   de cada cambio de signo del flujo lo decide d ln K/du frente a 3.
2. **Fundamento.** La ec. 7 del bloque del 24-oct (fondo de R8), la identidad de PR-A y el catálogo de
   `cosmology/halo_exchange.py`.
3. **Ecuaciones.** Las de §2 y §3: dy_E/du = q·y_E, dM/du = −q·y_E·e^{−3u}, Q = Γ_e·ρ_E·(K − r).
4. **Supuestos.**
   - ρ_DE,ef > 0.
   - Tasas específicas positivas.
   - La MCV sin presión.
   - Fondo plano con Ω_m = 0.31, h = 0.68 y la conversión activa desde z_ini = 6.
   - Campo medio.
5. **Archivos.** `cosmology/ecv_mcv_direction.py`, `tests/test_ecv_mcv_direction.py`,
   `scripts/ecv_mcv_direction_tables.py`, `results/2026-12-17_ecv_mcv_direction/tablas.json`, este documento, la copia
   del acta y el CHANGELOG.
6. **Comandos.** `pytest tests/test_ecv_mcv_direction.py` y `python scripts/ecv_mcv_direction_tables.py`.
7. **Resultados.** Las §4 y §6.
8. **Incertidumbres.**
   - La forma de equilibrio detallado es una plantilla.
   - Las dependencias de T8 son candidatas.
   - Las cifras de halos usan la función de masa de ΛCDM y el umbral sin dispersión.
9. **Errores que buscar.**
   - El sentido de u (crece hacia el pasado) en las derivadas.
   - El orden cronológico de los cambios de signo.
   - La traza de R (la ECV cuenta cuatro veces).
   - Que d ln r/du = 3 solo vale en el cero del flujo.
10. **Experimentos alternativos.**
    - T7′ con la densidad del borde de la ley de contacto.
    - Una activación por fusiones.
    - La activación en halos con la función de masa recalculada en el fondo modificado.
    - Las perturbaciones con los dos cierres de δQ.
11. **Consecuencias.** El sentido del cruce pasa a ser una predicción del mecanismo. Además, una conversión activa a z
    alto con Γ_e constante crea una ECV que domina el fondo (T11).
12. **Refutación.**
    - Un cero del flujo cuyo sentido contradiga T7 con tasas positivas.
    - Un cruce de w sin cambio de signo de Δ.
    - Una K constante con dos cambios de signo del flujo.
