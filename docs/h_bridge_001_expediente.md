# H-BRIDGE-001 — De la unidad dual a la emergencia del tiempo físico (expediente, 17-dic-2026)

**Expediente.** H-BRIDGE-001, abierto con la autorización del autor del 16-dic (`docs/decisiones_autor_2026-12-16.md`,
sha256 `fbc320b4…`, primera respuesta: «Autorizo el desarrollo completo del bloque P0, la apertura del expediente
H-BRIDGE-001, …»).
- **Commit de referencia.** `main` en `e11730c`.
- **Modalidad.** M3, transversal.
- **Naturaleza.** Documental: no congela nada, no corre ningún experimento con letra y no cambia ningún estado del
  registro de hipótesis ni del de claims.

**Procedencia del texto.**
- **La pregunta central y la cadena de niveles** son formulaciones del estudio «Consejo Científico MCMC — Estudio
  integral del estado actual» (H-GLOBAL-001, §5.1, §14, §15 y §18). El autor lo pegó el 16-dic en otra sesión de Claude
  y de nuevo el 17-dic en esta. La formulación es guía de trabajo y no se atribuye al autor (instrucción del 3-dic).
- **La guía del autor para H-BRIDGE-001** (sección 5 de su primera respuesta del 16-dic) llegó el 17-dic y está en
  `docs/decisiones_autor_2026-12-17.md` (sha256 `6e3b1c00…`, §2). Trae los subexpedientes H-BRIDGE-001A a J y la
  prioridad de E4, E6 y E7, que recoge la §2.3.
- **Las decisiones pendientes** (D-1 a D-6 y opción C) se citan literalmente de `docs/hypotheses_registry.yaml`.

## 1. Objetivo y pregunta central

Pregunta central, en la formulación del estudio (§18):

> ¿Puede una unidad dual intrínsecamente imperfecta, mediante su propia dinámica interna y sin introducir previamente
> espacio, tiempo físico o una escala decimal impuesta, generar una sucesión irreversible de estructuras que desemboque
> en una geometría lorentziana y determine la Ley de Cronos?

El objetivo del expediente es convertir esa pregunta en una cadena de eslabones comprobables. Cada eslabón tiene su
estado, lo establecido, lo que falta, el paso siguiente y el criterio que lo refutaría. Así, cada desarrollo posterior
sabe qué eslabón ataca y qué decisión del autor lo condiciona.

## 2. La formulación original y la cadena

Según el estudio (§5.1), la arquitectura del MCMC va de la unidad dual Mp/Ep con su imperfección δ₀ a la tensión T₀,
la salida de S₀, V0D, V1D, V2D, V3D, la conversión Mp → Ep, Florencia (S₁,₀₀₁), el tiempo y Cronos, la cosmología y
Victoria, que devuelve la imperfección del ciclo siguiente.

El expediente la parte en once eslabones, E1 a E11, sobre once nodos, N0 a N10:
- **Fuente.** `docs/h_bridge_001_mapa.yaml`.
- **Vista generada.** `docs/h_bridge_001_mapa.md`.
- **Validador.** `scripts/check_h_bridge_001.py`.

### 2.1 Cuándo cuenta un eslabón como derivado (criterio propuesto, candidato)

Un eslabón es *derivado bajo hipótesis* si cumple cuatro condiciones:
1. Su salida se obtiene de la salida del eslabón anterior con las ecuaciones del propio modelo, bajo hipótesis
   declaradas.
2. No introduce a mano lo que debe explicar: ninguna escala decimal, ningún tiempo físico antes de Florencia y ningún
   soporte espacial antes de 0D.
3. Su criterio de refutación se declara antes del cálculo.
4. Su cálculo es reproducible con tests.

Los demás estados del eslabón son:
- *condicional*: depende de un supuesto, de una convención o de una decisión del autor;
- *incompleto*: falta la derivación o la implementación;
- *contrastado*: una realización se ha contrastado con datos bajo preinscripción congelada.

Estos estados son del expediente: no cambian los del registro.

### 2.2 Estado de la cadena (17-dic)

- **E1** (unidad dual → T₀): derivado bajo hipótesis. Falta el origen de δ₀ (D-6). PR-B (#83) da la serie completa de
  T₀ en √δ₀.
- **E2** (T₀ → salida de S₀ hacia Mp): derivado bajo hipótesis (C1a y la orientación por reflexión dual). Depende de
  D-1, de la opción C y de D-4.
- **E3** (salida → descarga irreversible): condicional. El control nulo de memoria intrínseca muestra que el desfase
  puro recupera la coherencia; falta un mecanismo interno de irreversibilidad (D-6).
- **E4** (descarga → soporte 0D): incompleto. Depende de la D-2.
- **E5** (0D → cascada V1D–V3D): condicional. La A de R6 no es ciega y sus pesos contienen la Década; T-CASC-1 está en
  borrador (D-5).
- **E6** (cascada → dimensión operativa): incompleto. No hay criterio operativo de dimensión (D-2).
- **E7** (dimensión → cruce de la diagonal Mp → Ep): incompleto. El lema de no-cruce estático lo dificulta; T-CONV-2
  está en borrador revisado (PR-C, #84), y depende de D-3 y D-4.
- **E8** (cruce → Florencia): condicional. El disparador está demostrado (con ρ > 0, el cruce de θ = π/4 y el cambio
  de signo de ⟨γ_S⟩ son el mismo suceso), pero no se ha derivado el cambio de signatura (D-3).
- **E9** (Florencia → tiempo físico y Cronos): condicional. El mapa S → z es una convención calibrada y la unidad de S
  después de Florencia es un hueco declarado.
- **E10** (Cronos → cosmología): contrastado en una realización. R8 da la letra C (PR-A cierra su registro); SPARC y
  Sculptor siguen pendientes.
- **E11** (Victoria → imperfección siguiente): condicional. Falta derivar γ_R, W_max y el exponente de Lydia (opción C).

**Resumen.** Hay dos eslabones derivados bajo hipótesis (E1 y E2), cinco condicionales, tres incompletos (E4, E6 y E7) y
uno contrastado. La cadena está abierta en E4, E6 y E7: ninguna derivación lleva todavía de la descarga a la
dimensionalidad ni de la dimensionalidad al cruce.

### 2.3 Subexpedientes del autor y su correspondencia con los eslabones (17-dic)

Los nombres son literales del acta del 17-dic (§2). La correspondencia y la tabla generada en `docs/h_bridge_001_mapa.md`
son de este expediente. El validador comprueba que A–J son los del acta, que cubren todos los eslabones salvo E10 (que
se declara fuera) y que las prioridades del autor son eslabones incompletos.

| Subexpediente | Investigación (autor) | Eslabón |
|---|---|---|
| H-BRIDGE-001A | Unidad dual y necesidad de imperfección | **E1** |
| H-BRIDGE-001B | Inestabilidad y salida de S₀ | **E2** |
| H-BRIDGE-001C | Irreversibilidad y memoria intrínseca | **E3** |
| H-BRIDGE-001D | Constitución del soporte 0D | **E4** (prioridad) |
| H-BRIDGE-001E | Emergencia de libertades dimensionales | **E6** (prioridad) |
| H-BRIDGE-001F | Cascada y origen de λ | **E5** |
| H-BRIDGE-001G | Conversión Mp → Ep | **E7** (prioridad) |
| H-BRIDGE-001H | Florencia y cambio de signatura | **E8** |
| H-BRIDGE-001I | Emergencia del tiempo y Cronos | **E9** |
| H-BRIDGE-001J | Conexión con Victoria | **E11** |
| — | Cosmología observable: línea observacional y derivación ECV–MCV (opción C) | **E10** (fuera) |

En el orden del autor, F (cascada) va después de E (dimensiones); en la cadena, la cascada (E5) precede a la
dimensionalidad (E6). La tabla es una correspondencia, no un orden. El orden de trabajo es el autorizado (§3).

## 3. Programa de trabajo (orden autorizado por el autor el 17-dic; nada se congela sin él)

El acta del 17-dic (§4) fija este orden:
1. revisión final de T-CONV-2;
2. comprobación con un integrador adaptativo;
3. este expediente;
4. E6;
5. E8;
6. la derivación ECV–MCV;
7. T-CASC-1.

Lo que sigue concreta cada paso con su eslabón:
1. **E7 (G): T-CONV-2.** La revisión final (borrador `f068611b…`, PR-C, #84) espera la aprobación del autor. Es el
   eslabón con experimento listo que más condiciona el resto (E8 y la D-3).
2. **E5 (F): T-CASC-1.** Se prepara sin alterar su carácter ciego, y su borrador espera la aprobación del autor. Una C
   ciega cerraría la vía de los pesos sin el 10.
3. **E6 (E): una dimensión operativa** (paso 4 del orden autorizado). Candidata: la dimensión espectral
   d_s(σ) = −2 d ln P/d ln σ de un operador de difusión derivado del modelo, no elegido a mano, medida en las tres
   etapas de la cascada.
4. **E8 (H): el operador de perturbaciones alrededor del cruce** (paso 5). Comprobar si su tipo cambia (de elíptico a
   hiperbólico) cuando cos 2θ cambia de signo. Es lo que convertiría la coincidencia algebraica del disparador en un
   cambio de signatura.
5. **E10 (fuera): la derivación ECV–MCV de la opción C** (paso 6). Cuándo condensa y cuándo evapora la MCV, y qué cambio
   de signo decide el cruce de w = −1 (identidad de PR-A).
6. **E3 (C): T-ORIG-3a con registro intrínseco.** El criterio ya está en el registro: interferencia M/E < 0,05 desde
   algún N*, sin retocar umbrales. Es la vía de los registros persistentes.
7. **E1 y E11 (A y J): el mapa de Victoria δ_{n+1} = 𝒱(δ_n).** Requiere derivar W_max y γ_R. Un punto fijo atractivo
   (|𝒱′(δ*)| < 1) haría de δ₀ una consecuencia del ciclo anterior.
8. **E4 (D): la constitución del soporte 0D.** Es prioridad del autor, pero depende de la D-2: hasta entonces, el paso
   útil es fijar qué observable distinguiría las dos lecturas de la D-2.

Cada paso declara su refutación en el mapa. Ninguno es todavía una derivación: son propuestas de investigación.

## 4. Objeciones y contraejemplos

- **El atajo fenomenológico** (estudio, §14). Una ley ajustada al final de la cadena puede reproducir la cosmología sin
  la unidad dual. Por eso el criterio 2.1 exige que cada eslabón salga del anterior sin reajustes por nivel.
- **Un cruce transitorio no es una conversión persistente.** T-CONV-2 (PR-C) ya publica, sin letra, la persistencia y
  la monotonía angular.
- **La revisión no es independiente.** Las sesiones de Claude que escriben y revisan este bloque son el mismo modelo
  (manual v0.7, §10). La coincidencia entre implementaciones es reproducibilidad computacional, no validación física.
- **Los estados del mapa son juicios del expediente.** El validador comprueba que citen el registro y los claims tal
  como están, no que el juicio sea correcto. Para eso están los 12 puntos de la §9.

## 5. Estado de evidencia por dimensiones (del expediente en conjunto)

| Dimensión | Estado |
|---|---|
| Ontología | Núcleo definido, con ambigüedades que bloquean eslabones: D-2 (E4 y E6) y D-6 (E1 y E3) |
| Matemática | E1 y E2 derivados bajo hipótesis y el disparador de E8 demostrado; E4, E6 y E7 incompletos |
| Física | Pendiente en todos los eslabones |
| Computación | Validador del mapa verificado con ocho mutantes; implementaciones parciales en E1–E3, E5, E7, E8 y E10 |
| Empiria | Solo E10, con una realización contrastada (R8, letra C) |

## 6. Código, tests y reproducción

- **Comandos.**
  - `python scripts/check_h_bridge_001.py` valida el mapa frente a los registros y escribe la vista.
  - `python scripts/check_h_bridge_001.py --check` la compara con la guardada.
- **Tests (`tests/test_h_bridge_001.py`).** Comprueban que el mapa es válido, que la vista no diverge y que el
  validador falla con cada uno de ocho mutantes:
  - una cadena rota;
  - una hipótesis inexistente;
  - una prueba ajena;
  - una fila de claims con otro estado;
  - una ruta inexistente;
  - una decisión que no está pendiente;
  - un campo vacío;
  - un estado fuera del vocabulario.
- **El mapa como candado.** Si el registro cambia (una decisión resuelta o una fila que cambia de estado), el validador
  falla hasta que se actualice el mapa.

## 7. Impacto y recomendaciones para la v36

- **Impacto.** No cambia ningún estado ni ninguna cifra publicada.
- **Recomendación 1.** La v36 podría presentar la cadena con el estado de cada eslabón, separando las derivaciones bajo
  hipótesis de las convenciones (E9) y de lo pendiente (E4, E6, E7).
- **Recomendación 2.** La Prop. 3.5 debería citar su dependencia de T-CONV-2 y de la D-3.

## 8. Decisiones pendientes del autor que condicionan la cadena

Texto literal del registro; entre paréntesis, los eslabones que condicionan.

- **D-1 (E2).** «¿En qué sede vive la inestabilidad de S₀: Basal con cima, S₀ cuántico no estacionario o Basal
  cuantizado?»
- **D-2 (E4, E6).** «¿PP y AP son dos lugares del soporte o dos estados internos de un mismo punto?»
- **D-3 (E7, E8).** «Si ninguna ruta cruza, ¿la Prop. 3.5 pasa a «se acerca con residuo» o a definición (θ_imp)?»
- **D-4 (E2, E7).** «¿Puede la parte orientada cambiar de signo a lo largo de S, o la proto-gravedad la fija para todo
  el ciclo?»
- **D-5 (E5).** «¿Los colapsos son nucleados o espinodales, a la luz de la decisión del 22-nov?»
- **D-6 (E1, E3).** «¿Qué es inevitable para toda imperfección: que el estado sin forma deje de serlo o que el primer
  colapso se complete siempre?»
- **Opción C (E2, E11).** «¿Es el signo de ē (la orientación hacia Mp) un principio?»

**Pregunta concreta al autor.** ¿Cuál de estas decisiones quieres abordar primero?
- La **D-2** es la única que condiciona los dos eslabones incompletos sin experimento preparado (E4 y E6).
- La **D-3** solo hace falta si T-CONV-2 no cruza, así que puede esperar a su corrida.

El expediente no propone respuestas a estas decisiones: son ontológicas y reservadas al autor.

## 9. 12 puntos para la revisión cruzada

1. **Hipótesis investigada.** La cadena E1–E11 describe con fidelidad el estado del repositorio en `e11730c`; los
   eslabones abiertos son E4, E6 y E7.
2. **Fundamento ontológico.** La unidad dual Mp/Ep con imperfección intrínseca (axiomas del Tratado de Fundamentos,
   según los resume el estudio en §5.1).
3. **Ecuaciones y definiciones.** El criterio 2.1. En el mapa: ⟨γ_S⟩ = ρ² cos 2θ (E8), d_s(σ) (E6) y δ_{n+1} = 𝒱(δ_n)
   (E11), como candidatas.
4. **Supuestos auxiliares.** Los de cada fila del registro citada; los estados de eslabón son del expediente.
5. **Archivos.** `docs/h_bridge_001_expediente.md`, `docs/h_bridge_001_mapa.yaml`, `docs/h_bridge_001_mapa.md`,
   `scripts/check_h_bridge_001.py`, `tests/test_h_bridge_001.py` y el CHANGELOG.
6. **Comandos.** `pytest tests/test_h_bridge_001.py` y `python scripts/check_h_bridge_001.py --check`.
7. **Resultados.** Mapa válido; 11 eslabones: 2 derivados bajo hipótesis, 5 condicionales, 3 incompletos y 1
   contrastado.
8. **Incertidumbres.** El estado de cada eslabón es un juicio. La guía del autor para H-BRIDGE-001 (sección 5 del
   16-dic) no está en esta sesión.
9. **Errores que buscar.**
   - Un eslabón marcado derivado que use una escala o un tiempo impuestos.
   - Una prueba asignada a un eslabón que no ataca.
   - Una decisión del autor que condicione más eslabones de los listados.
   - Que E7 deba ir antes que E6 (el estudio pone el cruce después de V3D).
10. **Experimentos alternativos.**
    - Ordenar la cadena con el cruce antes de la cascada y comprobar qué cambia.
    - Construir el mapa de dependencias de las cifras (qué resultado usa T₀ cúbica o completa) como grafo verificable.
11. **Consecuencias.** Orienta PR-D a PR-M: cada PR futuro debería decir qué eslabón ataca y actualizar el mapa.
12. **Criterios de refutación.** Los de cada eslabón en el mapa. Para el expediente: un eslabón derivado bajo hipótesis
    cuya derivación cite un resultado que no está en el repositorio.

## 10. Lo que este expediente no hace

- No congela T-CONV-2 ni T-CASC-1.
- No corre ningún brazo.
- No cambia los estados de H-ORIG-*, H-CONV-1, H-CASC-1, H-DIM-1, H-FLOR-1, H-VIC-1 ni H-DARK-*.
- No responde a las decisiones del autor.
- No atribuye al autor las formulaciones del estudio.
