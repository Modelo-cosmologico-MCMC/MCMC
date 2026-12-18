# Decisiones y autorizaciones del autor — 17 de diciembre de 2026

**Custodia.** El 17-dic-2026 el autor pegó en la sesión de Claude Code (session_01Jg5rS8XrMpSDNczs7rKG3i) un texto en
varias partes:
1. una revisión de la PR #84 escrita por ChatGPT;
2. una «Respuesta personalizada para Claude Code» titulada «Decisión del autor — Revisión final de T-CONV-2 y
   continuación de H-BRIDGE-001»;
3. la guía de H-BRIDGE-001 del 16-dic, que faltaba en la sesión;
4. la elección de la opción C para la línea ECV–MCV;
5. el orden de ejecución autorizado;
6. una valoración de ChatGPT sobre la identidad de PR-A.

Los pasajes que enuncian decisiones o autorizaciones se copian aquí literalmente.

- **Autoría.** La respuesta la redactó un asistente («Esta es la respuesta que te recomiendo enviarle») y el autor la
  entregó. Se sigue como decisión del autor donde el texto la enuncia como tal. Sus formulaciones técnicas (reglas de
  refinamiento, listas de integradores y de dependencias) son guía de trabajo y no se atribuyen al autor como decisiones
  ontológicas (instrucción del 3-dic).
- **Qué no se copia.** La revisión de ChatGPT de la PR #84 (§1) y su valoración final de la identidad de PR-A (segundo
  §4) son de ChatGPT, no del autor. Su contenido técnico se cita donde se usa. ChatGPT declaró que revisó los ficheros de
  GitHub sin ejecutar la suite ni los integradores.
- **Quién escribe esta acta.** La sesión de Claude Code que la recibe. Es el mismo modelo que las sesiones de Claude del
  bloque P0: la revisión cruzada entre ambas no es independiente de modelo (manual v0.7, §10).

---

## 1. Revisión final de T-CONV-2 (pasajes literales)

> Apruebo mantener las dos puertas numéricas nuevas con capacidad de producir **INDETERMINADO**.

> Sin embargo, tras la revisión cruzada de ChatGPT sobre la PR #84, quiero incorporar las siguientes comprobaciones antes de congelar definitivamente la preinscripción.

> ### 1. Mantener las dos puertas actuales
>
> Conserva:
>
> - El acuerdo entre los detectores de cruce mediante θ y χ.
> - La estabilidad del primer cruce al dividir el paso de integración por dos.
> - La tolerancia actual de \(10^{-3}\) en S.
> - La capacidad de ambas puertas de producir INDETERMINADO.
>
> Un fallo de convergencia o detección debe identificarse como una insuficiencia computacional.

> ### 2. Añadir estabilidad de clasificación respecto a la ventana
>
> La función `refinement_check` debe comprobar también que el refinamiento conserva la pertenencia del primer cruce a la ventana preinscrita.
>
> \[
> S_\times\in[0.95,1.05].
> \]
>
> Introduce una regla explícita para estos casos.
>
> - Si ambas resoluciones coinciden en la clasificación y cumplen la tolerancia, supera la puerta.
> - Si cambia la clasificación, ejecuta un refinamiento adicional a \(h/4\).
> - Si persiste la ambigüedad, devuelve INDETERMINADO.
> - Si se recupera la estabilidad, exige que el resultado final esté suficientemente separado de la frontera considerando el error numérico estimado.
>
> Aplica esta comprobación a ambos extremos de la ventana.

> ### 3. Protección frente a falsos negativos
>
> Actualmente `needs_refinement` devuelve `False` cuando no existe un primer cruce detectado.
>
> Quiero estudiar la posibilidad de que una trayectoria atraviese brevemente la diagonal entre dos puntos de integración y el detector no registre el evento.
>
> Implementa una protección mediante alguna combinación justificada de:
>
> - Refinamiento preventivo cuando la trayectoria se aproxime a la diagonal.
> - Detección de eventos mediante interpolación.
> - Integración adaptativa independiente.
> - Refinamiento de las configuraciones que sustenten una conclusión C.
> - Control de máximos angulares próximos al umbral.
>
> Siempre que el coste computacional sea razonable, prefiero repetir todas las configuraciones con \(h/2\), incluidas las que inicialmente no presentan cruce.
>
> Registra por separado cualquier aparición o desaparición de cruces al cambiar la resolución.

> ### 4. Comprobar la validez de la integración refinada
>
> La corrida refinada debe superar sus propias comprobaciones de:
>
> - Finalización correcta.
> - Ausencia de divergencias.
> - Conservación y balance de trabajo.
> - Valores finitos.
> - Acuerdo entre detectores.
> - Permanencia dentro del dominio físico.
>
> No consideres suficiente que el primer cruce refinado coincida con el original si la trayectoria refinada presenta posteriormente una integración inválida.

> ### 5. Integrador independiente
>
> Antes de congelar, procede con la comprobación propuesta mediante `solve_ivp` adaptativo sobre el reloj por defecto y los controles sintéticos autorizados.
>
> Compara, cuando sea aplicable:
>
> - RK45.
> - DOP853.
> - Radau o BDF si aparecen condiciones de rigidez.
> - Integrador original del repositorio.
>
> Registra las tolerancias absolutas y relativas, el número de evaluaciones, las diferencias máximas y las discrepancias en las variables fundamentales.
>
> Comprueba especialmente:
>
> \[
> \rho,\quad\theta,\quad\chi,\quad S,\quad T,\quad V.
> \]
>
> Esta comprobación debe preservar el carácter ciego de T-CONV-2. No ejecutes todavía los brazos experimentales pendientes.

> ### 6. Conservación de la pregunta científica original
>
> Mantén sin modificación sustantiva:
>
> - La ventana de cruce.
> - La rejilla de imperfecciones.
> - Los brazos A, B, C y D.
> - Las escalas de calibración.
> - El criterio de una única escala común.
> - La decisión relativa a la tensión del reloj de referencia.
> - La separación entre cruce, monotonía, persistencia y Florencia.
>
> Conserva la letra original para la existencia del cruce y publica por separado los diagnósticos adicionales.
>
> Quiero distinguir rigurosamente los siguientes resultados:
>
> 1. Existencia de un cruce.
> 2. Existencia de un cruce en la ventana requerida.
> 3. Conversión persistente.
> 4. Conversión monótona.
> 5. Irreversibilidad.
> 6. Disparador físico de Florencia.
> 7. Emergencia del régimen temporal.
>
> La verificación de uno de ellos no implica automáticamente los siguientes.

> ### 7. Nueva versión de la preinscripción
>
> Conserva el borrador actual con su SHA-256 histórico:
>
> ```text
> 0b1a79b278b5fdef5c6e7d34c90130f9dade9d2c24d21e27ce4ecc61edee09ac
> ```
>
> Prepara una revisión final incorporando estas protecciones.
>
> Genera una nueva huella SHA-256, documenta las diferencias y presenta el borrador definitivo para mi aprobación.
>
> **Esta respuesta autoriza la revisión del instrumento y mantiene las puertas vinculantes. La congelación y corrida quedan pendientes de la aprobación del nuevo hash.**

## 2. H-BRIDGE-001 (pasajes literales)

> Quiero mantener los siguientes subexpedientes:
>
> | Expediente | Investigación |
> |---|---|
> | H-BRIDGE-001A | Unidad dual y necesidad de imperfección |
> | H-BRIDGE-001B | Inestabilidad y salida de S₀ |
> | H-BRIDGE-001C | Irreversibilidad y memoria intrínseca |
> | H-BRIDGE-001D | Constitución del soporte 0D |
> | H-BRIDGE-001E | Emergencia de libertades dimensionales |
> | H-BRIDGE-001F | Cascada y origen de λ |
> | H-BRIDGE-001G | Conversión Mp → Ep |
> | H-BRIDGE-001H | Florencia y cambio de signatura |
> | H-BRIDGE-001I | Emergencia del tiempo y Cronos |
> | H-BRIDGE-001J | Conexión con Victoria |
>
> Integra esta estructura con los once eslabones de la PR #86 mediante una tabla de correspondencias, conservando el trabajo existente.
>
> Prioriza los eslabones incompletos E4, E6 y E7.

## 3. Línea ECV–MCV (pasajes literales)

> Elijo la **opción C: derivar primero cuándo evapora y cuándo condensa la MCV**.
>
> Antes de realizar una nueva ronda cosmológica quiero comprender el mecanismo físico que determina el sentido de la conversión.

> Determina específicamente la diferencia entre un cambio de signo del flujo instantáneo de conversión y un cambio de signo de la conversión acumulada respecto a la referencia inicial.
>
> Quiero saber qué condiciones físicas permiten ambos fenómenos y cuál de ellos determina realmente el cruce de \(w=-1\).
>
> No selecciones una nueva ley Q por su capacidad para reproducir los datos ya observados. Primero deriva el mecanismo y después diseña el contraste.

La lista de dependencias que pide investigar (densidad local, potencial gravitatorio, curvatura, estado dinámico del
halo, expansión, equilibrio y estabilidad, conservación covariante e inversión del flujo) es guía de trabajo. La
recogen los documentos de esa línea.

## 4. Orden de ejecución autorizado (pasaje literal)

> 1. Revisión final de T-CONV-2.
> 2. Comprobación independiente con integrador adaptativo.
> 3. Actualización del expediente H-BRIDGE-001.
> 4. Investigación operativa de la dimensionalidad E6.
> 5. Investigación del cambio de tipo del operador en E8.
> 6. Derivación física de evaporación y condensación ECV–MCV.
> 7. Preparación de T-CASC-1 sin alterar su carácter ciego.
>
> Mantén las cuatro PR actuales en borrador hasta completar las revisiones correspondientes.
>
> No fusiones, congeles ni modifiques el canon sin mi aprobación.

---

## Qué se hace con estas decisiones

- **T-CONV-2.** La revisión final la hace la rama de PR-C (`theory/crossing-routes-review`, #84).
  - **Puertas.** Las dos puertas siguen siendo vinculantes. Se añaden la estabilidad de clasificación con h/4, la
    validez de las corridas refinadas y la protección frente a falsos negativos: todas las configuraciones se repiten
    con h/2.
  - **Comprobación previa.** Antes de congelar se compara el reloj por defecto con integradores adaptativos, sin correr
    ningún brazo.
  - **Borrador.** Lleva un sha256 nuevo y su predecesor `0b1a79b2…` queda en la historia. Congelarlo y correrlo esperan
    la aprobación del autor citando el sha256 nuevo.
- **H-BRIDGE-001.** La rama `research/bridge-001` (#86) añade los subexpedientes A–J con su correspondencia con E1–E11.
- **ECV–MCV.** La derivación de la opción C va en una rama nueva, sin ronda cosmológica ni ley Q elegida por ajuste.
- **Reservado.** Siguen esperando la aprobación del autor congelar, fusionar, cambiar el canon, los axiomas o los
  significados, y publicar.
