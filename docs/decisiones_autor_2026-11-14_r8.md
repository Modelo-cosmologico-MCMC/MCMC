# Decisiones del autor del 14-nov-2026: las cuatro decisiones de R8 (conversión ECV–MCV frente a los datos)

Acta de las respuestas de Adrián Martínez Estellés al diálogo de decisiones de R8 del 14-nov-2026, hecho antes de construir
el instrumento y con la decisión 8 del 13-nov ya tomada (`docs/decisiones_autor_2026-11-13.md`, que no se toca: su sha256
está congelado en las preinscripciones de R6). El texto de cada respuesta es literal: la preinscripción de R8 y su fila del
registro lo citan por este fichero y por su sha256. Las fórmulas van como el autor las escribió.

Nota de custodia (2-dic-2026). El acta se escribió el 14-nov en el contenedor de la sesión, pero no llegó a subirse antes de
que el contenedor se reciclara. Se reescribe el 2-dic con el mismo texto, copiado de la respuesta del autor que conserva la
conversación de la sesión. Ninguna palabra del autor se ha cambiado.

| N.º | Pregunta | Qué fija |
|---|---|---|
| 1 | ¿Qué rango admisible tienen las constantes de las leyes? | El dominio en el que vale la letra y la extensión sin letra |
| 2 | ¿Qué regla de letras lleva el contacto? | A, B, C e INDETERMINADO, y cómo se calibra la significación |
| 3 | ¿Dónde aparece la masa convertida, a efectos del crecimiento? | El cierre principal de las perturbaciones y el de sensibilidad |
| 4 | ¿Se congela y se corre, o se revisa antes el borrador? | El orden: borrador, revisión, congelación con sha256 y solo entonces los datos |

## Decisión 1 de R8: rango admisible de las constantes

Pregunta: «R8 (catálogo de conversión ECV–MCV frente a los datos): ¿qué rango admisible se congela para las constantes de las leyes (ξ del contacto, ξ_t, ξ_s, ξ_4, ξ_e)?». Opciones que se le presentaron: «0 a 1, con extensión (Recomendado)», «0 a 1, sin extensión» y «Sin cota superior, con letra». El autor respondió con texto propio:

> ### R8 · Decisión 1 de 4 — Rango admisible de las constantes de conversión ECV–MCV
>
> **Decisión del autor: adoptar el intervalo principal \(0\leq\xi_i\leq1\), con extensión exploratoria sin letra.**
>
> La ontología del MCMC establece que la ECV y la MCV son manifestaciones relacionadas de la energía sellada primordial. Su intercambio puede depender del entorno gravitatorio, del confinamiento y de las condiciones del borde de las estructuras.
>
> Considero necesario limitar inicialmente las constantes de conversión a un rango adimensional común y previamente definido, evitando que la validación del modelo dependa de introducir intensidades arbitrariamente grandes después de conocer los resultados observacionales.
>
> Por ello, adopto el intervalo [0,1] como dominio primario de R8 para los coeficientes de atrapamiento, barrido, contacto y escape que constituyan parámetros libres.
>
> Este intervalo constituye una restricción operativa de la preinscripción y no una demostración de que todas las constantes sean probabilidades o eficiencias físicas estrictamente limitadas a la unidad.
>
> El mecanismo de contacto \(Tc+E2\) conservará su definición original: la condensación estará controlada por \(\xi\) y la evaporación E2 mantendrá su normalización fijada por la ley del borde. Antes de ejecutar R8 se comprobará que el código utiliza exactamente esa formulación.
>
> Los criterios de letra se aplicarán exclusivamente a las soluciones obtenidas dentro del dominio principal, con las condiciones de estabilidad, conservación y positividad previamente establecidas.
>
> Se permitirá una exploración adicional fuera del intervalo para identificar qué valores serían necesarios para alcanzar las restricciones sobre \(w_0,w_a\), siempre que la formulación permanezca matemáticamente regular y físicamente evaluable.
>
> Esta extensión no tendrá letra, no modificará el resultado principal y no podrá utilizarse retrospectivamente para declarar validado un mecanismo que haya fallado dentro del rango congelado.
>
> Si una ley requiere coeficientes superiores a la unidad, se registrará la magnitud del exceso y se estudiará su posible interpretación física como una cuestión independiente.
>
> El modelo sin intercambio \(Q=0\) permanecerá como control explícito.
>
> Se mantendrán los datos, las covarianzas, los criterios de aceptación y los métodos de inferencia congelados antes de la ejecución.
>
> **Principio de validación:** la ontología debe determinar qué mecanismos son físicamente admisibles, mientras que los datos deben establecer cuáles sobreviven al contraste. No se ampliará el significado de un parámetro solamente para conseguir un ajuste favorable.

## Decisión 2 de R8: regla de letras del contacto

Pregunta: «R8: ¿qué regla de letras se congela para el brazo principal (contacto Tc+E2) frente a DESI DR2 + DES-Dovekie + CMB?». Opciones que se le presentaron: «Mejora y compatibilidad (Recomendado)», «Solo el plano (w0, wa)» y «Solo razón de verosimilitudes». El autor respondió con texto propio:

> ### R8 · Decisión 2 de 4 — Regla de letras para el contacto ECV–MCV
>
> **Decisión del autor: adoptar la regla de mejora estadística y compatibilidad cosmológica.**
>
> El brazo principal de R8 será el mecanismo de contacto \(Tc+E2\), entendido como condensación de ECV en MCV y evaporación de MCV hacia ECV en el borde gravitatorio de las estructuras.
>
> La validación deberá comprobar dos propiedades distintas:
>
> 1. Que el mecanismo proporcione una mejora estadísticamente significativa respecto al modelo de referencia ΛCDM, utilizando conjuntamente DESI DR2, DES-Dovekie y CMB.
> 2. Que su evolución cosmológica sea compatible con la región conjunta del 95 % de los parámetros \(w_0,w_a\), obtenida del ajuste fenomenológico \(w_0w_a\)CDM previamente seleccionado.
>
> La asignación de letras será:
>
> **A:** mejora significativa frente a ΛCDM (\(p<0,05\)), compatibilidad con la región conjunta del 95 % de \(w_0,w_a\) y superación de todas las condiciones físicas obligatorias.
>
> **B:** mejora significativa frente a ΛCDM (\(p<0,05\)) y superación de las condiciones físicas, pero sin alcanzar la región conjunta del 95 % en el plano \(w_0,w_a\).
>
> **C:** ausencia de mejora estadísticamente significativa o incumplimiento de alguna condición física obligatoria.
>
> **INDETERMINADO:** imposibilidad de completar una comprobación necesaria por limitaciones numéricas, ausencia de una calibración estadística válida o falta de información suficiente.
>
> El estadístico de comparación será la diferencia entre los mejores ajustes de ΛCDM y del contacto, con una calibración de significación apropiada para la relación matemática real entre ambos modelos.
>
> No se aplicará automáticamente la distribución asintótica de Wilks si ΛCDM no está anidado regularmente dentro del contacto.
>
> La región cosmológica del 95 % será conjunta y bidimensional. La proyección del contacto al plano \(w_0,w_a\) quedará matemáticamente definida antes de consultar los resultados.
>
> Las condiciones físicas obligatorias incluirán conservación del intercambio energético, densidades positivas, estabilidad de perturbaciones y compatibilidad con las restricciones de crecimiento de estructuras previamente especificadas.
>
> El rango principal de constantes continuará siendo \(0\leq\xi_i\leq1\). Las extensiones exploratorias superiores a la unidad no podrán modificar la letra.
>
> El contacto será la única hipótesis principal de esta prueba. Las demás leyes del catálogo se evaluarán como alternativas secundarias, con la multiplicidad correspondiente.
>
> Un resultado A indicará que el contacto supera los criterios cosmológicos y físicos preinscritos de R8, pero no constituirá una demostración de toda la ontología del MCMC ni de la emergencia primordial de sus dimensiones.
>
> **Principio de validación:** el mecanismo debe explicar los datos mejor que el referente cosmológico, alcanzar una evolución compatible con las restricciones observacionales y conservar simultáneamente su consistencia física.

## Decisión 3 de R8: cierre de las perturbaciones

Pregunta: «R8: para el crecimiento de estructuras hay que declarar dónde aparece la masa convertida entre ECV y MCV. ¿Qué cierre es el principal?». Opciones que se le presentaron: «Traza los halos (Recomendado)», «Homogénea» y «Los dos deben pasar». El autor respondió con texto propio:

> R8 · Decisión 3 de 4 — Cierre de crecimiento de estructuras
>
> Decisión del autor: adoptar como cierre principal la conversión que traza los halos, manteniendo la conversión homogénea como prueba de sensibilidad sin letra.
>
> La ontología del MCMC considera la MCV una manifestación de energía sellada que adquiere confinamiento gravitatorio. Por ello, la conversión ECV–MCV debe relacionarse principalmente con las estructuras gravitatorias donde se producen las condiciones físicas de atrapamiento y liberación.
>
> En el mecanismo de contacto (Tc+E2), la condensación y evaporación tienen lugar en el borde gravitatorio de los halos. La aparición o desaparición de MCV debe seguir espacialmente ese proceso y no distribuirse uniformemente por el universo sin justificación adicional.
>
> Adopto como cierre principal una transferencia asociada a los halos anfitriones, cuya integración espacial reproduzca la tasa cosmológica de intercambio (Q(a)) previamente definida.
>
> Para una primera aproximación lineal, se estudiará el cierre proporcional al contraste local de MCV, (\delta Q=Q\delta_M), que elimina el término explícito de dilución por creación homogénea en la ecuación de continuidad.
>
> Sin embargo, esta relación se considera una aproximación efectiva que requiere verificar su compatibilidad con la distribución real de halos y con la conservación covariante de energía y momento.
>
> El desarrollo completo deberá incorporar, cuando resulte necesario, el sesgo de halos, la distribución espacial del intercambio en el borde, la dependencia de escala y el movimiento de la materia convertida.
>
> El cierre homogéneo se ejecutará como sensibilidad previamente especificada, sin modificar la letra principal.
>
> La condición de crecimiento para la letra de R8 se aplicará únicamente al cierre principal, utilizando los observables, tolerancias y criterios estadísticos congelados.
>
> Si el cierre principal incumple las restricciones de crecimiento, la letra será C aunque el cierre homogéneo obtenga resultados favorables.
>
> Si el principal supera las pruebas y el homogéneo falla, se conservará la letra original, declarando expresamente la sensibilidad del resultado a la localización de la conversión.
>
> Si no puede establecerse una formulación consistente del intercambio de energía y momento, o no puede completarse su cálculo, el resultado permanecerá INDETERMINADO hasta resolver esa limitación.
>
> Principio ontológico: la MCV no surge indistintamente en todo el espacio, sino que su manifestación y evolución están ligadas a las condiciones gravitatorias de las estructuras. El crecimiento cósmico debe evaluarse conservando esa relación, sin introducir mecanismos de homogeneización contrarios a la hipótesis principal.

## Decisión 4 de R8: revisión antes de congelar

Pregunta: «R8: una vez construido el instrumento y comprobado solo con datos sintéticos, ¿congelo la preinscripción y corro contra los datos, o quieres leer antes el borrador?». Opciones que se le presentaron: «Congela y corre (Recomendado)» y «Enséñame antes el borrador». El autor respondió con texto propio:

> ### R8 · Decisión 4 de 4 — Revisión previa a la congelación
>
> **Decisión del autor: mostrar y revisar la preinscripción completa antes de congelarla y ejecutar el contraste con datos observacionales.**
>
> Autorizo la preparación del instrumento R8 y su validación mediante pruebas sintéticas, manteniendo las decisiones ontológicas, matemáticas y estadísticas establecidas en las tres preguntas anteriores.
>
> Antes de acceder a los resultados observacionales, quiero revisar el documento íntegro de preinscripción y comprobar que el instrumento representa fielmente el mecanismo físico del MCMC.
>
> El borrador deberá contener las ecuaciones de conversión, los rangos admisibles, el cierre de perturbaciones, la definición del contacto \(Tc+E2\), las condiciones de estabilidad y crecimiento, los procedimientos estadísticos y la asignación de letras.
>
> El PR se abrirá inicialmente como borrador, sin congelación definitiva ni ejecución de los ajustes observacionales.
>
> Una vez revisado y aprobado, se realizará la congelación mediante un commit identificable, acompañado de hashes SHA-256 del protocolo y los archivos correspondientes.
>
> Solo después de esa congelación se ejecutará la evaluación con DESI DR2, DES-Dovekie y CMB, conservando los resultados completos, incluidos los negativos e indeterminados.
>
> Cualquier modificación posterior que pueda afectar al resultado requerirá una nueva ronda, identificada expresamente como no ciega.
>
> **Principio de validación:** las ecuaciones y los criterios deben estar establecidos antes de conocer el resultado. El experimento debe evaluar el modelo, no permitir que el modelo se adapte retrospectivamente al experimento.
