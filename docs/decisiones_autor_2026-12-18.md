# Decisiones y autorizaciones del autor — 18 de diciembre de 2026

**Custodia.** El 18-dic-2026, a las 17:25 UTC, el autor pegó en la sesión de Claude Code
(session_01Jg5rS8XrMpSDNczs7rKG3i) un texto sin palabras propias añadidas, en dos partes:
1. un bloque de tres párrafos, sin firma, sobre la PR #84 (el «revisor» de esta acta);
2. una revisión de ChatGPT dirigida al autor. Incluye una «Respuesta completa que recomiendo enviar a Claude Code»
   titulada «Decisiones del autor — Continuación del MCMC, 18 de diciembre de 2026».

Los pasajes que enuncian el hallazgo del revisor, las decisiones o las autorizaciones se copian aquí literalmente.

- **Autoría.**
  - El bloque del revisor no lleva firma. No se atribuye al autor ni a ChatGPT; se cita como «el revisor».
  - La respuesta de la parte 2 la redactó ChatGPT («Puedes utilizar la siguiente orden personalizada»; «El texto anterior
    está preparado para que puedas transmitir tu decisión a Claude Code») y el autor la entregó.
  - Se sigue como decisión del autor donde el texto la enuncia como tal.
  - ChatGPT advierte que las decisiones ontológicas sobre D-2, E6 y ECV–MCV son propuestas que el autor debe reconocer como
    propias, y que no las considera confirmadas (§2 de esta acta). El autor las entregó sin palabras propias. Por eso se
    registran como interpretaciones propuestas para investigar: orientan líneas de trabajo, no entran en el canon y no se
    atribuyen al autor como formulaciones técnicas confirmadas (instrucción del 3-dic).
- **Qué no se copia.** La valoración de ChatGPT sobre E8 (su §3) y sobre la dirección del MCMC (su §5) es de ChatGPT, no
  del autor.
- **Quién escribe esta acta.** La sesión de Claude Code que la recibe. Es el mismo modelo que las sesiones de Claude del
  bloque P0: la revisión cruzada entre ambas no es independiente de modelo (manual v0.7, §10).

---

## 1. El hallazgo del revisor sobre la PR #84 (literal)

> Antes de aprobar la huella f068611b… de T-CONV-2, añadiría una prueba sintética. Al revisar el código de la PR #84 en GitHub (https://github.com/Modelo-cosmologico-MCMC/MCMC/blob/cdd5e001fd4840f49050f364a0499b75e749daf2/core/crossing_routes.py#L222-L241), vi que omite el intervalo inmediatamente anterior al primer cruce detectado, incluso si su propia regla lo marcaría como de riesgo.
>
> Comprobé un ejemplo: con pasos (h) y (h/2), el primer cruce aparente cae en 0,9510 y 0,9504, ambos dentro de la ventana. Pero una muestra intermedia a (h/4) puede revelar un cruce anterior en 0,94875, fuera de la ventana. El código actual no pediría ese refinamiento.
>
> Yo incluiría ese intervalo en el control de riesgo y añadiría este caso a las pruebas antes de generar la huella definitiva. Es un ejemplo sintético, no un resultado físico. No he tocado la PR ni ejecutado los brazos del experimento.

---

## 2. Lo que ChatGPT comprobó y la limitación que señala (literal)

Apertura de su revisión:

> Adrián, he revisado el nuevo informe de Claude Code y contrastado las ocho PR con GitHub. **Esta vez recomiendo aprobar la congelación y ejecución de T-CONV-2.**

Lo que ejecutó:

> He ejecutado aisladamente las funciones de resolución sobre los trece casos sintéticos del repositorio. Todos reproducen los resultados esperados.
>
> No he ejecutado la suite completa ni repetido los integradores adaptativos. Tampoco he ejecutado ningún brazo experimental.

La limitación:

> Queda una limitación menor. Dos resoluciones que permanezcan en el mismo lado de una frontera, aunque estén muy próximas a ella, pueden superar la comprobación sin activar h/4. Recomiendo estudiarla posteriormente como sensibilidad adicional, conservando el protocolo actual.

Sus advertencias:

> Las decisiones ontológicas sobre D-2, E6 y ECV–MCV son propuestas que debes reconocer como propias antes de enviarlas. No las considero decisiones tuyas ya confirmadas.

> No he realizado modificaciones en GitHub ni he autorizado la ejecución en tu nombre. El texto anterior está preparado para que puedas transmitir tu decisión a Claude Code.

---

## 3. Decisiones del autor — Continuación del MCMC (pasajes literales)

El texto que el autor entregó bajo ese encabezado, hasta su última restricción, sin omisiones.

> He revisado el informe consolidado, las últimas modificaciones del repositorio y las comprobaciones realizadas por ChatGPT sobre T-CONV-2.
>
> Quiero proceder con las siguientes decisiones y líneas de investigación.
>
> ### 1. Aprobación de T-CONV-2
>
> **Apruebo expresamente congelar y posteriormente ejecutar la preinscripción T-CONV-2 cuyo borrador tiene la siguiente huella SHA-256:**
>
> ```text
> f068611b4d8dd6154a91df29196986f60c09d50cbd54180332b9974b95cee738
> ```
>
> Autorizo registrar literalmente esta aprobación en:
>
> ```text
> docs/aprobacion_autor_t_conv_2.md
> ```
>
> Comprueba que el borrador regenerado coincide exactamente con la huella aprobada antes de congelarlo.
>
> Procede en este orden:
>
> 1. Registrar mi aprobación.
> 2. Comprobar la integridad del borrador y sus dependencias.
> 3. Verificar los controles previos y los integradores adaptativos.
> 4. Congelar la preinscripción en un commit identificable.
> 5. Verificar la huella de la preinscripción congelada.
> 6. Ejecutar los brazos experimentales.
> 7. Analizar los resultados mediante las reglas congeladas.
> 8. Publicar los resultados completos, incluidos los negativos e indeterminados.
> 9. Abrir la PR-D correspondiente.
> 10. Preparar la revisión adversarial para ChatGPT.
>
> Mantén vinculantes todas las puertas numéricas aprobadas.
>
> No modifiques los criterios después de observar los resultados.
>
> #### Resultados que quiero recibir
>
> Para cada brazo y cada valor de \(\delta_0\), registra:
>
> - Existencia de cruce.
> - Primer y último cruce.
> - Valor de \(S_\times\).
> - Diferencia respecto a \(S=1\).
> - Diferencia respecto a \(S=1.001\).
> - Monotonía angular.
> - Persistencia.
> - Retrocesos.
> - Estado final.
> - Tensión primordial completa y canónica.
> - Balance de trabajo.
> - Estabilidad numérica.
> - Escala de calibración.
> - Dependencia respecto a las condiciones iniciales.
> - Comportamiento de \(\langle\gamma_S\rangle\).
>
> Mantén separados los siete niveles definidos en el protocolo.
>
> Un resultado A sobre la existencia del cruce no deberá presentarse automáticamente como demostración de la emergencia temporal.
>
> ### 2. T-CASC-1 — Elijo la opción C ampliada
>
> Autorizo revisar el borrador de T-CASC-1 incorporando las dos puertas numéricas adicionales de la opción B y la comprobación independiente de la opción C.
>
> Incluye:
>
> - Estabilidad de clasificación en los extremos del intervalo [7,14].
> - Comprobación de la validez completa de las corridas refinadas.
> - Integrador independiente sobre los resultados públicos de R6.
> - Refinamiento adicional cuando exista ambigüedad.
> - Detección de cambios de orden entre colapsos.
> - Verificación de la estabilidad de los cocientes.
> - Control de subdesbordamiento mediante las variables logarítmicas.
> - Comparación entre amplitudes y sus logaritmos cuando ambas representaciones sean numéricamente utilizables.
>
> Mantén intactos los resultados históricos de R6.
>
> No ejecutes las leyes ciegas durante esta preparación.
>
> Genera una nueva versión del borrador, documenta las diferencias y entrégame su SHA-256 definitivo para aprobarlo antes de congelar.
>
> ### 3. D-2 — Naturaleza de PP y AP
>
> Mi interpretación ontológica propuesta es que PP y AP representan inicialmente dos estados o posibilidades internas de una misma unidad primordial.
>
> La unidad dual irreductible no presupone dos lugares espacialmente separados.
>
> Antes de la constitución del soporte geométrico, la distinción entre ambos debe entenderse internamente.
>
> Quiero investigar si la evolución de estas diferencias internas puede producir relaciones distinguibles, registros y estructuras capaces de constituir posteriormente un soporte extensivo.
>
> Debemos separar:
>
> - Distinción interna.
> - Diferenciación entre configuraciones.
> - Constitución de individualidad.
> - Aparición de relaciones de incidencia.
> - Constitución de soporte.
> - Aparición de extensión.
> - Emergencia dimensional.
>
> No quiero introducir dos puntos espaciales iniciales para explicar posteriormente el nacimiento del espacio.
>
> Si esta interpretación impide matemáticamente la emergencia del soporte mediante los mecanismos conocidos, registra esa limitación e investiga qué estructura adicional sería necesaria.
>
> ### 4. E6 — Constitución y crecimiento del soporte
>
> Propongo investigar una combinación progresiva de las alternativas A, B y C.
>
> #### Primera fase — Constitución de 0D
>
> El primer colapso constituye una configuración individualizada capaz de conservar una diferencia interna y una relación respecto a su estado precedente.
>
> Esta individualización podría constituir el primer soporte 0D, todavía sin extensión espacial clásica.
>
> #### Segunda fase — Multiplicación relacional
>
> Los colapsos posteriores podrían generar nuevas configuraciones distinguibles y nuevas relaciones de incidencia entre ellas.
>
> Investiga si la multiplicación de estas relaciones puede producir un soporte extensivo.
>
> #### Tercera fase — Emergencia dimensional
>
> La dimensión espacial aparecería cuando la estructura relacional adquiera propiedades colectivas que permitan definir una geometría efectiva.
>
> La secuencia que quiero estudiar es
>
> \[
> \text{Distinción interna}
> \rightarrow
> \text{Individualización}
> \rightarrow
> \text{Incidencia}
> \rightarrow
> \text{Extensión}
> \rightarrow
> \text{Dimensionalidad}.
> \]
>
> Considera esta secuencia una hipótesis de investigación pendiente de demostración.
>
> #### Pruebas necesarias
>
> Estudia conjuntamente:
>
> - Número de estados internos.
> - Número de soportes distinguibles.
> - Matriz de incidencia.
> - Conectividad.
> - Espectro del laplaciano.
> - Dimensión espectral.
> - Dimensión de crecimiento volumétrico.
> - Localidad emergente.
> - Estabilidad frente al tamaño del sistema.
> - Dependencia respecto a las reglas de generación.
>
> Incluye controles que permitan distinguir una dimensión espacial efectiva de un espacio abstracto con numerosos estados internos.
>
> No impongas directamente una estructura tridimensional, ni una conectividad elegida para obtener el resultado esperado.
>
> Quiero determinar si la dimensionalidad puede surgir de las reglas internas del MCMC.
>
> ### 5. E8 — Aceptación condicional de la forma B
>
> Acepto la forma B como hipótesis de trabajo para investigar la emergencia del régimen temporal.
>
> \[
> K_S=
> \frac{\langle\gamma_S\rangle}{\rho^2}
> =
> \cos(2\theta).
> \]
>
> Esta aceptación autoriza su desarrollo matemático y computacional. Su incorporación definitiva al canon queda pendiente de derivación.
>
> Abre un subexpediente específico para investigar los siguientes puntos.
>
> #### E8-A — Origen de la rigidez
>
> Determina si la forma B puede derivarse de:
>
> - La acción del Campo de Adrián.
> - Las simetrías del Plano Dual.
> - La reflexión dual.
> - La estructura del término cinético.
> - El Potencial Basal.
> - El flujo del Camino.
> - La eliminación de grados de libertad auxiliares.
>
> Compara B con otras funciones compatibles con las mismas simetrías para determinar si existe unicidad.
>
> #### E8-B — Régimen degenerado
>
> Estudia específicamente:
>
> \[
> \theta=\frac{\pi}{4},
> \qquad
> K_S=0.
> \]
>
> Determina:
>
> - Regularidad del operador.
> - Existencia y unicidad de soluciones.
> - Condiciones de empalme.
> - Continuidad de los campos.
> - Comportamiento de las perturbaciones.
> - Posible acoplamiento fuerte.
> - Formación de singularidades.
> - Estabilidad del límite.
>
> Comprueba también el dominio \(\rho\rightarrow0\), dado que la expresión normalizada necesita una definición o extensión apropiada en ese límite.
>
> #### E8-C — Régimen hiperbólico
>
> Comprueba si después de la transición aparecen:
>
> - Una única dirección temporal efectiva.
> - Un problema de valores iniciales bien definido.
> - Propagación causal.
> - Estabilidad de las perturbaciones.
> - Ausencia de grados de libertad fantasma.
> - Compatibilidad con la Rotación de Florencia.
> - Correspondencia con la Métrica Dual Relativa.
>
> #### E8-D — Relación entre S₁ y S₁,₀₀₁
>
> Quiero investigar si existe una transición físicamente distinguible entre:
>
> \[
> S=1
> \]
>
> y
>
> \[
> S=1.001.
> \]
>
> Estudia si el primer valor representa el equilibrio dual y el segundo la consolidación o estabilización del régimen temporal.
>
> No impongas esta interpretación. Comprueba si emerge dinámicamente o si ambos valores requieren una revisión de su significado.
>
> ### 6. ECV–MCV — Un mismo proceso en dos sentidos
>
> Mi interpretación ontológica es que la ECV y la MCV proceden de una misma realidad energética bajo diferentes condiciones de distribución, concentración y relación con la masa y el espacio.
>
> La ECV representa la energía contenida en el espacio que participa en su evolución y expansión.
>
> La MCV representa una configuración de esa misma energía que, bajo la influencia de una estructura masiva y determinadas condiciones locales, adquiere una concentración capaz de producir una contribución adicional a la curvatura.
>
> Quiero investigar la condensación y la evaporación como dos direcciones de un mismo proceso físico.
>
> Esto no exige inicialmente que las dos tasas tengan idéntica expresión matemática.
>
> \[
> Q_{\mathrm{neto}}
> =
> Q_{\mathrm{condensación}}
> -
> Q_{\mathrm{evaporación}}.
> \]
>
> Investiga si ambas pueden derivarse de una misma dinámica subyacente.
>
> #### Dependencia de K
>
> Mi hipótesis inicial es que el equilibrio debe depender de las condiciones físicas locales que determinan la capacidad de concentración y liberación de esa energía.
>
> Estudia las siguientes dependencias candidatas:
>
> - Densidad de materia.
> - Densidad local de ECV.
> - Densidad de MCV.
> - Curvatura.
> - Estado dinámico del halo.
> - Gradientes de densidad.
> - Expansión cosmológica.
> - Tasa local de Cronos.
> - Condiciones de contorno del halo.
> - Evolución del Campo de Adrián en el régimen posterior a Florencia.
>
> No introduzcas simultáneamente todas estas variables como parámetros libres.
>
> Investiga cuál es el conjunto mínimo de variables independientes que permite derivar el proceso, respetando las dimensiones, la covariancia aplicable y la conservación.
>
> Estudia también si el cociente
>
> \[
> K=\frac{\rho_{\mathrm{MCV}}^{\mathrm{eq}}}
> {\rho_{\mathrm{ECV}}^{\mathrm{eq}}}
> \]
>
> puede obtenerse mediante una condición de equilibrio, estabilidad, potencial efectivo o balance microscópico.
>
> Distingue claramente entre el cociente de equilibrio y el cociente instantáneo de densidades.
>
> #### Objetivo de la investigación
>
> Determinar si la propia evolución del universo puede generar de forma natural:
>
> 1. Una fase de predominio de condensación.
> 2. Una fase de equilibrio.
> 3. Una fase de predominio de evaporación.
> 4. Una inversión del flujo neto.
> 5. Una inversión de la conversión acumulada.
> 6. Un posible cruce efectivo de \(w=-1\).
>
> Investiga igualmente el orden inverso si la dinámica lo exige.
>
> No ajustes K para obtener deliberadamente el cruce observado.
>
> La futura R9 deberá surgir de la derivación física y conservar su clasificación como investigación posterior al conocimiento de R8.
>
> ### 7. Integración de las PR
>
> Autorizo preparar una rama de integración conjunta de las PR #83–#90, manteniendo `main` intacta durante la comprobación.
>
> Orden preferente:
>
> | Orden | PR | Contenido |
> |---|---|---|
> | 1 | #83 | Tensión primordial |
> | 2 | #85 | Cierre de R8 |
> | 3 | #86 | H-BRIDGE-001 |
> | 4 | #87 | Dimensión operativa |
> | 5 | #88 | Florencia |
> | 6 | #89 | Conversión ECV–MCV |
> | 7 | #90 | Preparación T-CASC-1 |
> | 8 | #84 | Instrumento T-CONV-2 |
>
> Resuelve los conflictos documentales, regenera las vistas y ejecuta la suite completa sobre la combinación final.
>
> Comprueba especialmente que la integración no modifica los archivos científicos ni los hashes de las preinscripciones aprobadas.
>
> La aprobación de T-CONV-2 autoriza su congelación y ejecución desde la revisión verificada, sin necesidad de esperar a la integración general si sus dependencias permanecen intactas.
>
> La fusión definitiva en `main` queda pendiente del informe conjunto.
>
> ### 8. Prioridades de ejecución
>
> Procede en el siguiente orden, avanzando simultáneamente en las investigaciones independientes.
>
> 1. Congelación y ejecución de T-CONV-2.
> 2. Preparación reforzada de T-CASC-1.
> 3. Integración y comprobación conjunta del bloque P0.
> 4. Investigación del origen de la rigidez de Florencia.
> 5. Estudio de la transición degenerada.
> 6. Constitución del soporte 0D y crecimiento relacional.
> 7. Derivación del equilibrio ECV–MCV.
> 8. Actualización del mapa H-BRIDGE-001.
>
> Quiero recibir un informe consolidado con resultados, resultados adversos, pruebas efectivamente ejecutadas, dependencias, limitaciones y decisiones pendientes.
>
> No modifiques los axiomas ni promociones hipótesis auxiliares al canon sin mi aprobación.

---

## Qué se hace con estas decisiones

- **T-CONV-2.**
  - **Hallazgo del revisor.** Se verifica en el código de `cdd5e00` y se corrige en la rama de PR-C
    (`theory/crossing-routes-review`, #84) antes de generar la huella definitiva, como pide el revisor. El detalle está en
    `docs/t_conv_2_revision_2026-12-18.md`.
  - **La aprobación de `f068611b…` no se usa para congelar.** El mismo mensaje pide corregir el borrador antes de generar
    la huella definitiva, y la aprobación exige que el borrador regenerado coincida exactamente con la huella aprobada. El
    borrador corregido tiene otra huella, que se entrega al autor con el borrador. Congelar y correr esperan la aprobación
    del autor citando esa huella nueva. La versión `f068611b…` queda en la historia de la rama (`cdd5e00`).
  - **`docs/aprobacion_autor_t_conv_2.md` no se escribe.** Ese fichero es el que desbloquea la congelación: solo debe
    contener la aprobación del borrador que se congele. La aprobación de `f068611b…` queda literal en esta acta (§3).
  - **La limitación que señala ChatGPT** (dos resoluciones del mismo lado, muy cerca de un borde) entra como sensibilidad
    sin letra, publicada por celda, y no como puerta. Es lo que su revisión recomienda: estudiarla como sensibilidad
    adicional conservando el protocolo.
- **T-CASC-1.** El borrador de la opción C ampliada se prepara en la rama de la PR #90 (`prep/t-casc-1-readiness`), sin
  correr las leyes ciegas y sin tocar los resultados de R6. Su huella nueva se entrega para la aprobación del autor.
- **D-2, E6, E8 y ECV–MCV.** Son líneas de investigación en ramas propias con PR en borrador.
  - **D-2, E6 y ECV–MCV.** Se investigan como interpretaciones propuestas, sin incorporarlas al canon.
  - **E8.** La forma B se usa como hipótesis de trabajo; su inclusión en el canon espera una derivación.
  - **ECV–MCV.** Lo que salga queda clasificado como posterior al conocimiento de R8.
- **Integración.** La rama de integración parte de `main`, que ya contiene la PR #83 (fusionada el 18-dic a las 17:26
  UTC, commit `0000699`). Se le unen #85, #86, #87, #88, #89, #90 y #84, en ese orden. `main` no se toca; la fusión
  definitiva espera el informe conjunto y al autor.
- **Reservado.** Siguen esperando la aprobación del autor:
  - congelar T-CONV-2 y T-CASC-1 con sus huellas nuevas;
  - fusionar;
  - cambiar el canon, los axiomas o los significados;
  - publicar.
