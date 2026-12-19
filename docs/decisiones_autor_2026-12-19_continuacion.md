# Acta de continuación del autor — 19 de diciembre de 2026 (tarde)

**Custodia.** El 19-dic-2026 por la tarde (UTC), el autor pegó en la sesión de Claude Code
(session_01Jg5rS8XrMpSDNczs7rKG3i) un texto sin palabras propias añadidas. Es el «Informe del Consejo Científico MCMC —
Expediente H-GLOBAL-001 — Revisión del 19 de diciembre de 2026», una revisión de ChatGPT dirigida al autor, con catorce
apartados. El 13, «Respuesta que recomiendo enviar a Claude Code», contiene el «Acta de continuación del autor —
Revisión científica del 19 de diciembre de 2026», precedida de «Puedes trasladarle directamente el siguiente texto».
Cuando llegó, #96, #97, #98, #99 y #100 ya estaban fusionadas en main por la cuenta Modelo-cosmologico-MCMC (15:32,
15:43, 16:05, 16:20 y 16:28 UTC del 19-dic), y #101, #102 y #103 seguían abiertas.

Los pasajes que enuncian decisiones o autorizaciones se copian aquí literalmente. En las fórmulas, los delimitadores
`\[ … \]` y `\( … \)` del original se escriben `$$ … $$` y `$ … $` para que GitHub las muestre; el contenido no cambia.

- **Autoría.**
  - El acta la redactó ChatGPT («Puedes trasladarle directamente el siguiente texto») y el autor la entregó. Se sigue
    como decisión del autor donde el texto la enuncia como tal, como con el acta de la mañana
    (`docs/decisiones_autor_2026-12-19.md`).
  - Los apartados 1–12 y 14 son la revisión de ChatGPT, no formulaciones del autor (instrucción del 3-dic). Sus
    comprobaciones numéricas se registran en el §1 de esta acta como afirmaciones de la revisión, que el repositorio
    comprueba antes de usarlas.
  - Las ecuaciones de la revisión (contabilidad J_col, puente del reservorio, velocidad relativa ampliada) son propuestas
    de formalización de ChatGPT. Se investigan como hipótesis auxiliares y no entran en el canon.
- **Lo que no se copia.** La exposición, el diagrama, la tabla de estado y la valoración personal de ChatGPT (apartados
  2, 6, 10, 11 y 14) son de ChatGPT, no del autor.
- **Quién escribe esta acta.** La sesión de Claude Code que la recibe. La revisión cruzada entre esta sesión y las de la
  revisión no es independiente de modelo (manual v0.7, §10).

---

## 1. Lo que la revisión afirma haber comprobado (literal)

Son afirmaciones de ChatGPT. Cada PR que las usa dice si el repositorio las reproduce.

> He vuelto a clasificar las 228 configuraciones almacenadas aplicando las condiciones numéricas registradas.

> El máximo de $S$ que he identificado en los resultados revisados es aproximadamente:
>
> $$S_{\max}\simeq 0,999019.$$

> He investigado qué sucede si se interrumpe la fuente central en distintos momentos.
>
> | Apagado de la fuente $\tau_{\mathrm{off}}$ | Tensión máxima | Apertura $\tau$ | Resultado |
> |---:|---:|---:|---|
> | 4,5 | 0,7146 | — | No abre |
> | 5,5 | 1,5532 | 14,18 | Abre |
> | 6,0 | 2,0256 | 10,30 | Abre |
> | 7,0 | 3,0058 | 8,45 | Abre |
> | 9,0 | 5,0003 | 8,13 | Abre |

> He vuelto a integrar los casos utilizando directamente el estado interpolado en el evento de parada. He repetido el
> cálculo con DOP853 y RK45, obteniendo resultados coincidentes.
>
> | Caso | Energía publicada | Energía en el evento | Diferencia aproximada |
> |---|---:|---:|---:|
> | Contrarrotación con gravedad | 1,14496 | 1,23649 | +8,0 % |
> | Con transferencia central | 1,78894 | 2,38743 | **+33,5 %** |
> | Con crecimiento y sellado | 1,95295 | 1,96050 | +0,4 % |

> Derivando la energía mecánica del modelo se obtiene:
>
> $$\frac{d}{d\tau}\left(E_{\mathrm{mec}}+E_{\mathrm{tr}}\right)=W-\alpha f_{\mathrm{cre}}P\dot V.$$
>
> En la ejecución del caso 6, la integral de ese término alcanza aproximadamente: $107,11$ en las unidades adimensionales
> utilizadas.

> | $\Gamma_e/H_0$ | $z$ | $K$ | $r$ | $r/K$ |
> |---:|---:|---:|---:|---:|
> | 1 | 2,4323 | 0,03318 | 2,24890 | 67,8 |
> | 10 | 5,0113 | 0,07206 | 4,25874 | 59,1 |

> $$\frac{1}{\Gamma_e}\frac{\partial Q}{\partial\rho_M}=-1-K+pK\left(1+\frac1x\right).$$
>
> | Punto | Derivada instantánea normalizada |
> |---|---:|
> | $z\simeq2,43$ | −0,97871 |
> | $z\simeq5,01$ | −0,96891 |

> He ejecutado el ejemplo de solución débil con amplitudes diferentes a ambos lados del cruce. $A_-=1,\ A_+=2.$ El
> residuo numérico obtenido es: $R=-4,12\times10^{-16}.$

---

## 2. El acta (literal)

> ## Acta de continuación del autor — Revisión científica del 19 de diciembre de 2026
>
> He revisado los resultados con ChatGPT mediante una revisión matemática y computacional adicional. Conservamos todos los
> resultados originales y abrimos las siguientes líneas de corrección e investigación.
>
> ### 1. T-CONV-2
>
> Mantén la clasificación oficial INDETERMINADO.
>
> No actives D-3 y conserva D-4 pendiente.
>
> Abre una segunda ronda T-CONV-2-R2, expresamente posterior y no ciega, para investigar las 73 configuraciones sin
> resolver.
>
> Separa los problemas de convergencia numérica del problema de cobertura del reloj. Comprueba que las trayectorias
> dinámicas puedan investigar realmente la región de $S=1$ y $S=1,001$.
>
> Estudia integradores adaptativos y rígidos, convergencia, detección de eventos y persistencia de los cruces. Conserva
> íntegramente el protocolo y los resultados congelados anteriores.
>
> ### 2. T-CASC-1
>
> Apruebo ejecutar exactamente las leyes ciegas correspondientes a la preinscripción congelada:
>
> `3b3c7460089014bef5b97249c3d8b1346df72f8fe8dd2e0e867c2e83f3df0157`
>
> No incorpores los descubrimientos posteriores de saturación, giro o H-GEN-001 a la prueba.
>
> Publica todos los resultados, incluidos los desfavorables, siguiendo exclusivamente las reglas congeladas.
>
> ### 3. E8
>
> Acepto la corrección matemática de la PR #97.
>
> La continuidad de amplitudes queda como hipótesis auxiliar de transmisión de memoria intrínseca, pendiente de
> derivación.
>
> Conserva $\beta=-1$ como caso excepcional independiente.
>
> Continúa E8-C e investiga si una regularización microscópica permite seleccionar una condición de empalme sin
> imponerla arbitrariamente.
>
> ### 4. H-GEN-001 y D-2
>
> Mantén PP y AP como configuraciones diferenciadas de la masa primordial dentro de la unidad generadora. Estudia su
> representación microfísica sin presuponer una distancia espacial anterior a la constitución de la geometría.
>
> La masa permanece concentrada mientras continúa su transformación energética.
>
> Mantén la opción C, con constitución de espacio, energía sellada y energía propagante, evitando cualquier doble
> contabilización energética.
>
> ### 5. Saturación dimensional
>
> Amplía la PR #99 mediante una investigación independiente.
>
> La revisión adicional ha encontrado que con `tau_off=5.5`, `6` y `7` la apertura puede ocurrir después del apagado de la
> fuente, aproximadamente en `14.18`, `10.30` y `8.45`, respectivamente.
>
> Comprueba estos contraejemplos y distingue fuente activa, presupuesto acumulado, tensión residual y memoria.
>
> Investiga el problema de que $dS/d\tau=0$ mientras la libertad siguiente sigue evolucionando. Corrige las divisiones
> inválidas y documenta sus implicaciones ontológicas.
>
> No cambies la definición de S sin consultarme.
>
> Estudia también si pueden emerger los límites de extensión y propagación sin imponer previamente sus valores máximos.
>
> ### 6. Giro y rotación
>
> Antes de fusionar #101, corrige el cálculo del estado final usando `sol.y_events` y `sol.t_events`.
>
> La revisión independiente obtiene aproximadamente:
>
> - Caso 4, energía transformada 1,23649.
> - Caso 5, energía transformada 2,38743.
> - Caso 6, energía transformada 1,96050.
>
> Comprueba independencia respecto del número de muestras, convergencia y sensibilidad a $R_{\min}$.
>
> Revisa el balance energético con crecimiento. Para las ecuaciones actuales aparece el término adicional:
>
> $$-\alpha f_{\mathrm{cre}}P\dot V.$$
>
> Incorpora explícitamente su trabajo energético y comprueba la conservación total.
>
> Añade un control del caso mixto con la misma energía rotacional inicial que los casos principales.
>
> Investiga una configuración de giro colectivo acompañada de movimiento relativo interno, compresión, dispersión y
> colisiones radiales.
>
> Incluye colisiones dentro de PP, dentro de AP y entre ambas poblaciones. No presupongas que la corrotación elimina todas
> las colisiones físicas.
>
> ### 7. ECV–MCV
>
> Abre una PR correctiva sobre #100.
>
> La fórmula del margen de estabilidad se mantiene en equilibrio. La revisión ha encontrado que en los cambios de signo
> publicados los estados satisfacen aproximadamente:
>
> - $z=2,4323$, $K=0,03318$, $r=2,24890$.
> - $z=5,0113$, $K=0,07206$, $r=4,25874$.
>
> Estos estados se encuentran alejados de $r=K$.
>
> Calcula las ramas instantáneas de equilibrio, su estabilidad, el jacobiano dinámico y la distancia de las trayectorias
> respecto de dichas ramas.
>
> Rectifica cualquier afirmación de transición física que no quede demostrada.
>
> Mantén abiertos los regímenes lento, intermedio y rápido.
>
> No ejecutes R9.
>
> ### 8. Reservorio y sellos
>
> Investiga si la energía sellada durante la constitución dimensional puede proporcionar las condiciones iniciales del
> reservorio cosmológico posterior.
>
> No identifiques automáticamente los destinos energéticos primordiales con las componentes cosmológicas actuales.
>
> Desarrolla un mecanismo de irreversibilidad que permita distinguir una apertura transitoria, una apertura estable y una
> dimensión sellada. Incluye pruebas de inversión, perturbación, retirada de la fuente y conservación energética.
>
> ### 9. Integración y control científico
>
> Actualiza H-BRIDGE-001 y H-GEN-001 después de las correcciones.
>
> Aplica las regresiones REG-MDR-001 y REG-S001-002 cuando correspondan.
>
> Separa en cada informe los resultados derivados, las hipótesis auxiliares, los experimentos sintéticos, las pruebas
> ciegas y las evidencias observacionales.
>
> Abre las nuevas PR en borrador. No modifiques el canon, las preinscripciones congeladas ni los estados científicos sin
> justificación y aprobación correspondiente.

---

## 3. Cómo se ejecuta

| § | Qué | Dónde |
|---|---|---|
| 1 | T-CONV-2 sigue INDETERMINADO; la cobertura del reloj se documenta en #102; T-CONV-2-R2, ronda nueva y no ciega | #102 y una PR nueva |
| 2 | Las leyes ciegas de T-CASC-1, con la preinscripción congelada y sin tocarla | PR nueva desde main |
| 3 | E8-C y la regularización del empalme | PR nueva |
| 4 | D-2 y la opción C, como interpretación de trabajo en H-GEN-001 | Mapas de H-GEN-001 |
| 5 | Saturación: los contraejemplos, dS/dτ = 0 y los límites emergentes | PR nueva sobre #99 |
| 6 | Giro: estado en el evento, balance con crecimiento y caso mixto normalizado, antes de fusionar #101 | #101 |
| 6 | Giro colectivo con movimiento relativo interno y colisiones dentro de cada población | PR nueva |
| 7 | ECV–MCV: ramas de equilibrio, jacobiano y distancia a las ramas; sin R9 | PR correctiva sobre #100 |
| 8 | Reservorio y sellos: irreversibilidad | PR nueva |
| 9 | H-BRIDGE-001 y H-GEN-001, al final | #103 |

**Las regresiones REG-MDR-001 y REG-S001-002** (`validation/controls.py`) se aplican antes de cualquier cambio del canon.
Ninguna de estas PR lo cambia.
