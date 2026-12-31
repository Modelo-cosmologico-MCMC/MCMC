# ECV–MCV: margen de estabilidad, relajación y regímenes (acta del autor del 19-dic, §11)

**Expediente.** Línea ECV–MCV; continúa el equilibrio de #94 (`cosmology/ecv_mcv_equilibrium.py`, T12–T16).
- **Naturaleza.** Investigación posterior al conocimiento de R8, sin datos.
- **Lo que no hace.** No elige K para obtener ningún cruce y no ejecuta la R9: el acta lo pide, «No ejecutes todavía
  R9».
- **Código.** `cosmology/ecv_mcv_regimes.py`; tests en `tests/test_ecv_mcv_regimes.py`, con mutantes.
- **Corregido el 19-dic por la tarde** (acta de continuación del autor, §7). Los puntos 4 y 5 del §2 leían el margen de
  equilibrio a lo largo de una trayectoria que está lejos del equilibrio; la corrección está en el §2b
  (`cosmology/ecv_mcv_branches.py`, `tests/test_ecv_mcv_branches.py`).

## 1. Lo que pide el acta (literal)

> Mantengo como hipótesis de trabajo un mismo proceso físico con dos sentidos de transferencia y un potencial común.

> Comprueba el margen de estabilidad obtenido en la revisión de ChatGPT: $$\mathcal M=1-p+\frac{pf_b}{1+K}.$$ Para $p>1$,
> estudia: $$f_b> \frac{(p-1)(1+K)}p.$$ Investiga además: $$\frac{\Gamma_{\mathrm{rel}}}{H} = \frac{\Gamma_e}{H}(1+K)\mathcal M.$$
> No introduzcas una época preferida externa.
>
> Busca una transición determinada por el estado físico, la densidad, la concentración, la curvatura y la capacidad de
> transformación del espacio.
>
> Estudia los regímenes lento, intermedio y rápido sin fijar previamente cuál debe ser el correcto.

## 2. Resultados

**1. El margen de la revisión es T13 para leyes de potencia.** Con K = κ·x^p y x = x_b + r, las elasticidades son
ε_b = p·f_b y ε_r = p·(1 − f_b), con f_b = x_b/x. Entonces el margen de T13, 1 − ε_r − ε_b·K/(1 + K), es exactamente
1 − p + p·f_b/(1 + K).
- **Comprobación.** Con elasticidades numéricas, en 20 estados al azar y p = 0.5, 1.5 y 2, la diferencia es < 10⁻⁷.
- **Mutante.** Sin el término de f_b no coincide.

**2. La cota.** Con p > 1, M > 0 si y solo si f_b > (p − 1)(1 + K)/p. Con p ≤ 1, M > 0 para toda f_b.
- **Mutante.** La cota invertida no da la equivalencia.

**3. El ritmo de relajación.** Γ_rel/H = (Γ_e/H)·(1 + K)·M, con Γ_e/H = γ/E. Es la tasa lineal de T13. En una línea de
intercambio, la derivada del intercambio de #94 vale −(1 + K)·M en cada equilibrio:
- uno es estable: M > 0 y la derivada vale −0.162;
- el otro es inestable: M < 0 y la derivada vale +0.181.

**Mutante.** Sin el factor (1 + K) no coincide.

**4. Un cambio de signo del margen a lo largo de la trayectoria, que no es una transición** (corregido en el §2b). Con
K = 0.01·x^1.2, el margen evaluado en la trayectoria cambia de signo donde f_b = (p − 1)(1 + K)/p:
- en z ≈ 2.43 con Γ_e = H₀;
- en z ≈ 5.01 con Γ_e = 10·H₀.

~~Antes de ese punto el equilibrio es inestable; después, estable.~~ Esa lectura no queda demostrada. En esos puntos la
trayectoria está lejos del equilibrio, y el margen es el de T13 en r = K (§2b). **Mutante:** con p = 0.5 no hay cambio
de signo.

**5. Los tres regímenes, sin elegir ninguno.** Los umbrales están declarados: lento si Γ_rel/H < ⅓, intermedio hasta 3,
rápido por encima. La tabla usa la tasa de T13 fuera del equilibrio; con la tasa instantánea cambia (§2b). Con
K = x^0.5, que siempre es estable en el equilibrio:

| Γ_e/H₀ | Regímenes a lo largo de la historia (de z = 6 a z = 0) |
|---|---|
| 0.1 | lento |
| 1 | intermedio |
| 10 | rápido → intermedio (z ≈ 5.6) → rápido (z ≈ 0.15) |
| 100 | rápido |

Los cambios de régimen también los fija el estado, a través de E(z), K y M.

## 2b. Corrección del 19-dic por la tarde: equilibrio frente a trayectoria

**Lo que pide el acta de continuación (§7).** «La fórmula del margen de estabilidad se mantiene en equilibrio […] Estos
estados se encuentran alejados de $r=K$. Calcula las ramas instantáneas de equilibrio, su estabilidad, el jacobiano
dinámico y la distancia de las trayectorias respecto de dichas ramas. Rectifica cualquier afirmación de transición física
que no quede demostrada.»

**Lo que se mantiene.** Los puntos 1–3 son identidades en un equilibrio (r = K): el margen, la cota y el ritmo.

**Lo que se rectifica.** Los ceros del margen a lo largo de la trayectoria no son transiciones de estabilidad
(`cosmology/ecv_mcv_branches.py`).

| Γ_e/H₀ | z del cero | K | r | r/K | (1/Γ_e)·∂Q/∂ρ_M | Rama estable r* | Su margen |
|---|---|---|---|---|---|---|---|
| 1 | 2.4334 | 0.0332 | 2.252 | 67.8 | −0.9787 | 0.00099 | 0.991 |
| 10 | 5.0108 | 0.0720 | 4.256 | 59.1 | −0.9689 | 0.00126 | 0.990 |

- **Las cifras de la revisión se reproducen.** r/K ≈ 67.8 y 59.1, y la derivada instantánea vale −0.9787 y −0.9689.
- **La derivada instantánea** es (1/Γ_e)·∂Q/∂ρ_M = −1 − K + p·K·(1 + 1/x), con ρ_b y ρ_M + ρ_E fijos. En un equilibrio
  es −(1 + K)·M, la tasa de T13; fuera de él, no.
- **Las ramas.** Con p > 1 hay dos ramas instantáneas, r* = K(x_b, r*), sobre la línea de intercambio: la baja es estable
  y la alta, inestable (r* ≈ 10⁹–10¹⁰, sin papel físico aquí). En z ∈ [0, 6], las dos historias tienen en cada instante
  una rama estable, y la estabilidad de las ramas no cambia.
- **La distancia.** La trayectoria nunca se acerca a la rama estable: r/r* ≥ e^6.7 ≈ 790 con Γ_e = H₀, y ≥ e^4.2 ≈ 69
  con 10·H₀. En el régimen rápido sí se acerca: con Γ_e = 100·H₀, más de la mitad de los estados quedan a
  |ln(r/r*)| ≤ 0.1, así que el diagnóstico distingue los dos casos.
- **El jacobiano acoplado** tiene rango uno, porque el intercambio solo mueve el estado a lo largo de la línea
  ρ_M + ρ_E = constante. Su autovalor no nulo es la relajación a lo largo de ella:
  - −0.248 por unidad de ln(1 + z) con Γ_e = H₀, y −1.156 con 10·H₀;
  - es igual a (Γ_e/H)·(1/Γ_e)·∂Q/∂ρ_M y no es rápido frente a la expansión.
- **Por qué no vale la lectura cuasiestática.** La aproximación cuasiestática necesita relajación rápida y una
  trayectoria cerca de la rama, y ninguna de las dos cosas se cumple.

**Los regímenes con la tasa instantánea**, (Γ_e/H)·(−(1/Γ_e)·∂Q/∂ρ_M), con los mismos umbrales y sin elegir ninguno:

| K | Γ_e/H₀ | Con la tasa de T13 (§2, punto 5) | Con la tasa instantánea |
|---|---|---|---|
| 0.01·x^1.2 | 1 | inestable hasta z = 2.43, después lento | lento hasta z ≈ 1.5, después intermedio |
| 0.01·x^1.2 | 10 | inestable hasta z = 5.01, lento y después intermedio | lento al principio, después intermedio |
| x^0.5 | 0.1 | lento | lento |
| x^0.5 | 1 | intermedio | intermedio, lento desde z ≈ 0.94 y, desde z ≈ 0.12, tasa de signo contrario |
| x^0.5 | 10 | rápido → intermedio → rápido | rápido y, desde z ≈ 5.5, intermedio |
| x^0.5 | 100 | rápido | rápido |

- **La tasa de signo contrario.** Con K = x^0.5 y Γ_e = H₀, la derivada instantánea pasa a positiva en z < 0.12, aunque
  el equilibrio (T13) sea estable para p < 1. A lo largo de la línea de intercambio, las perturbaciones crecen en ese
  tramo. No es una transición del equilibrio.
- **Los tres regímenes siguen abiertos.**
- **La R9 no se ejecuta.**

## 3. El reservorio sellado (acta, §11)

**Lo que pide el acta.** La energía sellada al constituirse el espacio es candidata a antecedente de la energía del vacío
posterior. Pide investigar si la ECV y la MCV pueden derivarse como dos configuraciones de ese reservorio una vez
establecida la geometría.

**Lo que ya hay** (#94):
- en el modelo de potencial, el intercambio conserva ρ_M + ρ_E, que hace de reservorio;
- el equilibrio r = K es el reparto entre sus dos configuraciones;
- K sale de la interacción F_int, que el MCMC no define.

**Lo que falta, y no se hace aquí.**
- **El valor inicial del reservorio.** Tendría que venir de la energía sellada del régimen pregeométrico (H-GEN-001D y J).
- **La interacción que fija el reparto.**
- **Los tres canales.** Como pide el acta, no se identifican los tres canales primordiales (constitutivo, sellado y
  dinámico) con las componentes cosmológicas posteriores.

## 4. Lo que no se hace

- **Sin datos.** No se compara con ningún dato ni se diseña la R9.
- **Sin elegir K.** Las leyes de potencia ilustran la comprobación.
- **Sin perturbaciones.** No se estudian.

## 5. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | Un solo proceso con dos sentidos y un potencial común, hipótesis de trabajo del autor; el reservorio sellado, candidato |
| Matemática | La fórmula del margen, la cota y el ritmo, demostrados (identidad) y comprobados |
| Física | Sin transición de estabilidad demostrada: los ceros del margen de la trayectoria están lejos del equilibrio (§2b); K sigue sin derivar |
| Computación | 7 tests con mutantes, más 6 de la corrección (`tests/test_ecv_mcv_branches.py`) |
| Empiria | No aplica: sin datos y posterior a R8 |

## 6. Decisiones pendientes del autor

- **La transición.** Los ceros del margen de la trayectoria no la dan (§2b). Una transición de estabilidad del equilibrio
  necesitaría que las ramas se crucen o desaparezcan (un punto de silla-nodo) en el recorrido. Con K = κ·x^p y estas
  historias, no ocurre.
- **El régimen.** ¿Γ_e/H lento, intermedio o rápido? Las tres opciones siguen abiertas.
- **El reservorio.** ¿De qué cantidad del régimen pregeométrico sale el reservorio ρ_M + ρ_E?
