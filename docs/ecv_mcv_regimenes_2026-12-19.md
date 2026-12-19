# ECV–MCV: margen de estabilidad, relajación y regímenes (acta del autor del 19-dic, §11)

**Expediente.** Línea ECV–MCV; continúa el equilibrio de #94 (`cosmology/ecv_mcv_equilibrium.py`, T12–T16).
- **Naturaleza.** Investigación posterior al conocimiento de R8, sin datos.
- **Lo que no hace.** No elige K para obtener ningún cruce y no ejecuta la R9: el acta lo pide, «No ejecutes todavía
  R9».
- **Código.** `cosmology/ecv_mcv_regimes.py`; tests en `tests/test_ecv_mcv_regimes.py`, con mutantes.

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

**4. Una transición que fija el estado, no una época.** Con K = 0.01·x^1.2, el margen cambia de signo donde
f_b = (p − 1)(1 + K)/p:
- en z ≈ 2.43 con Γ_e = H₀;
- en z ≈ 5.01 con Γ_e = 10·H₀.

Antes de ese punto el equilibrio es inestable; después, estable. La condición es sobre el estado (f_b y K): la época en
que se cumple depende de la dinámica. **Mutante:** con p = 0.5 no hay cambio de signo.

**5. Los tres regímenes, sin elegir ninguno.** Los umbrales están declarados: lento si Γ_rel/H < ⅓, intermedio hasta 3,
rápido por encima. Con K = x^0.5, que siempre es estable:

| Γ_e/H₀ | Regímenes a lo largo de la historia (de z = 6 a z = 0) |
|---|---|
| 0.1 | lento |
| 1 | intermedio |
| 10 | rápido → intermedio (z ≈ 5.6) → rápido (z ≈ 0.15) |
| 100 | rápido |

Los cambios de régimen también los fija el estado, a través de E(z), K y M.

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
| Física | La transición de estabilidad que fija el estado, posible con p > 1; K sigue sin derivar |
| Computación | 7 tests con mutantes |
| Empiria | No aplica: sin datos y posterior a R8 |

## 6. Decisiones pendientes del autor

- **La transición de estabilidad.** ¿Es la que fija el estado (f_b cruza la cota, con p > 1) la transición que busca el
  acta? Exige que K dependa de la materia total con 1 < p.
- **El régimen.** ¿Γ_e/H lento, intermedio o rápido? Las tres opciones siguen abiertas.
- **El reservorio.** ¿De qué cantidad del régimen pregeométrico sale el reservorio ρ_M + ρ_E?
