# E8-C: el régimen hiperbólico y la regularización del empalme (22-dic-2026)

**Expediente.** H-BRIDGE-001H (E8). Lo piden el acta de continuación del autor del 19-dic, §3
(`docs/decisiones_autor_2026-12-19_continuacion.md`), y el acta del 18-dic, §5, apartado E8-C
(`docs/decisiones_autor_2026-12-18.md`).
- **Naturaleza.** Comprobación interna (E8), sin datos, con la forma B como hipótesis de trabajo.
- **Alcance.** No cambia el canon, ninguna preinscripción ni ningún estado del registro.
- **Código.** `core/matching_regularization.py` (el empalme) y `core/hyperbolic_regime.py` (el régimen hiperbólico).
- **Tests.** 19, con mutantes, en `tests/test_matching_regularization.py` y `tests/test_hyperbolic_regime.py`.

## 1. Lo que piden las actas (literal)

Acta de continuación, §3:

> Acepto la corrección matemática de la PR #97.
>
> La continuidad de amplitudes queda como hipótesis auxiliar de transmisión de memoria intrínseca, pendiente de
> derivación.
>
> Conserva $\beta=-1$ como caso excepcional independiente.
>
> Continúa E8-C e investiga si una regularización microscópica permite seleccionar una condición de empalme sin
> imponerla arbitrariamente.

Acta del 18-dic, §5, E8-C:

> Comprueba si después de la transición aparecen:
>
> - Una única dirección temporal efectiva.
> - Un problema de valores iniciales bien definido.
> - Propagación causal.
> - Estabilidad de las perturbaciones.
> - Ausencia de grados de libertad fantasma.
> - Compatibilidad con la Rotación de Florencia.
> - Correspondencia con la Métrica Dual Relativa.

## 2. Respuesta corta

**El empalme.**
- **Con el cero simple (β ≠ −1), sí.** Las regularizaciones estudiadas que no añaden modos nuevos ni un aislante crítico
  dan la continuidad, A_− = A_+, sin imponerla. El resultado no depende del detalle.
- **Con condiciones, si hay modos nuevos.** Una rigidez de orden superior deja el salto libre. Lo cierra que los modos
  rápidos no se exciten o que su energía quede acotada.
- **Con β = −1, no hay un resultado único.** Las regularizaciones reales mantienen la pared de #97. Un desplazamiento
  complejo la abre del todo.
- **Lo que no se gana.** La hipótesis auxiliar no desaparece: pasa de la continuidad a la microfísica del cruce, que
  tampoco se deriva del MCMC.

**El régimen hiperbólico,** en el modelo lineal y lejos del cruce:
- **Se cumple** que hay una dirección temporal, valores iniciales bien puestos, un horizonte finito y perturbaciones
  estables si |K| crece.
- **Se cumple bajo una condición que no se deriva** que no hay fantasmas: todos los sectores tienen que ver el mismo K.
- **No aparece** la compatibilidad dinámica con la Rotación de Florencia: pide un cruce que persista, y ningún cruce válido
  de T-CONV-2 lo hace.
- **De la Métrica Dual Relativa** solo coincide el fondo.

## 3. El empalme con el cero simple

**El punto de partida** (#97, `docs/h_bridge_001h_e8b_empalme_revision_2026-12-19.md`).
- **El modo.** Cerca del cruce cumple (K f')' = λ f con K = z. El lado elíptico es z > 0 y el hiperbólico, z < 0.
- **Lo que fija la acción.** Deja en cada lado un solo modo, el regular F, pero no liga sus amplitudes, porque el cruce
  tiene capacidad nula.

**La pregunta, en forma operativa.** Una regularización microscópica cambia el cruce por un problema con una escala
pequeña (h, ε o ℓ). Se pregunta si, al quitarla, fija A_− en función de A_+, si depende del detalle y qué hace falta para
un salto. Ninguna se deriva del MCMC: son modelos auxiliares.

### 3a. Un criterio: la resistencia de la zona microscópica (R0)

Sea K_ε = z fuera de |z| < ε y K_ε ≠ 0 dentro, con f y q = K_ε f' continuos. Sea R_ε = ∫_{|z|<ε} dz/|K_ε| su resistencia.
1. De f' = q/K_ε y q' = λf, dentro de la zona |q| ≤ |q(ε)| + 2λε·M, con M = sup|f|.
2. Entonces |f(−ε) − f(ε)| ≤ R_ε·(|q(ε)| + 2λε·M). Si 4λεR_ε < 1, M ≤ 2(|f(ε)| + R_ε|q(ε)|).
3. El flujo de la solución regular en el borde es q(ε) = O(ε).

**Si ε·R_ε → 0, A_− = A_+ y no aparece término logarítmico.** Es una condición suficiente. Con K_ε = ±ε^m, donde
ε·R_ε = 2ε^{2−m}, es también el umbral. Valores de a_− con λ = 1 (`floor_transfer`):

| m | ε = 10⁻² | ε = 10⁻³ | ε = 10⁻⁴ | Límite |
|---|---|---|---|---|
| 1 (la de #97) | 1.0101 | 1.0010 | 1.0001 | 1 |
| 1.5 | 0.9234 | 0.9708 | 0.9903 | 1 |
| 2 (mutante) | 0.5285 | 0.5113 | 0.5087 | 0.5083; con λ = 2, 1.0443: un salto que depende del modo |
| 2.2 | 1.80 | 4.98 | 13.0 | no converge |

### 3b. Red en S (R1)

Nodos z_j = (j + φ)·h y enlaces en z_{j+1/2}, en forma de flujo:
K_{j+1/2}(f_{j+1} − f_j) − K_{j−1/2}(f_j − f_{j−1}) = h²λ f_j (`lattice_transfer`). δ es la distancia del enlace más
cercano al cruce, en unidades de h. Con λ = 1:

| h | a_− − 1, δ = 0.5 | a_− − 1, δ = −0.05 | a_− − 1, δ = −0.001 | b_− |
|---|---|---|---|---|
| 10⁻² | −8.4·10⁻⁶ | 1.8·10⁻⁵ | 1.3·10⁻³ | 2.4·10⁻⁵ |
| 10⁻³ | −8.4·10⁻⁸ | 1.8·10⁻⁷ | 1.3·10⁻⁵ | 2.4·10⁻⁷ |
| 10⁻⁴ | −8.4·10⁻¹⁰ | 1.8·10⁻⁹ | 1.3·10⁻⁷ | 2.4·10⁻⁹ |

- **Con δ fijo, la continuidad.** El salto y el término logarítmico se anulan como h².
- **El salto que queda** es ≈ C(λ)·h²/|δ|: el flujo residual del enlace, O(h²), por su resistencia, 1/|δ|. C vale 0.0014,
  0.013, 0.13 y 1.8 para λ = 0.5, 1, 2 y 4.
- **Un salto finito exige un ajuste (mutante).** Hay que poner el cruce a una distancia ~h³ de un enlace: con
  δ = 0.13·h², el salto es 0.1 y no baja al refinar.
- **Un enlace en el cruce desacopla los lados (mutante).** Con δ = 0, A_− = 0.3 y A_− = −2 cumplen todas las ecuaciones
  de la red (`decoupled_lattice`). Es la libertad de #97, que en la red solo reaparece ahí.

### 3c. Término de interfaz (R2)

Sobre la regularización con |K| ≥ ε, con f(0+) − f(0−) = (r/ε^p)·(K f')(0) (`interface_family`), r = 0.3 y λ = 1:

| p | ε = 10⁻² | ε = 10⁻³ | ε = 10⁻⁴ | Límite |
|---|---|---|---|---|
| 1 | 1.0105 | 1.0011 | 1.0001 | 1 |
| 2 (mutante) | 1.0605 | 1.0510 | 1.0501 | 1 + rλ²/6 = 1.05: un salto que depende del modo |
| 3 (mutante) | 6.05 | 51.0 | 501 | diverge como rλ²/(6ε): con A_− finito, A_+ → 0 |

El flujo de la solución regular en z = 0 es O(ε²). Un salto finito exige elegir p = 2 y el número r: es imponerlo.

### 3d. Rigidez de orden superior (R3)

**El modelo.** Con ½ℓ²(∂²_S u)² en la acción, el modo cumple ℓ² f'''' − (z f')' + λ f = 0. Ya no hay cruce degenerado, y
la ecuación completa tiene soluciones exactas:

f(z) = (1/2πi) ∫ (dt/t)·exp(zt + λ/t − ℓ²t³/3), según el contorno.

- **F_ℓ, un círculo alrededor de t = 0** (`stiff_regular`). Es entera y no tiene salto: F_ℓ → F como ℓ².
- **f_A, la recta Re t < 0** (`stiff_fast`). Del lado elíptico decae y no tiene parte lenta. Del hiperbólico, su parte
  lenta es −F: f_A + F_ℓ → 0, con la amplitud de las oscilaciones de Airy.

| ℓ | F_ℓ − F en z = −0.7 | f_A en z = 0.5 | máx\|f_A + F_ℓ\| en z ∈ [−0.9, −0.5] |
|---|---|---|---|
| 3·10⁻² | −4.2·10⁻⁵ | −2.9·10⁻⁵ | 0.156 |
| 10⁻² | −4.6·10⁻⁶ | −2.7·10⁻¹² | 0.093 |
| 3·10⁻³ | −4.2·10⁻⁷ | −1.9·10⁻³⁶ | 0.051 |

**La regularización sola no fija el salto.** f = A_+·F_ℓ + J·f_A cumple la ecuación con cualquier J, y A_− = A_+ − J. Lo
que J mide es la excitación de los modos rápidos, de escala s = ℓ^{2/3}.

**Lo cierra la energía.** Del lado hiperbólico, la energía de los modos rápidos por unidad de J² es ≈ (L/s)^{3/2}/(3π):

| s (con L = 1) | Energía por J² | J máximo con energía ≤ 1 | Mutante: solo el lado elíptico |
|---|---|---|---|
| 10⁻¹ | 3.34 | 0.547 | 4.67 |
| 10⁻² | 106 | 0.097 | 4.67 |
| 10⁻³ | 3355 | 0.0173 | 4.67 |

Con energía acotada al quitar ℓ, J → 0 como s^{3/4}: queda la continuidad.

### 3e. Lo que ya estaba en #97 (R4)

El desplazamiento complejo, K = z ± iε, da A_− = A_+ en el límite, con cualquiera de los dos signos.

## 4. El cero cúbico, β = −1 (R5)

**Soluciones exactas.** Las de (z³ f')' = λ f son funciones de Bessel de orden 2, con argumento 2√(λ/|z|):
- del lado elíptico, z^{−1}K₂, la de acción finita, y z^{−1}I₂;
- del hiperbólico, |z|^{−1}J₂ y |z|^{−1}Y₂.

**La transmisión T** es la amplitud WKB del lado hiperbólico sobre la del elíptico. Con λ = 1:

| Regularización | Escala | T | Ley |
|---|---|---|---|
| Red en S | h = 10⁻², 10⁻³, 10⁻⁴ | 3.9·10⁻⁷, 8.1·10⁻¹⁴, 1.3·10⁻²⁷ | ≈ 0.82·√(h/λ)·e^{−2.650·(λ/h)^{1/3}} |
| \|K\| ≥ ε³ | ε = 0.02, 0.01, 0.005 | 9.4·10⁻¹⁰, 1.4·10⁻¹³, 5.4·10⁻¹⁹ | e^{−3√(λ/ε)}, con prefactor entre 1.4 y 1.6 |
| Desplazamiento complejo, K = (z ± iε)³ | ε = 10⁻², 10⁻³, 10⁻⁵ | 0.967, 0.997, 1.0000 | T → 1 |
| **Mutante:** cero simple en la misma red | h = 10⁻², 10⁻³ | 1.0078, 1.0008 | 1 + O(h) |

- **Las regularizaciones reales mantienen la pared.**
- **De dónde sale la ley de la red.** El prefactor está medido. El exponente se deduce con un WKB de la red: cerca del
  cruce, cada paso multiplica f por e^μ:
  - del lado elíptico, 2cosh μ − 2 = λh²/z³. Sumado, el exponente es 2^{−2/3}·B(1/6, 1/3)·(λ/h)^{1/3};
  - del hiperbólico, la red también amplifica, con signo alterno, donde λh²/|z|³ > 4. El exponente es justo la mitad;
  - la diferencia es c = 2^{−2/3}·B(1/3, 1/2) = 2.650.
- **El desplazamiento complejo abre la pared.** El modo pasa entero, como una onda en un solo sentido,
  ±i(π/2)·|z|^{−1}(J₂ ± iY₂). El signo de ε elige el sentido.
- **El precio es la acción.** En el lado hiperbólico diverge como 0.557·(λ/ε)^{1/3}: 10.9 y 24.8 con ε = 10⁻⁴ y 10⁻⁵. Si se
  pide acción acotada al quitar ε, la onda se excluye y vuelve la pared.

**Lectura.** β = −1 es excepcional también aquí: lo que pasa al otro lado lo decide la regularización, y no el cruce.

## 5. El régimen hiperbólico (E8-C del acta del 18-dic)

**El marco.** Acción ½∫[K(∂_S u)² + c²|∇u|²], con K = cos 2θ (B) o un miembro de K_β. Después del cruce, K < 0, y un
modo cumple (|K| f')' + c²k² f = 0.

| Punto del acta | Resultado en el modelo lineal | Bajo qué condición |
|---|---|---|
| Una dirección temporal | La firma es (−, +, +, +), la de C(3,1) tras la Rotación de Florencia de `core/florencia.py`, con un solo generador girado. **Mutante:** dos giros dan dos direcciones temporales | K < 0 |
| Valores iniciales | E = ½(\|K\| f'² + c²k² f²) cumple dE/dS = −½(d\|K\|/dS)·f'², y el problema en S está bien puesto. **Mutante:** una energía conservada no cuadra | \|K\| ≥ k₀ > 0, lejos del cruce |
| Propagación causal | El horizonte desde el cruce es finito, 2c√(ΔS/κ): 0.0632·c/√κ con ΔS = 10⁻³. **Mutante:** con el cero cúbico diverge | cero simple |
| Estabilidad | Si \|K\| crece, E no crece: con θ = π/4 + S y k = 2, baja de 2.0 a 1.108. **Mutante:** si \|K\| decrece, sube a 13.3, por debajo de la cota E₀·máx\|K\|/mín\|K\| = 20 | \|K\| creciente |
| Fantasmas | Dos sectores acoplados por g·u·v son estables si la energía de los dos cambia de signo a la vez. **Mutante:** si uno no cambia, crecen a tasa ≈ g/2 en resonancia | todos los sectores ven el mismo K |
| Rotación de Florencia | La firma es la misma. En la dinámica, 8 configuraciones válidas de b y 8 de c cruzan en T-CONV-2, y ninguna válida termina del lado de Ep. **Mutante:** contando las no válidas aparecen 22 de c, que divergen | un cruce que persista |
| Métrica Dual Relativa | En θ = π/2, g_SS = 1/K = −1 con B y con K_β: es la g_tt = −1 de `quantum/mdual_metric.py` con tensión nula. **Mutante:** en θ = 3π/8 vale −√2, y en el cruce diverge | solo el fondo |

**Matices.**
- **La velocidad.** En la variable S es c/√|K|: mayor que c mientras |K| < 1, divergente en el cruce e igual a c solo en
  K = −1. Causal quiere decir aquí respecto al cono de la métrica efectiva.
- **El signo de la energía.** Después del cruce, la energía de S es −½∫[|K| u_S² + c²|∇u|²]. En un sector aislado, ese signo
  global no tiene efecto. Lo tiene frente a otro sector con el signo contrario.
- **La persistencia.** La Rotación de Florencia es un suceso único. Si la trayectoria vuelve a Mp, como en todos los cruces
  válidos de T-CONV-2, la firma vuelve a ser euclídea y el régimen hiperbólico es transitorio.
- **La correspondencia con la MDR es solo del fondo.** Una relación 1/|K| = 1 + ζΦ_ten/M_Pl entre la rigidez y la fase
  tensorial no está en el repositorio, y no se supone.

**Las regresiones del acta de continuación (§9).**
- **REG-MDR-001** se aplica en la última fila: con tensión nula se recupera el fondo, no una métrica nula.
- **REG-S001-002** se respeta. La variable es S cerca del cruce, no se convierte a t ni a a (no se usa `s_to_a`), y la
  unidad de S después de Florencia sigue siendo un hueco declarado.

## 6. Separación pedida por el acta de continuación (§9)

| Tipo | Qué hay aquí |
|---|---|
| Resultados derivados | El criterio de la resistencia, las soluciones exactas de R3 y R5, los exponentes de T, la identidad de energía, la firma y los horizontes. Todos, dentro del modelo lineal |
| Hipótesis auxiliares | La rigidez B; cada regularización; la energía acotada de los modos rápidos; que todos los sectores vean el mismo K |
| Experimentos sintéticos | Todas las cifras de §3, §4 y §5 |
| Pruebas ciegas | Ninguna. La fila de Florencia lee las salidas sin letra de T-CONV-2 y no le asigna letra |
| Evidencia observacional | Ninguna |

## 7. Lo que no se hace y limitaciones

- **No se elige la regularización.** Es una decisión sobre la física del cruce, y corresponde al autor.
- **Solo se estudian estas familias.** El criterio de la resistencia cubre las regularizaciones locales sin modos nuevos.
  No es una clasificación completa.
- **Solo hay modos lineales sueltos.** El empalme no lineal dentro de la franja de acoplamiento fuerte (#97, §6) sigue sin
  estudiarse.
- **R2 y R3 no se han estudiado con β = −1.**
- **La E8-D sigue sin medida.** El reloj de T-CONV-2 se detiene en S = 0.999 (#102, §5b).

## 8. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | B y la continuidad, hipótesis de trabajo; la microfísica del cruce y la universalidad de K, sin decidir |
| Matemática | El criterio y las soluciones exactas, demostrados; los exponentes de T, deducidos con WKB y comprobados |
| Física | Pendiente: qué microfísica rige el cruce, si todos los sectores ven el mismo K y qué hace persistir el cruce |
| Computación | 19 tests con mutantes |
| Empiria | No aplica |

## 9. Decisiones pendientes del autor

- **La hipótesis del empalme.** ¿Se mantiene la continuidad de las amplitudes, o se cambia por una hipótesis sobre la
  microfísica del cruce de la que la continuidad se sigue? La más débil que se ha encontrado es que la zona microscópica no
  añada modos y su resistencia crezca menos que 1/ε.
- **La universalidad.** ¿Ven todos los sectores el mismo K? Si alguno no cambia de signo, es un fantasma relativo.
- **La persistencia.** ¿Qué haría persistir el cruce? Sin eso, el régimen hiperbólico es transitorio.
- **β = −1.** Si se conserva como candidato, su transmisión exige decidir la regularización.
