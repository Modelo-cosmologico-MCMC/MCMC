# E8-A y E8-B · H-BRIDGE-001H — Origen de la rigidez B y régimen degenerado (18-dic-2026)

**Expediente.** Subexpediente H-BRIDGE-001H, puntos E8-A («Origen de la rigidez») y E8-B («Régimen degenerado»). Los
pide el acta del autor del 18-dic, §5 (`docs/decisiones_autor_2026-12-18.md`). En las prioridades del §8 son los puntos 4
y 5.
- **Base.** Rama de integración `integration/p0-2026-12-18`. Usa la E8 del 17-dic (#88, `core/signature_symbol.py`).
- **Naturaleza.** Investigación candidata. No congela nada, no cambia ningún estado ni el canon.

**La forma B** (K_S = ⟨γ_S⟩/ρ² = cos 2θ) se usa como **hipótesis de trabajo**, como la acepta el autor: «Esta aceptación
autoriza su desarrollo matemático y computacional. Su incorporación definitiva al canon queda pendiente de derivación.»

## 1. Lo que pide el acta (literal)

> Determina si la forma B puede derivarse de: La acción del Campo de Adrián. Las simetrías del Plano Dual. La reflexión
> dual. La estructura del término cinético. El Potencial Basal. El flujo del Camino. La eliminación de grados de libertad
> auxiliares. Compara B con otras funciones compatibles con las mismas simetrías para determinar si existe unicidad.

> Estudia específicamente θ = π/4, K_S = 0. Determina: Regularidad del operador. Existencia y unicidad de soluciones.
> Condiciones de empalme. Continuidad de los campos. Comportamiento de las perturbaciones. Posible acoplamiento fuerte.
> Formación de singularidades. Estabilidad del límite. Comprueba también el dominio ρ → 0, dado que la expresión
> normalizada necesita una definición o extensión apropiada en ese límite.

## 2. E8-A: de dónde puede salir B (`core/florencia_rigidity.py`)

**La clasificación por simetrías.** Se consideran las rigideces K = Q(Φ)/ρ^g, con Q un polinomio homogéneo de grado g en
(φ_M, φ_E). Se les exigen tres simetrías:
- Z2 × Z2: φ_M → −φ_M y φ_E → −φ_E;
- la imparidad bajo la reflexión dual R(φ_M, φ_E) = (φ_E, φ_M) (Def. 2.2).

Las restricciones son lineales en los coeficientes de Q, y su núcleo da el espacio admisible:

| Grado de Q | Dimensión del espacio admisible | Funciones de θ nuevas |
|---|---|---|
| 1 | 0 | — |
| 2 | 1 | cos 2θ (B) |
| 4 | 1 | ninguna (φ_M⁴ − φ_E⁴ = ρ²⟨γ_S⟩) |
| 6 | 2 | cos 2θ·sin² 2θ |
| 8 | 2 | ninguna |
| 10 | 3 | una más (armónico cos 10θ) |

En la circunferencia, las funciones admisibles son las combinaciones de cos(2nθ) con n impar.

**Resultado: la unicidad de B vale solo hasta grado 4.**
- Con grado 2 o 4, B es la única rigidez admisible, salvo la normalización.
- Con grado 6 aparece la familia K_β = cos 2θ·(1 + β sin² 2θ).
  - Cambia de tipo una sola vez en el cuadrante físico si β ≥ −1, y tres veces si β < −1.
  - Su pendiente en el cruce es −2(1 + β): B tiene −2, y β = −1 da un cero triple.
  - Así, la pendiente en el cruce es lo que distingue a B de las demás.

**Qué hace cada simetría.**
- **La imparidad bajo R es la que fija el cruce en π/4.** Sin ella, el grado 2 admite la constante, que no cruza.
- **Z2 × Z2 empieza a importar en grado 4.** Sin ellas entra cos 2θ·sin 2θ. En grado 2, la imparidad sola ya da B.
- **En grado 1, la única forma impar es la de la inclinación,** cos θ − sin θ, y Z2 × Z2 la excluye.

**Cada fuente del acta, frente a lo que el repositorio define hoy:**

| Fuente | Qué aporta | ¿Deriva B? |
|---|---|---|
| Simetrías del Plano Dual | Restringen K a cos(2nθ) con n impar. Con grado ≤ 4, B es única. | Solo con la hipótesis de grado ≤ 4 (forma cuadrática normalizada) |
| Reflexión dual | Si K es impar, K(π/4) = 0: fija el lugar del cruce | No: no fija la forma |
| Término cinético | El único del repositorio, el Basal cuántico −½(ħ²/K)∇² (`core/dual_reflection.py`), es isótropo: su rigidez no depende de θ | No. B exigiría una métrica en el espacio de campos con factor conforme cos 2θ, que hoy no está definida. |
| Potencial Basal (ec. 3.1) | Su hessiano tiene los mismos autovalores en cualquier θ: la parte radial es O(2)-simétrica y la inclinación es lineal. La única estructura angular es la proyección radial de la inclinación, (cos θ − sin θ)/√2. | No. Esa proyección comparte el cero en π/4 y la imparidad bajo R, pero no es par bajo φ_E → −φ_E, y normalizada tiene pendiente −√2 en el cruce (B, −2). |
| Flujo del Camino | La velocidad angular que da la inclinación, −η(cos θ + sin θ)/(√2ρ), no se anula en el cuadrante. Empuja hacia Mp. | No: no señala el cruce |
| Acción del Campo de Adrián | El repositorio no define un término en S del Campo de Adrián | No evaluable hoy |
| Eliminación de grados auxiliares | Un multiplicador λ con la ligadura λρ² = ⟨γ_S⟩ reproduciría B en el límite rígido | Es una construcción: la ligadura es el contenido |

**Conclusión de E8-A.** Con lo que el repositorio define, B no se deriva. Se obtiene si se añade una hipótesis: que la
rigidez en S sea la forma cuadrática normalizada invariante bajo Z2 × Z2 e impar bajo R (grado ≤ 4). Esa hipótesis es
equivalente a B, así que es una reformulación, no una derivación.

Lo que sí se obtiene:
- la clasificación;
- la familia de alternativas con el mismo cruce;
- el observable que las distingue, la pendiente en el cruce;
- un candidato distinto que sí sale del Basal: la proyección de la inclinación.

## 3. E8-B: el régimen degenerado (`core/degenerate_transition.py`)

**El operador.** Con B, la acción euclidiana de una perturbación es ½∫[K(S)(∂_S u)² + c²|∇u|²]. La ecuación es
∂_S(K ∂_S u) + c²∇²u = 0. Cerca del cruce K ≈ κz, con z medido desde el cruce hacia el lado elíptico. Un modo cumple
(z f')' = λf, con λ = c²k²/κ.

El coeficiente que se anula multiplica la derivada en la misma dirección en que se anula, así que es una ecuación de
**tipo Keldysh**, no de tipo Tricomi.

| Pregunta del acta | Resultado | Test |
|---|---|---|
| Regularidad del operador | El símbolo pierde rango en el cruce (tipo Keldysh). La solución acotada F(λz) = Σ(λz)ⁿ/(n!)² es entera en z: I₀ del lado elíptico, J₀ del hiperbólico, con derivadas λⁿ/n! iguales desde los dos lados. La otra solución diverge como ln\|z\| (K₀, Y₀). | `test_regular_mode…` |
| Existencia y unicidad | Cerca del cruce, ∫K(f')² converge para la regular y diverge como ¼·ln(1/ε) para la logarítmica. Exigir acción finita deja una sola solución por modo en cada lado, salvo la amplitud. | `test_finite_action…` |
| Condiciones de empalme | **Corregido el 19-dic** (`docs/h_bridge_001h_e8b_empalme_revision_2026-12-19.md`). La acción finita da flujo K·f' → 0 a los dos lados, pero no fija el empalme. El cruce tiene capacidad nula para el peso \|K\|: A₋·F a un lado y A₊·F al otro, con A₋ ≠ A₊, es solución débil de acción finita. La continuidad, A₋ = A₊, exige una condición adicional: continuidad del campo, analiticidad en S o una regularización sin término de interfaz singular. **Mutante** (se mantiene): en la forma sin divergencia (z f'' = λf) las dos soluciones tienen energía finita y ni siquiera la de cada lado queda determinada. **La forma que sale de una acción es necesaria para elegir la solución de cada lado.** | idem; `tests/test_degenerate_matching.py` |
| Continuidad de los campos | La solución regular es continua con todas sus derivadas dentro de cada lado y, si las amplitudes coinciden, a través del cruce. La acción sola no impone que coincidan (corrección del 19-dic). | `test_regular_mode…` |
| Estabilidad del límite | Continuada por el plano complejo alrededor del cruce, la regular llega al mismo J₀ por arriba y por abajo. Las dos continuaciones de la logarítmica difieren en iπ·F. La continuación presupone analiticidad a través del cruce. | `test_the_regular_continuation…` |
| Perturbaciones y singularidades | Del lado hiperbólico, las características tienen pendiente √\|K\|/c → 0: se hacen tangentes al cruce. La velocidad local, c/√\|K\|, diverge en el cruce y tiende a c cuando \|K\| → 1. La regular está acotada, así que no forma singularidades lineales. | `test_characteristics…` |
| Acoplamiento fuerte | Con un acoplo no derivativo de coeficiente fijo, g·uⁿ/n!, el acoplo canónico crece como \|K\|^{−n/2}. Es un argumento dimensional con esa hipótesis. | idem |
| ρ → 0 | B no tiene límite en el origen: vale 1 en el eje de Mp y −1 en el de Ep. El origen es fijo bajo R, así que toda extensión continua e impar vale 0 allí, y el origen queda degenerado en todas las direcciones. ⟨γ_S⟩/(ρ² + ε²) es continua, impar y del signo de B, con error ≤ ε²/(r₀² + ε²) en ρ ≥ r₀. | `test_rho_to_zero…` |

**Conclusión de E8-B.** Con la forma de divergencia, la acción finita deja en cada lado un solo modo, el regular, con
flujo nulo en el cruce.

**Corrección del 19-dic** (`docs/h_bridge_001h_e8b_empalme_revision_2026-12-19.md`). La versión del 18-dic decía además que ese modo «se empalma sin ambigüedad». La acción
no fija el empalme: A₋ y A₊ son independientes. El modo es único y regular a través del cruce solo si se añade una
condición: continuidad del campo, analiticidad en S, o el límite de una regularización neutra (desplazamiento complejo, o
\|K\| ≥ ε con cambio de signo). Una interfaz muy aislante deja en el límite un salto finito que depende del modo.

Hay tres advertencias:
- la selección del modo de cada lado depende de que el operador salga de una acción; sin la forma de divergencia, ni
  siquiera esa selección se hace. El empalme entre lados exige, además, una condición que la acción no da;
- cerca del cruce la normalización canónica lleva a acoplamiento fuerte si hay acoplos de coeficiente fijo;
- el origen ρ = 0 es necesariamente degenerado.

## 4. Resultados adversos

- **El empalme no lo fija la acción** (corrección del 19-dic, `docs/h_bridge_001h_e8b_empalme_revision_2026-12-19.md`). La conclusión del 18-dic, «se empalma sin
  ambigüedad», exigía una condición de continuidad o analiticidad que no se había declarado.
- **B no se deriva** de ninguna de las fuentes que el repositorio define hoy (§2, tabla).
- **B no es única** fuera de grado ≤ 4: hay una familia infinita con el mismo cruce.
- **El Basal da otra forma** con el mismo cero, (cos θ − sin θ), incompatible con Z2 × Z2.
- **En el cruce, la teoría lineal no es autoconsistente** si hay acoplos no derivativos de coeficiente fijo.

## 5. E8-C y E8-D: no se han hecho

**Al 22-dic.** La E8-C y la regularización del empalme están en
`docs/h_bridge_001h_e8c_regimen_hiperbolico_2026-12-22.md`. La E8-D, con las trayectorias de T-CONV-2, está en
`docs/t_conv_2_resultados_2026-12-19.md`, §5 y §5b: el reloj no llega a S = 1 ni a S = 1.001.

- **E8-C (régimen hiperbólico).** De la E8 del 17-dic y de esta: una sola dirección temporal por modo (#88) y
  características reales con S como tiempo. Lejos del cruce (K ≤ −k₀ < 0) el problema de valores iniciales en S es el de
  una ecuación de ondas. Falta lo demás que pide el acta:
  - la ausencia de fantasmas en todos los sectores;
  - la compatibilidad con la Rotación de Florencia más allá de la firma;
  - la Métrica Dual Relativa.
- **E8-D (S = 1 frente a S = 1.001).** Depende de cómo varía θ con S cerca del cruce, es decir, de las trayectorias de
  T-CONV-2, que no se han corrido (su congelación espera la aprobación del autor). Con K ≈ κ_S(S − S*), en S* + 0.001
  la velocidad local es c/√(0.001·κ_S). No es un valor distinguido sin la dinámica, y no se impone ninguna
  interpretación.

## 6. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | B sigue siendo una hipótesis de trabajo aceptada por el autor; el significado de S y del tiempo, reservado |
| Matemática | Clasificación por simetrías y análisis del cruce demostrados con B, con contraejemplos a la unicidad |
| Física | Pendiente: un término cinético en S del Campo de Adrián que dé B, o que dé otra K de la familia |
| Computación | 11 tests con mutantes (`tests/test_florencia_rigidity.py`, `tests/test_degenerate_transition.py`) |
| Empiria | No aplica |

## 7. Decisiones pendientes del autor

- **Ampliar la hipótesis.** Si la rigidez en S debe ser una forma cuadrática (grado ≤ 4), o si se admiten las de grado
  mayor. Es lo que decide la unicidad de B.
- **El candidato del Basal.** Si la proyección de la inclinación, que sí sale del Basal, merece un brazo propio.
- **La acción en S.** Si el operador de las perturbaciones debe salir de una acción (forma de divergencia). Es lo que
  deja un solo modo en cada lado. El empalme entre lados exige además una condición de continuidad, de analiticidad o de
  regularización (corrección del 19-dic).
