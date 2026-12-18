# E8 · H-BRIDGE-001H — ¿Cambia de tipo el operador en el cruce? (17-dic-2026)

**Expediente.** Subexpediente H-BRIDGE-001H («Florencia y cambio de signatura»), eslabón E8 de H-BRIDGE-001. Es el
paso 5 del orden que autorizó el autor el 17-dic (`docs/decisiones_autor_2026-12-17.md`, §2 y §4).
- **Base.** `main` en `e11730c`.
- **Naturaleza.** Investigación candidata: no congela nada, no cambia ningún estado ni el canon.

## 1. Objetivo y formulación original

**El problema (estudio H-GLOBAL-001, §15, bloque II).** Que ⟨γ_S⟩ = ρ²·cos 2θ cambie de signo en la diagonal es una
coincidencia algebraica. Falta demostrar por qué ese cambio de signo produce el cambio de signatura física.

**Lo que ya hay en el repositorio.**
- **El disparador** (`core/crossing_routes.py`). Con ρ > 0, el cambio de signo de ⟨γ_S⟩ y el cruce de θ = π/4 son el
  mismo suceso.
- **La rotación de Florencia** (`core/florencia.py`). Un solo generador cambia de norma, γ⁰ = i·γ_S, y la firma pasa a
  (−,+,+,+). En el tramo euclidiano, el Lema 5.2 exige que el símbolo sea definido.

## 2. Desarrollo técnico: dos formalizaciones candidatas

Se toma la rigidez en S de las perturbaciones δΦ alrededor de un estado de ángulo θ, en la base de modos (n, n⊥), con
n = (cos θ, sin θ). El símbolo principal es σ = ℏ²(K·k_S² + c²|k|²·𝟙), y cada modo m tiene la firma
(sign K_mm, +, +, +). Las dos candidatas son:

| | Formalización | K en (n, n⊥) |
|---|---|---|
| A | Métrica dual en el espacio de campos, η = diag(+1, −1) en (φ_M, φ_E) | diag(cos 2θ, −cos 2θ) |
| B | Coeficiente escalar igual a ⟨γ_S⟩/ρ² | diag(cos 2θ, cos 2θ) |

## 3. Resultados (`core/signature_symbol.py`, `tests/test_signature_symbol.py`)

**B (coeficiente ⟨γ_S⟩/ρ²).**
- El operador cambia de tipo exactamente en el cruce: es elíptico para θ < π/4, degenerado en π/4 e hiperbólico para
  θ > π/4.
- Después del cruce, cada modo tiene una sola dirección temporal, la de S. Es la firma de `florencia_rotation` sobre
  C(4, 0): [−1, +1, +1, +1].
- Girar dos generadores daría dos direcciones temporales, y el símbolo no las produce (control negativo del §13.5).
- Antes del cruce coincide con la firma euclidiana [+1, +1, +1, +1] y cumple el Lema 5.2.

**A (métrica dual).**
- Es «mixto» para todo θ ≠ π/4: el modo transverso tiene la rigidez del signo contrario.
- Antes del cruce viola la elipticidad del tramo euclidiano (Lema 5.2), así que **el propio repositorio descarta la
  métrica dual ingenua**.

**Trayectorias** (las de los controles de T-CONV-2).
- Un cruce transitorio abre una ventana hiperbólica que se cierra al volver: elíptico → hiperbólico → elíptico, en los
  S exactos del cruce.
- Un cruce persistente la deja abierta.

**Consecuencia para T-CONV-2.** Bajo B, el nivel 6 de T-CONV-2 (disparador físico de Florencia) exigiría un cruce
persistente (nivel 3), no solo un cruce.

## 4. Lo que no se deriva

**Por qué la rigidez en S de las perturbaciones vale ⟨γ_S⟩/ρ².** B es una identificación candidata. Fija que el
coeficiente de S en el operador sea el valor esperado del generador entrópico, y eso toca el significado de S y del
tiempo, que el acta del 17-dic reserva al autor.

**Lo que haría falta para derivarla.** Un término cinético en S del Campo de Adrián que, al desarrollarlo alrededor del
estado, dé ese coeficiente. Por ejemplo, un acoplo del gradiente en S con φ_M² − φ_E² normalizado por ρ².

## 5. Objeciones y contraejemplos

- **La normalización por ρ².** B usa cos 2θ = ⟨γ_S⟩/ρ²; sin normalizar, el coeficiente se anula también en ρ = 0. Con
  ρ > 0 (C4, fuera del origen), el tipo depende solo de θ.
- **El cambio de tipo no es todavía tiempo físico.** Hace falta además que la dirección temporal sea S en todos los
  sectores (espinorial, gauge) y que haya un límite continuo. Son las cláusulas abiertas del Teorema de Adrián (estudio,
  §9.2).
- **La elipticidad de A podría rescatarse.** Haría falta que el modo transverso no tuviera dinámica en S (congelado o
  masivo). Sería otra hipótesis que declarar.

## 6. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | Depende de la identificación B, reservada al autor |
| Matemática | Bajo B, el cambio de tipo en el cruce y la firma de Florencia quedan demostrados; A queda descartada por el Lema 5.2 |
| Física | Pendiente: derivar B del Campo de Adrián |
| Computación | Implementada y verificada (4 tests con mutantes) |
| Empiria | No aplica |

## 7. Impacto y recomendaciones para la v36

**Impacto.**
- No cambia ningún estado.
- Concreta E8: la pregunta pasa de ser una coincidencia algebraica a una identificación explícita (B) que se puede
  aceptar o rechazar.
- Une E8 a la persistencia del cruce (E7).

**Recomendación para la v36.** Presentar el disparador como cambio de tipo del operador bajo una identificación declarada,
no como consecuencia automática del signo de ⟨γ_S⟩.

## 8. Decisión del autor

¿Aceptas, como hipótesis de trabajo, que la rigidez en S de las perturbaciones sea ⟨γ_S⟩/ρ² (la formalización B)?
- **Si la aceptas.** El cambio de signatura queda unido al cruce de la diagonal, y la persistencia del cruce pasa a ser
  condición del tiempo físico.
- **Si la rechazas.** Hay que buscar otra forma del término en S compatible con el Lema 5.2. La métrica dual ingenua (A)
  no lo es.

## 9. 12 puntos para la revisión cruzada

1. **Hipótesis.** Bajo B, el operador cambia de elíptico a hiperbólico exactamente en el cruce, con la firma de
   Florencia.
2. **Fundamento.** El Ap. J (H4), la rotación de Florencia (cap. 6) y el Lema 5.2.
3. **Ecuaciones.** σ = ℏ²(K k_S² + c²|k|²), con K de la §2.
4. **Supuestos.** ρ > 0; un término en S cuadrático en las perturbaciones; d = 3 direcciones espaciales.
5. **Archivos.** `core/signature_symbol.py`, `tests/test_signature_symbol.py`, este documento y el CHANGELOG.
6. **Comandos.** `pytest tests/test_signature_symbol.py`.
7. **Resultados.** La §3.
8. **Incertidumbres.** B no está derivada, y el análisis se limita al símbolo principal.
9. **Errores que buscar.**
   - La base de modos (n, n⊥).
   - El signo del modo transverso en A.
   - Que la firma comparada con `florencia.signature` se ordene igual.
10. **Experimentos alternativos.**
    - Derivar el término en S desde el Basal con un acoplo explícito.
    - Estudiar el modo transverso congelado en A.
    - El operador completo, no solo el símbolo.
11. **Consecuencias.** Bajo B, el nivel 6 de T-CONV-2 exige un cruce persistente. Además, E8 y E7 quedan unidos.
12. **Refutación.**
    - Una forma del término en S derivada del modelo cuyo coeficiente no cambie de signo en θ = π/4.
    - Un tipo «mixto» de B antes del cruce.
