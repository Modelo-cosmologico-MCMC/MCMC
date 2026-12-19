# E6 y D-2 · H-BRIDGE-001E — Soporte 0D y crecimiento relacional (18-dic-2026)

**Expediente.** Subexpediente H-BRIDGE-001E («Emergencia de libertades dimensionales»), eslabones E4 y E6. Lo piden los §3
(D-2) y §4 (E6) del acta del autor del 18-dic (`docs/decisiones_autor_2026-12-18.md`). En las prioridades del §8 es el
punto 6.
- **Base.** Rama de integración `integration/p0-2026-12-18`. Usa el criterio de dimensión del 17-dic (#87,
  `core/operational_dimension.py`).
- **Naturaleza.** Investigación candidata. No congela nada, no cambia ningún estado ni el canon.

**La D-2 se trata como interpretación propuesta.** El acta la registra así: PP y AP son dos estados internos de una misma
unidad, sin dos puntos espaciales iniciales. Orienta esta línea de trabajo; no entra en el canon.

## 1. Lo que pide el acta (literal)

> Debemos separar: Distinción interna. Diferenciación entre configuraciones. Constitución de individualidad. Aparición
> de relaciones de incidencia. Constitución de soporte. Aparición de extensión. Emergencia dimensional.

> Si esta interpretación impide matemáticamente la emergencia del soporte mediante los mecanismos conocidos, registra
> esa limitación e investiga qué estructura adicional sería necesaria.

> Estudia conjuntamente: Número de estados internos. Número de soportes distinguibles. Matriz de incidencia.
> Conectividad. Espectro del laplaciano. Dimensión espectral. Dimensión de crecimiento volumétrico. Localidad emergente.
> Estabilidad frente al tamaño del sistema. Dependencia respecto a las reglas de generación.

> Incluye controles que permitan distinguir una dimensión espacial efectiva de un espacio abstracto con numerosos
> estados internos.

> No impongas directamente una estructura tridimensional, ni una conectividad elegida para obtener el resultado esperado.

## 2. Método (`core/relational_support.py`)

**El objeto.** El grafo de los registros que dejan los colapsos:
- cada configuración distinguible es un nodo;
- cada relación de incidencia es una arista.

**Los siete pasos del acta, cada uno con su magnitud** (`stages`):

| Paso | Magnitud |
|---|---|
| Distinción interna | estados internos por unidad ≥ 2 (PP y AP) |
| Diferenciación entre configuraciones | configuraciones ≥ 2 |
| Constitución de individualidad | cada configuración, un nodo con etiqueta propia |
| Aparición de relaciones de incidencia | aristas ≥ 1 (matriz de incidencia B, con L = B·Bᵀ) |
| Constitución de soporte | grafo conexo (λ₂ > 0) |
| Aparición de extensión | diámetro que crece como una potencia de N, con grado acotado |
| Emergencia dimensional | d_s ≈ d_v ≥ 1, sin deriva con N |

**Las reglas de generación** (`build`). Ninguna fija la conectividad para obtener una dimensión.
- **Sucesión.** Es el mecanismo del repositorio. La cascada de R6 (`core/enabling_cascade.py`) colapsa una dirección cada
  vez, y cada colapso deja una configuración incidente con la anterior. Es la «relación respecto a su estado precedente»
  de la primera fase del acta.
- **Estados internos.** Las configuraciones son las combinaciones de PP/AP de n unidades, incidentes si difieren en una.
  Es el hipercubo Q_n, el espacio abstracto de estados internos.
- **Ramificación.** Hipótesis declarada: cada configuración habilita b siguientes (árbol b-ario, b = 2).
- **Reglas simétricas.** La incidencia depende solo del tipo del par bajo las permutaciones de las unidades
  (`symmetric_rule_graph`). Es la clase más general que no distingue a unas unidades de otras.

**Controles impuestos.** Las redes cúbicas periódicas (toros) de 2 y 3 dimensiones. Sirven para calibrar las medidas;
**no son resultados**.

**Las medidas.**
- **Dimensión espectral.** d_s = 2σ⟨λ⟩_σ (#87): la mediana en la escala intermedia, σ entre 3 y D²/30.
- **Dimensión volumétrica.** d_v: la pendiente de ln |bola(r)| frente a ln r, con r entre 2 y la mitad del radio.
- **Exponente del diámetro.** ln(D₂/D₁)/ln(N₂/N₁). Vale 1/d con extensión de dimensión d, y tiende a 0 si D ~ log N.
- **Localidad.** Grado máximo acotado con N.

## 3. Resultados (`tests/test_relational_support.py`)

| Regla | N | Diámetro | Exponente | d_v | d_s | Grado |
|---|---|---|---|---|---|---|
| Sucesión, 64/256/512 colapsos | 65, 257, 513 | 64, 256, 512 | 1.008, 1.003 | 0.917, 0.960, 0.973 | 0.897, 0.943, 0.959 | 2 |
| Estados internos, n = 6/8/9 | 64, 256, 512 | 6, 8, 9 | 0.208, 0.170 | sin rango | —, 0.109, 0.122 | 6, 8, 9 |
| Ramificación, 5/7/8 generaciones | 63, 255, 511 | 10, 14, 16 | 0.241, 0.192 | sin rango | 1.237, 1.246, 1.257 | 3 |
| Control 2D, L = 12/16/24 | 144, 256, 576 | 12, 16, 24 | 0.500, 0.500 | 1.694, 1.740, 1.789 | 2.067, 2.054, 2.035 | 4 |
| Control 3D, L = 6/8/10 | 216, 512, 1000 | 9, 12, 15 | 0.333, 0.333 | —, 2.290, 2.419 | 1.228, 2.411, 2.756 | 6 |

**Paso a paso, con el mecanismo del repositorio (la sucesión):**
- **Antes del primer colapso.** Hay una configuración con dos estados internos y ninguna relación: soporte 0D, con d_s = 0
  en toda escala.
- **El primer colapso.** Añade una configuración incidente con la anterior: dos configuraciones, una relación, conexo.
- **La cascada V1D–V3D de R6, con sus tres direcciones latentes.** Deja 4 configuraciones en cadena: conexo
  (λ₂ = 2 − √2), diámetro 3. No hay rango de escala para ninguna dimensión.
- **Una sucesión sin límite de etapas.** Da extensión de dimensión 1: exponente → 1, d_s y d_v → 1, grado 2. Las derivas
  entre los dos mayores tamaños son 0.016 (d_s) y 0.013 (d_v).

**Lo que distingue una dimensión efectiva de un espacio abstracto de estados internos:**

| Control | Dimensión efectiva (toros) | Estados internos (hipercubo) |
|---|---|---|
| Localidad (grado) | fijo: 4 y 6 | crece con N: n = log₂ N |
| Exponente del diámetro | estable: 1/2 y 1/3 | en descenso: 0.208 → 0.170 |
| Conectividad algebraica λ₂ | → 0 como una potencia de N | constante, 2 |
| d_s y d_v | se acercan a 2 y a 3 | d_s ≈ 0.1 y d_v sin rango |

**La ramificación tampoco da dimensión.** Su grado está acotado, pero el diámetro crece como log N y las bolas crecen
exponencialmente. El d_s ≈ 1.25 que se mide en ella no tiene correlato volumétrico, así que no cuenta como dimensión.

## 4. La limitación, demostrada

**Proposición.** Sea un grafo sobre las 2ⁿ configuraciones de n unidades con dos estados internos. Si su incidencia es
simétrica bajo las permutaciones de las unidades, toda distancia finita es ≤ (n + 2)²/4 − 1 = O(log² N). Si además la
incidencia depende solo de la distancia de Hamming, el diámetro es ≤ n = log₂ N.

**Prueba.**
- Sea v una configuración de peso w (w unidades en el segundo estado).
- Las permutaciones que fijan v forman S_w × S_{n−w} y son automorfismos del grafo, así que las distancias desde v son
  constantes en sus órbitas.
- Esas órbitas son (w + 1)(n − w + 1).
- Cada capa de la búsqueda en anchura desde v contiene al menos una órbita entera, así que la excentricidad de v es
  ≤ (w + 1)(n − w + 1) − 1.
- Con la distancia de Hamming, el grafo es además de Cayley sobre Z₂ⁿ: las órbitas desde v son los n + 1 pesos de la
  diferencia, y el diámetro es ≤ n.

**Comprobación** (`orbit_bound`, `symmetric_rule_graph`):

| Unidades | N | Tipos de par | Cota | Mayor distancia, 30 reglas al azar | Conexas |
|---|---|---|---|---|---|
| 5 | 32 | 28 | 11 | 4 | 15 de 30 |
| 7 | 128 | 62 | 19 | 6 | 19 de 30 |

- **Reglas de Hamming.** Las de distancias {1}, {1, 2}, {2, 3} y {3} cumplen la cota, con diámetros 5, 3, 2 y 3 (n = 5).
- **Mutante.** La sucesión en el orden del código de Gray distingue las unidades por un orden. Su diámetro es N − 1 (31 y
  127) y rompe la cota.

**Consecuencia.** Con la D-2 y reglas que solo miran los estados internos, se constituyen un soporte 0D, configuraciones
distinguibles, incidencia y un soporte conexo, pero **no extensión**. Ninguna dimensión espacial puede surgir de los
estados internos solos.

## 5. Qué estructura adicional sería necesaria

**Condiciones necesarias:**
1. **Una relación que distinga a unas unidades de otras.** Romper la simetría de permutación es necesario: lo exige la
   proposición del §4. La cascada de R6 la rompe con un orden (la jerarquía de los colapsos), y el orden solo da la cadena.
2. **Localidad.** Cada configuración debe ser incidente con un número acotado de otras, independiente de N.
3. **Crecimiento polinómico de grado d > 1.** El número de configuraciones a distancia ≤ r debe crecer como r^d. No como
   r, que es la cadena, ni exponencialmente, que es la ramificación.

**No son suficientes, y no se resuelven aquí:**
- **Una vecindad previa entre unidades** con crecimiento r^d trasladaría su dimensión al soporte. Eso es imponer el
  resultado, y el acta lo excluye.
- **Los operadores con ∇ del repositorio presuponen un soporte espacial.** Es el caso del Basal cuántico
  −½(ħ²/K)∇². No pueden ser su origen sin circularidad.

**La pregunta abierta, ya precisa.** ¿Qué regla interna del MCMC generaría una relación de grado acotado y crecimiento
r^d con d > 1, sin darla de entrada?

Hay candidatos que el repositorio no define. **No se han intentado:**
- reglas de reescritura local, en las que cada colapso actúa solo en el entorno de la configuración que lo dispara;
- una condición variacional sobre grafos, cuyo mínimo fije la valencia y el crecimiento.

Cualquiera de ellos sería un mecanismo nuevo, y los mecanismos nuevos del canon están reservados al autor.

## 6. Resultados adversos

- **Con los mecanismos conocidos, la dimensión máxima es 1.**
  - La sucesión es la única regla del repositorio que da extensión, y es una cadena.
  - La cascada V1D–V3D, con sus tres direcciones, deja 4 configuraciones: no hay dimensión medible.
- **El espacio de estados internos no es extensión.** El hipercubo no es local y su diámetro es log N.
- **Ninguna regla simétrica entre unidades da extensión.** Es el §4, una demostración, no una exploración.
- **La ramificación es un mundo pequeño**, sin dimensión finita.
- **El soporte 3D de control converge despacio.** En L = 10, d_s = 2.756 y d_v = 2.419, así que el criterio de
  dimensión solo se aplica con tolerancia a estos tamaños.

## 7. Lo que no se hace y limitaciones

- **La cadena no se interpreta.** No se interpreta como tiempo ni como dirección espacial: los significados de tiempo y
  de S están reservados al autor.
- **No se introduce ningún punto espacial inicial.** Se respeta la D-2.
- **No se elige ninguna conectividad** para obtener una dimensión. Los toros son controles.
- **La individualidad se supone.** Que cada colapso deje un registro distinguible y persistente es lo que falta en E3,
  la memoria intrínseca. Este estudio depende de E3.
- **Tamaños finitos.** N ≤ 1000. La dimensión volumétrica va por detrás de la espectral en los toros, por la forma de las
  bolas a radio pequeño.

## 8. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | La D-2 sigue siendo una interpretación propuesta; los significados de tiempo y de S, reservados |
| Matemática | Limitación demostrada para las reglas simétricas; las demás reglas, medidas |
| Física | Pendiente: no hay regla del MCMC que genere extensión de dimensión > 1 |
| Computación | 8 tests con mutantes (`tests/test_relational_support.py`) |
| Empiria | No aplica |

## 9. Decisiones pendientes del autor

- **La D-2, a la vista del §4.** La interpretación no impide el soporte 0D, la incidencia ni un soporte conexo, pero sí la
  extensión a partir de los estados internos solos.
- **De dónde viene la relación que distingue a las unidades.** Las opciones son tres:
  - (a) solo del orden de los colapsos: da 1 dimensión, y la espacial tendría que venir después, que es la alternativa
    (c) del 17-dic;
  - (b) de una regla local nueva, lo que sería un mecanismo nuevo en el canon;
  - (c) otra.
- **El significado de la cadena de colapsos.** Está reservado al autor.
