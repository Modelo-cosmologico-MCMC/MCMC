# E6 · H-BRIDGE-001E — Un criterio operativo de dimensión (17-dic-2026)

**Expediente.** Subexpediente H-BRIDGE-001E («Emergencia de libertades dimensionales»), eslabón E6 de H-BRIDGE-001, que
el autor señala como prioritario. Es el paso 4 del orden que autorizó el 17-dic (`docs/decisiones_autor_2026-12-17.md`,
§2 y §4).
- **Base.** `main` en `e11730c`.
- **Naturaleza.** Investigación candidata: no congela nada, no cambia ningún estado ni el canon.

## 1. Objetivo y formulación original

**La pregunta (estudio H-GLOBAL-001, §15, bloque III).** El estudio pide un criterio operativo que distinga «una nueva
amplitud, un nuevo campo y una nueva dimensión espacial». Propone como candidato la dimensión espectral
d_s(σ) = −2·d ln P/d ln σ de un operador de difusión derivado del propio modelo.

**El estado en el repositorio.**
- H-DIM-1 tiene la ontología ambigua y su prueba, T-DIM-1, está planificada.
- La cascada de R6 habilita tres amplitudes latentes q_k sobre la dirección radial del Plano Dual. Eso es un hessiano
  reducido de 4×4 (`core/enabling_cascade.py`).

## 2. Desarrollo técnico

**La dimensión espectral, en forma exacta.** Para un operador L ≥ 0 con espectro {λ_i} sobre N grados de libertad,
P(σ) = (1/N)·Σ e^{−σλ_i}, y

  **d_s(σ) = 2σ·⟨λ⟩_σ**,  con ⟨λ⟩_σ = Σ λ_i e^{−σλ_i} / Σ e^{−σλ_i}.

Es la derivada exacta, sin diferencias finitas (`core/operational_dimension.py`).

**Criterio candidato.** Una estructura tiene d libertades dimensionales si su operador de difusión da una meseta
d_s ≈ d (±0.1) cuya anchura en σ crece de forma estricta con el número de sitios y supera una década en el mayor tamaño.
La anchura crece así porque la meseta vive entre la escala de la red y la del tamaño, y la separación entre ambas crece
con el número de sitios. La meseta es la ley de Weyl, N(λ) ~ λ^{d/2}, en un intervalo extensivo.

## 3. Resultados (deterministas, `tests/test_operational_dimension.py`)

| Estructura | Lo que da d_s | ¿Cumple el criterio? |
|---|---|---|
| Red periódica 1D, n = 64…4096 | meseta d_s ≈ 1 de 2.0 a 4.7 décadas | sí |
| Red 2D, n = 16…128 | meseta ≈ 2 de 0.5 a 2.3 décadas | sí |
| Red 3D, n = 16…64 (262 144 sitios) | meseta ≈ 3 de 0.4 a 1.5 décadas | sí |
| Espacio finito de modos sin modo cero (amplitudes) | d_s = 2σ⟨λ⟩ crece sin meseta | no |
| Espacio finito de modos con modo cero | sube a < 0.56 y vuelve a 0 | no |
| Estados internos binarios de d direcciones (hipercubo Q_d) | pico 0.5569·d en σ ≈ 0.646 y sin meseta | no: cuenta direcciones internas, no escala |

El hipercubo es la cadena de álgebras C(d+1, 0) vista como estados. Su pico es exactamente proporcional a d, así que es
un contador de direcciones internas. Pero no tiene meseta extensiva: las direcciones internas binarias no son
dimensiones en este sentido.

## 4. Consecuencia para la cadena

- **La cascada habilita amplitudes.** Lo que produce, tal como está implementada, es un espacio finito de modos (cuatro
  direcciones). Ningún operador semidefinido positivo sobre él puede dar una meseta extensiva, porque no hay sitios que
  añadir.
- **Por este criterio, habilitar una dirección no es todavía añadir una dimensión.** Para que lo sea, hace falta un
  soporte con un número extensivo de sitios y conectividad local.
- **Ahí entra la D-2.** La decisión pendiente pregunta: «¿PP y AP son dos lugares del soporte o dos estados internos de
  un mismo punto?».
  - Con «dos estados», el criterio no puede cumplirse por construcción: los estados internos dan el contador del
    hipercubo y no una meseta.
  - Con «dos lugares», hay que derivar el grafo del soporte. Además, una duplicación por habilitación da un hipercubo
    finito: tampoco basta. **Una dimensión espacial exige que el soporte crezca en número de sitios**, por replicación
    del soporte 0D (E4), y no solo en direcciones internas.

## 5. Objeciones y contraejemplos

- **d_s depende solo del espectro, no de las etiquetas.** Un espacio de amplitudes con rigideces elegidas según una ley
  de Weyl daría la misma meseta. El criterio es necesario, no suficiente. Hay que exigir además que el operador sea un
  laplaciano de grafo de grado acotado, es decir, que la difusión sea local entre sitios. Esa comprobación de localidad
  queda propuesta.
- **Las tolerancias son declaradas.** La de ±0.1 y el umbral de una década lo son, y la red 3D necesita n ≥ 48 para
  superarlos.
- **La cascada podría no ser el lugar de la dimensionalidad.** Si las dimensiones nacieran en otro proceso (la
  constitución del soporte, E4), E6 tendría que reformularse sobre él.

## 6. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | Ambigua: depende de la D-2 y de qué proceso hace extensivo el soporte |
| Matemática | Criterio candidato con derivada exacta; los controles se cumplen |
| Física | Pendiente |
| Computación | Implementada y verificada (7 tests con mutantes) |
| Empiria | No aplica |

## 7. Impacto y recomendaciones para la v36

**Impacto.**
- No cambia ningún estado.
- Concreta H-DIM-1 y T-DIM-1, porque da a T-DIM-1 una regla medible.
- Vincula E6 con E4 y con la D-2.

**Recomendación para la v36.** Distinguir explícitamente entre amplitud habilitada, dirección interna y dimensión
espacial, y no presentar las habilitaciones de la cascada como dimensiones mientras no haya un soporte extensivo.

## 8. Decisiones del autor

- **La D-2**, ya pendiente.
- **Una pregunta nueva, ontológica:** ¿qué proceso del MCMC hace que el soporte 0D se replique en un número extensivo de
  sitios? Las alternativas son:
  - (a) la replicación forma parte de la constitución de 0D (E4);
  - (b) cada colapso multiplica sitios, no solo direcciones;
  - (c) la dimensionalidad es interna y la espacial emerge después, en Florencia o con Gea.

  Cada alternativa decide dónde debe medirse el criterio.

## 9. 12 puntos para la revisión cruzada

1. **Hipótesis.** Una dimensión espacial es una meseta extensiva de d_s. Las amplitudes y los estados internos no la
   dan.
2. **Fundamento.** H-DIM-1 y la cadena de álgebras (caps. 5 y 6).
3. **Ecuaciones.** d_s = 2σ⟨λ⟩_σ, el espectro exacto de la red y el del hipercubo.
4. **Supuestos.** Operador de difusión semidefinido positivo; tolerancias declaradas.
5. **Archivos.** `core/operational_dimension.py`, `tests/test_operational_dimension.py`, este documento y el CHANGELOG.
6. **Comandos.** `pytest tests/test_operational_dimension.py`.
7. **Resultados.** La §3.
8. **Incertidumbres.**
   - El criterio no comprueba todavía la localidad.
   - Las tolerancias son declaradas.
9. **Errores que buscar.**
   - Signo y factor 2 de d_s, que los tests cubren con un mutante.
   - El efecto del modo cero.
   - Que el pico del hipercubo dependa del normalizado.
10. **Experimentos alternativos.**
    - Comprobar la localidad, con grafos de grado acotado.
    - Grafos fractales con d_s no entera.
    - El grafo que inducirían las dos lecturas de la D-2.
11. **Consecuencias.**
    - E6 queda condicionado a E4 y a la D-2.
    - T-DIM-1 tiene una regla medible.
12. **Refutación.**
    - Una red de d dimensiones que no dé meseta extensiva con estos parámetros.
    - Un espacio finito de modos que sí la dé.
