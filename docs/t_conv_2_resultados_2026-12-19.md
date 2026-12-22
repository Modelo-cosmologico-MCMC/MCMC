# T-CONV-2 — Resultados con la preinscripción congelada 06467813… (19-dic-2026)

**Qué es.** La ejecución de T-CONV-2 que aprueba el acta del autor del 19-dic, §1 (`docs/decisiones_autor_2026-12-19.md`;
aprobación literal en `docs/aprobacion_autor_t_conv_2.md`).

**Letra: INDETERMINADO.**
- **Por brazo.** a: C, marcada «pendiente de D-4»; b: INDETERMINADO; c: INDETERMINADO.
- **Por qué.** Hay puertas numéricas fallidas en parte de la rejilla.
- **Lo que no pasa.** En ninguna configuración, resuelta o no, el primer cruce cae en la ventana S ∈ [0.95, 1.05].

**Naturaleza.** Comprobación interna (E8) con reglas congeladas; sin datos.
- **Registro.** No cambia ningún estado: `update_hypotheses.py` propone solo entradas de historia (§8).
- **Canon.** No toca el canon.

## 1. Lo hecho, en orden

| Commit | Qué |
|---|---|
| `7ecc28c` | El acta del 19-dic, la aprobación literal y el estado aprobado de las preinscripciones (`tests/freeze_state.py`, con mutantes) |
| `23ef74c` | **Congelación.** Borrador `b866b736…` regenerado idéntico → preinscripción `064678130b505e2f18a7e0b2c38f50c0433460724ebc9868e712a638e7724f89` (`code_commit` `7ecc28c`). Antes: `freeze_blockers` vacío, la comprobación con integradores adaptativos regenerada idéntica (`63874ec9…`) y los 49 tests de control pasan |
| `3192a37` | Las salidas sin letra que el acta pide publicar aparte, declaradas **antes de correr** (`docs/t_conv_2_salidas_sin_letra_2026-12-19.md`) |
| `dd9e18d` | Brazo a con el código congelado. El `run` se detiene al escribir el brazo b (§2) |
| `3a9570e` | Corrección de escritura de `run` y `analyze` (§2) |
| `94614c7` | Brazos b y c |
| `297766d` | `analyze`: INDETERMINADO. El registro anota T-CONV-2 como preinscrita, con su huella |
| `0acc1fb` | La misma corrección de escritura en el guion de las salidas sin letra (§2) |
| este commit | Las salidas sin letra (calculadas con `0acc1fb`), la vista reescrita desde su JSON (§2) y este documento |

## 2. Las correcciones de escritura (después de congelar)

**El fallo.** `florencia_classification` (`core/crossing_routes.py`) cuenta las coincidencias sumando comparaciones de
flotantes de numpy. Cuando ⟨γ_S⟩ cambia de signo, deja un `np.int64` en `coincide`, y el módulo `json` no lo escribe.
- **El `run` congelado** se detuvo con «TypeError: Object of type int64 is not JSON serializable» al escribir la
  primera δ₀ del brazo b. No dejó ningún fichero parcial: falló cerrado.
- **El brazo a se escribió** porque no tiene cambios de signo.

**La corrección** (`3a9570e`) está en `scripts/run_crossing_routes.py`:
- `_json_default` convierte cualquier escalar de numpy con `o.item()`, que conserva su valor;
- se usa solo en las dos escrituras, la de cada corrida y la de `analysis.json`.

**Lo que no cambia.**
- `core/crossing_routes.py` ni ninguna regla, puerta o criterio;
- el borrador congelado, que no cita la huella del guion;
- las corridas del brazo a, que no se rehicieron.

**Huellas de código.**
- Los ficheros del brazo a llevan el `code_commit` `3192a37`, de antes de la corrección; los de b y c, `3a9570e`.
- El código del cálculo es el mismo en los dos.
- **Test:** `tests/test_t_conv_2_serialization.py`. Su mutante es la escritura sin convertidor, que falla con int64.

**En el guion de las salidas sin letra.** El mismo `np.int64` paró su primera ejecución, en la normalización que compara
la corrida rehecha con la guardada. Se corrige igual (`0acc1fb`), sin cambiar ninguna definición.

**La vista de las salidas sin letra.** La primera vista `.md` mostraba los flotantes de numpy como «np.float64(…)».
- **La corrección.** El guion normaliza el documento antes de escribir el JSON y la vista. `--render-only` reescribe la
  vista desde el JSON ya escrito, sin rehacer corridas.
- **Lo que no cambia.** El JSON tiene la misma huella antes y después de reescribir la vista, y ninguna definición
  cambia.
- **Test.** Su mutante es la vista sin normalizar, que deja «np.float64(…)».

## 3. La letra, con las reglas congeladas

| Brazo | Letra | Configuraciones | Cruzan hacia arriba | Primer cruce en la ventana | Con puerta numérica fallida |
|---|---|---|---|---|---|
| a (orientación con signo, ½μ²χ²) | **C** («pendiente de D-4») | 78 | 0 | 0 | 0 |
| b (cruce transitorio, J∇C) | **INDETERMINADO** | 75 | 54 (18 por δ₀) | 0 | 48: el descenso con h agota `max_steps` (400 000) en 46, y las corridas refinadas fallan su validez («finished», «work_balance») |
| c (corriente no gradiente, κ·Σ̇·ê_E) | **INDETERMINADO** | 75 | 31 (10, 10 y 11) | 0 | 25: 22 divergencias numéricas del reloj (\|Φ\|² > 10⁶·ρ₊) |

**T-CONV-2: INDETERMINADO.** Es la mejor letra de b y c, con el orden de la preinscripción.
- **Control d** (θ_imp por definición, sin letra): cruza en S = 1.0000.
- **Lectura de la preinscripción** (`reading`): «A en b o c daría a H-CONV-1 un mecanismo y fijaría κ; C o B en ambos
  deja la Prop. 3.5 para la D-3». Con INDETERMINADO no se da ninguna de las dos.

**Qué dice y qué no dice el INDETERMINADO.**
- **Dónde fallan las puertas.** En las escalas grandes de cada brazo: acoplos fuertes de b (J_circ) y de c (κ̂). Allí el
  descenso no termina en el presupuesto de pasos o diverge con el paso declarado. La preinscripción lo publica y no lo
  reescala.
- **Lo que no dice.** Si esas configuraciones cruzarían en la ventana.
- **Las configuraciones resueltas** (las que pasan las puertas de los días 16, 17 y 18):
  - en el brazo b cruzan 8: 5, 3 y 0 en las tres δ₀;
  - en el brazo c cruzan 8: 4, 3 y 1;
  - todas cruzan antes de la ventana, con el primer cruce entre S = 0.35 y 0.89;
  - ninguna resuelta cruza en la ventana.

## 4. Las once salidas, sin letra

**De dónde salen.**
- **Definiciones.** `docs/t_conv_2_salidas_sin_letra_2026-12-19.md`, escritas después de congelar y antes de correr
  (`3192a37`).
- **Valores.** `results/2026-12-02_crossing_routes/descriptive_2026_12_19.json` y su vista `.md`. El fichero cita la
  preinscripción y la declaración por su sha256.
- **Ninguna cambia la letra.** Algunas cifras separan las configuraciones resueltas (las que pasan las puertas de los
  días 16, 17 y 18) de las demás. Esa separación presenta las mismas filas; no es un criterio.

| Salida | Brazo a (78) | Brazo b (75) | Brazo c (75) |
|---|---|---|---|
| Existencia del cruce | ninguna cruza | cruzan hacia arriba 54; de las 27 resueltas, 8 | cruzan 31; de las 50 resueltas, 8 |
| Primer y último cruce | — | primero, S = 0.019–0.886 (resueltas, 0.354–0.886); último, 0.607–0.930 | primero, 0.037–0.864 (resueltas, 0.600–0.864); último, 0.037–0.931 |
| Posición respecto a S = 1 y S = 1.001 (N1) | sin cruce; en S = 1 y S = 1.001, «fuera del recorrido» en las 78 | los 54 primeros cruces y los 54 últimos caen antes de S = 1 y de S = 1.001; en esos dos valores, «fuera del recorrido» en las 75 | los 31 primeros y últimos, antes de los dos valores; «fuera del recorrido» en las 75 |
| Monotonía angular | θ y el reloj, monótonos en las 78 | θ baja en algún tramo en las 75; el reloj es monótono en 73 (las dos que no, sin resolver) | θ monótona en 10, todas divergentes; reloj monótono en 53 (las 50 resueltas y 3 sin resolver) |
| Persistencia | — | ninguna termina del lado de Ep; las resueltas pasan allí entre 0.044 y 0.575 de S | las resueltas no terminan del lado de Ep y pasan allí entre 0.008 y 0.297 de S; las 22 divergentes terminan del lado de Ep, en el punto en que divergen |
| Retrocesos | — | las 54 que cruzan vuelven, con un cruce hacia abajo cada una | vuelven las 9 que cruzan sin divergir (8 resueltas y 1 sin resolver) |
| Tensión primordial completa (N2) | frente a la completa por defecto, −6.8 %, −11.5 % y −22.1 %; frente a c̄δ₀³, +0.08 %, +0.28 % y +1.6 %; el mismo valor para todo f_× | igual a la completa por defecto (\|Δ\| ≤ 2.2e-16); frente a la serie de PR-B, −1.6e-8, −6.0e-7 y −1.1e-4; frente a c̄δ₀³, +7.4 %, +13.3 % y +30.4 % | como en b |
| Balance de trabajo | W/T₀ entre 0.04 y 0.29; residual 1 − f ≈ 0.001; identidad a 6e-14 | resueltas: W/T₀ entre −0.004 y 0, identidad a 1.3e-12. Sin resolver: W/T₀ crece con \|J\| hasta 2017, identidad hasta 1.4e-3 | resueltas: W/T₀ entre −0.70 y 0.02, identidad a 1.5e-9. Sin resolver: identidad hasta 2e4 en las divergentes |
| Dependencia con la imperfección inicial | sin cruce en ningún δ₀ | tabla de abajo | tabla de abajo |
| Robustez numérica | las 78, «sin cruce estable» | §6 | §6 |
| Rigidez de Florencia | ⟨γ_S⟩ no cambia de signo | 108 cambios de signo de ⟨γ_S⟩, todos en un cruce de θ, y ningún cruce sin cambio; N3 en §5 | 40, todos en un cruce; N3 en §5 |

Las tensiones de N2 van en el orden δ₀ = 0.003, 0.01 y 0.0554.

**Dependencia con la imperfección inicial.**

| Brazo | δ₀ | Cruzan | Resueltas que cruzan | Menor escala que cruza | Primer cruce de las resueltas | Sin resolver |
|---|---|---|---|---|---|---|
| b | 0.003 | 18/25 | 5/12 | \|J\| = 1.466 | 0.354–0.886 | 13 |
| b | 0.01 | 18/25 | 3/10 | 1.466 | 0.525–0.830 | 15 |
| b | 0.0554 | 18/25 | 0/5 | 1.466 | — | 20 |
| c | 0.003 | 10/25 | 4/19 | κ̂ = 2.115 | 0.634–0.864 | 6 |
| c | 0.01 | 10/25 | 3/18 | 2.115 | 0.600–0.783 | 7 |
| c | 0.0554 | 11/25 | 1/13 | 1.648 | 0.745 | 12 |

**Lo que se ve, sin letra.**
- **Todo cruce que no diverge es transitorio.** En b y c, cada configuración que cruza sin divergir vuelve a Mp con un
  cruce hacia abajo. Termina del lado de Mp, o allí se detiene si agota los pasos. Del lado de Ep solo terminan las 22
  divergentes de c.
- **Los niveles 3 y 4.** La «conversión persistente» (22) y la «monótona» (10) del brazo c son todas de corridas
  divergentes, así que ninguna configuración válida llega a esos niveles.
- **La tensión.** En b y c, T₀ es la del reloj por defecto: los brazos no deforman la Tensión Primordial, y la
  diferencia con la serie de PR-B es el error de truncarla. En a, T₀ se aparta del reloj por defecto más del 10 % en
  δ₀ = 0.01 y 0.0554, con el mismo valor para todo f_×, y queda a menos del 1.6 % de c̄δ₀³. El criterio de T₀ no
  interviene en su letra, porque no hay cruce.
- **Con δ₀ mayor,** a la misma escala, el primer cruce resuelto llega antes: en b con |J| = 1.466, 0.886 y 0.830; en c
  con κ̂ = 2.115, 0.864 y 0.783. Además, crece la parte sin resolver.
- **Con la escala,** el primer cruce también se adelanta: en b con δ₀ = 0.003, de 0.886 (|J| = 1.466) a 0.354
  (|J| = 2.712).

**Lectura a posteriori, sin letra.**
- **El hueco de la rejilla.** La rejilla congelada no tiene puntos entre la mayor escala que no cruza y la menor que
  cruza:
  - en b, |J| = 1.257 y 1.466;
  - en c, κ̂ = 1.648 y 2.115 (δ₀ = 0.003 y 0.01), y 1.284 y 1.648 (δ₀ = 0.0554).
- **Lo que no se puede decir.** Con esta rejilla no se puede saber si una escala intermedia cruzaría en la ventana en los
  tres δ₀.
- **Dos medidas, sin conclusión.** Con la misma escala, el primer cruce se separa entre δ₀ = 0.003 y 0.01 en 0.056 (b)
  y 0.081 (c). El tramo de la ventana que el reloj recorre, de 0.95 a 0.999, mide 0.049.

## 5. La E8-D: S = 1 frente a S = 1.001

**Lo que esta corrida no puede medir.** Ninguna trayectoria llega a S = 1.
- Las 160 que terminan el descenso se detienen entre S = 0.999000 y 0.999019, es decir, en S = 1 − ΔS más el último
  paso.
- Las 46 que agotan los pasos (b) se detienen entre 0.758 y 0.9989, y las 22 divergentes (c), antes de 0.876.
- N1 y N3 dan «fuera del recorrido» en S = 1 y en S = 1.001 en las 228 configuraciones, todas reproducidas.

Con este instrumento, la pregunta de la E8-D no tiene respuesta: el reloj no llega a ninguno de los dos valores.

**En los cruces medidos (N3).** En el primer cruce de las configuraciones resueltas, dθ/dS vale entre 0.75 y 1.38 en b,
y entre 0.39 y 0.45 en c. En las no resueltas de b llega a 25. La pendiente de cada rigidez es dK/dS = (dK/dθ)·dθ/dS,
con dK/dθ = −2 (B), −4 (β = 1), −√2 (Basal) y 0 (β = −1):

| Forma | dK/dS, b resueltas | dK/dS, c resueltas |
|---|---|---|
| B | −2.75 a −1.50 | −0.89 a −0.78 |
| β = 1 | −5.50 a −3.00 | −1.78 a −1.56 |
| Basal | −1.95 a −1.06 | −0.63 a −0.55 |
| β = −1 | 0 en primer orden: K = cos³ 2θ empieza en orden cúbico | 0 |

**Lectura a posteriori, sin letra.** La fórmula es la que el documento del 18-dic dejó escrita para la E8-D
(`docs/h_bridge_001h_e8ab_rigidez_y_degenerado_2026-12-18.md`, §5): con K ≈ κ_S·(S − S*), a 0.001 del cruce la velocidad
local es c/√(0.001·|κ_S|).
- **Con las pendientes medidas,** el factor vale:
  - con B, entre 19 y 26 (b) y entre 33 y 36 (c);
  - con β = 1, entre 13 y 25;
  - con el Basal, entre 23 y 43.
- **Para que valiera 1** haría falta |κ_S| = 1000, es decir dθ/dS = 500 con B. Con B, c/√|K| solo vale c en K = −1, que es
  θ = π/2.
- **Con β = −1** la fórmula lineal no se aplica.
- **Lo que no dice.** Esto no decide la E8-D: los cruces medidos están entre S = 0.35 y 0.89, no en S = 1, y no se impone
  ninguna interpretación de S = 1 ni de S = 1.001.

## 5b. La cobertura efectiva del reloj (acta de continuación, §1)

**Lo que pide el acta de continuación del autor** (`docs/decisiones_autor_2026-12-19_continuacion.md`, §1): «Separa los
problemas de convergencia numérica del problema de cobertura del reloj. Comprueba que las trayectorias dinámicas puedan
investigar realmente la región de $S=1$ y $S=1,001$.»

**Qué es S en el reloj** (`core/s_clock.py`).
- **La definición.** Con los acoplos fijos, que es el modo de T-CONV-2, el reloj es f = (V_fv − V)/T₀, la fracción
  descargada (`clock_of`). Es el índice entrópico ∫Σ̇ dσ/T₀ de un descenso de gradiente, con la normalización declarada
  S = 1 ⟺ descarga completa.
- **El límite.** f ≤ 1 en todos los brazos, porque V no baja del vacío verdadero.
- **La parada.** El descenso se detiene en f = 1 − ε_res, con ε_res = ΔS = 10⁻³.
- **Más allá.** S = 1.000 (V3D) y S = 1.001 (Florencia) los coloca después el reloj con cuantos declarados
  (`DECLARED_FORMS["confirmation_quanta"]`); la dinámica no llega a ellos. Tras Florencia, S deja de medir la descarga, y
  su unidad posterior es un hueco declarado (`S_post_unit`).

**La cobertura medida.**
- **Las 160 trayectorias que terminan** se detienen entre S = 0.999000 y 0.999019. Es el máximo que da la revisión,
  0.999019.
- **Las que no terminan.** Las 46 que agotan los pasos se detienen antes, y las 22 divergentes no dan un S físico.
- **La ventana.** De S ∈ [0.95, 1.05], las trayectorias recorren como mucho [0.95, 0.999], el 49 % de su anchura. Ninguna
  trayectoria pasa por S = 1 ni por S = 1.001.

**Dos problemas distintos.**
- **Convergencia numérica.** Las 73 configuraciones sin resolver están en los acoplos fuertes. Las escalas sin resolver
  en los tres δ₀ son 13 en el brazo b (|J| desde 3.16228) y 6 en el c (κ̂ desde 5.74029), las cifras de la revisión.
- **Cobertura.** Aunque se resolvieran las 73, con este reloj ninguna trayectoria llegaría a S = 1.001, porque f ≤ 1.
  Reducir ε_res acerca la parada a 1, pero no la lleva más allá.

**Lo que no cambia.** La ventana y las reglas congeladas no cambian: el INDETERMINADO se mantiene. Cualquier reloj que
continúe más allá de la descarga cambiaría el significado de S y es una decisión del autor. Es la segunda ronda
T-CONV-2-R2, posterior y no ciega.

## 6. Robustez numérica

**La puerta de resolución** (días 16, 17 y 18):

| Brazo | Sin cruce estable | Estable con h/2 | Estable con h/4 | Corrida refinada inválida |
|---|---|---|---|---|
| a | 78 | 0 | 0 | 0 |
| b | 19 | 2 | 6 | 48 |
| c | 42 | 2 | 6 | 25 |

Ninguna configuración se «recupera con h/4», así que todas las filas son las del paso h.

**Por qué fallan las 73.**
- **En b,** 46 agotan `max_steps` con h y con cada paso refinado; con h fallan también el balance de trabajo. Otras 2
  alcanzan el residuo, pero la identidad de la Monotonía queda por encima de 1e-6.
- **En c:**
  - 22 divergen (|Φ|² > 10⁶·ρ₊);
  - 2, con κ̂ = 0.05 y 0.064 en δ₀ = 0.0554, terminan con la identidad a 3e-6 y 4e-6, por encima de 1e-6;
  - 1 (κ̂ = 5.74, δ₀ = 0.003) es válida con h y h/2, pero no termina con h/4.

**Otras comprobaciones.**
- **Detectores.** El detector por muestras y el independiente (signo de χ) coinciden en las 228 configuraciones.
- **Cruces entre muestras.** Ninguna configuración tiene apariciones ni desapariciones de cruces entre pasos, ni la
  sensibilidad «mismo lado, cerca del borde».
- **Reproducción para N1 y N3.** Las 228 configuraciones se rehicieron con su paso adoptado (h en todas), en 30 minutos.
  Todas dieron, bit a bit, la misma extracción que la fila guardada: cruces, θ, tensiones, identidad y diagnósticos.
  Ninguna se queda sin N1 ni N3.
- **La comprobación con integradores adaptativos,** previa a congelar, se hizo en el reloj por defecto
  (`pre_freeze_integrator_check.json`). Los acoplos fuertes de b y c, que son la parte sin resolver, no se comprobaron
  así.

## 7. Lo que esto no decide y limitaciones

- **No es una C ni una B.** El INDETERMINADO no dice que ninguna ruta cruce en la ventana. Dice que la parte de la
  rejilla con acoplos fuertes no se resolvió con el instrumento congelado. Las celdas resueltas no cruzan en la ventana.
- **Una ronda nueva** que resolviera esas celdas (más pasos, otro integrador) sería un protocolo distinto. Al haberse
  visto ya estos resultados, quedaría declarada como no ciega. No se hace sin el autor.
- **El reloj del descenso se detiene en S = 1 − ΔS = 0.999** (`eps_res = C.DELTA_S`). La ventana [0.95, 1.05] solo se
  recorre hasta 0.999, y S = 1 y S = 1.001 quedan fuera de todas las trayectorias (§5 y §5b). El reloj, la fracción
  descargada, no pasa de 1 por construcción.
- **El brazo a** lleva su marca: su letra queda «pendiente de D-4».
- **Revisión no independiente.** La revisión entre sesiones no es independiente de modelo (manual v0.7, §10).

## 8. Diff propuesto de estados (`scripts/update_hypotheses.py`)

Ningún cambio de estado. Según el registro, solo una A cambia estados de H-CONV-1. Con el descriptor de T-CONV-2 al día
(kind preinscrito, results_dir y prereg_sha256), la propuesta es:

```
H-CONV-1 ← T-CONV-2 = INDETERMINADO (results/2026-12-02_crossing_routes): sin cambio de estado (solo history)
H-CASC-1 ← R6-ronda-1 = INDETERMINADO (results/2026-11-13_enabling_cascade): sin cambio de estado (solo history)
H-CASC-1 ← R6-ronda-2 = A (results/2026-11-13_enabling_cascade_round2): sin cambio de estado (solo history)
H-FLOR-1 ← T-CONV-2 = INDETERMINADO (results/2026-12-02_crossing_routes): sin cambio de estado (solo history)
```

## 9. Decisiones pendientes del autor

- **Qué hacer con el INDETERMINADO.** ¿Dejarlo así, o una ronda nueva no ciega para la parte de la rejilla con acoplos
  fuertes (con más pasos o un integrador adaptativo)?
- **La D-3.** No se activa con un INDETERMINADO. Si ninguna ruta cruza, ¿la Prop. 3.5 pasa a «se acerca con residuo» o
  a definición (θ_imp)? Lo que hay: ninguna configuración resuelta cruza en la ventana.
- **La D-4,** para la letra del brazo a.
