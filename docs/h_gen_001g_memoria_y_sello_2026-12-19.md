# H-GEN-001G, continuación: memoria, reloj S, límites y sello (19-dic-2026, tarde)

**Expediente.** H-GEN-001G, «Saturación y apertura dimensional». Amplía #99 (`docs/h_gen_001g_saturacion_2026-12-19.md`)
como pide el acta de continuación del autor del 19-dic, §5 y §8 (`docs/decisiones_autor_2026-12-19_continuacion.md`).
- **Naturaleza.** Realización auxiliar y comprobación interna (E8), sin datos, con parámetros ilustrativos.
- **Separación.** Va aparte de T-CASC-1. La definición de S no cambia (acta, §5: «No cambies la definición de S sin
  consultarme»).
- **Código.** `core/saturation_memory.py`, que usa el modelo de #99 sin cambiar su dinámica. En
  `core/saturation_opening.py` cambia solo el diagnóstico (§2). Tests en `tests/test_saturation_memory.py`, con mutantes.

## 1. La fuente puede apagarse antes de la apertura

**Las cifras de la revisión se reproducen exactamente.**

| τ_off | T_max | Apertura | Con la fuente | S en el apagado | S en la apertura |
|---|---|---|---|---|---|
| 4.5 | 0.7146 | no se abre | — | 0.150 | — |
| 5.5 | 1.5532 | τ = 14.18 | apagada desde hace 8.68 | 0.183 | 0.183 |
| 6.0 | 2.0256 | τ = 10.30 | apagada desde hace 4.30 | 0.200 | 0.200 |
| 7.0 | 3.0058 | τ = 8.45 | apagada desde hace 1.45 | 0.233 | 0.233 |
| 9.0 | 5.0003 | τ = 8.13 | activa | 0.300 | 0.271 |

**Lo que cambia de #99.** #99 decía que la apertura por saturación «necesita que la fuente central siga activa después de
saturar». No es así:
- **Lo que hace falta.** La fuente tiene que seguir activa hasta que la tensión residual pase el umbral μ₀²/g.
- **Lo que pasa después.** Si nada la reabsorbe, la libertad se abre aunque la fuente se haya apagado.

**Las cuatro cosas que el acta pide distinguir:**
- **La fuente activa** (J > 0) solo hace falta para generar el presupuesto.
- **El presupuesto acumulado** es S, la fracción entregada.
- **La tensión residual** es T. La libertad se abre si T pasa del umbral.
- **La memoria** es la tensión que queda guardada tras el apagado. La reabsorción r la borra:

| τ_off | r = 0 | r = 0.1 | r = 0.5 |
|---|---|---|---|
| 5.5 | se abre tras el apagado | no se abre | no se abre |
| 6.0 | se abre tras el apagado | no se abre | no se abre |
| 7.0 | se abre tras el apagado | se abre tras el apagado (τ = 9.8) | no se abre |
| 9.0 | se abre con la fuente | se abre con la fuente | no se abre |

Lo que abre la libertad después del apagado es la tensión guardada, no la fuente.

## 2. El reloj S se detiene

**Lo que pasa.** S = ∫J dτ/E_tot es la fracción del presupuesto entregada, y no avanza cuando J = 0. Mientras tanto, q
sigue evolucionando.
- **En S.** La apertura cae en el S del apagado: con τ_off = 6, en S = 0.200, igual que el apagado, aunque ocurre 4.3
  unidades de τ después.
- **El fallo del diagnóstico.** El diagnóstico de #99 calculaba dL/dS como gradiente(L)/gradiente(S). En esos casos
  dividía por cero: daba nan con un aviso de numpy («invalid value encountered in scalar divide»).

**La corrección** (`core/saturation_opening.py`, `diagnose`):
- publica dL/dτ, dc/dτ y dS/dτ;
- deja dL/dS y dc/dS sin definir (None) cuando dS/dτ = 0;
- marca «S_frozen» y si la fuente estaba activa.

La dinámica no cambia.

**Lo que implica para el modelo (sin cambiar S).** Si S tiene que ordenar toda la evolución pregeométrica, una
reorganización interna con S constante es un problema. En este modelo auxiliar, el orden lo da τ, que es solo un parámetro
auxiliar y no se identifica con el tiempo físico. Las dos salidas que la revisión propone cambian el significado de S:
- ampliar la definición de S para que cuente también la reorganización de la tensión guardada;
- mantener S como medida parcial y definir un orden interno más general.

Ninguna se adopta aquí. Es una decisión del autor.

## 3. Los límites no emergen sin una escala

**Lo que pide el acta.** «Estudia también si pueden emerger los límites de extensión y propagación sin imponer
previamente sus valores máximos.»

**Lo que se hace.**
- **Sin capacidades** no hay saturación ni apertura: es el control «sin_saturacion» de #99.
- **Variante sin máximos** (`simulate_cost_growth`). El coste de crecer aumenta con lo ya creado:
  dL/dτ = a·J/(1 + L/ℓ)^n y dc/dτ = b·J/(1 + c/ℓ)^n, sin L_max ni c_max.

| ℓ | S de la apertura | L en la apertura | c en la apertura |
|---|---|---|---|
| 0.5 | 0.145 | 0.71 | 0.48 |
| 1 | 0.170 | 1.05 | 0.69 |
| 2 | 0.206 | 1.56 | 0.98 |
| 4 | 0.257 | 2.29 | 1.39 |
| → ∞ | no se abre | — | — |

**Resultado adverso.** La saturación aparece de forma gradual y la libertad se abre, pero el S de la apertura lo fija la
escala ℓ.
- **Lo que significa.** El máximo impuesto se sustituye por otra escala; no se deriva.
- **La velocidad.** Tampoco emerge una velocidad máxima universal: c en la apertura depende de ℓ.
- **Por qué en #99 L y c saturan a la vez.** Allí las tasas normalizadas son iguales, a/L_max = b/c_max = 0.25.

## 4. El sello: apertura transitoria, estable y sellada

**Lo que pide el acta (§8).** «Desarrolla un mecanismo de irreversibilidad que permita distinguir una apertura
transitoria, una apertura estable y una dimensión sellada. Incluye pruebas de inversión, perturbación, retirada de la
fuente y conservación energética.»

**El mecanismo** (`simulate_seal`). Una variable de sellado σ ∈ [0, 1] crece mientras la libertad está abierta:
- **Su ritmo.** dσ/dτ = k_s·q²·(1 − σ).
- **Su efecto.** Estabiliza el estado abierto: μ² = μ₀² − g·T − g_s·σ.
- **Su coste.** Sale de la tensión residual a ritmo c_s·dσ/dτ y queda como energía de sello.

**El protocolo** (`classify`):
1. la libertad se abre;
2. la fuente se retira en τ = 12;
3. desde τ = 20 se reabsorbe la tensión (inversión);
4. en τ = 40, q se perturba al 10 % de su valor.

| Caso | Desenlace | Qué pasa |
|---|---|---|
| r = 0.3, sin sello | transitoria | se cierra al decaer la tensión, antes de la inversión |
| r = 0, sin sello (supercrítica o subcrítica) | estable | sigue abierta mientras hay tensión; se cierra al reabsorberla |
| Sello débil, g_s = 0.5 < μ₀² | estable | el sello no basta para sostenerla sin tensión |
| Sello, g_s = 2 > μ₀² (también con r = 0.3) | sellada | sigue abierta con la tensión reabsorbida y vuelve tras la perturbación |

**Conservación.** En todos los casos el presupuesto cierra a 10⁻¹³:
∫J = κ·L + E_s + ε_c·c + T + ∫r·T + ∫γ·q²·T + E_sello. Sin la energía del sello no cierra: le falta c_s·σ.

**Lo que no se deduce.** El sello es un mecanismo postulado, con dos números elegidos (g_s y c_s). Muestra qué hace falta
para que una apertura sea irreversible, pero no deriva ese sello de la dinámica.

## 4b. El reservorio (acta, §8)

**Lo que pide el acta.** «Investiga si la energía sellada durante la constitución dimensional puede proporcionar las
condiciones iniciales del reservorio cosmológico posterior. No identifiques automáticamente los destinos energéticos
primordiales con las componentes cosmológicas actuales.»

**Lo que da el modelo.** El reparto del presupuesto al final (τ = 30, presupuesto entregado 30):

| Caso | Extensión κ·L | Sellada E_s | Propagación ε_c·c | Tensión T | Sello | Fracción sellada |
|---|---|---|---|---|---|---|
| Referencia (se abre) | 2.0 | 1.0 | 1.0 | 26.0 | — | 3.3 % |
| Con sello (se abre y se sella) | 2.0 | 1.0 | 1.0 | 25.5 | 0.5 | 5.0 % |
| Sellado del exceso, σ_s = 2 (no se abre) | 2.0 | 26.5 | 1.0 | 0.5 | — | 88 % |

**Lectura, sin identificar componentes.**
- **El mayor depósito no es el sellado.** Con estos parámetros es la tensión residual: la libertad nueva no toma energía
  (γ = 0).
- **Sellar y abrir compiten.** Un reservorio sellado grande (σ_s = 2) impide la apertura: es el control 3 de #99. Para que
  el reservorio y la apertura convivan, el sellado del exceso no puede llevarse la tensión que abre la libertad.
- **Las fracciones dependen de parámetros ilustrativos** (ρ_s, σ_s, c_s).

**Lo que faltaría para una condición inicial cosmológica**, ρ_res(S_BB) = η_res·E_sell/V_BB, con ρ_res = ρ_E + ρ_M:
- **E_sell en unidades físicas.** El modelo es adimensional, y la unidad después de Florencia es un hueco declarado
  (`diccionario-unidad-S-post-florencia`).
- **El volumen del empalme, V_BB.** El régimen pregeométrico no lo define.
- **La fracción que se conserva, η_res,** y el mecanismo del paso.

Sin esos tres datos, el modelo no fija ninguna condición inicial: solo da fracciones del presupuesto. Es la misma
conclusión que el §3 de `docs/ecv_mcv_regimenes_2026-12-19.md`.

## 5. Lo que no se hace y limitaciones

- **Sin cambio de S.** El reloj S de #99 no se redefine (§2).
- **Parámetros ilustrativos.** No se derivan μ₀², g, ℓ, el sello ni el reparto de la energía.
- **Sin relación con T-CASC-1, R6 ni ningún dato.**

## 6. Estado de evidencia por dimensiones

| Dimensión | Estado |
|---|---|
| Ontología | Fuente, presupuesto, tensión y memoria, separados; el papel de S, pendiente del autor |
| Matemática | Las aperturas tras el apagado, la memoria, el presupuesto y los tres desenlaces, comprobados en el modelo |
| Física | Los límites y el sello no se derivan: los límites necesitan una escala y el sello es postulado |
| Computación | 6 tests con mutantes |
| Empiria | No aplica |

## 7. Decisiones pendientes del autor

- **El reloj S.** ¿Ampliar S para que cuente la reorganización de la tensión guardada, o mantenerlo como medida parcial
  con otro orden interno?
- **El sello.** ¿Qué en el MCMC haría el papel de σ, la estabilización del estado abierto? El acta habla de «dimensión
  sellada».
- **Los límites.** ¿De dónde sale la escala que fija la saturación (L_max o ℓ) y la de c?
