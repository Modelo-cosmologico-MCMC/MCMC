# Control nulo de memoria intrínseca (T-ORIG-3a / H3): experimento sin letra

**Qué es.** Un banco sintético del paquete del Consejo del 5-dic-2026 (expediente H-REPO-007, banco H-ORIG-REG-001),
importado por el punto 6 de la orden de continuación (`docs/orden_continuacion_2026-12-05.md`):

> 6. Importar **como experimento nuevo, sin letra**, el control adjunto `src/intrinsic_memory.py` y su suite, separado del canon y del instrumento oficial. Su `σ` es auxiliar; no genera soporte espacial, tiempo físico ni energía primordial.

**Estado.**

- **Sin letra.** No tiene preinscripción ni análisis, ni fila en el registro de afirmaciones.
- **Enlazado a H-ORIG-T3-001.** El autor pidió el 5-dic «enlaza la memoria intrínseca». Va en
  `docs/hypotheses_registry.yaml` como prueba `T-ORIG-3a-control-nulo`, sin dimensiones ni efectos de letra, con una
  nota que resume lo que muestra y lo que no. Un test (`tests/test_intrinsic_memory.py`) lo comprueba.
- **Fuera del canon.** Su despiece en N modos es un supuesto de modelización: no es una geometría ni una derivación
  de los modos q_k.
- **Qué afirma.** Es una comprobación interna (E8) de un modelo auxiliar, con ħ = 1 auxiliar.

**Procedencia.** `PROCEDENCIA.json` lista el sha256 del paquete y de cada fichero, y qué cambió al importarlo: una línea
en blanco en el módulo y la importación en la suite. Las cifras no cambian.

## El modelo

- **Sistema.** Un modo central de dos estados (sustituto interno de Mp/Ep) más N modos internos de memoria, en un
  sistema cerrado de dimensión 2·2^N.
- **Estado inicial y generador.** El estado inicial es |Ψ₀⟩ = |+⟩_s ⊗ |+⟩^⊗N y el generador
  H = −ηZ_s + g·Z_s·Σ_k Z_k.
- **Escalas.** η = ē·δ₀³ retiene el escalado del Basal y g = ḡ·δ₀³ es un supuesto auxiliar no derivado (aquí ē = ḡ = 1).
  Con δ₀ = 0 los dos se anulan.
- **El intercambio.** R = X_s ⊗ I actúa solo sobre el modo central. Es una de varias extensiones posibles de R al sistema
  completo, y no la canónica.
- **σ.** Es un parámetro de orden, no un tiempo físico.

Al trazar la memoria queda ρ_s(σ) = ½·[[1, e^{2iησ}·D_N], [e^{−2iησ}·D_N, 1]], con D_N = cos^N(2gσ).

## Lo que comprueba (en este modelo y nada más)

| hecho | dónde |
|---|---|
| Con δ₀ = 0 el estado es estacionario para todo σ y todo N | suite del paquete; control `MEM/perfecto-estacionario` |
| La coherencia reducida es cos^N(2gσ). Se atenúa con N, pero vuelve exactamente a 1 en σ = π/(2g) para todo N finito, y la entropía reducida no es monótona | suite; `MEM/modos-de-memoria`, `MEM/recurrencia-exacta` |
| El estado global sigue puro. La pérdida de coherencia de un subsistema no es producción de entropía global | suite |
| El desfase diagonal deja ⟨Z_s⟩ = 0: no orienta una Unidad Dual equilibrada | suite; `MEM/orientacion-nula` |
| Con un término no conmutante −ΔX_s y N = 0, ⟨Z_s⟩ = Δη/(Δ² + η²)·(1 − cos 2Ωσ), con Ω = √(Δ² + η²). Es positiva si Δη > 0, pero oscila: no es una orientación irreversible | suite; `MEM/orientacion-con-mezcla` |
| B_ME = ½‖[H, R]\|Ψ₀⟩‖ = √(η² + N·g²), con H y R construidos factor a factor | `MEM/norma-del-conmutador` (añadido aquí) |
| El defecto de intercambio global es √(1 − cos²2ησ·cos^{2N}2gσ) ≈ 2σ·√(η² + N·g²), y el reducido \|sin 2ησ\|·\|cos 2gσ\|^N ≈ 2\|η\|σ. Con η = 0 y g ≠ 0, la traza parcial esconde un defecto global | suite; `MEM/defecto-global-oculto` y la forma cerrada (añadidos aquí) |
| La evolución cerrada del módulo coincide con exp(−iσH)\|Ψ₀⟩ para el H construido factor a factor (N ≤ 4) | añadido aquí |

**Los ocho controles.** Están en `memory_controls.py` y siguen la regla del registro de controles: cada uno pasa con el
módulo, lo llama de verdad y falla con cada uno de sus mutantes. Los tres primeros son los «controles dirigidos» del
informe del Consejo, con la implementación mutada en lugar de los argumentos. No entran en `validation/controls.py`,
porque el experimento queda fuera del canon.

## Lo que no afirma

- **Nada físico.** σ no es tiempo físico, N no cuenta lugares del espacio, y ningún operador de incidencia está
  definido: no se genera ningún soporte 0D, ninguna historia irreversible y ninguna energía primordial.
- **Solo una clase restringida.** El banco descarta, dentro de este modelo, el desfase diagonal puro como mecanismo
  suficiente de un registro persistente (sus pérdidas vuelven) y de una orientación (no mueve las poblaciones). No
  descarta la imperfección primordial ni el MCMC en general (lectura del informe del Consejo, §A.4 y §G).
- **El resultado depende de la elección de R.** Con R solo sobre el modo central, otra acción de R sobre los modos de
  memoria cambiaría la parte impar de H. Es la objeción III del informe, y la lectura queda condicionada a ella.

## Puertas para un candidato H3 de memoria interna

Texto literal de la orden de continuación del 5-dic. Valen para un **candidato** futuro; este control nulo no es ese
candidato, sino su control. Que R actúe sobre todos los modos internos, por ejemplo, no se cumple aquí: su R solo actúa
sobre el modo central.

- Mantener caso perfecto estacionario y δ0>0 diferenciable sin parámetro temporal físico.
- Definir de manera completa la involución dual R sobre todos los modos internos, no solamente el modo central.
- Separar la norma del conmutador global `B_ME`, el defecto reducido `I_R` y la orientación firmada `⟨Z⟩`.
- Testar retornos de coherencia y entropía reducida, no sólo la pérdida inicial.
- Generar registro interno y correlación de historias desde la dinámica y no desde un vector etiquetado «0D».
- No asignar una nueva letra ni congelar nada hasta tener un protocolo anterior a la corrida correspondiente.

## Cómo se corre

    pytest tests/test_intrinsic_memory.py              # la suite del paquete (56 casos) y los añadidos
    python scripts/run_intrinsic_memory.py             # regenera las cifras y las compara con el JSON publicado
    python scripts/run_intrinsic_memory.py --write     # además lo sobrescribe

El JSON publicado es `results/2026-12-05_memoria_intrinseca/memory_mode_exploratory.json`, copiado tal cual del paquete.
