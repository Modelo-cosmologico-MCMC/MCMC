# R8 — la puerta del CMB comprimido: el fallo, las alternativas y la elegida (R8-B)

Lo pidió el punto 2 de la orden de continuación del 5-dic (`docs/orden_continuacion_2026-12-05.md`). Nada de este
directorio cambia la comprobación publicada, y nada lee un dato observado.

**Decisión del autor (5-dic): R8-B.** Las frases literales están en `docs/seleccion_tecnica_r8_b_2026-12-05.md`:
«Procede con la opción R8 B» y, a Claude Code, «Vuelve a realizarlo y procede con la opción r8B». El factor de primer
orden ya está en el instrumento (`cosmology/ecv_mcv_inference.py`, `cmb_first_order_factor`). El borrador de R8 se
regeneró con un sha256 nuevo, el autor lo aprobó el 6-dic y la preinscripción quedó congelada, sin contrastar nada con
datos. R8-A y R8-C quedan descritas abajo como las alternativas que no se eligieron.

## El fallo, tal como está

- **La comprobación.** `../cmb_compression_vs_camb.json` (sha256 `6bf37ab915ea6ffacc6cbd60b80a622c67b22b2b282c6255853e783be3b8ceb8`):
  CAMB 2.0.5 y 33 puntos (27 ΛCDM a ±3σ del ancla en ω_m, ω_b y h, y 6 w0waCDM).
- **El resultado.** La tolerancia, declarada antes de mirar, es de 0.1σ en la variación del desajuste código/CAMB
  respecto del ancla. El peor punto da |Δl_A| = 0.101794804459σ, por encima de ella en 0.001794804459σ, así que
  **`pass = false`**.
- **Lo que no se toca.** El umbral no cambia y la puerta no se marca como superada.
- **El borrador.** Cuando se prepararon las alternativas, el de R8 (sha256
  `2b9beebdbcecfdbfba78441dbf124e2aeb0a8646e34c799cd2a7b8e756062522`) citaba esa comprobación con su `pass = false`.
  El borrador nuevo, con R8-B, la sigue citando igual y cita además la de R8-B.
- **De dónde viene el desajuste.** De ω_b (±0.09σ a ±3σ) y algo de ω_m (±0.01σ). La expansión tardía y h no lo mueven
  (≤ 0.001σ).

## Las alternativas

Cada una estaba identificada por los sha256 de lo que se aprobaría. El autor eligió R8-B.

### R8-A — aceptar la desviación documentada (no elegida)

- **Qué se habría aprobado.** El borrador anterior tal cual (sha256 `2b9beebd…`), con la comprobación publicada en
  `pass = false`.
- **El *waiver*.** Va explícito en la aprobación (`docs/aprobacion_autor_r8.md`). No cambia ni el código ni el borrador.
- **Impacto esperado.** `impacto_sintetico.json` (sha256 `3446fcb4dd39a5930758efc5254ed038449f39c008c357f94fef4241e0560925`;
  guion `scripts/impact_cmb_compression_synthetic.py`). Son 100 conjuntos sintéticos de Q0: 20 semillas y ω_b de la
  verdad en el ancla y a ±2σ y ±3σ de su prior, con el CMB de R8-B. Cada uno se analiza con la compresión publicada y
  con la de R8-B.
  - T del contacto, χ²(Q0) − χ²(Tc+E2): cambia como mucho 0.0052.
  - T del w0waCDM: cambia como mucho 0.020.
  - El mejor ajuste se mueve menos de 7·10⁻⁵ en Ω_m y h y de 1.1·10⁻⁶ en ω_b.
  - En esos ensayos, la elección de la compresión no movería la letra. No lo demuestra para los datos reales, y el
    diseño es el sintético del ensayo de R8 (120 supernovas).
- **Nueva puerta de aceptación.** Si el autor quiere una, la elige él. Cualquiera se declara después de ver la
  comprobación publicada y así debe constar. Un ejemplo: «|ΔT| < 0.1 entre las dos compresiones en el ensayo sintético
  declarado aquí».
- **Datos no consultados.** Ninguno: ni BAO, ni supernovas, ni el CMB observado, ni fσ8.

### R8-B — corregir la compresión con un primer orden en ω_b y ω_m (elegida el 5-dic)

- **La corrección.** `cmb_first_order_vs_camb.json` (sha256 `4ca7756e3b0a62acec5ad7d5b22690a3ec82e8e33e890b6de75771d200385b66`;
  guion `scripts/check_cmb_first_order_camb.py`):

      l_A ← k_l·[1 + a_b·(ω_b − ω_b,ancla) + a_m·(ω_m − ω_m,ancla)]·l_A,código

  con a_b = 0.0595548 y a_m = 0.000814305, ajustados a los 27 puntos ΛCDM publicados. R no se toca.
- **La validación.** Se declaró antes de calcular los puntos nuevos, con la misma tolerancia de 0.1σ. Son 74 puntos
  que no entran en el ajuste: 64 de Halton en ±3σ de (ω_m, ω_b, h) y los 5 pares w0waCDM distintos de ΛCDM en las
  esquinas ±3σ de (ω_b, ω_m).
  - *Corrección del diseño.* La primera versión llevaba también (w0, wa) = (−1, 0), y en esas esquinas dos puntos
    repetían puntos del entrenamiento. Un test lo detectó y se quitaron sin tocar la tolerancia. Con ellos, 76 puntos,
    el resultado era el mismo (consta en el JSON, `validation_design_correction`).
  - Con la corrección: máx |Δl_A| = 0.0020σ y máx |ΔR| = 0.0004σ, así que **pasa**.
  - Sin ella, en los mismos puntos: 0.1020σ.
  - En las esquinas a ±4σ, sin puerta: 0.0030σ.
- **Qué exige.** Cambia el instrumento (`cosmology/ecv_mcv_inference.py`, fichero del protocolo), así que regenera el
  borrador de R8 con un sha256 nuevo, que el autor aprobó el 6-dic. **Hecho en la PR #79**:
  - el factor se aplica en `theory_blocks` a la materia temprana ω_m,early, la que ve el CMB;
  - un test exige que el instrumento reproduzca a 1e-12 la l_A comparada con CAMB en los 115 puntos;
  - el control `R8B/first-order-lA` falla con sus tres mutantes: sin el factor, con la materia de hoy y con el signo de
    a_b invertido.
- **Su alcance.** Es consistencia numérica con CAMB, con sus mismos supuestos de fondo, en ±3σ de (ω_m, ω_b, h)
  alrededor del ancla; no es una validación cosmológica independiente. Fuera de ese dominio el factor extrapola.
- **Lo que no cambia.** La comprobación publicada sigue en `pass = false`. R8-B añade una comprobación nueva y no la
  sustituye.

### R8-C — una verosimilitud del CMB de mayor fidelidad (no elegida)

Sería una sensibilidad sin letra que no cambia letras a posteriori. No está preparada: el repositorio no tiene ninguna
verosimilitud de Planck sin comprimir ni sus datos.

## La aprobación, la congelación y la corrida (6-dic)

- **La aprobación.** El autor aprobó el borrador con R8-B citando su sha256 en `docs/aprobacion_autor_r8.md`:
  «Apruebo el borrador de R8 con sha256 0b18178ab8d40ba872e45525a961ccfbb614656d21d209e5108474f83fddc67d para
  congelarlo».
- **La preinscripción.** Queda congelada en `../preregistration.json` (sha256
  `850d62eebaa62efdc918cc4826aeaa07d647bb072c60a8761d0c477307086928`) y `../preregistration.md`.
- **La corrida.** Se hizo después de congelar, con el consentimiento literal del autor
  (`docs/consentimiento_autor_corrida_r8.md`), y con el CMB comprimido de R8-B. Las corridas están en `../runs/` y el
  análisis, en `../analysis.json` y `../analysis.md`: letra C del contacto.

**El guion de impacto.** `scripts/impact_cmb_compression_synthetic.py` se adaptó al instrumento con R8-B: la compresión
publicada se obtiene ahora fijando el factor a 1. Recalculado así, reproduce el JSON publicado salvo 2·10⁻¹⁰ en T, que
se deben al orden de las multiplicaciones. El JSON publicado no se reescribe.
