# R8-B — el CMB comprimido con un factor de l_A de primer orden, frente a CAMB

Alternativa preparada para la decisión del autor (orden de continuación del 5-dic, punto 2). CAMB 2.0.5, mismos supuestos que la comprobación publicada. sha256 del JSON: `4ca7756e3b0a62acec5ad7d5b22690a3ec82e8e33e890b6de75771d200385b66`.

**La comprobación publicada no cambia.** `results/2026-11-14_ecv_mcv_conversion/cmb_compression_vs_camb.json` (sha256 `6bf37ab915ea6ffacc6cbd60b80a622c67b22b2b282c6255853e783be3b8ceb8`): tolerancia 0.1σ, máx |Δl_A| = 0.1018σ → pass = false.

**La corrección.** l_A ← k_l·[1 + a_b·(ω_b − ω_b,ancla) + a_m·(ω_m − ω_m,ancla)]·l_A,código; R sin tocar, con a_b = 0.0595548 y a_m = 0.000814305 (mínimos cuadrados sobre los 27 puntos ΛCDM publicados).

**Validación en puntos nuevos** (V1 y V2, 74 puntos; diseño y tolerancia declarados antes de calcularlos, y V2 corregido después para quitar dos puntos que repetían el entrenamiento, ver validation_design_correction): máx |ΔR| = 0.0004σ y máx |Δl_A| = 0.0020σ con la corrección (sin ella, 0.1020σ) → **pasa** la tolerancia de 0.1σ.

| conjunto | puntos | máx \|ΔR\| [σ] | máx \|Δl_A\| publicada [σ] | máx \|Δl_A\| primer orden [σ] |
|---|---|---|---|---|
| training_33 | 33 | 0.0004 | 0.1018 | 0.0019 |
| V1 | 64 | 0.0003 | 0.0908 | 0.0018 |
| V2 | 10 | 0.0004 | 0.1020 | 0.0020 |
| extrapolation_4sigma | 8 | 0.0005 | 0.1364 | 0.0030 |

V1 y V2 llevan la puerta; las esquinas a ±4σ son extrapolación y los 33 publicados, el entrenamiento: sin puerta.

Comprobación interna (E8): no lee ningún dato observado. Adoptar R8-B cambia el instrumento (cosmology/ecv_mcv_inference.py) y por tanto el borrador de R8 y su sha256, que el autor tendría que aprobar de nuevo.
