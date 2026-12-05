# Selección técnica R8-B — 5 de diciembre de 2026

**Texto literal del autor:** «Procede con la opción R8 B».

**Confirmación literal del autor a Claude Code (5-dic-2026):** «Vuelve a realizarlo y procede con la opción r8B».

**Custodia de las dos frases.**

- **La primera** la registró la sesión que abrió la PR #79, y aquí se conserva tal cual. Respondía a la pregunta final
  del informe del Consejo H-REPO-008: «¿Apruebas elegir R8-B para preparar ese nuevo borrador, sin congelarlo ni
  ejecutar todavía R8?».
- **La segunda** la escribió el autor en la sesión de Claude Code, junto con ese informe, después de la revisión de la
  PR #79.
- **Qué es del autor.** Solo las dos frases entre comillas. El alcance, las exclusiones y la base documental que siguen
  los redactaron las sesiones que prepararon el borrador: reflejan la pregunta que el autor contestó, pero no son
  palabras suyas.

**Alcance de la decisión:** autoriza preparar una nueva versión de la preinscripción R8 incorporando una corrección de primer orden al bloque CMB comprimido, validada previamente frente a CAMB 2.0.5. La respuesta se produce después de la presentación de las alternativas R8-A/B/C y de la pregunta explícita sobre preparar R8-B **sin congelarlo ni ejecutar R8**.

**No equivale a:** aprobar el futuro borrador y su SHA-256, congelar una preinscripción, consultar los vectores observacionales, ejecutar R8 ni cambiar las letras A/B/C/INDETERMINADO establecidas el 14-nov-2026.

**Base documental:**
- Control original: `results/2026-11-14_ecv_mcv_conversion/cmb_compression_vs_camb.json` (33 casos, error máximo 0,1017948σ frente a tolerancia 0,1σ, `pass=false`).
- Validación candidata R8-B: `results/2026-11-14_ecv_mcv_conversion/alternativas_puerta_cmb/cmb_first_order_vs_camb.json` (27 entrenamiento + 74 validación nueva, máximo 0,0019838σ, misma tolerancia; `pass=true`).
- Impacto exploratorio en 100 conjuntos sintéticos: `results/2026-11-14_ecv_mcv_conversion/alternativas_puerta_cmb/impacto_sintetico.json`, sin datos reales y sin letra.

**Protocolo de custodia:** la prueba histórica fallida permanece intacta. La implementación de R8-B se versiona en una rama propia y regenera un borrador con SHA-256 nuevo; su congelación necesita una aprobación posterior y explícita del autor que cite ese hash.

**Impacto ontológico:** ninguno. El cambio es instrumental: aproximación al CMB en un contraste cosmológico posterior a Florencia; no modifica los ocho axiomas, el contacto Tc+E2, las leyes ECV–MCV ni los criterios de comparación.
