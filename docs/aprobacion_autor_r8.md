# Aprobación del autor — preinscripción de R8, 6 de diciembre de 2026

**Custodia.** El autor escribió esta aprobación en la sesión de Claude Code el 6-dic-2026. Antes había intentado
guardarla en GitHub con el enlace que se le dio, pero el fichero no llegó al repositorio. Se copia literalmente tras la
raya.

- **Qué borrador aprueba.** `results/2026-11-14_ecv_mcv_conversion/preregistration_draft.json`, sha256
  `0b18178ab8d40ba872e45525a961ccfbb614656d21d209e5108474f83fddc67d`: la versión con R8-B, regenerada en la PR #79 y
  fusionada en `main`.
- **Qué hace.** `python scripts/run_ecv_mcv_conversion.py prereg` comprueba que este fichero cite ese sha256, que ni el
  protocolo ni lo declarado hayan cambiado desde el borrador y que no haya corridas. Después congela la preinscripción.
- **Qué no hace.** No lee ningún dato observado. La corrida con los datos es un paso posterior y aparte.

---

Apruebo el borrador de R8 con sha256 0b18178ab8d40ba872e45525a961ccfbb614656d21d209e5108474f83fddc67d para congelarlo
