# Orden de continuación para Claude Code — 5 de diciembre de 2026

**Custodia.** El autor subió a la sesión de Claude Code, el 5-dic-2026 y sin texto propio, el paquete
`MCMC_Avances_Repo_y_Memoria_Intrinseca_2026-12-05.zip` (sha256
`e7d8bfef2289ea26c143940a7353d264bf7f0310a1b2dd20721588a3bbec1522`). Lo preparó el Consejo Científico MCMC v0.7
(expediente H-REPO-007 y banco H-ORIG-REG-001). Lo que sigue tras la raya es su `docs/INSTRUCCIONES_CLAUDE_CODE.md`
(sha256 `8f353389497655f231088c420cee684039c2c2376fa24f5bc2161882e5488e19`, el que fija el manifiesto del paquete),
copiado literalmente.

- **Naturaleza.** Es una orden de protocolo: acciones preparatorias sin congelar y puertas para un candidato futuro.
  No es un acta ontológica y no cambia ningún estado del registro de hipótesis.
- **Autoría.** Se sigue porque la entregó el autor, pero la redacción es del paquete del Consejo. Sus formulaciones
  técnicas no se atribuyen al autor.
- **Qué no se copia.** El informe del Consejo que acompaña a la orden (`INFORME_H_REPO_007_Y_H_ORIG_REG_001.md`) no se
  reproduce aquí: sus recomendaciones no son decisiones del autor. Su sha256 queda en
  `experiments/memoria_intrinseca/PROCEDENCIA.json`.

---

# Orden de continuación controlada para Claude Code · 5-dic-2026

Base verificada en esta investigación: `main` SHA `fc3c3115ed813deae640cc40631685cca29386de`; PR #71 a #77 fusionadas. Ejecutar nuevamente el CI, documentar su estado y usar el SHA que realmente esté vigente antes de realizar nuevos cambios.

## Acciones preparatorias autorizables sin congelar

1. Releer §24 del manual MCMC v0.7: estados oficiales por cinco dimensiones. Revisar `docs/hypotheses_registry.yaml` y documentar sus extensiones de vocabulario, sin alterar los estados ni inventar texto literal.
2. Revisar `results/2026-11-14_ecv_mcv_conversion/cmb_compression_vs_camb.json` (33 casos; puerta publicada `pass=false`, `worst_sigma.l_A=0.1017948`, límite 0.1). Reportar el fallo. No editar umbral ni marcarlo como superado; preparar alternativas con nuevo SHA para aprobación posterior.
3. T-CASC-1: conservar la ley (ii) y la ley (iii) del borrador; añadir nota matemática: `[C0]=0` en d=3 significa acoplamiento adimensional y NO C0=0. La regla de pesos `(6,4,2,0)` es una ponderación elegida; su C por construcción refuta solo esa ponderación dentro del instrumento.
4. T-CONV-2: mantener la puerta relativa al reloj y publicar también cada desviación absoluta de la ley `T0=cbar*delta0^3`. No calibrar `angular_A`, mantener D-4 pendiente.
5. PR-3: NO afirmar que existen los guiones originales `inestabilidad_s0_mcmc.py`, `s0_cuantico_mcmc.py`, `basal_cuantico_c4_mcmc.py` ni `oraculos_plan_pruebas.py` si no se recuperan sus bytes; el archivo histórico `MCMC_T_ORIG_1_Paquete_2026-11-30.zip` es alternativa externa, no oráculo original. Recuperar y hacer hashes antes de montar PR-3.
6. Importar **como experimento nuevo, sin letra**, el control adjunto `src/intrinsic_memory.py` y su suite, separado del canon y del instrumento oficial. Su `σ` es auxiliar; no genera soporte espacial, tiempo físico ni energía primordial.

## Puertas de aceptación para el candidato H3 de memoria interna

- Mantener caso perfecto estacionario y δ0>0 diferenciable sin parámetro temporal físico.
- Definir de manera completa la involución dual R sobre todos los modos internos, no solamente el modo central.
- Separar la norma del conmutador global `B_ME`, el defecto reducido `I_R` y la orientación firmada `⟨Z⟩`.
- Testar retornos de coherencia y entropía reducida, no sólo la pérdida inicial.
- Generar registro interno y correlación de historias desde la dinámica y no desde un vector etiquetado «0D».
- No asignar una nueva letra ni congelar nada hasta tener un protocolo anterior a la corrida correspondiente.

**No hacer:** fusiones, acciones de aprobación del autor, cambios a las preinscripciones, contraste con datos R8 o integración al canon sin consentimiento explícito.
