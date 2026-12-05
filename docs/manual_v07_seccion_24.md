# Manual del Consejo Científico MCMC v0.7, §24 — los estados por dimensión

**Custodia.**

- **De dónde viene.** El autor pegó el 5-dic-2026, en la sesión de Claude Code, el informe del Consejo H-REPO-008 junto
  con su pedido «Completa el vocabulario con el §24 y enlaza la memoria intrínseca». Lo que sigue tras la raya es la
  parte de ese informe que transcribe el §24, copiada literalmente.
- **Qué no es.** No es el texto íntegro del §24: el informe dice haber preparado un documento con él, pero ese documento
  no llegó a la sesión.
- **Para qué se usa.** Sirve para la correspondencia de `vocabulary_manual_v07` en `docs/hypotheses_registry.yaml`.
  Ningún estado del registro cambia por ella.

---

El apartado se titula «Evidencia por dimensiones, sin nota global engañosa» y establece estos estados admisibles:

| Dimensión   | Estados del manual                                                                                                         |
| ----------- | -------------------------------------------------------------------------------------------------------------------------- |
| Ontología   | Definido / ambiguo / contradictorio                                                                                        |
| Matemática  | Demostrado bajo hipótesis / condicional / incompleto / refutado                                                            |
| Física      | Consistente en dominio delimitado / pendiente / inconsistente                                                              |
| Computación | No implementado / implementado / test sintético / verificado / reproducido independientemente                              |
| Empiria     | No contrastado / compatible en datos examinados / favorecido en comparación definida / excluido bajo condiciones definidas |

El manual también exige no convertir automáticamente en demostraciones las afirmaciones así clasificadas por los tratados y no mezclar estados de distintas versiones.
