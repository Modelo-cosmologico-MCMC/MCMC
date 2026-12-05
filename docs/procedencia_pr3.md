# Procedencia de los materiales de PR-3 (T-ORIG-1) — 5 de diciembre de 2026

**Custodia.** Nota del paquete del Consejo del 5-dic (`MCMC_Avances_Repo_y_Memoria_Intrinseca_2026-12-05.zip`, sha256
`e7d8bfef2289ea26c143940a7353d264bf7f0310a1b2dd20721588a3bbec1522`), que el autor subió a la sesión sin texto propio. Lo
que sigue tras la raya es su `docs/PROVENIENCIA_PR3.md` (sha256
`be53b48b473a0f6effce7f2156b8655aa6f2f541d88d6b408a196439b467009a`), copiado literalmente.

**Qué fija para el repositorio.** El punto 5 de la orden de continuación del 5-dic
(`docs/orden_continuacion_2026-12-05.md`) dice:

> PR-3: NO afirmar que existen los guiones originales `inestabilidad_s0_mcmc.py`, `s0_cuantico_mcmc.py`, `basal_cuantico_c4_mcmc.py` ni `oraculos_plan_pruebas.py` si no se recuperan sus bytes; el archivo histórico `MCMC_T_ORIG_1_Paquete_2026-11-30.zip` es alternativa externa, no oráculo original. Recuperar y hacer hashes antes de montar PR-3.

Así queda en el repositorio:

- **PR-3 no está montado.** T-ORIG-1 figura como prueba «planificada» de H-ORIG-1 y H-ORIG-2 en
  `docs/hypotheses_registry.yaml`, sin preinscripción, sin corridas y sin letra.
- **Los cinco materiales originales no están.** Ni los cuatro guiones ni el cálculo «herencia ḡ» están en el
  repositorio ni en el paquete del 5-dic. Ninguna cifra suya se da por reproducida.
- **Los prototipos externos tampoco están.** Los cuatro paquetes de la lista (30-nov y 1-dic) no están en el
  repositorio ni llegaron a esta sesión. El «26 passed» de T-ORIG-1 lo afirma el paquete
  (`results/reference_torig1_pytest.txt`, sha256 `4fd8662f…`), y aquí no se ha reejecutado.
- **Para montar PR-3, primero los bytes.** Hay que importar los guiones originales sin cambiar sus resultados, publicar
  sus sha256 y reproducir los oráculos. Solo después se contrastan las variantes propias.
- **Si los bytes no aparecen.** Una prueba nueva necesitaría un identificador propio, y no se presentaría como el PR-3
  original. La ley (i) de T-CASC-1 (la herencia en cadena) depende del mismo cálculo «herencia ḡ» y sigue aplazada
  (`results/2026-12-02_blind_lambda/preregistration_draft.md`).

---

# Proveniencia de los materiales PR-3

Se revisaron los ZIP adjuntos y todos los ficheros locales accesibles. Se dispone de un prototipo **externo**, fechado 30-nov:

- `MCMC_T_ORIG_1_Paquete_2026-11-30.zip`, incluye `PR-3/core/s0_bench.py`, `PR-3/tests/test_s0_bench.py`, protocolo exploratorio y resultados. Reejecución local: **26/26 pruebas pytest**. No constituye el instrumento original del Proyecto de Claude.
- `MCMC_H_ORIG_C4_001_Paquete_2026-11-30.zip`, contiene un modelo cuántico C4, tests y resultados. No contiene el guion original `basal_cuantico_c4_mcmc.py`.
- `MCMC_T_ORIG_3_Paquete_2026-12-01.zip`, contiene historias e incidencia como prototipos. No contiene los oráculos originales Claude.
- `MCMC_Campo_Adrian_Origen_Integral_2026-11-30.zip`, contiene el prototipo del origen y su informe. No sustituye a los tres guiones originales.

No localizados: `inestabilidad_s0_mcmc.py`, `s0_cuantico_mcmc.py`, `basal_cuantico_c4_mcmc.py`, `oraculos_plan_pruebas.py`, cálculo «herencia ḡ». No declarar replicación de sus números hasta disponer del código y entradas exactos.
