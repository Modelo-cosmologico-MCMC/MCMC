# R8 — el catálogo de conversión ECV–MCV frente a DESI DR2 + DES-Dovekie + CMB

**Preinscripción CONGELADA.** sha256 del JSON: `850d62eebaa62efdc918cc4826aeaa07d647bb072c60a8761d0c477307086928`. Cualquier cambio posterior que pueda afectar al resultado exige una ronda nueva, declarada no ciega.

## 1. Qué se contrasta

Si una ley de conversión entre la ECV y la MCV, con sus constantes en el dominio declarado, explica mejor que ΛCDM la expansión medida y queda dentro de la región que los datos prefieren en el plano (w0, wa), sin romper la conservación, la positividad de las densidades, la estabilidad ni el crecimiento.

## 2. Decisiones del autor

- Decisión 8 (13-nov), `docs/decisiones_autor_2026-11-13.md` (sha256 `f947e1aa4fd5…`): catálogo completo, con el contacto Tc+E2 como hipótesis principal declarada antes; las nueve leyes como alternativas secundarias con corrección por multiplicidad; la conversión constante solo como control fenomenológico; todo congelado antes de consultar los datos.
- Decisiones 1 a 4 de R8 (14-nov), `docs/decisiones_autor_2026-11-14_r8.md` (sha256 `2342a5e6ba26…`):
  - 1: constantes en [0, 1] para la letra, con extensión exploratoria sin letra.
  - 2: A, B, C e INDETERMINADO por mejora significativa frente a ΛCDM y compatibilidad con la región conjunta del 95 % de (w0, wa); la significación se calibra para la relación real entre los modelos.
  - 3: cierre principal de las perturbaciones, la conversión traza los halos (δQ = Q·δ_M); el homogéneo, sensibilidad sin letra.
  - 4: el borrador se revisa antes de congelar; después, commit con sha256 y solo entonces los datos.
- Selección técnica R8-B (5-dic), `docs/seleccion_tecnica_r8_b_2026-12-05.md` (sha256 `bef4f2788cf8…`): «Procede con la opción R8 B» y, a Claude Code, «Vuelve a realizarlo y procede con la opción r8B»; selección para preparar borrador nuevo; no es aprobación para congelar ni ejecutar. Custodia: la primera frase la registró la sesión que abrió la PR #79; la segunda la escribió el autor en la sesión de Claude Code el 5-dic. Solo esas dos frases son del autor.
- Instrucción del 3-dic, `docs/instruccion_autor_2026-12-03.md` (sha256 `a91d6759d91f…`), instrucción de protocolo del autor (no un acta ontológica): confirma la decisión 2 como regla de letras, el ΔBIC como diagnóstico secundario sin letra y las sensibilidades a otras supernovas sin letra:

  > **R8:** conserva mi Decisión 2 del 14 de noviembre: mejora estadística con p < 0,05, compatibilidad conjunta al 95 % y cumplimiento de las condiciones físicas. ΔBIC será un diagnóstico secundario sin letra. Pantheon+, DESY5 y Union3 pueden figurar como sensibilidades sin letra, sujetas a la disponibilidad y verificación de sus datos.

## 3. El modelo

**El fondo.**

- ρ̇_M + 3Hρ_M = +Q,  ρ̇_E = −Q,  Q = q(z)·H·ρ_E; bariones (∝ a⁻³) y radiación (∝ a⁻⁴) conservados aparte
- en u = ln(1 + z) y unidades de ρ_c0: y_E(u) = Ω_E0·exp(∫₀ᵘ q du'),  M(u) = y_M·a³ = Ω_M0 − ∫₀ᵘ q·y_E·e^{−3u'} du'
- E² = Ω_b·e^{3u} + Ω_r·e^{4u} + M·e^{3u} + y_E, con el cierre plano impuesto hoy: E(0) = 1 exacto
- antes de z_ini, Q = 0: física estándar con la materia temprana Ω_b + M(z_ini), que es la que ve el CMB

**El contacto.** q_contacto(z) = ξ·q_Tc(z) − q_E2(z): la condensación lleva la constante ξ; la evaporación E2 no lleva constante (su normalización es la de la ley del borde). Con ξ = 0 queda la evaporación: el contacto no contiene a Q = 0. Lo comprueba tests/test_ecv_mcv_background.py.

**Los perfiles.** q_ley(z) de cosmology.halo_exchange.law_profiles con la configuración recomendada de PR-65; son los mismos números que results/2026-10-24_halo_exchange/results.json dejó escritos. Configuración: mass_function = ST, M_min = 100000000.0, k = 1.0, closure = porosidad, outskirts = nfw, concentration = dm14, rate_epoch = z, z_ini = 6.0, n_z = 241, n_mass = 60.

**La composición.** cosmology.halo_exchange.combine: las de escape se restan; el barrido (T3) se alimenta de la acreción y de las leyes por halo, q = s·q_acc + (1 + s)·q_halo + q_fuera, s = (ξ_s/2)/(1 − ξ_s/2); T3 y Tc comparten constante cuando van juntos.

**Aproximación declarada.** los perfiles se calculan una vez en el fondo fiducial de Planck 2018 y el fondo responde exactamente a ellos; no se recalculan la función de masa ni las tasas por halo en el fondo modificado (error de segundo orden en la conversión).

## 4. Los brazos

- **Principal:** el contacto, `Tc+E2`, con una constante ξ.
- **Control explícito:** Q0 (sin intercambio; ΛCDM plano).
- **Referencia:** CPL (w0waCDM): w(a) = w0 + wa·(1 − a).
- **Control fenomenológico:** conversión constante en tiempo cósmico, ρ̇_E = −κ·H0·ρ_c0 con la energía entrando en la MCV, κ ∈ [0, 0.6]; sin letra y fuera de la familia.
- **Equivalencias:** E4 está acotada por F_BH = 1e-5 (mueve la materia temprana 2e-5): es indistinguible de no tenerla, así que E4 ≡ Q0 y X+E4 ≡ X; no se contrastan aparte ni cuentan en la multiplicidad.

**Secundarios (26).**

| brazo | leyes | constantes libres |
|---|---|---|
| T1 | T1 | xi_t |
| T2 | T2 | xi_t |
| T3 | T3 | xi_s |
| T4 | T4 | xi_4 |
| Tc | Tc | xi |
| T3+Tc (barrido y condensación) | T3 + Tc | xi |
| E1 | E1 | xi_e |
| E2 | E2 | ninguna |
| E3 | E3 | xi_e |
| T1+E1 | T1 + E1 | xi_t, xi_e |
| T1+E2 | T1 + E2 | xi_t |
| T1+E3 | T1 + E3 | xi_t, xi_e |
| T2+E1 | T2 + E1 | xi_t, xi_e |
| T2+E2 | T2 + E2 | xi_t |
| T2+E3 | T2 + E3 | xi_t, xi_e |
| T3+E1 | T3 + E1 | xi_s, xi_e |
| T3+E2 | T3 + E2 | xi_s |
| T3+E3 | T3 + E3 | xi_s, xi_e |
| T4+E1 | T4 + E1 | xi_4, xi_e |
| T4+E2 | T4 + E2 | xi_4 |
| T4+E3 | T4 + E3 | xi_4, xi_e |
| Tc+E1 | Tc + E1 | xi, xi_e |
| Tc+E3 | Tc + E3 | xi, xi_e |
| T3+Tc+E1 | T3 + Tc + E1 | xi, xi_e |
| T3+Tc+E2 (barrido y contacto (ley de borde completa)) | T3 + Tc + E2 | xi |
| T3+Tc+E3 | T3 + Tc + E3 | xi, xi_e |

## 5. Dominio

- Constantes: [0, 1] para toda constante libre (ξ, ξ_t, ξ_s, ξ_4, ξ_e): restricción operativa de la preinscripción, no una afirmación de que sean eficiencias acotadas por la unidad.
- Parámetros comunes: Omega_m ∈ [0.15, 0.6], h ∈ [0.5, 0.9], omega_b ∈ [0.019, 0.026].
- Referencia: w0 ∈ [-3.0, 1.0], wa ∈ [-3.0, 2.0], w0 + wa < 0.

## 6. Datos y verosimilitud

- **bao:** DESI DR2, vector ALL_GCcomb de 13 componentes con su covarianza (data/raw/desi_dr2).
- **sn:** DES-Dovekie, 1820 supernovas, covarianza inversa STAT+SYS, M marginalizada analíticamente como el script oficial (data/raw/des_dovekie).
- **cmb:** Planck 2018 TT,TE,EE+lowE comprimido: R, l_A y ω_b de Chen, Huang y Wang (2019), gaussiano diagonal como en cosmology/extended_likelihoods.py.
- **growth:** compilación de fσ8 del repositorio (11 puntos, errores diagonales; scripts/download_data.py); no entra en el ajuste: es una condición.

**r_d.** r_d = 147.05·(ω_b/0.02236)^−0.13·(ω_m/0.1432)^−0.23·(N_eff/3.04)^−0.1 Mpc (Brieden, Gil-Marín y Verde 2023; la que usa DESI), evaluada en la materia TEMPRANA; frente a CAMB 2.0.5, fuera de la suite: 0.02 % en el ancla.

**Definiciones del CMB.** z* de Hu y Sugiyama; R = √Ω_m,temprana·χ(z*); l_A = π·χ(z*)/r_s(z*), r_s con c_s = c/√(3(1 + R_b)).

**Calibración del CMB.** los priors resumen el posterior ΛCDM de Planck, así que en el ΛCDM medio de Planck (H0 = 67.27, Ω_m·h² = 0.1432, Ω_b·h² = 0.02236; Planck 2018 VI, tabla 2) deben valer sus valores centrales. Este código reproduce R a 3e-5 sin tocar nada, pero l_A queda un 0.275 % por encima (9σ): el horizonte sonoro de quienes derivaron los priors no es el de la integral simple. Sin corregirlo, ΛCDM tendría que desplazar (Ω_m, h) para absorber el desajuste y cualquier modelo con libertad tardía mejoraría por un artefacto. Los dos factores son iguales para todos los modelos. Factores: R × 0.999970, l_A × 0.997260.

**Supernovas.** g(z) = 5·log10(χ/z) interpolada desde 48 nodos; exacta salvo esa interpolación (puerta: 48 frente a 96 nodos).

**Física temprana.** hipótesis declarada: la conversión actúa solo a z < z_ini = 6, así que r_d, z* y r_s(z*) son los de la física estándar con la materia temprana.

**El CMB comprimido frente a CAMB** (`results/2026-11-14_ecv_mcv_conversion/cmb_compression_vs_camb.json`, sha256 `6bf37ab915ea…`, CAMB 2.0.5, 33 puntos). Variación del desajuste respecto del ancla: máx 0.0004σ en R y 0.1018σ en l_A (tolerancia 0.1σ: NO pasa); frente a la expansión tardía y h, 0.0009σ; solo ω_b, 0.0903σ; solo ω_m, 0.0111σ.

**R8-B seleccionada para el nuevo borrador** (`results/2026-11-14_ecv_mcv_conversion/alternativas_puerta_cmb/cmb_first_order_vs_camb.json`, sha256 `4ca7756e3b0a…`, CAMB 2.0.5). Corrección lineal de l_A sobre ω_m de materia temprana y ω_b. Coeficientes a_b=0.059554780, a_m=0.000814305. 27 puntos de entrenamiento y 74 de validación; máximo 0.001984σ en l_A y 0.000418σ en R frente al límite 0.1σ: pasa. Control histórico NO superado (0.101795σ). Dominio validado: ±3σ de (ω_m, ω_b, h) alrededor del ancla de Planck (σ = 0.0013, 0.00015 y 0.006), y w0waCDM en las esquinas ±3σ de (ω_b, ω_m); fuera de ese dominio el factor extrapola (en las esquinas a ±4σ, 0.003σ, sin puerta). Lectura: comprobación interna (E8): consistencia numérica de la compresión con CAMB, con sus mismos supuestos de fondo, dentro del dominio validado; no es una validación cosmológica independiente. Esta selección no congela ni aprueba R8.

**Sensibilidad a otras supernovas (sin letra).**

- **union3:** Union3 (UNITY; Rubin et al. 2023): 22 nodos de μ(z) con su covarianza inversa (la matriz del fichero lo es: su diagonal va de 12 a 5648 mag⁻²); entra solo si al correr sus bytes coinciden con el sha256 de su manifiesto; si no, se publica como no disponible.
- **pantheonplus:** Pantheon+ (Scolnic et al. 2022; Brout et al. 2022): covarianza STAT+SYS, zHD > 0.01 y sin los calibradores de SH0ES (IS_CALIBRATOR = 1); entra solo si al correr sus bytes coinciden con el sha256 de su manifiesto; si no, se publica como no disponible.
- **desy5:** DES-SN5YR original (DES Collaboration 2024): no ingerido en el repositorio, sin manifiesto; entra solo si al correr sus bytes coinciden con el sha256 de su manifiesto; si no, se publica como no disponible.

## 7. Estadística

- **Ajuste:** mínimos cuadrados con cotas sobre el vector blanqueado, desde 3 puntos de partida (una constante) o 5 (dos); parámetros comunes (Ω_m, h, ω_b) más las constantes del brazo, o (w0, wa) en la referencia
- **Estadístico:** T = χ²_mín(Q0) − χ²_mín(brazo), los dos sobre los mismos datos
- **Calibración:** bootstrap paramétrico bajo el mejor ajuste de Q0: cada réplica es el vector teórico del nulo más ruido normal estándar en el espacio blanqueado, y en ella se reajustan el control y todos los brazos. p = (1 + #{T* ≥ T_obs − 1e-6})/(B + 1). No se usa Wilks: el contacto no contiene a ΛCDM y las constantes tienen cota.
- **Principal:** el contacto se contrasta solo, a α = 0.05, sin corrección
- **Secundarios:** los secundarios se corrigen con Holm a α = 0.05 sobre su familia; un secundario significativo se anota como vía de revisión de la teoría, nunca como predicción
- **Región:** región conjunta del 95 %: {(w0, wa): χ²_perfil(w0, wa) − χ²_mín ≤ 5.991} del ajuste w0waCDM a los mismos datos, con (Ω_m, h, ω_b) perfilados
- **Proyección:** la proyección de un brazo es el w0waCDM que mejor reproduce su vector teórico SIN RUIDO, evaluado en su mejor ajuste, con la covarianza del diseño; se define sin datos. Su fidelidad F es el χ² de ese ajuste.
- **Compatibilidad:** si F ≤ 1, el brazo está en la región si su proyección lo está; si F > 1, el plano no lo resume y decide el criterio directo χ²_mín(brazo) − χ²_mín(w0waCDM) ≤ 5.991. Se informa siempre de los dos.
- **Réplicas:** B = 2000, semilla 20261114; si el p del contacto cae en [0.03, 0.07], se amplía a 20000 con el control y el contacto, y decide ese valor.

## 8. Condiciones físicas obligatorias

- **Conservación del intercambio:** la misma ley resuelta por la cuadratura y por un integrador adaptativo independiente coincide a 1e-7 en y_E, en la masa comóvil de MCV y en E²; dE²/du sin término de Q a 1e-6; E(0) = 1 a 1e-12.
- **Densidades positivas:** ρ_E > 0 y ρ_M > 0 en todo [0, z_ini] y Ω_M,temprana > 0; los puntos que no lo cumplen quedan fuera del ajuste.
- **Estabilidad de las perturbaciones:** en el cierre principal, sobre [0, z_ini]: la fuente efectiva de la gravedad no cambia de signo, (y_M·δ_M + y_b·δ_b − 2ν)/(y_M·δ_M + y_b·δ_b) > 0, y el ritmo de crecimiento f = −Θ/δ_m queda en (0, 2].
- **Crecimiento de estructuras:** fσ8(z) = σ8,fid·(−Θ(z))/δ_fid(0), con σ8,fid = 0.811 y la amplitud primordial del fiducial de Planck 2018; condición: χ²_fσ8(brazo) − χ²_fσ8(Q0) ≤ 3.84 en el cierre principal, cada uno en su mejor ajuste del fondo. Se informa también del χ² absoluto.
- **Tres valores:** estabilidad y crecimiento se evalúan con las dos variantes del déficit: se cumplen si las dos las cumplen, se incumplen si las dos las incumplen, y quedan sin decidir si discrepan (el resultado dependería de la física del momento que falta), lo que lleva a INDETERMINADO.

**El cierre de las perturbaciones.**

- Principal: la conversión traza los halos, δQ = Q·δ_M (decisión 3): δ_M' = −Θ, sin dilución.
- Sensibilidad: homogéneo, δQ = 0: δ_M' = −Θ − γ·δ_M (vacío interactuante geodésico); sin letra.
- Sistema: δ_b' = −Θ;  δ_M' = −Θ − (1 − b)·γ·δ_M;  ν' = −b_ν·(Q/Hρ_c0)·δ_M;  Θ' = −(2 + dlnE/dx)·Θ − (3/2)·(y_M·δ_M + y_b·δ_b − 2ν)/E²,  con x = ln a, Θ = θ/H, γ = Q/(Hρ_M), ν = δρ_E/ρ_c0.

**Conservación covariante de energía y momento.** Con la ECV como vacío puro (T = −ρ_E·g, que es lo que supone ρ̇_E = −Q), la conservación covariante fija el intercambio de energía y momento: Q_μ = −∇_μρ_E. Dos consecuencias. (1) La energía que gana la MCV en un sitio la pierde la ECV en ese sitio: con el cierre de halos queda un déficit de ECV ligado a cada halo, que gravita con peso −2. (2) El gradiente de ese déficit ejerce sobre la materia la fuerza ∇ρ_E/ρ_M. Si el déficit fuese un campo suave a gran escala, esa fuerza crecería como k² y borraría o desestabilizaría toda la estructura (es el problema conocido de la materia oscura unificada). La formulación que se adopta es la de halo compensado: el déficit es una estructura alrededor de cada halo, la fuerza es interna al sistema halo + burbuja (la fuerza de la ECV en el borde de PR-62 a PR-64) y no deja fuerza neta a gran escala. Es una hipótesis declarada, no una derivación.

Variantes del déficit de ECV en el cierre principal:

- **ligado:** vacío puro: el déficit queda en el halo y entra en Poisson (b_ν = 1).
- **reservorio:** la ECV se rehomogeneiza (b_ν = 0); exige un flujo de energía en la ECV cuyo momento la ontología no especifica.

## 9. Puertas del instrumento

Si falla alguna, la letra es INDETERMINADO.

- cada ajuste converge y, relanzado desde su mejor punto, repite su χ² a 1e-6.
- con la rejilla de u al doble (1025 puntos) el χ² en el mejor ajuste cambia menos de 1e-3.
- con 96 nodos de supernovas en vez de 48 el χ² del control cambia menos de 1e-3.
- los perfiles congelados coinciden a 1e-12 con los recalculados.
- calibración previa a los datos: con el diseño real y un nulo sintético, el bootstrap de una ley anidada de juguete da la mezcla de frontera (fracción en la cota entre 0.40 y 0.60; P(T > 2.706) entre 0.02 y 0.09).
- menos del 1 % de las réplicas del bootstrap con algún ajuste sin converger.
- el punto publicado (w0, wa) = (−0.803, −0.72) cae dentro de la región del 95 % propia: si no, la verosimilitud de este repositorio no es equivalente a la publicada.
- ninguna distancia a la región es negativa (el ajuste w0waCDM encontró su mínimo).

## 10. Regla de letras

| letra | condición |
|---|---|
| **A** | mejora significativa frente a Q0 (p < 0.05), dentro de la región conjunta del 95 % y todas las condiciones físicas |
| **B** | mejora significativa y condiciones físicas, fuera de la región |
| **C** | sin mejora significativa, o con alguna condición física incumplida |
| **INDETERMINADO** | falla una puerta del instrumento, no hay calibración válida o una comprobación necesaria queda sin decidir |

Orden de aplicación: primero la calibración; sin mejora significativa es C sin más; con mejora, una condición incumplida da C, una sin decidir da INDETERMINADO, y si todas se cumplen la región decide entre A y B.

Alcance: la letra es del contacto, con ξ ∈ [0, 1]; los secundarios llevan la misma regla con la significación corregida por Holm y la etiqueta «exploratorio».

## 11. Sin letra

- **Extensión exploratoria:** para saber qué haría falta fuera del dominio: cada brazo se reajusta con sus constantes hasta 20 (hasta 1.9 si lleva el barrido, que diverge en ξ_s = 2) y, en los de una constante, se recorre de 1 a la cota anotando el primer valor cuya proyección entra en la región. No lleva letra, no cambia el resultado principal y no puede usarse para declarar validado un mecanismo que falló en [0, 1].
- **Sensibilidad al cierre:** cierre homogéneo.
- **Sensibilidad a los datos:** sin el bloque del CMB (h queda como calibración libre de la escala de las BAO; ω_b fijo en el ancla).
- **Sensibilidad a la configuración del catálogo** (solo el contacto): Press–Schechter; M_min = 1e6; M_min = 1e10; k = 2; cierre lineal; afueras: capa del borde; afueras: entorno; c = 10; tasas de hoy; z_ini = 20.
- **Control fenomenológico:** la conversión constante: su ajuste y su proyección, sin bootstrap.
- **Diagnósticos:** ΔBIC = −T + Δk·ln n frente a Q0, con n el número de datos de la combinación principal (BAO + supernovas + CMB) y Δk la diferencia de parámetros libres; diagnóstico secundario: no cambia ninguna letra (instrucción del autor del 3-dic).
- **Otras supernovas:** con cada conjunto alternativo de supernovas en lugar de DES-Dovekie (mismas BAO y mismo CMB), si al correr sus bytes coinciden con el sha256 de su manifiesto: T, ΔBIC y la distancia de la proyección del contacto a la región del 95 % propia de ese conjunto; sin letra, sin bootstrap y sin bloquear el contraste principal (un conjunto no disponible se publica como tal).

## 12. Segunda etapa

Cuando DESI publique el resultado de su sondeo completo, se aplicará esta misma regla con el instrumento congelado: con la verosimilitud pública si existe o, si no, con la media y la covarianza publicadas de (w0, wa) y las proyecciones calculadas con el nuevo diseño. Entrará como una preinscripción nueva que cite esta.

## 13. Lo que se sabe antes de congelar

- El dato publicado, (w0, wa) = (−0.803, −0.72) con wa/(1 + w0) = −3.65, y que ΛCDM queda a unas 3σ de él.
- Las dos leyes de referencia del plan: la conversión constante da wa/(1 + w0) entre −0.67 y −1.27 (con conservación, −0.77 y −1.06 para w0 = −0.90 y −0.803) y la exponencial entre −0.52 y −0.68: con ellas la letra esperada era C.
- PR-65: con ξ entre 0.1 y 1 el contacto cambia la materia de hoy entre −0.6 % y +4.5 %.
- Del experimento real se han usado las covarianzas y los redshifts (el diseño), y los valores centrales del CMB comprimido junto con el ΛCDM medio de Planck para fijar la definición de l_A.
- NO se ha ajustado ninguna ley del catálogo a un dato, ni se ha hecho el ajuste w0waCDM propio, ni se ha trazado el lugar de ninguna ley en el plano. El instrumento se ha probado con datos sintéticos; los brazos del catálogo, solo sobre nulos sintéticos (un ΛCDM con ruido).
- En uno de esos ensayos el ruido llevó al contacto a su cota, ξ = 1, y su proyección quedó en (w0, wa) ≈ (−0.97, −0.03): es la única proyección de una ley del catálogo que se ha visto, y concuerda con la expectativa que ya daba PR-65. No se ha cambiado nada después de verla.
- R8-B (5-dic): la comprobación de 33 puntos con la compresión anterior sigue en pass = false (0.1018σ frente a 0.1σ). El factor de primer orden de l_A se ajustó a sus 27 puntos ΛCDM y, en 74 puntos nuevos de CAMB, queda en 0.0020σ con la misma tolerancia. Son cálculos de teoría, sin datos.
- Para decidir entre R8-A y R8-B se ajustaron Q0, el contacto y w0waCDM a 100 conjuntos SINTÉTICOS de Q0 (diseño del ensayo, ningún valor observado): la elección de la compresión movió la T del contacto como mucho 0.0052 y los mejores ajustes menos de 7·10⁻⁵ en Ω_m y h. No se ha mirado ninguna letra con datos.

**Expectativa declarada.** Con ξ ≤ 1 el contacto mueve la materia menos de un 5 %; para llegar a w0 ≈ −0.8 haría falta convertir del orden de la mitad de la materia de hoy. Se espera C para el contacto.

## 14. Lo que no afirmará

- Una A diría que el contacto supera los criterios preinscritos de R8; no demostraría la ontología del MCMC ni la emergencia primordial de sus dimensiones (decisión 2).
- Una compatibilidad no es una señal (E13), y una comprobación interna no es una demostración física (E8).
- La letra no vale fuera de [0, 1]: lo que ocurra en la extensión no valida nada.
- Un secundario que mejore no es una predicción del MCMC: es una vía de revisión, declarada después del dato.
- El cierre de halos compensado, la física temprana estándar y el primer orden en la ley son hipótesis declaradas.

## 15. Ficheros del protocolo

| fichero | sha256 |
|---|---|
| `cosmology/ecv_mcv_background.py` | `b132fee44831b1b3fe5ccfe59e099a2bff640969b8d45250f930765e58fea765` |
| `cosmology/ecv_mcv_inference.py` | `e546468f143712c8a5c4128a38fc76bcc711d7b3c31eb676268a7c1c7a4cb0dd` |
| `scripts/run_ecv_mcv_conversion.py` | `05ef004a7d8e443609abffae640676998390b4ef9c2696745bf2fb5223b186b8` |
| `cosmology/halo_exchange.py` | `eb61cc2a035eb9ccb945942686de213e51ba0c0a3b822f48ef53fc1fad140a1f` |
| `cosmology/extended_likelihoods.py` | `da0033ed81ee7114dee011b2b6ba8a98a26f168754456ee1153fb1725fa33724` |
| `cosmology/desi_bao.py` | `f101b9423582e2f8b651a6a4c5beea0943abf9f328f18cf1f4933ee9b311dea7` |
| `cosmology/dovekie_sn.py` | `1c989fc08c32c8a01d799ea88a6d618cca6a4d8991f2097e8c7bb34afa710f5f` |
| `dynamics/ecv_exchange.py` | `9088ad3880f822cabda49c4ed41621b026304e62e501afab869c1a641a3aca01` |
| `dynamics/ecv_border.py` | `d6789bdc8be7cc1ed3023b68bb6c0e7fbe55dbf14f9c274bcf51ae3502e9031d` |
| `scripts/download_data.py` | `4ed4c4cf9ec252c18e135b028449c560faf7ac5a428db895a205663e607d8b35` |
| `docs/seleccion_tecnica_r8_b_2026-12-05.md` | `bef4f2788cf879764ecbca802c8b38bf93208f64b93f4e8b95a0f91cb2d649aa` |
| `results/2026-11-14_ecv_mcv_conversion/alternativas_puerta_cmb/cmb_first_order_vs_camb.json` | `4ca7756e3b0a62acec5ad7d5b22690a3ec82e8e33e890b6de75771d200385b66` |

Aprobación del autor: `docs/aprobacion_autor_r8.md` (sha256 `bcd70a48debdf220c97436a349bea77e933af666ac96c816d0ec2267b4821490`), que cita el borrador `0b18178ab8d40ba872e45525a961ccfbb614656d21d209e5108474f83fddc67d`. Perfiles: `results/2026-11-14_ecv_mcv_conversion/profiles.json` (sha256 `f48864cc046b4a6ce7b0b35834958fd218222d92caa23ea05b418e129c42835b`).
