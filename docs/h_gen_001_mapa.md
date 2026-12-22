# H-GEN-001 — mapa de subexpedientes

Vista generada de `docs/h_gen_001_mapa.yaml` por `scripts/check_h_gen_001.py`; no se edita a mano. Un test exige
que coincida con la regenerada y que el mapa sea válido frente a los registros. Los estados son de este expediente
y no cambian ninguno del registro de hipótesis.

Commit de referencia: `c1cf1ba1d13f8158acb0962055801172e8a692b4`.

**Pregunta (acta del 19-dic, §6).** ¿Puede la autoatracción de la masa primordial, mediante su polarización, sus colisiones y la transformación energética con creación y sellado simultáneos, generar las condiciones necesarias para la constitución, expansión y saturación de las dimensiones?

| subexpediente | investigación | estado | acta | eslabones | hipótesis | decisiones |
|---|---|---|---|---|---|---|
| H-GEN-001A | Autoatracción y concentración central | mecanismo-parcial | §5, §8 | E2, E3 | H-ORIG-1, H-ORIG-2 | D-4, opcion-C |
| H-GEN-001B | Polarización y colisiones PP/AP | solo-cronologia | §5 | E4 | H-ORIG-3, H-ORIG-T3-001 | D-2 |
| H-GEN-001C | Balance energético y transformación | mecanismo-parcial | §4, §12 | E1 | H-ORIG-0, H-ORIG-INT-002, H-ORIG-C4-001 | — |
| H-GEN-001D | Creación y sellado simultáneos | sin-formular | §4, §11 | E5, E10 | H-DARK-1 | — |
| H-GEN-001E | Extensión de V1D | mecanismo-parcial | §7 | E5, E6 | H-CASC-1, H-DIM-1 | D-2 |
| H-GEN-001F | Propagación y sello de c | solo-cronologia | §8, §12 | E5 | — | — |
| H-GEN-001G | Saturación y apertura dimensional | mecanismo-parcial | §8 | E5 | H-CASC-1 | D-5 |
| H-GEN-001H | Giro, rotación y evolución de V2D | mecanismo-parcial | §9 | E5, E6 | H-CASC-1, H-DIM-1 | — |
| H-GEN-001I | Emergencia de V3D | mecanismo-parcial | §7, §12 | E5, E6 | H-CASC-1, H-DIM-1 | D-2 |
| H-GEN-001J | Condiciones iniciales del Big Bang | sin-formular | §11, §12 | E8, E9, E10 | H-FLOR-1, H-CRON-1, H-DARK-1, H-ORIG-INT-002 | — |

**Por estado:** mecanismo-parcial: A, C, E, G, H, I; solo-cronologia: B, F; sin-formular: D, J.

## H-GEN-001A · Autoatracción y concentración central

- **Lo que hay.** La inclinación del Basal orienta el descenso hacia Mp (H-ORIG-2) y el Flujo del Camino empuja hacia Mp; la cronología llama «proto-gravedad» a C0 y el storyboard habla de «gravedad pre-embrionaria».
- **Lo que falta.** Una autoatracción de la masa primordial que la mantenga concentrada mientras el soporte se extiende, y qué es «centro» antes de que haya distancia (D-2).
- **Primer paso.** Formular la concentración como propiedad del estado (la fracción de Mp sin convertir y su lugar relacional), no como posición, y relacionarla con la proto-gravedad de la D-4.
- **Mecanismos.** `core/basal.py`, `core/s_clock.py`, `core/path_flow.py`.
- **Fuentes históricas.** `mcmc_ontology/constants.py`, `viewer/legacy_v3_storyboard.html`.

## H-GEN-001B · Polarización y colisiones PP/AP

- **Lo que hay.** Con la D-2 como interpretación propuesta, #93 trata PP y AP como estados internos de una unidad; el storyboard las pone «fundidas en el centro» y la cronología llama a V1D «partícula/antipartícula». El acta de continuación (§4) las mantiene como configuraciones diferenciadas de la masa primordial dentro de la unidad generadora, con la masa concentrada mientras continúa su transformación.
- **Lo que falta.** La representación microfísica de PP y AP sin presuponer una distancia espacial anterior a la constitución de la geometría (acta de continuación, §4), entre las candidatas del acta (dos excitaciones, dos poblaciones, dos modos de un campo o una configuración polarizada), y una tasa de colisión J_col.
- **Primer paso.** Una representación de PP y AP sin distancia espacial previa y J_col como función del estado; las formulaciones históricas del centro y de los extremos ya están en docs/h_gen_001_expediente.md, §4.
- **Mecanismos.** `core/relational_support.py`, `core/operational_dimension.py`.
- **Fuentes históricas.** `viewer/legacy_v3_storyboard.html`, `mcmc_ontology/constants.py`.

## H-GEN-001C · Balance energético y transformación

- **Lo que hay.** El presupuesto T₀ y su libro de tensiones (canónica, completa, disponible, barrera) en core/primordial_tension.py; el reloj S reparte T₀ entre el trabajo de los acoplos y el residual, en su identidad S = f − f₀ + W/T₀.
- **Lo que falta.** La partición dE_conv = dE_cre + dE_sell + dE_dyn del acta, con unidades pregeométricas y sin contar dos veces la misma transformación; la distinción entre presupuesto tensional, energía física posterior, energía almacenada y energía transformada en estructura.
- **Primer paso.** Definir las tres partes como funcionales del reloj S y comprobar que suman lo que se transforma.
- **Mecanismos.** `core/primordial_tension.py`, `core/s_clock.py`, `core/basal.py`.
- **Fuentes históricas.** `viewer/legacy_v3_storyboard.html`.

## H-GEN-001D · Creación y sellado simultáneos

- **Lo que hay.** Una candidata histórica, la fracción de sellado latente χ∞_n = 1 − S_{n−1}/S_n (Ec. 312 de la v32), fijada por la posición de los sellos; el storyboard llama «energía sellada precursora» a lo que la masa primordial deja antes del Big Bang.
- **Lo que falta.** Una relación dinámica para R_d(S) = ρ_sell,d/κ_d; χ∞_n no sale de ninguna dinámica, y el acta pide no suponer constantes las proporciones.
- **Primer paso.** Comprobar si χ∞_n es un caso particular de R_d (con las posiciones de los sellos como dato) y qué la fijaría desde el Basal, la tensión disponible o el Campo de Adrián.
- **Mecanismos.** `mcmc_ontology/potential.py`, `mcmc_ontology/seals.py`, `cosmology/ecv_mcv_equilibrium.py`.
- **Fuentes históricas.** `viewer/legacy_v3_storyboard.html`.

## H-GEN-001E · Extensión de V1D

- **Lo que hay.** La habilitación de V1D en el primer colapso de la cascada de R6; con la D-2 propuesta, la sucesión de #93 da una cadena de dimensión 1.
- **Lo que falta.** El desarrollo de la dimensión habilitada, con muchas transformaciones que alargan la línea; #93 midió la estructura de la habilitación, no la del desarrollo (acta, §7).
- **Primer paso.** Rehacer las medidas de #93 separando los acontecimientos constitutivos de los colapsos principales.
- **Mecanismos.** `core/enabling_cascade.py`, `core/relational_support.py`, `core/operational_dimension.py`.
- **Fuentes históricas.** `viewer/legacy_v3_storyboard.html`.

## H-GEN-001F · Propagación y sello de c

- **Lo que hay.** El sello de c en S₀,₀₉₉ (C2 de la cronología); el storyboard lo define como c ≡ lim v_max(S) y lo atribuye a las colisiones PP/AP.
- **Lo que falta.** Una velocidad efectiva c_eff(S) dinámica, su límite y su relación con las colisiones; ninguna hipótesis del registro la recoge.
- **Primer paso.** Definir c_eff(S) en la línea como velocidad de propagación de la energía dinámica y estudiar dc_eff/dS → 0 (acta, §8).
- **Mecanismos.** `mcmc_ontology/seals.py`.
- **Fuentes históricas.** `mcmc_ontology/constants.py`, `viewer/legacy_v3_storyboard.html`.

## H-GEN-001G · Saturación y apertura dimensional

- **Lo que hay.** La cascada de R6 abre V1D, V2D y V3D por umbrales con pesos, con cocientes de Década; las leyes de pesos sin el 10 están en T-CASC-1, congelada. La realización auxiliar del acta (#99) abre una libertad nueva con μ² = μ₀² − g·T_res cuando la extensión y la propagación se saturan, y pasa los seis controles; da la Década solo si el diez está en las capacidades. La revisión del acta de continuación (§5) encontró que, en ese modelo, la apertura puede ocurrir después de apagar la fuente (τ_off = 5.5, 6 y 7 → 14.18, 10.30 y 8.45).
- **Lo que falta.** Una derivación de μ₀², g, las capacidades y el reparto de la energía; un mecanismo de irreversibilidad que distinga apertura transitoria, estable y sellada (acta de continuación, §8); límites de extensión y propagación que emerjan sin fijar sus máximos (§5); y la Década sin introducir el diez.
- **Primer paso.** #106 (abierta): separa fuente activa, presupuesto, tensión residual y memoria, quita las divisiones por dS = 0, añade un sello postulado, con dos números elegidos, y sus pruebas de inversión, perturbación, retirada de la fuente y energía, y unos límites con escala de coste. Después, las decisiones del autor sobre la fuente, el sello y la escala.
- **Mecanismos.** `core/enabling_cascade.py`, `core/cascade_weight_laws.py`, `core/decade.py`, `core/nucleation.py`, `core/saturation_opening.py`.
- **Fuentes históricas.** `mcmc_ontology/constants.py`.

## H-GEN-001H · Giro, rotación y evolución de V2D

- **Lo que hay.** V2D en S₀,₁₀₀ («giro y rotación» en la cronología); el storyboard abre el plano por barrido y escribe que PP y AP «giran en sentidos opuestos», mientras su dibujo gira el par como un sólido. Un modelo mínimo (#101, corregido antes de fusionarse) compara los casos del acta: la corrotación es un anillo ligado sin colisiones, por cómo se define la frecuencia de colisión; solo la rotación relativa transforma, y de forma transitoria; con autoatracción y sin momento angular neto, la contrarrotación colapsa, y la energía transformada al caer depende del corte R_min (con 0.05: 1.23649, 2.38743 y 1.96050 en los casos 4, 5 y 6). El balance cierra con el trabajo del crecimiento, que ninguna fuente del modelo paga.
- **Lo que falta.** Una rotación relativa sostenida por la masa central (una fuente persistente), un estado final físico del colapso, colisiones que no vengan solo del giro relativo, un reparto derivado de la energía transformada y la representación de PP y AP (D-2).
- **Primer paso.** #108 (abierta): giro colectivo con movimiento interno, dispersión, compresión y colisiones dentro de PP, dentro de AP y entre ambas; en ese modelo, la corrotación con dispersión sigue colisionando. Después, las decisiones del autor de #101: corrotación o contrarrotación, y la fuente de la rotación relativa.
- **Mecanismos.** `core/enabling_cascade.py`, `core/rotation_collisions.py`.
- **Fuentes históricas.** `mcmc_ontology/constants.py`, `viewer/legacy_v3_storyboard.html`.

## H-GEN-001I · Emergencia de V3D

- **Lo que hay.** La habilitación de V3D en el tercer colapso de R6; #93 demuestra que ninguna regla simétrica entre unidades da extensión de dimensión > 1.
- **Lo que falta.** Una relación entre unidades con crecimiento r³ que surja de la dinámica (#93), es decir, el desarrollo de V3D.
- **Primer paso.** Tras E y H, ver si la creación y el sellado de cada acontecimiento dejan una relación de grado acotado.
- **Mecanismos.** `core/enabling_cascade.py`, `core/relational_support.py`, `core/operational_dimension.py`.
- **Fuentes históricas.** `mcmc_ontology/constants.py`, `viewer/legacy_v3_storyboard.html`.

## H-GEN-001J · Condiciones iniciales del Big Bang

- **Lo que hay.** El storyboard dice que la energía sellada entre S₀ y S₁,₀₀₁ «se libera como el depósito del Big Bang»; el repositorio tiene Florencia (S₁,₀₀₁), el diccionario tras la unidad y el fondo ECV–MCV, por separado.
- **Lo que falta.** Qué cantidades pasan del régimen pregeométrico al cosmológico sin introducirse después como condiciones arbitrarias: presupuesto, masa residual, energía sellada y propagante, inhomogeneidades, grados de libertad, escalas, constantes selladas y condiciones de emergencia temporal (acta, §12).
- **Primer paso.** Una tabla de esas cantidades con su origen actual en el repositorio: postulado, mecanismo, derivación o resultado computacional. El reservorio de #106 (§4b, abierta) solo da fracciones adimensionales del presupuesto: le faltan la unidad física de la energía sellada, el volumen del empalme V_BB y la fracción conservada η_res.
- **Mecanismos.** `core/florencia.py`, `core/s_post_unit.py`, `cosmology/ecv_mcv_direction.py`, `cosmology/ecv_mcv_equilibrium.py`.
- **Fuentes históricas.** `viewer/legacy_v3_storyboard.html`.
