# H-GEN-001 — Génesis energética del soporte dimensional (expediente abierto el 19-dic-2026)

**Procedencia.** Acta del autor del 19-dic, §6 (`docs/decisiones_autor_2026-12-19.md`): «Autorizo abrir un expediente de
investigación complementario a H-BRIDGE-001».
- **Mapa.** `docs/h_gen_001_mapa.yaml`. Lo valida `scripts/check_h_gen_001.py`; su vista es `docs/h_gen_001_mapa.md`.
- **Naturaleza.** Expediente de investigación. Las correspondencias con el repositorio son de este expediente; las
  formulaciones del autor son las del acta. No cambia el canon, el registro de hipótesis ni ninguna prueba congelada.

## 1. La pregunta (literal)

> ¿Puede la autoatracción de la masa primordial, mediante su polarización, sus colisiones y la transformación energética
> con creación y sellado simultáneos, generar las condiciones necesarias para la constitución, expansión y saturación de
> las dimensiones?

## 2. Reglas del expediente

- **Pruebas congeladas.** No se modifican para introducir estas propuestas (acta, §6): T-CONV-2, T-CASC-1, R6 y R8.
- **Saturación.** La apertura por saturación (G) se investiga aparte del protocolo ciego T-CASC-1 (acta, §8).
- **Interpretaciones del autor.** La creación y el sellado simultáneos (§4), la D-2 (§5), el giro (§9) y el reservorio
  ECV–MCV (§11) orientan la investigación. No entran en el canon sin consultar al autor (§13).
- **Estatuto de cada resultado.** Se separan postulados, mecanismos, derivaciones y resultados computacionales (acta,
  §12). Los estados del mapa lo registran: `mecanismo-parcial`, `solo-cronologia` y `sin-formular`.
- **Energía.** «No utilices automáticamente E=mc² antes del régimen donde esa relación queda establecida en el modelo»
  (acta, §4). La revisión que acompaña al acta advierte, además, de no contar dos veces la misma transformación.
- **Controles.** Cada control declara al menos un mutante que lo hace fallar (plan de pruebas).

## 3. La cronología del repositorio

Las posiciones son las de `S_SEALS` en `mcmc_ontology/constants.py` (claves de la v32 y posiciones de la v35, Tabla F.1).
Las frases son literales de `viewer/legacy_v3_storyboard.html`, la visualización original que cita el acta.

| S | Estación | El storyboard (literal) | Subexpediente |
|---|---|---|---|
| 0.001 | C0: «Emergencia Mp/Ep, V0D, proto-gravedad» | — | A |
| 0.009 | C1, sello de V0D | «La expansión del punto se sella. Toda la tensión V0D queda codificada como umbral.» | E |
| 0.010 | V1D: «Nace la línea (S_0,010): partícula/antipartícula» | «Del punto sellado nace la línea. PP y AP permanecen pegadas en el centro y colisionan; la energía de sus aniquilaciones construye la línea hacia los extremos. v(S) crece al alejarse de la gravedad pre-embrionaria.» | A, B, E |
| 0.099 | C2, sello de c | «Las colisiones PP/AP estabilizan una velocidad característica que se fija como constante universal c.» | F |
| 0.100 | V2D: «Nace el plano (S_0,100): giro y rotación» | «Desde la línea sellada, el plano se despliega por barrido. PP y AP giran en sentidos opuestos; la energía rota creando espacio plano progresivamente, no aparece completo de golpe.» | H |
| 0.999 | C3, sello de c² | «E² = m²c⁴ + c²\|p\|² se regulariza. Aparece el mass gap ontológico: energía mínima para excitaciones estables.» | G |
| 1.000 | V3D | «El plano se abre en volumen. Tres direcciones ortogonales.» | I |
| 1.001 | C4, umbral de Florencia | «La energía sellada durante S0→S1,001 se libera como el depósito del Big Bang: toda la masa primordial convertida hasta aquí actúa como combustible.» | D, J |

## 4. PP y AP: discrepancias documentales (acta, §5)

El acta pide registrarlas y usar como referencia prioritaria la aclaración del autor del 19-dic.

**Lo que hay en el repositorio.**
- **El centro.** El storyboard pone a PP y AP «fundidas en el centro» y «pegadas en el centro». Coincide con la
  aclaración del autor: la masa sigue concentrada en el centro mientras la línea se extiende.
- **Los extremos.** Ningún fichero del repositorio pone a PP y AP en los extremos. La frase del storyboard que habla de
  extremos dice que la energía «construye la línea hacia los extremos»: se refiere a la línea, no a PP y AP. Si la
  formulación de los extremos está en una fuente externa (el Tratado o versiones anteriores), falta añadirla con su
  referencia.
- **La D-2 del registro** pregunta «¿PP y AP son dos lugares del soporte o dos estados internos de un mismo punto?». La
  lectura de «lugares» las pondría en sitios distintos. La aclaración del autor las toma como diferenciaciones internas,
  anteriores a una separación espacial clásica.

**Ambigüedades del propio storyboard.**
- **El giro en V2D.** El texto dice que PP y AP «giran en sentidos opuestos», pero el dibujo gira el par como un sólido:
  «they rotate together, but still co-located», en un comentario del código. Es corrotación del par, aunque los dos
  extremos se muevan en direcciones opuestas. H-GEN-001H compara las dos lecturas (acta, §9).
- **Los nombres.** La cronología llama a V1D «partícula/antipartícula», y el storyboard habla de «aniquilaciones». La
  representación microfísica sigue pendiente (acta, §5): dos excitaciones, dos poblaciones, dos modos del mismo campo o
  una configuración colectiva polarizada.

## 5. El mapa

| Estado | Subexpedientes |
|---|---|
| `mecanismo-parcial` | A (orientación hacia Mp), C (presupuesto T₀ y reparto del reloj), E y I (habilitación de R6, sin desarrollo), G (cascada de R6 y apertura por saturación, #99; continuación en #106), H (modelo mínimo de giro, #101; movimiento interno en #108) |
| `solo-cronologia` | B (PP y AP), F (sello de c) |
| `sin-formular` | D (relación entre creación y sellado; χ∞_n de la v32 como candidata sin dinámica), J (transferencia al Big Bang) |

El detalle de cada subexpediente (lo que hay, lo que falta, primer paso, mecanismos y fuentes) está en
`docs/h_gen_001_mapa.md`.

## 6. Orden de trabajo

Sigue el §13 del acta, que permite avanzar en paralelo en las investigaciones independientes. Al 22-dic, G y H tienen
su primer modelo en main (#99 y #101). Sus continuaciones, que pide el acta de continuación (§5, §6 y §8), están en
#106 y #108, abiertas. Los demás pasos siguen pendientes.

1. **G, saturación y apertura.** La realización auxiliar del §8, con sus controles y frente a R6, separada de T-CASC-1.
   Hecho en #99 (`docs/h_gen_001g_saturacion_2026-12-19.md`). La memoria, el sello y los límites, en #106.
2. **C y D, balance y sellado.** La partición del §4 en el reloj S, y si χ∞_n es un caso de R_d.
3. **H, giro de V2D.** Un modelo mínimo con las seis comparaciones del §9. Hecho en #101
   (`docs/h_gen_001h_giro_2026-12-19.md`), corregido antes de fusionarse. El movimiento interno, en #108.
4. **E e I, habilitación frente a desarrollo.** El alcance de #93 (§7).
5. **F, c_eff(S)** y su límite.
6. **J, condiciones del Big Bang.** La tabla de cantidades del §12.
7. **A y B.** La representación de PP y AP sin una distancia espacial previa (acta de continuación, §4).

## 7. Lo que no hace esta apertura

- **No propone ni implementa ningún mecanismo nuevo.** Solo ordena lo que el repositorio tiene y lo que falta.
- **No cambia** ningún estado del registro, ninguna prueba ni el canon.
