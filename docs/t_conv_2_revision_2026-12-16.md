# T-CONV-2: revisión del borrador antes de congelar (PR-C, 16-dic-2026)

**Expediente.** PR-C del estudio H-GLOBAL-001 (16-dic-2026), bloque P0, con la autorización del autor de ese día
(`docs/decisiones_autor_2026-12-16.md`, §12 de la primera respuesta). Base: `main` en `e11730c`. Modalidad M2. Principal:
computacional (IV); revisor: físico matemático (III). Una sola IA: los papeles no son revisiones independientes (manual
v0.7, §10).

**Estatuto.** Revisión de un borrador de preinscripción. **No congela nada y no corre ningún brazo.** El autor pidió
«el borrador definitivo con su SHA-256 antes de congelarlo»; su autorización «cubre su desarrollo y revisión, pero no
constituye todavía la aprobación de una preinscripción modificada».

## 1. El borrador nuevo

| | sha256 de `preregistration_draft.json` |
|---|---|
| Versión del 3-dic (en `main`) | `540f624a35e8b55c3242869cdf19adcf45e8017c33333c116376dfb0e8a11a83` |
| **Versión del 16-dic (esta rama)** | **`0b1a79b278b5fdef5c6e7d34c90130f9dade9d2c24d21e27ce4ecc61edee09ac`** |

`python scripts/run_crossing_routes.py draft` lo regenera idéntico (lo comprueba `tests/test_crossing_routes.py`). El
borrador nuevo registra a cuál sustituye (`revision_2026_12_16.supersedes_draft_sha256`).

**Qué no cambia.** La pregunta, los cuatro brazos, las mallas de f_×, |J| y κ̂, la rejilla de δ₀, la ventana
S ∈ [0.95, 1.05], las letras A, B y C, la agregación (la mejor de b y c), la marca «pendiente de D-4» del brazo a,
angular_A = 1 y el criterio de T₀ frente al reloj por defecto (instrucción del 3-dic).

**Qué cambia.** Tres cosas, todas declaradas en el borrador:

1. **Seis diagnósticos sin letra por corrida** (`rules.diagnostics_without_letter_2026_12_16`, §4.1–4.6 del acta):
   - 4.1 existencia: todos los cruces con su dirección y los de un detector independiente;
   - 4.2 monotonía angular: tramos en que θ baja mientras el reloj avanza, bajada total, retroceso tras el máximo y
     monotonía del propio reloj (sin ella, «el S del cruce» no está bien definido);
   - 4.3 persistencia: longitud en S del lado de Ep, su fracción tras el primer cruce, regresos y lado final;
   - 4.4 tensiones (las definiciones de PR-B, §4): T₀ frente al reloj por defecto (criterio) y frente a c̄δ₀³ (aparte),
     trabajo de los acoplos (W_J + W_conv + W_tilt)/T₀ y residual 1 − f al final del descenso;
   - 4.5 Florencia: cada cambio de signo de ⟨γ_S⟩ = ρ²·cos 2θ se clasifica como coincidente con un cruce de θ o no;
   - 4.6 controles y oráculos (abajo).
2. **Dos puertas numéricas** (`rules.numeric_gates_2026_12_16`), que solo pueden llevar a INDETERMINADO:
   - detector independiente: el primer cruce según θ y según el signo de χ = (φ_M − φ_E)/√2 (que se anula en θ = π/4
     con ρ > 0) debe existir en los dos o en ninguno y diferir como mucho en el paso local de S;
   - refinamiento del paso: las celdas con el primer cruce en [0.85, 1.15] se repiten con la mitad de `d_sigma_hat`; si
     el cruce se mueve más de 1e-3 o desaparece, INDETERMINADO.
3. **Oráculos previos a congelar, sin correr ningún brazo** (`pre_freeze_oracles`), todos superados:

| δ₀ | cruza | θ_max | detectores | identidad | reloj monótono | residual/T₀ | J = 0 y κ̂ = 0 idénticos | ΔS_final con paso/2 |
|---|---|---|---|---|---|---|---|---|
| 0.003 | no | 0 | de acuerdo | sí | sí | 9.94×10⁻⁴ | sí | 5.7×10⁻⁶ |
| 0.01 | no | 0 | de acuerdo | sí | sí | 9.98×10⁻⁴ | sí | < 10⁻¹⁰ |
| 0.0554 | no | 0 | de acuerdo | sí | sí | 9.98×10⁻⁴ | sí | < 10⁻¹⁰ |

   Sintéticos: el control d cruza en S_diag = 1.0 exacto; en un perfil transitorio los dos detectores coinciden, la
   persistencia reproduce la forma analítica a 1.0×10⁻⁸ y la clasificación de Florencia da dos coincidencias.

## 2. Por qué estas piezas

- **El detector independiente** evita que un cruce sea un artefacto de interpolar θ: χ cambia de signo exactamente en
  θ = π/4 si ρ > 0, y se interpola en otra variable.
- **El refinamiento** evita que un cruce cerca de la ventana dependa del paso. En el reloj por defecto el estado final
  apenas depende de él (5.7×10⁻⁶ en δ₀ = 0.003, por el criterio de parada).
- **La monotonía del reloj** es una condición para leer «el S del cruce»: con trabajo de los acoplos, S = f − f₀ + W/T₀ y
  f podría no ser monótono.
- **La clasificación de Florencia** es una comprobación de coherencia: en C4 con ρ > 0, cos 2θ = 0 ⟺ θ = π/4, así que el
  cruce es necesario y suficiente para el cambio de signo de ⟨γ_S⟩. No decide si el cruce **es** el disparador (H4 del
  Ap. J): eso sigue siendo una hipótesis.

## 3. Objeciones

1. **¿Cambian las puertas la letra?** Solo pueden convertir A o B en INDETERMINADO. Si el autor prefiere que se publiquen
   sin efecto en la letra, basta con quitarlas de `gate_failures` antes de congelar (punto de revisión 8 del borrador).
2. **¿Se ha mirado algo de los brazos?** No. Los controles nulos (J = 0, κ̂ = 0) no están en las mallas y reproducen el
   reloj por defecto bit a bit; el brazo a no se ha corrido ni en su punto nulo (con A = 1 eso ya enseñaría su conducta).
3. **¿Y el integrador?** El reloj integra con RK4 de paso fijo. El refinamiento del paso es la comprobación declarada; un
   integrador alternativo (adaptativo) para el reloj por defecto queda propuesto para Claude Code (punto 10).

## 4. Estados

| Dimensión | Estado |
|---|---|
| Ontología | Definida (Prop. 3.5, Def. 2.2, lema de no-cruce); la D-4 sigue abierta |
| Matemática | Las identidades usadas (χ = 0 ⟺ θ = π/4 con ρ > 0; S = f − f₀ + W/T₀) son exactas |
| Física | Pendiente: la prueba no se ha corrido |
| Computación | Implementada y con test sintético; oráculos del reloj por defecto superados |
| Empiria | No aplica (recorrido interno del reloj, E8) |

## 5. Lo que necesita el autor

**Aprobar o corregir el borrador `0b1a79b2…`** (citando su sha256 en `docs/aprobacion_autor_t_conv_2.md`, como exige el
script). Al aprobarlo puede decidir también si las dos puertas nuevas afectan a la letra (como están) o se publican sin
efecto. La D-4 (signo de la parte orientada a lo largo de S) sigue abierta y ninguna letra la decide.

## 6. Revisión cruzada por Claude Code

1. **Hipótesis.** Los diagnósticos y las puertas miden lo que dicen sin tocar la letra salvo hacia INDETERMINADO.
2. **Fundamento ontológico.** Prop. 3.5 (cruce de la diagonal en S ≃ 1), Def. 2.2, lema de no-cruce, Teo. 4.5, Def. 3.3,
   H4 del Ap. J.
3. **Ecuaciones.** χ = (φ_M − φ_E)/√2; ⟨γ_S⟩ = ρ²·cos 2θ; S = f − f₀ + (W_J + W_conv + W_tilt)/T₀.
4. **Supuestos.** Reloj clásico por defecto (rayo θ_nuc = 0, punto de escape, RK4 con `d_sigma_hat` = 5e-4).
5. **Archivos.** `core/crossing_routes.py`, `scripts/run_crossing_routes.py`, `tests/test_crossing_diagnostics.py`,
   `results/2026-12-02_crossing_routes/preregistration_draft.{json,md}`, este documento, el acta, la fila
   `rutas-de-cruce-t-conv-2` y el CHANGELOG.
6. **Comandos.** `pytest tests/test_crossing_diagnostics.py tests/test_crossing_routes.py`;
   `python scripts/run_crossing_routes.py draft` (debe dar `0b1a79b2…`). **No ejecutar `prereg` ni `run`.**
7. **Resultados.** Tabla de oráculos de la §1.
8. **Incertidumbres.** Las cifras del borrador se redondean a seis cifras (y las diferencias a 1e-10) para que se
   regenere idéntico en otra máquina; conviene comprobarlo en otra plataforma.
9. **Errores que buscar.** La dirección del detector χ (θ sube ⟺ χ pasa de + a no +); la tolerancia del paso local; que
   `gate_failures` no penalice filas antiguas sin los campos nuevos; que el refinamiento use la misma configuración del
   brazo con solo el paso cambiado.
10. **Experimentos alternativos.** Integrar el reloj por defecto con un integrador adaptativo (solve_ivp, tolerancias
    estrictas) y comparar f(σ) y el S final; repetir los oráculos con `d_sigma_hat` = 1e-3.
11. **Consecuencias.** Ninguna hasta que el autor apruebe y se corra; después, A en b o c daría a H-CONV-1 un mecanismo y
    fijaría κ; C o B en ambos dejaría la Prop. 3.5 para la D-3.
12. **Refutación (del instrumento).** Un perfil sintético donde los dos detectores discrepen más que el paso local, o un
    control nulo que no reproduzca el reloj por defecto.
