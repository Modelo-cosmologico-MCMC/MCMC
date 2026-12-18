# T-CONV-2: revisión final del instrumento antes de congelar (17-dic-2026)

**Expediente.** Revisión final de T-CONV-2 (H-CONV-1 y H-FLOR-1; eslabón E7 de H-BRIDGE-001), en la rama de PR-C (#84).
- **Decisión del autor.** La del 17-dic (`docs/decisiones_autor_2026-12-17.md`, §1), tras la revisión de ChatGPT de la
  PR #84.
- **Base.** El borrador `0b1a79b2…` del 16-dic.
- **Naturaleza.** No congela nada y no corre ningún brazo.

## 1. El borrador para aprobar

| Versión | sha256 de `preregistration_draft.json` |
|---|---|
| 3-dic (en `main`) | `540f624a35e8b55c3242869cdf19adcf45e8017c33333c116376dfb0e8a11a83` |
| 16-dic (PR #84, histórica) | `0b1a79b278b5fdef5c6e7d34c90130f9dade9d2c24d21e27ce4ecc61edee09ac` |
| **17-dic (revisión final)** | **`f068611b4d8dd6154a91df29196986f60c09d50cbd54180332b9974b95cee738`** |

`python scripts/run_crossing_routes.py draft` lo regenera idéntico. Para congelarlo, la aprobación del autor tiene que
citar ese sha256 en `docs/aprobacion_autor_t_conv_2.md`. `prereg` comprueba además que exista la comprobación con
integradores adaptativos y que pase.

## 2. Qué cambia frente a `0b1a79b2…`

1. **Puertas vinculantes.** Las dos puertas del 16-dic (acuerdo de los detectores por θ y por el signo de χ, y
   estabilidad del primer cruce con h/2 a 1e-3) siguen y llevan a INDETERMINADO. Un fallo de convergencia o de detección
   es una insuficiencia computacional.
2. **h/2 en todas las configuraciones**, también las que no cruzan. Antes solo se refinaban las que tenían el primer
   cruce en [0.85, 1.15], así que una conclusión C no se refinaba nunca.
3. **Estabilidad de la clasificación**, por los dos extremos de la ventana. Si h y h/2 cumplen la tolerancia pero el
   primer cruce cambia de clase (antes, dentro o después), se corre h/4. Supera la puerta si h/4 cumple tres condiciones:
   - tiene la clase de h/2;
   - cumple la tolerancia con h/2;
   - queda a ≥ 2·|S(h/2) − S(h/4)| del borde más cercano.

   Entonces la fila adopta h/4. Si no, el resultado es INDETERMINADO.
4. **Cruces entre muestras.** El reloj registra la trayectoria cada cinco pasos, así que una excursión breve sobre la
   diagonal puede no quedar en las muestras.
   - **Cuándo se corre h/4.** Cuando la corrida con h/2 tiene un tramo en que max(θ_i, θ_{i+1}) + ½·v_loc ≥ π/4 antes de
     su primer cruce, o en todo el recorrido si no cruza. v_loc es el mayor |Δθ| del tramo y sus vecinos; es una cota
     heurística declarada.
   - **Qué exige.** h/4 no puede mostrar un cruce nuevo ni seguir con riesgo.
   - **Registro.** Toda aparición o desaparición de un cruce entre resoluciones se registra aparte.
5. **Validez de cada corrida refinada.** Debe terminar, no divergir, cumplir el balance de trabajo (la identidad de la
   Monotonía), dar valores finitos, tener los dos detectores de acuerdo y quedar dentro de C4. Que el primer cruce
   coincida no basta.
6. **Siete niveles de resultado sin letra**, cada uno por separado:
   1. existencia de cruce;
   2. cruce en la ventana;
   3. conversión persistente;
   4. conversión monótona;
   5. irreversibilidad;
   6. disparador físico de Florencia;
   7. emergencia del régimen temporal.

   Los niveles 5, 6 y 7 se declaran **no evaluables en este instrumento**:
   - el reloj clásico es determinista y no registra historias;
   - solo da la condición geométrica de Florencia, no el cambio de signatura;
   - el régimen temporal pertenece a otro eslabón.

   Se publica aparte la «condición geométrica de Florencia»: el cambio de signo de ⟨γ_S⟩ coincide con el cruce.
7. **Integradores adaptativos independientes.** Detalle en la §4.

## 3. Lo que no cambia

- la pregunta;
- la ventana S ∈ [0.95, 1.05];
- la rejilla de δ₀;
- los brazos a–d y sus mallas;
- la regla de letras y la escala única común;
- angular_A = 1 y el criterio de T₀ frente al reloj por defecto;
- la separación entre cruce, monotonía, persistencia y Florencia;
- la agregación (la mejor letra de b y c);
- la marca «pendiente de D-4» del brazo a.

## 4. Comprobación con integradores adaptativos (sin brazos)

`python scripts/check_crossing_integrators.py` → `results/2026-12-02_crossing_routes/pre_freeze_integrator_check.json`
(sha256 `63874ec9…`) y `.md`.

**Qué se reescribe de forma independiente.**
- El Basal del rayo θ = 0, sus puntos notables (con brentq) y el flujo proyectado sobre C4, con su reloj.
- T₀ y el punto de escape coinciden con los del reloj a 1e-15 y 1e-12.

**Resultados en el reloj por defecto.** RK45, DOP853, Radau y BDF (rtol = 1e-10) reproducen el RK4 de paso fijo en los
tres δ₀, en ρ, θ, χ, S, T = T₀(1 − f) y V:

| Variable | Diferencia máxima | Umbral declarado |
|---|---|---|
| ρ, χ | ≤ 5.6·10⁻¹⁰ relativa | 10⁻⁶ |
| θ | 0 (el reloj por defecto sigue el eje Mp) | 10⁻⁹ |
| S | ≤ 2.4·10⁻⁹ | 10⁻⁶ |
| T | ≤ 4.3·10⁻⁸ relativa | 10⁻⁶ |
| V | ≤ 1.6·10⁻⁹ relativa | 10⁻⁶ |

**Rigidez.** No la hay:
- RK45 y DOP853 necesitan 446–614 evaluaciones;
- Radau necesita 3056–4204 y BDF 653–866;
- el RK4 del repositorio hace 6100–10 200.

**Controles.**
- **Controles nulos.** Con J = 0 y κ̂ = 0, el resultado es idéntico al reloj por defecto bit a bit.
- **Rotación uniforme.** El evento cae en el σ exacto, con error 4·10⁻¹⁶.
- **Excursión más estrecha que el muestreo** (anchura 0.002 frente a 0.005). La detección de eventos encuentra sus dos
  cruces exactos. El detector por muestras no la ve, y la cota de riesgo tampoco la marca. **Esa es la limitación
  declarada:**
  - una excursión más estrecha que el muestreo de h/2, sin rastro en las muestras vecinas, no se puede excluir desde
    la trayectoria registrada;
  - corregirlo exigiría cambiar el registro de `core/s_clock.py`, y ese fichero lo fijan otras preinscripciones;
  - la alternativa sería h/4 en todas las configuraciones, unas siete veces el coste de h.

## 5. Oráculos previos (en el borrador, sin brazos)

- **La regla sobre 13 casos sintéticos.** Coincide con el desenlace esperado en todos, por los dos extremos de la
  ventana (en el borde bajo: 0.9502 → 0.9498 → 0.9497):
  - recuperada;
  - demasiado cerca del borde;
  - ambigua;
  - desaparición;
  - deriva;
  - riesgo confirmado;
  - aparición en h/4;
  - corrida refinada inválida.
- **El reloj por defecto con h, h/2 y, si hace falta, h/4.** «sin_cruce_estable» en los tres δ₀: sin riesgo entre
  muestras, sin apariciones y sin h/4.
- **Los oráculos del 16-dic** siguen pasando.

## 6. Tests

- **`tests/test_crossing_resolution.py` (11 tests).** Cada control con su mutante:
  - la puerta del 16-dic sola aceptaría 0.9502 → 0.9498;
  - con margen cero pasaría un S pegado al borde;
  - una corrida refinada con el mismo cruce pero inválida;
  - un Basal con la inclinación un 10 % mayor no reproduce T₀.
- **Además se comprueba:**
  - h/2 en las configuraciones sin cruce y que la fila adopta h/4 solo cuando se recupera;
  - la cota de riesgo;
  - los siete niveles;
  - el borrador y su historia;
  - que `prereg` exige la comprobación;
  - que la comparación con integradores se repite en δ₀ = 0.01.
- **Los tests del 3-dic y del 16-dic** siguen pasando.

## 7. 12 puntos para la revisión cruzada

1. **Hipótesis.** Las puertas nuevas protegen la letra de artefactos de resolución y de muestreo, sin cambiar la
   pregunta.
2. **Fundamento.** Prop. 3.5 y el lema de no-cruce. El cruce, la monotonía, la persistencia y Florencia son sucesos
   distintos.
3. **Ecuaciones.** El flujo de gradiente proyectado del reloj. La regla de la §2.3. La cota max(θ_i, θ_{i+1}) +
   ½·v_loc.
4. **Supuestos.** La cota de riesgo es heurística. El factor 2 de la separación del borde y la tolerancia 1e-3 están
   declarados.
5. **Archivos.**
   - `core/crossing_routes.py`, `scripts/run_crossing_routes.py` y `scripts/check_crossing_integrators.py`;
   - `tests/test_crossing_resolution.py`;
   - el borrador y la comprobación en `results/2026-12-02_crossing_routes/`;
   - el acta, este documento, la fila `rutas-de-cruce-t-conv-2` y el CHANGELOG.
6. **Comandos.**
   - `python scripts/check_crossing_integrators.py`
   - `python scripts/run_crossing_routes.py draft` (debe dar `f068611b…`)
   - `pytest tests/test_crossing_resolution.py tests/test_crossing_diagnostics.py tests/test_crossing_routes.py`
   - **no ejecutar `prereg` ni `run`**
7. **Resultados.** §4 y §5.
8. **Incertidumbres.** Las excursiones más estrechas que el muestreo de h/2. Si el factor 2 basta como separación.
9. **Errores que buscar.**
   - que `needs_quarter_step` deje fuera algún cambio de clase;
   - que la fila adoptada sea la de h/4 solo en el caso recuperado;
   - que `gate_failures` no penalice filas antiguas;
   - que el detector por χ y el de θ usen el mismo tramo;
   - que `T` se interprete como la tensión restante T₀(1 − f).
10. **Experimentos alternativos.**
    - h/4 en todas las configuraciones;
    - un reloj con registro en cada paso, como variante declarada;
    - repetir la comprobación con los integradores en un brazo, pero solo después de congelar.
11. **Consecuencias.** Solo cambia la robustez de la letra. Una C de T-CONV-2 ya no podrá proceder de una configuración
    sin refinar.
12. **Refutación.**
    - Un caso sintético cuyo desenlace no coincida con el declarado.
    - Un integrador adaptativo que discrepe del reloj por encima de los umbrales.
    - Una configuración en la que h/2 y h/4 den clases distintas y la fila no sea INDETERMINADO.

## 8. Lo que requiere al autor

Aprobar o corregir el borrador `f068611b4d8dd6154a91df29196986f60c09d50cbd54180332b9974b95cee738`. Lo que queda por
decidir, si se quiere cambiar antes de congelar:
- si basta la separación 2·|S(h/2) − S(h/4)|;
- si se acepta la limitación de las excursiones más estrechas que el muestreo, o se prefiere h/4 en todas las
  configuraciones.

Sin esa aprobación no se congela ni se corre ningún brazo.
