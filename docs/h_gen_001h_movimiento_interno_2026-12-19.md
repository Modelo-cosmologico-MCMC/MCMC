# H-GEN-001H, continuación: giro colectivo con movimiento interno y colisiones dentro y entre poblaciones (19-dic-2026, tarde)

**Expediente.** H-GEN-001H, «Giro, rotación y evolución de V2D». Continúa #101 como pide el acta de continuación del
autor del 19-dic, §6 (`docs/decisiones_autor_2026-12-19_continuacion.md`).
- **Naturaleza.** Comprobación interna (E8), sin datos, con parámetros ilustrativos. No entra en el canon.
- **Código.** `core/rotation_internal.py`; tests en `tests/test_rotation_internal.py`, con mutantes.

## 1. Lo que pide el acta (literal)

> Investiga una configuración de giro colectivo acompañada de movimiento relativo interno, compresión, dispersión y
> colisiones radiales.
>
> Incluye colisiones dentro de PP, dentro de AP y entre ambas poblaciones. No presupongas que la corrotación elimina todas
> las colisiones físicas.

## 2. El modelo

PP y AP, de masa ½ cada una, comparten un anillo de radio R alrededor de la masa central, como en #101. Lo nuevo es que
cada población tiene una dispersión de velocidades σ_X²: movimientos al azar en todas las direcciones, también radiales.

| Qué | Cómo |
|---|---|
| Colisiones entre poblaciones | ν_PA = n·s·√(R²(Ω_P − Ω_A)² + σ_P² + σ_A²), la velocidad relativa total de la revisión. Igualan los giros, conservando el momento angular; de la energía que quitan al giro relativo, la fracción ε_tr se transforma y el resto calienta la dispersión |
| Colisiones dentro de cada población | ν_XX = n·s·√(2σ_X²), solo con la dispersión; inelásticas, transforman energía de la dispersión |
| Compresión | la dispersión sostiene el anillo como una presión, y al contraerse este la calienta (dσ²/dt = −2σ²·Ṙ/R) |
| Energía | E_rot + E_rad + U + K_int + E_tr se conserva a 10⁻¹⁰ |

**Control.** Con ε_tr = 1 (nada calienta) y sin dispersión, el modelo es exactamente el de #101. La contrarrotación cae
en t = 1.4012 y transforma 1.23649; el caso mixto normalizado transforma 0.111783. Son los valores corregidos de #101.

## 3. Resultados

| Caso | Estado | Transformado | Entre poblaciones | Dentro de cada una |
|---|---|---|---|---|
| Corrotación sin dispersión | anillo ligado | 0 | 0 | 0 |
| Corrotación con dispersión (σ² total 0.2) | anillo ligado | 0.0386 | 0 | 0.0386 |
| Contrarrotación con dispersión | colapso (t = 4.90) | 7.70 (con R_min = 0.05) | 0.28 | 7.42 |
| Giro colectivo con parte relativa y dispersión | anillo ligado | 0.162 | 0.049 | 0.113 |

**Lectura, sin presuponer el resultado.**
- **La corrotación colisiona si hay movimiento interno.**
  - Con dispersión, las colisiones dentro de cada población y entre las dos siguen al final: ν_PA = 0.18 y ν_intra = 0.36.
    La corrotación transforma energía y el anillo sigue ligado.
  - Que la corrotación de #101 no colisione era una consecuencia de su frecuencia de colisión, no de la física del giro.
- **La compresión alimenta la transformación.**
  - Las colisiones dentro de cada población enfrían la dispersión, y el anillo pierde presión.
  - Al oscilar y contraerse, la compresión vuelve a calentarla.
  - La transformación sigue a un ritmo lento al final, 2.7·10⁻⁴ por unidad de tiempo en la corrotación, y lo que
    transforma sale en parte de la caída hacia el centro.
- **La presión retrasa el colapso de la contrarrotación**, de t = 1.40 a 4.90; con colisiones que calientan, 4.52 aunque se
  empiece en frío. No lo evita.
  - Lo transformado al llegar a R_min depende del corte, como en #101: 3.27, 7.70 y 20.2 con R_min = 0.1, 0.05 y 0.02.
- **El giro colectivo con una parte relativa transforma por los dos canales** y el anillo queda ligado. Es la
  configuración mixta que la revisión propone estudiar: el giro colectivo da estabilidad, y el movimiento relativo y la
  dispersión dan la transformación.

## 4. Lo que no se hace y limitaciones

- **Un solo radio para las dos poblaciones.** No hay movimiento radial relativo medio entre PP y AP: el movimiento radial
  relativo está en la dispersión.
- **El movimiento radial medio no se amortigua.** El anillo oscila; el radio final es una fase de la oscilación.
- **Sin destinos.** E_tr es el total transformado; el reparto entre crear, sellar y propagarse no se modela aquí.
- **Parámetros ilustrativos** (ε_tr, ε_in, n·s); nada se deriva.

## 5. Decisiones pendientes del autor

- **El movimiento interno.** ¿Es la dispersión de PP y AP la «masa que continúa colisionando consigo misma» de tu
  explicación? En el modelo es lo que mantiene las colisiones en corrotación.
- **La configuración mixta** (giro colectivo con movimiento relativo interno): ¿es la que corresponde a V2D?
