# T-CASC-1 — Integrador independiente sobre las corridas públicas de R6

comprobación del instrumento previa a congelar: integrador independiente sobre las corridas públicas de la ronda 2 de R6 (λ del canon); ninguna ley de T-CASC-1.

Fuente: acta del 18-dic, §2 (docs/decisiones_autor_2026-12-18.md). Umbrales declarados antes de medir: `{"S_rel": 0.0001, "ratio_rel": 0.0001, "constants_rel": 1e-09, "y_min_abs": 1e-06}`; rtol = 1e-10.

| δ₀ | método | pasos | nfev | S de los gatillos (independiente) | dif. rel. frente a base | frente a h/2 | lectura | acuerdo |
|---|---|---|---|---|---|---|---|---|
| 0.003 | DOP853 | 7347 | 115462 | 0.00866182, 0.09783686, 0.99006360 | 2.03e-06 | 5.76e-07 | A | sí |
| 0.003 | RK45 | 14480 | 97843 | 0.00866182, 0.09783686, 0.99006360 | 2.03e-06 | 5.76e-07 | A | sí |
| 0.01 | DOP853 | 7399 | 116194 | 0.00867500, 0.09784712, 0.99006372 | 1.36e-07 | 4.75e-08 | A | sí |
| 0.01 | RK45 | 14590 | 98587 | 0.00867500, 0.09784712, 0.99006372 | 1.36e-07 | 4.74e-08 | A | sí |
| 0.0554 | DOP853 | 7747 | 121366 | 0.00870554, 0.09787152, 0.99006399 | 2.23e-06 | 8.10e-07 | A | sí |
| 0.0554 | RK45 | 15267 | 103429 | 0.00870554, 0.09787152, 0.99006399 | 2.23e-06 | 8.10e-07 | A | sí |

| δ₀ | T₀ (dif. rel.) | pesos (dif. rel.) | T_total (dif. rel.) | mínimo (dif. abs.) | constantes |
|---|---|---|---|---|---|
| 0.003 | 1.8e-15 | 2.0e-15 | 1.6e-15 | 1.4e-14 | pasan |
| 0.01 | 5.8e-16 | 6.6e-16 | 4.0e-16 | 1.6e-15 | pasan |
| 0.0554 | 6.1e-16 | 5.7e-16 | 2.3e-16 | 1.3e-15 | pasan |

## Suelo de las amplitudes y representaciones

| δ₀ | mín. ln q̂_k (flujo independiente) | ¿subnormal en lineal? | ronda 1 (lineal) | ¿utilizable? | dif. rel. de S frente a la ronda 2 |
|---|---|---|---|---|---|
| 0.003 | -33.9, -603.4, -15.2 | no | descenso completado (velocidad proyectada ≈ 0 y ninguna dirección sembrada inestable) | sí | 1.0e-09 |
| 0.01 | -37.6, -680.8, -15.3 | no | descenso completado (velocidad proyectada ≈ 0 y ninguna dirección sembrada inestable) | sí | 2.5e-08 |
| 0.0554 | -61.4, -1168.6, -16.5 | sí | max_sigma_hat o max_steps agotado | no | — |

**Resultado.** Constantes: pasan. Acuerdo con las corridas públicas: sí. Representaciones, donde la lineal es utilizable (0.003, 0.01): coinciden. all_pass = True.

## Limitaciones

- las constantes de la configuración (δ0, m̄, b̄, ē, C0, G, θ_g, Δ_g, semillas, λ) se leen de las corridas públicas: lo independiente es el modelo escrito desde las formas, sus derivadas, el mínimo y el integrador
- la definición del gatillo (autovalor del hessiano reducido con mayor componente en q_k) es la declarada; un error en esa definición no lo detecta esta comprobación
- el S de un evento se lee de S integrado; el f = (V_inicio − V)/T_total en el mismo punto se publica al lado
- solo dos métodos explícitos: Radau y LSODA fallan en la apertura rápida de V2D (Radau: paso mínimo agotado en la apertura de V2D (σ̂ ≈ 1.75); LSODA: desbordamiento en una iteración)
- se reducen las ecuaciones a φ̂_E = 0 tras comprobar que la proyección lo mantiene en la frontera; una trayectoria que saliera de ella la marcaría `boundary_ok = False`
