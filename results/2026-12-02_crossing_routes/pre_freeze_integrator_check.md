# T-CONV-2 — integradores adaptativos frente al reloj del repositorio (antes de congelar)

comprobación previa a congelar T-CONV-2 con integradores adaptativos independientes (acta del 17-dic, §1.5); ningún brazo corrido.

Umbrales de acuerdo declarados: {'rho_rel': 1e-06, 'theta_abs': 1e-09, 'chi_rel': 1e-06, 'S_abs': 1e-06, 'T_rel': 1e-06, 'V_rel': 1e-06}; rtol = 1e-10.

**Pasa todo: sí.**

| δ₀ | método | éxito | evaluaciones | ρ (rel) | θ (abs) | χ (rel) | S (abs) | T (rel) | V (rel) | acuerdo |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.003 | RK45 | True | 470 | 1.9e-10 | 0.0e+00 | 1.9e-10 | 1.0e-09 | 5.9e-09 | 1.1e-09 | True |
| 0.003 | DOP853 | True | 449 | 1.3e-10 | 0.0e+00 | 1.3e-10 | 7.1e-11 | 2.8e-08 | 1.1e-09 | True |
| 0.003 | Radau | True | 3056 | 1.2e-11 | 0.0e+00 | 1.2e-11 | 4.1e-11 | 1.4e-09 | 1.1e-09 | True |
| 0.003 | BDF | True | 653 | 2.1e-10 | 0.0e+00 | 2.1e-10 | 1.1e-09 | 3.9e-08 | 1.2e-09 | True |
| 0.003 | repositorio (RK4) | — | 6100 | — | — | — | — | — | — | — |
| 0.01 | RK45 | True | 500 | 2.8e-10 | 0.0e+00 | 2.8e-10 | 1.5e-09 | 5.7e-09 | 8.7e-10 | True |
| 0.01 | DOP853 | True | 446 | 1.5e-10 | 0.0e+00 | 1.5e-10 | 7.1e-11 | 3.3e-08 | 1.5e-10 | True |
| 0.01 | Radau | True | 3373 | 1.8e-11 | 0.0e+00 | 1.8e-11 | 3.6e-11 | 8.3e-10 | 8.6e-11 | True |
| 0.01 | BDF | True | 684 | 3.1e-10 | 0.0e+00 | 3.1e-10 | 1.7e-09 | 4.3e-08 | 1.6e-09 | True |
| 0.01 | repositorio (RK4) | — | 6616 | — | — | — | — | — | — | — |
| 0.0554 | RK45 | True | 614 | 5.6e-10 | 0.0e+00 | 5.6e-10 | 2.4e-09 | 5.8e-09 | 1.4e-09 | True |
| 0.0554 | DOP853 | True | 506 | 7.8e-11 | 0.0e+00 | 7.8e-11 | 8.4e-11 | 1.8e-08 | 2.9e-10 | True |
| 0.0554 | Radau | True | 4204 | 1.3e-11 | 0.0e+00 | 1.3e-11 | 3.0e-11 | 1.1e-09 | 6.1e-11 | True |
| 0.0554 | BDF | True | 866 | 4.1e-10 | 0.0e+00 | 4.1e-10 | 1.1e-09 | 4.3e-08 | 1.6e-09 | True |
| 0.0554 | repositorio (RK4) | — | 10208 | — | — | — | — | — | — | — |

Configuración recalculada de forma independiente: δ₀ = 0.003: T₀ 8.1e-16 (rel), ρ_esc 1.6e-12 (rel), parámetros iguales True; δ₀ = 0.01: T₀ 4.4e-16 (rel), ρ_esc 6.3e-14 (rel), parámetros iguales True; δ₀ = 0.0554: T₀ 1.5e-16 (rel), ρ_esc 3.4e-14 (rel), parámetros iguales True.

Controles nulos (J = 0, κ̂ = 0) idénticos al reloj por defecto: {'0.003': True, '0.01': True, '0.0554': True}.

- Rotación uniforme: evento en σ = 1.121997376282 frente a 1.121997376282 (error 4.4e-16).
- Excursión estrecha (anchura 0.002, muestreo 0.005): eventos ['0.602053246', '0.602946754'] frente a los exactos ['0.602053246', '0.602946754']; el detector por muestras la ve: False; marca de riesgo: False. una excursión más estrecha que el muestreo y sin rastro en las muestras vecinas no se detecta desde la trayectoria registrada; la detección de eventos sí. Es la limitación declarada de las puertas de resolución.

Radau y BDF se corren siempre; compara sus evaluaciones con las de RK45 y DOP853 para ver si hay rigidez.
