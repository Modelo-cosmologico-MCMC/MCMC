# T-CONV-2 — Salidas sin letra (acta del 19-dic, §1)

Preinscripción `064678130b505e2f18a7e0b2c38f50c0433460724ebc9868e712a638e7724f89`; definiciones en `docs/t_conv_2_salidas_sin_letra_2026-12-19.md` (`a00a9c00…`, escritas antes de correr). Sin letra: la letra está en `analysis.json`.

## Brazo a

| Salida | Valor |
|---|---|
| Configuraciones | 78 |
| Cruzan hacia arriba | 0 (con cruces hacia abajo: 0) |
| S del primer cruce (rango) | None |
| S del último cruce (rango) | None |
| Primer cruce frente a S = 1 | {'antes': 0, 'en': 0, 'después': 0} |
| Primer cruce frente a S = 1.001 | {'antes': 0, 'en': 0, 'después': 0} |
| Lado en S = 1 / S = 1.001 | {'Mp': 0, 'Ep': 0, 'fuera del recorrido': 78} / {'Mp': 0, 'Ep': 0, 'fuera del recorrido': 78} |
| θ monótona / reloj monótono | 78 / 78 |
| Terminan del lado de Ep | 0 |
| Retrocesos (configuraciones, cruces hacia abajo) | 0, 0 |
| T₀/T₀ completa por defecto − 1 | [-0.2214324623359306, -0.06786195556605479] |
| T₀/serie de PR-B − 1 | [-0.2215205412657949, -0.06786197090669444] |
| Trabajo/T₀ y residual | [0.04233402853841135, 0.2892815529110363], [0.000989541818735007, 0.0009999816715370313] |
| Robustez | {'resolution_outcomes': {'sin_cruce_estable': 78}, 'unresolved': 0, 'adopted_h4': 0, 'not_reproduced': 0} |
| Florencia (clasificación) | {'gamma_sign_changes': 0, 'theta_crossings': 0, 'coincide': 0, 'gamma_without_theta': 0, 'theta_without_gamma': 0} |
| dK/dS en el primer cruce (B, β=−1, β=1, Basal) | {'B': None, 'beta_-1': None, 'beta_1': None, 'basal': None} |

Por δ₀ (dependencia con la imperfección inicial):

| δ₀ | Cruzan | Escalas que cruzan | S del primer cruce |
|---|---|---|---|
| 0.003 | 0/26 | [] | None |
| 0.01 | 0/26 | [] | None |
| 0.0554 | 0/26 | [] | None |

## Brazo b

| Salida | Valor |
|---|---|
| Configuraciones | 75 |
| Cruzan hacia arriba | 54 (con cruces hacia abajo: 54) |
| S del primer cruce (rango) | [0.018772424224133465, 0.8859845409853276] |
| S del último cruce (rango) | [0.6073710392590662, 0.9302235613354443] |
| Primer cruce frente a S = 1 | {'antes': 54, 'en': 0, 'después': 0} |
| Primer cruce frente a S = 1.001 | {'antes': 54, 'en': 0, 'después': 0} |
| Lado en S = 1 / S = 1.001 | {'Mp': 0, 'Ep': 0, 'fuera del recorrido': 75} / {'Mp': 0, 'Ep': 0, 'fuera del recorrido': 75} |
| θ monótona / reloj monótono | 0 / 73 |
| Terminan del lado de Ep | 0 |
| Retrocesos (configuraciones, cruces hacia abajo) | 54, 54 |
| T₀/T₀ completa por defecto − 1 | [-1.1102230246251565e-16, 2.220446049250313e-16] |
| T₀/serie de PR-B − 1 | [-0.00011312946610708696, -1.6457475937592392e-08] |
| Trabajo/T₀ y residual | [-0.02679569625214422, 2017.1978816344845], [0.0009814919432998837, 0.24167078863101132] |
| Robustez | {'resolution_outcomes': {'sin_cruce_estable': 19, 'estable_h4': 6, 'estable_h2': 2, 'corrida_refinada_invalida': 48}, 'unresolved': 48, 'adopted_h4': 0, 'not_reproduced': 0} |
| Florencia (clasificación) | {'gamma_sign_changes': 108, 'theta_crossings': 108, 'coincide': 108, 'gamma_without_theta': 0, 'theta_without_gamma': 0} |
| dK/dS en el primer cruce (B, β=−1, β=1, Basal) | {'B': [-50.515687915362825, -1.4996127385800058], 'beta_-1': [-2.020582816858121e-10, -5.99831825826685e-12], 'beta_1': [-101.03137583052359, -2.999225477154013], 'basal': [-35.71998548151059, -1.0603863366111979]} |

Por δ₀ (dependencia con la imperfección inicial):

| δ₀ | Cruzan | Escalas que cruzan | S del primer cruce |
|---|---|---|---|
| 0.003 | 18/25 | [1.46635, 1.70998, 1.99408, 2.32539, 2.71174, 3.16228, 3.68767, 4.30036, 5.01484, 5.84804, 6.81966, 7.95271, 9.27401, 10.81484, 12.61167, 14.70703, 17.15053, 20.0] | [0.027284341273277578, 0.8859845409853276] |
| 0.01 | 18/25 | [1.46635, 1.70998, 1.99408, 2.32539, 2.71174, 3.16228, 3.68767, 4.30036, 5.01484, 5.84804, 6.81966, 7.95271, 9.27401, 10.81484, 12.61167, 14.70703, 17.15053, 20.0] | [0.023929936179266312, 0.8297649416804239] |
| 0.0554 | 18/25 | [1.46635, 1.70998, 1.99408, 2.32539, 2.71174, 3.16228, 3.68767, 4.30036, 5.01484, 5.84804, 6.81966, 7.95271, 9.27401, 10.81484, 12.61167, 14.70703, 17.15053, 20.0] | [0.018772424224133465, 0.736001238779837] |

## Brazo c

| Salida | Valor |
|---|---|
| Configuraciones | 75 |
| Cruzan hacia arriba | 31 (con cruces hacia abajo: 9) |
| S del primer cruce (rango) | [0.036773132324838004, 0.8640573981214815] |
| S del último cruce (rango) | [0.036773132324838004, 0.9305151354758894] |
| Primer cruce frente a S = 1 | {'antes': 31, 'en': 0, 'después': 0} |
| Primer cruce frente a S = 1.001 | {'antes': 31, 'en': 0, 'después': 0} |
| Lado en S = 1 / S = 1.001 | {'Mp': 0, 'Ep': 0, 'fuera del recorrido': 75} / {'Mp': 0, 'Ep': 0, 'fuera del recorrido': 75} |
| θ monótona / reloj monótono | 10 / 53 |
| Terminan del lado de Ep | 22 |
| Retrocesos (configuraciones, cruces hacia abajo) | 9, 9 |
| T₀/T₀ completa por defecto − 1 | [-1.1102230246251565e-16, 2.220446049250313e-16] |
| T₀/serie de PR-B − 1 | [-0.00011312946610708696, -1.6457475937592392e-08] |
| Trabajo/T₀ y residual | [-0.819374374883293, 216.566433823382], [0.000988941577964364, 20543.369891625764] |
| Robustez | {'resolution_outcomes': {'sin_cruce_estable': 42, 'estable_h2': 2, 'estable_h4': 6, 'corrida_refinada_invalida': 25}, 'unresolved': 25, 'adopted_h4': 0, 'not_reproduced': 0} |
| Florencia (clasificación) | {'gamma_sign_changes': 40, 'theta_crossings': 40, 'coincide': 40, 'gamma_without_theta': 0, 'theta_without_gamma': 0} |
| dK/dS en el primer cruce (B, β=−1, β=1, Basal) | {'B': [-3.048916585496636, -0.781706056847831], 'beta_-1': [-1.2195396552869031e-11, -3.1267550566608968e-12], 'beta_1': [-6.097833170981076, -1.5634121136925352], 'basal': [-2.155909592892148, -0.5527496536956319]} |

Por δ₀ (dependencia con la imperfección inicial):

| δ₀ | Cruzan | Escalas que cruzan | S del primer cruce |
|---|---|---|---|
| 0.003 | 10/25 | [2.11474, 2.71442, 3.48414, 4.47214, 5.74029, 7.36806, 9.45742, 12.13924, 15.58156, 20.0] | [0.45032990252590394, 0.8640573981214815] |
| 0.01 | 10/25 | [2.11474, 2.71442, 3.48414, 4.47214, 5.74029, 7.36806, 9.45742, 12.13924, 15.58156, 20.0] | [0.3286250357052106, 0.7834327199587356] |
| 0.0554 | 11/25 | [1.64755, 2.11474, 2.71442, 3.48414, 4.47214, 5.74029, 7.36806, 9.45742, 12.13924, 15.58156, 20.0] | [0.036773132324838004, 0.7448790339200732] |

