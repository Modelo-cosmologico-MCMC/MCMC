# Experimentos sin letra

Aquí viven los bancos exploratorios que el autor manda importar **separados del canon y del instrumento oficial**:

- **No es un paquete instalado.** `experiments/` no figura en `pyproject.toml`; sus tests cargan el módulo desde aquí.
- **Sin preinscripción ni letra.** Ninguna letra se lee de aquí, y `scripts/update_hypotheses.py` no tiene nada que
  proponer.
- **Fuera de los registros.** No tienen fila en el registro de hipótesis ni en el de afirmaciones mientras el autor no
  decida otra cosa.
- **Procedencia.** Cada experimento lleva un `PROCEDENCIA.json` con el sha256 de lo recibido y lo que cambió al
  importarlo.
- **Controles.** Los suyos siguen la regla de los mutantes de `validation/controls.py`: un control que no puede fallar
  no cuenta.

| experimento | origen | estado |
|---|---|---|
| `memoria_intrinseca/` | paquete del Consejo del 5-dic-2026 (orden de continuación, punto 6) | control nulo exploratorio, sin letra |
