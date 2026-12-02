# BoysModification

Variantes CUDA para evaluar en paralelo la función de Boys. La referencia es
[Boys-function-GPU-library de Satoki Tsuji](https://github.com/sstsuji/Boys-function-GPU-library),
asociada al [artículo original](https://doi.org/10.1002/cpe.8328).

El historial de este repositorio reconstruye las etapas del experimento a
partir de las fuentes y scripts utilizados. Las fechas registran la publicación
de esta reconstrucción. Las licencias y la procedencia se conservan junto a las
fuentes originales.

Consulta [las notas del experimento de Taylor](EXPERIMENTO.md) para conocer los
controles, las métricas y el procedimiento de validación.

## Cambios de CUDA

- `patches/taylor.patch` muestra el cambio de las ramas de Taylor en
  `d_single.cu` y `d_incremental.cu`.
- `patches/static128.patch` y `patches/static256.patch` muestran el reparto
  estático de forma aislada.
- `patches/taylor-static128.patch` muestra la variante combinada.
  Los parches son independientes y se expresan respecto de
  `upstream/Boys-function-GPU-library`.

El generador de las variantes está en `scripts/pacheco_kernels.py`. En el
árbol final, `python3 scripts/build_optimization.py cub_reuse --arch 86
--generate-only` genera las fuentes de Taylor para la RTX A1000 en
`build/cub_reuse`. Elimina `--generate-only` para compilar con el toolkit
CUDA y el compilador de host correspondientes.

El historial conserva los paquetes de agrupación y BMS en sus commits
respectivos. La versión final selecciona las variantes de la campaña Taylor.
