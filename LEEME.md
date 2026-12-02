# Prueba de agrupación para Boys en el servidor CUDA

Este paquete conserva el cálculo FP64 de Boys y cambia la agrupación de las
entradas. No contiene resultados predeterminados ni extrapolados.

## Cobertura del PDF

| Propuesta | Estado del código en este paquete |
|---|---|
| A: CUB original | `cub_full`: claves originales de 8 bits, CUB del Toolkit instalado |
| A: rango de bits necesario | `cub_bits`: 7 bits en single, 8 en incremental |
| B: agrupación directa | `multisplit`: adaptación propia estable de histograma, scan CUB y scatter |
| C: Multisplit + Decoupled Fallback | `multisplit_fallback`: scan CUDA de los autores y conversión inclusive/exclusive |
| D: Onesweep circular | `onesweep_circular`, comparado con `onesweep_full` usando el mismo kernel GPUOpen |

La variante B no es el código optimizado de Ashkiani et al. ni constituye una
reproducción completa de sus cifras. Se prueba la idea de agrupar directamente
en las 50/75 categorías de método y grado. C usa `CSDLDFInclusive<8,4>` del
artefacto de los autores y añade una conversión a offsets exclusivos, incluida
en el tiempo de scan. Histograma y scatter son los mismos que B. El CUB
disponible y su versión se registran; no se instala otro Toolkit para llamarlo
CUB moderno.

D reutiliza directamente los kernels CUDA de GPUOpen/Orochi. Ambos controles
convierten las claves de 8 bits a claves invertidas de 32 bits y ordenan índices
de 32 bits; después reúnen los valores x de 64 bits. Todo ese trabajo cuenta en
el tiempo de ordenamiento. El buffer circular admite 128 estados de bloque,
mantiene el look-back máximo de 64 del proveedor y reutiliza sus posiciones.
El control completo reserva un estado por bloque del tamaño máximo solicitado,
con mínimo de 128, y no reutiliza posiciones. Para N=2^22 son 1024 frente a 128
estados. El mismo algoritmo de GPUOpen cambia sólo esa capacidad. Ambos borran
los estados en cada muestra, dentro del tiempo medido. Se inicializan a cero
los registros de claves de relleno de la cabecera del proveedor para las
validaciones pequeñas; las entradas válidas y sus cálculos no cambian.

Las fuentes externas se preservan en `third_party/`, con sus licencias,
commits y hashes en `third_party/SOURCES.json`. Integrar código no demuestra
que compile o que sea correcto: el estado y las comprobaciones del servidor
son la evidencia para cada campaña.

## Ejecución

En una extracción nueva del paquete, dentro del servidor:

```bash
bash ejecutar_optimizacion.sh --threads 4
```

Por defecto compara N=2^22 en single e incremental, con CPU/OpenMP de cuatro
hilos, GPU sin ordenar, CUB completo, CUB con rango de bits, la adaptación B,
Multisplit+Fallback y los dos controles de Onesweep.
Cada proceso promedia diez muestras; se repiten tres procesos por caso y se
alterna su orden de ejecución con una semilla fija. Para un barrido:

```bash
bash ejecutar_optimizacion.sh --min-power 15 --max-power 22 --threads 4
```

El lanzador busca el Toolkit CUDA ya instalado y detecta la capacidad de la
GPU. No instala paquetes ni cambia controladores. Si faltan GMP, compilador o
CUDA, la prueba termina con un error identificable. La P2000 necesita un
Toolkit que aún compile sm_61, como el 12.8 usado anteriormente.

## Qué se valida y mide

Antes del benchmark se prueban entradas aleatorias y x=0 contra GMP para ambos
escenarios y todas las variantes. Cada ejecución ordenada verifica fuera del
cronómetro la totalidad de los pares clave/x, su orden estable y los bits de
cada double. La validación numérica GMP previa es por muestras; no certifica
individualmente cada resultado de los lotes grandes del benchmark.

Los tiempos de GPU incluyen claves + ordenamiento/agrupación + Boys, como en
el ejecutor original. Se excluyen copias CPU/GPU, reservas, construcción de LUT,
limpieza previa, comprobaciones y SSH. B registra además histograma, scan y
scatter mediante eventos. Esta instrumentación agrega eventos a B y queda
incluida en el tiempo exterior del ordenamiento; no se resta artificialmente.

Se contabilizan los bytes de arreglos y del auxiliar de sort/scan asignados por
el programa. No son una medición de toda la VRAM del contexto ni incluyen
registros o cachés. Los controles de capacidad son conservadores y toda llamada
CUDA comprueba errores. El original reserva buffers de sort incluso sin ordenar.

## Resultados

Cada campaña crea `results/FECHA/`; `results/ULTIMA_PRUEBA.txt` señala la última.

- `raw.csv`: casos, repeticiones, tiempos parciales, huellas y memoria auxiliar.
- `summary.csv`: medias de fases, mediana del total y dispersión entre procesos.
- `comparison.csv`: cocientes frente a `cub_full`, sólo con repeticiones completas.
- `circular_vs_full.csv`: comparación controlada del buffer circular y completo.
- `RESUMEN.txt`: interpretación numérica breve. Speedup >1 favorece al candidato.
- `metadata.json`, `status.json` y registros: entorno y estado real.

Una implementación puede ser más lenta que CUB. No se afirma mejora hasta
completar validación y medición en la misma GPU. Los resultados de la RTX A1000
no deben mezclarse con los de la Quadro P2000 para calcular estos cocientes.

## Fuentes

- PDF local `referencia/Optimizacion_Radix_Sort_Boys_resumida.pdf`, 8 páginas.
- Boys original: https://github.com/sstsuji/Boys-function-GPU-library
- Multisplit: https://github.com/owensgroup/GpuMultisplit
- Fallback: https://github.com/b0nes164/Decoupled-Fallback-Paper
- Circular: https://gpuopen.com/learn/boosting_gpu_radix_sort/
- Código circular: https://github.com/GPUOpen-LibrariesAndSDKs/Orochi/tree/main/ParallelPrimitives

`upstream/` conserva fuentes y licencias originales. `scripts/prepare.py`
corresponde a la adaptación auditada de la campaña UNSA. Las otras rutinas de
este paquete y la validación de permutación son adiciones de este experimento.
