# Evaluación de Boys en la RTX A1000

El experimento compara el código de Tsuji y las variantes de agrupación del proyecto con dos cambios en la evaluación. Todas las combinaciones se ejecutan en `node2` con la RTX A1000, CUDA 12.0, g++-12, $2^{22}$ pares y la misma semilla. La CPU de referencia usa cuatro hilos OpenMP.

## Cambios

- **Asignación estática de bloques.** El kernel usa `blockIdx.x` para elegir su tramo de entrada. Así se eliminan la operación atómica sobre el contador global y la barrera que publicaba el índice a los hilos del bloque. Se prueban bloques de 128 y de 256 hilos con CUB. La decisión aplica las ideas de coordinación, asignación de trabajo y granularidad de Pacheco (2011, §§2.4.2, 2.7 y 5.7) al caso CUDA.
- **Reutilización del cálculo de Taylor.** En single, se conservan siete términos y se usan coeficientes inversos de factorial constantes y FMA en doble precisión. En incremental, para la rama de Taylor de $x$ pequeño, se evalúa $F_n(x)$ una vez y se recuperan los grados inferiores de la relación del artículo, despejada como $F_{j-1}(x)=[2x F_j(x)+e^{-x}]/(2j-1)$. La reducción de trabajo redundante es una decisión de esta réplica. La rama y su umbral se conservan, incluido el tratamiento especial de $x=0$.
- **Transferencia entre algoritmos.** Los dos cambios juntos se prueban con CUB, el Multisplit propio y BMS de los autores. Cada versión conserva el agrupador de su control para que la comparación mida el efecto de los cambios en Boys.

## Mediciones

Hay seis rondas de procesos en orden mezclado. Cada proceso promedia diez muestras. El total sigue la definición del artículo: claves, agrupación y evaluación, con transferencias excluidas. `comparacion_por_control.csv` registra tanto el cociente de medianas como la mediana de los cocientes por ronda. Esto permite detectar ventajas que dependen de una sola medición.

Las comprobaciones numéricas contra GMP usan la tolerancia absoluta $10^{-14}$ y tres lotes por combinación y modo: $2^{15}$ pares en 0 ≤ x ≤ 40, $2^{10}$ con $x=0$ y $2^{17}$ en 0 ≤ x ≤ 8,5. El último lote aumenta la cobertura de la zona donde se aplica la recurrencia descendente. También se verifica la permutación estable de claves y valores en las ejecuciones ordenadas.

La meta de mejorar la implementación se mide contra CUB base en la RTX A1000. La comparación con las cifras publicadas de la A100 se expresa por separado. Para $2^{22}$, la Tabla 2 de Tsuji et al. reporta 0,30 ms en single y 0,61 ms en incremental con agrupación.

## Referencias

- Peter S. Pacheco (2011), *An Introduction to Parallel Programming*. Morgan Kaufmann. Secciones 2.4.2, 2.6, 2.7 y 5.7.
- Satoki Tsuji et al. (2025), *GPU Acceleration of the Boys Function Evaluation in Computational Quantum Chemistry*. DOI [10.1002/cpe.8328](https://doi.org/10.1002/cpe.8328). Relación de recurrencia y Tabla 2.
- Saman Ashkiani et al. (2017), *GPU Multisplit: an extended study of a parallel algorithm*. DOI [10.1145/3108139](https://doi.org/10.1145/3108139).
