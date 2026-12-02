#!/usr/bin/env bash
set -uo pipefail
cd -- "$(dirname -- "$0")"
(
 set -e
 export OMP_NUM_THREADS=4 BOYS_SEED=20241101 CUDA_VISIBLE_DEVICES=0
 for tool in memcheck racecheck synccheck; do
   compute-sanitizer --injection-path /usr/lib/nvidia-cuda-toolkit/compute-sanitizer \
     --tool "$tool" --error-exitcode 91 \
     build/multisplit_authors/bboys device incremental run 10 24 40
 done
)
BOYS_CODE=$?
printf '%s\n' "$BOYS_CODE" > SANITIZER_EXIT_CODE
exit "$BOYS_CODE"
