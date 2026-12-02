#!/usr/bin/env bash
set -uo pipefail
cd -- "$(dirname -- "$0")"
(
  set -e
  export CXX=/usr/bin/g++-12 CUDAHOSTCXX=/usr/bin/g++-12
  export OMP_NUM_THREADS=4 BOYS_SEED=20241101 CUDA_VISIBLE_DEVICES=0
  python3 scripts/build_optimization.py multisplit_authors --arch 86 --max-power 22
  for scenario in single incremental; do
    build/multisplit_authors/bboys device "$scenario" test 15 24 40
    build/multisplit_authors/bboys device "$scenario" test 10 24 0
    build/multisplit_authors/bboys device "$scenario" run 22 24 40
  done
  compute-sanitizer --tool memcheck --error-exitcode 91 \
    build/multisplit_authors/bboys device single run 10 24 40
  compute-sanitizer --tool racecheck --error-exitcode 92 \
    build/multisplit_authors/bboys device incremental run 10 24 40
  compute-sanitizer --tool synccheck --error-exitcode 93 \
    build/multisplit_authors/bboys device single run 10 24 40
)
BOYS_CODE=$?
printf '%s\n' "$BOYS_CODE" > PROBE_EXIT_CODE
exit "$BOYS_CODE"
