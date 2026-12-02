#!/usr/bin/env bash
# Called through nohup by the deployment helper. Also records preflight failures.
BOYS_OPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "$BOYS_OPT_DIR/ejecutar_optimizacion.sh" "$@"
BOYS_OPT_EXIT=$?
printf '%s\n' "$BOYS_OPT_EXIT" > "$BOYS_OPT_DIR/EXIT_CODE"
exit "$BOYS_OPT_EXIT"
