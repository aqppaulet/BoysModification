#!/usr/bin/env bash
set -uo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONUNBUFFERED=1
if sha256sum --check MANIFEST.sha256 >/dev/null; then
  python3 scripts/run_campaign_kenny.py
  BOYS_CODE=$?
else
  BOYS_CODE=1
fi
printf '%s\n' "$BOYS_CODE" > CAMPAIGN_EXIT_CODE
exit "$BOYS_CODE"
