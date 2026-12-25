#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
for s in build_panel uis_lag intervals extended_methods logrw_boosting \
         robustness article_tables figures; do
  echo "== $s"
  "$PYTHON" "scripts/$s.py"
done
