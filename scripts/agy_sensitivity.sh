#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODE="${1:-plan}"
FEATURE_REQ="${2:-}"
VENV_PY="$REPO_ROOT/.venv/bin/python"

"$VENV_PY" -m py_compile qaas/quant/sensitivity.py qaas/quant/policy.py qaas/report/schema.py
if compgen -G "tests/test_sensitivity*.py" > /dev/null; then
  "$VENV_PY" -m pytest -q tests/test_sensitivity*.py
fi

case "$MODE" in
  verify)
    ;;
  plan)
    agy --mode plan -i "Use the sensitivity-analyzer skill. Audit qaas/quant/sensitivity.py against docs/contracts/sensitivity_contract.md and propose a plan for: ${FEATURE_REQ:-consumer-node mapping and unmapped tensor reporting}."
    ;;
  interactive)
    agy -i "Use the sensitivity-analyzer skill. Implement ${FEATURE_REQ:-consumer-node mapping and unmapped tensor reporting} without breaking qaas run."
    ;;
  *)
    echo "Usage: $0 {plan|interactive|verify} \"<feature description>\"" >&2
    exit 2
    ;;
esac
