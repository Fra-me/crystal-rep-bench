#!/usr/bin/env bash
# Create one virtual environment per encoder + one for analysis, all Python 3.12.
# Why separate envs: mace-torch pins e3nn==0.4.4, orb-models needs torch>=2.8 and its own
# deps, chgnet has its own; keeping them apart avoids dependency fights. They only share
# files on disk (data/processed, cache/embeddings), never Python imports.
#
# Requires `uv` (https://docs.astral.sh/uv/):  brew install uv
#
#   bash envs/setup_envs.sh            # all envs
#   bash envs/setup_envs.sh mace orb   # only some
set -euo pipefail
cd "$(dirname "$0")/.."

PY=3.12
ENVS=("$@")
[ ${#ENVS[@]} -eq 0 ] && ENVS=(analysis mace chgnet orb)

for name in "${ENVS[@]}"; do
  venv="envs/.venv-${name}"
  echo "==> ${name} (${venv})"
  uv venv --python "${PY}" "${venv}"
  if [ "${name}" = "analysis" ]; then
    uv pip install --python "${venv}/bin/python" -e ".[analysis,align,dev]"
  else
    uv pip install --python "${venv}/bin/python" -e ".[${name}]"
  fi
done
echo "Done. Next: smoke tests (see README > Setup)."
