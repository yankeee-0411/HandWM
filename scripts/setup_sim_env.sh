#!/usr/bin/env bash
# Create the lightweight `sim` test environment (.venv-sim) for handwm_interaction
# unit tests, following handwm_interaction/README.md "### sim".
# These tests need no GPU and no model weights (MANO-dependent tests self-skip
# without DEXYCB_ROOT).
#
# Deviation from the README recipe: torch==2.14.0 (the author's version) is not
# available on PyPI for this python; a CPU-capable torch is sufficient here
# (torch only runs the MANO layer). Set SIM_TORCH to override.
set -e
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY=${BASE_PYTHON:-python3.10}
SIM_TORCH=${SIM_TORCH:-2.7.1}
cd "$REPO_ROOT"

[ -d .venv-sim ] || "$PY" -m venv .venv-sim
PIP="./.venv-sim/bin/pip"
export PYTHONNOUSERSITE=1
# On restricted networks set PIP_INDEX_URL (e.g. a local mirror) and, if /tmp is
# small, TMPDIR — both are honored by pip as-is.

$PIP install -q --upgrade pip
# numpy first (chumpy 0.70 needs numpy<1.24 and must build without isolation)
$PIP install numpy==1.23.5
$PIP install "torch==${SIM_TORCH}" --index-url https://download.pytorch.org/whl/cpu \
  || $PIP install "torch==${SIM_TORCH}"   # fall back to the default build
$PIP install chumpy==0.70 --no-build-isolation
$PIP install -r handwm_interaction/requirements/sim.txt

echo "sim env ready: $REPO_ROOT/.venv-sim"
./.venv-sim/bin/python -c "import numpy, torch, mujoco; print('numpy', numpy.__version__, '| torch', torch.__version__, '| mujoco', mujoco.__version__)"
