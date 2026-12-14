#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
module_path="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ -n "${MOCAP_PYTHON:-}" ]]; then
    exec env PYTHONPATH="$module_path" "$MOCAP_PYTHON" -m pipeline.cli reconstruct "$@"
fi
if [[ "${CONDA_DEFAULT_ENV:-}" != mocap_torch ]] && command -v conda >/dev/null 2>&1; then
    exec conda run --no-capture-output -n mocap_torch env PYTHONPATH="$module_path" python -m pipeline.cli reconstruct "$@"
fi
exec env PYTHONPATH="$module_path" python -m pipeline.cli reconstruct "$@"
