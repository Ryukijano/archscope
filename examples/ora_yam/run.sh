#!/usr/bin/env bash
# Ora driving two YAM arms in Isaac Sim, explained by archscope. Three processes, three Python environments:
#
#   ./run.sh export     # once: export the scene from Ora's MuJoCo simulator (abc_sim)
#   ./run.sh station    # Isaac Sim station            (ISAAC_PYTHON)
#   ./run.sh policy     # Ora on the GPU               (ORA_POLICY_PYTHON)
#   ./run.sh app        # the web app + YAM kinematics (ORA_SIM_PYTHON)
#   ./run.sh parity     # the same gripper move in MuJoCo and in Isaac, compared
#
# Paths and ports come from local.env next to this script (copy local.env.example).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
if [ -f "$HERE/local.env" ]; then set -a; source "$HERE/local.env"; set +a; fi
: "${ORA_ROOT:?set ORA_ROOT in local.env (a checkout of Ora)}"
ORA_SIM_PYTHON="${ORA_SIM_PYTHON:-$ORA_ROOT/envs/abc-sim/.venv/bin/python}"
STATION_PORT="${STATION_PORT:-8796}" POLICY_PORT="${POLICY_PORT:-8797}" APP_PORT="${APP_PORT:-8798}" APP_HOST="${APP_HOST:-127.0.0.1}"

case "${1:-}" in
  export)
    shift
    cd "$HERE"
    PYTHONPATH="$HERE:$ORA_ROOT:$ORA_ROOT/serving/sglang" MUJOCO_GL="${MUJOCO_GL:-egl}" exec "$ORA_SIM_PYTHON" export_seed.py "$@" ;;
  parity)
    shift
    cd "$HERE"
    PYTHONPATH="$HERE:$ROOT:$ORA_ROOT:$ORA_ROOT/serving/sglang" exec "$ORA_SIM_PYTHON" parity.py --port "$STATION_PORT" "$@" ;;
  station)
    shift
    : "${ISAAC_PYTHON:?set ISAAC_PYTHON in local.env (a Python with isaacsim)}"
    stream=()
    [ -n "${STREAM:-}" ] && stream=(--stream "$STREAM" ${PUBLIC_IP:+--public-ip "$PUBLIC_IP"})
    PYTHONPATH="$ROOT" exec env ${ISAAC_ENV:-} "$ISAAC_PYTHON" -m archscope.isaac.server --scene "$HERE/scene.py:build_scene" \
      --port "$STATION_PORT" "${stream[@]}" "$@" ;;
  policy)
    shift
    : "${ORA_POLICY_PYTHON:?set ORA_POLICY_PYTHON in local.env (torch + transformers with Qwen3.5)}"
    PYTHONPATH="${ORA_POLICY_PYTHONPATH:+$ORA_POLICY_PYTHONPATH:}$ORA_ROOT:$ROOT" \
      exec env ${POLICY_ENV:-} "$ORA_POLICY_PYTHON" -m archscope.cli policy "$HERE/policy.py:OraPolicy" --port "$POLICY_PORT" "$@" ;;
  app)
    shift
    stream=()
    [ -n "${STREAM:-}" ] && [ -n "${STREAM_VIEWER_URL:-}" ] && stream=(--stream-url "$STREAM_VIEWER_URL")
    PYTHONPATH="$ROOT:$ORA_ROOT:$ORA_ROOT/serving/sglang" exec "$ORA_SIM_PYTHON" -m archscope.cli serve \
      --station-port "$STATION_PORT" --policy-port "$POLICY_PORT" --host "$APP_HOST" --port "$APP_PORT" \
      --runs "${RUNS_DIR:-$HERE/runs}" "${stream[@]}" "$@" ;;
  *)
    sed -n '2,10p' "$0"; exit 2 ;;
esac
