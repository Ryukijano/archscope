#!/usr/bin/env bash
# Ora driving two YAM arms in Isaac Sim, explained by archscope. Three processes, three Python environments:
#
#   ./run.sh up         # all three below, in the background; Ctrl-C stops them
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

wait_for_port() {  # name port pid log
  until (exec 3<>"/dev/tcp/127.0.0.1/$2") 2>/dev/null; do
    if ! kill -0 "$3" 2>/dev/null; then echo "$1 exited; see $4" >&2; return 1; fi
    sleep 2
  done
  echo "$1 ready on port $2"
}

case "${1:-}" in
  up)
    shift
    logs="${RUNS_DIR:-$HERE/runs}/logs"
    mkdir -p "$logs"
    pids=()
    trap 'kill "${pids[@]}" 2>/dev/null; wait' EXIT
    "$0" station > "$logs/station.log" 2>&1 & pids+=($!)
    "$0" policy > "$logs/policy.log" 2>&1 & pids+=($!)
    wait_for_port station "$STATION_PORT" "${pids[0]}" "$logs/station.log"
    wait_for_port policy "$POLICY_PORT" "${pids[1]}" "$logs/policy.log"
    "$0" app "$@" > "$logs/app.log" 2>&1 & pids+=($!)
    wait_for_port app "$APP_PORT" "${pids[2]}" "$logs/app.log"
    echo "open http://localhost:$APP_PORT/  (logs in $logs; Ctrl-C stops everything)"
    wait -n "${pids[@]}"
    echo "a process exited; stopping the rest" >&2 ;;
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
    [ -n "${STREAM:-}" ] && [ -n "${STREAM_VIEWER_URL:-}" ] && stream=(--stream "$STREAM_VIEWER_URL")
    PYTHONPATH="$ROOT:$ORA_ROOT:$ORA_ROOT/serving/sglang" exec "$ORA_SIM_PYTHON" -m archscope.cli serve \
      --station "tcp://127.0.0.1:$STATION_PORT" --policy "tcp://127.0.0.1:$POLICY_PORT" --host "$APP_HOST" --port "$APP_PORT" \
      --runs "${RUNS_DIR:-$HERE/runs}" "${stream[@]}" "$@" ;;
  *)
    sed -n '2,11p' "$0"; exit 2 ;;
esac
