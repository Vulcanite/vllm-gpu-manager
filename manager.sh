#!/bin/bash
set -euo pipefail

# Work from the directory holding this script (and the vllm-manager binary),
# wherever it is called from, so the state, PID and log files always land
# next to the binary.
SCRIPT_PATH="$(readlink -f "$0")"
cd "$(dirname "$SCRIPT_PATH")"

STATE_FILE=".vllm-manager.state"
PID_FILE=".vllm-manager.pid"
PORT=9090
PORT_SET=0
HOST=""
HOST_SET=0
PASSWORD=""
NO_PROXY=""
NO_PROXY_SET=0
HTTPS=""
HTTPS_SET=0
MONITORING=""
MONITORING_SET=0
MONITORING_TARGETS_FILE=""
MONITORING_TARGETS_FILE_SET=0
INSECURE_NO_AUTH=""
INSECURE_NO_AUTH_SET=0
ASK_PASSWORD=0

ARGS_INPUT=("${@:2}")
for ((i = 0; i < ${#ARGS_INPUT[@]}; i++)); do
    ARG="${ARGS_INPUT[$i]}"
    case "$ARG" in
        --host)
            if [ $((i + 1)) -ge ${#ARGS_INPUT[@]} ]; then
                echo "Error: --host requires an IP address."
                exit 1
            fi
            HOST="${ARGS_INPUT[$((i + 1))]}"
            HOST_SET=1
            i=$((i + 1))
            ;;
        --host=*)
            HOST="${ARG#--host=}"
            if [ -z "$HOST" ]; then
                echo "Error: --host requires an IP address."
                exit 1
            fi
            HOST_SET=1
            ;;
        --no-proxy)
            NO_PROXY=1
            NO_PROXY_SET=1
            ;;
        --https)
            HTTPS=1
            HTTPS_SET=1
            ;;
        --insecure-no-auth)
            INSECURE_NO_AUTH=1
            INSECURE_NO_AUTH_SET=1
            ;;
        --ask-password)
            ASK_PASSWORD=1
            ;;
        --monitoring)
            MONITORING=1
            MONITORING_SET=1
            ;;
        --monitoring-targets-file)
            if [ $((i + 1)) -ge ${#ARGS_INPUT[@]} ]; then
                echo "Error: --monitoring-targets-file requires a path."
                exit 1
            fi
            MONITORING_TARGETS_FILE="${ARGS_INPUT[$((i + 1))]}"
            if [ -z "$MONITORING_TARGETS_FILE" ]; then
                echo "Error: --monitoring-targets-file requires a path."
                exit 1
            fi
            MONITORING_TARGETS_FILE_SET=1
            i=$((i + 1))
            ;;
        --monitoring-targets-file=*)
            MONITORING_TARGETS_FILE="${ARG#--monitoring-targets-file=}"
            if [ -z "$MONITORING_TARGETS_FILE" ]; then
                echo "Error: --monitoring-targets-file requires a path."
                exit 1
            fi
            MONITORING_TARGETS_FILE_SET=1
            ;;
        --*)
            # Unknown options must not fall through and become the password.
            echo "Error: unknown option: $ARG"
            exit 1
            ;;
        *)
            if [ "$PORT_SET" -eq 0 ] && [[ "$ARG" =~ ^[0-9]+$ ]]; then
                PORT=$ARG
                PORT_SET=1
            elif [ -z "$PASSWORD" ]; then
                PASSWORD=$ARG
                echo "Warning: a password argument is visible to other local users in ps; set VLLM_MANAGER_PASSWORD or use --ask-password instead." >&2
            else
                echo "Error: unexpected argument: $ARG"
                exit 1
            fi
            ;;
    esac
done

# managed_pid prints the PID recorded in $PID_FILE when that process is still
# a running vllm-manager, and fails otherwise. Only the process this script
# started is ever signalled; other vllm-manager processes (a systemd service,
# another checkout) are left alone.
managed_pid() {
    local pid comm
    [ -f "$PID_FILE" ] || return 1
    pid="$(head -n 1 "$PID_FILE" 2>/dev/null || true)"
    [[ "$pid" =~ ^[0-9]+$ ]] || return 1
    kill -0 "$pid" 2>/dev/null || return 1
    comm="$(ps -p "$pid" -o comm= 2>/dev/null || true)"
    [ "$comm" = "vllm-manager" ] || return 1
    echo "$pid"
}

write_pid_file() {
    (
        umask 077
        echo "$1" > "$PID_FILE"
    )
}

load_state_for_restart() {
    [ "$1" = "restart" ] || return 0
    [ -f "$STATE_FILE" ] || return 0

    local saved_port=""
    local saved_host=""
    local saved_no_proxy=""
    local saved_https=""
    local saved_monitoring=""
    local saved_monitoring_targets_file=""
    local saved_insecure_no_auth=""
    while IFS='=' read -r key value; do
        case "$key" in
            PORT)
                if [[ "$value" =~ ^[0-9]+$ ]]; then
                    saved_port="$value"
                fi
                ;;
            HOST)
                saved_host="$value"
                ;;
            NO_PROXY)
                if [ "$value" = "1" ]; then
                    saved_no_proxy=1
                fi
                ;;
            HTTPS)
                if [ "$value" = "1" ]; then
                    saved_https=1
                fi
                ;;
            MONITORING)
                if [ "$value" = "1" ]; then
                    saved_monitoring=1
                fi
                ;;
            MONITORING_TARGETS_FILE)
                saved_monitoring_targets_file="$value"
                ;;
            INSECURE_NO_AUTH)
                if [ "$value" = "1" ]; then
                    saved_insecure_no_auth=1
                fi
                ;;
            # PASSWORD lines from older versions are ignored: the password
            # is no longer stored in the state file.
        esac
    done < "$STATE_FILE"

    if [ "$PORT_SET" -eq 0 ] && [ -n "$saved_port" ]; then
        PORT="$saved_port"
    fi
    if [ "$HOST_SET" -eq 0 ] && [ -n "$saved_host" ]; then
        HOST="$saved_host"
    fi
    if [ "$NO_PROXY_SET" -eq 0 ]; then
        NO_PROXY="$saved_no_proxy"
    fi
    if [ "$HTTPS_SET" -eq 0 ]; then
        HTTPS="$saved_https"
    fi
    if [ "$MONITORING_SET" -eq 0 ]; then
        MONITORING="$saved_monitoring"
    fi
    if [ "$MONITORING_TARGETS_FILE_SET" -eq 0 ] && [ -n "$saved_monitoring_targets_file" ]; then
        MONITORING_TARGETS_FILE="$saved_monitoring_targets_file"
    fi
    if [ "$INSECURE_NO_AUTH_SET" -eq 0 ]; then
        INSECURE_NO_AUTH="$saved_insecure_no_auth"
    fi
}

save_state() {
    local no_proxy_value="$1"
    local https_value="$2"
    local monitoring_value="$3"
    local monitoring_targets_file_value="$4"
    local insecure_no_auth_value="$5"
    (
    umask 077
    {
        echo "PORT=$PORT"
        echo "HOST=$HOST"
        echo "NO_PROXY=$no_proxy_value"
        echo "HTTPS=$https_value"
        echo "MONITORING=$monitoring_value"
        echo "MONITORING_TARGETS_FILE=$monitoring_targets_file_value"
        echo "INSECURE_NO_AUTH=$insecure_no_auth_value"
    } > "$STATE_FILE"
    )
    chmod 600 "$STATE_FILE"
}

COMMAND="${1:-}"
load_state_for_restart "$COMMAND"

case "$COMMAND" in
    start)
        if RUNNING_PID="$(managed_pid)"; then
            echo "Error: vllm-manager is already running (PID: $RUNNING_PID)."
            exit 1
        fi
        rm -f "$PID_FILE"
        
        # The password reaches the binary only through the environment,
        # never its argv, and is never written to the state file.
        if [ -n "$PASSWORD" ]; then
            export VLLM_MANAGER_PASSWORD="$PASSWORD"
            echo "Authentication enabled with provided password."
        elif [ -n "${VLLM_MANAGER_PASSWORD:-}" ]; then
            export VLLM_MANAGER_PASSWORD
            echo "Authentication enabled from VLLM_MANAGER_PASSWORD."
        elif [ "$ASK_PASSWORD" -eq 1 ] || { [ -t 0 ] && [ -n "$HOST" ] && [ "$HOST" != "127.0.0.1" ] && [ "$HOST" != "::1" ] && [ "$HOST" != "localhost" ] && [ -z "$INSECURE_NO_AUTH" ]; }; then
            PROMPTED_PASSWORD=""
            read -rs -p "Dashboard password: " PROMPTED_PASSWORD || true
            echo
            if [ -z "$PROMPTED_PASSWORD" ]; then
                echo "Error: empty password."
                exit 1
            fi
            export VLLM_MANAGER_PASSWORD="$PROMPTED_PASSWORD"
            echo "Authentication enabled with prompted password."
        fi

        ARGS=(--dashboard --port "$PORT")
        if [ -n "$HOST" ]; then
            ARGS+=(--host "$HOST")
        fi
        NO_PROXY_ENABLED=""
        if [ -n "$NO_PROXY" ] || [ "${VLLM_MANAGER_NO_PROXY:-}" = "1" ] || [ "${VLLM_MANAGER_NO_PROXY:-}" = "true" ]; then
            ARGS+=(--no-proxy)
            NO_PROXY_ENABLED=1
            echo "Proxy gateway disabled."
        fi
        HTTPS_ENABLED=""
        if [ -n "$HTTPS" ] || [ "${VLLM_MANAGER_HTTPS:-}" = "1" ] || [ "${VLLM_MANAGER_HTTPS:-}" = "true" ]; then
            ARGS+=(--https)
            HTTPS_ENABLED=1
            echo "HTTPS enabled."
        fi
        MONITORING_ENABLED=""
        ACTIVE_MONITORING_TARGETS_FILE="$MONITORING_TARGETS_FILE"
        if [ -z "$ACTIVE_MONITORING_TARGETS_FILE" ]; then
            ACTIVE_MONITORING_TARGETS_FILE="${VLLM_MANAGER_MONITORING_TARGETS_FILE:-}"
        fi
        if [ -n "$MONITORING" ] || [ "${VLLM_MANAGER_MONITORING:-}" = "1" ] || [ "${VLLM_MANAGER_MONITORING:-}" = "true" ]; then
            ARGS+=(--monitoring)
            MONITORING_ENABLED=1
            echo "Monitoring target sync enabled."
        fi
        if [ -n "$ACTIVE_MONITORING_TARGETS_FILE" ]; then
            ARGS+=(--monitoring-targets-file "$ACTIVE_MONITORING_TARGETS_FILE")
            echo "Monitoring targets file: $ACTIVE_MONITORING_TARGETS_FILE"
        fi
        INSECURE_NO_AUTH_ENABLED=""
        if [ -n "$INSECURE_NO_AUTH" ] || [ "${VLLM_MANAGER_INSECURE_NO_AUTH:-}" = "1" ] || [ "${VLLM_MANAGER_INSECURE_NO_AUTH:-}" = "true" ]; then
            ARGS+=(--insecure-no-auth)
            INSECURE_NO_AUTH_ENABLED=1
            echo "WARNING: --insecure-no-auth set; a non-loopback dashboard will run without a password."
        fi

        save_state "${NO_PROXY_ENABLED:-0}" "${HTTPS_ENABLED:-0}" "${MONITORING_ENABLED:-0}" "$ACTIVE_MONITORING_TARGETS_FILE" "${INSECURE_NO_AUTH_ENABLED:-0}"
        DISPLAY_HOST="${HOST:-127.0.0.1}"
        SCHEME="http"
        if [ -n "$HTTPS_ENABLED" ]; then
            SCHEME="https"
        fi
        echo "Starting vllm-manager on $DISPLAY_HOST:$PORT in the background..."
        nohup ./vllm-manager "${ARGS[@]}" > vllm-manager.log 2>&1 &
        DASHBOARD_PID=$!
        write_pid_file "$DASHBOARD_PID"
        # The binary exits at once on a refused setup (for example a
        # non-loopback host without a password); report that instead of "Done".
        sleep 1
        if ! kill -0 "$DASHBOARD_PID" 2>/dev/null; then
            echo "Error: vllm-manager exited during startup:"
            tail -n 5 vllm-manager.log
            rm -f "$PID_FILE"
            exit 1
        fi
        echo "Done! Server is running at $SCHEME://$DISPLAY_HOST:$PORT"
        echo "Logs: tail -f vllm-manager.log"
        ;;
    stop)
        if RUNNING_PID="$(managed_pid)"; then
            kill "$RUNNING_PID"
            for _ in {1..15}; do
                managed_pid > /dev/null || break
                sleep 1
            done
            if managed_pid > /dev/null; then
                echo "Error: vllm-manager (PID: $RUNNING_PID) did not exit within 15 seconds."
                exit 1
            fi
            rm -f "$PID_FILE"
            echo "vllm-manager background process (PID: $RUNNING_PID) has been stopped."
        else
            rm -f "$PID_FILE"
            echo "vllm-manager is not currently running."
        fi
        ;;
    status)
        if RUNNING_PID="$(managed_pid)"; then
            echo "vllm-manager is RUNNING (PID: $RUNNING_PID)"
        else
            echo "vllm-manager is STOPPED."
        fi
        ;;
    restart)
        "$SCRIPT_PATH" stop
        for _ in {1..15}; do
            if ! managed_pid > /dev/null; then
                break
            fi
            sleep 1
        done
        if managed_pid > /dev/null; then
            echo "Error: vllm-manager did not stop in time; restart aborted."
            exit 1
        fi
        RESTART_ARGS=(start "$PORT")
        if [ -n "$HOST" ]; then
            RESTART_ARGS+=(--host "$HOST")
        fi
        # Hand a password given on this command line to the new start via
        # the environment, not argv. Otherwise start uses
        # VLLM_MANAGER_PASSWORD or prompts.
        if [ -n "$PASSWORD" ]; then
            export VLLM_MANAGER_PASSWORD="$PASSWORD"
        fi
        if [ "$ASK_PASSWORD" -eq 1 ]; then
            RESTART_ARGS+=(--ask-password)
        fi
        if [ -n "$NO_PROXY" ]; then
            RESTART_ARGS+=(--no-proxy)
        fi
        if [ -n "$HTTPS" ]; then
            RESTART_ARGS+=(--https)
        fi
        if [ -n "$MONITORING" ]; then
            RESTART_ARGS+=(--monitoring)
        fi
        if [ -n "$MONITORING_TARGETS_FILE" ]; then
            RESTART_ARGS+=(--monitoring-targets-file "$MONITORING_TARGETS_FILE")
        fi
        if [ -n "$INSECURE_NO_AUTH" ]; then
            RESTART_ARGS+=(--insecure-no-auth)
        fi
        "$SCRIPT_PATH" "${RESTART_ARGS[@]}"
        ;;
    *)
        echo "Usage: $0 {start|stop|status|restart} [port] [--host <ip>] [--ask-password] [--no-proxy] [--https] [--monitoring] [--monitoring-targets-file <path>] [--insecure-no-auth]"
        echo "  [port] defaults to 9090."
        echo "  The dashboard password comes from VLLM_MANAGER_PASSWORD or, with --ask-password"
        echo "  (or a non-loopback --host on a terminal), a hidden prompt. It is passed to the"
        echo "  binary in the environment and never stored in $STATE_FILE; restart needs it again."
        echo "  A password given as an argument still works but is visible in ps."
        echo "  --host sets the dashboard bind IP, defaulting to the binary default."
        echo "  --no-proxy disables the /v1/ OpenAI-compatible proxy gateway."
        echo "  --https enables self-signed HTTPS on the dashboard port."
        echo "  --monitoring syncs running vLLM servers into the Prometheus file-SD targets file."
        echo "  --monitoring-targets-file sets the Prometheus file-SD path; portable binary default is monitoring/runtime/vllm-targets.yml."
        echo "  --insecure-no-auth allows a non-loopback --host without a password (anyone who reaches it controls Docker)."
        exit 1
        ;;
esac
