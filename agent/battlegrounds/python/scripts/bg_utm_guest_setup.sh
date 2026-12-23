#!/usr/bin/env bash
# macOS.utm guest isolation setup helper for Hearthstone Battlegrounds Online RL.
#
# Run this script INSIDE the macOS.utm VM so Hearthstone clicks, drags, and
# screen capture stay 100% isolated from the host Mac's mouse and keyboard.
#
# What it does:
#   1. Checks for the legacy sing-box TUN proxy (io.sagernet.sing-box.plist,
#      /usr/local/bin/sing-box, /usr/local/etc/sing-box) and removes it +
#      resets Ethernet DNS/IPv6 when `--remove-proxy` is passed (matching
#      UTM/proxy-setup/uninstall.sh).
#   2. Writes ~/Library/Preferences/Blizzard/Hearthstone/log.config with
#      [Power] and [Zone] sections (`Verbose=true`, `FilePrinting=true`).
#   3. Prints the VM's LAN IP (`en0`), auth token, and the exact host
#      `scripts/run_bg_online_rl.py` command to connect from the host Mac.
#   4. Optionally starts `scripts/bg_vm_executor.py` on `0.0.0.0:8765` with
#      bearer `--token` authentication when `--start-executor` is passed.
#
# Examples:
#   # Inspect proxy status, write log.config, and print host command:
#   ./scripts/bg_utm_guest_setup.sh
#
#   # Remove sing-box proxy, write log.config, and launch VM executor:
#   ./scripts/bg_utm_guest_setup.sh --remove-proxy --start-executor
#
#   # Launch with a fixed token and custom shared logs mount path:
#   ./scripts/bg_utm_guest_setup.sh --token my-secret --shared-logs-dir /Volumes/UTMShare/Logs --start-executor

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SINGBOX_PLIST="/Library/LaunchDaemons/io.sagernet.sing-box.plist"
SINGBOX_BIN="/usr/local/bin/sing-box"
SINGBOX_ETC="/usr/local/etc/sing-box"

REMOVE_PROXY=0
SKIP_LOG_CONFIG=0
START_EXECUTOR=0
DRY_RUN=0
BIND_HOST="0.0.0.0"
BIND_PORT="8765"
VM_TOKEN="${BG_VM_EXECUTOR_TOKEN:-}"
LOG_CONFIG_PATH="${HOME}/Library/Preferences/Blizzard/Hearthstone/log.config"
SHARED_LOGS_DIR="<shared-logs-dir>"
PYTHON_BIN=""

usage() {
  cat <<'EOF'
Usage: bg_utm_guest_setup.sh [options]

Options:
  --remove-proxy            Remove sing-box TUN proxy LaunchDaemon/binary/config
                            and reset Ethernet DNS & IPv6 (uses sudo if needed).
  --skip-log-config         Do not write Hearthstone log.config.
  --log-config <path>       Custom destination path for Hearthstone log.config
                            (default: ~/Library/Preferences/Blizzard/Hearthstone/log.config).
  --start-executor          Start scripts/bg_vm_executor.py after setup.
  --host <addr>             Executor bind address (default: 0.0.0.0).
  --port <port>             Executor listen port (default: 8765).
  --token <secret>          Bearer auth token for bg_vm_executor.py
                            (defaults to BG_VM_EXECUTOR_TOKEN or random 48-hex).
  --shared-logs-dir <path>  Host-side shared Hearthstone Logs directory printed
                            in the host launch command.
  --python <path>           Python interpreter to run scripts/bg_vm_executor.py.
  --dry-run                 Print planned actions without modifying files or starting services.
  -h, --help                Show this help message and exit.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --remove-proxy)
      REMOVE_PROXY=1
      shift
      ;;
    --skip-log-config)
      SKIP_LOG_CONFIG=1
      shift
      ;;
    --log-config)
      [[ $# -ge 2 ]] || { echo "Error: --log-config requires a path" >&2; exit 2; }
      LOG_CONFIG_PATH="$2"
      shift 2
      ;;
    --start-executor)
      START_EXECUTOR=1
      shift
      ;;
    --host)
      [[ $# -ge 2 ]] || { echo "Error: --host requires an address" >&2; exit 2; }
      BIND_HOST="$2"
      shift 2
      ;;
    --port)
      [[ $# -ge 2 ]] || { echo "Error: --port requires a port" >&2; exit 2; }
      BIND_PORT="$2"
      shift 2
      ;;
    --token)
      [[ $# -ge 2 ]] || { echo "Error: --token requires a value" >&2; exit 2; }
      VM_TOKEN="$2"
      shift 2
      ;;
    --shared-logs-dir)
      [[ $# -ge 2 ]] || { echo "Error: --shared-logs-dir requires a path" >&2; exit 2; }
      SHARED_LOGS_DIR="$2"
      shift 2
      ;;
    --python)
      [[ $# -ge 2 ]] || { echo "Error: --python requires a path" >&2; exit 2; }
      PYTHON_BIN="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

run_as_root() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] sudo '
    printf '%q ' "$@"
    printf '\n'
    return 0
  fi
  if [[ "${EUID}" -eq 0 ]]; then
    "$@"
  else
    sudo "$@"
  fi
}

generate_token() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 24
  elif command -v python3 >/dev/null 2>&1; then
    python3 -c 'import secrets; print(secrets.token_hex(24))'
  else
    echo "bg-vm-token-$(date +%s)"
  fi
}

detect_vm_ip() {
  local ip=""
  if command -v ipconfig >/dev/null 2>&1; then
    ip="$(ipconfig getifaddr en0 2>/dev/null || true)"
    if [[ -z "${ip}" ]]; then
      ip="$(ipconfig getifaddr en1 2>/dev/null || true)"
    fi
  fi
  if [[ -z "${ip}" ]] && command -v ifconfig >/dev/null 2>&1; then
    ip="$(ifconfig en0 2>/dev/null | awk '/inet / && $2 != "127.0.0.1" {print $2; exit}' || true)"
  fi
  echo "${ip:-<vm-ip>}"
}

detect_python() {
  if [[ -n "${PYTHON_BIN}" ]]; then
    echo "${PYTHON_BIN}"
    return
  fi
  if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
    echo "${REPO_ROOT}/.venv/bin/python"
    return
  fi
  if command -v python3 >/dev/null 2>&1; then
    command -v python3
    return
  fi
  echo ""
}

echo "=== [1/3] Checking sing-box TUN proxy inside macOS.utm ==="
PROXY_FOUND=0
if [[ -f "${SINGBOX_PLIST}" || -f "${SINGBOX_BIN}" || -d "${SINGBOX_ETC}" ]]; then
  PROXY_FOUND=1
fi

if [[ "${REMOVE_PROXY}" == "1" ]]; then
  echo "Removing sing-box proxy (matching proxy-setup/uninstall.sh)..."
  run_as_root launchctl bootout system "${SINGBOX_PLIST}" 2>/dev/null || true
  run_as_root rm -f "${SINGBOX_PLIST}" "${SINGBOX_BIN}"
  run_as_root rm -rf "${SINGBOX_ETC}"
  run_as_root networksetup -setdnsservers Ethernet Empty
  run_as_root networksetup -setv6automatic Ethernet
  run_as_root dscacheutil -flushcache
  run_as_root killall -HUP mDNSResponder 2>/dev/null || true
  echo "sing-box removed and Ethernet DNS/IPv6 reset."
elif [[ "${PROXY_FOUND}" == "1" ]]; then
  echo "WARNING: Detected sing-box proxy artifacts:"
  [[ -f "${SINGBOX_PLIST}" ]] && echo "  - ${SINGBOX_PLIST}"
  [[ -f "${SINGBOX_BIN}" ]] && echo "  - ${SINGBOX_BIN}"
  [[ -d "${SINGBOX_ETC}" ]] && echo "  - ${SINGBOX_ETC}"
  echo "Re-run with --remove-proxy to uninstall sing-box and restore direct Ethernet networking."
else
  echo "No sing-box proxy installation detected."
fi

echo ""
echo "=== [2/3] Configuring Hearthstone Power/Zone logging ==="
if [[ "${SKIP_LOG_CONFIG}" == "1" ]]; then
  echo "Skipped writing log.config (--skip-log-config)."
else
  LOG_CONFIG_DIR="$(dirname "${LOG_CONFIG_PATH}")"
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] Would write ${LOG_CONFIG_PATH} with [Power] and [Zone] (Verbose=true, FilePrinting=true)"
  else
    mkdir -p "${LOG_CONFIG_DIR}"
    if [[ -f "${LOG_CONFIG_PATH}" ]]; then
      BACKUP_PATH="${LOG_CONFIG_PATH}.bak.$(date +%Y%m%d_%H%M%S)"
      cp "${LOG_CONFIG_PATH}" "${BACKUP_PATH}"
      echo "Backed up existing log.config -> ${BACKUP_PATH}"
    fi
    cat > "${LOG_CONFIG_PATH}" <<'EOF'
[Power]
LogLevel=1
FilePrinting=true
ConsolePrinting=false
ScreenPrinting=false
Verbose=true

[Zone]
LogLevel=1
FilePrinting=true
ConsolePrinting=false
ScreenPrinting=false
Verbose=true
EOF
    echo "Wrote Hearthstone log.config -> ${LOG_CONFIG_PATH}"
  fi
fi

echo ""
echo "=== [3/3] VM Network Info & Host Launch Command ==="
if [[ -z "${VM_TOKEN}" ]]; then
  VM_TOKEN="$(generate_token)"
fi
VM_IP="$(detect_vm_ip)"

echo "VM LAN IP (en0): ${VM_IP}"
echo "Executor Listen: http://${BIND_HOST}:${BIND_PORT}"
echo "Auth Token     : ${VM_TOKEN}"
echo ""
echo "Ensure inside macOS.utm:"
echo "  1. System Settings -> Privacy & Security -> Accessibility & Screen Recording"
echo "     are enabled for Terminal / Python (or BGExecutor.app)."
echo "  2. Hearthstone Logs are shared with the host Mac (UTM Shared Directory / SMB)."
echo "  3. Restart Hearthstone once after writing log.config so Power.log starts writing."
echo ""
echo "Run this command on the HOST Mac:"
echo "  PYTHONPATH=. .venv/bin/python scripts/run_bg_online_rl.py \\"
echo "    --mode vm \\"
echo "    --archon-url http://127.0.0.1:8000 \\"
echo "    --vm-url http://${VM_IP}:${BIND_PORT} \\"
echo "    --vm-token ${VM_TOKEN} \\"
echo "    --power-log ${SHARED_LOGS_DIR} \\"
echo "    --duplex \\"
echo "    --multimodal-train"

if [[ "${START_EXECUTOR}" == "1" ]]; then
  EXECUTOR_SCRIPT="${SCRIPT_DIR}/bg_vm_executor.py"
  if [[ ! -f "${EXECUTOR_SCRIPT}" ]]; then
    echo "Error: cannot find ${EXECUTOR_SCRIPT}" >&2
    exit 1
  fi
  RESOLVED_PYTHON="$(detect_python)"
  if [[ -z "${RESOLVED_PYTHON}" ]]; then
    echo "Error: python3 not found; specify --python <path>." >&2
    exit 1
  fi
  echo ""
  echo "Starting bg_vm_executor.py on ${BIND_HOST}:${BIND_PORT} with bearer token auth..."
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '[dry-run] exec %q %q --host %q --port %q --token %q\n' \
      "${RESOLVED_PYTHON}" "${EXECUTOR_SCRIPT}" "${BIND_HOST}" "${BIND_PORT}" "${VM_TOKEN}"
    exit 0
  fi
  exec "${RESOLVED_PYTHON}" "${EXECUTOR_SCRIPT}" \
    --host "${BIND_HOST}" \
    --port "${BIND_PORT}" \
    --token "${VM_TOKEN}"
fi
