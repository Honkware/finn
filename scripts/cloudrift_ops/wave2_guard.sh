#!/usr/bin/env bash
# Wave 2 CloudRift ops guardrails: strict VM allowlist termination, streamed zstd sync, and detached watchdog runner.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -euo pipefail
fi

_W2_SCRIPT_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/$(basename -- "${BASH_SOURCE[0]}")"
FINN_W2_ALLOWLIST="${FINN_W2_ALLOWLIST:-/tmp/finn_w2_allowlist.txt}"
FINN_W2_PREFIX="finn-w2-"
FINN_W2_LOG_DIR="${FINN_W2_LOG_DIR:-/tmp/finn_w2_jobs}"
FINN_W2_DRY_RUN="${FINN_W2_DRY_RUN:-0}"
HEARTBEAT_INTERVAL_SEC="${HEARTBEAT_INTERVAL_SEC:-60}"
MIN_DISK_FREE_GB="${MIN_DISK_FREE_GB:-40}"
JOB_TTL_SEC="${JOB_TTL_SEC:-21600}"
DISK_GUARD_PATH="${DISK_GUARD_PATH:-}"
SSH_OPTS="${SSH_OPTS:--o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15}"

_w2_die() {
    printf '[wave2_guard] ERROR: %s\n' "$*" >&2
    return 1
}

_w2_utc_now() {
    date -u +"%Y-%m-%dT%H:%M:%SZ"
}

_w2_valid_uuid() {
    local uuid="$1"
    [[ -n "${uuid}" && "${uuid}" =~ ^[A-Za-z0-9._-]+$ ]]
}

_w2_valid_name() {
    local name="$1"
    [[ "${name}" == "${FINN_W2_PREFIX}"* && "${name}" =~ ^[A-Za-z0-9._-]+$ ]]
}

register_vm() {
    if [[ $# -lt 2 ]]; then
        _w2_die "usage: register_vm <uuid> <vm_name>"
    fi
    local uuid="$1"
    local vm_name="$2"
    _w2_valid_uuid "${uuid}" || _w2_die "invalid VM UUID format: ${uuid}"
    _w2_valid_name "${vm_name}" || _w2_die "refusing to register VM without '${FINN_W2_PREFIX}' prefix: ${vm_name}"

    mkdir -p "$(dirname "${FINN_W2_ALLOWLIST}")"
    touch "${FINN_W2_ALLOWLIST}"
    chmod 600 "${FINN_W2_ALLOWLIST}" 2>/dev/null || true

    local tmp_file
    tmp_file="$(mktemp "${FINN_W2_ALLOWLIST}.XXXXXX")"
    awk -v target="${uuid}" '$1 != target { print }' "${FINN_W2_ALLOWLIST}" > "${tmp_file}"
    printf '%s %s %s\n' "${uuid}" "${vm_name}" "$(_w2_utc_now)" >> "${tmp_file}"
    mv "${tmp_file}" "${FINN_W2_ALLOWLIST}"
    chmod 600 "${FINN_W2_ALLOWLIST}" 2>/dev/null || true
    printf '[wave2_guard] registered %s (%s) in %s\n' "${uuid}" "${vm_name}" "${FINN_W2_ALLOWLIST}"
}

list_allowlist() {
    if [[ ! -f "${FINN_W2_ALLOWLIST}" ]]; then
        printf '[wave2_guard] allowlist is empty (%s does not exist)\n' "${FINN_W2_ALLOWLIST}"
        return 0
    fi
    cat "${FINN_W2_ALLOWLIST}"
}

safe_terminate() {
    if [[ $# -lt 1 ]]; then
        _w2_die "usage: safe_terminate <uuid> [vm_name]"
    fi
    local uuid="$1"
    local supplied_name="${2:-}"
    _w2_valid_uuid "${uuid}" || _w2_die "refusing to terminate invalid UUID: ${uuid}"

    if [[ ! -f "${FINN_W2_ALLOWLIST}" ]]; then
        _w2_die "refusing to terminate ${uuid}: allowlist ${FINN_W2_ALLOWLIST} does not exist"
    fi

    local entry
    entry="$(awk -v target="${uuid}" '$1 == target { print; exit }' "${FINN_W2_ALLOWLIST}")"
    if [[ -z "${entry}" ]]; then
        _w2_die "REFUSED: UUID ${uuid} is not registered in ${FINN_W2_ALLOWLIST} (non-finn VM protected)"
    fi

    local registered_name
    registered_name="$(awk '{ print $2 }' <<< "${entry}")"
    if ! _w2_valid_name "${registered_name}"; then
        _w2_die "REFUSED: registered VM name '${registered_name}' for ${uuid} lacks '${FINN_W2_PREFIX}' prefix"
    fi

    if [[ -n "${supplied_name}" ]]; then
        if ! _w2_valid_name "${supplied_name}"; then
            _w2_die "REFUSED: supplied VM name '${supplied_name}' lacks '${FINN_W2_PREFIX}' prefix"
        fi
        if [[ "${supplied_name}" != "${registered_name}" ]]; then
            _w2_die "REFUSED: supplied VM name '${supplied_name}' does not match allowlist name '${registered_name}' for ${uuid}"
        fi
    fi

    if [[ "${FINN_W2_DRY_RUN}" == "1" ]]; then
        printf '[wave2_guard] DRY_RUN safe_terminate approved: uuid=%s name=%s\n' "${uuid}" "${registered_name}"
        return 0
    fi

    if [[ -n "${CLOUDRIFT_TERMINATE_CMD:-}" ]]; then
        "${CLOUDRIFT_TERMINATE_CMD}" "${uuid}"
    elif command -v rift >/dev/null 2>&1; then
        rift vm terminate "${uuid}" --yes
    elif [[ -n "${CLOUDRIFT_API_KEY:-}" ]]; then
        local api_base="${CLOUDRIFT_API_BASE:-https://api.cloudrift.ai}"
        local resp_code
        resp_code="$(
            curl -sS -o /dev/null -w '%{http_code}' \
                -X DELETE \
                -H "Authorization: Bearer ${CLOUDRIFT_API_KEY}" \
                "${api_base}/v1/instances/${uuid}"
        )"
        if [[ "${resp_code}" -lt 200 || "${resp_code}" -ge 300 ]]; then
            _w2_die "CloudRift terminate API failed for ${uuid} (${registered_name}) with HTTP ${resp_code}"
        fi
    else
        _w2_die "no terminate backend configured (set CLOUDRIFT_TERMINATE_CMD, install rift CLI, or export CLOUDRIFT_API_KEY)"
    fi

    local tmp_file
    tmp_file="$(mktemp "${FINN_W2_ALLOWLIST}.XXXXXX")"
    awk -v target="${uuid}" '$1 != target { print }' "${FINN_W2_ALLOWLIST}" > "${tmp_file}"
    mv "${tmp_file}" "${FINN_W2_ALLOWLIST}"
    chmod 600 "${FINN_W2_ALLOWLIST}" 2>/dev/null || true
    printf '[wave2_guard] terminated %s (%s) and removed from allowlist\n' "${uuid}" "${registered_name}"
}

zsync_dir() {
    if [[ $# -lt 3 || $# -gt 4 ]]; then
        _w2_die "usage: zsync_dir <src_dir> <ssh_target> <dst_dir> [ssh_port]"
    fi
    local src_dir="$1"
    local ssh_target="$2"
    local dst_dir="$3"
    local ssh_port="${4:-22}"

    [[ -d "${src_dir}" ]] || _w2_die "source directory not found: ${src_dir}"
    [[ "${ssh_port}" =~ ^[0-9]+$ ]] || _w2_die "invalid ssh_port: ${ssh_port}"
    command -v tar >/dev/null 2>&1 || _w2_die "tar is required"
    command -v zstd >/dev/null 2>&1 || _w2_die "zstd is required"
    command -v ssh >/dev/null 2>&1 || _w2_die "ssh is required"

    local src_count
    src_count="$(find "${src_dir}" -type f | wc -l | tr -d '[:space:]')"

    local dst_q
    printf -v dst_q '%q' "${dst_dir}"

    local -a ssh_cmd=(ssh -p "${ssh_port}")
    if [[ -n "${SSH_OPTS}" ]]; then
        local -a extra_opts=()
        # shellcheck disable=SC2206
        extra_opts=(${SSH_OPTS})
        ssh_cmd+=("${extra_opts[@]}")
    fi

    printf '[wave2_guard] zsync_dir %s (%s files) -> %s:%s (port %s)\n' \
        "${src_dir}" "${src_count}" "${ssh_target}" "${dst_dir}" "${ssh_port}"

    tar -C "${src_dir}" -cf - . \
        | zstd -T4 -1 -q \
        | "${ssh_cmd[@]}" "${ssh_target}" "mkdir -p ${dst_q} && zstd -dc -T4 | tar -C ${dst_q} -xf -"

    local dst_count
    dst_count="$("${ssh_cmd[@]}" "${ssh_target}" "find ${dst_q} -type f | wc -l" | tr -d '[:space:]')"
    if [[ ! "${dst_count}" =~ ^[0-9]+$ ]]; then
        _w2_die "zsync_dir failed to read remote file count on ${ssh_target}:${dst_dir} (got '${dst_count}')"
    fi
    if [[ "${dst_count}" -lt "${src_count}" ]]; then
        _w2_die "zsync_dir file-count mismatch: src=${src_count} dst=${dst_count} (${ssh_target}:${dst_dir})"
    fi

    printf '[wave2_guard] zsync_dir verified: src_files=%s dst_files=%s\n' "${src_count}" "${dst_count}"
}

_w2_disk_free_gb() {
    local check_path="$1"
    local avail_kb
    avail_kb="$(df -Pk "${check_path}" | awk 'NR==2 { print $4 }')"
    if [[ ! "${avail_kb}" =~ ^[0-9]+$ ]]; then
        printf '0'
        return 0
    fi
    awk -v kb="${avail_kb}" 'BEGIN { printf "%.2f", kb / 1048576.0 }'
}

_w2_gpu_util() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        local util
        util="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | paste -sd ',' - || true)"
        if [[ -n "${util}" ]]; then
            printf '%s' "${util}"
            return 0
        fi
    fi
    printf 'n/a'
}

_w2_json_escape() {
    local raw="$1"
    raw="${raw//\\/\\\\}"
    raw="${raw//\"/\\\"}"
    raw="${raw//$'\t'/ }"
    raw="${raw//$'\r'/}"
    raw="${raw//$'\n'/ }"
    printf '%s' "${raw}"
}

_w2_kill_pgroup() {
    local pgid="$1"
    kill -TERM -- "-${pgid}" 2>/dev/null || kill -TERM "${pgid}" 2>/dev/null || true
    local waited=0
    while kill -0 "${pgid}" 2>/dev/null && [[ "${waited}" -lt 15 ]]; do
        sleep 1
        waited=$(( waited + 1 ))
    done
    if kill -0 "${pgid}" 2>/dev/null; then
        kill -KILL -- "-${pgid}" 2>/dev/null || kill -KILL "${pgid}" 2>/dev/null || true
    fi
}

_w2_watchdog_loop() {
    local job_name="$1"
    local job_pid="$2"
    local log_file="$3"
    local hb_file="$4"
    local hb_jsonl="$5"
    local check_path="$6"
    local start_epoch
    start_epoch="$(date +%s)"

    while true; do
        local now_epoch elapsed alive disk_gb gpu_util last_line progress_esc status_reason
        now_epoch="$(date +%s)"
        elapsed=$(( now_epoch - start_epoch ))
        if kill -0 "${job_pid}" 2>/dev/null; then
            alive="true"
        else
            alive="false"
        fi
        disk_gb="$(_w2_disk_free_gb "${check_path}")"
        gpu_util="$(_w2_gpu_util)"
        last_line=""
        if [[ -f "${log_file}" ]]; then
            last_line="$(tail -n 20 "${log_file}" | awk 'NF { line = $0 } END { print line }' | cut -c 1-240)"
        fi
        progress_esc="$(_w2_json_escape "${last_line}")"
        status_reason="running"

        local disk_low=0
        if awk -v d="${disk_gb}" -v min="${MIN_DISK_FREE_GB}" 'BEGIN { exit !(d < min) }'; then
            disk_low=1
        fi

        if [[ "${alive}" == "true" && "${disk_low}" -eq 1 ]]; then
            status_reason="disk_guard_kill"
            printf '[wave2_guard] DISK GUARD TRIGGERED (%s GB < %s GB on %s): stopping %s (pid=%s)\n' \
                "${disk_gb}" "${MIN_DISK_FREE_GB}" "${check_path}" "${job_name}" "${job_pid}" >> "${log_file}"
            _w2_kill_pgroup "${job_pid}"
            alive="false"
        elif [[ "${alive}" == "true" && "${JOB_TTL_SEC}" -gt 0 && "${elapsed}" -ge "${JOB_TTL_SEC}" ]]; then
            status_reason="ttl_watchdog_kill"
            printf '[wave2_guard] TTL WATCHDOG TRIGGERED (%ss >= %ss): stopping %s (pid=%s)\n' \
                "${elapsed}" "${JOB_TTL_SEC}" "${job_name}" "${job_pid}" >> "${log_file}"
            _w2_kill_pgroup "${job_pid}"
            alive="false"
        elif [[ "${alive}" == "false" ]]; then
            status_reason="exited"
        fi

        local payload
        payload="$(printf '{"ts_utc":"%s","job_name":"%s","pid":%s,"alive":%s,"status":"%s","elapsed_sec":%s,"ttl_sec":%s,"disk_free_gb":%s,"gpu_util":"%s","progress":"%s"}' \
            "$(_w2_utc_now)" \
            "$(_w2_json_escape "${job_name}")" \
            "${job_pid}" \
            "${alive}" \
            "${status_reason}" \
            "${elapsed}" \
            "${JOB_TTL_SEC}" \
            "${disk_gb}" \
            "$(_w2_json_escape "${gpu_util}")" \
            "${progress_esc}")"

        printf '%s\n' "${payload}" > "${hb_file}.tmp"
        mv "${hb_file}.tmp" "${hb_file}"
        printf '%s\n' "${payload}" >> "${hb_jsonl}"

        if [[ "${alive}" != "true" ]]; then
            break
        fi
        sleep "${HEARTBEAT_INTERVAL_SEC}"
    done
}

launch_detached() {
    if [[ $# -lt 2 ]]; then
        _w2_die "usage: launch_detached <job_name> <cmd...>"
    fi
    local job_name="$1"
    shift
    [[ "${job_name}" =~ ^[A-Za-z0-9._-]+$ ]] || _w2_die "invalid job_name: ${job_name}"

    mkdir -p "${FINN_W2_LOG_DIR}"
    local pid_file="${FINN_W2_LOG_DIR}/${job_name}.pid"
    local wd_pid_file="${FINN_W2_LOG_DIR}/${job_name}.watchdog.pid"
    local log_file="${FINN_W2_LOG_DIR}/${job_name}.log"
    local hb_file="${FINN_W2_LOG_DIR}/${job_name}.heartbeat.json"
    local hb_jsonl="${FINN_W2_LOG_DIR}/${job_name}.heartbeat.jsonl"

    if [[ -f "${pid_file}" ]]; then
        local existing_pid
        existing_pid="$(cat "${pid_file}" 2>/dev/null || true)"
        if [[ -n "${existing_pid}" ]] && kill -0 "${existing_pid}" 2>/dev/null; then
            _w2_die "job '${job_name}' is already running (pid=${existing_pid})"
        fi
    fi

    local check_path="${DISK_GUARD_PATH}"
    if [[ -z "${check_path}" ]]; then
        if [[ -d /workspace ]]; then
            check_path="/workspace"
        else
            check_path="${FINN_W2_LOG_DIR}"
        fi
    fi

    local disk_gb
    disk_gb="$(_w2_disk_free_gb "${check_path}")"
    if awk -v d="${disk_gb}" -v min="${MIN_DISK_FREE_GB}" 'BEGIN { exit !(d < min) }'; then
        _w2_die "refusing to launch '${job_name}': only ${disk_gb} GB free on ${check_path} (< ${MIN_DISK_FREE_GB} GB)"
    fi

    nohup setsid "$@" >> "${log_file}" 2>&1 < /dev/null &
    local job_pid=$!
    printf '%s\n' "${job_pid}" > "${pid_file}"

    nohup setsid bash -c '
        source "$1"
        _w2_watchdog_loop "$2" "$3" "$4" "$5" "$6" "$7"
    ' _ "${_W2_SCRIPT_PATH}" "${job_name}" "${job_pid}" "${log_file}" "${hb_file}" "${hb_jsonl}" "${check_path}" \
        >/dev/null 2>&1 < /dev/null &
    local wd_pid=$!
    printf '%s\n' "${wd_pid}" > "${wd_pid_file}"

    printf '[wave2_guard] launched job=%s pid=%s watchdog_pid=%s log=%s heartbeat=%s ttl=%ss disk_guard=%sGB\n' \
        "${job_name}" "${job_pid}" "${wd_pid}" "${log_file}" "${hb_file}" "${JOB_TTL_SEC}" "${MIN_DISK_FREE_GB}"
}

status_job() {
    if [[ $# -lt 1 ]]; then
        _w2_die "usage: status_job <job_name>"
    fi
    local job_name="$1"
    local pid_file="${FINN_W2_LOG_DIR}/${job_name}.pid"
    local hb_file="${FINN_W2_LOG_DIR}/${job_name}.heartbeat.json"
    if [[ ! -f "${pid_file}" ]]; then
        _w2_die "no PID file found for job '${job_name}' in ${FINN_W2_LOG_DIR}"
    fi
    local pid
    pid="$(cat "${pid_file}")"
    local alive="false"
    if kill -0 "${pid}" 2>/dev/null; then
        alive="true"
    fi
    printf 'job=%s pid=%s alive=%s\n' "${job_name}" "${pid}" "${alive}"
    if [[ -f "${hb_file}" ]]; then
        cat "${hb_file}"
    fi
}

stop_job() {
    if [[ $# -lt 1 ]]; then
        _w2_die "usage: stop_job <job_name>"
    fi
    local job_name="$1"
    local pid_file="${FINN_W2_LOG_DIR}/${job_name}.pid"
    local wd_pid_file="${FINN_W2_LOG_DIR}/${job_name}.watchdog.pid"
    if [[ -f "${pid_file}" ]]; then
        local pid
        pid="$(cat "${pid_file}")"
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            _w2_kill_pgroup "${pid}"
        fi
    fi
    if [[ -f "${wd_pid_file}" ]]; then
        local wd_pid
        wd_pid="$(cat "${wd_pid_file}")"
        if [[ -n "${wd_pid}" ]] && kill -0 "${wd_pid}" 2>/dev/null; then
            _w2_kill_pgroup "${wd_pid}"
        fi
    fi
    printf '[wave2_guard] stopped job=%s\n' "${job_name}"
}

_w2_usage() {
    cat <<'EOF'
Usage: wave2_guard.sh <command> [args...]

Commands:
  register_vm <uuid> <vm_name>                    Register finn-w2-* VM in /tmp/finn_w2_allowlist.txt
  list_allowlist                                  Print registered Wave 2 VM allowlist
  safe_terminate <uuid> [vm_name]                 Terminate VM only if allowlisted with finn-w2- prefix
  zsync_dir <src_dir> <ssh_target> <dst_dir> [p]  Stream tar | zstd -T4 -1 over SSH and verify file count
  launch_detached <job_name> <cmd...>             Run detached job with PID, 60s JSON heartbeat, 40GB disk guard, and TTL watchdog
  status_job <job_name>                           Show detached job liveness and latest JSON heartbeat
  stop_job <job_name>                             Terminate detached job and its watchdog cleanly
EOF
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    cmd="${1:-}"
    if [[ -z "${cmd}" || "${cmd}" == "-h" || "${cmd}" == "--help" ]]; then
        _w2_usage
        exit 0
    fi
    shift
    case "${cmd}" in
        register_vm|list_allowlist|safe_terminate|zsync_dir|launch_detached|status_job|stop_job)
            "${cmd}" "$@"
            ;;
        *)
            _w2_usage >&2
            _w2_die "unknown command: ${cmd}"
            ;;
    esac
fi
