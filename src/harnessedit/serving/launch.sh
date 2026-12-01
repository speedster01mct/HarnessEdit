#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$SCRIPT_DIR/../..${PYTHONPATH:+:$PYTHONPATH}"
REPO_ROOT="$("${PYTHON_BIN:-python}" -c 'from harnessedit.common.paths import project_root; print(project_root())')"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

usage() {
  cat <<'EOF'
Usage: bash scripts/serve.sh [options]

Independent pools (default: eight A800s):
  --generator ID              qwen_image2.1 (default), flux2_klein_9b, bagel_7b_mot
  --generator-env NAME        Optional conda environment for Generator processes
  --config-dir PATH           Runtime config directory (default: configs)
  --vlm-gpus DEVICES           Framework replicas, default GPU 0,1,2,3 (Qwen3.5-9B).
  --judge-gpus DEVICES         Scoring replicas, default GPU 4,5 (Qwen3.8-27B).
  --generator-gpus DEVICES     Generator replicas, default GPU 6,7.
                               Specify all three lists together for manual layout.
  --groups auto               Four task entrances share two Judges and two Generators.
  --visible-devices DEVICES    Allowed GPUs; CUDA_VISIBLE_DEVICES or nvidia-smi discovery.
  --max-used-memory-mib MIB    Skip GPUs above this used-memory threshold (1024).
  --include-busy               Include busy GPUs after manual availability checks.
  --vlm-base-port PORT         First framework VLM port (8011).
  --judge-base-port PORT       First Judge port (8051).
  --generator-base-port PORT   First Generator port (8008).
  --port-stride INTEGER        Replica port increment (10).
  --log-dir DIR                Service logs (outputs/services/default/logs).
  --host HOST                  Bind host (127.0.0.1).
  --dry-run                    Print assignments without loading or writing files.
  --startup-timeout SECONDS    Wait for all model health endpoints before publishing (1800).

Specialist baselines:
  --prompt-enhancer ID        qwen-edit-pe, editthinker, hunyuan-promptenhancer-edit.
  --pe-gpus DEVICES           Specialist replicas (default: first two framework GPUs).
                               Co-resident model requests serialize by physical GPU.
  --pe-base-port PORT         First specialist port (8079).
  --external-settings PATH    configs/runtime/external_baselines.yaml.

Explicit model placement:
  --vlm-device DEVICES         One framework model spanning these GPU(s).
  --judge-device DEVICES       One Judge spanning these GPU(s).
  --generator-device DEVICES   One Generator spanning these GPU(s).
                               Specify all three; exclusive role assignments required.
  -h, --help                   Show help.

Automatic allocation requires eight available GPUs and uses exactly 4/2/2.
Manual layouts may use different replica counts. The three primary pools are
independent and cannot overlap. Models load local weights only; no downloads.
Framework path: QWEN3_VL_MODEL_PATH or ../models/{vlms,vlm}/Qwen3.5-9B.
Judge path: QWEN3_JUDGE_MODEL_PATH or ../models/{vlms,vlm}/Qwen3.8-27B.
Manifest: outputs/services/default/pool.json (EDITROUTER_SERVICE_MANIFEST).

EOF
}

die() {
  printf 'serve.sh: %s\n' "$*" >&2
  exit 2
}

configure_generator_python() {
  generator_python=("$python_bin")
  [[ -n "$generator_env" ]] || return 0
  local conda_executable="${CONDA_EXE:-}"
  if [[ ! -x "$conda_executable" ]]; then
    conda_executable="$(type -P conda || true)"
  fi
  [[ -n "$conda_executable" && -x "$conda_executable" ]] || die "Cannot find a Conda executable for --generator-env $generator_env; export CONDA_EXE to the full path of conda"
  generator_python=("$conda_executable" run --no-capture-output -n "$generator_env" python)
  local nvjitlink_dir
  nvjitlink_dir="$("${generator_python[@]}" -c '
import sysconfig
from pathlib import Path
folder = Path(sysconfig.get_path("purelib")) / "nvidia/nvjitlink/lib"
print(folder if (folder / "libnvJitLink.so.12").is_file() else "")
')" \
    || die "Cannot run Python in Conda environment '$generator_env'; inspect the error above"
  if [[ -n "$nvjitlink_dir" ]]; then
    generator_python=(env "LD_LIBRARY_PATH=$nvjitlink_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "${generator_python[@]}")
    printf 'Generator nvJitLink: %s\n' "$nvjitlink_dir"
  fi
  "${generator_python[@]}" -c '
import sys
print("Generator Python:", sys.executable, flush=True)
import torch
print("Generator Torch:", torch.__version__, "CUDA:", torch.version.cuda, flush=True)
' || die "PyTorch/CUDA import failed in Generator environment '$generator_env'; repair that environment before starting model services"
}

normalize_devices() {
  local value="${1//[[:space:]]/}"
  [[ -n "$value" && "$value" != -* && "$value" != *, && "$value" != ,* && "$value" != *,,* ]] || return 1
  printf '%s' "$value"
}

contains_device() {
  local needle="$1"
  shift
  local candidate
  for candidate in "$@"; do
    [[ "$candidate" == "$needle" ]] && return 0
  done
  return 1
}

validate_assignment() {
  local label="$1"
  local assignment="$2"
  shift 2
  local -a pool=("$@") assigned=()
  local device
  IFS=',' read -r -a assigned <<< "$assignment"
  for device in "${assigned[@]}"; do
    contains_device "$device" "${pool[@]}" || die "$label device '$device' is not in the visible GPU pool"
  done
}

validate_port() {
  local label="$1" value="$2"
  [[ "$value" =~ ^[0-9]+$ ]] || die "$label must be an integer: $value"
  value=$((10#$value))
  ((value >= 1 && value <= 65535)) || die "$label must be in [1, 65535]: $value"
}

port_available() {
  "$python_bin" -c 'import socket,sys; s=socket.socket(); s.bind((sys.argv[1], int(sys.argv[2]))); s.close()' "$1" "$2" >/dev/null 2>&1
}

visible_devices_arg=""
vlm_devices_arg=""
judge_devices_arg=""
generator_devices_arg=""
groups_arg="auto"
vlm_gpus_arg=""
judge_gpus_arg=""
generator_gpus_arg=""
pe_method=""
pe_gpus_arg=""
pe_base_port="8079"
external_settings="configs/runtime/external_baselines.yaml"
max_used_memory_mib="1024"
include_busy=0
vlm_base_port="8011"
judge_base_port="8051"
generator_base_port="8008"
port_stride="10"
bind_host="127.0.0.1"
log_dir_arg="outputs/services/default/logs"
dry_run=0
startup_timeout="${EDITROUTER_STARTUP_TIMEOUT:-1800}"
shutdown_timeout="${EDITROUTER_SHUTDOWN_TIMEOUT:-15}"
[[ "$shutdown_timeout" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "EDITROUTER_SHUTDOWN_TIMEOUT must be non-negative seconds"

generator_id=""
generator_env=""
config_dir="configs"
while (($#)); do
  case "$1" in
    --generator|--generator-env|--config-dir|--prompt-enhancer|--external-settings|--pe-base-port)
      (($# >= 2)) || die "$1 requires a value"
      case "$1" in
        --generator) generator_id="$2" ;;
        --generator-env) generator_env="$2" ;;
        --config-dir) config_dir="$2" ;;
        --prompt-enhancer) pe_method="$2" ;;
        --external-settings) external_settings="$2" ;;
        --pe-base-port) pe_base_port="$2" ;;
      esac
      shift 2
      ;;
    --visible-devices)
      (($# >= 2)) || die "$1 requires a comma-separated device list"
      visible_devices_arg="$2"
      shift 2
      ;;
    --vlm-device|--vlm-devices)
      (($# >= 2)) || die "$1 requires a comma-separated device list"
      vlm_devices_arg="$2"
      shift 2
      ;;
    --judge-device|--judge-devices)
      (($# >= 2)) || die "$1 requires a comma-separated device list"
      judge_devices_arg="$2"
      shift 2
      ;;
    --generator-device|--generator-devices)
      (($# >= 2)) || die "$1 requires a comma-separated device list"
      generator_devices_arg="$2"
      shift 2
      ;;
    --vlm-gpus|--judge-gpus|--generator-gpus|--pe-gpus)
      (($# >= 2)) || die "$1 requires a comma-separated GPU list"
      case "$1" in
        --vlm-gpus) vlm_gpus_arg="$2" ;;
        --judge-gpus) judge_gpus_arg="$2" ;;
        --generator-gpus) generator_gpus_arg="$2" ;;
        --pe-gpus) pe_gpus_arg="$2" ;;
      esac
      shift 2
      ;;
    --groups)
      (($# >= 2)) || die "$1 requires COUNT or auto"
      groups_arg="$2"
      shift 2
      ;;
    --max-used-memory-mib)
      (($# >= 2)) || die "$1 requires an integer"
      max_used_memory_mib="$2"
      shift 2
      ;;
    --include-busy)
      include_busy=1
      shift
      ;;
    --vlm-base-port)
      (($# >= 2)) || die "$1 requires a port"
      vlm_base_port="$2"
      shift 2
      ;;
    --judge-base-port)
      (($# >= 2)) || die "$1 requires a port"
      judge_base_port="$2"
      shift 2
      ;;
    --generator-base-port)
      (($# >= 2)) || die "$1 requires a port"
      generator_base_port="$2"
      shift 2
      ;;
    --port-stride)
      (($# >= 2)) || die "$1 requires a positive integer"
      port_stride="$2"
      shift 2
      ;;
    --host)
      (($# >= 2)) || die "$1 requires a host"
      bind_host="$2"
      shift 2
      ;;
    --log-dir)
      (($# >= 2)) || die "$1 requires a directory"
      log_dir_arg="$2"
      shift 2
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    --startup-timeout)
      (($# >= 2)) || die "$1 requires seconds"
      startup_timeout="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1 (use --help for usage)"
      ;;
  esac
done

[[ "$groups_arg" == "auto" ]] || die "--groups accepts auto; use --vlm-gpus and --generator-gpus for explicit pools"
[[ -z "$pe_method" || "$pe_method" == "qwen-edit-pe" || "$pe_method" == "editthinker" || "$pe_method" == "hunyuan-promptenhancer-edit" ]] || die "--prompt-enhancer supports qwen-edit-pe, editthinker or hunyuan-promptenhancer-edit"
[[ -z "$pe_gpus_arg" || -n "$pe_method" ]] || die "--pe-gpus requires --prompt-enhancer"
[[ "$max_used_memory_mib" =~ ^[0-9]+$ ]] || die "--max-used-memory-mib must be a non-negative integer"
validate_port "--vlm-base-port" "$vlm_base_port"
validate_port "--judge-base-port" "$judge_base_port"
validate_port "--generator-base-port" "$generator_base_port"
validate_port "--pe-base-port" "$pe_base_port"
vlm_base_port=$((10#$vlm_base_port))
judge_base_port=$((10#$judge_base_port))
generator_base_port=$((10#$generator_base_port))
pe_base_port=$((10#$pe_base_port))
max_used_memory_mib=$((10#$max_used_memory_mib))
[[ "$port_stride" =~ ^[1-9][0-9]*$ ]] || die "--port-stride must be a positive integer"
[[ "$startup_timeout" =~ ^[0-9]+([.][0-9]+)?$ && "$startup_timeout" =~ [1-9] ]] || die "--startup-timeout must be positive seconds"

python_bin="${PYTHON_BIN:-python}"
command -v "$python_bin" >/dev/null 2>&1 || die "Python executable not found: $python_bin"

visible_source="${visible_devices_arg:-${CUDA_VISIBLE_DEVICES:-}}"
if [[ -z "$visible_source" ]]; then
  command -v nvidia-smi >/dev/null 2>&1 || die "cannot discover GPUs; set CUDA_VISIBLE_DEVICES or pass --visible-devices"
  if ! visible_source="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | paste -sd, -)"; then
    die "nvidia-smi could not discover GPUs; pass --visible-devices explicitly"
  fi
fi
visible_devices="$(normalize_devices "$visible_source")" || die "invalid or empty visible device list: '$visible_source'"
IFS=',' read -r -a gpu_pool <<< "$visible_devices"
declare -A seen_devices=()
for device in "${gpu_pool[@]}"; do
  [[ "$device" =~ ^[0-9]+$ || "$device" =~ ^(GPU-|MIG-)[A-Za-z0-9/-]+$ ]] || die "invalid GPU identifier: $device"
  [[ -z "${seen_devices[$device]:-}" ]] || die "duplicate visible GPU: $device"
  seen_devices["$device"]=1
done

vlm_explicit="${vlm_devices_arg:-${QWEN3_VL_VISIBLE_DEVICES:-}}"
judge_explicit="${judge_devices_arg:-${QWEN3_JUDGE_VISIBLE_DEVICES:-}}"
generator_explicit="${generator_devices_arg:-${QWEN_IMAGE_EDIT_VISIBLE_DEVICES:-}}"
if [[ -n "$vlm_gpus_arg$judge_gpus_arg$generator_gpus_arg" ]]; then
  [[ -n "$vlm_gpus_arg" && -n "$judge_gpus_arg" && -n "$generator_gpus_arg" ]] || die "specify --vlm-gpus, --judge-gpus and --generator-gpus together"
  [[ -z "$vlm_explicit$judge_explicit$generator_explicit" ]] || die "replica GPU lists cannot be combined with model-spanning device options"
fi
if [[ -n "$vlm_explicit$judge_explicit$generator_explicit" ]]; then
  [[ -n "$vlm_explicit" && -n "$judge_explicit" && -n "$generator_explicit" ]] || die "specify --vlm-device, --judge-device and --generator-device together"
fi

declare -a free_pool=() busy_pool=()
if ((include_busy == 1)) || [[ ( -n "$vlm_explicit" || -n "$vlm_gpus_arg" ) ]]; then
  free_pool=("${gpu_pool[@]}")
else
  usage_rows=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    usage_rows="$(nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits 2>/dev/null || true)"
  fi
  if [[ -z "$usage_rows" ]]; then
    die "cannot query GPU memory occupancy; use --include-busy only after confirming these GPUs are available"
  fi
  declare -A used_memory=()
  declare -A physical_gpu=() seen_physical=()
  if [[ -n "$usage_rows" ]]; then
    while IFS=',' read -r raw_index raw_uuid raw_used; do
      index="${raw_index//[[:space:]]/}"
      if [[ -z "$raw_used" ]]; then raw_used="$raw_uuid"; raw_uuid=""; fi
      gpu_uuid="${raw_uuid//[[:space:]]/}"
      used="${raw_used//[[:space:]]/}"
      [[ -n "$index" && "$used" =~ ^[0-9]+$ ]] && used_memory["$index"]="$used"
      [[ -n "$gpu_uuid" && "$used" =~ ^[0-9]+$ ]] && used_memory["$gpu_uuid"]="$used"
      [[ -z "$index" ]] || physical_gpu["$index"]="$index"
      [[ -z "$gpu_uuid" ]] || physical_gpu["$gpu_uuid"]="$index"
    done <<< "$usage_rows"
  fi
  for device in "${gpu_pool[@]}"; do
    canonical="${physical_gpu[$device]:-$device}"
    [[ -z "${seen_physical[$canonical]:-}" ]] || die "visible pool contains two aliases for GPU $canonical"
    seen_physical["$canonical"]=1
    if [[ -n "$usage_rows" && -z "${used_memory[$device]+known}" ]]; then
      die "cannot measure GPU $device; use a physical index/UUID or explicitly assign --gpu-pairs"
    fi
    used="${used_memory[$device]:-0}"
    if ((used > max_used_memory_mib)); then
      busy_pool+=("$device(${used}MiB)")
    else
      free_pool+=("$device")
    fi
  done
fi

((${#free_pool[@]} > 0)) || die "no free GPU remains below ${max_used_memory_mib} MiB; use --include-busy or explicit GPU placement"

declare -a vlm_assignments=() judge_assignments=() generator_assignments=() pe_assignments=()
if [[ -n "$vlm_gpus_arg" ]]; then
  vlm_gpus_arg="$(normalize_devices "$vlm_gpus_arg")" || die "invalid --vlm-gpus"
  judge_gpus_arg="$(normalize_devices "$judge_gpus_arg")" || die "invalid --judge-gpus"
  generator_gpus_arg="$(normalize_devices "$generator_gpus_arg")" || die "invalid --generator-gpus"
  IFS=',' read -r -a vlm_assignments <<< "$vlm_gpus_arg"
  IFS=',' read -r -a judge_assignments <<< "$judge_gpus_arg"
  IFS=',' read -r -a generator_assignments <<< "$generator_gpus_arg"
elif [[ -n "$vlm_explicit" ]]; then
  vlm_assignments=("$(normalize_devices "$vlm_explicit")") || die "invalid VLM devices"
  judge_assignments=("$(normalize_devices "$judge_explicit")") || die "invalid Judge devices"
  generator_assignments=("$(normalize_devices "$generator_explicit")") || die "invalid Generator devices"
else
  ((${#free_pool[@]} >= 8)) || die "4/2/2 layout requires eight available GPUs; found ${#free_pool[@]}. Free the cards or explicitly set all three role lists."
  vlm_assignments=("${free_pool[@]:0:4}")
  judge_assignments=("${free_pool[@]:4:2}")
  generator_assignments=("${free_pool[@]:6:2}")
fi
# Primary pools are exclusive even for a model spanning several cards.
declare -A assigned_pool_gpus=()
for assignment in "${vlm_assignments[@]}" "${judge_assignments[@]}" "${generator_assignments[@]}"; do
  validate_assignment Model "$assignment" "${gpu_pool[@]}"
  IFS=',' read -r -a assigned <<< "$assignment"
  for device in "${assigned[@]}"; do
    [[ -z "${assigned_pool_gpus[$device]:-}" ]] || die "GPU $device appears in more than one primary model replica"
    assigned_pool_gpus["$device"]=1
  done
done
if [[ -n "$pe_method" ]]; then
  pe_gpus_arg="${pe_gpus_arg:-$(IFS=,; echo "${vlm_assignments[*]:0:2}")}"
  pe_gpus_arg="$(normalize_devices "$pe_gpus_arg")" || die "invalid --pe-gpus"
  validate_assignment PE "$pe_gpus_arg" "${gpu_pool[@]}"
  IFS=',' read -r -a pe_assignments <<< "$pe_gpus_arg"
  declare -A pe_seen=()
  for device in "${pe_assignments[@]}"; do
    [[ -z "${pe_seen[$device]:-}" ]] || die "duplicate PE GPU: $device"
    pe_seen["$device"]=1
  done
fi

vlm_count="${#vlm_assignments[@]}"
judge_count="${#judge_assignments[@]}"
generator_count="${#generator_assignments[@]}"
pe_count="${#pe_assignments[@]}"
((judge_base_port + (judge_count - 1) * port_stride <= 65535)) || die "Judge ports exceed 65535"
((vlm_base_port + (vlm_count - 1) * port_stride <= 65535)) || die "VLM ports exceed 65535"
((generator_base_port + (generator_count - 1) * port_stride <= 65535)) || die "Generator ports exceed 65535"
((pe_base_port + (pe_count - 1) * port_stride <= 65535)) || die "PE ports exceed 65535"
pe_model_path=""; pe_model_name=""
if [[ -n "$pe_method" ]]; then
  pe_description="$("$python_bin" -m harnessedit.serving.prompt_enhancer --method "$pe_method" --settings "$external_settings" --describe)"
  mapfile -t pe_settings <<< "$pe_description"
  pe_model_path="${pe_settings[0]}"; pe_model_name="${pe_settings[1]}"
fi
generator_description_args=(-m harnessedit.serving.image_edit --config-dir "$config_dir" --describe)
[[ -z "$generator_id" ]] || generator_description_args+=(--generator "$generator_id")
generator_description="$("$python_bin" "${generator_description_args[@]}")"
mapfile -t generator_settings <<<"$generator_description"
generator_id="${generator_settings[2]}"
generator_model_path="${generator_settings[0]}"
if [[ "$generator_id" == "qwen_image2.1" && -n "${QWEN_IMAGE_EDIT_MODEL_PATH:-}" ]]; then
  generator_model_path="$QWEN_IMAGE_EDIT_MODEL_PATH"
fi
printf 'Generator: %s (%s) weights=%s\n' "$generator_id" "${generator_settings[1]}" "$generator_model_path"
printf 'Visible GPU pool: %s\n' "$visible_devices"
if ((${#busy_pool[@]})); then
  printf 'Skipped busy GPUs (> %s MiB used): %s\n' "$max_used_memory_mib" "${busy_pool[*]}"
fi
model_description="$("$python_bin" -m harnessedit.serving.models "$config_dir")"
mapfile -t model_settings <<< "$model_description"
vlm_model_path="${model_settings[0]}"; vlm_model_name="${model_settings[1]}"
judge_model_path="${model_settings[2]}"; judge_model_name="${model_settings[3]}"
printf 'Independent pools: VLM=%s Judge=%s Generator=%s | task entrances=%s\n' "$vlm_count" "$judge_count" "$generator_count" "$vlm_count"
printf 'Framework: %s weights=%s\nJudge: %s weights=%s\n' "$vlm_model_name" "$vlm_model_path" "$judge_model_name" "$judge_model_path"
((pe_count == 0)) || printf 'Official prompt enhancer: PE=%s model=%s weights=%s (shared-GPU requests serialize)\n' "$pe_count" "$pe_model_name" "$pe_model_path"
roles=(vlm judge generator)
((pe_count == 0)) || roles+=(pe)
declare -A claimed_ports=()
for role in "${roles[@]}"; do
  if [[ "$role" == "vlm" ]]; then
    assignments=("${vlm_assignments[@]}"); base_port="$vlm_base_port"; label=VLM
  elif [[ "$role" == "judge" ]]; then
    assignments=("${judge_assignments[@]}"); base_port="$judge_base_port"; label=Judge
  elif [[ "$role" == "generator" ]]; then
    assignments=("${generator_assignments[@]}"); base_port="$generator_base_port"; label=Generator
  else
    assignments=("${pe_assignments[@]}"); base_port="$pe_base_port"; label=PE
  fi
  for ((index = 0; index < ${#assignments[@]}; index++)); do
    port=$((base_port + index * port_stride))
    [[ -z "${claimed_ports[$port]:-}" ]] || die "port collision at $port; adjust base ports or --port-stride"
    claimed_ports["$port"]=1
    printf '  %s %s: GPU=%s http://%s:%s/v1\n' "$label" "$index" "${assignments[index]}" "$bind_host" "$port"
  done
done
((dry_run == 0)) || exit 0
[[ -d "$vlm_model_path" ]] || die "VLM model directory does not exist: $vlm_model_path"
[[ -d "$judge_model_path" ]] || die "Judge model directory does not exist: $judge_model_path"
[[ "$generator_model_path" == /* ]] || generator_model_path="$REPO_ROOT/$generator_model_path"
[[ -d "$generator_model_path" ]] || die "Generator model directory does not exist: $generator_model_path"
[[ -z "$pe_method" || -d "$pe_model_path" ]] || die "PE model directory does not exist: $pe_model_path"
configure_generator_python
dependency_roles=(--role vlm --role judge)
[[ -z "$pe_method" ]] || dependency_roles+=(--role prompt_enhancer)
if [[ -z "$generator_env" ]]; then
  "$python_bin" -m harnessedit.serving.dependencies "${dependency_roles[@]}" --role generator --generator "$generator_id" || exit $?
else
  "$python_bin" -m harnessedit.serving.dependencies "${dependency_roles[@]}" || exit $?
  "${generator_python[@]}" -m harnessedit.serving.dependencies --role generator --generator "$generator_id" || exit $?
fi
for port in "${!claimed_ports[@]}"; do
  port_available "$bind_host" "$port" || die "service port is already in use: $bind_host:$port"
done
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
manifest="${EDITROUTER_SERVICE_MANIFEST:-outputs/services/default/pool.json}"
[[ "$manifest" == /* ]] || manifest="$REPO_ROOT/$manifest"
command -v flock >/dev/null 2>&1 || die "Linux flock is required for the service-pool lease"
command -v setsid >/dev/null 2>&1 || die "Linux setsid is required to isolate model service processes"
mkdir -p "$(dirname "$manifest")"
exec {pool_lock_fd}>"${manifest}.lock"
flock -n "$pool_lock_fd" || die "a service-pool launcher is already running for $manifest"
log_dir="$log_dir_arg"
[[ "$log_dir" == /* ]] || log_dir="$REPO_ROOT/$log_dir"
mkdir -p "$log_dir"
printf 'Logs: %s/{vlm,judge,generator,pe}_<N>.log\n' "$log_dir"
declare -a pids=() service_labels=() service_logs=()
cleanup() {
  trap '' INT TERM
  if ((${#pids[@]})); then
    local -a stop_command=("$python_bin" -m harnessedit.serving.pool stop
      --grace-seconds "$shutdown_timeout")
    local pid
    for pid in "${pids[@]}"; do stop_command+=(--pid "$pid"); done
    "${stop_command[@]}" || true
    for pid in "${pids[@]}"; do
      if ! kill -0 "$pid" 2>/dev/null; then wait "$pid" 2>/dev/null || true; fi
    done
  fi
  "$python_bin" -m harnessedit.serving.pool remove --owner-pid "$$" || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

start_service() {
  # Workers must not inherit the launcher's pool lease or its terminal process group.
  exec {pool_lock_fd}>&-
  exec setsid "$@"
}

report_exited_services() {
  local index
  for index in "${!pids[@]}"; do
    if ! kill -0 "${pids[index]}" 2>/dev/null; then
      printf '%s exited; log: %s\n' "${service_labels[index]}" "${service_logs[index]}" >&2
      tail -n 30 -- "${service_logs[index]}" >&2 || true
    fi
  done
}

pool_command=("$python_bin" -m harnessedit.serving.pool publish --owner-pid "$$"
  --host "$bind_host" --vlm-base-port "$vlm_base_port" --judge-base-port "$judge_base_port"
  --vlm-model "$vlm_model_name" --judge-model "$judge_model_name"
  --generator-base-port "$generator_base_port" --port-stride "$port_stride" --generator-id "$generator_id")
for devices in "${vlm_assignments[@]}"; do pool_command+=(--vlm-devices "$devices"); done
for devices in "${judge_assignments[@]}"; do pool_command+=(--judge-devices "$devices"); done
for devices in "${generator_assignments[@]}"; do pool_command+=(--generator-devices "$devices"); done
if [[ -n "$pe_method" ]]; then
  pool_command+=(--pe-method "$pe_method" --pe-model "$pe_model_name" --pe-base-port "$pe_base_port")
  for devices in "${pe_assignments[@]}"; do pool_command+=(--pe-devices "$devices"); done
fi
for role in "${roles[@]}"; do
  if [[ "$role" == "vlm" ]]; then
    assignments=("${vlm_assignments[@]}"); base_port="$vlm_base_port"
    model_path="$vlm_model_path"; model_name="$vlm_model_name"
  elif [[ "$role" == "judge" ]]; then
    assignments=("${judge_assignments[@]}"); base_port="$judge_base_port"
    model_path="$judge_model_path"; model_name="$judge_model_name"
  elif [[ "$role" == "generator" ]]; then
    assignments=("${generator_assignments[@]}"); base_port="$generator_base_port"
    model_path="$generator_model_path"; model_name="${generator_settings[1]}"
  else
    assignments=("${pe_assignments[@]}"); base_port="$pe_base_port"
    model_path="$pe_model_path"; model_name="$pe_model_name"
  fi
  for ((index = 0; index < ${#assignments[@]}; index++)); do
    port=$((base_port + index * port_stride))
    if [[ "$role" == "vlm" ]]; then
      service_command=("$python_bin" -m harnessedit.serving.qwen3_vl --model-path "$model_path"
        --device-map "${QWEN3_VL_DEVICE_MAP:-auto}" --max-memory "${QWEN3_VL_MAX_MEMORY:-}"
        --dtype "${QWEN3_VL_DTYPE:-bfloat16}")
    elif [[ "$role" == "judge" ]]; then
      service_command=("$python_bin" -m harnessedit.serving.qwen3_vl --model-path "$model_path"
        --device-map "${QWEN3_JUDGE_DEVICE_MAP:-auto}" --max-memory "${QWEN3_JUDGE_MAX_MEMORY:-}"
        --dtype "${QWEN3_JUDGE_DTYPE:-bfloat16}")
    elif [[ "$role" == "generator" ]]; then
      service_command=("${generator_python[@]}" -m harnessedit.serving.image_edit --generator "$generator_id"
        --config-dir "$config_dir" --model-path "$model_path"
        --load-mode "${QWEN_IMAGE_EDIT_LOAD_MODE:-auto}" --max-memory "${QWEN_IMAGE_EDIT_MAX_MEMORY:-}"
        --dtype "${QWEN_IMAGE_EDIT_DTYPE:-bfloat16}")
    else
      service_command=("$python_bin" -m harnessedit.serving.prompt_enhancer --method "$pe_method"
        --settings "$external_settings" --model-path "$model_path")
    fi
    service_command+=(--host "$bind_host" --port "$port" --visible-devices "${assignments[index]}")
    [[ -z "$model_name" ]] || service_command+=(--model-name "$model_name")
    start_service "${service_command[@]}" >"$log_dir/${role}_${index}.log" 2>&1 &
    pids+=("$!")
    service_labels+=("$role $index (GPU=${assignments[index]}, port=$port)")
    service_logs+=("$log_dir/${role}_${index}.log")
  done
done
pool_command+=(--wait --startup-timeout "$startup_timeout")
for pid in "${pids[@]}"; do pool_command+=(--pid "$pid"); done
if ! "${pool_command[@]}"; then
  report_exited_services
  exit 1
fi
printf 'All model services are ready.\n'
set +e
wait -n "${pids[@]}"
status=$?
set -e
printf 'A model service exited with status %s; stopping the remaining services.\n' "$status" >&2
report_exited_services
((status != 0)) || status=1
exit "$status"
