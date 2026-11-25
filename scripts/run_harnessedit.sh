#!/usr/bin/env bash
set -euo pipefail

INVOCATION_DIR="$PWD"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

usage() {
  printf '%s\n' \
    "Usage: bash scripts/run_harnessedit.sh --image PATH [--image PATH ...] --instruction TEXT [options]" \
    "" \
    "Required:" \
    "  --image PATH             Ordered input image; repeat for multi-image editing" \
    "  --instruction TEXT       Natural-language edit instruction" \
    "" \
    "Main option:" \
    "  --workflow NAME          Fix one of DirectPE..HybridPE; omit for automatic routing" \
    "  --service-group INDEX    Use service group INDEX from scripts/serve.sh" \
    "" \
    "Service endpoint options:" \
    "  --service-host HOST      Default: 127.0.0.1" \
    "  --vlm-base-port PORT     Group 0 VLM port; default: 8011" \
    "  --generator-base-port P  Group 0 Generator port; default: 8008" \
    "  --port-stride INTEGER    Per-group port stride; default: 10" \
    "  --vlm-base-url URL       Explicit VLM API base URL; overrides group mapping" \
    "  --generator-base-url URL Explicit Generator API base URL" \
    "" \
    "Artifact/reproducibility options:" \
    "  --task-id ID             Unique output-directory label (default: generated)" \
    "  --output-dir DIR         Default: outputs/runtime" \
    "  --config-dir DIR         Default: configs" \
    "  --seed INTEGER           Default: configured seed" \
    "  --help" \
    "" \
    "Environment:" \
    "  PYTHON_BIN               Python executable (default: python)" \
    "  EDITROUTER_VLM_BASE_URL, EDITROUTER_GENERATOR_BASE_URL" \
    "  SERPER_API_KEY           Optional override for search.api_key (EvidencePE)"
}

images=()
instruction=""
workflow=""
task_id=""
output_dir="$REPO_ROOT/outputs/runtime"
config_dir="$REPO_ROOT/configs"
output_dir_set="false"
config_dir_set="false"
seed=""
service_group="${EDITROUTER_SERVICE_GROUP:-}"
service_host="${EDITROUTER_SERVICE_HOST:-}"
vlm_base_port="${EDITROUTER_VLM_BASE_PORT:-}"
generator_base_port="${EDITROUTER_GENERATOR_BASE_PORT:-}"
port_stride="${EDITROUTER_SERVICE_PORT_STRIDE:-}"
vlm_base_url="${EDITROUTER_VLM_BASE_URL:-}"
generator_base_url="${EDITROUTER_GENERATOR_BASE_URL:-}"
service_group_arg_set=0
vlm_base_url_arg_set=0
generator_base_url_arg_set=0

while (($#)); do
  case "$1" in
    --image)
      (($# >= 2)) || { usage >&2; exit 2; }
      images+=("$2")
      shift 2
      ;;
    --instruction)
      (($# >= 2)) || { usage >&2; exit 2; }
      instruction="$2"
      shift 2
      ;;
    --workflow)
      (($# >= 2)) || { usage >&2; exit 2; }
      workflow="$2"
      shift 2
      ;;
    --service-group)
      (($# >= 2)) || { usage >&2; exit 2; }
      service_group="$2"
      service_group_arg_set=1
      shift 2
      ;;
    --service-host)
      (($# >= 2)) || { usage >&2; exit 2; }
      service_host="$2"
      shift 2
      ;;
    --vlm-base-port)
      (($# >= 2)) || { usage >&2; exit 2; }
      vlm_base_port="$2"
      shift 2
      ;;
    --generator-base-port)
      (($# >= 2)) || { usage >&2; exit 2; }
      generator_base_port="$2"
      shift 2
      ;;
    --port-stride)
      (($# >= 2)) || { usage >&2; exit 2; }
      port_stride="$2"
      shift 2
      ;;
    --vlm-base-url)
      (($# >= 2)) || { usage >&2; exit 2; }
      vlm_base_url="$2"
      vlm_base_url_arg_set=1
      shift 2
      ;;
    --generator-base-url)
      (($# >= 2)) || { usage >&2; exit 2; }
      generator_base_url="$2"
      generator_base_url_arg_set=1
      shift 2
      ;;
    --task-id)
      (($# >= 2)) || { usage >&2; exit 2; }
      task_id="$2"
      shift 2
      ;;
    --output-dir)
      (($# >= 2)) || { usage >&2; exit 2; }
      output_dir="$2"
      output_dir_set="true"
      shift 2
      ;;
    --config-dir)
      (($# >= 2)) || { usage >&2; exit 2; }
      config_dir="$2"
      config_dir_set="true"
      shift 2
      ;;
    --seed)
      (($# >= 2)) || { usage >&2; exit 2; }
      seed="$2"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      printf 'Unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

((${#images[@]} > 0)) || { printf 'Missing required --image\n' >&2; usage >&2; exit 2; }
[[ -n "$instruction" ]] || { printf 'Missing required --instruction\n' >&2; usage >&2; exit 2; }

resolved_images=()
for image_path in "${images[@]}"; do
  if [[ "$image_path" != /* ]]; then
    image_path="$INVOCATION_DIR/$image_path"
  fi
  [[ -f "$image_path" ]] || { printf 'Input image not found: %s\n' "$image_path" >&2; exit 2; }
  resolved_images+=("$image_path")
done
if [[ "$output_dir_set" == "true" && "$output_dir" != /* ]]; then
  output_dir="$INVOCATION_DIR/$output_dir"
fi
if [[ "$config_dir_set" == "true" && "$config_dir" != /* ]]; then
  config_dir="$INVOCATION_DIR/$config_dir"
fi

[[ -d "$config_dir" ]] || { printf 'Config directory not found: %s\n' "$config_dir" >&2; exit 2; }
if [[ -n "$seed" && ! "$seed" =~ ^-?[0-9]+$ ]]; then
  printf 'Seed must be an integer: %s\n' "$seed" >&2
  exit 2
fi
if [[ -n "$service_group" && ! "$service_group" =~ ^[0-9]+$ ]]; then
  printf 'Service group must be a non-negative integer: %s\n' "$service_group" >&2
  exit 2
fi
for port_value in "$vlm_base_port" "$generator_base_port"; do
  [[ -z "$port_value" ]] && continue
  if [[ ! "$port_value" =~ ^[0-9]+$ ]] || ((port_value < 1 || port_value > 65535)); then
    printf 'Service base ports must be integers in [1, 65535]: %s\n' "$port_value" >&2
    exit 2
  fi
done
if [[ -n "$port_stride" && ! "$port_stride" =~ ^[1-9][0-9]*$ ]]; then
  printf 'Port stride must be a positive integer: %s\n' "$port_stride" >&2
  exit 2
fi

if [[ -n "$service_group" ]]; then
  if ((service_group_arg_set == 1 && vlm_base_url_arg_set == 0)); then
    vlm_base_url=""
    unset EDITROUTER_VLM_BASE_URL
  fi
  if ((service_group_arg_set == 1 && generator_base_url_arg_set == 0)); then
    generator_base_url=""
    unset EDITROUTER_GENERATOR_BASE_URL
  fi
  export EDITROUTER_SERVICE_GROUP="$service_group"
fi
[[ -z "$service_host" ]] || export EDITROUTER_SERVICE_HOST="$service_host"
[[ -z "$vlm_base_port" ]] || export EDITROUTER_VLM_BASE_PORT="$vlm_base_port"
[[ -z "$generator_base_port" ]] || export EDITROUTER_GENERATOR_BASE_PORT="$generator_base_port"
[[ -z "$port_stride" ]] || export EDITROUTER_SERVICE_PORT_STRIDE="$port_stride"
if [[ -n "$vlm_base_url" ]]; then
  export EDITROUTER_VLM_BASE_URL="$vlm_base_url"
fi
if [[ -n "$generator_base_url" ]]; then
  export EDITROUTER_GENERATOR_BASE_URL="$generator_base_url"
fi

python_bin="${PYTHON_BIN:-python}"
command -v "$python_bin" >/dev/null 2>&1 || { printf 'Python executable not found: %s\n' "$python_bin" >&2; exit 2; }
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "$task_id" ]]; then
  task_id="edit-$(date +%Y%m%d-%H%M%S)-$$"
fi

command=(
  "$python_bin" -m harnessedit edit
  --instruction "$instruction"
  --task-id "$task_id"
  --output-dir "$output_dir"
  --config-dir "$config_dir"
)
for image_path in "${resolved_images[@]}"; do
  command+=(--image "$image_path")
done
if [[ -n "$workflow" ]]; then
  command+=(--workflow "$workflow")
fi
if [[ -n "$seed" ]]; then
  command+=(--seed "$seed")
fi

printf 'Task ID: %s\nWorkflow: %s\nRun directory: %s/%s\n' "$task_id" "${workflow:-auto}" "$output_dir" "$task_id"
[[ -z "$service_group" ]] || printf 'Service group: %s (endpoints resolved from pool/environment)\n' "$service_group"
if [[ -n "$vlm_base_url" || -n "$generator_base_url" ]]; then
  printf 'VLM endpoint: %s\nGenerator endpoint: %s\n' \
    "${vlm_base_url:-configured in YAML}" "${generator_base_url:-configured in YAML}"
fi

if "${command[@]}"; then
  :
else
  status=$?
  printf 'EditRouter failed (exit %s). If a local endpoint is unavailable, start both services with scripts/serve.sh.\n' "$status" >&2
  exit "$status"
fi

run_dir="$output_dir/$task_id"
[[ -f "$run_dir/result.json" ]] || { printf 'Missing result artifact: %s/result.json\n' "$run_dir" >&2; exit 3; }
[[ -f "$run_dir/trace.jsonl" ]] || { printf 'Missing trace artifact: %s/trace.jsonl\n' "$run_dir" >&2; exit 3; }
[[ -f "$run_dir/final_image.png" ]] || { printf 'Missing final image artifact: %s/final_image.png\n' "$run_dir" >&2; exit 3; }

printf 'EditRouter completed successfully.\nResult: %s/result.json\nTrace: %s/trace.jsonl\nFinal image: %s/final_image.png\n' \
  "$run_dir" "$run_dir" "$run_dir"
