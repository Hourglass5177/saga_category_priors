#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin=""

stage="all"
base_path=""

images_path=""
sparse_path=""
point_cloud_path=""

masks_path=""
labels_path=""
label_features_path=""
mask_scales_path=""

contrastive_feature_point_cloud_path=""
scale_gate_path=""
json_path=""
progress_path=""
render_path=""
stage_trace_path=""
candidate_bank_path=""

scene_scale_m_per_unit="0"
seed=42
min_cluster_size=10
disable_other_classes=0

sam_checkpoint_path="${SCRIPT_DIR}/weights/sam_vit_h_4b8939.pth"
groundingdino_checkpoint_path="${SCRIPT_DIR}/weights/groundingdino_swint_ogc.pth"
groundingdino_config_path="${SCRIPT_DIR}/weights/GroundingDINO_SwinT_OGC.py"

sh_degree=0
feature_dim=32
downsample=1
num_sampled_rays=1000
feature_iterations=""
size_prior="off"
size_prior_seed=0
postprocess_extra=()
rotate="cw"          # grounded_SAM_masks.py --rotate (teacher default: cw)
label_mode="phrase"  # grounded_SAM_masks.py --label_mode (teacher default: phrase)

usage() {
    cat <<EOF
Usage:
  bash run_pipeline.sh --base-path PATH [options]

Stages:
  all          Run masks -> scale -> train -> postprocess (default)
  masks        Run grounded_SAM_masks.py only
  scale        Run get_scale.py only
  train        Run train_contrastive_feature.py only
  postprocess  Run postprocess.py only
  render       Run render_instance.py only
  gui          Run saga_gui.py only

Required:
  --base-path PATH

Core options:
  --python PATH
  --stage STAGE
  --images-path PATH
  --sparse-path PATH
  --point-cloud-path PATH
  --masks-path PATH
  --labels-path PATH
  --label-features-path PATH
  --mask-scales-path PATH
  --contrastive-feature-point-cloud-path PATH
  --scale-gate-path PATH
  --json-path PATH
  --progress-path PATH
  --render-path PATH

Postprocess options:
  --seed INT                    Default: 42
  --min-cluster-size INT        Global HDBSCAN minimum cluster size (default: 10)
  --disable-other-classes       Run the B0 global-only condition
  --size-prior MODE             Category size prior on small classes: off|prior|shuffle|agnostic (default: off)
  --size-prior-seed INT         Pairing seed for --size-prior shuffle (default: 0)
  --postprocess-arg TOKEN       Extra token appended verbatim to postprocess.py (repeatable),
                                e.g. --postprocess-arg --size-prior-gate --postprocess-arg range
  --stage-trace-path PATH       Optional read-only stage trace
  --candidate-bank-path PATH    Optional all-category CandidateBank capture
  --scene-scale-m-per-unit NUM  Required and positive for CandidateBank capture

Model options:
  --sam-checkpoint-path PATH
  --groundingdino-checkpoint-path PATH
  --groundingdino-config-path PATH

Tunables:
  --sh-degree INT               Default: 0
  --feature-dim INT             Default: 32
  --downsample INT              Default: 1
  --num-sampled-rays INT        Default: 1000
  --feature-iterations INT      Feature-training iterations. Default: unset (script default
                                30000); 0 = min(10 * cameras, 10000), the budget the
                                ScanNet B0/B1 baseline features were trained with
  -h, --help                    Show this help message

Examples:
  bash run_pipeline.sh --base-path data/temp/suzongbangongshi
  bash run_pipeline.sh --base-path data/temp/suzongbangongshi --stage postprocess
  bash run_pipeline.sh --base-path data/temp/suzongbangongshi --stage postprocess --disable-other-classes
EOF
}

err() {
    echo "Error: $*" >&2
    exit 1
}

find_python() {
    if command -v python >/dev/null 2>&1; then
        python_bin="$(command -v python)"
    elif command -v python3 >/dev/null 2>&1; then
        python_bin="$(command -v python3)"
    else
        err "Neither 'python' nor 'python3' is available"
    fi
}

require_file() {
    [[ -f "$1" ]] || err "$2 not found: $1"
}

require_dir() {
    [[ -d "$1" ]] || err "$2 not found: $1"
}

ensure_dir() {
    mkdir -p "$1"
}

ensure_parent_dir() {
    mkdir -p "$(dirname "$1")"
}

is_positive_number() {
    "$python_bin" -c \
        'import math, sys; value = float(sys.argv[1]); raise SystemExit(0 if math.isfinite(value) and value > 0 else 1)' \
        "$1"
}

resolve_defaults() {
    [[ -n "$base_path" ]] || err "--base-path is required"

    : "${images_path:=${base_path}/fastRecon/dense/sparse/0/images/}"
    : "${sparse_path:=${base_path}/fastRecon/dense/sparse/0/}"
    if [[ -z "$point_cloud_path" ]]; then
        point_cloud_path="${base_path}/output_models/point_cloud/iteration_30000/point_cloud.ply"
        local scene_point_cloud_path="${base_path}/output_models/point_cloud/iteration_30000/scene_point_cloud.ply"
        if [[ ! -f "$point_cloud_path" && -f "$scene_point_cloud_path" ]]; then
            point_cloud_path="$scene_point_cloud_path"
        fi
    fi

    : "${masks_path:=${base_path}/saga/masks}"
    : "${labels_path:=${base_path}/saga/labels}"
    : "${label_features_path:=${base_path}/saga/labels/label_features.pt}"
    : "${mask_scales_path:=${base_path}/saga/mask_scales}"

    : "${contrastive_feature_point_cloud_path:=${base_path}/saga/contrastive_feature_point_cloud.ply}"
    : "${scale_gate_path:=${base_path}/saga/scale_gate.pt}"

    : "${json_path:=${base_path}/saga/output.json}"
    : "${progress_path:=${base_path}/saga/progress}"
    : "${render_path:=${base_path}/saga/render}"
}

print_config() {
    cat <<EOF
Resolved configuration:
  python_bin: $python_bin
  stage: $stage
  base_path: $base_path
  images_path: $images_path
  sparse_path: $sparse_path
  point_cloud_path: $point_cloud_path
  masks_path: $masks_path
  labels_path: $labels_path
  label_features_path: $label_features_path
  mask_scales_path: $mask_scales_path
  contrastive_feature_point_cloud_path: $contrastive_feature_point_cloud_path
  scale_gate_path: $scale_gate_path
  json_path: $json_path
  progress_path: $progress_path
  render_path: $render_path
  stage_trace_path: $stage_trace_path
  candidate_bank_path: $candidate_bank_path
  scene_scale_m_per_unit: $scene_scale_m_per_unit
  seed: $seed
  min_cluster_size: $min_cluster_size
  disable_other_classes: $disable_other_classes
  sam_checkpoint_path: $sam_checkpoint_path
  groundingdino_checkpoint_path: $groundingdino_checkpoint_path
  groundingdino_config_path: $groundingdino_config_path
  sh_degree: $sh_degree
  feature_dim: $feature_dim
  downsample: $downsample
  num_sampled_rays: $num_sampled_rays
  feature_iterations: ${feature_iterations:-default}
  size_prior: $size_prior (seed $size_prior_seed)
  rotate: $rotate
  label_mode: $label_mode
EOF
}

check_python_scripts() {
    case "$stage" in
        all)
            require_file "${SCRIPT_DIR}/grounded_SAM_masks.py" "Python entry script"
            require_file "${SCRIPT_DIR}/get_scale.py" "Python entry script"
            require_file "${SCRIPT_DIR}/train_contrastive_feature.py" "Python entry script"
            require_file "${SCRIPT_DIR}/postprocess.py" "Python entry script"
            ;;
        masks)
            require_file "${SCRIPT_DIR}/grounded_SAM_masks.py" "Python entry script"
            ;;
        scale)
            require_file "${SCRIPT_DIR}/get_scale.py" "Python entry script"
            ;;
        train)
            require_file "${SCRIPT_DIR}/train_contrastive_feature.py" "Python entry script"
            ;;
        postprocess)
            require_file "${SCRIPT_DIR}/postprocess.py" "Python entry script"
            ;;
        render)
            require_file "${SCRIPT_DIR}/render_instance.py" "Python entry script"
            ;;
        gui)
            require_file "${SCRIPT_DIR}/saga_gui.py" "Python entry script"
            ;;
        *)
            err "Unsupported stage: $stage"
            ;;
    esac
}

preflight_stage() {
    case "$1" in
        masks)
            require_dir "$images_path" "Images directory"
            require_file "$sam_checkpoint_path" "SAM checkpoint"
            require_file "$groundingdino_checkpoint_path" "GroundingDINO checkpoint"
            require_file "$groundingdino_config_path" "GroundingDINO config"
            ensure_dir "$masks_path"
            ensure_dir "$labels_path"
            ensure_parent_dir "$label_features_path"
            ensure_parent_dir "$progress_path"
            ;;
        scale)
            require_dir "$images_path" "Images directory"
            require_dir "$sparse_path" "Sparse directory"
            require_file "$point_cloud_path" "Point cloud"
            require_dir "$masks_path" "Masks directory"
            ensure_dir "$mask_scales_path"
            ensure_parent_dir "$progress_path"
            ;;
        train)
            require_dir "$images_path" "Images directory"
            require_dir "$sparse_path" "Sparse directory"
            require_file "$point_cloud_path" "Point cloud"
            require_dir "$masks_path" "Masks directory"
            require_dir "$mask_scales_path" "Mask scales directory"
            require_dir "$labels_path" "Labels directory"
            require_file "$label_features_path" "Label features file"
            ensure_parent_dir "$contrastive_feature_point_cloud_path"
            ensure_parent_dir "$scale_gate_path"
            ensure_parent_dir "$progress_path"
            ;;
        postprocess)
            require_dir "$images_path" "Images directory"
            require_dir "$sparse_path" "Sparse directory"
            require_file "$point_cloud_path" "Point cloud"
            require_dir "$masks_path" "Masks directory"
            require_dir "$labels_path" "Labels directory"
            require_dir "$mask_scales_path" "Mask scales directory"
            require_file "$contrastive_feature_point_cloud_path" "Contrastive feature point cloud"
            require_file "$scale_gate_path" "Scale gate weights"
            if [[ "$disable_other_classes" -eq 0 || -n "$candidate_bank_path" ]]; then
                require_file "$label_features_path" "Label features file"
            fi
            if [[ -n "$candidate_bank_path" ]]; then
                is_positive_number "$scene_scale_m_per_unit" \
                    || err "--candidate-bank-path requires positive --scene-scale-m-per-unit"
                ensure_parent_dir "$candidate_bank_path"
            fi
            if [[ -n "$stage_trace_path" ]]; then
                ensure_parent_dir "$stage_trace_path"
            fi
            ensure_parent_dir "$json_path"
            ensure_parent_dir "$progress_path"
            ;;
        render)
            require_dir "$images_path" "Images directory"
            require_dir "$sparse_path" "Sparse directory"
            require_file "$point_cloud_path" "Point cloud"
            require_file "$json_path" "JSON output"
            ensure_dir "$render_path"
            ;;
        gui)
            require_file "$scale_gate_path" "Scale gate weights"
            require_file "$contrastive_feature_point_cloud_path" "Contrastive feature point cloud"
            require_file "$point_cloud_path" "Point cloud"
            require_file "$json_path" "JSON output"
            ;;
        *)
            err "Unsupported stage: $1"
            ;;
    esac
}

run_masks() {
    echo "Running stage: masks"
    "$python_bin" "${SCRIPT_DIR}/grounded_SAM_masks.py" \
        --progress_path "$progress_path" \
        --images_path "$images_path" \
        --masks_path "$masks_path" \
        --labels_path "$labels_path" \
        --label_features_path "$label_features_path" \
        --sam_checkpoint_path "$sam_checkpoint_path" \
        --groundingdino_checkpoint_path "$groundingdino_checkpoint_path" \
        --groundingdino_config_path "$groundingdino_config_path" \
        --downsample "$downsample" \
        --rotate "$rotate" \
        --label_mode "$label_mode"
}

run_scale() {
    echo "Running stage: scale"
    "$python_bin" "${SCRIPT_DIR}/get_scale.py" \
        --progress_path "$progress_path" \
        --sh_degree "$sh_degree" \
        --masks_path "$masks_path" \
        --point_cloud_path "$point_cloud_path" \
        --sparse_path "$sparse_path" \
        --images_path "$images_path" \
        --mask_scales_path "$mask_scales_path"
}

run_train() {
    echo "Running stage: train"
    "$python_bin" "${SCRIPT_DIR}/train_contrastive_feature.py" \
        --progress_path "$progress_path" \
        --sh_degree "$sh_degree" \
        --feature_dim "$feature_dim" \
        --images_path "$images_path" \
        --sparse_path "$sparse_path" \
        --masks_path "$masks_path" \
        --mask_scales_path "$mask_scales_path" \
        --point_cloud_path "$point_cloud_path" \
        --labels_path "$labels_path" \
        --label_features_path "$label_features_path" \
        --contrastive_feature_point_cloud_path "$contrastive_feature_point_cloud_path" \
        --scale_gate_path "$scale_gate_path" \
        --num_sampled_rays "$num_sampled_rays"         ${feature_iterations:+--iterations "$feature_iterations"}
}

run_postprocess() {
    echo "Running stage: postprocess"
    local postprocess_args=(
        --seed "$seed"
        --min-cluster-size "$min_cluster_size"
        --scene-scale-m-per-unit "$scene_scale_m_per_unit"
    )
    if [[ "$disable_other_classes" -eq 1 ]]; then
        postprocess_args+=(--disable-other-classes)
    fi
    if [[ "$size_prior" != "off" ]]; then
        postprocess_args+=(--size-prior "$size_prior" --size-prior-seed "$size_prior_seed")
    fi
    if [[ ${#postprocess_extra[@]} -gt 0 ]]; then
        postprocess_args+=("${postprocess_extra[@]}")
    fi
    if [[ -n "$stage_trace_path" ]]; then
        postprocess_args+=(--stage-trace-path "$stage_trace_path")
    fi
    if [[ -n "$candidate_bank_path" ]]; then
        postprocess_args+=(--candidate-bank-path "$candidate_bank_path")
    fi

    "$python_bin" "${SCRIPT_DIR}/postprocess.py" \
        --progress_path "$progress_path" \
        --sh_degree "$sh_degree" \
        --feature_dim "$feature_dim" \
        --images_path "$images_path" \
        --sparse_path "$sparse_path" \
        --masks_path "$masks_path" \
        --labels_path "$labels_path" \
        --label_features_path "$label_features_path" \
        --mask_scales_path "$mask_scales_path" \
        --point_cloud_path "$point_cloud_path" \
        --contrastive_feature_point_cloud_path "$contrastive_feature_point_cloud_path" \
        --scale_gate_path "$scale_gate_path" \
        --json_path "$json_path" \
        "${postprocess_args[@]}"
}

run_render() {
    echo "Running stage: render"
    "$python_bin" "${SCRIPT_DIR}/render_instance.py" \
        --sh_degree "$sh_degree" \
        --feature_dim "$feature_dim" \
        --images_path "$images_path" \
        --sparse_path "$sparse_path" \
        --masks_path "$masks_path" \
        --labels_path "$labels_path" \
        --mask_scales_path "$mask_scales_path" \
        --point_cloud_path "$point_cloud_path" \
        --contrastive_feature_point_cloud_path "$contrastive_feature_point_cloud_path" \
        --scale_gate_path "$scale_gate_path" \
        --json_path "$json_path" \
        --render_path "$render_path"
}

run_gui() {
    echo "Running stage: gui"
    "$python_bin" "${SCRIPT_DIR}/saga_gui.py" \
        --sh_degree "$sh_degree" \
        --scale_gate_path "$scale_gate_path" \
        --feature_pcd_path "$contrastive_feature_point_cloud_path" \
        --scene_pcd_path "$point_cloud_path" \
        --json_path "$json_path"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --base-path)
            base_path="$2"
            shift 2
            ;;
        --python)
            python_bin="$2"
            shift 2
            ;;
        --stage)
            stage="$2"
            shift 2
            ;;
        --images-path)
            images_path="$2"
            shift 2
            ;;
        --sparse-path)
            sparse_path="$2"
            shift 2
            ;;
        --point-cloud-path)
            point_cloud_path="$2"
            shift 2
            ;;
        --masks-path)
            masks_path="$2"
            shift 2
            ;;
        --labels-path)
            labels_path="$2"
            shift 2
            ;;
        --label-features-path)
            label_features_path="$2"
            shift 2
            ;;
        --mask-scales-path)
            mask_scales_path="$2"
            shift 2
            ;;
        --contrastive-feature-point-cloud-path)
            contrastive_feature_point_cloud_path="$2"
            shift 2
            ;;
        --scale-gate-path)
            scale_gate_path="$2"
            shift 2
            ;;
        --json-path)
            json_path="$2"
            shift 2
            ;;
        --progress-path)
            progress_path="$2"
            shift 2
            ;;
        --render-path)
            render_path="$2"
            shift 2
            ;;
        --stage-trace-path)
            stage_trace_path="$2"
            shift 2
            ;;
        --candidate-bank-path)
            candidate_bank_path="$2"
            shift 2
            ;;
        --scene-scale-m-per-unit)
            scene_scale_m_per_unit="$2"
            shift 2
            ;;
        --seed)
            seed="$2"
            shift 2
            ;;
        --min-cluster-size)
            min_cluster_size="$2"
            shift 2
            ;;
        --disable-other-classes)
            disable_other_classes=1
            shift
            ;;
        --size-prior)
            size_prior="$2"
            shift 2
            ;;
        --size-prior-seed)
            size_prior_seed="$2"
            shift 2
            ;;
        --postprocess-arg)
            postprocess_extra+=("$2")
            shift 2
            ;;
        --sam-checkpoint-path)
            sam_checkpoint_path="$2"
            shift 2
            ;;
        --groundingdino-checkpoint-path)
            groundingdino_checkpoint_path="$2"
            shift 2
            ;;
        --groundingdino-config-path)
            groundingdino_config_path="$2"
            shift 2
            ;;
        --sh-degree)
            sh_degree="$2"
            shift 2
            ;;
        --feature-dim)
            feature_dim="$2"
            shift 2
            ;;
        --downsample)
            downsample="$2"
            shift 2
            ;;
        --num-sampled-rays)
            num_sampled_rays="$2"
            shift 2
            ;;
        --feature-iterations)
            feature_iterations="$2"
            shift 2
            ;;
        --rotate)
            rotate="$2"
            shift 2
            ;;
        --label-mode)
            label_mode="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            err "Unknown argument: $1"
            ;;
    esac
done

resolve_defaults

[[ "$seed" =~ ^[0-9]+$ ]] || err "--seed must be nonnegative"
[[ "$min_cluster_size" =~ ^[1-9][0-9]*$ ]] || err "--min-cluster-size must be positive"
[[ "$feature_dim" == "32" ]] || err "the active feature contract requires --feature-dim 32"

if [[ -z "$python_bin" ]]; then
    find_python
else
    require_file "$python_bin" "Python executable"
fi

check_python_scripts
print_config

case "$stage" in
    all)
        preflight_stage masks
        run_masks
        preflight_stage scale
        run_scale
        preflight_stage train
        run_train
        preflight_stage postprocess
        run_postprocess
        ;;
    masks)
        preflight_stage masks
        run_masks
        ;;
    scale)
        preflight_stage scale
        run_scale
        ;;
    train)
        preflight_stage train
        run_train
        ;;
    postprocess)
        preflight_stage postprocess
        run_postprocess
        ;;
    render)
        preflight_stage render
        run_render
        ;;
    gui)
        preflight_stage gui
        run_gui
        ;;
    *)
        err "Unsupported stage: $stage"
        ;;
esac
