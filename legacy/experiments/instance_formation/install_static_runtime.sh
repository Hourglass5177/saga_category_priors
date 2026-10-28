#!/usr/bin/env bash
# GenIA's pinned static-scene dependencies plus PanSt3R and the selected gsplat.
# Use a dedicated project environment and a CUDA 12.8 toolkit.
set -euo pipefail
upstreams="$(realpath "${1:?upstream checkout directory}")"
runtime="$(realpath -m "${2:?new project conda environment path}")"
cuda_root="$(realpath -m "${3:-/home/hust/3dgs-research/runtime/cuda-12.8}")"
cache_root="${4:-${INSTANCE_FORMATION_CACHE_ROOT:-/mnt/data/3dgs-research/cache/instance-formation}}"
default_cc=/usr/bin/gcc-13
default_cxx=/usr/bin/g++-13
if [[ -x "$cuda_root/bin/x86_64-conda-linux-gnu-cc" ]]; then
    default_cc="$cuda_root/bin/x86_64-conda-linux-gnu-cc"
    default_cxx="$cuda_root/bin/x86_64-conda-linux-gnu-c++"
fi
build_cc="${CC:-$default_cc}"
build_cxx="${CXX:-$default_cxx}"
conda_exe="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$conda_exe" && -x "$HOME/miniforge3/bin/conda" ]]; then
    conda_exe="$HOME/miniforge3/bin/conda"
fi
if [[ ! -x "$conda_exe" ]]; then
    printf 'Set CONDA_EXE to an existing conda executable.\n' >&2
    exit 1
fi
test -x "$cuda_root/bin/nvcc"
test -f "$upstreams/GenIA/requirements.txt"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$cache_root/conda-pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$cache_root/pip}"
export TMPDIR="${TMPDIR:-$cache_root/tmp}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$cache_root/torch-extensions}"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$TORCH_EXTENSIONS_DIR"
eval "$("$conda_exe" shell.bash hook)"
if [[ ! -x "$runtime/bin/python" ]]; then
    conda create -y --prefix "$runtime" --override-channels -c conda-forge python=3.11 pip ninja cmake
fi
conda activate "$runtime"
# Set build paths after activation, which may replace compiler variables.
export CUDA_HOME="$cuda_root"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
if [[ -d "$CUDA_HOME/targets/x86_64-linux/include" ]]; then
    export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
fi
export CC="$build_cc"
export CXX="$build_cxx"
command -v "$CC" >/dev/null
command -v "$CXX" >/dev/null
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-1}"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-$MAX_JOBS}"
python -m pip install 'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128' --extra-index-url https://download.pytorch.org/whl/cu128
# Git transport times out on L40; official archives retain the same revisions.
requirements="$cache_root/genia-requirements-codeload.txt"
sed 's#git+https://github.com/francescofugazzi/3dgsconverter.git@99bec766bb074d49da89614d077fba58fdd843ae#https://codeload.github.com/francescofugazzi/3dgsconverter/tar.gz/99bec766bb074d49da89614d077fba58fdd843ae#' \
    "$upstreams/GenIA/requirements.txt" > "$requirements"
python -m pip install -r "$requirements" 'torch==2.7.1+cu128' 'torchvision==0.22.1+cu128' --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install roma sentencepiece scikit-learn numpy-quaternion h5py tensorboard cython pyaml pykdtree kornia pytest nvtx
python -m pip install --no-deps -e "$upstreams/must3r" -e "$upstreams/panst3r" -e "$upstreams/GenIA"
python -m pip install --no-build-isolation diso==0.1.4
python -m pip install --no-build-isolation 'https://codeload.github.com/facebookresearch/pytorch3d/tar.gz/refs/tags/v0.7.9'
# Keep native build objects when compilation is interrupted or a source needs repair.
mkdir -p "$cache_root/build/gsplat"
(
    cd "$upstreams/gsplat"
    python setup.py build_ext --inplace --build-temp "$cache_root/build/gsplat"
)
# The CUDA extensions were built above; this step only registers the editable package.
BUILD_NO_CUDA=1 python -m pip install --no-build-isolation --no-deps -e "$upstreams/gsplat"
python -m pip install --no-build-isolation 'https://codeload.github.com/NVlabs/nvdiffrast/tar.gz/refs/tags/v0.4.0'
python -m pip install --no-build-isolation --no-deps 'https://codeload.github.com/rahul-goel/fused-ssim/tar.gz/a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38'
python -m pip install --no-deps xformers==0.0.31 spconv-cu126==2.3.8 cumm-cu126==0.7.11
python -m pip install --no-deps 'https://codeload.github.com/microsoft/MoGe/tar.gz/07444410f1e33f402353b99d6ccd26bd31e469e8'
python -m pip install --no-deps 'https://codeload.github.com/EasternJournalist/utils3d/tar.gz/3fab839f0be9931dac7c8488eb0e1600c236e183'
python -m pip install --no-build-isolation "$upstreams/must3r/dust3r/croco/models/curope"
