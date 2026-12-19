#!/usr/bin/env bash
# Source in every tmux shell. Existing tmux servers do not inherit all new exports.
export KVLAB_ROOT="${KVLAB_ROOT:-/data/kvlab}"
export MODEL_DIR="${MODEL_DIR:-$KVLAB_ROOT/models/Qwen2.5-7B-Instruct}"
export PATH="$KVLAB_ROOT/.venv/bin:$KVLAB_ROOT/tools/bin:$PATH"
export CUDA_HOME="$KVLAB_ROOT/.venv/lib/python3.12/site-packages/nvidia/cu13"
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:$PATH"
# The wheel ships libcudart.so.13 while a JIT link with -lcudart needs libcudart.so.
if test -f "$CUDA_HOME/lib/libcudart.so.13"; then
    link_dir="$KVLAB_ROOT/tools/cuda-link"
    mkdir -p "$link_dir"
    if ! test -e "$link_dir/libcudart.so"; then
        ln -s "$CUDA_HOME/lib/libcudart.so.13" "$link_dir/libcudart.so"
    fi
    export LIBRARY_PATH="$link_dir:$CUDA_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    unset link_dir
fi
export UV_CACHE_DIR="$KVLAB_ROOT/cache/uv" UV_PYTHON_INSTALL_DIR="$KVLAB_ROOT/tools/python"
export HF_HOME="$KVLAB_ROOT/cache/huggingface" XDG_CACHE_HOME="$KVLAB_ROOT/cache"
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
umask 027
