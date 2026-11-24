#!/bin/zsh
# pplx-decider (MLX 4bit) 다운로드. 재실행하면 이어받기.
cd "$(dirname "$0")/.."
export HF_HUB_DISABLE_XET=1
ID=${1:-mlx-community/pplx-decider-v1.1-27b-4bit}
uvx --from 'huggingface_hub[cli]' hf download "$ID" --local-dir "models/${ID##*/}" && echo "DONE: $ID"
