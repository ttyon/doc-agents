#!/bin/zsh
# pplx-decider 서버: 127.0.0.1:8092, API 키 필수 (llm-serving과 같은 키)
#   tmux new -d -s decider ./services/decider/serve.sh
cd "$(dirname "$0")"
export PATH=/opt/homebrew/bin:$PATH
export DECIDER_API_KEY="$(cat ~/.config/llm-serving/api_key)"
exec uv run python server.py --model ../../models/pplx-decider-v1.1-27b-4bit --host 127.0.0.1 --port ${PORT:-8092}
