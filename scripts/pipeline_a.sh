#!/bin/zsh
# A 실행 순서 (동시 실행 없이 — 지연 측정 오염 방지): devx 모델 → devx 기록 → 테스트 모델 → 테스트 기록
#   (decider 서버 tmux `decider` 필요)
set -e
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$PATH"
./scripts/run_models.sh devx > logs/run_models_devx.log 2>&1
uv run python -m doc_agents.extract.collect --set devx > logs/collect_devx.log 2>&1
echo "devx 기록 끝" > logs/pipeline_a.status
./scripts/run_models.sh real real2 real3 > logs/run_models_test.log 2>&1
for s in real real2 real3; do uv run python -m doc_agents.extract.collect --set $s > logs/collect_$s.log 2>&1; done
echo "DONE" > logs/pipeline_a.status
