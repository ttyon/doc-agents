#!/bin/zsh
# 008: 검토기 계산식 파싱 버그 수정 후 재실행 (사후, 결과에 _fix 표시)
set -e
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$PATH"
uv run python -m doc_agents.qa.run --split dev --mode M3 --extract S5_decider --tag M3_multi_fix > logs/qa_dev_M3_fix.log 2>&1
uv run python -m doc_agents.qa.run --split test --mode M3 --extract S5_decider --tag M3_multi_fix > logs/qa_test_M3_fix.log 2>&1
uv run python -m doc_agents.qa.run --split test --mode M3 --extract S1_27b --tag M3_multi_27bextract_fix > logs/qa_test_M3_27b_fix.log 2>&1
echo DONE > logs/qa_fix.status
