#!/bin/zsh
# 009/B5: Claude 두뇌 실험 (실행마다 예산 상한, 넘으면 그 실행만 멈춤). 총 상한 $33.
set -e
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$PATH"
R() { uv run python -m doc_agents.qa.run --llm claude --claude-model claude-opus-5-5 --effort medium "$@"; }
R --split dev  --mode M2 --extract S5_decider --tag M2_claude_opus55 --budget-usd 8  > logs/qa_claude_dev_M2.log 2>&1
R --split test --mode M2 --extract S5_decider --tag M2_claude_opus55 --budget-usd 10 > logs/qa_claude_test_M2.log 2>&1
R --split test --mode M1 --extract S5_decider --tag M1_claude_opus55 --budget-usd 15 > logs/qa_claude_test_M1.log 2>&1
echo DONE > logs/qa_claude.status
