#!/bin/zsh
# B4: 질의응답 구성들을 차례로 실행 (동시 실행 없음). 사용: ./scripts/run_qa.sh dev  |  ./scripts/run_qa.sh test
set -e
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$PATH"
S=$1
uv run python -m doc_agents.qa.run --split $S --mode M1 --extract S5_decider --tag M1_single > logs/qa_${S}_M1.log 2>&1
uv run python -m doc_agents.qa.run --split $S --mode M2 --extract S5_decider --tag M2_multi_noreview > logs/qa_${S}_M2.log 2>&1
uv run python -m doc_agents.qa.run --split $S --mode M3 --extract S5_decider --tag M3_multi > logs/qa_${S}_M3.log 2>&1
if [[ $S == test ]]; then
  uv run python -m doc_agents.qa.run --split $S --mode M3 --extract S1_27b --tag M3_multi_27bextract > logs/qa_${S}_M3_27b.log 2>&1
fi
echo DONE > logs/qa_${S}.status
