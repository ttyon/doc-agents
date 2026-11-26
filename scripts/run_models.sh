#!/bin/zsh
# 세트 하나에 대해 C·zs·27B 출력을 순서대로(동시 실행 없이, workers 1) 만든다 — 003 지연 측정 방식.
#   ./scripts/run_models.sh devx [real real2 real3]
# 필요한 서버: 27B(8080, llm-serving — health 응답이 status:healthy 형식). C(8081)·zs(8082)는 없으면 이 스크립트가 띄운다.
set -e
cd "$(dirname "$0")/.."
export PATH="/opt/homebrew/bin:$PATH"
KTV=$HOME/ttyon/study/ko-table-vlm
KEY="$(cat ~/.config/llm-serving/api_key)"
ready() { for i in {1..150}; do curl -s -m 2 -H "Authorization: Bearer $KEY" http://127.0.0.1:$1/health | grep -qE '"model_ready":true|"status":"healthy"' && return 0; sleep 2; done; echo "서버 $1 준비 안 됨"; return 1; }
tmux has -t wf-C 2>/dev/null || tmux new -d -s wf-C "cd $KTV && PORT=8081 ADAPTER=adapters/C_s1_it3000 ./scripts/serve_model.sh"
tmux has -t wf-zs 2>/dev/null || tmux new -d -s wf-zs "cd $KTV && PORT=8082 ./scripts/serve_model.sh"
manifest() { uv run python -c "from doc_agents.extract.sets import SETS; print(SETS['$1']['manifest'])"; }
for S in "$@"; do
  M=$(manifest $S)
  for spec in "C:8081:models/Qwen3.5-2B-bf16" "zs:8082:models/Qwen3.5-2B-bf16" "27b:8080:models/Qwen3.8-27B-4bit"; do
    name=${spec%%:*}; rest=${spec#*:}; port=${rest%%:*}; model=${rest#*:}
    ready $port
    (cd $KTV && uv run python -m ko_table_vlm.predict --data $M --run $OLDPWD/runs/models/${S}__${name} \
        --base-url http://127.0.0.1:$port/v1 --model $model --workers 1 > /dev/null)
    echo "$S $name: $(wc -l < runs/models/${S}__${name}/predictions.jsonl)표"
  done
done
echo DONE models "$@"
