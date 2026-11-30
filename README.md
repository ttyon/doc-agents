# doc-agents

한국어 공문서 PDF의 표를 다루는 두 층짜리 시스템. 판별 모델 **pplx-decider**가 검증·판단을 맡는다.

| 층 | 무엇 | 에이전트인가 |
|---|---|---|
| **A. 표 추출 워크플로** | 표마다 작은 모델(2B)을 먼저 쓰고, 규칙 + pplx-decider로 검증해 의심스러울 때만 27B로 다시 읽는다 | 아니다 — 흐름은 코드가 정하고 모델은 판단만 한다 |
| **B. 문서 질의응답 멀티 에이전트** | 질문을 받아 지휘 에이전트가 탐색·계산 에이전트에게 일을 나누고, A를 도구로 써서 표를 읽고, 검토기로 근거를 확인한 뒤 답 + 근거 셀을 낸다 | 그렇다 — 질문마다 무엇을 할지 모델이 정한다 |

표 인식 모델(2B LoRA, 27B)과 평가 세트는 [`ko-table-vlm`](../ko-table-vlm)의 것을 그대로 쓴다.

## 결과 요약

### A. 표 추출 워크플로 — 테스트 78표 ([005](docs/005_final-eval-extraction.md))
| 구성 | TEDS | 평균 지연 (재생) |
|---|---|---|
| 27B 단독 | 0.980 | 32.3s |
| 학습한 2B(C) 단독 | 0.967 | 10.0s |
| **C + 규칙 검사 → 실패 시 27B (S4)** | **0.983** | 18.1s (56%) |
| C + 규칙 + decider → 27B (S5, 주 가설) | 0.983 | 19.6s (61%) |
| 2B 둘 + decider 선택 (S6) | 0.980 | 29.3s (91%) |

- 캐스케이드가 27B 단독보다 **정확도는 약간 높다** — C와 27B가 강한 표가 서로 달라서.
- 사전 등록한 속도 목표(27B의 50% 이하)는 **실패**. 실제 서버 실행에서는 64GB에 모델 넷을 올려 스왑이 차서 평균 속도 이득이 거의 없었다(16.2 vs 16.5s).
- **pplx-decider는 규칙 검사에 거의 더하지 못했다** (78표 중 1표). 망가진 출력은 잘 잡지만(AUROC 0.96) 그런 출력은 규칙도 잡는다.
- devx(다른 기관 dev)에서는 27B가 출력 잘림으로 C보다 약했다(0.839 vs 0.936) — 세트마다 "가장 강한 모델"이 다르다 ([004](docs/004_dev-thresholds.md)).

### B. 문서 질의응답 멀티 에이전트 — 테스트 32문항 ([008](docs/008_exp-qa-multi-agent.md))
| 구성 | 정답률 | 평균 지연 | 모델 호출 | 지휘 입력 토큰 |
|---|---|---|---|---|
| 단일 에이전트 (16회) | 0.719 | 112s | 10.2 | 68.7k |
| 단일 에이전트 (32회, 사후) | 0.719 | 200s | 14.7 | 148.0k |
| **멀티 에이전트 (지휘 + 탐색 + 계산)** | **0.875** | 146s | 21.7 | **9.0k** |
| 멀티 + 검토기 (버그 수정 후) | 0.812 | 187s | 26.4 | 14.1k |

- **멀티 에이전트가 단일보다 확실히 낫고, 단일에 예산을 두 배 줘도 따라오지 못한다.** 이득의 정체는 "역할이 많아서"가 아니라 **맥락 분리** — 시행착오가 많은 검색을 탐색 에이전트 안에 가두고 지휘는 요약만 본다.
- 실패의 대부분은 틀린 답이 아니라 "표를 못 찾음"이라, 검토기는 비용만 늘렸다. 검토기는 처음 내 구현 버그로 맞는 답을 21번 되돌렸고, 고친 뒤 재실행했다(사후로 표시).

### B 추가: 두뇌를 Claude API로 바꾸면 ([009](docs/009_claude-api-backend.md))
| 두뇌 | 단일 에이전트 | 멀티 에이전트 |
|---|---|---|
| 로컬 27B | 0.719 | 0.875 |
| Claude Opus 5.5 | **0.969** ($0.045/문항, 31s) | 0.969 ($0.110/문항, 58s) |
- 강한 모델에서는 멀티 에이전트의 이득이 사라지고 비용·시간만 늘었다. 멀티 에이전트(맥락 분리)는 **약한 모델이 긴 맥락에서 헤맬 때** 효과가 있는 장치였다.
- 모델 교체 효과(+0.25)가 구조 변경 효과(+0.16)보다 컸다. 전체 실험 비용 $7.28.

### 한 줄 결론
절차가 정해진 일(표 추출)은 **워크플로**로 충분하고 판단 모델도 큰 역할이 없었다. 질문마다 할 일이 달라지는 일(문서 질의응답)은 **에이전트**가 맞다. 멀티 에이전트의 이득(맥락 분리)은 로컬 27B에서는 컸지만 Claude에서는 없었다 — 구조를 나누기 전에 더 강한 모델로 단일 에이전트를 먼저 재 볼 것.

## 문서 (읽는 순서)
| # | 내용 |
|---|---|
| [001](docs/001_overview-and-decider.md) | 개요, 판별 모델 소개, 평가 세트 사용 규칙 |
| [002](docs/002_decider-sanity-check.md) | pplx-decider 동작 확인: 속도·메모리, 검증 AUROC 0.87 |
| [003](docs/003_plan-extraction-workflow.md) | A 실험 계획 (사전 등록): 구성 S1~S7, 기준값 규칙, 성공 기준 |
| [004](docs/004_dev-thresholds.md) | A: devx에서 기준값 정하기 |
| [005](docs/005_final-eval-extraction.md) | A: 테스트 세트 최종 평가 |
| [006](docs/006_design-qa-multi-agent.md) | B 설계: 역할, 도구, 메시지 형식, 종료 규칙 |
| [007](docs/007_qa-eval-set.md) | B 질의응답 평가 세트 (dev 22, test 32) |
| [008](docs/008_exp-qa-multi-agent.md) | B 비교 실험: 단일 에이전트 vs 멀티 에이전트 |
| [009](docs/009_claude-api-backend.md) | 에이전트 두뇌를 Claude API로 (`--llm claude`, 예산 상한 필수) |

진행 상황 체크리스트: [todo.md](todo.md)

## 구조
```
doc-agents/
├─ services/decider/        pplx-decider 서비스 (자기 uv 환경: mlx 0.32.3, mlx-vlm 0.7.6 — 모델 카드 지정 버전)
│   ├─ decider_mlx.py, server.py   모델 저장소 코드를 검토 후 그대로 복사 (Apache-2.0)
│   ├─ serve.sh                    127.0.0.1:8092, API 키 필수
│   └─ sanity.py                   002 동작 확인
├─ src/doc_agents/
│   ├─ extract/   A 워크플로: sets, rules(규칙 검사), decider(클라이언트), policies(S1~S7),
│   │             collect(기록), replay(재생·기준값 탐색), live(실제 서버 실행)
│   └─ qa/        B 멀티 에이전트: llm(로컬 27B)·claude_llm(Claude API), agent(실행 루프), tools, agents(역할), run(실행·채점)
├─ scripts/       데이터·라벨 도우미, 모델 실행 순서(run_models.sh, pipeline_a.sh)
├─ configs/       decider 질문 문구(고정), A 기준값(devx에서 결정)
├─ data/devx/SOURCES.md   다른 기관 dev 세트 출처·라벨 규칙 (이미지·라벨은 커밋 안 함)
└─ tests/         단위 테스트
```
- decider가 별도 서비스인 이유: ko-table-vlm(mlx-vlm 0.7.11+)과 모델 카드 지정 버전(0.7.6)이 충돌. HTTP로 분리해 2B·27B 서버와 같은 방식으로 부른다.

## 실행
필요한 서버: 27B(`llm-serving`, 8080), pplx-decider(8092). 2B 두 개(8081 학습한 C, 8082 학습 전)는 `run_models.sh`가 띄운다.
```bash
uv sync                                           # 메인 환경 (ko-table-vlm을 경로 의존성으로)
(cd services/decider && uv sync)                  # decider 환경
./scripts/download_decider.sh                     # 15.3GB
tmux new -d -s decider ./services/decider/serve.sh

# A: 모델 출력 → 기록 → 기준값(dev) → 평가(test)
./scripts/pipeline_a.sh
uv run python -m doc_agents.extract.replay grid --set devx
uv run python -m doc_agents.extract.replay eval --sets real real2 real3

# B: 질의응답
uv run python -m doc_agents.qa.run --split dev --mode M3 --extract S5_decider
uv run python -m doc_agents.qa.run --split dev --summary
# 두뇌를 Claude로 (009): API 키 설정 후, 비용 상한 필수
uv run python -m doc_agents.qa.run --split dev --mode M2 --llm claude --budget-usd 12 --tag M2_claude_opus55

uv run --group dev pytest -q
```

## 커밋하지 않는 것
모델(`models/`), 실행 결과(`runs/` — 실제 문서 표 내용 포함), `data/`의 이미지·PDF·정답 라벨·질의응답 정답 (`SOURCES.md`만 커밋).
