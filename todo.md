# TODO

진행하면서 체크한다. 각 단계 결과는 `docs/`에 번호 문서로 남긴다.

전체 구조 (두 층):
- **A. 표 추출 워크플로** — 흐름은 코드가 정하고, pplx-decider가 라우팅·검증 판단만 한다. (에이전트 아님)
- **B. 문서 질의응답 멀티 에이전트** — 지휘 에이전트가 질문마다 계획을 세우고 전문 에이전트에게 맡긴다. A는 이 중 표 추출 에이전트가 쓰는 도구가 된다.

## 0. 준비
- [x] 프로젝트 디렉토리·git 초기화 (`~/ttyon/study/doc-agents`)
- [x] 개요·계획 문서 → [001](docs/001_overview-and-decider.md)
- [x] uv 환경 (mlx 0.32.3, mlx-vlm 0.7.6, transformers 5.19.0 — 모델 카드 지정 버전)
- [x] 모델 실행 코드 검토 (`decider_mlx.py`, `server.py`), `decider_mlx.py`를 `src/doc_agents/`로 복사
- [x] pplx-decider-v1.1-27b-4bit 다운로드 (15.3GB, tmux `decider-dl`)
- [x] dev 59표 27B 기준 출력 생성 (tmux `dev27b`, `ko-table-vlm/runs/zs27b__dev`)

## 1. pplx-decider 동작 확인 → 002
- [x] 확인용 데이터 스크립트 (`scripts/prep_sanity.py`)
- [x] 동작 확인 스크립트 (`src/doc_agents/sanity.py`)
- [x] 확인용 데이터 생성 (실제 2B 출력 172개 + 일부러 한 군데 틀린 27B 출력 100쌍; 27B 격자 정상 43/59표만 기준)
- [x] 소량(`--limit 8`)으로 먼저 돌려 오류·입력 길이 확인 (로드 2.8초, 이미지 판단 0.7~0.9초, 최대 16.6GB)
- [x] 전체 실행: 로드 1.6초, 15.3GB(최대 18.3GB), 텍스트 판단 0.15초 / 이미지+HTML 1.1~1.4초
- [x] 검증 질문: 통제된 오류 — 숫자 97.7%, 행 삭제 100%, 단위 4/4, **병합 해제 약함(AUROC 0.75)**
- [x] 검증 질문: 실제 2B 출력 AUROC 0.869, 규칙 통과분만 0.843 (규칙에 정보를 더함)
- [x] 라우팅·복잡도 질문 결과 눈으로 확인 — dev가 한 기관뿐이라 평가 불가
- [x] 결과 문서 [002](docs/002_decider-sanity-check.md): 검증기로는 쓸 만함, 라우터는 미정

---
## A. 표 추출 워크플로

### A0. 라우팅용 dev 보강 (002에서 나온 할 일)
- [x] 공공누리 1유형 **다른 기관** 문서 5개(고용노동부·산업통상부·농식품부·해수부) → 표 34개 검출, 담당자 연락처 표 3개 제외 → **devx 31표** (`data/devx/SOURCES.md`)
- [x] 정답 라벨 31표: 두 초안이 같은 표 0개 → 전부 이미지로 구조 확정 + 글자는 PDF 원문. 새 라벨 규칙 6개 기록 (27B 초안 TEDS 0.829 — 어려운 세트)
- [x] devx 표마다 C·zs·27B 출력 + decider 기록 (`scripts/pipeline_a.sh`; 서버 준비 확인 형식 버그로 하룻밤 멈췄다가 고쳐서 재실행)
- [x] 라우팅 방식 비교: 003에서 S7(유형·복잡도 라우팅)과 S6(2B 둘 다 실행 후 decider로 선택)으로 정리

### A1. 실험 설계 고정 → 003 (사전 등록)
- [x] 비교 구성 확정: S1 27B / S2 C / S3 zs / S4 규칙 캐스케이드 / S5 decider 캐스케이드 / S6 선택기 / S7 라우팅 / 오라클 → [003](docs/003_plan-extraction-workflow.md)
- [x] 지표 확정: TEDS(주), TEDS-S, CER, 평균·p50·p90 지연, 27B 호출 비율
- [x] 기준값(τ, ρ, κ)은 devx에서만: "27B devx TEDS − 0.005 이상 중 평균 지연 최소"
- [x] 성공 기준: S5·S6 합산 TEDS가 27B 대비 −0.01 이내 + 평균 지연 50% 이하, S5 > S4

### A2. 구현
- [x] 구조 변경: decider를 별도 서비스로 분리 (`services/decider/`, 127.0.0.1:8092, API 키) — ko-table-vlm과 mlx-vlm 버전 충돌
- [x] 추출기: 2B(C, 8081) / 2B 학습 전(zs, 8082) / 27B(8080) — `extract/sets.py`, `scripts/run_models.sh`
- [x] 규칙 검사: 파싱 가능, 격자 일관성, 잘림, PDF 텍스트 대조 — `extract/rules.py`
- [x] 라우터·검증기: decider `choice`/`score`/`noul` 클라이언트 — `extract/decider.py` (질문 문구 `configs/decider_questions.json`)
- [x] 정책 S1~S7 — `extract/policies.py` (실행 모드 `live.py` / 재생 모드 `replay.py`가 같은 정책 코드 사용)
- [x] 실행 기록: 표마다 최종 모델, 판단 경로, 단계별 초 — `collect.py` → `runs/records/`, `live.py` → `runs/live/`
- [x] 단위 테스트 7개 통과 (`tests/test_extract.py`)

### A3. dev에서 기준값 정하기 → 004
- [x] 기준값별 정확도·지연 곡선 → [004](docs/004_dev-thresholds.md): **devx에서는 27B(0.839) < C(0.936)** — 27B 잘림 5표·라벨 규칙 차이
- [x] 기준값 고정 (`configs/extract_params.json`, 테스트 보기 전) + 사후 분석 S8(재처리 후 P 높은 쪽 유지) 추가

### A4. 최종 평가 → 005
- [x] test-real / test-real-2 / test-real-3 한 번씩 채점 → [005](docs/005_final-eval-extraction.md): 캐스케이드 TEDS 0.983 > 27B 0.980, 지연 56~61% (재생)
- [x] 성공 기준: 1·2 ❌(지연), 3 형식상 ✅·실질 기여 없음 (decider가 규칙에 더한 것 거의 없음)
- [x] 실행 모드 확인(test-real-3): 판단 13/13 일치, 하지만 실제 지연은 27B 단독과 비슷 — 모델 4개로 스왑 32GB, 전환 비용
- [x] 결론: 이 Mac에선 S4(규칙 캐스케이드)가 실용적, decider는 추출 검증에서 기여 미미

---
## B. 문서 질의응답 멀티 에이전트

### B1. 설계 → 006
- [x] 역할 정의: 지휘 / 문서 탐색 / 계산 = 27B 에이전트, 표 추출 = A 워크플로(도구), 검토 = **검토기**(규칙 + pplx-decider, 에이전트 아님) → [006](docs/006_design-qa-multi-agent.md)
- [x] 메시지 형식: 하위 에이전트는 report(JSON)로만 결과를 넘김 → 지휘의 맥락이 짧게 유지
- [x] 도구: search_pages(BM25) / list_tables / peek_table / extract_table / get_table([행,열] 좌표) / calc(산술식만, 임의 코드 실행 없음)
- [x] 모델 배치: 27B(llm-serving, 도구 호출 확인) + pplx-decider + A 워크플로
- [x] 직접 구현 (프레임워크 없이)
- [x] 종료 조건: 지휘 12회·하위 6회·단일 16회 모델 호출, 같은 호출 3번 반복 차단, 검토 최대 3번

### B2. 평가 세트 → 007
- [x] dev 22문항 (devx 문서, 조회 10·계산 8·여러 표 4) — 직접 작성, 정답은 계산식으로 재확인 (`data/qa/dev.jsonl`, 커밋 안 함)
- [x] test 32문항 (test-real·2·3 문서 7개, 조회 22·계산 10) — 템플릿 자동 생성 32 → 의미 없는 6개 제외 + 직접 6개 (`scripts/qa_make_test.py`)
- [x] [007](docs/007_qa-eval-set.md) 문서: 만든 방법, 채점, 한계 (test에 여러 표 조합 문항 없음, 템플릿 문장이 딱딱함)

### B3. 구현
- [x] 에이전트 실행 루프 `qa/agent.py` (모델 호출 → 도구 → 결과 → 반복, report로 종료)
- [x] 지휘·탐색·계산 에이전트, 검토기, 단일 에이전트 `qa/agents.py` / 도구 `qa/tools.py`
- [x] 실행 기록(trace): 에이전트·종류·토큰·초를 사건마다 기록
- [x] 단위 테스트 9개 (계산기가 코드 실행을 거부, 반복 차단, 도구 오류를 모델에게 돌려줌) — 전체 16개 통과
- [x] 실행·채점 스크립트 `qa/run.py`, 순서 실행 `scripts/run_qa.sh`
- [x] dev 1차(0.77~0.82) → 실패 분석: 질문 단위 모호(내 설계 실수)·큰 표 셀 오독·단계 초과 → dev 질문에 단위 명시 + 공통 규칙에 단위·범위 지침 → dev 2차 0.91~0.95 (1차 결과는 `_v1`로 보존)

### B4. 비교 실험 → 008
- [x] 단일 vs 멀티 → [008](docs/008_exp-qa-multi-agent.md): test M1 0.719 vs **M2 0.875**, 지휘 입력 토큰 68.7k → 9.0k
- [x] 사후: 단일에 단계 2배(32회) → 그대로 0.719 (같은 9문항 실패, 토큰만 2배) → 이득은 예산이 아니라 맥락 분리
- [x] 검토기 있음 vs 없음: 처음엔 **내 구현 버그**(설명 섞인 계산식을 오류로 처리)로 맞는 답 21번 되돌림 → 수정·회귀 테스트 후 재실행 0.781 → 0.812, 그래도 M2보다 낮음 (실질 기여 1문항)
- [x] 표 추출: 27B 단독 vs A 워크플로 → 0.781 vs 0.812 (수정 후), 병목은 추출이 아니라 탐색
- [x] 실패 분석: 틀린 숫자는 드묾, 대부분 "못 찾음"(탐색 반복·단계 초과)
- [x] 결론: 표 추출은 워크플로, 질의응답은 에이전트 — 이득의 정체는 시행착오 단계(탐색)의 맥락 분리

### B5. Claude API 두뇌 (추가 요청) → 009
- [x] `qa/claude_llm.py`: 로컬 LLM과 같은 인터페이스, 공식 SDK, thinking 원본 보존, 자동 캐싱, fallback, 비용 계산
- [x] 예산 안전장치 (`--budget-usd` 필수, 넘으면 멈춤), 문항별 비용 기록
- [x] 네트워크 없는 테스트 4개 (전체 21개 통과)
- [x] API 키 설정 (사용자가 터미널에서 직접)
- [x] 1문항 시험: 정답, $0.087, LLM 시간 22s(27B 48s) / report JSON 문자열 문제 발견·수정
- [x] dev M2·test M2·test M1 (Claude Opus 5.5): test 단일 0.969 = 멀티 0.969, 단일이 2.4배 싸고 1.8배 빠름 → 008 결론의 범위를 좁힘. 총 비용 $7.28

---
## 마무리
- [x] README 결과 요약·문서 목록·구조·실행 방법
- [-] 커밋 — **하지 않음** (사용자 요청: 커밋·push는 사용자가 직접)
- [-] GitHub push — **하지 않음** (사용자 요청). 대신 커밋 전 확인: `.gitignore`가 `runs/`·`data/`(SOURCES.md 제외)·`models/`를 막는지 점검
