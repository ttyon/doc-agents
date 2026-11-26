"""데이터 세트와 모델 서버 위치."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KTV = Path.home() / "ttyon/study/ko-table-vlm"

# role: dev = 기준값을 정하는 데 씀 / test = 003 이후 한 번만 채점
SETS = {
    "devx": {"manifest": ROOT / "data/res/devx_1280/manifest.jsonl", "pdfs": ROOT / "data/devx/pdfs", "role": "dev"},
    "real": {"manifest": KTV / "data/res/real_1280/manifest.jsonl", "pdfs": KTV / "data/real/pdfs", "role": "test"},
    "real2": {"manifest": KTV / "data/res/real2_1280/manifest.jsonl", "pdfs": KTV / "data/real2/pdfs", "role": "test"},
    "real3": {"manifest": KTV / "data/res/real3_1280/manifest.jsonl", "pdfs": KTV / "data/real3/pdfs", "role": "test"},
}

# 추출 모델: 모두 OpenAI 호환 mlx_vlm.server, 같은 API 키
MODELS = {
    "C": {"base_url": "http://127.0.0.1:8081/v1", "model": "models/Qwen3.5-2B-bf16",
          "adapter": "adapters/C_s1_it3000", "desc": "학습한 2B (ko-table-vlm 최종)"},
    "zs": {"base_url": "http://127.0.0.1:8082/v1", "model": "models/Qwen3.5-2B-bf16",
           "adapter": None, "desc": "학습 전 2B"},
    "27b": {"base_url": "http://127.0.0.1:8080/v1", "model": "models/Qwen3.8-27B-4bit",
            "adapter": None, "desc": "27B (llm-serving)"},
}
DECIDER_URL = "http://127.0.0.1:8092/v1/systemone"
QUESTIONS = ROOT / "configs/decider_questions.json"


def model_run_dir(set_name: str, model: str) -> Path:
    """모델 출력 기록: ko_table_vlm.predict (workers 1)로 만든 predictions.jsonl."""
    return ROOT / "runs/models" / f"{set_name}__{model}"


def records_path(set_name: str) -> Path:
    return ROOT / "runs/records" / f"{set_name}.jsonl"
