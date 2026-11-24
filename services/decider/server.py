# Vendored from mlx-community/pplx-decider-v1.1-27b-4bit (Apache-2.0, Perplexity / Qwen / tasksource). 내용 검토 후 복사, 수정 없음.
"""llama.cpp-compatible /v1/systemone server for pplx-decider-v1.1-27b on MLX.

python server.py --port 8092                 # downloads mlx-community/pplx-decider-v1.1-27b-4bit
python server.py --model . --port 8092       # or run from a local copy of the repo

One GPU worker thread owns MLX. Request threads tokenize (CPU) in parallel and hand prepared inputs to the
worker, which groups everything pending into batches of similar length (little padding) under a token budget.
Each question of a request is its own sequence: with noncausal attention there is no prefix to share.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import os
import queue
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from decider_mlx import DEFAULT_REPO, MAX_OPTIONS, Decider, InputTooLong, Prepared, answer

log = logging.getLogger("decider")

MAX_IMAGES = 8
MAX_IMAGE_BYTES = 12_000_000  # base64 length


@dataclass
class Job:
    item: Prepared
    future: Future = field(default_factory=Future)


class Scheduler:
    def __init__(self, engine: Decider, token_budget: int, max_batch: int, batch_wait_ms: float = 20):
        self.engine = engine
        self.token_budget = token_budget
        self.max_batch = max_batch
        self.batch_wait = batch_wait_ms / 1000
        self.trace: list[dict] | None = [] if os.getenv("DECIDER_TRACE") else None
        self.q: queue.Queue[Job] = queue.Queue()
        self.stats = {"batches": 0, "decisions": 0, "tokens": 0, "gpu_s": 0.0}
        threading.Thread(target=self._run, daemon=True, name="mlx-worker").start()

    def submit(self, item: Prepared) -> Future:
        job = Job(item)
        self.q.put(job)
        return job.future

    def _pull(self, pending: list[Job], block: bool) -> None:
        if block:
            pending.append(self.q.get())
            # a forward takes hundreds of ms: a short wait lets concurrent requests join the batch
            deadline = time.time() + self.batch_wait
            while time.time() < deadline:
                try:
                    pending.append(self.q.get(timeout=max(0.0, deadline - time.time())))
                except queue.Empty:
                    break
        while True:
            try:
                pending.append(self.q.get_nowait())
            except queue.Empty:
                return

    def _pick(self, pending: list[Job]) -> list[Job]:
        """Group all pending jobs by similar length under the token budget and take the group that holds the
        oldest job, so long requests are not starved by a stream of short ones."""
        groups = self.engine.plan([j.item.length for j in pending], self.token_budget, self.max_batch)
        group = next(g for g in groups if 0 in g)
        chosen = [pending[i] for i in group]
        keep = set(group)
        pending[:] = [j for i, j in enumerate(pending) if i not in keep]
        return chosen

    def _finish(self, jobs: list[Job], batch: Prepared, probs) -> None:
        try:
            for j, p in zip(jobs, self.engine.split(probs, batch.counts)):
                j.future.set_result(p)
            self.stats["batches"] += 1
            self.stats["decisions"] += len(jobs)
            self.stats["tokens"] += batch.input_tokens
        except Exception as e:  # noqa: BLE001
            log.exception("batch failed")
            for j in jobs:
                if not j.future.done():
                    j.future.set_exception(e)

    def _run(self) -> None:
        # MLX's eval blocks while the GPU works (the GIL is released), so a simple synchronous loop keeps the
        # GPU busy; requests that arrive during a forward pile up and form the next, larger batch.
        pending: list[Job] = []
        while True:
            self._pull(pending, block=not pending)
            jobs = self._pick(pending)
            t = time.time()
            try:
                batch = self.engine.collate([j.item for j in jobs])
                self._finish(jobs, batch, self.engine.probs_async(batch))
            except Exception as e:  # noqa: BLE001
                log.exception("batch failed")
                for j in jobs:
                    if not j.future.done():
                        j.future.set_exception(e)
                continue
            dt = time.time() - t
            self.stats["gpu_s"] += dt
            if self.trace is not None:
                B, L = batch.input_ids.shape
                self.trace.append({"B": B, "L": L, "tokens": batch.input_tokens, "s": round(dt, 3),
                                   "pending_after": len(pending)})


class BadRequest(ValueError):
    pass


def parse_questions(body: dict) -> list[tuple[str, dict]]:
    if body.get("state") is None:
        raise BadRequest('"state" must be provided')
    qs = body.get("questions")
    if not isinstance(qs, dict) or not qs:
        raise BadRequest('"questions" must be a non-empty object')
    out = []
    for qid, q in qs.items():
        def err(msg: str) -> BadRequest:
            return BadRequest(f"questions.{qid}: {msg}")
        if not isinstance(q, dict):
            raise err("must be an object")
        if q.get("instructions") is None:
            raise err('"instructions" must be provided')
        t, crit = q.get("type"), q.get("criteria")
        if t == "choice":
            if not isinstance(crit, dict) or not crit:
                raise err('"criteria" must be a non-empty object')
            if len(crit) > MAX_OPTIONS:
                raise err(f"too many options ({len(crit)}), this model supports at most {MAX_OPTIONS}")
        elif t == "score":
            if not isinstance(crit, list) or not 2 <= len(crit) <= 10:
                raise err('"criteria" must be an array of 2 to 10 levels')
        elif t == "noul":
            if crit is not None and not isinstance(crit, dict):
                raise err('"criteria" must be an object')
            if isinstance(crit, dict) and set(crit) - {"true", "false"}:
                raise err('"criteria" keys must be "true" and/or "false"')
        else:
            raise err('"type" must be one of: choice, score, noul')
        out.append((qid, {k: v for k, v in q.items() if k in ("type", "instructions", "criteria")}))
    return out


def _check_image(url) -> str:
    if not isinstance(url, str) or not url.startswith("data:image/") or "," not in url:
        raise BadRequest("images must be data URLs (data:image/...;base64,...)")
    if len(url) > MAX_IMAGE_BYTES:
        raise BadRequest("each image must be at most 8 MB before base64 encoding")
    return url


def parse_state(body: dict) -> tuple[object, list[str]]:
    if body.get("videos"):
        raise BadRequest('"videos" is not supported')
    images = body.get("images") or []
    if not isinstance(images, list):
        raise BadRequest('"images" must be an array')
    images = [_check_image(u) for u in images]
    state = body["state"]
    wrapped = isinstance(state, dict) and "messages" in state
    messages = state["messages"] if wrapped else state
    if isinstance(messages, list):
        out_msgs = []
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
                out_msgs.append(msg)
                continue
            content = []
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "image_url" and "image_url" in part:
                    iu = part["image_url"]
                    images.append(_check_image(iu.get("url") if isinstance(iu, dict) else iu))
                else:
                    content.append(part)
            out_msgs.append({**msg, "content": content})
        state = {**state, "messages": out_msgs} if wrapped else out_msgs
    if len(images) > MAX_IMAGES:
        raise BadRequest(f"too many images, the maximum is {MAX_IMAGES}")
    return state, images


def create_app(engine: Decider, model_name: str, token_budget: int, max_batch: int, prep_threads: int,
               batch_wait_ms: float = 20) -> FastAPI:
    app = FastAPI(title="pplx-decider (MLX)")
    sched = Scheduler(engine, token_budget, max_batch, batch_wait_ms)
    prep_pool = ThreadPoolExecutor(prep_threads, thread_name_prefix="prep")
    api_key = os.getenv("DECIDER_API_KEY")
    started = time.time()

    def auth(authorization: str | None) -> None:
        if api_key and not hmac.compare_digest((authorization or "").encode(), f"Bearer {api_key}".encode()):
            raise HTTPException(401, "invalid API key")

    def error(status: int, msg: str, kind: str) -> JSONResponse:
        return JSONResponse({"error": {"code": status, "message": msg, "type": kind}}, status_code=status)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models(authorization: str | None = Header(default=None)):
        auth(authorization)
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": int(started),
                                            "owned_by": "local", "meta": {"engine": "mlx", "decision_type": "pplx-decider"}}]}

    @app.get("/stats")
    def stats():
        s = dict(sched.stats)
        s["queued"] = sched.q.qsize()
        s["avg_batch"] = round(s["decisions"] / max(s["batches"], 1), 2)
        if sched.trace is not None:
            s["trace"] = sched.trace[-50:]
        return s

    @app.post("/v1/systemone")
    async def systemone(request: Request, authorization: str | None = Header(default=None)):
        auth(authorization)
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise BadRequest("request body must be a JSON object")
            questions = parse_questions(body)
            state, images = parse_state(body)
        except BadRequest as e:
            return error(400, str(e), "invalid_request_error")
        except ValueError as e:
            return error(400, f"invalid JSON: {e}", "invalid_request_error")

        loop = asyncio.get_running_loop()
        rows = [{"state": state, "question": q, "images": images} for _, q in questions]
        try:
            items = await asyncio.gather(*(loop.run_in_executor(prep_pool, engine.prepare, r) for r in rows))
        except InputTooLong as e:
            return error(400, str(e), "exceed_context_size_error")
        except Exception as e:  # noqa: BLE001  (bad image data, etc.)
            return error(400, f"invalid input: {e}", "invalid_request_error")
        try:
            probs = await asyncio.gather(*(asyncio.wrap_future(sched.submit(it)) for it in items))
        except Exception as e:  # noqa: BLE001
            log.exception("decision failed")
            return error(500, str(e), "server_error")

        answers = {qid: answer(q, p) for (qid, q), p in zip(questions, probs)}
        return {"id": f"dec-{uuid.uuid4().hex[:12]}", "model": model_name, "answers": answers,
                "usage": {"input_tokens": sum(it.input_tokens for it in items), "output_tokens": 0}}

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_REPO, help="local folder or Hugging Face repo id")
    ap.add_argument("--name", default="pplx-decider-v1.1-27b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--token-budget", type=int, default=8192, help="max padded tokens per GPU batch")
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--prep-threads", type=int, default=8)
    ap.add_argument("--batch-wait-ms", type=float, default=20)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    t = time.time()
    engine = Decider.from_pretrained(a.model)
    log.info("loaded %s in %.1fs", a.model, time.time() - t)
    # warm up the kernels for both the text and the vision path
    engine.predict([{"state": "warmup", "question": {"type": "noul", "instructions": "ok?"}}])
    app = create_app(engine, a.name, a.token_budget, a.max_batch, a.prep_threads, a.batch_wait_ms)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
