"""VLM call layer: the repo's ``ask()`` request shape, with online and Batch backends.

Request body is byte-for-byte the shape endostudio sends (system + user with
text then base64 JPEG data URIs, strict json_schema, max_completion_tokens,
temperature, seed). Response handling mirrors ``ask()``: finish_reason
"length" and empty/invalid JSON are errors (VlmError in the repo).

Backends:
- ``OnlineBackend``: chat.completions with a thread pool.
- ``BatchBackend``: OpenAI Batch API (/v1/chat/completions), sharded under the
  200 MB input-file limit, resumable via a state file in the run dir.
Both return {custom_id: Result}. Raw outputs (never images) are appended to
``<run>/responses.jsonl`` for audit.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openai import OpenAI

from galar_bench.logging_utils import Profiler

log = logging.getLogger("vlm")

#: USD per 1M tokens (standard tier). Batch = 50% of these.
PRICES = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-nano": (0.10, 0.40),
}
MAX_BATCH_FILE_BYTES = 180 * 1024 * 1024


@dataclass
class Request:
    custom_id: str
    system: str
    instruction: str
    images: list[bytes]
    schema: dict
    schema_name: str
    max_tokens: int
    #: optional few-shot turns placed between the system message and the frame:
    #: list of (user text, [jpeg bytes], assistant answer text) triples
    examples: list | None = None


@dataclass
class Result:
    custom_id: str
    ok: bool
    data: dict | None = None
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw: str | None = None
    meta: dict = field(default_factory=dict)
    #: per output token: [token, logprob, [[alt_token, alt_logprob], ...]] when VlmSettings.logprobs
    logprobs: list | None = None


@dataclass
class VlmSettings:
    model: str = "gpt-4.1-mini"
    temperature: float = 0.0
    seed: int = 7
    timeout: float = 60.0
    max_retries: int = 2
    #: request token log-probabilities (top_logprobs alternatives per output token)
    logprobs: int = 0


def _image_part(jpeg: bytes) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"}}


def build_body(req: Request, s: VlmSettings) -> dict:
    content: list[dict[str, Any]] = [{"type": "text", "text": req.instruction}]
    content.extend(_image_part(j) for j in req.images)
    messages: list[dict[str, Any]] = [{"role": "system", "content": req.system}]
    for ex_text, ex_images, ex_answer in req.examples or []:  # identical prefix -> prompt cache hits
        messages.append({"role": "user", "content": [{"type": "text", "text": ex_text},
                                                     *(_image_part(j) for j in ex_images)]})
        messages.append({"role": "assistant", "content": ex_answer})
    messages.append({"role": "user", "content": content})
    body = {
        "model": s.model,
        "messages": messages,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": req.schema_name, "schema": req.schema, "strict": True}},
        "max_completion_tokens": req.max_tokens,
        "temperature": s.temperature,
        "seed": s.seed,
    }
    if s.logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = s.logprobs
    return body


def _logprobs(choice: dict) -> list | None:
    content = ((choice.get("logprobs") or {}).get("content")) or None
    if not content:
        return None
    return [[t["token"], t["logprob"], [[a["token"], a["logprob"]] for a in (t.get("top_logprobs") or [])]]
            for t in content]


def parse_choice(custom_id: str, choice: dict, usage: dict | None, max_tokens: int) -> Result:
    pt = (usage or {}).get("prompt_tokens", 0)
    ct = (usage or {}).get("completion_tokens", 0)
    cached = (((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    if choice.get("finish_reason") == "length":
        return Result(custom_id, False, error=f"model output hit the {max_tokens} token cap before closing its json",
                      prompt_tokens=pt, completion_tokens=ct, meta={"cached_tokens": cached})
    body = (choice.get("message") or {}).get("content")
    if not body:
        return Result(custom_id, False, error="model returned empty content", prompt_tokens=pt, completion_tokens=ct)
    try:
        return Result(custom_id, True, data=json.loads(body), prompt_tokens=pt, completion_tokens=ct, raw=body,
                      logprobs=_logprobs(choice), meta={"cached_tokens": cached})
    except json.JSONDecodeError as error:
        return Result(custom_id, False, error=f"model returned invalid json: {error}", prompt_tokens=pt,
                      completion_tokens=ct, raw=body)


class _Audit:
    def __init__(self, run_dir: Path, stage: str):
        self.path = run_dir / "responses.jsonl"
        self.stage = stage

    def write(self, results: dict[str, Result]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            for r in results.values():
                fh.write(json.dumps({"stage": self.stage, "custom_id": r.custom_id, "ok": r.ok, "error": r.error,
                                     "raw": r.raw, "prompt_tokens": r.prompt_tokens,
                                     "completion_tokens": r.completion_tokens, **r.meta}) + "\n")


class OnlineBackend:
    name = "online"

    def __init__(self, settings: VlmSettings, prof: Profiler, concurrency: int = 8):
        self.s = settings
        self.prof = prof
        self.concurrency = concurrency
        self.client = OpenAI(timeout=settings.timeout, max_retries=settings.max_retries)

    def _one(self, req: Request) -> Result:
        start = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(**build_body(req, self.s))
        except Exception as error:  # repo: VlmError(str(error))
            return Result(req.custom_id, False, error=str(error)[:500])
        finally:
            self.prof.time_value("vlm_call_online", time.perf_counter() - start)
        choice = resp.choices[0].model_dump()
        res = parse_choice(req.custom_id, choice, resp.usage.model_dump() if resp.usage else None, req.max_tokens)
        res.meta["latency_s"] = round(time.perf_counter() - start, 3)
        return res

    def run(self, requests: list[Request], run_dir: Path, stage: str) -> dict[str, Result]:
        out: dict[str, Result] = {}
        with ThreadPoolExecutor(self.concurrency) as pool:
            futures = {pool.submit(self._one, r): r.custom_id for r in requests}
            for i, fut in enumerate(as_completed(futures), 1):
                res = fut.result()
                out[res.custom_id] = res
                if i % 100 == 0:
                    log.info("%s: %d/%d online calls done", stage, i, len(requests))
        _Audit(run_dir, stage).write(out)
        _account(self.prof, out, stage, self.s.model, batch=False)
        return out


class BatchBackend:
    name = "batch"

    def __init__(self, settings: VlmSettings, prof: Profiler, poll_s: float = 30.0, max_wait_s: float = 6 * 3600):
        self.s = settings
        self.prof = prof
        self.poll_s = poll_s
        self.max_wait_s = max_wait_s
        self.client = OpenAI(timeout=600, max_retries=3)

    def _shards(self, requests: list[Request]) -> list[bytes]:
        shards, buf, size = [], io.BytesIO(), 0
        for req in requests:
            line = (json.dumps({"custom_id": req.custom_id, "method": "POST", "url": "/v1/chat/completions",
                                "body": build_body(req, self.s)}) + "\n").encode()
            if size and size + len(line) > MAX_BATCH_FILE_BYTES:
                shards.append(buf.getvalue())
                buf, size = io.BytesIO(), 0
            buf.write(line)
            size += len(line)
        if size:
            shards.append(buf.getvalue())
        return shards

    def run(self, requests: list[Request], run_dir: Path, stage: str) -> dict[str, Result]:
        state_path = run_dir / f"batch_state_{stage}.json"
        max_tokens = {r.custom_id: r.max_tokens for r in requests}
        if state_path.exists():
            state = json.loads(state_path.read_text())
            log.info("%s: resuming %d batch(es) from %s", stage, len(state["batch_ids"]), state_path.name)
        else:
            with self.prof.time(f"batch_upload_{stage}"):
                batch_ids = []
                for i, shard in enumerate(self._shards(requests)):
                    f = self.client.files.create(file=(f"{stage}_{i}.jsonl", shard), purpose="batch")
                    b = self.client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions",
                                                   completion_window="24h",
                                                   metadata={"project": "galar_bench", "stage": stage})
                    batch_ids.append(b.id)
                    log.info("%s: shard %d (%.1f MB) -> batch %s", stage, i, len(shard) / 1e6, b.id)
            state = {"batch_ids": batch_ids, "submitted_at": time.time(), "n_requests": len(requests)}
            state_path.write_text(json.dumps(state, indent=1))

        out: dict[str, Result] = {}
        start = time.perf_counter()
        pending = list(state["batch_ids"])
        with self.prof.time(f"batch_wait_{stage}"):
            while pending:
                for bid in list(pending):
                    b = self.client.batches.retrieve(bid)
                    if b.status in ("completed", "failed", "expired", "cancelled"):
                        pending.remove(bid)
                        log.info("%s: batch %s %s (%s)", stage, bid, b.status, b.request_counts)
                        out.update(self._collect(b, max_tokens))
                    else:
                        log.info("%s: batch %s %s %s", stage, bid, b.status, b.request_counts)
                if pending:
                    if time.perf_counter() - start > self.max_wait_s:
                        raise TimeoutError(f"{stage}: batches still pending after {self.max_wait_s}s: {pending}")
                    time.sleep(self.poll_s)
        state["wall_s"] = time.time() - state["submitted_at"]
        state_path.write_text(json.dumps(state, indent=1))
        for req in requests:  # anything the batch never answered
            out.setdefault(req.custom_id, Result(req.custom_id, False, error="missing from batch output"))
        _Audit(run_dir, stage).write(out)
        _account(self.prof, out, stage, self.s.model, batch=True)
        return out

    def _collect(self, b, max_tokens: dict[str, int]) -> dict[str, Result]:
        out = {}
        for file_id in (b.output_file_id, b.error_file_id):
            if not file_id:
                continue
            for line in self.client.files.content(file_id).text.splitlines():
                rec = json.loads(line)
                cid = rec["custom_id"]
                resp = rec.get("response") or {}
                if rec.get("error") or resp.get("status_code") != 200:
                    out[cid] = Result(cid, False, error=json.dumps(rec.get("error") or resp.get("body"))[:500])
                    continue
                body = resp["body"]
                out[cid] = parse_choice(cid, body["choices"][0], body.get("usage"), max_tokens.get(cid, 0))
        return out


def _account(prof: Profiler, results: dict[str, Result], stage: str, model: str, batch: bool) -> None:
    pt = sum(r.prompt_tokens for r in results.values())
    ct = sum(r.completion_tokens for r in results.values())
    cached = sum(int(r.meta.get("cached_tokens", 0)) for r in results.values())
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    factor = 0.5 if batch else 1.0
    # cached input tokens bill at 25% of the input price (gpt-4.1 family)
    cost = factor * ((pt - cached) * price_in + 0.25 * cached * price_in + ct * price_out) / 1e6
    prof.count(f"cached_tokens_{stage}", cached)
    prof.count(f"calls_{stage}", len(results))
    prof.count(f"failed_{stage}", sum(1 for r in results.values() if not r.ok))
    prof.count(f"prompt_tokens_{stage}", pt)
    prof.count(f"completion_tokens_{stage}", ct)
    prof.count(f"cost_usd_{stage}", round(cost, 5))
    prof.count("cost_usd_total", round(cost, 5))
    log.info("%s: %d calls, %d failed, %d+%d tokens, $%.4f", stage, len(results),
             sum(1 for r in results.values() if not r.ok), pt, ct, cost)


def make_backend(kind: str, settings: VlmSettings, prof: Profiler):
    return BatchBackend(settings, prof) if kind == "batch" else OnlineBackend(settings, prof)
