"""OpenAI-compatible FastAPI wrapper for Inkling 2 Mini (MLX)."""

import copy
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import mlx.core as mx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import make_prompt_cache, can_trim_prompt_cache, trim_prompt_cache
from mlx_lm.sample_utils import make_sampler
from pydantic import BaseModel, ConfigDict


MODEL_PATH = os.environ.get(
    "INKLING_MODEL_PATH",
    os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Models", "Inkling-2-Mini")
    ),
)
DEBUG = os.environ.get("INKLING_DEBUG", "") not in ("", "0")


def _debug_log(message: str) -> None:
    if DEBUG:
        print(message, flush=True)
MODEL_NAME = os.environ.get(
    "INKLING_MODEL_NAME",
    "inkling-2-mini",
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    _ensure_loaded()
    yield


app = FastAPI(title="Inkling 2 Mini OpenAI-compatible server", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1", "http://localhost"],
    allow_origin_regex=r"http://(127\.0\.0\.1|localhost)(:\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)

_model = None
_tokenizer = None
_generation_lock = threading.Lock()
_prompt_cache = None
_cached_tokens: List[int] = []
_snapshot_cache = None
_snapshot_tokens: List[int] = []
SNAPSHOT_TAIL_MARGIN = 512


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: Any = None
    name: Optional[str] = None
    reasoning_content: Optional[str] = None
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: Optional[str] = None
    messages: List[ChatMessage]
    stream: bool = False
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 1.0
    max_tokens: Optional[int] = 8192
    seed: Optional[int] = None
    reasoning_effort: Optional[Any] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    stop: Optional[Any] = None


class TagParser:
    TAGS = sorted(
        [
            "<|content_thinking|>",
            "<|content_text|>",
            "<|content_invoke_tool_json|>",
            "<|content_invoke_tool_text|>",
            "<|content_model_end_sampling|>",
            "<|end_message|>",
            "<|message_model|>",
            "<|message_user|>",
            "<|message_system|>",
            "<|message_tool|>",
            "<|content_image|>",
            "<|content_xml|>",
            "<|content_tool_error|>",
            "<|begin_of_text|>",
        ],
        key=len,
        reverse=True,
    )
    OPENERS = {
        "<|content_thinking|>": "thinking",
        "<|content_text|>": "text",
        "<|content_invoke_tool_json|>": "tool_json",
        "<|content_invoke_tool_text|>": "tool_text",
    }

    def __init__(self) -> None:
        self.buffer = ""
        self.mode: Optional[str] = None
        self.expect_tool_name = False
        self.tool_name = ""
        self.tool_payload = ""
        self.next_tool_index = 0

    def _find_tag(self, text: str):
        best_idx = -1
        best_tag = None
        for tag in self.TAGS:
            idx = text.find(tag)
            if idx != -1 and (best_idx == -1 or idx < best_idx or (idx == best_idx and len(tag) > len(best_tag))):
                best_idx = idx
                best_tag = tag
        return best_idx, best_tag

    def _safe_prefix_len(self, text: str) -> int:
        keep = 0
        for tag in self.TAGS:
            for size in range(1, min(len(text), len(tag)) + 1):
                if text.endswith(tag[:size]) and size > keep:
                    keep = size
        return len(text) - keep

    def feed(self, chunk: str):
        self.buffer += chunk
        events: List[tuple] = []
        while True:
            idx, tag = self._find_tag(self.buffer)
            if idx == -1:
                safe = self._safe_prefix_len(self.buffer)
                if safe > 0:
                    text = self.buffer[:safe]
                    self.buffer = self.buffer[safe:]
                    self._handle_text(text, events)
                break
            if idx > 0:
                text = self.buffer[:idx]
                self.buffer = self.buffer[idx:]
                self._handle_text(text, events)
                continue
            self.buffer = self.buffer[len(tag):]
            if tag in self.OPENERS:
                self.mode = self.OPENERS[tag]
                if self.mode.startswith("tool"):
                    self.tool_payload = ""
            elif tag in ("<|end_message|>", "<|content_model_end_sampling|>"):
                if self.mode in ("tool_json", "tool_text") and (self.tool_payload.strip() or self.tool_name):
                    self._emit_tool_call(events)
                self.mode = None
                self.expect_tool_name = False
                self.tool_name = ""
                self.tool_payload = ""
            elif tag == "<|message_model|>":
                self.expect_tool_name = True
                self.tool_name = ""
        return events

    def _handle_text(self, text: str, events: List[tuple]) -> None:
        if not text:
            return
        if self.expect_tool_name and self.mode is None:
            self.tool_name = (self.tool_name + text).strip()
            return
        if self.mode == "thinking":
            events.append(("reasoning", text))
        elif self.mode == "text":
            events.append(("content", text))
        elif self.mode in ("tool_json", "tool_text"):
            self.tool_payload += text

    def _emit_tool_call(self, events: List[tuple]) -> None:
        payload = self.tool_payload.strip()
        name = self.tool_name.strip()
        args: Any = {}
        if payload:
            try:
                obj = json.loads(payload)
                if isinstance(obj, dict):
                    name = obj.get("name", name) or name
                    args = obj.get("args", {}) or {}
            except Exception:
                args = {"_raw": payload}
        if not name:
            name = "tool"
        tool_index = self.next_tool_index
        self.next_tool_index += 1
        events.append(
            (
                "tool_call",
                {
                    "index": tool_index,
                    "id": f"call_{uuid.uuid4().hex}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                },
            )
        )

    def finish(self, events: List[tuple]) -> None:
        if self.buffer:
            self._handle_text(self.buffer, events)
            self.buffer = ""
        if self.mode in ("tool_json", "tool_text") and (self.tool_payload.strip() or self.tool_name):
            self._emit_tool_call(events)
            self.mode = None
            self.tool_name = ""
            self.tool_payload = ""


def _ensure_loaded() -> None:
    global _model, _tokenizer
    if _model is None or _tokenizer is None:
        _model, _tokenizer = load(MODEL_PATH, trust_remote_code=True)


def _build_prompt(req: ChatCompletionRequest) -> str:
    messages = []
    for m in req.messages:
        item = m.model_dump(exclude_none=True)
        if item.get("content") is None:
            item["content"] = ""
        for tool_call in item.get("tool_calls") or []:
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    function["arguments"] = json.loads(arguments)
                except (json.JSONDecodeError, TypeError):
                    function["arguments"] = {"_raw": arguments}
        messages.append(item)
    kwargs: Dict[str, Any] = {}
    if req.tools:
        kwargs["tools"] = req.tools
    if req.reasoning_effort is not None:
        kwargs["reasoning_effort"] = req.reasoning_effort
    return _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **kwargs
    )


def _make_sampler(req: ChatCompletionRequest):
    temp = 0.7 if req.temperature is None else float(req.temperature)
    top_p = 1.0 if req.top_p is None else float(req.top_p)
    sampler = make_sampler(temp=temp, top_p=top_p)
    if req.seed is not None:
        mx.random.seed(int(req.seed))
    return sampler


def _normalize_stop(stop: Any) -> List[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        return [stop]
    return [str(item) for item in stop]


def _earliest_stop_position(text: str, stops: List[str]) -> int:
    positions = [text.find(item) for item in stops if item]
    positions = [pos for pos in positions if pos >= 0]
    return min(positions) if positions else -1


def _safe_stop_prefix_len(text: str, stops: List[str]) -> int:
    keep = 0
    for stop in stops:
        for size in range(1, min(len(text), len(stop)) + 1):
            if text.endswith(stop[:size]) and size > keep:
                keep = size
    return len(text) - keep


def _prefill(cache: List[Any], tokens: List[int]) -> None:
    if not tokens:
        return
    arr = mx.array(tokens)
    step = 2048
    i = 0
    n = len(arr)
    while i < n:
        chunk = arr[i:i + step]
        _model(chunk[None], cache=cache)
        mx.eval([c.state for c in cache])
        i += step
    mx.eval([c.state for c in cache])


def _prepare_prompt_cache(prompt_tokens: List[int]):
    global _prompt_cache, _cached_tokens, _snapshot_cache, _snapshot_tokens
    prev_cached = len(_cached_tokens)
    raw_common = 0
    if _prompt_cache is not None and _cached_tokens:
        max_common = min(len(_cached_tokens), len(prompt_tokens))
        while raw_common < max_common and _cached_tokens[raw_common] == prompt_tokens[raw_common]:
            raw_common += 1
    common_len = raw_common
    if common_len == len(prompt_tokens) and common_len > 0:
        common_len = max(0, common_len - 1)

    can_trim = can_trim_prompt_cache(_prompt_cache) if _prompt_cache is not None else None

    # priority 1: reused_exact (strict prefix, no trim needed)
    if (_prompt_cache is not None and _cached_tokens
            and raw_common == len(_cached_tokens) and raw_common > 0
            and raw_common < len(prompt_tokens)):
        input_tokens = prompt_tokens[raw_common:]
        common_len = raw_common
        reused = True
        reason = "reused_exact"
    # priority 2: reused_snapshot
    elif (_snapshot_cache is not None and _snapshot_tokens
            and 0 < len(_snapshot_tokens) < len(prompt_tokens)
            and prompt_tokens[:len(_snapshot_tokens)] == _snapshot_tokens):
        _prompt_cache = copy.deepcopy(_snapshot_cache)
        _cached_tokens = list(_snapshot_tokens)
        common_len = len(_snapshot_tokens)
        input_tokens = prompt_tokens[common_len:]
        reused = True
        reason = "reused_snapshot"
    elif _prompt_cache is None or not _cached_tokens:
        _prompt_cache = make_prompt_cache(_model)
        _cached_tokens = []
        input_tokens = prompt_tokens
        common_len = 0
        reused = False
        reason = "reset_no_cache"
    elif raw_common == 0:
        _prompt_cache = make_prompt_cache(_model)
        _cached_tokens = []
        input_tokens = prompt_tokens
        common_len = 0
        reused = False
        reason = "reset_no_common_prefix"
    elif common_len > 0 and common_len < len(_cached_tokens):
        if can_trim:
            trim_prompt_cache(_prompt_cache, len(_cached_tokens) - common_len)
            _cached_tokens = _cached_tokens[:common_len]
            input_tokens = prompt_tokens[common_len:]
            reused = True
            reason = "reused_trimmed"
        else:
            _prompt_cache = make_prompt_cache(_model)
            _cached_tokens = []
            input_tokens = prompt_tokens
            common_len = 0
            reused = False
            reason = "reset_cannot_trim"
    else:
        input_tokens = prompt_tokens[common_len:]
        reused = True
        reason = "reused_exact"
    return {
        "cache": _prompt_cache,
        "input_tokens": input_tokens,
        "common_len": common_len,
        "reused": reused,
        "prev_cached": prev_cached,
        "raw_common": raw_common,
        "can_trim": can_trim,
        "reason": reason,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "model": MODEL_NAME}


@app.get("/v1/models")
def list_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": MODEL_NAME, "object": "model", "owned_by": "local"}],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    global _prompt_cache, _cached_tokens, _snapshot_cache, _snapshot_tokens
    try:
        _ensure_loaded()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    prompt = _build_prompt(req)
    sampler = _make_sampler(req)
    max_tokens = req.max_tokens if req.max_tokens is not None else 8192
    if max_tokens <= 0:
        max_tokens = 8192

    add_special_tokens = _tokenizer.bos_token is None or not prompt.startswith(_tokenizer.bos_token)
    prompt_tokens = _tokenizer.encode(prompt, add_special_tokens=add_special_tokens)

    stops = _normalize_stop(req.stop)

    if not req.stream:
        parser = TagParser()
        events: List[tuple] = []
        pending = ""
        stopped = False
        generated_tokens: List[int] = []
        completed = False
        with _generation_lock:
            try:
                _pc = _prepare_prompt_cache(prompt_tokens)
                cache = _pc["cache"]
                input_tokens = _pc["input_tokens"]
                common_len = _pc["common_len"]
                reused = _pc["reused"]
                reason = _pc["reason"]

                target_snap_len = len(prompt_tokens) - SNAPSHOT_TAIL_MARGIN
                if target_snap_len < 0:
                    target_snap_len = 0
                if target_snap_len > common_len:
                    _prefill(cache, prompt_tokens[common_len:target_snap_len])
                    _snapshot_cache = copy.deepcopy(cache)
                    _snapshot_tokens = list(prompt_tokens[:target_snap_len])
                    common_len = target_snap_len
                    input_tokens = prompt_tokens[common_len:]

                snap_len = len(_snapshot_tokens) if _snapshot_tokens else 0
                _debug_log(f"[prompt-cache] total={len(prompt_tokens)} prev_cached={_pc['prev_cached']} raw_common={_pc['raw_common']} cached={common_len} new={len(input_tokens)} reused={reused} can_trim={_pc['can_trim']} reason={reason} snap_len={snap_len}", flush=True)
                for resp in stream_generate(
                    _model, _tokenizer, prompt=input_tokens, max_tokens=max_tokens, sampler=sampler, prompt_cache=cache
                ):
                    generated_tokens.append(resp.token)
                    pending += resp.text
                    pos = _earliest_stop_position(pending, stops)
                    if pos >= 0:
                        if pos > 0:
                            events.extend(parser.feed(pending[:pos]))
                        pending = ""
                        stopped = True
                        break
                    safe = _safe_stop_prefix_len(pending, stops)
                    if safe > 0:
                        events.extend(parser.feed(pending[:safe]))
                        pending = pending[safe:]
                if pending and not stopped:
                    events.extend(parser.feed(pending))
                    pending = ""
                final: List[tuple] = []
                parser.finish(final)
                events.extend(final)
                _cached_tokens = prompt_tokens + generated_tokens
                completed = True
            finally:
                if not completed:
                    _prompt_cache = None
                    _cached_tokens = []

        reasoning = ""
        content = ""
        tool_calls: List[Dict[str, Any]] = []
        for kind, payload in events:
            if kind == "reasoning":
                reasoning += payload
            elif kind == "content":
                content += payload
            elif kind == "tool_call":
                tool_calls.append(payload)

        message: Dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            message["reasoning_content"] = reasoning
        if tool_calls:
            message["tool_calls"] = tool_calls

        if tool_calls and not stopped:
            finish_reason = "tool_calls"
        else:
            finish_reason = "stop"

        return JSONResponse(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": req.model or MODEL_NAME,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": finish_reason,
                    }
                ],
            }
        )

    def generate_stream():
        global _prompt_cache, _cached_tokens, _snapshot_cache, _snapshot_tokens
        parser = TagParser()
        chat_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        model_name = req.model or MODEL_NAME
        has_tool_calls = False
        stopped = False

        def sse(payload: Dict[str, Any]) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        yield sse(
            {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )

        pending = ""
        generated_tokens: List[int] = []
        with _generation_lock:
            completed = False
            try:
                _pc = _prepare_prompt_cache(prompt_tokens)
                cache = _pc["cache"]
                input_tokens = _pc["input_tokens"]
                common_len = _pc["common_len"]
                reused = _pc["reused"]
                reason = _pc["reason"]

                target_snap_len = len(prompt_tokens) - SNAPSHOT_TAIL_MARGIN
                if target_snap_len < 0:
                    target_snap_len = 0
                if target_snap_len > common_len:
                    _prefill(cache, prompt_tokens[common_len:target_snap_len])
                    _snapshot_cache = copy.deepcopy(cache)
                    _snapshot_tokens = list(prompt_tokens[:target_snap_len])
                    common_len = target_snap_len
                    input_tokens = prompt_tokens[common_len:]

                snap_len = len(_snapshot_tokens) if _snapshot_tokens else 0
                _debug_log(f"[prompt-cache] total={len(prompt_tokens)} prev_cached={_pc['prev_cached']} raw_common={_pc['raw_common']} cached={common_len} new={len(input_tokens)} reused={reused} can_trim={_pc['can_trim']} reason={reason} snap_len={snap_len}", flush=True)
                for resp in stream_generate(
                    _model, _tokenizer, prompt=input_tokens, max_tokens=max_tokens, sampler=sampler, prompt_cache=cache
                ):
                    generated_tokens.append(resp.token)
                    pending += resp.text
                    pos = _earliest_stop_position(pending, stops)
                    if pos >= 0:
                        if pos > 0:
                            for kind, payload in parser.feed(pending[:pos]):
                                if kind == "tool_call":
                                    has_tool_calls = True
                                    delta = {"tool_calls": [payload]}
                                elif kind == "reasoning":
                                    delta = {"reasoning_content": payload}
                                elif kind == "content":
                                    delta = {"content": payload}
                                else:
                                    continue
                                yield sse(
                                    {
                                        "id": chat_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                    }
                                )
                        pending = ""
                        stopped = True
                        break

                    safe = _safe_stop_prefix_len(pending, stops)
                    if safe > 0:
                        for kind, payload in parser.feed(pending[:safe]):
                            if kind == "tool_call":
                                has_tool_calls = True
                                delta = {"tool_calls": [payload]}
                            elif kind == "reasoning":
                                delta = {"reasoning_content": payload}
                            elif kind == "content":
                                delta = {"content": payload}
                            else:
                                continue
                            yield sse(
                                {
                                    "id": chat_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                }
                            )
                        pending = pending[safe:]

                if pending and not stopped:
                    for kind, payload in parser.feed(pending):
                        if kind == "tool_call":
                            has_tool_calls = True
                            delta = {"tool_calls": [payload]}
                        elif kind == "reasoning":
                            delta = {"reasoning_content": payload}
                        elif kind == "content":
                            delta = {"content": payload}
                        else:
                            continue
                        yield sse(
                            {
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                        )
                    pending = ""

                final_events: List[tuple] = []
                parser.finish(final_events)
                for kind, payload in final_events:
                    if kind == "tool_call":
                        has_tool_calls = True
                        delta = {"tool_calls": [payload]}
                    elif kind == "reasoning":
                        delta = {"reasoning_content": payload}
                    elif kind == "content":
                        delta = {"content": payload}
                    else:
                        continue
                    yield sse(
                        {
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                    )
                _cached_tokens = prompt_tokens + generated_tokens
                completed = True
            finally:
                if not completed:
                    _prompt_cache = None
                    _cached_tokens = []
        if has_tool_calls and not stopped:
            stream_finish_reason = "tool_calls"
        else:
            stream_finish_reason = "stop"

        yield sse(
            {
                "id": chat_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": stream_finish_reason}],
            }
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate_stream(), media_type="text/event-stream")
