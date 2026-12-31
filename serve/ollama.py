"""Ollama's API (docs.ollama.com/api) for apps that only speak it: GET /api/version, /api/tags, /api/ps and POST
/api/show, /api/chat, /api/generate.  A chat request becomes a Chat Completions request and runs on that route's path
(server.Handler._openai), a raw or suffix generate request a text completion; this module holds the two translations.

What has no meaning here is read and ignored: num_ctx and the other loading options (the context is the server's own),
and keep_alive, except on a request without a prompt, which is Ollama's way to load or unload the model."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import time

from serve.completions import fim_tokens

# The Ollama release whose API this follows.  Clients check it: VS Code's Copilot Chat wants 0.6.4 or newer.
VERSION = "0.12.6"
GET_PATHS = ("/api/version", "/api/tags", "/api/ps")
RUN_PATHS = ("/api/chat", "/api/generate")
PATHS = (*GET_PATHS, "/api/show", *RUN_PATHS)
NEVER = "2318-01-01T00:00:00Z"                    # Ollama's own expires_at for a model that stays loaded is as far off
SAMPLING = ("temperature", "top_k", "top_p", "min_p", "seed", "repeat_penalty", "repeat_last_n", "presence_penalty",
            "frequency_penalty", "route_bias")    # (server.check_request_sampling reads the two repeat_ names;
#                                                   route_bias: the DeepSeek-V4.1 server's, other models ignore it)


def error_body(obj) -> dict:
    """The server's error object -> Ollama's {"error": "<text>"}."""
    err = obj.get("error") if isinstance(obj, dict) else None
    return {"error": str(err.get("message") or err.get("type") or "error")} if isinstance(err, dict) else obj


def stamp(t: float | None = None) -> str:
    t = time.time() if t is None else t
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1e6):06d}Z"


# ------------------------------------------------------------------------------------------------ the model
def tagged(name: str) -> str:
    return name if ":" in name else name + ":latest"


def untagged(name: str) -> str:
    return name[:-len(":latest")] if name.endswith(":latest") else name


def family(svc) -> str:
    m = re.match(r"[a-z]+", svc.model.lower())
    return m.group(0) if m else "delta"


def capabilities(svc) -> list[str]:
    return ["completion", "tools", "thinking", *(["vision"] if svc.vision is not None else []),
            *(["insert"] if fim_tokens(svc.tok) else [])]


def _entry(svc, name: str, size: int) -> dict:
    """The fields /api/tags and /api/ps share.  The digest only names the model (it is not the file's hash)."""
    return {"name": tagged(name), "model": tagged(name), "size": size,
            "digest": hashlib.sha256(name.encode()).hexdigest(),
            "details": {"parent_model": "", "format": "gguf", "family": family(svc), "families": [family(svc)],
                        "parameter_size": "", "quantization_level": ""}}


def tags(svc, started: float, size: int) -> dict:
    return {"models": [{**_entry(svc, n, size), "modified_at": stamp(started), "capabilities": capabilities(svc)}
                       for n in svc.model_names()]}


def ps(svc, size: int) -> dict:
    """The model while it is loaded.  How much of it is in VRAM is not known here: size_vram is 0."""
    if not svc.loaded():
        return {"models": []}
    until = stamp((svc.last_request_at or time.time()) + svc.idle_unload_s) if svc.idle_unload_s else NEVER
    return {"models": [{**_entry(svc, svc.model, size), "expires_at": until, "size_vram": 0,
                        "context_length": svc.reported_ctx()}]}


def show(svc, req: dict, started: float, levels: list[str]) -> dict | None:
    """None: a model this server does not have (Ollama's 404)."""
    name = req.get("model") or req.get("name")
    if not isinstance(name, str):
        raise ValueError("model is required")
    if untagged(name) not in svc.model_names():
        return None
    arch, ctx = family(svc), svc.reported_ctx()
    default = svc.effort_default()
    default = False if default == "none" else default if default in levels else "high"
    return {"modelfile": "", "parameters": "", "template": svc.template.source, "modified_at": stamp(started),
            "details": _entry(svc, svc.model, 0)["details"], "capabilities": capabilities(svc),
            "thinking": {"values": [False, *levels], "default": default},
            "model_info": {"general.architecture": arch,
                           "general.basename": getattr(svc, "display_name", None) or svc.model,
                           **({f"{arch}.context_length": ctx} if ctx else {})}}     # (0: not started yet)


# ------------------------------------------------------------------------------------------------ requests
def load_or_unload(req: dict) -> str | None:
    """A request with nothing to answer: "unload" with keep_alive 0, else "load"; None for a real request."""
    if req.get("messages") or req.get("prompt") or req.get("suffix") or req.get("images"):
        return None
    return "unload" if re.fullmatch(r"0+(\.0*)?(ms|s|m|h)?", str(req.get("keep_alive"))) else "load"


def _common(req: dict) -> dict:
    """model, stream and the options, under the names the OpenAI routes read."""
    model, options = req.get("model"), req.get("options")
    if options is not None and not isinstance(options, dict):
        raise ValueError("options must be an object")
    options = options or {}
    out = {k: options[k] for k in SAMPLING if options.get(k) is not None}
    for k in ("top_k", "seed", "repeat_last_n"):
        if isinstance(out.get(k), float) and out[k].is_integer():
            out[k] = int(out[k])                          # JSON from a client whose only number type is a float
    stop = options.get("stop")
    if stop is not None:                                  # (stop_sequences: Ollama has no limit of four)
        out["stop_sequences"] = [stop] if isinstance(stop, str) else stop
    return {"model": untagged(model) if isinstance(model, str) else None, "max_tokens": options.get("num_predict"),
            "stream": req.get("stream") is not False, **out}


def _picture(data) -> dict:
    """An entry of `images`: base64, as a data: URL - never a path or an address, whatever it says."""
    if isinstance(data, str) and data.startswith("data:"):
        data = data.partition(",")[2]
    try:
        if not isinstance(data, str) or not base64.b64decode(data, validate=True):
            raise ValueError
    except ValueError:                                    # (binascii.Error is one)
        raise ValueError("images: each picture must be base64") from None
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}}   # (its real type is in the bytes)


def _content(text, images):
    if text is not None and not isinstance(text, str):
        raise ValueError("content must be a string")
    if not images:
        return text or ""
    if not isinstance(images, list):
        raise ValueError("images must be a list")
    return [*([{"type": "text", "text": text}] if text else []), *map(_picture, images)]


def _message(m) -> dict:
    if not isinstance(m, dict):
        raise ValueError("messages must be a list of objects")
    out = {"role": str(m.get("role") or "").lower(), "content": _content(m.get("content"), m.get("images"))}
    if m.get("thinking"):
        out["reasoning_content"] = m["thinking"]
    for k in ("tool_calls", "tool_call_id"):              # a call's arguments are an object here: read as they are
        if m.get(k):
            out[k] = m[k]
    return out


def _think(value, default, levels: list[str]) -> dict:
    """`think`: false, true, a level, or nothing (the server's default level; a level the model lacks counts as that)."""
    if value is False or value == "none":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if value in levels:
        return {"reasoning_effort": value}
    if value is not None and default == "none":           # asked for, on a server whose default is off
        return {"chat_template_kwargs": {"enable_thinking": True}}
    return {}


def _format(value) -> dict:
    if value in (None, ""):
        return {}
    if value == "json":
        return {"response_format": {"type": "json_object"}}
    if isinstance(value, dict):
        return {"response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": value}}}
    raise ValueError("format must be \"json\" or a JSON schema")


def chat_request(req: dict, default, levels: list[str]) -> dict:
    """/api/chat, or /api/generate with the model's chat template -> a Chat Completions request."""
    if "messages" in req:
        if not isinstance(req["messages"], list):
            raise ValueError("messages must be a list of objects")
        messages = [_message(m) for m in req["messages"]]
    else:
        messages = [{"role": "system", "content": _content(req["system"], None)}] if req.get("system") else []
        messages.append({"role": "user", "content": _content(req.get("prompt"), req.get("images"))})
    return {**_common(req), "messages": messages, **({"tools": req["tools"]} if req.get("tools") else {}),
            **_think(req.get("think"), default, levels), **_format(req.get("format"))}


def is_completion(req: dict) -> bool:
    return bool(req.get("raw") or req.get("suffix"))


def completion_request(req: dict) -> dict:
    """/api/generate with "raw" (no template) or a "suffix" -> a text completion request."""
    for k in ("images", "format"):
        if req.get(k):
            raise ValueError(f"{k} is not supported with \"raw\" or \"suffix\"")
    return {**_common(req), "prompt": req.get("prompt") or "", "suffix": req.get("suffix")}


# ------------------------------------------------------------------------------------------------ answers
def head(kind: str, model, **fields) -> dict:
    """One answer object: `fields` are content, thinking and tool_calls."""
    out = {"model": model, "created_at": stamp()}
    if kind == "/api/chat":
        out["message"] = {"role": "assistant", "content": "", **fields}
    else:
        out["response"] = fields.pop("content", "")
        out.update(fields)
    return {**out, "done": False}


def loaded(kind: str, model, what: str) -> dict:
    return {**head(kind, model), "done": True, "done_reason": what}


def _calls(pieces: dict, whole: bool) -> list[dict]:
    """The streamed pieces of the tool calls -> Ollama's form (arguments: an object).  `whole`: the reply did not end
    inside one; else the calls that are complete."""
    out = []
    for i in sorted(pieces):
        cid, name, text = pieces[i]
        try:
            args = json.loads("".join(text) or "{}")
        except ValueError:
            if whole:
                args = {"arguments": "".join(text)}
            else:
                continue
        out.append({"id": cid, "function": {"index": len(out), "name": name, "arguments": args}})
    return out


def answers(kind: str, model, chunks, started: float, quiet_s: float):
    """Chat Completions or text completion chunks -> Ollama's stream of objects, the last with "done": true.  A
    keep-alive is an object with no text (NDJSON has no comments), and so is a tool call being written: Ollama sends a
    call whole, so a long one would otherwise leave the stream silent (`quiet_s`)."""
    calls: dict = {}
    first, sent = None, time.perf_counter()
    for c in chunks:
        if c is None:
            yield head(kind, model)
            sent = time.perf_counter()
            continue
        choice = c["choices"][0]
        delta = choice.get("delta") or {"content": choice.get("text")}
        fields = {k: delta[f] for k, f in (("content", "content"), ("thinking", "reasoning_content")) if delta.get(f)}
        for tc in delta.get("tool_calls") or ():
            cur = calls.setdefault(tc["index"], [tc.get("id"), "", []])
            cur[1] += tc["function"].get("name") or ""
            cur[2].append(tc["function"].get("arguments") or "")
        if first is None and (fields or calls):
            first = time.perf_counter()
        if fields or calls and time.perf_counter() - sent >= quiet_s:
            yield head(kind, model, **fields)
            sent = time.perf_counter()
        if choice.get("finish_reason"):
            done = _calls(calls, choice["finish_reason"] == "tool_calls")
            if done:
                yield head(kind, model, tool_calls=done)
            yield {**head(kind, model), "done": True,
                   "done_reason": "length" if choice["finish_reason"] == "length" else "stop",
                   **_durations(c, started, first or time.perf_counter()),
                   **{k: c[k] for k in ("strata_format", "strata_thinking_budget", "strata_answer_loop") if c.get(k)}}


def _durations(c: dict, started: float, first: float) -> dict:
    """Token counts and times (nanoseconds): the engine's own where it said them, else this request's clock."""
    now, usage, t = time.perf_counter(), c["usage"], c.get("timings") or {}
    read, wrote = t.get("prompt_ms"), t.get("predicted_ms")
    return {"total_duration": int((now - started) * 1e9), "load_duration": 0,
            "prompt_eval_count": usage["prompt_tokens"],
            "prompt_eval_cached_count": usage["prompt_tokens_details"]["cached_tokens"],
            "prompt_eval_duration": int(read * 1e6 if read else (first - started) * 1e9),
            "eval_count": usage["completion_tokens"],
            "eval_duration": max(1, int(wrote * 1e6 if wrote else (now - first) * 1e9))}   # (clients divide by it)


def collect(kind: str, items) -> dict:
    """The stream as one object ("stream": false)."""
    text, last = {"content": [], "thinking": []}, None
    calls = []
    for last in items:
        part = last["message"] if kind == "/api/chat" else {**last, "content": last["response"]}
        for k, v in text.items():
            v.append(part.get(k) or "")
        calls += part.get("tool_calls") or []
    whole = head(kind, last["model"], **{k: "".join(v) for k, v in text.items() if k == "content" or any(v)},
                 **({"tool_calls": calls} if calls else {}))
    return {**last, **whole, "done": True}
