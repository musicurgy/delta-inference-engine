"""POST /v1/completions - OpenAI's text completion: the prompt goes to the model as it is (no chat template, no
thinking, no tool calls) and the text it writes comes back.  Ollama's /api/generate with "raw" or "suffix" uses it too.

With a "suffix" the prompt is DeepSeek's fill-in-the-middle form, for a tokenizer that has its three markers; for any
other model a suffix is a ValueError (a 400)."""
from __future__ import annotations

import time
import uuid

from serve.frontend import Event

DEEPSEEK_BOS = "<｜begin▁of▁sentence｜>"
FIM_BEGIN, FIM_HOLE, FIM_END = "<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"


class RawParser:
    """frontend.OutputParser's shape for a reply that is only text: nothing in it is a tag, a call or thinking."""
    state, buf, pending, end_tokens = "content", "", (), None
    rescued = refused = unread = 0

    def feed(self, text: str) -> list[Event]:
        return [Event("content", text)] if text else []

    def finish(self, reason: str | None = None) -> list[Event]:
        return []


def one_token(tok, text: str) -> int | None:
    """The id of a control token's text, None where the tokenizer has no such token."""
    ids = tok.encode(text, parse_special=True)
    return int(ids[0]) if len(ids) == 1 else None


def fim_tokens(tok) -> tuple[int, int, int] | None:
    ids = tuple(one_token(tok, t) for t in (FIM_BEGIN, FIM_HOLE, FIM_END))
    return None if None in ids else ids


def check_request(req: dict) -> None:
    """A field whose answer this server cannot give is a 400 that names it, not a reply without it."""
    for key in ("n", "best_of"):
        if req.get(key) not in (None, 1):
            raise ValueError(f"{key}: this server writes one completion per request")
    if req.get("echo"):
        raise ValueError("echo is not supported: the answer holds only the new text")
    if req.get("logprobs") not in (None, False):
        raise ValueError("logprobs is not supported on /v1/completions")


def prompt_ids(req: dict, tok) -> list[int]:
    """The request's prompt as token ids: a string (the text of a control token in it is that token, as in vLLM and
    llama.cpp; the model's begin-of-text token is put in front), a list of token ids (used as they are), or either of
    them as the only entry of a list."""
    prompt, suffix = req.get("prompt"), req.get("suffix")
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], (str, list)):
        if len(prompt) > 1:
            raise ValueError("prompt: one prompt per request (send a request for each)")
        prompt = prompt[0]
    if suffix is not None and not isinstance(suffix, str):
        raise ValueError("suffix must be a string")
    bos = one_token(tok, DEEPSEEK_BOS)
    start = [] if bos is None else [bos]
    if suffix:
        fim = fim_tokens(tok)
        if fim is None:
            raise ValueError("suffix: this model has no fill-in-the-middle tokens, so it cannot write the text between "
                             "a prompt and a suffix")
        if not isinstance(prompt, str):
            raise ValueError("suffix needs a prompt that is a string")

        def plain(text):               # code that spells a marker (this file) stays text
            return tok.encode(text, plain=((0, len(text)),)) if text else []
        return [*start, fim[0], *plain(prompt), fim[1], *plain(suffix), fim[2]]
    if isinstance(prompt, str):
        ids = tok.encode(prompt, parse_special=True)
        return ids if ids[:1] == start else start + ids
    size = len(getattr(tok, "tokens", ()) or ())
    if not isinstance(prompt, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0
                                               and (not size or i < size) for i in prompt):
        raise ValueError("prompt must be a string or a list of token ids" + (f" (0 to {size - 1})" if size else ""))
    return list(prompt)


def chunks(svc, req: dict, ids: list[int], max_new: int, cancel):
    """The reply as OpenAI's text_completion chunks (None: a keep-alive); the last one carries the usage."""
    cid, created, model = "cmpl-" + uuid.uuid4().hex[:24], int(time.time()), svc.model_for(req)

    def chunk(text, finish=None):
        return {"id": cid, "object": "text_completion", "created": created, "model": model,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish}]}

    for kind, x in svc.run(ids, False, None, max_new, req, cancel, raw=True):
        if kind == "ping":
            yield None
        elif kind == "event":
            if x.text:
                yield chunk(x.text)
        else:
            last = chunk("", {"cancel": "stop"}.get(x["finish"], x["finish"]))
            last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": x["completion_tokens"],
                             "total_tokens": len(ids) + x["completion_tokens"],
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
            if x.get("timings"):
                last["timings"] = x["timings"]
            yield last


def collect(parts) -> dict:
    """The chunks as one text_completion object."""
    text, last = [], None
    for c in parts:
        if c is not None:
            text.append(c["choices"][0]["text"])
            last = c
    last["choices"][0]["text"] = "".join(text)
    return last
