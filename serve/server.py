"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine strata --config strata.json --port 8080   (the real engine, resident)

Endpoints: POST /v1/chat/completions (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), POST /v1/completions (OpenAI text completion, serve/completions.py), Ollama's /api/chat, /api/generate, /api/show, /api/tags, /api/ps and /api/version (serve/ollama.py), GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Image generation (optional, when the config has an "images" section): POST /v1/images/generations (OpenAI's shape,
plus seed and steps) runs stable-diffusion.cpp's sd-cli for Qwen-Image-2.1-Turbo, one job at a time on the GPU the
text engine uses (serve/images.py).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `strata-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP (agents like omp send it) is converted to PNG first with
Pillow.  Other formats are refused (0.94: PICTURE_FORMATS).
Requests whose prompt plus max tokens exceed the engine's context are REJECTED with 400, never truncated.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `strata --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import os as _os
import sys as _sys
if _os.name == "nt":   # 0.95 (Niko1221/Strata 6f6099fe6): Python 3.12+'s platform asks WMI through _wmi, whose late worker
    _sys.modules.setdefault("_wmi", None)   # thread can crash the process (0xC0000005) when WMI refuses the account;
                                            # platform then answers from the registry, `ver` and the environment
import argparse
import contextlib
import collections
import base64
import hashlib
import hmac
import codecs
import io
import ctypes
import json
import math
import os
import queue
import re
import secrets
import select
import signal
import socket
import socketserver
import statistics
import struct
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve.frontend import (THINK_END, ChatTemplate, Event, OutputParser, anthropic_request,  # noqa: E402
                            anthropic_to_messages, api_names, check_named_tool, forced_call, image_details_of, images_of,
                            literal_tags, llama_budget,
                            mark_think_literals, openai_to_messages, require_messages, tool_choice_of,
                            unmark_think_literals)
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402
from serve import runconfig  # noqa: E402
from serve import logit_bias as bias_api  # noqa: E402
from serve.winjob import start_contained  # noqa: E402
from serve import json_grammar as grammar_api  # noqa: E402
from serve import penalties as penalty_api  # noqa: E402
from serve.answer_loop import AnswerLoop  # noqa: E402
from serve.structured import (DIRECTIVE_POSITIONS, StructuredOutputError, anthropic_format,  # noqa: E402
                              prepare_format, strict_checked, strict_tool_validators, validated_json)
from serve import responses as responses_api  # noqa: E402
from serve import completions as completions_api  # noqa: E402  (/v1/completions)
from serve import ollama as ollama_api  # noqa: E402  (Ollama's /api/...)
from serve.responses import ResponsesError, error_body as responses_error_body  # noqa: E402
from serve.voice import VoiceServer, start_lazy_voice  # noqa: E402  local: the voice sidecar (ASR/TTS)
from serve import documents  # noqa: E402  PDF / Office / text documents -> prompt text
from serve import limits  # noqa: E402  ends work whose client has left
from serve import netguard  # noqa: E402  (0.94: picture / web fetches check the address they connected to)
from serve import images as images_api  # noqa: E402
from serve import loadstate  # noqa: E402  the loading screen and Pause / Resume (GET /health)
from serve import helpers as helper_calls  # noqa: E402
from serve.helpers import MainFirst  # noqa: E402
from serve import server_tools as server_tools_api  # noqa: E402
from serve.reasoning_memory import ReasoningMemory  # noqa: E402
from serve import picture_files  # noqa: E402
from serve import quietlog  # noqa: E402
from serve import toolsearch  # noqa: E402,F401  (registers the tool search server tools)
from serve import websearch  # noqa: E402  (registers web search / fetch; off until "web_tools" configures them)
from serve import embeddings as embeddings_api  # noqa: E402  (0.94: /v1/embeddings, /v1/rerank sidecars)
from serve import response_store as store_api  # noqa: E402  (0.94: stored Responses, from Project Maya)
from serve.response_store import ResponseStore, StoreBusy  # noqa: E402
from serve.response_jobs import BackgroundJobs, JobError  # noqa: E402
from serve import loop_guard  # noqa: E402  (0.94: a note when an agent repeats one tool call)
from serve import timing  # noqa: E402  (0.94, opt-in: where a request's time goes outside the engine)

IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"


def popen(what: str, args: list, **kw):
    """#735: subprocess.Popen, but Windows' refusal to start a program (WinError 4551, or 1260 when a policy blocks it:
    Smart App Control on a clean Windows 11 blocks an exe that is not signed) is said in words instead of a bare
    OSError.  On Windows the child is in the kill-on-close job before it runs (serve/winjob.py): it ends with the
    server, however the server ends."""
    try:
        return start_contained(args, **kw)
    except OSError as e:
        if getattr(e, "winerror", None) in (4551, 1260):
            raise OSError(f"Windows blocked {what} ({args[0]}): Smart App Control, or an application-control policy, does "
                          "not let a program that is not signed run. Turn Smart App Control off (Windows Security > App "
                          "& browser control > Smart App Control settings), or - for the image encoder only - run setup "
                          "with --vision no (see docs/TROUBLESHOOTING.md)") from e
        raise


def listen_problem(host: str, port: int, e: OSError) -> str:
    """#769: why the server cannot listen.  Only an address that is taken says "already in use"; anything else (a port
    Windows keeps reserved, an address this PC does not have, no permission) says what the OS said."""
    import errno
    code = getattr(e, "winerror", None) or e.errno
    if code in (errno.EADDRINUSE, 10048):
        return (f"port {port} is already in use - is Strata (or another server) already running? "
                f"Close it, or start this one with a different --port")
    what = e.strerror or str(e)
    if code in (10013, errno.EACCES):
        hint = ("Windows may keep this port for itself (see `netsh int ipv4 show excludedportrange protocol=tcp`) "
                "or a firewall rule forbids it: start this one with a different --port")
    elif code in (10049, errno.EADDRNOTAVAIL):
        hint = f"{host} is not an address of this PC: check \"host\" in the model's strata-<model>.json or --host"
    else:
        hint = "check --host and --port"
    return f"cannot listen on {host}:{port}: {what} [{code}]. {hint}"


def combined_embeddings_path(vision_dir: Path, nbytes: int) -> Path:
    """#874: where one request's combined image-embeddings file goes.  Every request with images rewrites it (it is
    deleted after the request), which on a disk is steady heavy writing: on Linux it goes to /dev/shm when that has
    room (the engine reads it back at once), on Windows the file is opened short-lived (the cache is not forced out
    to the drive).  Anywhere else, or when /dev/shm is too small (Docker's default is 64 MB), it stays in the encoder's
    own directory, as before."""
    name = f"req-{uuid.uuid4().hex[:12]}.sve"
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.is_dir() and os.access(shm, os.W_OK):
        try:
            if shutil.disk_usage(shm).free > 2 * nbytes + (16 << 20):
                return shm / f"strata-vision-{os.getpid()}-{name}"
        except OSError:
            pass
    return Path(vision_dir) / name


def write_temporary(path: Path, parts: list) -> None:
    """#874: write `parts` (files) one after the other into `path`; on Windows with FILE_ATTRIBUTE_TEMPORARY
    (os.O_SHORT_LIVED), so the file normally never reaches the drive before it is deleted."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0) | getattr(os, "O_SHORT_LIVED", 0)
    with os.fdopen(os.open(path, flags, 0o600), "wb") as f:
        for part in parts:
            f.write(Path(part).read_bytes())
# #458: the trailing effort turn ("effort_position": "end"); low is the template's own sentence, medium (which the
# template says nothing for: no xhigh sentence is medium there) says it, since the xhigh one stays at the top
EFFORT_TURN = "<|im_start|>system\n{}<|im_end|>\n"
EFFORT_TEXT = {"low": "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
                      "conclusion without unnecessary elaboration.",
               "medium": "Reasoning effort is set to medium. Think as much as the task needs, without unnecessary "
                         "elaboration.",
               # the template's own xhigh sentence (chat_template.jinja), which #728's recovery swaps for the low one
               "xhigh": "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
                        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
                        "clarity in the final answer."}
VISION_START = "<|vision_start|>"
# #606: a reply that repeats one token this many times in a row is ended there ("length"): a model in a loop, or a
# broken state that answers one token forever (an issue saw 36,689 tokens of "!"). The config's "repeat_stop_tokens"
# sets it; 0 turns it off.
REPEAT_STOP_TOKENS = 256
# 11-15 (MiaAI-Lab's loop_abort): a reply whose last tokens are one block of LOOP_STOP_MIN..LOOP_STOP_MAX tokens
# repeated LOOP_STOP_REPEATS times, token for token, is a content loop (a paragraph or a list item written over and
# over - low-bit quants do it, and with no max_tokens it runs to the end of the context).  Ended as "length", as #606.
# Checked every LOOP_STOP_EVERY tokens.  Opt-in like #728's passage handling (the shipped configs leave passage-loop
# handling off): the config's "loop_stop_repeats" (e.g. 8) turns it on; 0, the default, leaves it off.
LOOP_STOP_REPEATS, LOOP_STOP_MIN, LOOP_STOP_MAX, LOOP_STOP_EVERY = 0, 32, 256, 16
LOOP_STOP_SUGGESTED = 8          # the count to use when turning it on (8 verbatim repeats: >= 256 tokens of one passage)
# 11-15 (owner): a request without max_tokens (or a non-positive one, as some clients send -1) gets at most this many
# output tokens instead of the rest of the context - a reply in a loop, or a thinking run that never closes, stops
# after ~60K tokens rather than running for hours.  The config's "default_max_tokens" sets it; 0 = the rest of the
# context.
DEFAULT_MAX_TOKENS = 61440

# (STRATA_SHARED_PREFIX=1, the DeepSeek-V4.1 server sets this): each request tells the engine where its
# prompt's leading system + tools block ends (`sys_end=<tokens>`, Service.system_end); the engine keeps a restore point
# there that other conversations with the same block resume from.  False (the default) = the key is never sent.
SHARED_PREFIX = False

# 1.0: six of a request's "strata_tune" settings (LIVE_KNOB_KEYS) stay in the DeepSeek-V4.1 engine after the request, for
# everybody's next ones, until a request changes them again.  They are for A/B tests on a server of one's own: the config's
# "live_engine_knobs": true or STRATA_LIVE_KNOBS=1 lets requests set them.  The other strata_tune settings end with the request.
LIVE_KNOBS = False
LIVE_KNOB_KEYS = ("d3_spec", "d3_spec_ahead", "d3_pf", "pf_p", "bias_refresh", "bias_top")
_live_knobs_said = False


def live_knobs(cfg: dict, env) -> bool:
    return cfg.get("live_engine_knobs") is True or str(env.get("STRATA_LIVE_KNOBS") or "").strip() == "1"


def _say_live_knobs(names) -> None:
    global _live_knobs_said
    if not _live_knobs_said:
        _live_knobs_said = True
        print(f"[strata] a request's strata_tune names {', '.join(names)}: not used, because the engine would keep it for every "
              "later request (\"live_engine_knobs\": true in the config or STRATA_LIVE_KNOBS=1 allows it; said once)",
              flush=True)


def periodic_tail(ids, repeats: int, lo: int = LOOP_STOP_MIN, hi: int = LOOP_STOP_MAX) -> int:
    """The period p (lo..hi) when the last p * repeats ids are one block of p ids repeated, else 0.  Only a PASSAGE
    counts: a tail whose smallest period is under `lo` (one token or a few repeated - "xyxy...") is #606's business,
    with its own switch (repeat_stop_tokens 0 turns that off; this must not override it)."""
    n = len(ids)
    if repeats < 2:
        return 0
    for p in range(lo, min(hi, n // repeats) + 1):
        if ids[-1] != ids[-1 - p]:
            continue
        tail = ids[-p * repeats:]
        if tail[p:] == tail[:-p]:
            if any(p % q == 0 and tail[q:] == tail[:-q] for q in range(1, lo)):
                return 0                 # a short loop (smallest period < lo): every longer period is a multiple of it
            return p
    return 0
ANSWER_RESERVE_MIN = 512      # #984: the tokens kept for the answer when a thinking budget is cut down to fit max_tokens
# 0.95 (Strata 7ffd66628): other providers' names for reasoning_budget_tokens, read in this order after it
BUDGET_ALIASES = ("thinking_token_budget", "thinking_budget", "thinking_budget_tokens")
# 1.0: what a reply says about itself beside its text (Service.run's "notes"): the last stream chunk or event, and the whole reply
REPLY_NOTES = ("strata_thinking_budget", "strata_answer_loop")
# #123: what closes the thinking when it reaches reasoning_budget_tokens (the model's own end-of-thinking tag after it)
# #1053 (opt-in "reasoning_close_retry": true): a reply that ends on its stop token still inside <think>, with no answer
# and no call, is continued once with the thinking closed (the same way the budget's wrap-up closes it)
REASONING_CLOSE = "\n</think>\n\n"
WRAP_WAIT = 16                # the tokens past the budget the wrap-up may wait for a cut that reads back the same (_clean_cut)
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
# #728: opt-in handling of reasoning that repeats whole passages (which the single-token guard above cannot see).
# "reasoning_loop_recovery": "stop" ends the reply there; "recover" (or true) goes on from the same output with the
# low-effort instruction in place of the xhigh one.  Both off by default.
HIGH_EFFORT = EFFORT_TEXT["xhigh"]
LOW_EFFORT = EFFORT_TEXT["low"]
LOOP_CHECK_EVERY = 512           # output tokens between two looks at the reasoning (at a clean parser boundary)
LOOP_COVERAGE = 0.25             # the share of the last 2,000 words inside 12-word passages seen three times
LOOP_HISTORY_WORDS = 30000       # how far back the passages are counted (bounds the cost of a look)
LOOP_TAIL_CHARS = 2048           # chars at the end of the reasoning also checked for a short period (#1753)
LOOP_TAIL_PERIOD = 64            # a period at most this long in that tail reads as a fully repeated window
# "reasoning_loop_recovery": "answer" closes the thinking (REASONING_WRAP_UP, as its token budget does) and the model answers.
# Only for a passage repeated word for word up to the last token: at least LOOP_ANSWER_COPIES copies in a row and
# LOOP_ANSWER_TOKENS tokens, among the last LOOP_ANSWER_WINDOW.  (Counted on saved replies: docs/DETAILS.md)
LOOP_ANSWER_TOKENS, LOOP_ANSWER_COPIES, LOOP_ANSWER_WINDOW = 512, 4, 8192
LOOP_ANSWER_WAIT = 64            # one token repeated (repeat_stop_tokens): how long the close may wait for a clean cut


def budget_note(req, asked, applied: int, room: int):
    """1.0: "strata_thinking_budget" for a request that named a thinking budget itself (not the config's) and gets less."""
    named = isinstance(req, dict) and (any(req.get(k) is not None for k in ("reasoning_budget_tokens", *BUDGET_ALIASES))
                                       or llama_budget(req.get("reasoning_budget")) is not None)
    if not named or applied >= asked:
        return None
    return {"asked": asked, "applied": applied,
            "reason": f"part of the reply's {room} tokens (max_tokens, or the room left in the context) is kept for the answer; "
                      f"the whole budget needs {max(-(-4 * asked // 3), asked + ANSWER_RESERVE_MIN)}"}


def repeating_tail(ids, tokens: int, copies: int) -> int:
    """The length p of a passage whose copies fill the end of `ids`, token for token: at least `copies` of them in a row and
    `tokens` tokens; else 0.  The last copy may be a part of one.  Linear in the length of `ids`: for every length of tail
    the prefix function of the reversed ids gives its shortest period."""
    r = ids[::-1]
    same, k = [0] * len(r), 0
    for i in range(1, len(r)):
        while k and r[i] != r[k]:
            k = same[k - 1]
        if r[i] == r[k]:
            k += 1
        same[i] = k
        p = i + 1 - k
        if i + 1 >= tokens and i + 1 >= copies * p:
            return p
    return 0


def renamed_env(name: str, old: str, default: str = "") -> str:
    """A switch read under its descriptive name, else under the name it had in the 0.95 release candidates (kept as
    an alias so saved settings keep working; the new name wins when both are set)."""
    v = os.environ.get(name)
    return os.environ.get(old, default) if v is None else v


def seed_switch_on() -> bool:
    """STRATA_SERVE_SEED=1 (old name STRATA_P3_SERVER_SEED): a sampled request with no seed gets a fresh random one.
    Unset or 0 (the server's default) = the old behaviour: no seed sent, the engine's generator (seeded once at its
    start with --seed 1) goes on from the previous draws, so a fresh start writes the same sampled replies as 0.94.
    Start DeepSeek.bat sets 0 with an 'if not defined' line (a user's 'set ...=1' wins)."""
    return renamed_env("STRATA_SERVE_SEED", "STRATA_P3_SERVER_SEED", "0").strip() not in ("", "0", "off", "false", "no")


def with_request_seed(sampling):
    """Idea from Keisawaakira Xolotl 32f64c38, re-implemented: the engine seeds its generator
    once at its start (--seed 1) and is re-seeded only by a request's seed, and OpenAI / Anthropic clients send none -
    so the first sampled reply after every start was the same reply, however often it was asked.  A SAMPLED request
    (temperature > 0 after the config's and the shared defaults are merged) with no seed (absent, null or <= 0, also
    not in the config's sampling.seed or the shared settings) gets a new one, 1..2^31-1, printed so "seed": N repeats
    the reply.  A seed from the request, the config or the shared settings still wins.  A greedy request is left as it
    was (no seed key: its engine command line stays byte-identical), so greedy runs (temperature 0) are exactly as
    before whether or not the switch is on.  Called once per request (_run), so every
    pass of it - a budget's wrap-up, a loop recovery - uses the same seed."""
    given = sampling or {}
    seed = given.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool) and seed > 0:
        return sampling                 # unchanged (the same object)
    t = given.get("temperature")
    if not (isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) > 0.0) or not seed_switch_on():
        return sampling
    sampling = {**given, "seed": secrets.randbelow(2 ** 31 - 1) + 1}
    print(f"[strata] seed {sampling['seed']} (random; send \"seed\": {sampling['seed']} to repeat this reply)",
          flush=True)
    return sampling


def resumed_sampling(sampling, n: int):
    """Turn-taking: the settings an answer paused after `n` tokens goes on with.  The engine starts its random draws anew
    from a request's seed, so the same seed would repeat the first turn's draws: a new one, made from both."""
    seed = (sampling or {}).get("seed")
    if not seed:
        return sampling
    return {**sampling, "seed": (int(seed) * 1_000_003 + n) % (2 ** 31 - 1) + 1}


# The numbers-normalised sentence-shape signal, after FLE Link's loop guard (sirfyyn/flelink,
# MIT, crates/flelink-api/src/loopguard.rs `sentences` / `shape` / `soft_repeats` at 5b46f56; found in 90efd55 on an
# ISTA IQ2_XXS greedy answer whose thinking repeated one sentence with new numbers for 16,000 tokens).  Re-implemented
# with their thresholds.  Off by default; STRATA_SERVE_LOOP_SHAPE=1 (old name STRATA_P3_SERVER_LOOP_SHAPE) turns it on (it only adds to the opt-in
# "reasoning_loop_recovery", which the shipped configs leave off).  Why off: replayed every ~2,000 chars on the 855
# DeepSeek bake-off reasoning traces of 4,000+ chars, it fired on 13; on 9 of them the 12-word count never reached
# 25 %, and 8 of those 9 answers were correct (row-by-row table checks, difference lists, interval lists - ordinary
# enumeration has the same shape with new numbers).  A gate on some 12-word coverage does not separate them: the
# false fires had 0-5 % coverage, the one real loop it alone caught 0 %.
SHAPE_WINDOW = 4000              # chars at the end of the reasoning split into sentences
SHAPE_MIN_SENTENCES = 24         # sentences of at least SHAPE_MIN_CHARS needed to judge
SHAPE_MIN_CHARS = 25
SHAPE_MIN_COUNT = 14             # the commonest shape at least this many times ...
SHAPE_MIN_SHARE = 0.4            # ... and at least this share of the sentences
_SHAPE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")
_SHAPE_NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
_SHAPE_SPACE = re.compile(r"\s+")


def loop_shape_switch_on() -> bool:
    return renamed_env("STRATA_SERVE_LOOP_SHAPE", "STRATA_P3_SERVER_LOOP_SHAPE", "0").strip() not in ("", "0", "off", "false", "no")


def sentence_shape(s: str) -> str:
    """A sentence with every number (-12, 3.5) turned into '#' and every run of whitespace into one space."""
    return _SHAPE_SPACE.sub(" ", _SHAPE_NUMBER.sub("#", s))


def sentence_shape_loop(text: str) -> bool:
    """True when the last SHAPE_WINDOW chars hold >= SHAPE_MIN_SENTENCES sentences of >= SHAPE_MIN_CHARS chars (split
    after . ! ? ; followed by whitespace, or at newlines) and their commonest numbers-normalised shape makes up
    >= SHAPE_MIN_COUNT of them and >= SHAPE_MIN_SHARE of all."""
    parts = [p.strip() for p in _SHAPE_SPLIT.split(text[-SHAPE_WINDOW:])]
    parts = [p for p in parts if len(p) >= SHAPE_MIN_CHARS]
    if len(parts) < SHAPE_MIN_SENTENCES:
        return False
    top = collections.Counter(sentence_shape(p) for p in parts).most_common(1)[0][1]
    return top >= SHAPE_MIN_COUNT and top / len(parts) >= SHAPE_MIN_SHARE


def reasoning_repeat_coverage(text):
    """Coverage of recent words by 12-word passages seen at least three times.

    Only reasoning is supplied. The history (the last LOOP_HISTORY_WORDS words) detects repeated verification passes
    separated by long code drafts; the recent window excludes old repetitions.  #1753: a loop can also be one long
    word (a 24k-digit string cycling an 11-digit pattern): the word split makes it a single word and no word count
    grows, and #606's token run never grows either (the tokenizer has no multi-digit tokens), so before the word
    count the last LOOP_TAIL_CHARS chars are checked for a period of at most LOOP_TAIL_PERIOD, and a periodic tail
    reads as full coverage: it is all of the recent output, repeated.
    """
    tail = text[-LOOP_TAIL_CHARS:].lower()
    if len(tail) == LOOP_TAIL_CHARS and any(tail[p:] == tail[:-p] for p in range(1, LOOP_TAIL_PERIOD + 1)):
        return 1.0
    if loop_shape_switch_on() and sentence_shape_loop(text):
        return 1.0                      # opt-in: sentences that differ only in their numbers (the 12-word count misses them)
    words = re.findall(r"\w+|[^\w\s]", text.lower())[-LOOP_HISTORY_WORDS:]
    width, window = 12, 2000
    if len(words) < window:
        return 0.0
    grams = [tuple(words[i:i + width]) for i in range(len(words) - width + 1)]
    counts = collections.Counter(grams)
    start = max(0, len(words) - window)
    covered = set()
    for i in range(start, len(grams)):
        if counts[grams[i]] >= 3:
            covered.update(range(i, i + width))
    return len(covered) / (len(words) - start)


def focused_recovery_prompt(tok, ids, generated):
    """The prompt's ids with the xhigh effort sentence of the first system message replaced by the low one, then
    every token generated so far.  A splice of token ids: the prompt is never decoded and encoded again, so a literal
    `</think>` or vision marker in it (#537, #554) stays what it was.  None when the sentence is not there as whole
    tokens in the first system message (a user's text never counts).  No answer or end-of-thinking is inserted."""
    end = tok.encode(IM_END, parse_special=True)
    if len(end) != 1 or end[0] not in ids:
        return None
    head = ids[:ids.index(end[0])]
    if not tok.decode(head).startswith("<|im_start|>system\n"):
        return None
    old, new = tok.encode(HIGH_EFFORT, parse_special=False), tok.encode(LOW_EFFORT, parse_special=False)
    for i in range(len(head) - len(old) + 1):
        if head[i:i + len(old)] == old:
            return ids[:i] + new + ids[i + len(old):] + list(generated)
    return None


LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")
QUEUE_BEAT_S = 10.0         # a request waiting for the single turn sends a keep-alive this often (#1619)
KEEPALIVE_S = 10.0          # a held-back tool argument leaves the stream quiet: ping at least this often
QUEUE_RETRY_S = 10          # the Retry-After of a request refused by "queue_limit"
# Turn-taking (Service.turn_s, the config's "turn_seconds"): an answer that has written for its turn while another request
# waits is paused at a token boundary, and goes on later from its prompt and the tokens it has written.
TURN_SECONDS = 0.0          # the default when the config names none: off (serve_ds41.py turns it on for its engine)
TURN_COST = 10.0            # a turn is at least this many times what going on after a pause costs (measured) ...
TURN_MAX_S = 20.0           # ... but not made longer than this
TURN_MAX_COST_S = 6.0       # an answer that costs more than this to go on with is not paused (again)
TURN_MIN_LEFT = 64          # nor one that may write fewer tokens than this
TURN_KEPT_FROM = 2048       # a shorter prompt is not kept by the engine: going on reads all of it again ...
TURN_READ_RATE = 500.0      # ... at about this many tokens per second
TURN_PAUSED = 12            # answers paused at once: the engine keeps 16 conversations,
TURN_PAUSED_TOKENS = 1_500_000      # about 2 KB per token of them
ANTHROPIC_PING_S = 15.0     # C8: a quiet /v1/messages stream turns its next keep-alive into a ping event after this
COUNT_CACHE_MAX = 32        # R8: token counts kept (count_tokens, /v1/responses/input_tokens)
CTX_SLACK = 8               # `strata --serve` rejects prompt + max_new + 8 > context: keep the same margin here
# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here
# #481: a running request whose engine prints nothing (no T, PP or any other line) for this long has lost step with the
# server (the engine's main thread waits, untimed, for its next command): the engine is ended and the request fails;
# the next request starts it again.  The config's "engine_silence_s" sets it (0: wait forever, as before).
ENGINE_SILENCE_S = 300.0
# A streaming client that stops reading without closing (a suspended or hung process, a network that dropped) fills the
# socket buffers, and the write then blocks the thread that holds the engine's turn until the OS gives the connection up.
# A write that makes no progress for this long ends the request as a disconnect (the engine is stopped, the turn given
# back).  STRATA_STREAM_WRITE_TIMEOUT_S: 0 = no limit, as before; a value that is not a number >= 0 keeps the default.
def stream_write_timeout(value, default: float = 60.0) -> float:
    """STRATA_STREAM_WRITE_TIMEOUT_S read as STRATA_MAX_BODY_MIB is: an unreadable value is the default, not a crash at
    start-up.  Empty = 0 (no limit), as before."""
    if value is None:
        return default
    if not str(value).strip():
        return 0.0
    try:
        v = float(value)
    except ValueError:
        return default
    return v if v >= 0 and v == v and v != float("inf") else default


STREAM_WRITE_TIMEOUT_S = stream_write_timeout(os.environ.get("STRATA_STREAM_WRITE_TIMEOUT_S"))
# 1.0: how long a client may take to send its request (serve/limits.py RequestReader): the headers 30 s in all; the body
# may stop for 60 s, and a long upload that keeps coming is never cut.  STRATA_REQUEST_READ_TIMEOUT_S: 0 = no limit.
BODY_TIMEOUT_S = stream_write_timeout(os.environ.get("STRATA_REQUEST_READ_TIMEOUT_S"))
HEADER_TIMEOUT_S = min(30.0, BODY_TIMEOUT_S)
PICTURE_TOTAL_S = 180.0      # the longest a picture's URL may take, redirects included (60 s for each read)


class ProgressWriter(io.BufferedIOBase):
    """A stream's wfile while STREAM_WRITE_TIMEOUT_S is on.  socket.sendall's timeout is the limit for the WHOLE call
    (Python 3.5+), so one large event (a response.completed carrying the whole output) to a slow client that is still
    reading was cut after the timeout.  Each send() here waits at most the timeout for the socket to take SOME bytes,
    so only a write that makes no progress for that long raises TimeoutError."""

    def __init__(self, sock):
        self._sock = sock

    def writable(self):
        return True

    def write(self, b):
        view = memoryview(b).cast("B")
        total = len(view)
        while view:
            view = view[self._sock.send(view):]
        return total

    def fileno(self):
        return self._sock.fileno()
# Disk sessions: the longest allowance an engine may announce (`SWAIT <phase> <s>`) for one step that blocks in a
# single call (a file flush, the host->device transfer); the engine's own bound is the same (session_phase_limit_s).
SESSION_WAIT_MAX_S = 3600
# ... except while a prompt is read: a PP line comes once per chunk (up to 32768 tokens with --prefill auto, issue
# #282), and the slowest PCs read ~100 tok/s, so a first chunk can take minutes before the first line.  Until the first
# PP the wait adds the chunk's tokens at PP_FLOOR_TOK_S; after one, a chunk may take PP_SLACK x the last one's time.
PP_CHUNK_MAX = 32768
PP_FLOOR_TOK_S = 50.0
PP_SLACK = 3.0
# Reads that had no timeout (#1317).  A blocking read of the image encoder's pipe or of the engine's READY line that
# never returned held the request turn for good: the engine then sat idle in its command loop, so no watchdog could
# fire and every later request queued behind it (the "lost step" class of #481).  Generous on purpose: a cold model
# load, a slow disk or a slow CPU encode is not a hang.  Only a process that says nothing at all for this long is
# ended; the next request starts it again.
# STRATA_ENGINE_READY_S / STRATA_VISION_READY_S / STRATA_VISION_ENCODE_S override them (0 = wait for ever, as before).


def _timeout_env(name: str, default: float) -> float | None:
    try:
        v = float(os.environ.get(name, default))
    except ValueError:
        v = default
    return None if v <= 0 else v


# #1317 part 2: the quick watchdog for a FROZEN engine.  engine_silence_s (above) is generous on purpose: a slow PC reads a
# prompt chunk for minutes without a line.  But an engine that prints nothing for ENGINE_STALL_S and also uses no CPU time and
# moves no bytes of I/O in that time is not slow, it is idle or frozen (a deadlock in a CUDA call, a driver stall, a lost
# step), and waiting longer cannot help: it is ended, and the next request starts it again.  An engine that is silent but
# still working is never ended by this, only reported once (the recommendation: engine_silence_s, or this variable).
# STRATA_ENGINE_STALL_S overrides it (0 = off).  Needs psutil (setup installs it); without it nothing is ended.
ENGINE_STALL_S = _timeout_env("STRATA_ENGINE_STALL_S", 90.0)
STALL_CPU_EPS_S = 0.5       # CPU seconds the engine may use in the whole stall window and still count as frozen
STALL_IO_EPS_B = 1 << 20    # bytes read or written in that window


def engine_frozen(base: tuple[float, int], now: tuple[float, int]) -> bool:
    """#1317: True when two (cpu seconds, io bytes) samples of the engine show no work between them."""
    return (now[0] - base[0]) <= STALL_CPU_EPS_S and (now[1] - base[1]) <= STALL_IO_EPS_B


VISION_READY_S = _timeout_env("STRATA_VISION_READY_S", 300.0)
VISION_ENCODE_S = _timeout_env("STRATA_VISION_ENCODE_S", 300.0)
ENGINE_READY_S = _timeout_env("STRATA_ENGINE_READY_S", 900.0)


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


# STRATA_READ_TOGETHER_MS (0): how long a request that has the turn and finds no other one waits for one (only with STRATA_READ_TOGETHER)
try:
    TOGETHER_WAIT_S = max(0.0, min(2.0, float(os.environ.get("STRATA_READ_TOGETHER_MS") or 0) / 1000))
except ValueError:
    TOGETHER_WAIT_S = 0.0


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns = self.scripts[0], 0
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        if timing.ON:
            timing.stamp("sent")
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        for t in self.script[:max_new]:
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            yield t


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class EngineGaveUp(EngineDied):
    """The engine stopped RESTART_LIMIT times in a row without finishing a request: it is not started again until
    someone asks for it (Service.load(again=True): POST /load, the page's "Try again")."""


def died_message(e: Exception) -> str:
    """An EngineDied for the client, with what happens next: the next request starts the engine again, or (EngineGaveUp,
    or the death that reached the limit: Service._say_died) nothing does until the user acts."""
    if isinstance(e, EngineGaveUp):
        return str(e)
    return f"{e}; {getattr(e, 'gave_up', None) or 'the next request restarts it'}"


class EngineStarting(RuntimeError):
    """The engine is (re)starting and has not said READY yet (#344): no context size to plan a request with - a 503,
    not a 400 about the prompt."""


class ClientGone(Exception):
    """#1999: the client hung up while its request was being prepared (an image URL downloading, a picture encoding or
    waiting for its turn): nothing is left to answer."""


class ModelBusy(RuntimeError):
    """Explicit model controls must not interrupt active or queued requests."""


class EngineSilent(EngineDied):
    """#481: the engine said nothing for too long during a request (or never acknowledged a STOP): the two sides lost
    step - the engine waiting for its next command, the server for this request's end - and the server ended it.  An
    EngineDied, so the request ends with an error and the next one starts the engine again."""


class EngineNonFinite(ValueError):
    """#879: the engine's DONE (or a slot's BDONE) said `nonfinite`: a window's logits held a NaN or an infinity.  The
    engine wrote none of that window's tokens and drops every cached state that may carry the poison, so its next
    request reads the prompt from token 0.  Service.run sends a request that had produced nothing yet once more, and
    ends one that had started (as "length").  A ValueError, so a stream that has started reports it as an error event."""


class ContextOverflow(ValueError):
    """A request that does not fit the context: a 400 on every API.  It keeps the numbers, so /v1/messages can lead
    with Anthropic's own wording, which Claude Code decides from: "prompt is too long: N tokens > M maximum" makes it
    compact, "input length and `max_tokens` exceed context limit: P + T > C" makes it shorten max_tokens.  An unknown
    400 made it stop (after Niko 24739780).  The other APIs keep the message as it is."""

    def __init__(self, message: str, prompt: int, context: int, max_new: int | None = None):
        super().__init__(message)
        self.prompt, self.context, self.max_new = prompt, context, max_new

    def anthropic_message(self) -> str:
        limit = self.context - CTX_SLACK                  # prompt + max_new may reach this; the prompt alone limit - 1
        if self.max_new is None or self.prompt > limit - 1:
            return f"prompt is too long: {self.prompt} tokens > {limit - 1} maximum; {self}"
        return (f"input length and `max_tokens` exceed context limit: {self.prompt} + {self.max_new} > {limit}; "
                f"{self}")


class SessionRefused(ValueError):
    """Disk sessions: the engine refused or failed a SAVE / RESTORE and is still in step (`SERR <kind> <published>
    <reason>`).  `kind` is the engine's category - invalid (400), storage (507), memory (503), io (500); `published`:
    a save whose new file already replaced the old one before a later step (the folder flush) failed."""

    STATUS = {"invalid": 400, "storage": 507, "memory": 503, "io": 500}

    def __init__(self, kind: str, message: str, published: bool = False):
        super().__init__(message)
        self.kind = kind if kind in self.STATUS else "io"
        self.published = published

    @property
    def status(self) -> int:
        return self.STATUS[self.kind]


class EngineStuck(RuntimeError):
    """The engine process did not end after QUIT, terminate and kill: the server keeps it (and says so) rather than
    reporting its GPU and RAM as given back."""


class GpuBusy(RuntimeError):
    """The model is unloaded and the GPU has less free VRAM than min_free_vram_mib: something else (a game, another
    model server) is using it, so the engine is not started into the little that is left.  `retry_after`: seconds
    for the Retry-After header of the 503."""

    def __init__(self, message="", retry_after=None):
        super().__init__(message)
        self.retry_after = retry_after


def unload_wait(value, default: float) -> float:
    """#1997: the `wait` of POST /unload?wait=...: absent / 0 / false: 0 (answer "busy" at once, as before); 1 / true /
    yes: `default` seconds; a number of seconds above 1: that long (at most an hour)."""
    if value is None:
        return 0.0
    v = str(value).strip().lower()
    if v in ("", "0", "false", "no", "off"):
        return 0.0
    if v in ("1", "true", "yes", "on"):
        return default
    try:
        return min(3600.0, max(0.0, float(v)))
    except ValueError:
        return default


ENGINE_REQUEST = re.compile(
    # "+ 12288 of 98179 read": a request cancelled while its prompt was read (#471)
    r"prompt (?P<prompt>\d+) tokens = (?P<reused>\d+) reused \+ \d+(?: of \d+)? read in (?P<read>[\d.]+) ms "
    r"\((?P<pp>[\d.]+) tok/s\), "
    r"(?P<gen>\d+) generated in (?P<gen_ms>[\d.]+) ms \((?P<tg>[\d.]+) tok/s\)")


_echoing: set[str] = set()      # the logs echo_requests already follows (restart() runs StrataEngine.__init__ again)

DRAFT_HEAD_FAIL = "the draft head does not fit"
DRAFT_HEAD_HINT = ("a smaller draft vocabulary needs less VRAM: --draft-vocab cyrillic (English, code and the Cyrillic "
                   "script) or --draft-vocab en (English and code, ~215 MiB less than the default). Start once with "
                   "it - START-HERE.bat --draft-vocab en (Windows) or ./setup.sh --draft-vocab en - and the model "
                   "keeps it; or a smaller --context in setup.")


def start_failure_hint(log: str | None, offset: int) -> str:
    """#474: what to change when the engine stopped at the start because the MTP draft head did not fit the VRAM
    left: the engine's own `strata mtp:` lines after that failure (0.1.36+: what it needs, what is free, the smaller
    subsets), else the same advice in words for an older engine.  "" for any other failure: the log says why."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    if DRAFT_HEAD_FAIL not in text:
        return ""
    said = [x.strip()[len("strata mtp: "):] for x in text.splitlines()
            if x.strip().startswith("strata mtp: ") and ("draft head over" in x or "hint:" in x)]
    return ". mtp: " + DRAFT_HEAD_FAIL + ". " + (" ".join(said) if said else "Hint: " + DRAFT_HEAD_HINT)


def start_log_tail(log: str | None, offset: int, n: int = 20) -> str:
    """#496: the last n lines this start wrote to the engine log, for the error when the engine ended before READY -
    whatever the failure, the engine's own reason is in them (people posted the traceback without the log).  "" when
    there is no log or nothing in it from this start."""
    if not log:
        return ""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            start = max(offset, f.tell() - 64 * 1024)   # enough for 20 lines, never an earlier start's
            f.seek(start)
            text = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    lines = text.splitlines()[1 if start > offset else 0:]   # not a line cut in half
    lines = [x.rstrip() for x in lines if x.strip()][-n:]
    if not lines:
        return ""
    return "\nthe engine log's last lines:\n" + "\n".join("  " + x for x in lines)


# Windows NTSTATUS exit codes of a process the system ended (a crash, not an error the engine reported)
_WIN_CRASH = {0xC000001D: "illegal instruction (the CPU lacks an instruction the program uses)",
              0xC0000005: "access violation", 0xC0000409: "stack buffer overrun / fast-fail",
              0xC0000135: "a DLL the program needs was not found", 0xC0000139: "entry point not found in a DLL",
              0xC0000142: "a DLL failed to initialize", 0xC000007B: "bad image (32-bit / 64-bit mix-up)",
              0xC00000FD: "stack overflow", 0xC0000094: "integer division by zero", 0xC0000096: "privileged instruction"}


def engine_exit_words(rc: int | None) -> str:
    """What a process's exit status says, in words: "killed by signal 4 (SIGILL, Illegal instruction)" (a negative status
    on Linux / macOS), a Windows NTSTATUS crash code, or "exit code N".  "" when there is no status."""
    if rc is None:
        return ""
    if rc < 0 and os.name != "nt":
        try:
            sig = signal.Signals(-rc)
            return f"killed by signal {-rc} ({sig.name}, {signal.strsignal(sig) or sig.name})"
        except (ValueError, AttributeError):
            return f"killed by signal {-rc}"
    code = rc & 0xFFFFFFFF
    if code in _WIN_CRASH:
        return f"exit code 0x{code:08X}: {_WIN_CRASH[code]}"
    if 0xC0000000 <= code < 0xD0000000:
        return f"exit code 0x{code:08X} (a system error status)"
    return f"exit code {rc}"


def engine_crashed(rc: int | None) -> bool:
    """True when the engine process was ended by the system (an illegal instruction, a bad memory access, the
    out-of-memory killer, a missing DLL ...) rather than leaving by itself: nothing a second try fixes."""
    if rc is None:
        return False
    if rc < 0 and os.name != "nt":
        return -rc in {int(getattr(signal, n)) for n in ("SIGILL", "SIGSEGV", "SIGBUS", "SIGFPE", "SIGKILL")
                       if hasattr(signal, n)}
    return 0xC0000000 <= (rc & 0xFFFFFFFF) < 0xD0000000      # an NTSTATUS error code


def cpu_isa_words() -> tuple:
    """(text, missing): the CPU's model and which of AVX / AVX2 / FMA / F16C it reports (Linux: /proc/cpuinfo), and the
    ones of those it lacks.  ("", []) where it cannot be read."""
    try:
        text = Path("/proc/cpuinfo").read_text(errors="replace")
    except OSError:
        return "", []
    model = next((x.split(":", 1)[1].strip() for x in text.splitlines() if x.lower().startswith("model name")), "")
    flags = next((x.split(":", 1)[1].split() for x in text.splitlines() if x.lower().startswith("flags")), [])
    have = ", ".join(f"{f} {'yes' if f in flags else 'NO'}" for f in ("avx", "avx2", "fma", "f16c", "avx512f"))
    missing = [f for f in ("avx", "avx2", "fma", "f16c") if f not in flags]
    return f"{model or 'this CPU'} ({have})", missing


def start_exit_note(rc: int | None) -> str:
    """The sentence the start error carries about how the engine process ended (the engine log is silent when the
    system ends it): "" without a status, else a line, with the CPU's AVX flags after an illegal instruction."""
    words = engine_exit_words(rc)
    if not words:
        return ""
    note = f"\nthe engine process ended: {words}"
    if rc is not None and ((rc < 0 and os.name != "nt" and -rc == int(getattr(signal, "SIGILL", 4))) or
                           (rc & 0xFFFFFFFF) == 0xC000001D):
        isa, missing = cpu_isa_words()
        note += "\n  An illegal instruction: the engine ran an instruction this CPU cannot execute"
        if isa and missing:
            note += f" ({', '.join(m.upper() for m in missing)} missing; {isa})"
        elif isa:
            note += f"; the CPU reports AVX, AVX2, FMA and F16C ({isa}), so this is a bug in the engine"
        note += ".  Please report it with the CPU model (github.com/Niko1221/Strata/issues)."
    return note


def start_log_marks(log: str | None, offset: int) -> list:
    """The GPU runtime failure texts (TRANSIENT_START_MARKS) this start wrote to the log: what lets a retry notice say the
    GPU runtime failed.  [] when none, or no log."""
    if not log:
        return []
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return []
    return [m for m in TRANSIENT_START_MARKS if m in text]


# A start that ends at once with the GPU runtime's own failure and none of the engine's lines: on ROCm, a start right
# after the previous engine exited can fail inside the runtime's device/queue set-up while the old process's queues are
# still being torn down ("terminate called after throwing an instance of 'rocr::AMD::hsa_exception'", or an exit with
# nothing in the log).  Such a start is tried again after a short wait (STRATA_START_RETRIES, default 3; 0: never).
TRANSIENT_START_MARKS = ("hsa_exception", "HSA_STATUS_ERROR", "hsaKmt")
START_RETRIES = max(0, int(os.environ.get("STRATA_START_RETRIES", "3") or 0))


def transient_start_failure(log: str | None, offset: int, elapsed_s: float, rc: int | None = None) -> bool:
    """True when the start that wrote the log from `offset` failed the transient way above: within 30 s, and its lines
    are only the launcher's own "engine started" line plus (optionally) a GPU runtime failure.  An exit with no line
    at all counts only when it was not the engine's own error exit (1: it said why on stdout)."""
    if not log or elapsed_s > 30.0:
        return False
    try:
        with open(log, "rb") as f:
            f.seek(offset)
            text = f.read(64 * 1024).decode("utf-8", "replace")
    except (OSError, ValueError):
        return False
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    engine_lines = [x for x in lines if not x.startswith("[strata]")]
    if any(m in text for m in TRANSIENT_START_MARKS):
        return all(x.startswith("terminate called") or x.startswith("what()") or
                   any(m in x for m in TRANSIENT_START_MARKS) for x in engine_lines)
    # it exited without writing a single line of its own - but not when the system ended it (an illegal instruction, a
    # bad memory access, the OOM killer, a missing DLL): that is a crash a second try repeats, and the retry notice
    # must not call it a GPU runtime start (#2324: an old CPU's illegal instruction was retried 3 times as "GPU
    # runtime" and the real reason never shown)
    return not engine_lines and rc != 1 and not engine_crashed(rc)


def echo_requests(log_path: str, offset: int) -> None:
    """STRATA_REQUEST_LINES=1: one stdout line per finished request, from the engine's own summary in its log.

    The engine's stderr goes to the log file (the start narrator reads it), so a supervisor that only sees this
    process's output - a tray, llama-swap - has no per-request numbers. This re-states the engine's line with the
    total the two times make: `request prompt P cached C output O prompt_read R ms total S ms prefill X tok/s decode Y
    tok/s` (prompt_read: the time the engine spent reading the prompt's new tokens, not a time to first token).
    """
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            m = ENGINE_REQUEST.search(line)
            if m:
                read_ms, gen_ms = float(m["read"]), float(m["gen_ms"])
                print("[strata] request prompt %s cached %s output %s prompt_read %.0f ms total %.0f ms prefill %s "
                      "tok/s decode %s tok/s" % (m["prompt"], m["reused"], m["gen"], read_ms, read_ms + gen_ms, m["pp"],
                                                 m["tg"]), flush=True)


def experts_loading_words(args: list, size: str) -> str:
    """#505: what the start does with the experts, by the engine's flags (generate.cpp's option parsing): a RAM budget
    copies the hottest N GiB into RAM (--resident-budget-gib), the resident low-RAM mode the ones the GPU does not hold
    (--resident-experts), plain --mmap-experts reads them from the model files through the OS file cache (nothing is
    loaded into RAM up front); otherwise all of them go into RAM."""
    if "--resident-budget-gib" in args:
        try:
            n = f"up to {float(args[args.index('--resident-budget-gib') + 1]):g} GiB"
        except (IndexError, ValueError):
            n = "a RAM budget"
        return (f"loading the most-used experts into RAM ({n}; the rest are read from the model files as needed) "
                "and locking part of them for the GPU.")
    if "--resident-experts" in args:
        return (f"loading the experts the GPU does not hold into RAM (of {size}) and locking part of them for the "
                "GPU.")
    if "--mmap-experts" in args:
        return (f"mapping the experts from the model files ({size}, --mmap-experts): they are not loaded into RAM - "
                "the OS file cache reads them as the GPU's expert cache fills and as requests need them.")
    return f"loading the experts into RAM ({size}) and locking part of them for the GPU."


def start_in_background(svc, say_ready, notes=None, grace_s: float = 10.0) -> threading.Thread:
    """--background-load: the model loads on a thread while the server already answers (the page shows the steps,
    GET /health).  A start that fails ends the server with code 1 after `grace_s` (the page shows the reason
    meanwhile), as a failed start without the flag does - the launcher's rollback and pause work the same."""
    def run():
        try:
            svc.load()
        except GpuBusy as e:                            # min_free_vram_mib: another program has the card - stays
            loadstate.failed(str(e), retry=True)        # paused; the page's Try again (or a request) tries again
            print(f"[strata] not loaded: {e}", flush=True)
            return
        except Exception as e:                          # noqa: BLE001  EngineDied, a missing file ...
            loadstate.failed(str(e))
            print(f"\n[strata] {e}", file=sys.stderr, flush=True)
            if "failed to initialize CUDA" in str(e) or "no cuda backend" in str(e):
                print("[strata] CUDA could not start on this PC: check the NVIDIA driver and that the card is "
                      "supported (README.md, \"What you need\").", file=sys.stderr, flush=True)
            print("[strata] For a bug report: \"Start DeepSeek (debug).bat\" packs this and everything else needed "
                  "into one zip.", file=sys.stderr, flush=True)
            time.sleep(grace_s)
            from serve import console_out
            console_out.drain()                         # os._exit skips the console queue's own end
            os._exit(1)
        if notes:
            notes()
        say_ready()
    t = threading.Thread(target=run, daemon=True, name="strata-background-load")
    t.start()
    return t


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    loading = experts_loading_words(args, size)
    t0 = last = time.time()
    said = set()

    def say(key, text, detail=None):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)
            loadstate.step(key, detail)              # the web page's loading screen shows the same steps

    say("weights", "[strata] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                if "PLE on" in line or "expert arena:" in line or "experts via mmap" in line:   # #505: mapped
                    say("arena", f"[strata] {loading}\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window; the browser opens when it is ready.")
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[strata] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)", line.split(" loaded ", 1)[1].strip())
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[strata] filling the GPU's expert cache ({n}) ...", n)
                elif "session is up" in line:
                    say("up", "[strata] almost ready ...")
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[strata] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


class ConvCacheLog:
    """#596: the engine's conversation cache as its log tells it (the engine writes "strata serve: conversation
    cache: parked N tokens ...; parked=P bytes=B evictions=E" and "restored N tokens ...; parked=P bytes=B" to stderr,
    which is the log): read on from where it was last read, from the start of the engine's current run."""
    EVENT = re.compile(r"conversation cache: (parked|skipped|restored) (\d+) tokens.*?parked=(\d+) bytes=(\d+)"
                       r"(?: evictions=(\d+))?")
    DROPPED = re.compile(r"conversation cache: dropped \d+ superseded .*?parked=(\d+)")
    READ_MAX = 1 << 20                                  # at most the last MiB of new lines per read

    def __init__(self):
        self.key, self.pos = None, 0
        self.reset()

    def reset(self):
        self.state = {"parked": 0, "bytes": 0, "evictions": 0, "parks": 0, "restores": 0, "last_event": None,
                      "last_tokens": None, "last_at": None}

    def poll(self, path, start) -> dict:
        """The state after the log's new lines; `start` is where the engine's current run began in it."""
        if not path or start is None:
            return dict(self.state)
        if self.key != (path, start):                   # another start of the engine: its cache starts empty
            self.key, self.pos = (path, start), start
            self.reset()
        try:
            size = os.path.getsize(path)
            if size < self.pos:                         # the log was emptied or replaced
                self.pos = 0
            if size - self.pos > self.READ_MAX:
                self.pos = size - self.READ_MAX
            with open(path, "rb") as f:
                f.seek(self.pos)
                data = f.read(size - self.pos)
        except OSError:
            return dict(self.state)
        end = data.rfind(b"\n") + 1                     # whole lines only: the rest is read next time
        self.pos += end
        now = time.time()
        for line in data[:end].decode("utf-8", "replace").splitlines():
            if "conversation cache:" not in line:
                continue
            m = self.EVENT.search(line)
            if m:
                st = self.state
                st["parked"], st["bytes"] = int(m.group(3)), int(m.group(4))
                if m.group(5) is not None:
                    st["evictions"] = int(m.group(5))
                if m.group(1) != "skipped":
                    st["parks" if m.group(1) == "parked" else "restores"] += 1
                    st["last_event"], st["last_tokens"], st["last_at"] = m.group(1), int(m.group(2)), now
                continue
            m = self.DROPPED.search(line)
            if m:
                self.state["parked"] = int(m.group(1))
        return dict(self.state)


def conversation_cache_view(info: dict, hist: list, totals: dict, parked: dict) -> dict:
    """#596: the Monitor's Conversation cache card: the parked conversations (the engine's opt-in
    --conversation-cache-mib: budget, slots, what its log says) and how much of the prompts the cache gave back."""
    mib = info.get("conversation_cache_mib")
    last = hist[-1] if hist else None
    return {"enabled": isinstance(mib, int) and mib > 0, "budget_mib": mib if isinstance(mib, int) else None,
            "slots": info.get("conversation_cache_slots"), **parked,
            "requests": len(hist), "requests_reused": sum(1 for r in hist if (r.get("reused") or 0) > 0),
            "reused_tokens": totals.get("reused", 0), "prompt_tokens": totals.get("prompt_tokens", 0),
            "last_reused": last.get("reused") if last else None,
            "last_prompt": last.get("prompt_tokens") if last else None}


_BTRACE = bool(os.environ.get("STRATA_BATCH_TRACE"))


def btrace(*a):
    if _BTRACE:
        print("[batch-trace]", threading.get_ident() % 10000, *a, file=sys.stderr, flush=True)


EOS_IDS = {248044, 248046}   # <|endoftext|>, <|im_end|>: the engine's default --eos-ids


# The engine's own words for a verifier that cannot go on (its GPU waits were released, or an earlier window never
# finished, #267): the process may stay alive and even print DONE, but it must not take another request.
FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished")


def parse_score_line(line: str) -> dict:
    """local (/v1/decide): the engine's `SCORE <id>:<logprob> ... top=<id>:<logprob>` -> {"ids": {id: lp}, "top": (id, lp)}."""
    ids, top = {}, None
    for f in line.split()[1:]:
        key, _, rest = f.partition("=")
        tid, _, lp = (rest if key == "top" else f).partition(":")
        try:
            if key == "top":
                top = (int(tid), float(lp))
            else:
                ids[int(tid)] = float(lp)
        except ValueError:
            continue
    return {"ids": ids, "top": top}


DECIDE_MAX_OPTIONS = 16


def decide_option_tokens(tok, options: list) -> list[int]:
    """local (/v1/decide): each option's first token, as it starts an answer (no leading space: the answer follows the
    template's newline).  The options must differ in their first token - the decision is that one token."""
    if not isinstance(options, list) or not 2 <= len(options) <= DECIDE_MAX_OPTIONS or \
            not all(isinstance(o, str) and o.strip() for o in options):
        raise ValueError(f"options: a list of 2..{DECIDE_MAX_OPTIONS} non-empty strings")
    firsts = []
    for o in options:
        ids = tok.encode(o, parse_special=False)
        if not ids:
            raise ValueError(f"options: {o!r} has no tokens")
        firsts.append(int(ids[0]))
    if len(set(firsts)) != len(firsts):
        clash = [o for o, t in zip(options, firsts) if firsts.count(t) > 1]
        raise ValueError(f"options: {clash} start with the same token; pick options whose first words differ "
                         "(e.g. WAIT / RESPOND)")
    return firsts


def decide_result(options: list, firsts: list[int], scored: dict, bias: dict | None) -> dict:
    """local (/v1/decide): the choice from the options' first-token log-probs.  `bias` {option: log-odds} is added before
    the pick (a threshold: {"WAIT": 0.85} picks WAIT when p(WAIT) >= ~0.3 against one other option)."""
    import math
    lps = [scored["ids"].get(t) for t in firsts]
    if any(lp is None for lp in lps):
        raise ValueError("the engine returned no score for the options (an engine without score= support?)")
    bias = bias or {}
    for k, v in bias.items():
        if k not in options or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("bias: {option: number} for options in the list")
    adj = [lp + float(bias.get(o, 0.0)) for o, lp in zip(options, lps)]
    m = max(lps)
    z = sum(math.exp(lp - m) for lp in lps)
    best = max(range(len(options)), key=lambda i: adj[i])
    return {"choice": options[best], "index": best,
            "probs": {o: round(math.exp(lp - m) / z, 6) for o, lp in zip(options, lps)},
            "logprobs": {o: round(lp, 6) for o, lp in zip(options, lps)},
            # the probability mass the model put on any option at all (low: it wanted to say something else)
            "coverage": round(sum(math.exp(lp) for lp in lps), 6),
            "top_token": {"id": scored["top"][0], "logprob": round(scored["top"][1], 6)} if scored.get("top") else None}


SETUP = None      # serve_ds41.py: the launcher's Setup card (get() -> its state, post(svc, request) -> the answer)


class Hold:
    """One answer's pauses in an engine that can keep its state (INFO hold=1; see DETAILS, "Several users at once").  The id
    is random and made here: no request can name it, so none can go on with another's answer."""

    def __init__(self):
        self.id = secrets.randbelow(2 ** 62) + 1
        self.start()

    def start(self):
        """A new pass of the answer (StrataEngine.generate)."""
        self.pause = False          # set before the generator is closed: end the pass with "STOP hold", not "STOP".  After
        #                             it: that line was sent, and the engine may hold the answer
        self.kept = False           # the engine said HELD
        self.unread = 0             # tokens it sent after the server stopped reading; it sends them again


class StrataEngine:
    """The resident engine: `strata --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """
    silence_s = ENGINE_SILENCE_S         # #481: main() sets the config's engine_silence_s (survives restart())
    silent_note = None                   # #481: why the server ended a silent engine (death_note says it)
    gpu_busy = None                      # #1317: () -> bool, "the GPU is working" (the telemetry's reading); a GPU at work is not frozen
    last_err = None                      # #997: an ERR that was its last stdout line (death_note says it)
    batch = 0                            # --batch: the engine's batch slots (0: one request at a time)
    holds = False                        # this start of it can pause an answer and go on exactly there (INFO hold=1; Hold)

    # `last`: the figures of the engine's last DONE line.  With batch slots several requests run at once, each on its
    # own thread, so each one reads its own request's figures (Service.run records them); one at a time, the one dict.
    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False, cpus: list[int] | None = None, _attempt: int = 0):
        self.spawn = (exe, list(args), cwd, log, env, False, cpus)   # to start it again after it died (issue #27)
        self.session_save_reclaim = '--session-save-reclaim' in args
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack")}
        self.model_path = paths.get("--native") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.proc, self.pump, self.log = None, None, None
        self.ended, self.unloaded = True, True
        self.max_context = int(args[args.index("--max-context") + 1]) if "--max-context" in args else 4096
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.drops: collections.deque = collections.deque()     # the held answers to forget (_send_drops)
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens while a prompt is read, from PP lines
        self.progress_ms = 0             # PP's own milliseconds since the prompt started (its third field)
        self.reused = 0                  # RESUME: prompt tokens not read again (a client takes them out of the work)
        self.silent_note = None
        self.last_err = None
        try:                            # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if lazy:
            return
        self.unloaded = False            # `ended` stays True until READY (below): not alive while starting (#344)
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0  # where this start's lines begin (start_failure_hint)
        self.log_start = log_start                      # #596: the Monitor's conversation cache reads from here
        if log:
            threading.Thread(target=narrate_start, args=(log, os.path.getsize(log), args, loading),
                             daemon=True).start()
            # once per log: the follower keeps reading the same (appended) log across restarts and reloads
            if os.environ.get("STRATA_REQUEST_LINES") and os.path.abspath(log) not in _echoing:
                _echoing.add(os.path.abspath(log))
                threading.Thread(target=echo_requests, args=(log, os.path.getsize(log)), daemon=True).start()
        if log:                                          # #779: when an engine started (a crash report has the time)
            try:
                self.log.write(f"[strata] {time.strftime('%Y-%m-%d %H:%M:%S')} engine started: {exe} --serve "
                               f"{' '.join(args)}\n")
                self.log.flush()
            except OSError:
                pass
        self.max_context = 0                             # before the new process is visible: never its predecessor's
        pin = {}
        if cpus and hasattr(os, "sched_setaffinity"):    # replicas: this engine's own physical cores (serve/replicas.py)
            pin["preexec_fn"] = lambda: os.sched_setaffinity(0, cpus)
        spawned_at = time.monotonic()
        # THIS start's process, kept in a local: restart() / close() on another thread set self.proc to None, and the
        # failed-start cleanup below then read None.stdin (an AttributeError instead of the start failure)
        self.proc = proc = popen("the Strata engine", [exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=env,
                                 **pin)
        # the READY read has a timeout (#1317): the lines come from a thread, up to READY, so the rest of the stream
        # stays for _pump (one reader at a time)
        ready_q: queue.Queue = queue.Queue()
        threading.Thread(target=self._ready_pump, args=(proc, ready_q), daemon=True).start()
        ready_deadline = None if ENGINE_READY_S is None else time.monotonic() + ENGINE_READY_S
        timed_out = False
        while True:
            left = None if ready_deadline is None else ready_deadline - time.monotonic()
            if left is not None and left <= 0:
                timed_out = True
                break
            try:
                line = ready_q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                break
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                break
        loading.set()
        if self.max_context <= 0:
            if timed_out:                               # still loading, or hung: end it, so the turn is not held for good
                try:
                    proc.kill()
                except OSError:
                    pass
            try:                                        # its pipes and our handle on its log (the log stays)
                proc.wait(timeout=5)
                proc.stdin.close()
                proc.stdout.close()
                if log:
                    self.log.close()
            except (OSError, subprocess.TimeoutExpired):
                pass
            if not timed_out and _attempt < START_RETRIES and \
                    transient_start_failure(log, log_start, time.monotonic() - spawned_at, proc.returncode):
                wait_s = 2.0 * (2 ** _attempt)              # 2, 4, 8 s: the previous process's GPU queues go away
                exit_words = engine_exit_words(proc.returncode)
                if start_log_marks(log, log_start):         # the runtime said so itself (hsa_exception ...)
                    print(f"[strata] the engine stopped while the GPU runtime was starting (most often right after "
                          f"another engine exited, whose GPU queues were still being released"
                          f"{'; ' + exit_words if exit_words else ''}): starting it again in {wait_s:.0f} s "
                          f"(try {_attempt + 2} of {START_RETRIES + 1})", flush=True)
                else:                                       # an exit with nothing in the log: say only what is known
                    print(f"[strata] the engine exited before it wrote anything to its log"
                          f"{' (' + exit_words + ')' if exit_words else ''}; it may be a GPU runtime that was not "
                          f"ready yet: starting it again in {wait_s:.0f} s (try {_attempt + 2} of {START_RETRIES + 1})",
                          flush=True)
                time.sleep(wait_s)
                StrataEngine.__init__(self, exe, args, cwd, log, env, lazy, cpus, _attempt + 1)
                return
            why = (f"the engine did not report READY within {ENGINE_READY_S:.0f} s" if timed_out else
                   "the engine exited before it was ready")
            # EngineDied, not bare RuntimeError: a request waiting on this load must end with a 503
            # through the request path's handler - a RuntimeError there left the turn with no answer (#1527)
            note = "" if timed_out else start_exit_note(proc.returncode)
            tail = start_log_tail(log, log_start)
            lines = [x for x in tail.split("\n")[2:] if x.strip()]
            if tail and lines and all(x.strip().startswith("[strata]") for x in lines):
                tail += "\n  (those are the launcher's own lines: the engine itself wrote nothing)"
            raise EngineDied(why + (f" (see {log})" if log else "") + note +
                             start_failure_hint(log, log_start) + tail)
        self.known_ctx = self.max_context   # survives a failed restart: requests keep their limit and restart it
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.ended = False                              # READY: alive from here (restart() set it True, #344)
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        # --batch: concurrent requests in the engine's batch slots (see generate_batched).  The engine says how many
        # it runs (INFO batch_slots=N: it may have fewer than asked, or none, when they do not fit)
        asked = next((int(args[args.index(k) + 1]) for k in ("--batch", "--slots") if k in args), 0)
        self.batch = int(self.info.get("batch_slots") or 0)
        self.holds = self.info.get("hold") == 1 and self.can_stop and not self.batch
        if asked and self.batch != asked:
            print(f"[strata] parallel requests: {asked} asked, the engine runs {self.batch or 'one at a time'} "
                  "(its log says why)", flush=True)
        _bg = args[args.index("--batch-groups") + 1] if "--batch-groups" in args else "default"
        # no `--batch-groups` (the default on a layer split) or `auto`: the engine picks the groups and says so
        # (INFO batch_groups=G); a number is the group count asked for (1 = off)
        groups = int(self.info.get("batch_groups") or 1) if _bg in ("auto", "default") else int(_bg)
        groups = groups if self.batch and groups > 0 and self.batch % groups == 0 else 1
        gs = self.batch // groups if self.batch else 0
        # slots in the order that spreads requests over the pipeline's groups first: 0, gs, 2gs, .., 1, gs+1, ..
        self.slot_order = [g * gs + t for t in range(gs) for g in range(groups)]
        self.slot_group = [b // gs if gs else 0 for b in range(self.batch)]   # each slot's pipeline group
        self.slot_groups = groups
        # pipelined groups (the engine says how many it runs: INFO batch_groups; older engines: the args).  A pipelined
        # group's window spans its slots up to its last busy one, and the engine keeps no pipelined slot as a
        # conversation cache - see pick_slot
        groups_run = int(self.info.get("batch_groups") or groups)
        self.slot_gs = gs if groups > 1 and groups_run > 1 else 0
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        # #1603: who owns a busy flag.  slot_claims: slots a request of this server picked or reserved and has not
        # given back; slot_releasing: slots handed to the background BDONE wait.  A busy slot in neither has no owner
        # (its flag leaked) and would keep every later request waiting for a slot that nothing will free.
        self.slot_claims: set[int] = set()
        self.slot_releasing: set[int] = set()
        self._orphan_seen: dict[int, float] = {}
        # what each slot's sessions hold (prompt + every token a window fed), so a conversation's next turn goes to
        # the slot that has its start (the engine checks it again); when the slot was last used
        self.slot_held: list[list[int]] = [[] for _ in range(self.batch)]
        self.slot_used = [0.0] * self.batch
        self.slot_live: list[dict | None] = [None] * self.batch   # /metrics: the request in each slot
        # #1012: the admission state belongs to the server, not to one engine process.  restart() runs this again
        # while requests still wait on it (they hold these very objects), so it is made once and kept: new ones
        # would leave the waiters on a lock and a condition nobody notifies, with their counts missing from the
        # new lists.
        if "slot_cv" not in self.__dict__:
            self.slot_cv = threading.Condition()
            self.waiting = 0                            # requests waiting for the control lines (ctl)
            self.admitting = 0                          # #1603: ... and those that gave the lines back to wait for a slot
            self.wait_lens: list[list[int]] = []        # ... their prompt lengths (a long read gives way to short ones)
            self.ctl_epoch = 0                          # how often the control lines were taken
            self.ctl = threading.Lock()                 # one admission or solo request on the control lines at a time
        self.gen = self.__dict__.get("gen", 0) + 1      # which engine process this is (a request notes its own)
        self._ctl_erred = False                         # #1059: the control lines ended on an ERR
        self._yielded = None                            # (slot, tokens read): the last request on them gave way
        self.wlock = threading.Lock()                   # stdin writes from several request threads
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()

    def _pump(self):
        proc, lines = self.proc, self.lines             # this process's: a restart replaces both (#344)
        slot_q = self.slot_q
        line = None
        for line in proc.stdout:
            # checked before batch routing: a fatal line is never a slot's own
            if line.startswith(FATAL_PREFIXES):
                # release_gpu_waits invalidates the verifier, even if the native
                # process stays alive and prints DONE afterwards.
                if self.proc is proc:
                    self.silent_note = "Unrecoverable native verification failure: " + line[4:].strip()
                    self.ended = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                break                           # publish EOF, never the trailing DONE
            if line.startswith(("BT ", "BDONE ")) and slot_q:   # --batch: a batch slot's own lines
                try:
                    slot_q[int(line.split()[1])].put(line)
                    continue
                except (IndexError, ValueError):
                    pass
            lines.put(line)
        if self.proc is proc:                           # a killed engine's pump must not mark its successor dead
            self.ended = True                           # its output closed: it is gone, even before the OS says so
            if line and line.startswith("ERR"):         # #997 #890: why it exited, though no request may read it
                self.last_err = line[4:].strip()        # (a failed batch window: every request reads its slot)
        lines.put(None)
        for q in slot_q:
            q.put(None)

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), else RAM."""
        if getattr(self, "silent_note", None):          # #481: the server ended it, not the OS or the engine itself
            return self.silent_note
        tail = wide = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 262144))
                wide = f.read().decode("utf-8", "replace")
            tail = wide[-4096:]
        except (OSError, TypeError):
            pass
        # #1705: STRATA_VERIFY_TRACE dumps are ~30 KB and push the watchdog's line out of a 4 KB tail
        for line in reversed(wide.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/Niko1221/Strata/issues.")
        proc = self.proc                                 # None while a restart has not started the next one yet
        rc = proc.poll() if proc is not None else None
        if rc is not None and rc >= 0 and self.last_err:  # its own last words on stdout: they say why
            return (f"The engine exited (code {rc}) after it reported: {self.last_err} - please report it at "
                    "github.com/Niko1221/Strata/issues with the log.")
        last = next((x.strip() for x in reversed(tail.splitlines()) if x.strip().startswith(("strata", "ERR"))), "")
        if rc is not None and rc >= 0 and last:          # it ended by itself: its own last words say why (#215)
            return (f"The engine exited (code {rc}). Its last log line: {last} - if that does not explain it, please "
                    "report it at github.com/Niko1221/Strata/issues with the log.")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        proc = self.proc                                 # read once: restart() / close() may set it to None meanwhile
        return proc is not None and not getattr(self, "ended", False) and proc.poll() is None

    def exit_code(self):
        proc = self.proc                                 # read once: restart() / close() may set it to None meanwhile
        if proc is None:
            return None
        try:
            return proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def unload(self):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading."""
        self.close()
        self.unloaded = True

    def oom_line(self) -> str:
        """The engine's own "out of memory" among the last lines this start wrote to its log ("" when there is none).
        The arena's start-up line has the words too (a refused whole-arena pin, which is normal): not counted."""
        tail = start_log_tail(getattr(self, "log_path", None), getattr(self, "log_start", 0) or 0, 12)
        return next((x.strip() for x in reversed(tail.splitlines())
                     if "out of memory" in x.lower() and "slices pinned" not in x), "")

    def pin_less(self) -> tuple[int, int] | None:
        """After an out-of-memory death: the next start page-locks a tenth less of the expert arena (at least 4 GiB,
        never below half of the first start's).  Windows lets graphics programs lock about half of the RAM, and what
        the engine allocates after the arena must fit in the rest.  Only with STRATA_ARENA_PIN_GIB=auto: a number is
        the user's (or the launcher's for a small card) and stays.  -> (GiB before, GiB now), or None."""
        exe, args, cwd, log, env, lazy, cpus = self.spawn
        env = dict(os.environ if env is None else env)
        first = getattr(self, "pin_first", None)            # set: the number in env is ours, not the user's
        if first is None and env.get("STRATA_ARENA_PIN_GIB", "").strip().lower() != "auto":
            return None
        try:
            with open(log, "rb") as f:
                f.seek(getattr(self, "log_start", 0) or 0)
                found = re.findall(r"slices pinned \((\d+) GiB\)", f.read().decode("utf-8", "replace"))
        except (OSError, TypeError, ValueError):
            return None
        if not found:
            return None
        now = int(found[-1])
        first = first or now
        less = max(now - max(4, round(now / 10)), first // 2, 1)
        if less >= now:
            return None
        self.pin_first = first
        env["STRATA_ARENA_PIN_GIB"] = str(less)
        self.spawn = (exe, args, cwd, log, env, lazy, cpus)
        return now, less

    def say_pin_less(self) -> None:
        pin = self.pin_less()
        if pin:
            print(f"[strata] it had run out of memory: the next start locks {pin[1]} GiB of RAM for the graphics card "
                  f"instead of {pin[0]} (a little slower; closing and starting the program again goes back)", flush=True)

    RESTART_RETRY_S = 15.0   # between the tries of restart(): a dying engine's VRAM may take a while to come back

    @staticmethod
    def _ready_pump(proc, out: queue.Queue) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output closed first."""
        done = False
        try:
            for line in proc.stdout:
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):                   # the pipe closed under us (the engine was killed)
            pass
        finally:
            if not done:
                out.put(None)

    def restart(self, tries: int = 3):
        """Start the engine again (the same command) after it died; the new process has its own line queue.
        close() ends and waits for the old process first (EngineStuck when it cannot be ended).  A start that still
        exits before READY - a dead engine's VRAM can take a while to come back, notably on ROCm - is retried
        (PR #637)."""
        info = dict(self.info)
        self.starting = True                     # prepare() answers 503 "starting" meanwhile (#344)
        try:
            self.close()
            for i in range(tries):
                # #344: not alive until READY - __init__ sets max_context to 0 and blocks until the engine says
                # READY, and a request that saw alive() in that window skipped load() and failed with "context
                # (0)".  __init__ clears `ended` itself once READY (before its pump thread can set it again).
                self.ended = True
                try:
                    self.__init__(*self.spawn)
                    break
                except RuntimeError:
                    try:
                        self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    if i == tries - 1:
                        raise
                    print(f"[strata] the engine did not start (try {i + 1} of {tries}); again in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    if self.oom_line():                 # the same pin would run out of memory again
                        self.say_pin_less()
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.starting = False
            # a lazy first start never reached the post-READY __init__ where slot_cv is made (#1527)
            if "slot_cv" in self.__dict__:
                with self.slot_cv:               # #1012: wake the requests that waited through it: they go on with the
                    self.slot_cv.notify_all()    # new engine, or (it did not start) end with a clean EngineDied
        self.info = {**info, **self.info}

    def _parse_done(self, line):
        f = line.split()
        off = "grammar=off" in f                           # 1.0: the reply was not held to its schema to the end
        f = [x for x in f if "=" not in x]
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 14:                                  # the expert tiers (engine 0.1.31+): RAM / file blobs, file MB
            self.last.update(ram_blobs=int(f[11]), file_blobs=int(f[12]), file_mb=float(f[13]))
        if len(f) >= 15:                                  # #471 (engine 0.1.36+): the prompt tokens actually read
            self.last.update(prompt_read=int(f[14]))
        if len(f) >= 16:                                  # #588 (engine 0.1.39+): routed experts read over PCIe
            self.last.update(offloaded=int(f[15]))
        if off:
            self.last.update(grammar_off=True)

    def vram(self, reserve_mib: int | None, timeout: float = 120.0) -> dict:
        """#533: `VRAM <reserve_mib>` between requests (the caller holds the service's FIFO): the engine shrinks its
        expert cache until that much VRAM is free, or grows it back when more is free; None: back to the reserve it
        started with.  -> the engine's figures (expert_slots, expert_cache_mib, vram_free_mib, ...); raises ValueError
        with the engine's reason (e.g. it was not started with --vram-elastic), EngineDied when it ended."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        self.proc.stdin.write("VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}") + "\n")
        self.proc.stdin.flush()
        deadline = time.time() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.time()))
            except queue.Empty:
                raise EngineDied("the engine did not answer the VRAM command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or "the engine refused the VRAM command")
            if line.startswith("VRAM "):
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                self.info["vram"] = out
                return out
            if time.time() > deadline:
                raise EngineDied("the engine did not answer the VRAM command")

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            pln = sampling.get("penalty_last_n")
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            else:
                keys += " penalty_last_n=64"
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune = sampling.get("strata_tune")
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0:
                    keys += f" {k}={float(v)!r}"
            # --aux-cpus for this request: 1 puts the engine's threads that are neither pool workers nor the host on the
            # spare CPUs, 0 leaves them where they were created (true/false or 1/0; the engine started without a spare CPU
            # ignores a 1).  Anything else is not sent.
            ac = tune.get("aux_cpus")
            if isinstance(ac, bool) or (isinstance(ac, (int, float)) and ac in (0, 1)):
                keys += f" aux_cpus={int(ac)}"
            # the DeepSeek-V4.1 engine's decode biases for this request (0 and 0 = exact routing); other engines ignore them
            for k in ("route_bias", "route_bias_file"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 8.0:
                    keys += f" {k}={float(v)!r}"
            for k in ("focus", "focus2"):   # its steering files' strengths (STRATA_FOCUS, STRATA_FOCUS2; 0 = without); ignored when none is loaded
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 2.0:
                    keys += f" {k}={float(v)!r}"
            v = tune.get("experts_skip_drive")   # light experts on the drive are left out (STRATA_EXPERTS_SKIP_DRIVE; 0 = none)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v < 1.0:
                keys += f" experts_skip_drive={float(v)!r}"
            for k in ("accept_lenient", "accept_lenient_answer"):   # drafts kept on a second chance (STRATA_ACCEPT_LENIENT; 0 = off)
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0:
                    keys += f" {k}={float(v)!r}"
            for k in ("route_protect", "route_pool"):   # the smart router's ranks (0 = off)
                v = tune.get(k)
                if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 32:
                    keys += f" {k}={v}"
            # the DeepSeek-V4.1 engine's live decode knobs (ds41_generate's LiveKnobs): SSD read-ahead experts per
            # layer and layers ahead, prefetch slots per layer, the prefetch's P floor, the bias refresh period -
            # for A/Bs inside one loaded server, only with LIVE_KNOBS: they outlive the request
            if not LIVE_KNOBS:
                named = [k for k in LIVE_KNOB_KEYS if tune.get(k) is not None]
                if named:
                    _say_live_knobs(named)
                    tune = {k: v for k, v in tune.items() if k not in LIVE_KNOB_KEYS}
            for k, hi in (("d3_spec", 64), ("d3_spec_ahead", 8), ("d3_pf", 6), ("bias_refresh", 64), ("bias_top", 64)):
                v = tune.get(k)
                if isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= hi:
                    keys += f" {k}={v}"
            v = tune.get("pf_p")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0:
                keys += f" pf_p={float(v)!r}"
        # "strata_checkpoint": false - a one-shot call (a classification, a probe) whose turn no later request
        # extends: no conversation checkpoint for it (#830).  It still reuses a cached prefix.  Absent = as before.
        if sampling.get("strata_checkpoint") is False:
            keys += " ckpt=0"
        # #2228: the pictures' keys (hex, in prompt order): the engine matches a picture by them, not by its embeddings
        ik = sampling.get("strata_img_keys")
        if isinstance(ik, list) and ik and all(isinstance(k, str) and k and all(c in "0123456789abcdef" for c in k)
                                               for k in ik):
            keys += " img_keys=" + ",".join(ik)
        # "strata_prefix" (resolved by Service.resolve_prefix to {"tokens": N}): the first N prompt tokens are a shared
        # prefix - the engine pins the checkpoint there.  Absent or unresolved = as before.
        # #59 "strata_sys_end" (Service.system_end, only with SHARED_PREFIX): where the prompt's system + tools block ends -
        # the DeepSeek-V4.1 engine keeps a restore point there that other conversations share.  Absent = as before.
        se = sampling.get("strata_sys_end")
        if SHARED_PREFIX and isinstance(se, int) and not isinstance(se, bool) and se > 0:
            keys += f" sys_end={se}"
        prefix = sampling.get("strata_prefix")
        if isinstance(prefix, dict):
            pn = prefix.get("tokens")
            if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
                keys += f" pin={pn}"
        score = sampling.get("strata_score")             # local (/v1/decide): the first token's log-probs of these ids
        if isinstance(score, list) and score and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0
                                                     for t in score):
            keys += " score=" + ",".join(str(t) for t in score)
        return keys + StrataEngine.projection_key(sampling) + bias_api.engine_key(sampling.get("logit_bias"))

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    def _send(self, text: str):
        btrace("send>", text[:60])
        try:
            with self.wlock:
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
        except (OSError, AttributeError):                # the pipe is gone (or a restart's close() took the process):
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None

    def _control(self, cancel, on_token, stop_when=None, on_quiet=None):
        """Reads the control lines of the request on them (GEN / BGEN), yielding None heartbeats.  Calls on_token(id)
        for each `T`; returns ("done", None) at DONE, or ("badm", continues) at BADM (after DONE).  `stop_when()`
        true sends STOP once (the request is then read to its DONE).  `on_quiet()` runs whenever the engine has been
        quiet for half a second: between two PP lines of a read whose chunks take longer than that."""
        stopped = False
        beat = time.monotonic()
        while True:
            try:
                # A client can leave before the first PP/token.  Poll its Event as often as _take_control does;
                # the ten-second HTTP heartbeat is independent of how promptly STOP reaches the engine.
                line = self.lines.get(timeout=0.5)
            except queue.Empty:
                if cancel.is_set() and not stopped:
                    self._send("STOP")
                    stopped = True
                if on_quiet is not None:
                    on_quiet()
                if time.monotonic() - beat >= 10.0:
                    beat = time.monotonic()
                    yield None
                continue
            beat = time.monotonic()
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            if not line.startswith(("PP ", "INFO")):
                btrace("ctl<", self._ctl_mode, line.strip()[:60])
            if line.startswith("T "):
                on_token(int(line[2:]))
                if not stopped and (cancel.is_set() or (stop_when is not None and stop_when())):
                    self._send("STOP")
                    stopped = True
                yield False                              # a token is pending (not a heartbeat)
            elif line.startswith("PP "):
                f = line.split()
                if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                    self.progress = (int(f[1]), int(f[2]))
                    self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                    self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                if not stopped and cancel.is_set():
                    # #879: a Stop during the prompt read went out only after the first token (or after 10 s of
                    # silence, which a stream of PP lines never allows): the engine read the whole prompt first
                    self._send("STOP")
                    stopped = True
                yield None
            elif line.startswith("DONE"):
                self._parse_done(line)
                self._last_done = line
            elif line.startswith("BADM "):
                f = line.split()
                self._ctl_result = ("badm", len(f) >= 3 and f[2] == "1")
                return
            elif line.startswith("YIELDED "):            # the read gave way (BYIELD): <slot> <tokens read>
                f = line.split()
                if len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
                    self._yielded = (int(f[1]), int(f[2]))
            elif line.startswith("ERR"):
                self._ctl_erred = True                   # #1059: the engine refused it and is idle: no DONE follows
                raise ValueError(line[4:].strip())
            if line.startswith("DONE") and self._ctl_mode == "solo":
                self._ctl_result = ("done", None)
                return

    def _done_finish(self) -> str | None:
        """The finish field of the DONE line the control lines read last (None: none since it was cleared)."""
        f = (getattr(self, "_last_done", None) or "").split()
        return f[5] if len(f) > 5 else None

    def _drain_control(self, until: str, timeout: float = 300.0, born: int | None = None):
        """After a consumer left early: read the control lines up to the next `until` line (DONE or BADM) so the next
        request does not read this one's leftovers.  Returns that line (None: the engine ended or never answered).
        `born`: the engine process (self.gen) the request started on; once that one is gone there is nothing to
        drain - its end line was read already (by the request's own EngineDied), and waiting for another one held
        a request that had failed for the whole 300 s (#1012), or read the lines of the engine that replaced it."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                line = self.lines.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
            except queue.Empty:
                continue
            if line is None:
                return None
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
        return None

    def _apply_bdone(self, f: list[str]) -> None:
        """`BDONE <slot> <produced> <finish> <ms>` into this request's figures."""
        if len(f) >= 5 and isinstance(self.last, dict):
            self.last = {**self.last, "finish": f[3], "decode_ms": float(f[4]),
                         "generated": int(f[2]) if f[2].isdigit() else self.last.get("generated")}

    def _bdone_after_eos(self, slot: int, wait_s: float = 2.0):
        """#1869: a request in a slot whose consumer left at the stop token has its BDONE right behind it (the engine prints it
        in the same window).  Read it here, so the request's figures are the slot leg's (the background wait would eat it,
        and the request kept the admission's single token).  None when it does not come in `wait_s`: then the background
        wait takes over."""
        if slot >= len(self.slot_q):
            return None
        end = time.monotonic() + wait_s
        while time.monotonic() < end:
            try:
                line = self.slot_q[slot].get(timeout=max(0.05, end - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                return None
            if line.startswith("BDONE "):
                return line
        return None

    def _release_slot_when_done(self, slot: int, stream: list[int] | None = None):
        """A slot whose consumer left (a stop token, a stop string, a disconnect): BSTOP it and free it once the engine
        says BDONE (in the background).  `stream`: the prompt and every token of it so far - with the tokens still to
        come before BDONE, all but the last are what the slot holds then (the next turn of its conversation)."""
        if slot >= len(self.slot_q):                    # the engine restarted with fewer slots: this one is gone
            with self.slot_cv:
                self.slot_claims.discard(slot)
            return
        try:
            self._send(f"BSTOP {slot}")
        except EngineDied:
            pass
        q, busy, held = self.slot_q[slot], self.slot_busy, self.slot_held   # this process's: restart() replaces them
        releasing = self.slot_releasing
        with self.slot_cv:
            # #100: the request's claim passes to this BDONE wait in one step, before the wait can run.  A reply that
            # ended on its stop token has its BDONE queued already, so the wait frees the slot at once and the next
            # request claims it; the caller used to drop "its" claim after this returned - the NEW owner's - and the
            # orphan reaper (#1603) then freed a slot that was decoding: a third request's BGEN refused, a 503.
            releasing.add(slot)
            self.slot_claims.discard(slot)

        def wait():
            end = time.monotonic() + 600.0
            tail = list(stream or [])
            while time.monotonic() < end:
                try:
                    line = q.get(timeout=5.0)
                except queue.Empty:
                    continue
                if line is None:
                    tail = []
                    break
                if line.startswith("BT "):
                    try:
                        tail.append(int(line.split()[2]))
                    except (IndexError, ValueError):
                        tail = []
                if line.startswith("BDONE "):
                    if line.split()[3:4] == ["nonfinite"]:   # #879: the engine dropped the slot's state
                        tail = []
                    break
            held[slot] = tail[:-1] if stream and tail else []
            with self.slot_cv:
                busy[slot] = False
                releasing.discard(slot)
                self.slot_cv.notify_all()
        threading.Thread(target=wait, daemon=True).start()

    BGEN_REFUSALS_MAX = 6    # #1994: how often one request tries another slot after the engine refused a BGEN
    SLOT_PARK_S = 2.0        # ... and how long a refused slot stays out of the picks

    def _park_slot(self, slot: int) -> None:
        """#1994: the engine refused a BGEN for `slot`.  Keep it busy here for SLOT_PARK_S (no request owns it), then
        give it back: the engine's view has caught up, or the next refusal parks it again."""
        with self.slot_cv:
            self.slot_claims.discard(slot)
            self.slot_busy[slot] = True
        busy = self.slot_busy

        def free():
            with self.slot_cv:
                if slot not in self.slot_claims and slot not in self.slot_releasing:
                    busy[slot] = False
                self.slot_cv.notify_all()
        t = threading.Timer(self.SLOT_PARK_S, free)
        t.daemon = True
        t.start()

    ORPHAN_SLOT_S = 3.0   # #1603: a busy flag nobody owns this long is a leak and is given back

    def _reap_orphan_slots(self) -> list[int]:
        """#1603: free the slots whose busy flag has no owner (no request holds or reserves them and no BDONE wait is
        running for them).  The caller holds slot_cv.  A flag that leaked kept every later request waiting for a slot
        that nothing would free - with nothing running, nothing queued and nothing for the frozen-engine check to see.
        A slot is only given back after it has looked ownerless for ORPHAN_SLOT_S, so a flag set a moment before its
        owner registers is never taken."""
        now = time.monotonic()
        freed = []
        for b, busy in enumerate(self.slot_busy):
            if busy and b not in self.slot_claims and b not in self.slot_releasing:
                first = self._orphan_seen.setdefault(b, now)
                if now - first >= self.ORPHAN_SLOT_S:
                    self.slot_busy[b] = False
                    self._orphan_seen.pop(b, None)
                    freed.append(b)
            else:
                self._orphan_seen.pop(b, None)
        if freed:
            print(f"[strata] parallel: slot(s) {', '.join(map(str, freed))} were marked busy with no request using them "
                  "(issue #1603); freed, the waiting request goes on", flush=True)
            self.slot_cv.notify_all()
        return freed

    YIELDS_MAX = 2   # #656: how often one request's prompt read gives way to a shorter waiting one

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None):
        """Waits for the control lines (one prompt read at a time), yielding None heartbeats; False when cancelled.
        `after_epoch`: a request whose read gave way lets the requests waiting then go first."""
        entry = [plen]
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
        beat = time.monotonic()
        try:
            while True:
                if not self.alive() and not getattr(self, "starting", False):
                    # #1012: the engine is gone and nobody is starting it again: this request was not sent, so it
                    # ends now (a clean 503) instead of waiting for control lines nothing will answer on.  While a
                    # restart is under way it keeps waiting and goes on with the new engine.
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                if turn and self.ctl.acquire(timeout=0.5):
                    if self.alive():
                        break
                    self.ctl.release()                  # it died (or is being restarted) while this one was getting
                    turn = False                        # the lines: not the engine this request was meant for
                if not turn:
                    with self.slot_cv:
                        # The epoch or waiter count may have changed after the earlier check: test again under the
                        # condition lock before waiting, or a notify_all sent in between is lost (upstream Xolotl #79)
                        eligible = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                        if not eligible or not self.alive():
                            self.slot_cv.wait(timeout=0.5)
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:     # a heartbeat every 10 s, as the engine's own wait
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                previous_waiting = self.waiting
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
                if previous_waiting > 1 and self.waiting <= 1:
                    self.slot_cv.notify_all()   # the remaining fairness waiter is eligible now
        with self.slot_cv:
            self.ctl_epoch += 1
            self.slot_cv.notify_all()
        return True

    SOLO_AGAIN_MAX = 2      # how often a request left alone in a slot goes back to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... only with at least this many tokens still allowed (max_tokens)

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """A request decoding in a slot that is alone now (no other slot busy, nobody waiting) goes back to the solo
        path with its MTP drafts: the engine continues it from the slot's sessions (its slot cache; INFO
        slot_cache=1).  STRATA_PARALLEL_SOLO=0 keeps it in the slot."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or os.environ.get("STRATA_PARALLEL_SOLO") == "0"):
            return False
        with self.slot_cv:
            return sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0

    def _shorter_waiting(self, plen: int) -> bool:
        """#656: someone waits for the control lines with a prompt under half this one's: worth giving way to."""
        with self.slot_cv:
            return any(e[0] * 2 <= plen for e in self.wait_lens)

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None):
        """--batch.  Alone (no slot busy, nobody waiting): the solo path (GEN, with drafts: the fastest stream)
        - and when another request arrives meanwhile, this one is STOPped and continues in a batch slot (BGEN with
        its prompt + what it generated: the engine reuses that prefix).  Otherwise: BGEN into a free slot, then the
        slot's own BT lines until BDONE.  Several requests run at once; the control lines (prompt reading, admission)
        are taken one request at a time - and a long prompt read gives way at a chunk boundary to a waiting request
        with a much shorter prompt (#656: `BYIELD <slot>`; the part read waits in a slot and the read goes on after).
        A consumer that stops early leaves the engine in step: the solo request is STOPped and read to its DONE, an
        admission to its BADM, a slot is BSTOPped and freed at its BDONE."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress, self.progress_ms, self.reused = None, 0, 0
        born = self.gen                                 # the engine process this request is sent to
        keys = self.sampling_keys(sampling or {})
        out: list[int] = []
        pending: list[int] = []
        prompt, left = list(ids), int(max_new)
        reused0 = None      # the first read's reused tokens: a continued leg's count includes this request's own output
        carry = {}          # #1869: the figures of the legs that ended in a hand-back to the solo path (the final DONE adds to them)
        ok = yield from self._take_control(cancel, len(prompt))
        if not ok:
            return
        holding, born = True, self.gen                  # (the engine it now has the control lines of)
        btrace("ctl acquired")
        slot, gen0, reserved = None, None, None
        phase = "none"            # solo -> (admit -> slot) ; "done" once the engine has finished with this request
        stop_sent = False
        yields, solo_again, refused = 0, 0, 0
        admit_wait, admit_since, admit_said = False, 0.0, False   # #1603: waiting for a slot, since when, said
        try:
            while True:   # a request in a slot that is left alone goes back to the solo path
                if not holding:
                    ok = yield from self._take_control(cancel, len(prompt))
                    if not ok:
                        return
                    holding, born = True, self.gen                  # (the engine it now has the control lines of)
                with self.slot_cv:
                    alone = not any(self.slot_busy) and self.waiting == 0
                if alone and left > 1:
                    head = f"GENI {left}{keys} {embeddings}" if embeddings else f"GEN {left}{keys}"
                    self._last_done = None                  # (#879: this request's DONE decides below)
                    self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():
                        with self.slot_cv:
                            return self.waiting > 0

                    def give_way():   # at a PP line, and between two far apart (the engine takes it at its next boundary)
                        nonlocal reserved
                        if (reserved is None and not out and not embeddings and yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            with self.slot_cv:          # the slot the part read will wait in
                                reserved = self.pick_slot(prompt)
                                if reserved is not None:
                                    self.slot_busy[reserved] = True
                                    self.slot_claims.add(reserved)
                            if reserved is not None:
                                self._send(f"BYIELD {reserved}")
                    for x in self._control(cancel, pending.append, stop_when=others, on_quiet=give_way):
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:                       # a heartbeat (False: a token, flushed above)
                            give_way()
                            yield None
                    phase = "none"                          # its DONE is read
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._done_finish() == "nonfinite":    # #879 (never promoted to a slot)
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        slot, reserved = reserved, None     # gave way: the read goes on in that slot (below)
                    elif reserved is not None:              # it did not give way: the slot is free again
                        with self.slot_cv:
                            self.slot_busy[reserved] = False
                            self.slot_claims.discard(reserved)
                            self.slot_cv.notify_all()
                        reserved = None
                    if slot is None:
                        finish = (self.last or {}).get("finish") if isinstance(self.last, dict) else None
                        left = int(max_new) - len(out)
                        if cancel.is_set() or left <= 0 or finish in ("stop", "length") or (out and out[-1] in EOS_IDS):
                            return
                        if reused0 is None:
                            reused0 = (self.last or {}).get("reused")
                        carry_leg(carry, self.last)         # #1869: the solo leg's figures; the slot's admission (a copy of
                                                            # the held prefix: prompt_read 1) and BDONE replace them
                        prompt = list(ids) + out            # promoted: it continues in a batch slot from here
                while True:
                    if slot is None:
                        # a free slot (they free themselves at BDONE, which needs no control lines): the one that holds
                        # the start of this prompt (its conversation's last turn), else the one used longest ago.
                        # With none free the control lines are given back while waiting: a slot can be held by a read
                        # that gave way (BYIELD) and needs them to go on, so waiting with them is a deadlock - long,
                        # long, short at 0.25 s steps under parallel: 2 (ENGINE_REVIEW finding 1, reproduced in 0.1.41).
                        while True:
                            with self.slot_cv:
                                slot = self.pick_slot(prompt)
                                if slot is not None:
                                    self.slot_busy[slot] = True
                                    self.slot_claims.add(slot)
                                    if admit_wait:
                                        admit_wait = False
                                        self.admitting = max(0, self.admitting - 1)
                                    break
                                if not admit_wait:          # #1603: counted while it waits for a slot (it holds no
                                    admit_wait, admit_since = True, time.monotonic()   # control lines then)
                                    self.admitting += 1
                            if holding:
                                self.ctl.release()
                                holding = False
                            with self.slot_cv:
                                if self.pick_slot(prompt) is None:
                                    if (ENGINE_STALL_S or 0) > 0 and time.monotonic() - admit_since >= ENGINE_STALL_S:
                                        # the stall check of #1317 only watches a request on the control lines; one
                                        # waiting here is covered by looking for a slot nobody owns, and by saying so
                                        if not admit_said:
                                            admit_said = True
                                            busy = [b for b, v in enumerate(self.slot_busy) if v]
                                            print(f"[strata] parallel: a request has waited {time.monotonic() - admit_since:.0f} s "
                                                  f"for a free slot (busy: {busy}, in use: {sorted(self.slot_claims)}, "
                                                  f"ending: {sorted(self.slot_releasing)}) (issue #1603)", flush=True)
                                    self._reap_orphan_slots()
                                if self.pick_slot(prompt) is None:
                                    self.slot_cv.wait(timeout=1.0)
                            if cancel.is_set():
                                return
                            if not holding:
                                ok = yield from self._take_control(cancel, len(prompt))
                                if not ok:
                                    return
                                holding, born = True, self.gen
                    if self._yielded is not None:           # it gave way: the others waiting then go first
                        self.slot_held[slot] = list(prompt[:self._yielded[1]])
                        self._yielded = None
                        yields += 1
                        self.ctl.release()
                        holding = False
                        with self.slot_cv:
                            epoch = self.ctl_epoch
                        ok = yield from self._take_control(cancel, len(prompt), after_epoch=epoch)
                        if not ok:
                            return
                        holding, born = True, self.gen                  # (the engine it now has the control lines of)
                    while not self.slot_q[slot].empty():
                        self.slot_q[slot].get_nowait()
                    head = f"BGENI {slot} {left}{keys} {embeddings}" if embeddings else f"BGEN {slot} {left}{keys}"
                    live = {"slot": slot, "state": "reading", "prompt_tokens": len(prompt), "generated": 0,
                            "started": time.time(), "first_token": None}
                    self.slot_live[slot] = live
                    self._last_done = None                  # (#879: this admission's DONE decides below)
                    self._send(f"{head} {','.join(str(int(t)) for t in prompt)}")
                    self.slot_held[slot] = []               # the admission overwrites what the slot held
                    phase = "admit"
                    self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                    self._ctl_erred = False
                    asked = False

                    def ask():        # as give_way above, for the slot this admission reads into
                        nonlocal asked
                        if (not asked and not embeddings and yields < self.YIELDS_MAX and
                                self._shorter_waiting(len(prompt))):
                            self._send(f"BYIELD {slot}")
                            asked = True
                    try:
                        for x in self._control(cancel, pending.append, on_quiet=ask):
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                ask()
                                yield None
                    except ValueError as e:
                        # #1994: the engine says this slot is not free (its view and ours differ for a moment, or a
                        # slot it still holds).  That is not the request's fault and nothing was read: park the slot
                        # for a moment (busy here too), and wait for another one - never a 400 for the conversation.
                        if not (self._ctl_erred and str(e).startswith("BGEN:") and left >= 1 and not cancel.is_set()):
                            raise
                        refused += 1
                        print(f"[strata] parallel: the engine refused slot {slot} ({e}); trying another slot "
                              f"({refused}/{self.BGEN_REFUSALS_MAX}) (issue #1994)", flush=True)
                        if refused > self.BGEN_REFUSALS_MAX:
                            raise GpuBusy("the engine's batch slots are not free right now; try again in a moment",
                                      retry_after=5) from e
                        self.slot_live[slot] = None
                        self.slot_held[slot] = []
                        phase = "none"
                        self._ctl_erred = False
                        self._park_slot(slot)
                        slot = None
                        continue
                    cont = bool(self._ctl_result and self._ctl_result[1])
                    phase = "slot" if cont else "none"
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if not cont and self._done_finish() == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    if not cont and self._yielded is not None and self._yielded[0] == slot and not cancel.is_set():
                        continue                            # gave way: again once the shorter request is in
                    break
                self.ctl.release()
                holding = False
                if not cont:
                    return
                live.update(state="decoding", first_token=time.time(), generated=len(out))
                gen0 = len(out) - 1                         # the admission's own token: the slot feeds it first
                going_solo = False
                while True:
                    try:
                        line = self.slot_q[slot].get(timeout=10.0)
                    except queue.Empty:
                        if cancel.is_set() and not stop_sent:
                            self._send(f"BSTOP {slot}")
                            stop_sent = True
                        yield None
                        continue
                    if line is None:
                        phase = "none"
                        raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                    if line.startswith("BT "):
                        t = int(line.split()[2])
                        out.append(t)
                        live["generated"] = len(out)
                        if cancel.is_set():
                            if not stop_sent:
                                self._send(f"BSTOP {slot}")
                                stop_sent = True
                            continue
                        yield t
                        if not going_solo and not stop_sent and self._may_go_solo(int(max_new) - len(out), solo_again,
                                                                                  embeddings):
                            self._send(f"BSTOP {slot}")         # alone now: on with the drafts (below)
                            going_solo = True
                    elif line.startswith("BDONE "):
                        phase = "none"
                        f = line.split()
                        self._apply_bdone(f)
                        # what the slot's sessions hold now: the prompt and every token fed (all but the last one)
                        self.slot_held[slot] = list(prompt) + out[gen0:-1] if len(out) > gen0 else []
                        if f[3:4] == ["nonfinite"]:              # #879: the engine dropped the slot's state
                            self.slot_held[slot] = []
                            raise EngineNonFinite("the engine's logits became non-finite (#879)")
                        if (going_solo and f[3:4] == ["cancel"] and not cancel.is_set() and len(out) < int(max_new)
                                and not (out and out[-1] in EOS_IDS)):
                            # the solo path continues it: the engine copies the slot's sessions back (all but the
                            # last token are in them) and decodes with MTP drafts again
                            carry_leg(carry, self.last)         # #1869: the solo path's DONE replaces these figures
                            self.slot_live[slot] = None
                            self.slot_used[slot] = time.time()
                            with self.slot_cv:
                                self.slot_busy[slot] = False
                                self.slot_claims.discard(slot)
                                self.slot_cv.notify_all()
                            slot, gen0 = None, None
                            if reused0 is None:
                                reused0 = (self.last or {}).get("reused")
                            prompt, left = list(ids) + out, int(max_new) - len(out)
                            solo_again += 1
                            btrace("back to the solo path")
                            break
                        return
        finally:
            # a consumer that left early (or an error): keep the engine and this server in step
            btrace("finally phase", phase, "slot", slot, "holding", holding)
            try:
                if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                    phase = "none"                      # #1012: its engine is gone: nothing to stop or drain
                if phase in ("solo", "admit") and self._ctl_erred:
                    phase = "none"                      # #1059: it ended on the engine's ERR: no DONE to wait 300 s for
                if phase == "solo":
                    self._send("STOP")
                    self._drain_control("DONE", born=born)
                elif phase == "admit":
                    line = self._drain_control("BADM", born=born)
                    if line and line.startswith("BADM ") and line.split()[2:3] == ["1"]:
                        phase = "slot"
            except EngineDied:
                pass
            bdone_in = False
            if phase == "slot" and slot is not None and out and out[-1] in EOS_IDS and self.gen == born:
                bd = self._bdone_after_eos(slot)            # (#1869) the slot's figures, not the admission's
                if bd is not None:
                    self._apply_bdone(bd.split())
                    bdone_in = True
            if reused0 is not None and isinstance(self.last, dict):
                self.last = {**self.last, "reused": reused0}
            if carry and isinstance(self.last, dict):
                self.last = add_carry(carry, self.last)
            if holding:
                self.ctl.release()
            if admit_wait:
                with self.slot_cv:
                    self.admitting = max(0, self.admitting - 1)
            if reserved is not None:
                with self.slot_cv:
                    self.slot_busy[reserved] = False
                    self.slot_claims.discard(reserved)
                    self.slot_cv.notify_all()
            if slot is not None:
                self.slot_live[slot] = None
                self.slot_used[slot] = time.time()
                if phase == "slot" and bdone_in:
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    self.slot_held[slot] = stream[:-1] if stream else []     # as the BDONE wait leaves it
                    with self.slot_cv:
                        self.slot_busy[slot] = False
                        self.slot_claims.discard(slot)
                        self.slot_cv.notify_all()
                elif phase == "slot":
                    self.slot_held[slot] = []
                    stream = list(prompt) + out[gen0:] if gen0 is not None and len(out) > gen0 else None
                    self._release_slot_when_done(slot, stream)    # freed at its BDONE (it takes the claim)
                else:
                    with self.slot_cv:
                        self.slot_busy[slot] = False
                        self.slot_claims.discard(slot)
                        self.slot_cv.notify_all()

    slot_groups = 1         # --batch-groups (set when the engine starts)
    SLOT_PREFIX_MIN = 512   # a held prefix shorter than this is not worth unbalancing the pipeline's groups

    def pick_slot(self, prompt: list[int]) -> int | None:
        """A free slot for `prompt` (the caller holds slot_cv): the one whose held tokens are the longest start of the
        prompt (the engine then reads only the rest), else an empty one, else the one used longest ago - so the
        conversations other slots hold stay for their next turns.  None: every slot is busy."""
        free = [b for b in self.slot_order if not self.slot_busy[b]]
        if not free:
            return None
        gs = getattr(self, "slot_gs", 0)
        if gs:
            # pipelined groups: the engine keeps no pipelined slot as a conversation cache, so nothing is worth keeping
            # free for a next turn.  A group's window spans its slots up to its last busy one, so first fill a hole
            # below a busy slot of the same group (it costs no extra row), then follow the spreading order
            # (reported on #793: least-recently-used picks left leading holes, [_ B], that cost a whole row each)
            def fills_hole(b):
                g0 = b - b % gs
                return any(self.slot_busy[x] for x in range(b + 1, g0 + gs))
            return min(free, key=lambda b: (not fills_hole(b), self.slot_order.index(b)))
        def held_prefix(b):
            h = self.slot_held[b]
            return len(h) if h and len(h) < len(prompt) and prompt[:len(h)] == h else 0
        best = max(free, key=held_prefix)
        # without --batch-groups a held prefix of any length is taken, as before
        if held_prefix(best) >= (self.SLOT_PREFIX_MIN if self.slot_groups > 1 else 1):
            return best
        # with --batch-groups: the group with the fewest busy slots first, so the requests spread over the
        # pipeline's stages (two requests in one group leave the other stage idle); then empty, then least recent
        busy_in = {}
        for b in range(self.batch):
            if self.slot_busy[b]:
                busy_in[self.slot_group[b]] = busy_in.get(self.slot_group[b], 0) + 1
        return min(free, key=lambda b: (busy_in.get(self.slot_group[b], 0) if self.slot_groups > 1 else 0,
                                        bool(self.slot_held[b]), self.slot_used[b]))

    def slots_view(self) -> list[dict]:
        """/metrics: each batch slot - idle (with the tokens it holds for a next turn), reading or decoding."""
        now, view = time.time(), []
        for b in range(self.batch):
            r = self.slot_live[b]
            if r is None:
                view.append({"slot": b, "state": "idle", "held_tokens": len(self.slot_held[b])})
                continue
            ft = r.get("first_token")
            view.append({"slot": b, "state": r["state"], "prompt_tokens": r["prompt_tokens"],
                         "generated": r["generated"], "elapsed_s": round(now - r["started"], 1),
                         "tok_s": round(r["generated"] / max(1e-6, now - ft), 1) if ft else None})
        return view

    def drop(self, hold: Hold, now: bool = False) -> None:
        """Forget a paused answer that nobody waits for any more.  Any thread: the line goes out with the next request
        or the end of the running one, since only the one that has the turn writes to the engine (`now`: it has it)."""
        self.drops.append(hold.id)
        if now:
            self._send_drops(self.proc)

    def _send_drops(self, proc) -> None:
        while self.holds and self.drops and proc is self.proc:
            try:
                proc.stdin.write(f"DROP {self.drops.popleft()}\n")
                proc.stdin.flush()
            except (OSError, ValueError, AttributeError, IndexError):      # it ended: its held answers went with it
                return

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, hold: Hold | None = None, others=None):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new.
        `hold`: this answer may be paused (hold.pause), and goes on from its last pause; only with self.holds.
        `others`: the ids of waiting prompts the engine may read in the same batch (STRATA_READ_TOGETHER; INFO together=)."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        bias_api.validate_request(sampling or {}, self, None)
        if getattr(self, "batch", 0):
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings)
            return
        self.progress, self.progress_ms, self.reused = None, 0, 0
        self.prefill_tok_s_mean = None
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        info = getattr(self, "info", None)
        held = grammar_api.engine_key(sampling, info)   # 1.0: a reply held to a JSON schema
        keys = self.sampling_keys(penalty_api.without(sampling or {}, info)) + penalty_api.engine_key(sampling, info) + held
        head = f"GENI {int(max_new)}{keys} {embeddings}" if embeddings else f"GEN {int(max_new)}{keys}"
        if hold is not None:
            hold.start()
            if embeddings or held or not self.holds:             # an engine without it must never see the key or its STOP
                hold = None
            else:
                head += f" hold={hold.id}"
        if others and not embeddings and not held:
            head += " with=" + ";".join(",".join(str(int(t)) for t in o) for o in others)
        self._send_drops(self.proc)
        try:
            self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
            self.proc.stdin.flush()
            if timing.ON:
                timing.stamp("sent")
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False
        sent_to = self.proc       # 0.95: an early STOP goes to this engine only, never to one a restart started since
        # #481: how long the engine may stay silent from here.  Until the first line: the request's first prompt
        # chunk at the slowest prompt reading on top of silence_s; a PP line resets it to its own chunk's time.
        silence = float(self.silence_s or 0)
        allow = silence + min(len(ids), PP_CHUNK_MAX) / PP_FLOOR_TOK_S if silence > 0 else 0.0
        heard, read_to = time.monotonic(), 0
        beat = heard
        stall_s = ENGINE_STALL_S or 0.0
        stall_state: dict = {}
        try:
            while True:
                wait = 10.0
                if allow > 0:
                    wait = min(wait, allow - (time.monotonic() - heard))
                    if wait <= 0:
                        done = True                       # no STOP and no drain: nothing is listening
                        raise self._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during "
                                           "the request")
                try:
                    line = self.lines.get(timeout=min(wait, 0.5))
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if stall_s > 0:
                        try:
                            self._stall_check(heard, stall_state, stall_s)
                        except EngineSilent:
                            done = True                   # as above: nothing is listening
                            raise
                    if allow > 0 and time.monotonic() - heard >= allow:
                        continue                          # enforce the expired deadline before another heartbeat
                    if time.monotonic() - beat >= 10.0:
                        beat = time.monotonic()
                        yield None                        # polling cancellation does not add HTTP heartbeats
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()                  # any line is output: T, PP, RESUME, INFO ...
                if timing.ON:
                    timing.stamp("first line")
                beat = heard
                if stall_state:
                    stall_state.clear()
                if line.startswith("SCORE"):              # local (/v1/decide): SCORE id:lp ... top=id:lp
                    out = (sampling or {}).get("strata_score_out")
                    if isinstance(out, dict):
                        out.update(parse_score_line(line))
                    continue
                if line.startswith("T "):
                    allow = silence
                    if cancel.is_set():
                        return
                    yield int(line[2:])
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        self.progress = (int(f[1]), int(f[2]))             # prompt progress, one per chunk: also a heartbeat (the
                        self.progress_ms = float(f[3]) if len(f) >= 4 else 0.0
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                        rate, chunk = self.prefill_tok_s_mean or 0.0, int(f[1]) - read_to
                        read_to = int(f[1])
                        if silence > 0 and rate > 0 and chunk > 0:   # #481: the next chunk, as long as this one
                            allow = max(silence, PP_SLACK * chunk / rate)
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("RESUME "):          # the reused tokens: the first chunk starts after them
                    try:
                        read_to = self.reused = int(line.split()[1])
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    if self.last.get("finish") == "nonfinite":   # #879
                        raise EngineNonFinite("the engine's logits became non-finite (#879)")
                    return
                elif line.startswith("ERR"):
                    done = True
                    raise ValueError(line[4:].strip())
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                # 0.95: only the engine this request was sent to, and a closed pipe (ValueError) or a cleared one
                # (AttributeError) is no error here - it must not replace the request's own outcome
                pausing = hold is not None and hold.pause and not cancel.is_set()
                if hold is not None:
                    hold.pause = pausing
                if self.can_stop and sent_to is not None and sent_to is self.proc:
                    try:
                        sent_to.stdin.write("STOP hold\n" if pausing else "STOP\n")
                        sent_to.stdin.flush()
                    except (OSError, ValueError, AttributeError):
                        pass
                # #481: never an untimed wait here - it holds the request FIFO, and an engine that lost step never
                # answers.  An engine that honours STOP gets the current allowance in all (a STOP during a prompt
                # chunk is seen after it); an older one runs on to max_new, so each line only has to come in time.
                heard = time.monotonic()
                while True:
                    left = allow - (time.monotonic() - heard) if allow > 0 else None
                    try:
                        if left is not None and left <= 0:
                            raise queue.Empty
                        line = self.lines.get(timeout=left)
                    except queue.Empty:
                        raise self._silent("the engine did not finish the request after it was stopped (STOP) "
                                           f"within {allow:.0f} s") from None
                    if line is None or line.startswith("ERR"):
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        break
                    if pausing and line.startswith("T "):
                        hold.unread += 1
                    elif pausing and line.startswith("HELD "):
                        hold.kept = line.split()[1] == str(hold.id)
                    if not self.can_stop:
                        heard = time.monotonic()
            self._send_drops(sent_to)

    def _activity(self) -> tuple[float, int] | None:
        """#1317: (CPU seconds, I/O bytes) the engine process has used so far, or None when they cannot be read."""
        try:
            import psutil
            pr = psutil.Process(self.proc.pid)
            t = pr.cpu_times()
            io = pr.io_counters()
            return (t.user + t.system, io.read_bytes + io.write_bytes)
        except Exception:  # noqa: BLE001 - psutil missing, the process gone, no permission: no reading
            return None

    def _stall_check(self, heard: float, state: dict, stall_s: float) -> None:
        """#1317: called while the engine is silent.  Takes a baseline soon after the last line, and at stall_s of silence
        compares: no CPU and no I/O in all that time -> the engine is ended (EngineSilent); work going on -> one warning."""
        age = time.monotonic() - heard
        if state.get("base") is None:
            state["base"] = self._activity()
            return
        if age < state.get("next", stall_s) or state["base"] is None:
            return
        now = self._activity()
        try:
            gpu_working = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu_working = False
        if now is not None and not gpu_working and engine_frozen(state["base"], now):
            raise self._silent(f"the engine said nothing for {age:.0f} s and used no CPU or disk in that time (frozen; "
                               "STRATA_ENGINE_STALL_S sets this, 0 = off)")
        if now is not None:   # working: look again after another window from here, and say so once
            state["base"], state["next"] = now, age + stall_s
            if not state.get("warned"):
                state["warned"] = True
                print(f"[strata] the engine has said nothing for {age:.0f} s but is still working; it is not ended (the "
                      "limit is engine_silence_s). If it is stuck, \"engine_silence_s\" can be set lower.", flush=True)
        else:
            state["next"] = float("inf")   # no reading (psutil missing): nothing to decide on

    def _silent(self, what: str) -> EngineSilent:
        """#481: end an engine that lost step with the server (its main thread waits for a command the server never
        sends), so the next request starts it again: killed now, its GPU and RAM go back with the process."""
        self.silent_note = ("The engine and the server lost step (issue #481; a very slow PC can raise "
                            "\"engine_silence_s\" in the config, 0 = wait forever). If it happens again, please add "
                            "the end of the engine log to github.com/Niko1221/Strata/issues/481.")
        self.ended = True                               # not alive from now: the next request restarts it
        proc = self.proc
        try:
            proc.kill()
            proc.wait(timeout=20)                       # restart() -> close() handles one that is still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass
        return EngineSilent(f"{what}; the server ended the engine")

    def session_file(self, action: str, path: str) -> dict:
        """Disk sessions: `SAVE <path>` / `RESTORE <path>` between requests (the caller holds the service FIFO).
        -> {"tokens", "bytes", "ms"}.  SessionRefused (kind, published) when the engine refused or failed the file and
        is still in step (`SERR <kind> <0|1> <reason>`).  Any line this exchange does not allow - an unknown or
        malformed one, a bare ERR, an answer with negative counts or a non-finite time - means the two sides lost
        step: the engine is ended (EngineDied) and the next request starts it again.  EngineDied also when it ended
        by itself (a restore transfer that failed after the device state changed ends it on purpose: FATAL), and
        EngineSilent (#481) when it printed nothing valid for engine_silence_s - a SESSION progress line (one per
        block of the file moved, at most 16 MiB) counts only when its numbers are.  `SWAIT <phase> <seconds>` announces
        a step that blocks in one call (a flush, the device transfer): until the next line the wait is that step's
        explicit allowance (at most SESSION_WAIT_MAX_S) when it is longer than engine_silence_s - no more, so a step
        that never ends is still ended."""
        if action not in ("save", "restore") or any(c in path for c in "\r\n\0"):
            raise ValueError("invalid session command")
        try:
            self.proc.stdin.write(f"{'SAVE' if action == 'save' else 'RESTORE'} {path}\n")
            self.proc.stdin.flush()
        except OSError:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        silence = float(self.silence_s or 0)
        heard = time.monotonic()
        want = "SAVED" if action == "save" else "RESTORED"

        def out_of_step(line: str) -> EngineDied:
            self.ended = True                               # not alive from now: the next request restarts it
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, AttributeError, subprocess.TimeoutExpired):
                pass
            return EngineDied(f"the engine answered a session {action} with {line.strip()[:200]!r}; "
                              "the server ended the engine")

        def count(s: str) -> int:
            if not s.isdigit():                             # no sign, no blank, no fraction
                raise ValueError
            return int(s)

        last_done = -1
        allow = 0.0                                         # the announced blocking step's allowance, seconds
        while True:
            limit = max(silence, allow)
            left = limit - (time.monotonic() - heard) if silence > 0 else None
            try:
                if left is not None and left <= 0:
                    raise queue.Empty
                line = self.lines.get(timeout=left)
            except queue.Empty:
                raise self._silent(f"the engine said nothing for {limit:.0f} s during a session {action}"
                                   + (f" (in a blocking step allowed {allow:.0f} s)" if allow > silence else "")) from None
            if line is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            f = line.split()
            head = f[0] if f else ""
            if head == "SESSION":                          # a large file moving: progress, and a heartbeat
                try:
                    if len(f) != 3:
                        raise ValueError
                    done, total = count(f[1]), count(f[2])
                    if done > total or done < last_done:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                last_done = done
                heard, allow = time.monotonic(), 0.0
                continue
            if head == "SWAIT":                            # a blocking step starts: its bounded allowance
                try:
                    if len(f) != 3 or not f[1].isalpha() or not f[1].isascii():
                        raise ValueError
                    seconds = count(f[2])
                    if not 0 < seconds <= SESSION_WAIT_MAX_S:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                heard, allow = time.monotonic(), float(seconds)
                continue
            if head == "FATAL":
                raise EngineDied(line[6:].strip() or "the engine ended during a session restore")
            if head == "SERR":
                parts = line.rstrip("\r\n").split(" ", 3)
                if len(parts) != 4 or parts[1] not in SessionRefused.STATUS or parts[2] not in ("0", "1"):
                    raise out_of_step(line)
                raise SessionRefused(parts[1], parts[3].strip(), parts[2] == "1")
            if head == want:
                try:
                    if len(f) != 4:
                        raise ValueError
                    tokens, size, ms = count(f[1]), count(f[2]), float(f[3])
                    if not math.isfinite(ms) or ms < 0:
                        raise ValueError
                except ValueError:
                    raise out_of_step(line) from None
                return {"tokens": tokens, "bytes": size, "ms": ms}
            if head == "INFO" or head == "WARN":          # engine log lines may interleave; they are not answers
                heard = time.monotonic()
                continue
            raise out_of_step(line)

    def close(self):
        """End the engine process: QUIT first (the engine frees its memory itself - unpinning tens of GB can take
        a while), then terminate, then kill, each given 20 s.  Raises EngineStuck when it still runs after all three."""
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()  # Windows' detached stdin reader must see EOF before shutdown
                    self.proc.wait(timeout=20)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self.proc.terminate()
                    self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                raise EngineStuck("Strata is still releasing GPU/RAM; retry unloading after it exits") from None
        except OSError:
            pass
        finally:
            if self.proc.poll() is not None:
                if self.pump is not None and self.pump.ident is not None:   # a restart can stop before starting it
                    self.pump.join(timeout=2)
                try:
                    self.proc.stdin.close()             # buffered data may flush again after the engine has exited
                except OSError:
                    pass
                self.proc.stdout.close()
                if self.log not in (None, subprocess.DEVNULL):
                    self.log.close()
                self.proc = None
                self.ended = True
                self.progress, self.last = None, {}
                self.progress_ms, self.reused = 0, 0


IMAGE_URL_MAX = 32 << 20        # an image URL is read up to this (the web app attaches pictures of up to 20 MB)
# 0.94: the only formats Pillow may open for a client's picture (what the chat page, phones and the APIs send).
# Pillow otherwise tries every format it knows - JPEG 2000, TIFF, MSP, Spider... - and several of those decoders carry
# published memory-safety advisories (GHSA-78g4-xqwv-q3g8: a libopenjp2 heap overflow reachable from open().load()).
PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP")


def public_url(url: str, resolve=socket.getaddrinfo) -> None:
    """0.94 (SSRF): an image URL a client sends is fetched by this server, so it must not point into this PC or its
    network - a client could otherwise reach a router page, another local service or a cloud metadata address
    (169.254.169.254) through us.  Every address the host name resolves to must be a global one; a ValueError (a 400
    that says why) otherwise.  STRATA_IMAGE_FETCH_PRIVATE=1 lifts it (pictures served from your own network)."""
    if os.environ.get("STRATA_IMAGE_FETCH_PRIVATE", "").strip() == "1":
        return
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise ValueError("the image URL could not be read: not a valid URL") from None
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("the image URL must be http(s) with a host name")
    try:
        infos = resolve(host, port or (443 if parts.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except (OSError, UnicodeError) as e:
        raise ValueError(f"the image URL could not be read: {e}") from None
    for info in infos:
        ip = _inward_ip(info[4][0])
        if ip is not None:
            raise ValueError(f"the image URL points into this PC or its network ({host} is {ip}): not fetched "
                             "(STRATA_IMAGE_FETCH_PRIVATE=1 allows it)")


def _inward_ip(addr: str):
    """The address (an ip_address) when it is not a global one - this PC, its network, link-local, ... - else None.
    An IPv6 address that carries an IPv4 one is judged by that: IPv4-mapped (::ffff:a.b.c.d), IPv4-compatible
    (::a.b.c.d) and NAT64's 64:ff9b::a.b.c.d, which a gateway turns into a.b.c.d."""
    import ipaddress
    ip = ipaddress.ip_address(str(addr).split("%", 1)[0])
    if getattr(ip, "ipv4_mapped", None):
        ip = ip.ipv4_mapped
    if ip.version == 6 and ip.is_global and int(ip) >> 32 in (0, 0x64ff9b << 64):
        ip = ipaddress.IPv4Address(int(ip) & 0xffffffff)
    return None if ip.is_global else ip


def public_peer(addr: str) -> None:
    """0.94 (DNS rebinding): the address a picture or web fetch really connected to must be a global one too.
    public_url checked the name's addresses, but the connection resolves the name again, and a name with a zero TTL
    can answer a public address to the check and 127.0.0.1 to the connection.  serve/netguard.py calls this with the
    connected socket's peer before anything is sent (every redirect hop too).  STRATA_IMAGE_FETCH_PRIVATE=1 lifts it."""
    if os.environ.get("STRATA_IMAGE_FETCH_PRIVATE", "").strip() == "1":
        return
    ip = _inward_ip(addr)
    if ip is not None:
        raise ValueError(f"the URL's server is in this PC or its network ({ip}): not fetched (its name gave a public "
                         "address when it was checked, then this one; STRATA_IMAGE_FETCH_PRIVATE=1 allows it)")


class _PublicRedirects(urllib.request.HTTPRedirectHandler):
    """A redirect is a new URL: checked like the first one, so a public page cannot bounce the fetch inward."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


# every connection (the first and each redirect's) checks the address it reached: public_peer
_PUBLIC_OPENER = urllib.request.build_opener(_PublicRedirects, *netguard.handlers(lambda ip: public_peer(ip)))


def network_path(path: str) -> bool:
    r"""A path to another computer: \\host\share or //host/share (either slash), \\?\UNC\host\..., \\.\UNC\host\...
    or the NT form \??\UNC\host\...  Windows connects to that host at the first look at the path (os.path.isfile is
    enough) and signs in with the user's NTLM credentials.  \\?\ and \??\ name local files too; no client needs them."""
    p = path.replace("/", "\\")
    return p.startswith("\\\\") or p.startswith("\\??\\")


def vision_start_error(line: str, log=None) -> str:
    """The message when the image encoder answered something other than READY.  #1445: a card in the Exclusive_Process
    compute mode (or one another process holds) refuses the encoder's CUDA context with "busy or unavailable"; that
    cause is named instead of leaving the user the first line of a traceback.  `log` is the encoder's stderr file, whose
    tail is searched too (the CUDA error is printed there)."""
    text = line.strip()
    tail = ""
    try:
        name = getattr(log, "name", None)
        if name:
            with open(name, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 16384))
                tail = f.read().decode("utf-8", "replace")
    except (OSError, ValueError):
        pass
    if "busy or unavailable" in (text + tail).lower():
        return ("the vision encoder did not start: the GPU refused a second CUDA context (\"CUDA-capable device(s) "
                "is/are busy or unavailable\"). This is usually the compute mode Exclusive_Process: only one process "
                "may use the card, and the engine already holds it. Check with: nvidia-smi --query-gpu=compute_mode "
                "--format=csv; set it back with: sudo nvidia-smi -c DEFAULT (or run the encoder on another card). "
                "First line from the encoder: " + (text or "(none)"))
    return "the vision encoder did not start: " + text


class Vision:
    """The resident image encoder: `strata-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once."""

    local_files = True      # main(): False when the server listens beyond this PC (see load)

    @staticmethod
    def work_dir() -> Path:
        """#480: the directory for the encoder's files.  The engine reads the embeddings file named in a `GENI` line
        and the encoder the output named in an `ENC <image> <out>` line, both split at spaces, so a space in the path
        (a %TEMP% under a user name with a space) broke every image.  The system temp directory is used while its path
        has no space, then the working directory, then the system drive's root; the plain temp directory is the last
        resort (the encoder's own files are then named relative to it, see `_start`)."""
        for parent in (None, Path.cwd(), Path(os.environ.get("SystemDrive", "C:") + os.sep)):
            try:
                d = Path(tempfile.mkdtemp(prefix="strata-vision-", dir=parent))
            except OSError:
                continue                                       # not writable, or no such drive
            if " " not in str(d):
                return d
            try:
                d.rmdir()                                      # just created, so still empty
            except OSError:
                pass
        return Path(tempfile.mkdtemp(prefix="strata-vision-"))

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False):
        absolute = lambda p: os.path.abspath(p) if os.path.dirname(str(p)) else p   # the encoder runs in its own dir (#480)  # noqa: E731
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        if cfg.get("gpu"):
            args.append("--gpu")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        if cfg.get("max_tokens"):
            args += ["--max-tokens", str(cfg["max_tokens"])]
        if cfg.get("min_tokens"):                       # #767: mtmd's image_min_tokens (a hand-edited key)
            args += ["--min-tokens", str(cfg["min_tokens"])]
        self.dir = self.work_dir()
        self.hold = picture_files.claim(self.dir)       # another server's start leaves this folder alone
        self.spawn = (args, log, env)                   # to start it again after an unload
        self.proc = None
        self.stopped = True
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[Path, int]] = {}
        # local (Indra's Mirror): "lazy": true in the vision config - the encoder is not started with the server; the
        # first image that is not cached starts it (on_start runs first: the service shrinks the elastic expert cache
        # to make room), and the service's idle watcher stops it again, so text-only use keeps the VRAM for experts
        self.lazy_vision = bool(cfg.get("lazy"))
        self.on_start = None
        self.last_used = 0.0
        # opt-in (the vision section's "elastic": true, with the config's "vram_elastic"): the encoder starts with the
        # first picture and stops after elastic_idle_s without one; while it runs, the engine's expert cache keeps
        # elastic_mib of VRAM free for it (Service._vision_up / _vision_idle_down)
        self.elastic = cfg.get("elastic") is True
        self.elastic_mib = int(cfg.get("elastic_mib") or 2048)
        self.elastic_idle_s = float(cfg.get("elastic_idle_s") or 120)
        # xolotl: both on-demand modes - the local "lazy" (Service.start_lazy_vision) and upstream 0.1.44's
        # "elastic" (Service._vision_up / _vision_idle_down); a config picks one, neither = the resident encoder
        if not lazy and not self.lazy_vision and not self.elastic:
            self._start()

    def _start(self):
        args, log, env = self.spawn
        # cwd is the encoder's directory: the ENC lines name the files relative to it (#480: no space in the line)
        self.proc = popen("the image encoder", args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=log or subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1, env=env,
                          cwd=self.dir)
        try:
            line = self._readline(VISION_READY_S, "the vision encoder did not start")
        except RuntimeError as e:                       # silent for VISION_READY_S: it was ended, and it is not left half-started
            self.proc, self.stopped = None, True
            raise RuntimeError(str(e)) from None
        if not line.startswith("READY"):
            proc, self.proc = self.proc, None
            self.stopped = True
            try:
                proc.kill()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            raise RuntimeError(vision_start_error(line, self.spawn[1]))
        self.stopped = False

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s (#1317).  On a timeout the encoder is killed, so the
        next request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    def alive(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.poll() is None

    def unload(self):
        """Stop the encoder process (its VRAM or RAM goes back); the encoded images stay cached on disk."""
        self.close()
        self.stopped = True

    def restart(self):
        """Start the encoder again after an unload (or if it died); the cache of encoded images is kept."""
        if self.proc is not None:
            try:
                self.proc.kill()
            except OSError:
                pass
        self.proc = None
        self.stopped = True
        self._start()

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            try:
                return base64.b64decode(source.split(",", 1)[1])
            except (IndexError, ValueError) as e:                # no comma, or not base64
                raise ValueError(f"the image's data: URL could not be read ({e})") from None
        if source.startswith(("http://", "https://")):
            return Vision.download(source)
        path = source[7:] if source.startswith("file://") else source
        # 0.94: a server that listens beyond this PC (the phone page, a LAN) reads no file by a client's path - anyone
        # with the key could otherwise have any picture on this PC read and described ("image_local_files": true allows)
        if not Vision.local_files:
            raise ValueError("this server listens beyond this PC, so it reads no picture by file path: send the "
                             "picture itself (a data: URL), or set \"image_local_files\": true in the config")
        # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
        # a drive, is a client's spelling of file:///C:/x.png)
        host = re.split(r"[/\\]", path, maxsplit=1)[0] if source.startswith("file://") else ""
        if network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
            raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                             "file://host/...) are not read")
        if path and os.path.isfile(path):
            try:
                # 0.94: capped as an image URL is - the whole file was read, so a path to the model's GGUF (hundreds
                # of GB) filled the RAM beside the engine's pinned arena
                if os.path.getsize(path) > IMAGE_URL_MAX:
                    raise ValueError(f"the image file {path} is over {IMAGE_URL_MAX >> 20} MiB: not a picture to read")
                return Path(path).read_bytes()
            except OSError as e:
                raise ValueError(f"the image could not be read from {path} ({e})") from None
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def download(url: str) -> bytes:
        """An image URL's bytes, at most IMAGE_URL_MAX of them: the whole response was read, so a huge or endless one
        filled the memory.  One that cannot be read is a ValueError (a 400 that says so), not a dropped connection."""
        too_big = f"the image URL's file is over {IMAGE_URL_MAX >> 20} MiB"
        public_url(url)   # 0.94: never on a client's behalf into this PC or its network (and not after a redirect)
        try:
            with netguard.Deadline(PICTURE_TOTAL_S, limits.stopper()), \
                    _PUBLIC_OPENER.open(urllib.request.Request(url, headers={"User-Agent": "strata"}), timeout=60) as r:
                size = r.headers.get("Content-Length") or ""
                if size.isdigit() and int(size) > IMAGE_URL_MAX:
                    raise ValueError(too_big)
                data = r.read(IMAGE_URL_MAX + 1)
        except (OSError, HTTPException) as e:
            raise ValueError(f"the image URL could not be read: {e}") from None
        if len(data) > IMAGE_URL_MAX:
            raise ValueError(too_big)
        return data

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=("JPEG",)) as im:   # only ever asked for a JPEG
                return im.getexif().get(0x0112, 1) not in (None, 0, 1)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """The formats strata-vision's decoder (stb_image) reads pass through; anything else is converted to PNG.
        A JPEG with an EXIF Orientation other than 1 is turned upright first (needs Pillow).  Only PICTURE_FORMATS are
        opened: any other format (JPEG 2000, TIFF...) is a ValueError (a 400) before a decoder sees its bytes."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if (jpeg and not Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image, UnidentifiedImageError
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
        except UnidentifiedImageError:                    # another format, or not a picture at all
            raise ValueError("the picture could not be read: send a JPEG, PNG, GIF, WebP or BMP") from None
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        try:
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    # 0.94: OpenAI's image detail -> this encoder's token cap for the picture ("ENCMAX <n> <image> <out>"); empty: the
    # encoder has no per-picture cap (strata-vision) and detail is ignored.  The DS41 encoder fills it in.
    DETAIL_TOKENS: dict = {}

    def encode_all(self, sources: list, cancel=None, details=None) -> list[tuple[Path, int]]:
        """encode() for every image of one request: the files of this request's earlier images are never evicted to
        make room for a later one (#1072: with more than 64 unique images the first was deleted before the request
        had read it).  `cancel` (#1999): a request whose client left does not encode its next pictures.  `details`:
        each picture's detail ("low" / "high" / None), in the same order."""
        out: list[tuple[Path, int]] = []
        for i, src in enumerate(sources):
            if cancel is not None and cancel.is_set():
                raise ClientGone()
            detail = details[i] if details and i < len(details) else None
            kw = {"detail": detail} if detail else {}       # an encode() of its own without detail keeps working
            out.append(self.encode(src, keep=[p for p, _ in out], **kw))
        return out

    def _key(self, data: bytes, cap) -> str:
        """The cache's key for a picture's normalized bytes.  A capped picture is other rows: its own key, from its first
        character on (the engine gets key[:16], #2228)."""
        return hashlib.sha256(data + (f"\0ENCMAX {cap}".encode() if cap else b"")).hexdigest()[:32]

    def encoded_all(self, sources: list, details=None) -> list[tuple[Path, int]] | None:
        """encode_all()'s result when every picture has been read before, else None.  Runs no encoder, so it needs no
        turn of the engine.  A picture that cannot be loaded is None too: encode() says why."""
        out = []
        for i, src in enumerate(sources):
            detail = details[i] if details and i < len(details) else None
            try:
                data = self.normalize(src if isinstance(src, bytes) else self.load(src))
            except (ValueError, OSError):
                return None
            key = self._key(data, self.DETAIL_TOKENS.get(detail) if detail else None)
            with self.lock:
                if key not in self.cache:
                    return None
                got = self.cache[key] = self.cache.pop(key)        # most recently used last
            if not Path(got[0]).is_file():
                return None
            out.append(got)
        return out

    def encode(self, source: str | bytes, keep=(), detail=None) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens).  `source`: what load() reads, or the image's bytes.
        `keep`: files the caller still needs (never evicted by this call).  `detail`: "low" reads the picture with
        fewer tokens where the encoder can (DETAIL_TOKENS); the cache keeps each size apart."""
        data = self.normalize(source if isinstance(source, bytes) else self.load(source))
        cap = self.DETAIL_TOKENS.get(detail) if detail else None
        key = self._key(data, cap)
        with self.lock:
            if key in self.cache:
                self.cache[key] = self.cache.pop(key)                  # most recently used last
                return self.cache[key]
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            self.last_used = time.time()
            if getattr(self, "lazy_vision", False) and not self.alive():  # local: lazy vision (the caller holds the FIFO)
                if self.on_start is not None:
                    self.on_start()
                print("[strata] starting the vision encoder (lazy) ...", flush=True)
                self._start()
            img.write_bytes(data)
            try:
                cmd = f"ENCMAX {cap}" if cap else "ENC"
                self.proc.stdin.write(f"{cmd} {img.name} {out.name}\n")    # relative to the encoder's cwd (#480)
                self.proc.stdin.flush()
                try:
                    line = self._readline(VISION_ENCODE_S, "the image could not be read").strip()
                except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                    self.stopped = True                   # alive() is False, so the next request starts it again
                    raise ValueError(str(e)) from None
            finally:                                                   # #352: also when the encoder's pipe is gone
                img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            held = {str(p) for p in keep} | {str(out)}
            for old in list(self.cache):                               # oldest first, but never one still in use
                if len(self.cache) <= 64:
                    break
                if str(self.cache[old][0]) not in held:
                    self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            self.stopped = True
            return
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.stopped = True

    def shutdown(self):
        """#914: close() for good: the server ends, so the encoder's directory (one ~10 MB .sve per image, on a tmpfs
        /tmp that is RAM) goes with it instead of piling up with every start.  unload() keeps it for the restart."""
        self.close()
        self._drop_dir()

    def _drop_dir(self):
        hold, self.hold = getattr(self, "hold", None), None
        if hold is not None:
            hold.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def window_closed(self):
        """The console window was closed: Windows ends this process in a few seconds, without shutdown().  The encoder
        works in the folder, so it goes first."""
        proc, self.proc = self.proc, None
        if proc is not None:
            proc.kill()
            proc.wait(timeout=2)
        self._drop_dir()


def lazy_vision_reserve(cfg: dict) -> int:
    """The VRAM (MiB) a lazy encoder's start asks the engine's expert cache to free: its "lazy_reserve_mib" (2400)
    only when the encoder runs on the engine's own card.  On the CPU, or on another card ("cuda_device" not one of the
    engine's, e.g. the multi-GPU helper's), there is nothing of the engine's to give back: 0."""
    v = cfg.get("vision") or {}
    dev = v.get("cuda_device")
    shares = bool(v.get("gpu")) and (dev is None or dev in gpu_list(cfg))
    return int(v.get("lazy_reserve_mib", 2400)) if shares else 0


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them; [] when it names none."""
    g = cfg.get("gpu")
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def engine_binary(exe: str, cfg: dict | None = None) -> str:
    """The file that holds the engine's own option strings, for a feature check that reads it.  The Intel launcher
    (sycl/serve/strata-sycl.sh) is a shell script that runs its repo's STRATA_SYCL_BIN (default build-sycl-aot/strata)
    in a container, so the check reads that binary, not the script.  Any other `exe` is the engine itself."""
    p = Path(exe)
    if p.name == "strata-sycl.sh":
        rel = ((cfg or {}).get("env") or {}).get("STRATA_SYCL_BIN") or os.environ.get("STRATA_SYCL_BIN") \
            or "build-sycl-aot/strata"
        b = p.resolve().parents[2] / rel
        if b.is_file():
            return str(b)
    return exe


def effort_end_args(cfg: dict, exe: str, tok) -> list[str] | None:
    """#458 (opt-in): the engine arguments for "effort_position": "end" - the id of "system" as --tail-role-token, so
    the engine checkpoints in front of the trailing effort turn - or None when the config leaves it at the top (the
    default) or the engine is too old for it (said once; the prompt stays the default one).  ValueError for a value
    other than "start" / "end"."""
    pos = cfg.get("effort_position", "start")
    if pos not in ("start", "end"):
        raise ValueError(f'"effort_position" must be "start" (the default) or "end", not {pos!r}')
    if pos == "start":
        return None
    try:
        with open(engine_binary(exe, cfg), "rb") as f:
            known = b"--tail-role-token" in f.read()
    except OSError:
        known = False
    role = tok.encode("system", parse_special=True)
    if not known or len(role) != 1:
        print("[strata] effort_position \"end\" needs engine 0.1.39 or newer (--tail-role-token): the reasoning "
              "effort stays at the top of the prompt", flush=True)
        return None
    print("[strata] effort_position end: a request's non-default reasoning effort goes right before the answer, so "
          "changing it keeps the cached conversation", flush=True)
    return ["--tail-role-token", str(role[0])]


def engine_silence_s(cfg: dict) -> float:
    """#481: the config's "engine_silence_s" - seconds an engine may print nothing during a request before the server
    ends it (default ENGINE_SILENCE_S; 0 = wait forever).  ValueError for anything but a number >= 0."""
    v = cfg.get("engine_silence_s")
    if v is None:
        return ENGINE_SILENCE_S
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
        raise ValueError(f'"engine_silence_s" must be a number of seconds >= 0 (0 = no limit), not {v!r}')
    return float(v)


def layer_split_value(cfg: dict) -> str:
    """#644: the config's "layer_split" as the engine's --layer-split value: "auto" (the default), or the FIRST LAYER of
    each later GPU's share - one rising number per GPU after the first, e.g. "24,36,42" for 4 GPUs (layers 0-23 on the
    first card, 24-35, 36-41, 42 to the end) - as a string or a JSON list ([24, 36, 42]).  ValueError with the format
    and an example for anything else, such as per-card layer counts ("24,16,12,12")."""
    v = cfg.get("layer_split")
    if v is None or (isinstance(v, str) and v.strip().lower() in ("", "auto")):
        return "auto"
    n = len(gpu_list(cfg))
    items = v if isinstance(v, (list, tuple)) else str(v).split(",") if isinstance(v, (str, int)) else None
    vals = []
    for x in items or []:
        try:
            if isinstance(x, bool) or isinstance(x, float):
                raise ValueError
            vals.append(int(str(x).strip()))
        except ValueError:
            vals = None
            break
    want = max(n - 1, 1)
    example = ",".join(str(round(48 * (i + 1) / (want + 1))) for i in range(want))
    hint = (f'"layer_split" is the first layer of each later GPU, one rising number per GPU after the first '
            f'({want} for {n} GPUs), not a count of layers per card - e.g. "{example}" (or [{example.replace(",", ", ")}])'
            f' for an even share of 48 layers, or "auto" (the default) to place them by each card\'s free VRAM')
    if not vals:
        raise ValueError(f"{hint}; got {v!r}")
    if n > 1 and len(vals) != n - 1:
        raise ValueError(f"{hint}; got {len(vals)} number(s) ({v!r}) for {n} GPUs")
    if vals[0] < 2 or any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"{hint}; got {v!r}, which does not rise from 2 or more")
    return ",".join(str(x) for x in vals)


def layer_split_of(cfg: dict) -> bool:
    """Several GPUs in the config are a layer split, unless the args put the later card(s) to another use: with
    --peer-device the second card is an expert-cache tier, and the engine refuses that beside --layer-split (#665)."""
    return len(gpu_list(cfg)) > 1 and "--peer-device" not in cfg["args"]


def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32"; see
    layer_split_value)."""
    args = list(cfg["args"])
    # #1322: a config with a "vision" section but without --vision in its args (written by an older setup run, or edited by
    # hand) advertised images and then refused every picture ("this engine was started without --vision").  The section
    # says images are wanted: start the engine with them, and keep the encoder's VRAM free as setup does for a GPU encoder
    # (only when the config has no reserve of its own).
    if isinstance(cfg.get("vision"), dict) and "--vision" not in args:
        args.append("--vision")
        note = "added --vision"
        if cfg["vision"].get("gpu") and "--vram-reserve-mib" not in args:
            args += ["--vram-reserve-mib", "700"]
            note += " and --vram-reserve-mib 700"
        print(f'[strata] the config has a "vision" section but no --vision in its args: {note} (run setup again with '
              "--vision to write them)", flush=True)
    if layer_split_of(cfg) and "--layer-split" not in args:
        args += ["--layer-split", layer_split_value(cfg)]
    # opt-in: an auto split runs on the first card alone when it holds every profiled expert and the KV
    if layer_split_of(cfg) and cfg.get("split_skip_if_fits") and "--split-skip-if-fits" not in args:
        args.append("--split-skip-if-fits")
    # #533 (opt-in): "vram_elastic": true - the expert cache in segments, so POST /v1/vram can give VRAM back to other
    # programs and take it back; "vram_segment_mib" sets the segment size (the engine's default: 512)
    if cfg.get("vram_elastic") is True and "--vram-elastic" not in args:
        args.append("--vram-elastic")
        seg = cfg.get("vram_segment_mib")
        if isinstance(seg, int) and not isinstance(seg, bool) and seg > 0 and "--vram-segment-mib" not in args:
            args += ["--vram-segment-mib", str(seg)]
    args += parallel_args(cfg, args)
    return learned_profile_args(cfg, args)


PARALLEL_MAX = 8      # the engine's batch window holds at most 8 rows (kVerifyMaxT); --batch-mtp waves more through it


def parallel_args(cfg: dict, args: list[str]) -> list[str]:
    """#465 (opt-in): "parallel": N in the config - up to N requests decode together in the engine's batch slots
    (--batch N); more wait their turn.  1 or absent: one request at a time, as before.  A value the engine cannot use
    is said and passed on: the engine warns and adjusts (recommend, never force)."""
    if "--batch" in args or "--slots" in args:
        return []
    n = cfg.get("parallel")
    if n is None or n is False:
        return []
    if isinstance(n, bool) or not isinstance(n, int):
        print(f'[strata] "parallel" must be a whole number of requests (2..{PARALLEL_MAX}), not {n!r}: ignored',
              flush=True)
        return []
    if n <= 1:
        return []
    if n > PARALLEL_MAX and "--batch-mtp" not in args and os.environ.get("STRATA_BATCH_MTP", "0") in ("", "0"):
        print(f'[strata] "parallel": {n} - the engine runs at most {PARALLEL_MAX} requests together; it will use '
              f"{PARALLEL_MAX}", flush=True)
    return ["--batch", str(n)]


def profile_shape(path: str) -> tuple[int, int] | None:
    """An expert profile's (layers, experts per layer), from its header (tools/make_profile.py's format), or None
    when the file is missing, is not one or is shorter than the pairs its header promises."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            size = os.fstat(f.fileno()).st_size
    except OSError:
        return None
    if len(head) < 24 or head[:4] != b"STRP":
        return None
    _, nl, ne, _, n = struct.unpack("<5I", head[4:])
    return (nl, ne) if size >= 24 + 4 * n else None


def model_key_of(cfg: dict, args: list[str]) -> str | None:
    """R-6: the key of the model the engine loads - the config's "model_key" (tools/v41/serve/ds41_local.py writes it),
    else 16 hex digits from the name, size and first and last MiB of the file after --native / -m / --model; None when
    there is none (state is then kept by the rules it had before)."""
    k = cfg.get("model_key")
    if isinstance(k, str) and k.strip():
        return k.strip()
    here = cfg.get("cwd") or "."
    for flag in ("--native", "-m", "--model"):
        if flag in args[:-1]:
            p = args[args.index(flag) + 1]
            p = p if os.path.isabs(p) else os.path.join(here, p)
            try:
                size = os.path.getsize(p)
                h = hashlib.sha256(f"{os.path.basename(p)}\0{size}\0".encode())
                with open(p, "rb") as f:
                    h.update(f.read(1 << 20))
                    if size > 2 << 20:
                        f.seek(size - (1 << 20))
                        h.update(f.read(1 << 20))
                return h.hexdigest()[:16]
            except OSError:
                return None
    return None


def learned_profile_args(cfg: dict, args: list[str]) -> list[str]:
    """#477 (opt-in): "expert_profile_save": "<path>" in the config has the engine (0.1.36+) save what its adaptive
    tier learned there - on QUIT and every "expert_profile_save_every" minutes (10 by default, 0 = at QUIT only) -
    and the next start begins from it instead of the config's --expert-profile, when it is a profile of the same
    model (its header's layers and experts match); otherwise from the config's own, as before.  A relative path is
    the engine's (the config's "cwd").  Without the key, the arguments are the config's, unchanged.
    R-6: <path>.model-key records which model (model_key_of: the main model's files + fingerprint, not the drafter)
    the profile is being learned for.  A saved profile whose record names another model - a new checkpoint of the
    same shape passes the header check - is not used and is deleted; a profile without a record keeps the header rule
    alone (as before)."""
    save = cfg.get("expert_profile_save")
    if not isinstance(save, str) or not save.strip() or "--expert-profile-save" in args:
        return args
    args = args + ["--expert-profile-save", save]
    every = cfg.get("expert_profile_save_every")
    if isinstance(every, (int, float)) and not isinstance(every, bool) and every >= 0:
        args += ["--expert-profile-save-every", str(every)]
    here = cfg.get("cwd") or "."
    savep = save if os.path.isabs(save) else os.path.join(here, save)
    key = model_key_of(cfg, args)
    try:
        was = Path(savep + ".model-key").read_text(encoding="utf-8").strip() or None
    except OSError:
        was = None
    other = bool(key and was and was != key)
    if other:
        print(f"[strata] the learned expert profile {save} was saved for another model: not used, and deleted "
              "(it is learned again for this one)", flush=True)
        try:
            os.remove(savep)
        except OSError:
            pass
    if "--expert-profile" in args[:-1]:
        i = args.index("--expert-profile") + 1
        learned = None if other else profile_shape(savep)
        base = profile_shape(args[i] if os.path.isabs(args[i]) else os.path.join(here, args[i]))
        if learned is not None and learned == base:
            args[i] = save
    if key and key != was:
        try:
            Path(savep + ".model-key").write_text(key + "\n", encoding="utf-8")
        except OSError:
            pass
    return args


def hip_visible(cfg: dict) -> list[int]:
    """AMD: the devices the engine should see, as the HIP runtime numbers them (HIP_VISIBLE_DEVICES).

    On Linux setup's KFD order is HIP's order, so the config's "gpu" is it.  On Windows setup finds the cards in the
    display-adapter order, and an integrated Radeon that HIP also enumerates takes ordinal 0 and pushes the discrete
    card to 1 (#325): setup records the ordinal `strata-device --list-devices` gave the card as "hip_ordinal", which
    wins for a one-card config.  Without it (a config from before), the config's "gpu"."""
    ordinal = cfg.get("hip_ordinal")
    if ordinal is not None and str(ordinal).strip() != "" and len(gpu_list(cfg)) <= 1:
        try:
            return [int(str(ordinal).strip())]
        except ValueError:
            pass
    return ordered_gpus(cfg)


def gpu_speed_scores(indices: list[int]) -> dict[int, float] | None:
    """Multiprocessors x max clock for each NVIDIA card, numbered as nvidia-smi numbers them (the CUDA driver API,
    which every driver ships: no toolkit needed); None when it cannot say for every one of them."""
    code = (
        "import ctypes,sys,os\n"
        "os.environ['CUDA_DEVICE_ORDER']='PCI_BUS_ID'\n"
        "lib=ctypes.CDLL('nvcuda.dll' if os.name=='nt' else 'libcuda.so.1')\n"
        "assert lib.cuInit(0)==0\n"
        "n=ctypes.c_int()\n"
        "assert lib.cuDeviceGetCount(ctypes.byref(n))==0\n"
        "for i in range(n.value):\n"
        "    d=ctypes.c_int()\n"
        "    assert lib.cuDeviceGet(ctypes.byref(d),i)==0\n"
        "    sm=ctypes.c_int(); mhz=ctypes.c_int()\n"
        "    lib.cuDeviceGetAttribute(ctypes.byref(sm),16,d)\n"
        "    lib.cuDeviceGetAttribute(ctypes.byref(mhz),13,d)\n"
        "    print(i,sm.value,mhz.value)\n")
    try:
        env = dict(os.environ)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env.pop("CUDA_VISIBLE_DEVICES", None)
        r = subprocess.run([sys.executable, "-c", code], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           timeout=30, env=env)
        got = {}
        for line in r.stdout.splitlines():
            i, sm, khz = (int(x) for x in line.split())
            got[i] = float(sm) * float(khz)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return got if all(i in got and got[i] > 0 for i in indices) else None


def hip_speed_scores(indices: list[int], root: str = "/sys/class/kfd/kfd/topology/nodes") -> dict[int, float] | None:
    """AMD on Linux: SIMDs x max engine clock of each card, from the KFD topology (the order setup and the engine use
    for "gpu" there: the GPU nodes in node order).  None when the files are not there (Windows, no ROCm driver)."""
    try:
        nodes = sorted((int(n) for n in os.listdir(root) if n.isdigit()))
    except OSError:
        return None
    cards = []
    for n in nodes:
        try:
            props = dict(line.split() for line in open(os.path.join(root, str(n), "properties")) if len(line.split()) == 2)
            simd, clk = int(props.get("simd_count", 0)), int(props.get("max_engine_clk_fcompute", 0))
        except (OSError, ValueError):
            continue
        if simd > 0:
            cards.append(float(simd) * float(clk or 1))
    got = dict(enumerate(cards))
    return got if all(i in got for i in indices) else None


def gpu_vram_mib(indices: list[int], hip: bool = False) -> dict[int, int] | None:
    """Total VRAM of each card in MiB (NVML / amdgpu sysfs); None when any of them cannot be read."""
    try:
        from serve.telemetry import gpu_reader
    except ImportError:
        return None
    out = {}
    for i in indices:
        g = gpu_reader(i, amd=hip)
        if not g.ok():
            return None
        total = g.read().get("mem_total")
        if total is None:
            return None
        out[i] = int(total) >> 20
    return out


def ordered_gpus(cfg: dict, scores=None, vrams=None) -> list[int]:
    """#1352: the cards of a layer split in the order the engine stages them.  With "layer_split": "auto" (the
    default) the faster card goes LAST - the last stage runs the head, the draft layer and the verify, and a prompt
    chunk waits on it (the reporter's 4070 Ti SUPER + 5060 Ti: a 6K prompt took 50 s one way round and 15 s the
    other); "faster" is multiprocessors x max clock.  Equal cards - scores within 5% - keep the config's order, and
    so does anything we cannot measure.  "gpu_order": "as_given" keeps the config's order whatever the cards.  A
    manual "layer_split" ("24") also keeps it: the user placed the layers.  #1576: the reorder is skipped when it
    would land the last stage on a card with less total VRAM than the one the config put there - that stage's head,
    draft and verify have a floor the smaller card cannot afford.  scores/vrams: {index: value} (tests); None asks
    the driver - injected scores without injected vrams means no VRAM check (a test seam is a test seam)."""
    gl = gpu_list(cfg)
    if len(gl) < 2 or cfg.get("gpu_order") == "as_given":
        return gl
    args = cfg.get("args") or []
    if "--peer-device" in args or "--layer-split" in args or layer_split_value(cfg) != "auto":
        return gl
    hip = cfg.get("backend") == "hip"
    sc = scores if scores is not None else (hip_speed_scores(gl) if hip else gpu_speed_scores(gl))
    if not sc or any(i not in sc for i in gl):
        return gl
    if max(sc[i] for i in gl) < 1.05 * min(sc[i] for i in gl):
        return gl     # #1760: cards within 5% of each other are the same card (two 5070 Ti read 1.2% apart on the clock): keep the order
    out = sorted(gl, key=lambda i: sc[i])
    if out != gl:
        vram = vrams if vrams is not None else (None if scores is not None else gpu_vram_mib(gl, hip))
        if vram is not None and all(i in vram for i in gl) and vram[out[-1]] < vram[gl[-1]]:
            print(f"[strata] layer split: keeping card order {','.join(map(str, gl))} - the faster card has "
                  f"less VRAM than the one the split ends on ({vram[out[-1]]} vs {vram[gl[-1]]} MiB, #1576)",
                  flush=True)
            return gl
        print(f"[strata] layer split: card order {','.join(map(str, out))} (the faster card last; "
              f'"gpu_order": "as_given" keeps {",".join(map(str, gl))}, #1352)', flush=True)
    return out


def child_env(cfg: dict) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ)
    if hip_visible(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (hip_visible)
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in hip_visible(cfg))
    elif gpu_list(cfg):                              # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in ordered_gpus(cfg))
    for k, v in (cfg.get("env") or {}).items():      # engine settings the config carries (AMD: the GEMM tuning table)
        env[str(k)] = str(v)
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    if cfg.get("backend") == "hip":
        hip_env_guard(env, cfg)
    return env


def _dir_writable(p: str) -> bool:
    try:
        with tempfile.TemporaryFile(dir=p):
            return True
    except OSError:
        return False


def hip_env_guard(env: dict, cfg: dict) -> list[str]:
    """#654: two things in an AMD user's environment that crash the HIP runtime before it prints a line.  (1) HIP_PATH,
    HIP_DEVICE_LIB_PATH or LLVM_PATH naming a folder that is gone (a ROCm build that was deleted): the bundled runtime
    follows them.  They are dropped, and only when the folder does not exist.  (2) A TEMP / TMP / TMPDIR the engine cannot
    create a file in: the runtime's comgr JIT builds its blit kernels through temporary files and the first call
    crashes in amdhip64 (0xC0000005).  A writable folder next to the engine's log takes its place.  Returns what it
    changed (said once, on stderr); a healthy environment is left exactly as it was."""
    said: list[str] = []
    for k in ("HIP_PATH", "HIP_DEVICE_LIB_PATH", "LLVM_PATH"):
        v = env.get(k)
        if v and not Path(v).exists():
            del env[k]
            said.append(f"{k}={v} does not exist: not passed to the engine")
    bad = [k for k in ("TEMP", "TMP", "TMPDIR") if env.get(k) and not _dir_writable(env[k])]
    if bad:
        base = Path(cfg.get("log") or cfg.get("cwd") or ROOT).resolve()
        for d in (base.parent / "tmp", ROOT / "tmp"):
            try:
                d.mkdir(parents=True, exist_ok=True)
            except OSError:
                continue
            if _dir_writable(str(d)):
                for k in bad:
                    said.append(f"{k}={env[k]} is not writable: using {d}")
                    env[k] = str(d)
                break
        else:
            said.append(f"{', '.join(bad)} not writable (AMD's runtime needs a writable temporary folder)")
    for line in said:
        print(f"strata serve: AMD: {line}", file=sys.stderr, flush=True)
    return said


def vision_env(cfg: dict, env: dict) -> dict:
    """The image encoder's environment: the engine's, unless the config's vision section names its own "cuda_device"
    (numbered like nvidia-smi) - then the encoder runs on that card alone, so a spare GPU can hold it while the engine
    keeps all of its own cards' VRAM (#408, Efs-O).  Without it, nothing changes."""
    dev = (cfg.get("vision") or {}).get("cuda_device")
    if dev is None:
        return env
    env = dict(env)
    if cfg.get("backend") == "hip":
        env["HIP_VISIBLE_DEVICES"] = str(dev)
    else:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(dev)
    return env


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]

    ALWAYS = ()                                     # specials matched without parse_special (type 4, as <think>)

    @property
    def control_tokens(self):
        return [s for s in self.SPECIALS if s not in self.ALWAYS]

    def encode(self, text, parse_special=False, plain=()):
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------------------------------------ end tokens
DEEPSEEK_EOS = "<｜end▁of▁sentence｜>"    # tools/v41/dsv41_encoding.py eos_token


def end_token_ids(tokenizer) -> set[int]:
    """The ids that end a reply.  <|im_end|> (IM_END) and <|endoftext|> count only where each is ONE token: a tokenizer
    that cuts them into pieces (DeepSeek-V4.1's: '<', '|', 'im', '_end', '|', '>') made every piece a stop id, so a
    reply ended in front of the first "|", "im" or "end" it wrote (a hand-written config without the DeepSeek launcher).
    With neither marker whole, the tokenizer's own end token ends the reply: special_ids "eos" or the GGUF key
    "tokenizer.ggml.eos_token_id" where the tokenizer was built with them, else DeepSeek's end-of-sentence marker where
    it is one token (server.py builds the tokenizer from vocab.json without special_ids, so this is the one that
    fires for DeepSeek's tokenizer folder)."""
    ids: set[int] = set()
    for marker in (IM_END, "<|endoftext|>"):
        got = tokenizer.encode(marker, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    if not ids:
        special = getattr(tokenizer, "special_ids", None) or {}
        eos = special.get("eos", special.get("tokenizer.ggml.eos_token_id"))
        if eos is not None:
            ids.add(int(eos))
        else:
            got = tokenizer.encode(DEEPSEEK_EOS, parse_special=True)
            if len(got) == 1:
                ids.add(int(got[0]))
    return ids


# ------------------------------------------------------------------------------------------------ core
class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def pending(self) -> bool:
        """A character is split across the tokens so far: its first bytes are held."""
        if self.inc is not None:
            return bool(self.inc.getstate()[0])
        return self.tok.decode(self.ids).endswith("\ufffd")

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


OPENAI_MAX_STOP = 4                                  # OpenAI's limit on `stop`


def think_end_ends_answer(parser) -> bool:
    """1.0: may the end-of-thinking token, arriving now, end the reply (Service.think_end_stops_answer)?  Only in the
    answer, outside a tool call (a value may hold the tag), with no tag held back, outside code, and not right after a
    quote character (`</think>` or "</think>" in the answer is the model quoting the tag)."""
    if parser.state != "content" or "<" in parser.buf or getattr(parser, "tag_hold", "") or \
            getattr(parser, "tag_state", "text") != "text" or getattr(parser, "dsml_hold", ""):
        return False
    # the text the parser still holds (a line it has not passed on yet, as the `~~~` or ```` fence line before the tag)
    # counts too: check on a snapshot that includes it, as _ok_at does
    snap = parser._snap()
    parser._track(parser.buf)
    in_code = parser._in_code()
    parser._restore(snap)
    if in_code:
        return False
    return (parser.line + parser.buf)[-1:] not in ('"', "'", "`")


def one_call_only(req) -> bool:
    """C4: the request allows one tool call per turn - OpenAI's (chat, Responses) `"parallel_tool_calls": false` or
    Anthropic's `tool_choice.disable_parallel_tool_use: true`."""
    if not isinstance(req, dict):
        return False
    if req.get("parallel_tool_calls") is False:
        return True
    choice = req.get("tool_choice")
    return isinstance(choice, dict) and choice.get("disable_parallel_tool_use") is True


def stop_strings(req: dict) -> list[str]:
    """The request's stop strings: OpenAI's `stop` (a string or a list of up to 4) or Anthropic's `stop_sequences`
    (a list).  Empty strings are left out.  A bad value is a ValueError, so a 400 before anything is generated."""
    req = req or {}
    if req.get("stop") is not None:
        stop = req["stop"]
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop must be a string or a list of strings")
        if len(stop) > OPENAI_MAX_STOP:
            raise ValueError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    elif req.get("stop_sequences") is not None:
        stop = req["stop_sequences"]
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop_sequences must be a list of strings")
    else:
        return []
    return [x for x in stop if x]


class StopMatcher:
    """Cuts the answer's text at the first stop string.  Text that could still be the start of a stop string is held
    back (only that tail, never more), so a stop string split across tokens or chunks is still found and never sent."""

    def __init__(self, stops: list[str]):
        self.stops, self.held, self.hit = stops, "", None

    def push(self, text: str) -> str:
        """-> the text that is safe to send now; after a match, self.hit is the stop string and nothing more comes."""
        if self.hit is not None:
            return ""
        buf = self.held + text
        first = None
        for s in self.stops:
            i = buf.find(s)
            if i >= 0 and (first is None or i < first[0]):
                first = (i, s)
        if first is not None:
            self.held, self.hit = "", first[1]
            return buf[:first[0]]
        keep = 0                                      # the longest end of buf that a stop string starts with
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self.held = buf[len(buf) - keep:] if keep else ""
        return buf[:len(buf) - keep]

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held



# Windows names that open a device whatever their extension or folder (Microsoft, "Naming Files, Paths, and Namespaces")
_WIN_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$", *(f"com{i}" for i in "123456789\u00b9\u00b2\u00b3"),
                *(f"lpt{i}" for i in "123456789\u00b9\u00b2\u00b3")}


def slot_filename_problem(name) -> str | None:
    """/slots/0 {"filename": NAME}: why NAME is not one plain file name inside the slot save path, on Linux and on
    Windows alike (None when it is).  No separator or drive (`D:x`), no stream (`a:b`), no device (`NUL.txt`), no
    trailing dot or space (Windows drops them), no control character, no leading dot (temporary files use it)."""
    if not isinstance(name, str) or not name:
        return "must be a non-empty string"
    if len(name.encode("utf-8", "surrogatepass")) > 200:
        return "is too long (at most 200 bytes)"
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        return "must not contain control characters"
    if any(c in name for c in '/\\:*?"<>|'):
        return "must be a plain file name (no / \\ : * ? \" < > |)"
    if name.startswith("."):
        return "must not start with a dot"
    if name.endswith((".", " ")):
        return "must not end with a dot or a space"
    if name.split(".")[0].rstrip(" ").lower() in _WIN_DEVICES:
        return "names a Windows device"
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return "is not valid Unicode"
    return None


def slot_save_dir(value, base: str | None = None) -> str:
    """The slot save path as one absolute, normalized directory (relative to `base`, else the server's working
    directory), created private to this user when missing.  ValueError for anything else."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("slot_save_path must be a directory path (a string)")
    if any(ord(c) < 32 for c in value):
        raise ValueError("slot_save_path must not contain control characters")
    path = os.path.abspath(os.path.join(base, value) if base and not os.path.isabs(value) else value)
    os.makedirs(path, mode=0o700, exist_ok=True)
    if not os.path.isdir(path):
        raise ValueError(f"slot_save_path {path} is not a directory")
    return path

# C11 / R4: DeepSeek V4.1's template puts the effort at the very start ("Reasoning Effort: 75 (range 1-100, ...)\n\n"
# in the first system turn; none with thinking off), so a request that only changes the effort or turns thinking on
# or off reads its whole conversation again.  Service.effort_check logs it; nothing else changes.
EFFORT_HEADER = re.compile(r"Reasoning Effort: ([0-9]+|[A-Za-z]+)[^\n]*\n*")
EFFORT_HEADER_WITHIN = 512     # the header is looked for in the prompt's first this many characters only
EFFORT_NAMES = {50: "low", 62: "medium", 75: "high", 100: "max"}    # serve_ds41.py's levels
EFFORT_MATCH_CHARS = 1024      # two prompts are the same conversation when this much of their start matches
EFFORT_KEEP = 8                # the last requests' starts kept to compare with (helper calls come in between)


def effort_header(prompt: str) -> tuple[str, str, int]:
    """A rendered prompt -> (its effort: "high", "max", a number, or "off" without the header; the start of the prompt
    without the header, EFFORT_MATCH_CHARS long at most; the length of the prompt without it)."""
    m = EFFORT_HEADER.search(prompt, 0, EFFORT_HEADER_WITHIN)
    if m is None:
        return "off", prompt[:EFFORT_MATCH_CHARS], len(prompt)
    v = m.group(1)
    label = (EFFORT_NAMES.get(int(v)) or str(int(v))) if v.isdigit() else v.lower()
    a, b = m.span()
    return label, (prompt[:a] + prompt[b:b + EFFORT_MATCH_CHARS])[:EFFORT_MATCH_CHARS], len(prompt) - (b - a)


def loop_recovery(value, works=True):
    """The config's "reasoning_loop_recovery" (#728): False, "stop", "answer" or "recover" (True)."""
    if value is True:
        value = "recover"
    if value is not False and value not in ("stop", "answer", "recover"):
        raise SystemExit("[strata] config \"reasoning_loop_recovery\" must be false, \"stop\", \"answer\" or "
                         f"\"recover\", not {value!r}")
    if value == "recover" and not works:
        print("[strata] \"reasoning_loop_recovery\": \"recover\" does nothing with this model: it swaps an effort sentence that "
              "this model's prompt does not have.  It stays off; \"stop\" ends a looping reply, \"answer\" closes its thinking", flush=True)
        return False
    return value


def status_for(s: dict, viewer: str | None) -> dict:
    """Service.status as `viewer` (_response_owner: a key's hash, "public" without keys, None: this server itself) may
    see it: the running answer's text and the tool it calls only for the key that asked for it."""
    s = dict(s)
    owner = s.pop("_owner", None)
    if viewer not in (None, "public", owner):
        for k in ("tail", "reasoning_tail", "output_tail", "tool"):
            s.pop(k, None)
        if str(s.get("phase")).startswith("writing a tool call"):
            s["phase"] = "writing a tool call"
    return s


class Service:
    PENALTIES = True            # the engine applies presence, frequency and repetition penalties (serve_ds41.py: if it says so)
    LOOP_RECOVERY = True        # the prompt has the effort sentence that "recover" swaps (serve_ds41.py: it does not)

    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.voice_servers: dict = {}                    # local (Indra's Mirror): lazily-started ASR/TTS sidecars
        self.literals = literal_tags(getattr(tokenizer, "control_tokens", ()))   # texts that stay text inside a message
        self.fit_max_tokens = fit_max_tokens          # --fit-max-tokens: clamp the output cap instead of 400
        self.aliases: list[str] = []                  # #297: other names of the model (the config's `aliases`)
        self.reasoning_close_retry = False            # #1053 (opt-in): close the thinking once when a reply ends inside it
        self.codex_compaction_cache = False           # #924 (opt-in): a Codex compaction is rendered with its conversation's tools
        self.codex_thread_titles = False              # #923 (opt-in): answer Codex's thread-title turns without the engine
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        self.config_effort = None                     # #1641: the config's "reasoning_effort": the level for requests with none
        self.keep_awake = None                        # #1727 (opt-in): serve.keepawake.KeepAwake, the config's "prevent_sleep"
        self.fifo = threading.Lock()
        self.slot_save_path = None                    # --slot-save-path: /slots/0?action=save|restore (off when None)
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.inference_key = ""                        # 1.0: key(s) that may only ask the models (INFERENCE_ROUTES)
        # #458 (opt-in, the config's "effort_position": "end"): a non-default reasoning effort goes in a short system
        # turn before the answer instead of the top of the prompt, so switching it keeps the cached conversation
        self.effort_end = False
        self.conv_log = ConvCacheLog()                  # #596: the parked conversations, from the engine's log
        self.config_path = None                         # #564: the run config the web page's Settings view edits
        self.config_lock = threading.Lock()
        # #321: browser pages of these origins may call /v1/* (CORS; "*" = any page - only with an api_key that
        # matters); empty = no CORS headers at all, as before
        self.cors_origins: list[str] = []
        # #321: origins that count as Strata's own page for /settings and MCP tools, e.g. the web app reached through a
        # reverse proxy or tunnel whose Host differs ("https://strata.example.com"); never a wildcard
        self.trusted_origins: list[str] = []
        # DNS rebinding: extra Host names this server answers to (the config's allowed_hosts, $STRATA_ALLOWED_HOSTS;
        # "*" = any), and every name it answers to, which serve() works out from the address it listens on
        self.allowed_hosts: list[str] = []
        self.host_names: set[str] = set(LOOPBACK_NAMES)
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.rate = collections.deque(maxlen=32)        # (time, generated) samples for the live tok/s window
        # "parallel" (the engine's batch slots): every running request's own status and rate window; self.status
        # then says busy while any runs and shows the newest one
        self.live_reqs: dict[int, tuple[dict, collections.deque]] = {}
        # #332: the API request monitor (/api-monitor) keeps the last 100 requests' prompts and answers in memory,
        # so it is off unless the config's "api_monitor" (or --api-monitor) turns it on
        self.api_monitor = False
        self.api_requests = collections.deque(maxlen=100)  # bounded I/O in memory; no headers or API keys
        self.request_trace = threading.local()
        self.requester = threading.local()              # .owner: whose request this thread runs (status_for)
        self.structured_retry = False                   # one more attempt at JSON output that failed its check
        self.turn_s = TURN_SECONDS                      # turn-taking: seconds of writing per turn; 0 = off
        self.turn_hold = os.environ.get("STRATA_TURN_HOLD", "1").strip() != "0"     # pause in the engine, where it can (Hold)
        self.switch_s: collections.deque = collections.deque(maxlen=9)      # what going on after a pause cost, lately
        self.paused: dict[int, int] = {}                # the paused answers' lengths in tokens
        self.queue_limit = 0                            # answer 429 when this many requests wait already; 0 = no limit
        self.in_flight = 0                              # HTTP requests for an answer that are not finished
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "drafts_offered": 0, "drafts_accepted": 0}   # #457: the MTP drafts, summed where reported
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        from serve.prometheus import Latencies
        self.latencies = Latencies()                     # GET /metrics in Prometheus text: the latency histograms
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        # the restart guard (RESTART_LIMIT): deaths in a row of engines that had not finished one request
        self._engine_up = self.loaded()                  # an engine runs whose death was not counted yet
        self._engine_served = False                      # ... and it has finished a request
        self._deaths = 0
        self._death_oom = ""                             # the last death's "out of memory" line
        self._start_error = ""                           # the last death was a start that failed: its first line
        self._gave_up_said = False                       # the server window has the guard's reason already
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        # sharing the GPU with other programs (all off by default): unload the engine after this many idle seconds,
        # only start it again when this much VRAM is free, and run this command first (e.g. to unload another
        # server's model); the next request after an unload starts the engine again
        self.idle_unload_s = 0
        self.auto_pause_mib = 0                          # opt-in: unload when a game takes the card (autopause.py)
        self.min_free_vram_mib = 0
        self.before_load = None
        self.before_load_timeout_s = 120.0               # #1997: how long the before_load command may run
        self.before_load_ignore_failure = False          # #1997: load even when it fails, without a VRAM check
        self.vram_free_wait_s = 15.0                     # how long a full card is waited on (memory given back)
        self.before_load_strict = False                  # #1997: refuse (503) whenever it fails
        self.vram_reserve = None                         # #533: the last POST /v1/vram reserve (None: the start's)
        self.vram_reserve_asked = False                  # a POST /v1/vram was made (vram_reserve None is then asked)
        self.vision_held = False                         # an elastic encoder holds VRAM the expert cache gave it
        self.last_image_at = 0.0                         # when an image turn last ended (the elastic encoder's idle)
        self.reasoning_loop_recovery = False
        self.reasoning_budget_tokens = 0                 # #123: the config's default thinking budget (0: none)
        self.repeat_stop_tokens = REPEAT_STOP_TOKENS     # #606: one token this many times in a row ends a reply (0: off)
        self.answer_loop_stop = False                    # 1.0: a list in the answer that starts over ends it (serve/answer_loop.py)
        self.loop_stop_repeats = LOOP_STOP_REPEATS       # 11-15: one 32-256-token block this many times ends it (0: off)
        self.default_max_tokens = DEFAULT_MAX_TOKENS     # 11-15: the cap when a request sends no max_tokens (0: none)
        self.anthropic_think_unasked = True               # #278: "anthropic_thinking": "on_request" -> False
        self.tool_choice_none = "drop"                   # "keep" (opt-in): the prompt keeps the tools (split_tools)
        self.format_instruction = "end"                   # C4: where a JSON format's instruction goes (structured.py)
        self.count_cache = collections.OrderedDict()      # R8: request body hash -> token count (count_tokens)
        self.count_cache_lock = threading.Lock()
        self.codex_base_instructions_file = None          # the Codex catalog's base instructions (a text file)
        # 0.94 (serve/helpers.py): Claude Code's helper calls - the quota probe answered here, titles and command
        # checks without thinking, prompt suggestions after the main conversation ("claude_code_helpers": false: off)
        self.helper_calls = True
        self.main_first = MainFirst()
        self.server_tool_rounds = 8                      # 0.94: server tool rounds (tool search, web) in one answer
        self.sidecars: dict = {}                         # 0.94: "embeddings" / "rerank" (serve/embeddings.py), lazy
        self.helper_lane = None                          # 0.94 (opt-in): serve/helpers.HelperLane, a small model
        # 0.94: stored and background Responses (in memory, bounded; STRATA_RESPONSES_* limits).  Kept only when a
        # request sends "store": true, unless the config's "responses_store_default": true follows OpenAI's default
        self.response_limits = store_api.limits_from_env()
        self.responses = ResponseStore.from_limits(self.response_limits)
        self.response_jobs = BackgroundJobs(self.responses, self.response_limits)
        self.responses_store_default = False
        self.tool_call_recovery = False                   # opt-in: tool calls in forms next to the template's
        self.undeclared_tool_calls = "call"               # 0.95 (Strata #4622): "text" (opt-in) keeps a call of an undeclared name as text; "call" = upstream 31c02061
        # 0.94 (serve/loop_guard.py): the same tool call this many times in a row gets a note before the next turn
        # (the config's "loop_guard"; 0: off)
        self.loop_guard_repeats = loop_guard.REPEATS
        self.loop_guard_window = loop_guard.TIMES       # 0.95: TIMES of the last WINDOW calls, same result (0: off)
        self.effort_seen = collections.deque(maxlen=EFFORT_KEEP)   # C11: (effort, start, length) of recent prompts
        self.effort_lock = threading.Lock()
        self.rendered = threading.local()               # the prompt text encode_prompt rendered last (this thread)
        # the thinking of recent replies, put back into a history turn a client sent without it (after upstream
        # 3f0cb0c2; serve/reasoning_memory.py; the config's "restore_reasoning": false turns it off)
        self.reasoning_memory = ReasoningMemory()
        self.note_role = None                             # the loop guard note's role (_loop_note_role)
        self.images = None                                # serve/images.py's ImageGen when the config has "images"
        self.restore_after_load = None                    # a session file an image job saved before it unloaded
        self.stop_ids = end_token_ids(tokenizer)        # one-token end markers only (pieces of one are text)
        # the end of thinking as one special token (DeepSeek's), else None: then only that token ends the thinking
        # (OutputParser.end_tokens); a template that spells the end as text keeps the text rule
        try:
            ids = tokenizer.encode(THINK_END, parse_special=True)
            plain = tokenizer.encode(THINK_END, parse_special=False)
            # 11-15: DeepSeek's </think> (128822) is a user-defined token that encodes to itself either way
            # (plain == ids), so the old `plain != ids` test left it in text mode and the #537 quote rule ate the real
            # end of thinking after a quote ('..."</think>You're welcome' -> empty answer; a measured survey).  One id for
            # the whole tag = a dedicated token: token mode.  Text mode only for a tag spelled with several tokens.
            self.think_end_id = ids[0] if len(ids) == 1 and len(plain) == 1 else None
        except Exception:
            self.think_end_id = None

    def loaded(self) -> bool:
        return not hasattr(self.engine, "alive") or self.engine.alive()

    def slot_action(self, slot: str, action: str, filename) -> tuple[int, dict]:
        """llama-server's POST /slots/{id}?action=save|restore {"filename": ...}: the conversation the engine holds,
        to or from a file in slot_save_path.  -> (HTTP status, body)."""
        def error(code, message):
            return code, {"error": {"code": code, "message": message,
                                    "type": "invalid_request_error" if code < 500 else "server_error"}}
        if not self.slot_save_path or not hasattr(self.engine, "session_file"):
            return error(501, "slot save/restore is disabled (start the server with --slot-save-path DIR)")
        if getattr(self.engine, "batch", 0):
            # #465 parallel requests do not hold the FIFO and share the engine's control lines: a session file
            # could interleave with a request being admitted, so the two are not combined (the engine refuses too)
            return error(501, "slot save/restore is not available with parallel requests (\"parallel\" / --batch)")
        if slot != "0":
            return error(400, "this server has one slot: 0")
        if action not in ("save", "restore"):
            return error(400, "action must be save or restore")
        why = slot_filename_problem(filename)
        if why:
            return error(400, f"filename {why}")
        path = os.path.join(self.slot_save_path, filename)
        if action == "restore":
            try:
                os.lstat(path)                              # the engine opens it without following a link
            except OSError:
                return error(404, f"no saved session named {filename}")
        self.last_request_at = time.time()                  # the idle unload counts this as activity
        with self.status_lock:
            self.status["queued"] += 1
        waiting = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                waiting = False
                if not self.loaded():
                    return error(503, "the model is not loaded")
                with self.status_lock:
                    self.status.update(busy=True, phase="saving the session" if action == "save"
                                       else "restoring a session", started=time.time(), first_token=None,
                                       prompt_tokens=None, generated=None, max_tokens=None)
                try:
                    if action == 'save' and getattr(self.engine, 'session_save_reclaim', False):
                        from serve.session_save_retry import session_file
                        r = session_file(self, action, path, SessionRefused)
                    else:
                        r = self.engine.session_file(action, path)
                except SessionRefused as e:
                    body = error(e.status, str(e))
                    body[1]["error"]["kind"] = e.kind
                    if e.published:
                        body[1]["error"]["published"] = True
                    return body
                except ValueError as e:                     # the request itself (an invalid command)
                    return error(400, str(e))
                finally:
                    with self.status_lock:
                        self.status["busy"] = False
                    self.last_request_at = time.time()
        finally:
            if waiting:                                     # never reached the FIFO (an exception while waiting)
                with self.status_lock:
                    self.status["queued"] -= 1
        if action == "save":
            return 200, {"id_slot": 0, "filename": filename, "n_saved": r["tokens"], "n_written": r["bytes"],
                         "timings": {"save_ms": r["ms"]}}
        return 200, {"id_slot": 0, "filename": filename, "n_restored": r["tokens"], "n_read": r["bytes"],
                     "timings": {"restore_ms": r["ms"]}}

    def set_aliases(self, aliases) -> None:
        """#297: the config's `aliases` - a list of names (or one comma-separated string), like llama-server's --alias.
        ValueError for anything else."""
        if aliases is None:
            aliases = []
        if isinstance(aliases, str):
            aliases = aliases.split(",")
        if not isinstance(aliases, list) or not all(isinstance(x, str) for x in aliases):
            raise ValueError(f"aliases={aliases!r}: expected a list of model names")
        names = []
        for x in (x.strip() for x in aliases):
            if x and x != self.model and x not in names:
                names.append(x)
        self.aliases = names

    def model_names(self) -> list[str]:
        return [self.model, *self.aliases]

    def model_for(self, req) -> str:
        """The name to answer with: the request's own when it is the model's name or an alias (#297), else the model's.
        Other names are still served, as before."""
        asked = req.get("model") if isinstance(req, dict) else None
        return asked if isinstance(asked, str) and asked in self.aliases else self.model

    def reported_ctx(self) -> int:
        """The context the endpoints report (/v1/status, /v1/models, /props, /health, /slots, /metrics): the engine's,
        or the last one it reported while it restarts (max_context is 0 until READY, and a client that sizes its
        prompt from it would send nothing, #351).  Reporting only: requests are checked in prepare()."""
        return int(getattr(self.engine, "max_context", 0) or getattr(self.engine, "known_ctx", 0) or 0)

    def reasoning_budget(self, req) -> int | None:
        """#123: the most tokens this request may think, or None: the request's `reasoning_budget_tokens`, else the
        name another provider uses for it (Strata 7ffd66628: vLLM's `thinking_token_budget`, Qwen's `thinking_budget`,
        llama.cpp's `thinking_budget_tokens` - what pi's thinkingTokenBudgetField sends; the first in that order wins),
        else llama.cpp's `reasoning_budget` (-1: no cap; one that is not a whole number is ignored), else the config's.
        0 (or less) means no budget, so a request can turn a configured one off.  ValueError (a 400) for a
        reasoning_budget_tokens (or one of its other names) that is not a whole number."""
        value = (req or {}).get("reasoning_budget_tokens") if isinstance(req, dict) else None
        for alias in BUDGET_ALIASES:
            if value is None and isinstance(req, dict):  # a null does not hide the next name
                value = req.get(alias)
        if value is None and isinstance(req, dict):
            value = llama_budget(req.get("reasoning_budget"))
        if value is None:
            value = self.reasoning_budget_tokens
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"reasoning_budget_tokens={value!r}: expected a whole number of tokens (0: no budget)")
        return value if value > 0 else None

    def _vision_down(self) -> bool:
        """The encoder should run and does not (the engine's load starts it again).  An on-demand encoder - the
        local "lazy" one or upstream's "elastic" one - is down between pictures by design."""
        return (self.vision is not None and hasattr(self.vision, "alive") and not self.vision.alive()
                and not getattr(self.vision, "lazy_vision", False) and not getattr(self.vision, "elastic", False))

    def _engine_reserve(self) -> int | None:
        """The VRAM the engine keeps free for other programs outside an elastic encoder's turn: the last POST /v1/vram
        reserve, or 0 when none was asked (the cache grows back to its full size; None would leave the reserve the engine
        started with, a segment or more below the size it had)."""
        return self.vram_reserve if self.vram_reserve_asked else 0

    def _vision_up(self):
        """The image turn's start for an elastic encoder that is not running (the caller holds self.fifo): the expert
        cache first keeps the encoder's elastic_mib of VRAM free on top of the reserve, then the encoder starts (load and
        warm-up, a few seconds).  If the cache cannot shrink (an engine without --vram-elastic, the resident low-RAM mode)
        the encoder starts anyway, as a non-elastic one would."""
        v = self.vision
        if not getattr(v, "elastic", False) or v.alive():
            return
        if hasattr(self.engine, "vram") and self.loaded():
            try:
                out = self.engine.vram((self._engine_reserve() or 0) + v.elastic_mib)
                self.vision_held = True
                print(f"[strata] images: the expert cache keeps {v.elastic_mib} MiB free for the image encoder "
                      f"({out.get('expert_cache_mib')} of {out.get('expert_cache_full_mib')} MiB left)", flush=True)
            except ValueError as e:
                print(f"[strata] images: the expert cache did not make room for the image encoder ({e}); starting "
                      "it anyway", flush=True)
        if self.vision_held:
            time.sleep(0.2)          # the driver's free-VRAM counter shows the cache's release a moment later
        free0, t0 = self.free_vram_mib(), time.time()
        v.restart()
        free1 = self.free_vram_mib()
        took = f", {free0 - free1} MiB of VRAM" if free0 is not None and free1 is not None else ""
        print(f"[strata] images: the image encoder started in {time.time() - t0:.1f} s{took}", flush=True)

    def _vision_idle_down(self, force: bool = False) -> str:
        """An elastic encoder idle for elastic_idle_s (or force) stops, and the expert cache takes its VRAM back:
        "down", "busy" (a request holds the turn, or a picture came more recently) or "nothing" (not elastic or not
        holding anything)."""
        v = self.vision
        if not getattr(v, "elastic", False) or not (self.vision_held or v.alive()):
            return "nothing"
        if not force and time.time() - self.last_image_at < v.elastic_idle_s:
            return "busy"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            v.unload()
            if self.vision_held and hasattr(self.engine, "vram") and self.loaded():
                out = self.engine.vram(self._engine_reserve())
                print(f"[strata] images: the image encoder stopped after {v.elastic_idle_s:g} s without a picture; "
                      f"the expert cache took its VRAM back ({out.get('expert_cache_mib')} of "
                      f"{out.get('expert_cache_full_mib')} MiB)", flush=True)
            self.vision_held = False
            return "down"
        finally:
            self.fifo.release()

    def start_vision_idle(self):
        v = self.vision
        if not getattr(v, "elastic", False):
            return
        print(f"[strata] images: the image encoder starts with the first picture and stops after {v.elastic_idle_s:g} s "
              f"without one; while it runs the expert cache keeps {v.elastic_mib} MiB free for it", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, v.elastic_idle_s / 4)))
                try:
                    self._vision_idle_down()
                except Exception as e:                 # tried again at the next turn; the thread keeps running
                    print(f"[strata] images: stopping the idle image encoder: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def free_vram_mib(self) -> int | None:
        """Free VRAM on the engine's (first) GPU, from NVML (AMD backend: amdgpu's sysfs files, #301); None when it can't
        be read (then nothing is refused)."""
        try:
            if getattr(self, "backend", None) == "hip":
                from serve.telemetry import free_vram_mib
                return free_vram_mib(int(getattr(self, "gpu_index", 0) or 0), amd=True)
            from serve.telemetry import _Nvml
            nv = _Nvml(int(getattr(self, "gpu_index", 0) or 0))
            if not nv.ok():
                return None
            m = nv.Mem()
            if nv.lib.nvmlDeviceGetMemoryInfo(nv.dev, ctypes.byref(m)) != 0:
                return None
            return int(m.free >> 20)
        except Exception:
            return None

    RESTART_LIMIT = 3    # engines in a row that died without finishing a request: then it is not started again by itself

    def _note_death(self) -> bool:
        """Count the running engine's death, once (its requests and the next one all come here).  -> True when the
        limit is reached.  An engine that had finished a request is always started again: it does not count, nor does
        one that was stopped on purpose (an image job unloads it without Service.unload)."""
        with self.status_lock:
            if self._engine_up and not self.loaded():
                self._engine_up = False
                if not getattr(self.engine, "unloaded", False):
                    self._deaths = 0 if self._engine_served else self._deaths + 1
                    self._death_oom = self.engine.oom_line() if hasattr(self.engine, "oom_line") else ""
                    self._start_error = ""
            return self._deaths >= self.RESTART_LIMIT

    def _note_failed_start(self, e: Exception) -> None:
        """A start whose tries all ended before READY counts as one death: without it every request started an engine
        that cannot start (and locks most of the RAM on the way) again, without limit."""
        with self.status_lock:
            self._deaths += 1
            self._death_oom = self.engine.oom_line() if hasattr(self.engine, "oom_line") else ""
            self._start_error = str(e).split("\n")[0]
            over = self._deaths >= self.RESTART_LIMIT
        if over:
            self._give_up(e)
        else:
            loadstate.failed(str(e), retry=True)

    def _note_finished(self, finish: str, whole: bool, tokens: int) -> None:
        """A request ended (the caller holds status_lock): when the engine did its work, the restart guard starts over.
        A whole answer counts even when the engine ended right after it; one that the user or the client stopped
        counts when the engine had written some of it and still runs."""
        if (tokens > 0 and self.loaded()) if finish in ("cancel", "disconnect") else (whole and finish != "error"):
            self._deaths, self._gave_up_said = 0, False
            self._engine_served = self._engine_up

    def _try_again(self) -> None:
        """The user asks for the engine (POST /load, /v1/load): one that kept dying gets its tries back."""
        if not self.loaded():
            self._note_death()                              # an uncounted one first, else it counts after the reset
            self._deaths, self._gave_up_said = 0, False

    def _give_up(self, e: Exception | None = None, say: bool = True) -> str:
        """The limit is reached: the page and the client (died_message) are told, and once the server window."""
        words = self._gave_up_words()
        if e is not None:
            e.gave_up = words
        loadstate.failed(words, retry=True, stopped=True)
        if say and not self._gave_up_said:
            print(f"[strata] {words[0].upper()}{words[1:]}.", flush=True)
        self._gave_up_said = True
        return words

    def _gave_up_words(self) -> str:
        oom = (f'It ran out of memory ("{self._death_oom}"): the graphics card\'s memory, or the RAM that graphics '
               "programs may lock, was full. Close other programs that use a graphics card (ComfyUI, other AI programs, "
               "games) first. " if self._death_oom else "")
        start = f"The last start failed: {self._start_error.rstrip('.')}. " if self._start_error else ""
        return (f"the engine stopped {self._deaths} times in a row without finishing a request, so it is not started "
                f"again by itself. {start}{oom}To try again: \"Try again\" on the chat page (or POST /load), or close this "
                "program and start it again")

    def ensure_loaded(self):
        """Start the engine if it is not running (unloaded, or it died - issue #27), after the before_load hook and
        the free-VRAM check.  The caller holds self.fifo.  EngineGaveUp when it keeps dying (RESTART_LIMIT)."""
        if self.loaded() and not self._vision_down():
            return
        if not self.loaded():
            if self._note_death():
                raise EngineGaveUp(self._give_up())
        hook_failed = None
        if self.before_load:
            cmd = self.before_load
            print(f"[strata] before loading: {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
            why = None
            try:
                r = subprocess.run(cmd, shell=isinstance(cmd, str), timeout=self.before_load_timeout_s,
                                   stdin=subprocess.DEVNULL)
                if r.returncode != 0:
                    why = f"it exited with code {r.returncode}"
            except subprocess.TimeoutExpired:
                why = f"it did not finish in {self.before_load_timeout_s:g} s (before_load_timeout_s)"
            except (OSError, subprocess.SubprocessError) as e:
                why = f"it could not run ({e})"
            if why is not None:
                # #1997: a failing hook (e.g. the other server's /unload that is still busy) may mean the GPU was not
                # given back.  A peer that is simply not running also makes `curl` fail (exit 7), so the exit code alone
                # does not refuse: the card's free VRAM decides (min_free_vram_mib, checked just below); "strict" always
                # refuses, "ignore" always loads.
                if self.before_load_strict and not self.before_load_ignore_failure:
                    print(f"[strata] the before_load command failed ({why}); the model stays unloaded and this "
                          "request is answered 503 - try again (before_load_strict)", flush=True)
                    raise GpuBusy(f"the before_load command failed ({why}): the GPU was not given back, so the "
                                  "model was not loaded; try again in a moment", retry_after=15)
                hook_failed = why
                if self.before_load_ignore_failure or not self.min_free_vram_mib:
                    print(f"[strata] the before_load command failed ({why}); loading anyway"
                          + ("" if self.before_load_ignore_failure else
                             " (set min_free_vram_mib to have the free VRAM checked, or before_load_strict to refuse)"),
                          flush=True)
                else:
                    print(f"[strata] the before_load command failed ({why}); checking the free VRAM", flush=True)
        if self.min_free_vram_mib and not (hook_failed and self.before_load_ignore_failure):
            free = self.free_vram_mib()
            deadline = time.time() + self.vram_free_wait_s   # memory another process just gave back can take a moment
            while free is not None and free < self.min_free_vram_mib and time.time() < deadline:
                time.sleep(0.5)
                free = self.free_vram_mib()
            if free is not None and free < self.min_free_vram_mib:
                if hook_failed and not self.before_load_ignore_failure:
                    print(f"[strata] the before_load command failed ({hook_failed}) and only {free} MiB of VRAM is "
                          f"free (the model needs {self.min_free_vram_mib}): not loading; 503", flush=True)
                raise GpuBusy(f"the GPU is in use by another program: {free} MiB of VRAM free, the model needs "
                              f"{self.min_free_vram_mib} (min_free_vram_mib) - it stays unloaded until that is free"
                              + (f"; the before_load command failed ({hook_failed})" if hook_failed else ""),
                              retry_after=15)
            if hook_failed and not self.before_load_ignore_failure:
                print(f"[strata] the before_load command failed ({hook_failed}), but {free} MiB of VRAM is free: "
                      "loading", flush=True)
        vision_started = False
        if self._vision_down():                         # first, as at a start: a GPU encoder takes its VRAM before
            print("[strata] starting the vision encoder ...", flush=True)   # the engine sizes its cache
            try:
                self.vision.restart()
            except Exception as e:
                raise EngineDied(f"the vision encoder failed to start: {e}") from e
            vision_started = True
        if self.loaded():
            return
        if getattr(self.engine, "unloaded", False):
            print("[strata] loading the model again (it was unloaded) ...", flush=True)
        else:
            code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
            print(f"[strata] the engine had stopped (exit code {code}); starting it again "
                  "(a minute or two) ...", flush=True)
        if self._death_oom and hasattr(self.engine, "say_pin_less"):
            self.engine.say_pin_less()
        self._death_oom = ""
        loadstate.begin()
        try:
            self.engine.restart()
        except Exception as e:
            if isinstance(e, EngineDied):
                self._note_failed_start(e)
            else:                                        # e.g. EngineStuck: no engine was started
                loadstate.failed(str(e), retry=True)
            if vision_started:
                self.vision.unload()
            raise
        loadstate.done()
        with self.status_lock:
            self._engine_up, self._engine_served = True, False
        print("[strata] the engine is running again", flush=True)
        if self.restore_after_load:                      # an image job unloaded it: its conversation comes back
            images_api.restore_session(self)
        if self.vram_reserve is not None and hasattr(self.engine, "vram"):   # #533: the reserve asked for last
            try:
                self.engine.vram(self.vram_reserve)
            except (ValueError, EngineDied) as e:
                print(f"[strata] the VRAM reserve ({self.vram_reserve} MiB) was not applied: {e}", flush=True)

    vram_wait_s = 300.0                                  # #533: how long POST /v1/vram waits for a running request

    def vram(self, reserve_mib: int | None) -> dict:
        """#533, POST /v1/vram: keep `reserve_mib` of VRAM free for other programs (None: the reserve the engine
        started with), applied between requests - a request that is running finishes first (up to wait_s).  Only an
        engine started with --vram-elastic (the config's "vram_elastic": true) can do it; it never resizes on its own.
        An unloaded engine applies it when it loads.  -> {"status": ..., and the engine's figures}."""
        if not hasattr(self.engine, "vram"):
            raise ValueError("this engine cannot resize its VRAM use")
        if not self.fifo.acquire(timeout=self.vram_wait_s):
            raise ModelBusy("a request is still running; try again when it has finished")
        # parallel requests do not hold the fifo: the engine's control lines (a prompt being admitted) are taken too,
        # and the engine refuses a resize while a slot decodes
        ctl = getattr(self.engine, "ctl", None) if getattr(self.engine, "batch", 0) else None
        if ctl is not None and not ctl.acquire(timeout=self.vram_wait_s):
            self.fifo.release()
            raise ModelBusy("a request is still running; try again when it has finished")
        try:
            if not self.loaded():
                self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
                return {"status": "not loaded", "reserve_mib": reserve_mib,
                        "note": "applied when the model loads"}
            # an elastic encoder that runs keeps its VRAM on top of the asked reserve
            out = self.engine.vram((reserve_mib or 0) + self.vision.elastic_mib if self.vision_held else reserve_mib)
            self.vram_reserve, self.vram_reserve_asked = reserve_mib, True
            print(f"[strata] VRAM: {out.get('vram_free_mib')} MiB free, expert cache {out.get('expert_cache_mib')} of "
                  f"{out.get('expert_cache_full_mib')} MiB ({out.get('expert_slots')} experts)", flush=True)
            return {"status": "ok", **out}
        finally:
            if ctl is not None:
                ctl.release()
            self.fifo.release()

    def _say_died(self, e: Exception) -> None:
        """The server window's line for an engine that died (or was ended, #481) in the middle of a request."""
        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
        log = getattr(self.engine, "log_path", None)
        then = "The next request starts the engine again"
        if self._note_death():
            then = self._give_up(e, say=False)              # (said in the line below)
            then = then[0].upper() + then[1:]
        print(f"[strata] {e}. {note} {then}.{' Its log: ' + log if log else ''}", flush=True)

    def load(self, again: bool = False):
        """POST /load and every generation request: start the engine now if it is unloaded (raises GpuBusy).
        `again`: the user asks for it (POST /load), so an engine that kept dying gets its tries back."""
        if again:
            self._try_again()
        # a request is on its way: the idle thread must not unload between this and the request's own start
        self.last_request_at = time.time()
        if self.loaded() and not self._vision_down():
            return
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        with self.status_lock:                          # #1603: waiting for the fifo to start the engine is queued, not nothing
            self.status["queued"] += 1
        counted = True
        try:
            with self.fifo:
                with self.status_lock:
                    self.status["queued"] -= 1
                counted = False
                loading = time.perf_counter()
                if trace is not None:
                    with self.status_lock:
                        trace["queue_s"] += round(loading - waiting, 3)
                        trace["state"] = "loading"
                try:
                    self.ensure_loaded()
                finally:
                    if trace is not None:
                        with self.status_lock:
                            trace["load_s"] += round(time.perf_counter() - loading, 3)
                            trace["state"] = "queued"
        finally:
            if counted:
                with self.status_lock:
                    self.status["queued"] -= 1

    UNLOAD_WAIT_S = 300.0       # #1997: POST /unload?wait=1 waits this long for the running turn (wait=<s> to choose)

    def unload_waiting(self, wait_s: float) -> str:
        """#1997: unload(), but a running or queued request is waited for (up to wait_s) instead of answering "busy":
        a peer server that needs this GPU can then free the card on the server's terms.  "busy" after wait_s."""
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            r = self.unload()
            if r != "busy" or time.monotonic() >= deadline:
                return r
            time.sleep(0.25)

    def unload(self, idle_for: float | None = None) -> str:
        """Stop the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, or
        with idle_for: one ran more recently than that) or "unsupported"."""
        if not hasattr(self.engine, "unload"):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):
            return "busy"
        try:
            if not self.engine.alive():
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            self._engine_up = False                         # on purpose: not a death (_note_death)
            self.engine.unload()
            if self.vision is not None and hasattr(self.vision, "unload"):
                self.vision.unload()
            self.vision_held = False
            print(f"[strata] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''}; "
                  "the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def start_lazy_vision(self, reserve_mib: int, idle_s: float):
        """local (Indra's Mirror): a "lazy" image encoder on an elastic expert cache.  Before the encoder starts (its
        first uncached image; the caller holds the FIFO, so the engine is idle) the cache shrinks until `reserve_mib`
        is free; after `idle_s` without an encode the encoder stops and the cache grows back to the start's reserve."""
        v = self.vision
        if v is None or not getattr(v, "lazy_vision", False):
            return
        # reserve_mib 0 (an encoder on the CPU): nothing to make room for on the card - the expert cache stays as it is
        elastic = reserve_mib > 0 and hasattr(self.engine, "vram") and \
            bool((getattr(self.engine, "info", {}) or {}).get("vram_elastic", True))

        def make_room():
            if not elastic or not self.loaded():
                return
            try:
                out = self.engine.vram(reserve_mib)
                print(f"[strata] lazy vision: expert cache shrunk for the encoder ({out.get('expert_slots')} slots, "
                      f"{out.get('vram_free_mib')} MiB free)", flush=True)
            except (ValueError, EngineDied) as e:
                print(f"[strata] lazy vision: could not shrink the expert cache ({e}); starting the encoder anyway",
                      flush=True)
        v.on_start = make_room
        print(f"[strata] lazy vision: the encoder starts with the first image and stops after {idle_s:.0f} s idle",
              flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(15.0, idle_s / 4)))
                if not v.alive() or time.time() - v.last_used < idle_s:
                    continue
                if not self.fifo.acquire(timeout=1.0):  # a request is running: the next turn
                    continue
                try:
                    if not v.alive() or time.time() - v.last_used < idle_s:
                        continue
                    v.unload()
                    out = self.engine.vram(self.vram_reserve) if elastic and self.loaded() else {}
                    print(f"[strata] lazy vision: encoder stopped after {idle_s:.0f} s idle"
                          + (f"; expert cache grown back ({out.get('expert_slots')} slots)" if out else ""), flush=True)
                except Exception as e:                  # the thread keeps running
                    print(f"[strata] lazy vision: {e}", flush=True)
                finally:
                    self.fifo.release()
        threading.Thread(target=loop, daemon=True, name="strata-lazy-vision").start()

    def start_idle_unload(self):
        if not self.idle_unload_s or not hasattr(self.engine, "unload"):
            return
        print(f"[strata] the model unloads after {self.idle_unload_s} s without requests", flush=True)

        def loop():
            while True:
                time.sleep(max(1.0, min(30.0, self.idle_unload_s / 4)))
                try:
                    self.unload(idle_for=self.idle_unload_s)
                except EngineStuck as e:                # tried again at the next turn; the thread keeps running
                    print(f"[strata] idle unload: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[strata] could not save the shared settings: {e}", flush=True)
        return self.shared

    def effort_default(self) -> str | None:
        """The thinking level of a request that names none: the Chat settings shared with apps first, then the config's
        "reasoning_effort" (#1641).  Every API reads it here (the Responses API did not: 0.1.44.1)."""
        return self.shared.get("reasoning_effort") or self.config_effort

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        effort = self.effort_default()
        if not s and not effort:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if not req.get("reasoning_effort") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "backend", None) == "hip")
            if getattr(self, "engine", None) is not None and hasattr(self.engine, "gpu_busy"):
                # #1317: the quick frozen-engine check does not end an engine whose GPU is busy (a long prompt chunk on a
                # slow card keeps the GPU at work while the host thread sleeps)
                self.engine.gpu_busy = lambda: (self.telemetry.snapshot()["now"].get("gpu_util") or 0) >= 10

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds.  Returns 0.0 while nothing is generating.  With parallel requests:
        the sum of theirs."""
        with self.status_lock:
            many = [(dict(st), list(rt)) for st, rt in self.live_reqs.values()]
        if many:
            return sum(self._rate_of(st, rt) for st, rt in many)
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        return self._rate_of(s, rate)

    @staticmethod
    def _rate_of(s, rate):
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time()
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"] - s.get("paused_s", 0.0))

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            many = [dict(st) for st, _ in self.live_reqs.values()] or [dict(self.status)]
        return sum(s["generated"] / max(1e-6, time.time() - s["first_token"] - s.get("paused_s", 0.0)) for s in many
                   if s.get("busy") and s.get("first_token"))

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.status.get("first_token") is None
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    # what the monitor tells of a request made with another API key: that it ran, how long and how much, not its text
    OTHERS_FIELDS = ("id", "path", "started_at", "finished_at", "state", "stream", "http_status", "usage", "timings",
                     "queue_s", "load_s", "first_token_s", "wallclock_s")

    def begin_request(self, path, req, owner="public"):
        """#332: a monitor record for this request, or None when the monitor is off (nothing is kept then).  `owner`:
        the Handler's _response_owner, whose key may read its text (request_records)."""
        if not self.api_monitor:
            return None
        raw = json.dumps(req, ensure_ascii=False, indent=2)
        record = {"id": uuid.uuid4().hex[:12], "path": path, "model": req.get("model") or self.model,
                  "started_at": time.time(), "state": "queued", "stream": bool(req.get("stream")),
                  "response_format": (req.get("response_format") or {}).get("type")
                  if isinstance(req.get("response_format"), dict) else None,
                  "input": raw[:262144], "input_truncated": len(raw) > 262144,
                  "output": "", "reasoning": "", "output_truncated": False, "reasoning_truncated": False,
                  "queue_s": 0.0, "load_s": 0.0, "first_token_s": None,
                  "_clock": time.perf_counter(), "_owner": owner}
        with self.status_lock:
            self.api_requests.append(record)
        self.request_trace.record = record
        return record

    def request_records(self, request_id=None, viewer="public"):
        def seen(r):
            if viewer in ("public", r["_owner"]):
                return r
            return {**{k: r[k] for k in self.OTHERS_FIELDS if k in r}, "other_key": True, "_clock": r["_clock"]}
        with self.status_lock:
            records = [seen(r) for r in self.api_requests]
            if request_id:
                record = next((r for r in records if r["id"] == request_id), None)
                if record is None:
                    return None
                return {k: v for k, v in record.items() if not k.startswith("_")}
            return [{k: v for k, v in r.items()
                     if k not in ("input", "output", "reasoning", "response") and not k.startswith("_")}
                    | {"wallclock_s": r.get("wallclock_s", round(time.perf_counter() - r["_clock"], 3))}
                    for r in reversed(records)]

    def metrics(self, all_requests=False, viewer=None) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series).  `viewer`: see status_for."""
        with self.status_lock:
            s = dict(self.status)
            if self.live_reqs:                          # parallel requests: the newest one's status
                s = {**s, **dict(list(self.live_reqs.values())[-1][0]), "queued": s.get("queued", 0)}
            s = status_for(s, viewer)
            hist = list(self.history)
            totals = dict(self.totals)
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and s.get("first_token") is None:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        elif not self.loaded():
            state = "unloaded"
        else:
            state = "idle"
        live = {"state": state, "queued": s.get("queued", 0), "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None,
                # local: what it is thinking and writing right now (the decoded text tails, ~4 KB each)
                "thinking": (s.get("reasoning_tail") or "") if s.get("busy") else None,
                "output": (s.get("output_tail") or "") if s.get("busy") else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress
        par = int(getattr(self.engine, "batch", 0) or 0)
        if par:                                         # #465: the requests running together, slot by slot
            with self.status_lock:
                running = len(self.live_reqs)
            slots = self.engine.slots_view() if hasattr(self.engine, "slots_view") else []
            # the requests in flight that are not in a slot: the one alone on the solo path, or waiting their turn
            in_slots = sum(1 for x in slots if x["state"] != "idle")
            live.update(parallel=par, running=running, slots=slots, outside_slots=max(0, running - in_slots),
                        waiting=int(getattr(self.engine, "waiting", 0) or 0),
                        admitting=int(getattr(self.engine, "admitting", 0) or 0))
            if running and state == "idle":
                live["state"] = "generating"
        if hasattr(self.engine, "replica_view"):        # opt-in replicas: each one's state and requests routed to it
            live["replicas"] = self.engine.replica_view()
        engine = {"model": self.model, "max_context": self.reported_ctx(), "images": self.vision is not None,
                  "images_missing": self.vision_missing if self.vision is None else "",
                  # what the dashboard labels the model with: the config's "display_name" and an engine adapter's
                  # note on how it currently runs (serve_ds41.py: the routing mode)
                  "display_name": getattr(self, "display_name", None), "mode": getattr(self, "mode_note", None),
                  **dict(getattr(self.engine, "info", {}) or {})}
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        parked = self.conv_log.poll(getattr(self.engine, "log_path", None), getattr(self.engine, "log_start", None))
        return {"engine": engine, "live": live, "requests": hist[::-1][:None if all_requests else 12],
                "conversation_cache": conversation_cache_view(engine, hist, totals, parked),
                "requests_kept": len(hist), "totals": totals, "hardware": tel["now"],
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the drafts and requests as strata:*."""
        with self.status_lock:
            s, t = dict(self.status), dict(self.totals)
            running = len(self.live_reqs) or int(bool(s.get("busy")))
        prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
        prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the conversation cache already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s",
             prompt_n / prompt_s if prompt_s else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s",
             t["output_tokens"] / decode_s if decode_s else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", running),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("strata:requests_total", "counter", "Requests finished", t["requests"]),
            ("strata:drafts_offered_total", "counter", "Speculative draft tokens offered", t["drafts_offered"]),
            ("strata:drafts_accepted_total", "counter", "Speculative draft tokens accepted", t["drafts_accepted"]),
            ("strata:model_loaded", "gauge", "1 while the model is loaded", int(self.loaded())),
        ]
        return "".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n"
                       for name, kind, help_, value in rows)

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.reported_ctx()
        images = self.vision is not None
        return {
            "service": "strata", "model": self.model,
            "loaded": self.loaded(), "auto_load": hasattr(self.engine, "restart"),
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "prompt_and_validate",
                                  "constrained_decoding": grammar_api.enabled() and
                                  (getattr(self.engine, "info", {}) or {}).get("json_grammar") == 1,
                                  "stream_buffered": True,
                                  # C4: a format with tools is for the final answer; strict tools' calls are checked
                                  "with_tools": True, "strict_tools": True, "instruction": self.format_instruction},
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            # one request at a time (more wait their turn), or "parallel": N batch slots (#465)
            "concurrency": {"serving": max(1, int(getattr(self.engine, "batch", 0) or 0)),
                            "requested": max(1, int(getattr(self.engine, "batch", 0) or 0))},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/completions",
                         *ollama_api.RUN_PATHS],
            "vision": {"enabled": images, "available": images, "error": None},
            "image_generation": self.images.status() if self.images is not None else {"enabled": False},
            "activity": {"requests": totals["requests"] + int(busy), "in_flight": int(busy) + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "vram": dict((getattr(self.engine, "info", {}) or {}).get("vram") or {},
                         elastic=bool((getattr(self.engine, "info", {}) or {}).get("vram_elastic"))),
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    def render_prompt(self, messages, tools, kwargs) -> str:
        """The template rendered.  Half a character left in it (request_json cannot see one inside a call's arguments,
        which are JSON text themselves) becomes U+FFFD, one for one, so marked spans keep their places."""
        return _HALF.sub("\ufffd", self._render_prompt(messages, tools, kwargs))

    def _render_prompt(self, messages, tools, kwargs) -> str:
        """The template rendered.  #458: with `effort_end`, a request with a non-default effort (low, medium or no
        thinking) is rendered as a default one up to the answer - the same prompt start, so the conversation cache
        keeps it - and its effort follows in a short system turn right before the answer (thinking off: the template's
        empty thinking block).  The engine (--tail-role-token) checkpoints in front of that turn."""
        effort = kwargs.get("reasoning_effort")
        off = kwargs.get("enable_thinking") is False
        if not self.effort_end or (not off and effort in (None, "", "xhigh", "high")):
            return self.template.render(messages, tools=tools, **kwargs)
        base = {k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
        history = self.template.render(messages, tools=tools, add_generation_prompt=False, **base)
        full = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        mine = self.template.render(messages, tools=tools, add_generation_prompt=False, **kwargs)
        if not full.startswith(mine):                  # a template this cannot take apart: rendered as asked
            return full
        tail = "" if off else EFFORT_TURN.format(EFFORT_TEXT.get(effort, EFFORT_TEXT["medium"]))
        return history + tail + full[len(mine):]

    def split_tools(self, choice, tools):
        """tool_choice "none" -> (the tools the prompt lists, the tools the reply may call); any other choice: `tools`
        twice.  By default "none" drops them from both, which changes the start of the prompt: the whole conversation
        is read again.  With "tool_choice_none": "keep" the prompt lists them as on the turns before
        (server_tools.UncallableTools), and run(no_calls=True) reads no call."""
        if tool_choice_of(choice)[0] != "none":
            return tools, tools
        if self.tool_choice_none != "keep" or not server_tools_api.shown(tools):
            return None, None
        return server_tools_api.UncallableTools(tools), None

    def format_with_tools(self, listed, tools) -> bool:
        """prepare_format's `with_tools`: may this reply call a tool - but an instruction at the start of the prompt
        must read the same on every turn, so there it goes by the tools the prompt lists."""
        return bool(listed if self.format_instruction == "start" else tools)

    def encode_prompt(self, messages, tools, kwargs) -> list[int]:
        """The request's prompt: the template rendered and tokenized.  #537: a <think> / </think> written inside a
        message's text is encoded as the text it is, not as the model's reasoning markers (the template's own are).
        A control token's text (<|im_start|>, <|im_end|>, <|endoftext|>, ...) inside a message is text as well: only
        the control tokens the template writes are control tokens."""
        if isinstance(tools, server_tools_api.UncallableTools):
            messages = server_tools_api.with_no_call_note(messages)
        tools = server_tools_api.shown(tools)          # 0.94: deferred tools (defer_loading) are not in the list
        marked, marked_tools, changed = mark_think_literals(messages, tools, self.literals)
        prompt = self.render_prompt(marked, marked_tools, kwargs)
        self.rendered.text = prompt                     # C11: for prepare's effort_check
        if timing.ON:
            timing.stamp("rendered", chars=len(prompt))
        if not changed:
            ids = self.tok.encode(prompt, parse_special=True)
        else:
            prompt, plain = unmark_think_literals(prompt, self.literals)
            ids = self.tok.encode(prompt, parse_special=True, plain=plain)
        if timing.ON:
            timing.stamp("tokenized", tokens=len(ids))
        return ids

    @contextlib.contextmanager
    def _turn(self, cancel=None):
        """The engine's single turn (self.fifo) for an image encode.  #1999: a client that leaves while this request
        waits for it gives its place up (ClientGone), as a queued generation does (#1619).  It stands in the same line."""
        cancel = cancel if cancel is not None else threading.Event()
        order = self.main_first
        place = order.enter(cancel, False)
        try:
            while not order.acquire(place, self.fifo, 1.0):
                if cancel.is_set():
                    raise ClientGone()
            order.took(place)
            try:
                yield
            finally:
                self.fifo.release()
        finally:
            order.leave(place)

    vision_missing = ""     # the config's "vision_missing": pictures are on, but these parts are not installed

    def pictures_note(self) -> str:
        """Why this server reads no pictures and what to do, for its answers and the chat page"""
        if self.vision_missing:
            return (f"pictures are on but not set up, missing: {self.vision_missing}.  Run 'Enable Pictures.bat' in the "
                    "DeepSeek folder: it installs what is missing; then start again")
        return "pictures are off: run 'Enable Pictures.bat', then start again"

    def _note_unreadable_tool_images(self, messages, cancel=None):
        """A picture a tool returned (Claude Code's Read of an image file) that this server cannot read - it has no
        image encoder, or the encoder refuses that picture - becomes a short note in its place instead of a 400.
        Clients resend the whole history every turn, so one unreadable tool picture would fail every later request of
        the conversation; a picture the user sends keeps the 400.  A picture that encodes stays in the cache, so the
        prompt's own encode below finds it."""
        fetched = {}                     # a URL's bytes, so prepare() does not download the same picture again
        for m in messages:
            content = m.get("content")
            if m.get("role") != "tool" or not isinstance(content, list):
                continue
            for n, item in enumerate(content):
                if not isinstance(item, dict) or item.get("type") != "image":
                    continue
                why = None if self.vision is not None else "this server has no image encoder" + (
                    f": {self.pictures_note()}" if self.vision_missing else "")
                said = why
                if why is None:
                    src = item["source"]
                    try:
                        if cancel is not None and cancel.is_set():
                            raise ClientGone()
                        if src.startswith(("http://", "https://")):
                            src = fetched[item["source"]] = Vision.download(src)   # outside the FIFO, as in prepare()
                        if self._pictures_known([src]) is not None:
                            continue              # read before: no wait for a turn for every old picture of the chat
                        with self._turn(cancel):  # the encoder takes its turn with the requests (see below)
                            self.vision.encode(src)
                    except (ValueError, OSError) as e:
                        why, said = str(e), quietlog.where(e)
                if why is not None:
                    print(f"[strata] a picture a tool returned was left out of the prompt: {said}", flush=True)
                    content[n] = {"type": "text", "text": f"[image omitted: {why}]"}
        return fetched

    def _pictures_known(self, sources, details=None):
        """The pictures' embeddings when all of them were read before (a chat sends its old pictures every time), or None."""
        known = getattr(self.vision, "encoded_all", None)
        return known(sources, details) if known is not None else None

    def count_prompt(self, messages, tools, kwargs) -> int:
        """The prompt's tokens for a count: its pictures at the size they will have, without running the encoder."""
        n = len(self.encode_prompt(messages, tools, kwargs))
        size = getattr(self.vision, "image_tokens", None)    # None: no encoder, or one whose sizes are not known here
        if size is None:
            return n
        return n + sum(size(src, detail) - 1                 # - 1: the marker the prompt has for it
                       for src, detail in zip(images_of(messages), image_details_of(messages)))

    def expand_image_tokens(self, ids, encoded):
        """Expand the template's image markers into one token per encoder row."""
        pad = self.tok.encode(IMAGE_PAD, parse_special=True)[0]
        start = self.tok.encode(VISION_START, parse_special=True)[0]
        literal = self.tok.encode(IMAGE_PAD, parse_special=False)
        out, k = [], 0
        for j, t in enumerate(ids):
            if t == pad and j > 0 and ids[j - 1] == start:
                if k == len(encoded):
                    raise ValueError("the prompt and its images do not match")
                out += [pad] * encoded[k][1]
                k += 1
            elif t == pad:
                out += literal
            else:
                out.append(t)
        if k != len(encoded):
            raise ValueError("the prompt and its images do not match")
        return out

    def prepare(self, messages, tools, kwargs, max_new=None, force=None, req=None, cancel=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means the default:
        self.default_max_tokens (60K), or the rest of the context when that is less or the default is 0.  `force` (forced_call): without thinking the reply starts with it, so it ends the
        prompt; with thinking, Service.run writes it once the thinking is over."""
        # `cancel` (#1999): set when the client hangs up; the downloads, the wait for the turn and the encodes stop
        # between pictures and raise ClientGone
        if timing.ON:
            timing.stamp("converted")
        if getattr(self.requester, "limited", False) and any(
                not str(src).startswith(("data:", "http://", "https://")) for src in images_of(messages)):
            raise ValueError("this API key may only ask the models, so a picture by file path is not read: send the picture "
                             "itself (a data: URL)")
        messages, context = self._restore_reasoning(messages, kwargs)
        messages = self._loop_guard(messages)
        fetched = self._note_unreadable_tool_images(messages, cancel)
        if timing.ON:
            timing.stamp("images")
        self.rendered.text = None
        if isinstance(tools, server_tools_api.UncallableTools):
            print(f"[strata] tool_choice none: {len(tools)} tool(s) stay in the prompt for the conversation cache; "
                  f"this reply calls none", flush=True)
        ids = self.encode_prompt(messages, tools, kwargs)
        if self.rendered.text is not None:
            self.effort_check(self.rendered.text)       # C11: a log line only
            self.rendered.text = None
        thinking = self.reply_thinks(ids, kwargs)
        if force and not thinking:
            ids = ids + self.tok.encode(self.FORCE_LEAD + force, parse_special=True)
        self.embeddings.path = None
        self.embeddings.keys = None
        images = images_of(messages)
        details = image_details_of(messages)
        if images:
            if self.vision is None:
                raise ValueError("this server was started without the vision encoder ("
                                 f"{self.pictures_note()}), so it cannot read images")
            # An image URL is downloaded first, outside the FIFO: under it, a slow server held every other request
            # for as long as urlopen waited.
            def fetch(src):
                if cancel is not None and cancel.is_set():
                    raise ClientGone()
                return fetched[src] if src in fetched else Vision.download(src) \
                    if src.startswith(("http://", "https://")) else src
            images = [fetch(src) for src in images]
            # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
            # run on the GPU at the same time - an encode during a running request left that request stuck at
            # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
            # same FIFO as the requests.  Pictures that were all read before need no encoder and no turn: with
            # another user's answer running, the request would wait for two turns, one here and one for its answer.
            encoded = self._pictures_known(images, details)
            if encoded is not None:
                self.last_image_at = time.time()
            else:
                with self._turn(cancel):
                    self._vision_up()
                    try:
                        kw = {"details": details} if any(details) else {}   # OpenAI's detail: "low" = fewer tokens
                        encoded = (self.vision.encode_all(images, cancel, **kw) if hasattr(self.vision, "encode_all")
                                   else [self.vision.encode(src) for src in images])
                    finally:
                        self.last_image_at = time.time()
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
            ids = self.expand_image_tokens(ids, encoded)
        max_new = self.fit_answer(ids, max_new)
        if images:
            # The request's images in one file for GENI (~10 MB a picture), written once nothing above refuses the
            # request: one refused after it (the engine starting, no room) left it in the vision directory for good,
            # one more for every retry of a 503.  run() deletes it; drop_embeddings() if run() never starts.
            combined = combined_embeddings_path(self.vision.dir, sum(Path(p).stat().st_size for p, _ in encoded))
            self.embeddings.path = combined             # first, so a half-written one is found as well
            # #2228: each picture's key is its normalized bytes' hash (the encoder's file name), so the engine's
            # conversation cache matches a picture by what it is, not by its embedding floats: a picture encoded again
            # (an encoder restart, the cache's eviction) with other bits still matches its checkpoints
            self.embeddings.keys = [Path(p).stem[:16] for p, _ in encoded]
            write_temporary(combined, [p for p, _ in encoded])
        if req is not None and req.get("strata_prefix") is not None:
            req["strata_prefix"] = self.resolve_prefix(req["strata_prefix"], messages, tools, kwargs, ids, bool(images))
        if req is not None and SHARED_PREFIX:          # #59: set here only (a client's own value is dropped)
            req.pop("strata_sys_end", None)
            n = 0 if images else self.shared_start(ids, self.system_end(messages, tools, kwargs, ids), req)
            if n > 0:
                req["strata_sys_end"] = n
        if timing.ON:
            timing.stamp("prepared")
        self.reasoning_memory.prepared(ids, context)
        return ids, thinking, max_new

    FORCE_LEAD = ""                     # what the template writes between an answer and its calls (serve_ds41 sets it)

    def reply_thinks(self, ids, kwargs) -> bool:
        """Whether the reply to the prompt `ids` starts inside the thinking."""
        return kwargs.get("enable_thinking", True) is not False

    def fit_answer(self, ids, max_new) -> int:
        """The most tokens the reply to this prompt may have: `max_new` where it fits the context, the default for an
        unset one (see prepare).  ContextOverflow (a 400) for a request that does not fit."""
        ctx = self.engine.max_context
        if ctx <= 0:
            if getattr(self.engine, "starting", False):   # #344: (re)starting, not a prompt that is too long
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
            # a failed restart leaves max_context 0: check against the last known context, so the request reaches
            # run() - which starts the engine again - instead of failing with "exceeds the context (0)" forever
            ctx = getattr(self.engine, "known_ctx", 0)
            if ctx <= 0:
                raise EngineStarting("the engine is starting (a minute or two); try again shortly")
        room = ctx - CTX_SLACK - len(ids)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) leaves no room to answer in the context "
                                      f"({ctx}); requests are never truncated", len(ids), ctx)
            unset = max_new is None or max_new <= 0
            max_new = min(room, self.default_max_tokens) if unset and self.default_max_tokens > 0 else room
        elif max_new > room:
            if not self.fit_max_tokens:
                raise ContextOverflow("request exceeds the context window: "
                                      f"prompt ({len(ids)} tokens) + max tokens ({max_new}) exceeds the context "
                                      f"({ctx}); requests are never truncated. Send a smaller "
                                      f"max_tokens (at most {max(0, room)} here), or add \"fit_max_tokens\": true to "
                                      "the model's strata-<model>.json to shorten it to the room left (#545)",
                                      len(ids), ctx, max_new)
            max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
        return max_new

    def _restore_reasoning(self, messages, kwargs):
        """An earlier assistant turn sent back without its thinking (many agent clients drop it) gets the thinking
        this server wrote for it, when the conversation before it and its answer are exactly the reply's
        (serve/reasoning_memory.py).  DeepSeek V4.1's encoder renders that thinking (always with tools), so without
        it the prompt left the conversation cache at that turn and everything after it was read again."""
        messages, context, n, missed = self.reasoning_memory.restore(messages, getattr(self.requester, "owner", None))
        if n:
            print(f"[strata] thinking put back into {n} earlier answer{'s' if n > 1 else ''} the client sent without it",
                  flush=True)
        elif missed and kwargs.get("enable_thinking") is not False:
            print("[strata] the previous answer came back without its thinking and matches no reply remembered for "
                  "this conversation; it is rendered as sent", flush=True)
        return messages, context

    SYSTEM_END_MEMO = 8                                     # #59: system + tools blocks whose tokens are kept

    def system_end(self, messages, tools, kwargs, ids) -> int:
        """#59 (STRATA_SHARED_PREFIX): where the prompt's leading system + tools block ends, in tokens - the common start
        of `ids` and the block rendered alone (the leading system / developer messages with the tools, no generation
        prompt), tokenized as encode_prompt does.  0 when the prompt has no such block (or nothing after it), or the
        template will not render it alone.  The block's tokens are memoized: agents send the same one every turn."""
        k = 0
        while k < len(messages) and isinstance(messages[k], dict) and messages[k].get("role") in ("system", "developer"):
            k += 1
        shown = server_tools_api.shown(tools)
        if k >= len(messages) or (k == 0 and not shown):
            return 0
        head = messages[:k]
        try:
            key = hashlib.sha256(json.dumps([head, shown, kwargs], sort_keys=True, default=str).encode("utf-8")).hexdigest()
        except (TypeError, ValueError):
            key = None
        memo = self.__dict__.setdefault("_system_end_memo", collections.OrderedDict())
        lock = self.__dict__.setdefault("_system_end_lock", threading.Lock())
        with lock:
            head_ids = memo.get(key) if key is not None else None
            if head_ids is not None:
                memo.move_to_end(key)
        if head_ids is None:
            try:
                marked, marked_tools, changed = mark_think_literals(head, shown, self.literals)
                effort = kwargs.get("reasoning_effort")
                off = kwargs.get("enable_thinking") is False    # render_prompt's rule for #458's effort_end
                kw = ({k_: v for k_, v in kwargs.items() if k_ not in ("reasoning_effort", "enable_thinking")}
                      if self.effort_end and (off or effort not in (None, "", "xhigh", "high")) else dict(kwargs))
                kw["add_generation_prompt"] = False
                text = self.template.render(marked, tools=marked_tools, **kw)
                if changed:
                    text, plain = unmark_think_literals(text, self.literals)
                    head_ids = self.tok.encode(text, parse_special=True, plain=plain)
                else:
                    head_ids = self.tok.encode(text, parse_special=True)
            except Exception as e:  # noqa: BLE001 - a hint only: the request goes on without it (said once a block)
                print(f"[strata] shared prefix: the system + tools block could not be rendered alone ({quietlog.where(e)})", flush=True)
                head_ids = []
            if key is not None:
                with lock:
                    memo[key] = head_ids
                    while len(memo) > self.SYSTEM_END_MEMO:
                        memo.popitem(last=False)
        n = 0
        for x, y in zip(head_ids, ids):
            if x != y:
                break
            n += 1
        return n if 0 < n < len(ids) else 0

    def together(self) -> int:
        """How many waiting prompts the running engine reads in one batch (STRATA_READ_TOGETHER); 0 = one at a time."""
        n = (getattr(self.engine, "info", None) or {}).get("together")
        return n if isinstance(n, int) and n >= 2 else 0

    def shared_start(self, ids, n: int, req) -> int:
        """Where the part of the prompt that other requests share ends: `n`, the system + tools block's end (serve_ds41.py
        can know a later place)."""
        return n

    PREFIX_END = "\u0001strata-prefix-end\u0001"          # marks where a message's shared part ends in the rendered prompt

    def resolve_prefix(self, spec, messages, tools, kwargs, ids, has_images=False) -> dict:
        """R1: `"strata_prefix"` marks the start of the prompt as a shared read-only prefix: a long document that many
        short questions follow.  Three ways to say where it ends: `{"messages": K}` (the first K messages), `{"message":
        I, "chars": N}` (the first N characters of message I's text: a document and its question in one message) or
        `{"tokens": N}`.  The engine reads the prompt in two parts there, keeps the checkpoint at the boundary pinned
        (never evicted) and does not park the branch it leaves, so N questions cost one prefix.  Returns
        {"tokens": N} (what the engine's `pin=N` takes: always a prefix of the prompt's ids, the tokenizer's merge across
        the boundary included), or {} when the prefix cannot be marked (said in the log: the request is never refused for
        it).  A malformed field is a 400."""
        keys = ("messages", "message", "chars", "tokens")
        if (not isinstance(spec, dict) or not spec or any(k not in keys for k in spec) or
                set(spec) not in ({"messages"}, {"tokens"}, {"message", "chars"})):
            raise ValueError('strata_prefix: {"messages": K} (the first K messages), {"message": I, "chars": N} (the first '
                             'N characters of message I) or {"tokens": N}')
        for k, v in spec.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < (0 if k == "message" else 1):
                raise ValueError(f"strata_prefix.{k}: a whole number ({'0' if k == 'message' else '1'} or more)")
        if has_images:
            print("[strata] strata_prefix ignored: the request has images", flush=True)
            return {}
        what = ",".join(f"{k}={v}" for k, v in spec.items())

        def lcp(a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n

        def head_ids(msgs):
            """The ids the rendered `msgs` start with (a message's trailing marker cut at PREFIX_END when it is there)."""
            marked, marked_tools, changed = mark_think_literals(msgs, tools, self.literals)
            effort = kwargs.get("reasoning_effort")
            off = kwargs.get("enable_thinking") is False        # render_prompt's rule for #458's effort_end
            kw = ({k: v for k, v in kwargs.items() if k not in ("reasoning_effort", "enable_thinking")}
                  if self.effort_end and (off or effort not in (None, "", "xhigh", "high")) else dict(kwargs))
            kw["add_generation_prompt"] = False
            text = _HALF.sub("\ufffd", self.template.render(marked, tools=marked_tools, **kw))   # as render_prompt
            cut = text.find(self.PREFIX_END)
            if cut >= 0:
                text = text[:cut]
            if changed:
                text, plain = unmark_think_literals(text, self.literals)
                return self.tok.encode(text, parse_special=True, plain=plain)
            return self.tok.encode(text, parse_special=True)

        if "tokens" in spec:
            n = spec["tokens"]
        elif "messages" in spec:
            k = spec["messages"]
            if k >= len(messages):
                print(f"[strata] strata_prefix.messages={k} ignored: the request has {len(messages)} message(s) and the "
                      "prefix must leave at least the last one", flush=True)
                return {}
            head = head_ids(messages[:k])
            n = lcp(head, ids)
        else:
            i, chars = spec["message"], spec["chars"]
            text = messages[i].get("content") if 0 <= i < len(messages) else None
            if not isinstance(text, str) or chars > len(text):
                print(f"[strata] strata_prefix ignored: message {i} has no text of {chars} characters", flush=True)
                return {}
            cut = messages[:i] + [{**messages[i], "content": text[:chars] + self.PREFIX_END}]
            head = head_ids(cut)
            n = lcp(head, ids)
        if n < 1 or n >= len(ids) - 1:
            print(f"[strata] strata_prefix {what} ignored: it leaves no usable prefix of the {len(ids)}-token prompt "
                  f"(common start {n})", flush=True)
            return {}
        return {"tokens": n}

    def effort_check(self, prompt: str) -> str | None:
        """C11 / R4 (log only): when the effort header (effort_header) of this prompt differs from the one of the latest
        recent request whose prompt starts the same without it - the same conversation, its effort or thinking
        switched - say that the whole conversation is read again.  -> the line, or None."""
        label, head, length = effort_header(prompt)
        with self.effort_lock:
            prev = None
            for e in reversed(self.effort_seen):
                k = min(EFFORT_MATCH_CHARS, e[2] // 2, length // 2)
                if k > 0 and e[1][:k] == head[:k]:
                    prev = e
                    break
            self.effort_seen.append((label, head, length))
        if prev is None or prev[0] == label:
            return None
        line = f"[strata] effort changed ({prev[0]} -> {label}): the whole conversation is read again"
        print(line, flush=True)
        return line

    def _loop_guard(self, messages):
        """0.94 (serve/loop_guard.py): a request that answers the results of a tool call the model has made
        loop_guard_repeats times in a row, with the same arguments, gets one short note after those results, right
        before the model's turn - for this prompt only (the client's conversation is not changed).  Any other request
        is returned as it came, so it renders exactly as before."""
        hit = loop_guard.repeated(messages, self.loop_guard_repeats)
        if hit is not None:
            names, times = hit
            print(f"[strata] loop guard: {self._calls_said(names)} repeated {times} times", flush=True)
            return messages + [{"role": self._loop_note_role(), "content": loop_guard.note(names, times)}]
        # 0.95: also a call the last WINDOW calls since the user's message hold TIMES times with the same result
        # (A, B, A, B ...; after Maya 770ddef).  Off with the run guard (repeats 0) or {"window": false}.
        hit = loop_guard.windowed(messages, self.loop_guard_window) if self.loop_guard_repeats else None
        if hit is None:
            return messages
        names, times = hit
        print(f"[strata] loop guard: {self._calls_said(names)} made {times} times in the last {loop_guard.WINDOW} calls", flush=True)
        return messages + [{"role": self._loop_note_role(), "content": loop_guard.window_note(names, times)}]

    @staticmethod
    def _calls_said(names: str) -> str:
        return "a tool call" if ", " not in names else f"{names.count(', ') + 1} tool calls"      # no names in the log

    def _loop_note_role(self) -> str:
        """"system" when the template takes a system message in the middle of a conversation (DeepSeek V4.1's does),
        else "user" (Qwen's template refuses a late system message; the server makes a client's late ones user
        messages too)."""
        if self.note_role is None:
            try:
                self.template.render([{"role": "system", "content": "a"}, {"role": "user", "content": "b"},
                                      {"role": "system", "content": "c"}], tools=None)
                self.note_role = "system"
            except Exception:  # noqa: BLE001 - any refusal: the role every template takes
                self.note_role = "user"
        return self.note_role

    def drop_embeddings(self) -> None:
        """Delete the combined image file prepare() wrote when no run() took it over (a run deletes its own as it
        ends): a request can end before its answer starts - its client gone, anything raised after prepare() - and
        then nothing else would.  The handler calls this when a request is done."""
        path, self.embeddings.path = getattr(self.embeddings, "path", None), None
        if path is not None:
            Path(path).unlink(missing_ok=True)

    def _note(self, n, evs, st=None, rate=None):
        with self.status_lock:
            s = self.status if st is None else st
            s["generated"] = n
            if s.get("first_token") is None:
                s["first_token"] = time.time()
            (self.rate if rate is None else rate).append((time.time(), n))   # the live rate's window (RATE_WINDOW_S)
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = ((s.get("tail") or "") + (ev.text or ""))[-600:]
                # local: the live thinking and answer text, kept separately, for /metrics and /slots
                if ev.kind == "reasoning":
                    s["reasoning_tail"] = ((s.get("reasoning_tail") or "") + (ev.text or ""))[-4000:]
                elif ev.kind in ("content", "tool_call", "tool_start"):
                    s["output_tail"] = ((s.get("output_tail") or "") + (ev.text or ""))[-4000:]

    def _progress(self, last_print, every=1.0, st=None):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status if st is None else st)
        el = now - s.get("started", now)
        if s.get("first_token") is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read (#29)
            print(f"[strata] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(1e-6, now - s["first_token"] - s.get("paused_s", 0.0))
            # #984: while a thinking budget applies, the thinking line shows it, not the request's max_tokens
            limit = (f"budget {s['thinking_budget']} (max {s.get('max_tokens')})"
                     if s["phase"] == "thinking" and s.get("thinking_budget") else f"max {s.get('max_tokens')}")
            print(f"[strata] {s['phase']}: {s['generated']} of {limit} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    def run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
            declared_only=False, raw=False, no_calls=False) -> Iterator[tuple[str, object]]:
        """The request's events (see _run); with "prevent_sleep" in the config, the PC stays awake while it runs or waits.
        `no_calls`: the prompt lists tools this reply may not call (split_tools): a call it writes is text.
        `declared_only`: see OutputParser (Chat Completions and Anthropic pass it).  `raw`: a text completion, whose
        reply is text only (serve/completions.py)."""
        ka = self.keep_awake
        if ka is not None:
            ka.acquire()
        context = None if raw else self.reasoning_memory.context_of(ids)    # the conversation prepare() rendered `ids` from
        reasoning, content, calls = [], [], []
        try:
            for item in self._run(ids, thinking, tools, max_new, sampling, cancel, force, declared_only, raw,
                                  no_calls):
                if context is not None and item[0] == "event":
                    ev = item[1]
                    if ev.kind == "reasoning":
                        reasoning.append(ev.text or "")
                    elif ev.kind == "content":
                        content.append(ev.text or "")
                    elif ev.kind == "tool_call" and ev.call is not None:
                        calls.append(ev.call)
                elif context is not None and item[0] == "done" and (item[1] or {}).get("finish") not in (
                        "cancel", "disconnect", "error"):
                    self.reasoning_memory.remember(context, "".join(content), calls, "".join(reasoning))
                yield item
        finally:
            if ka is not None:
                ka.release()

    def place_free(self) -> bool:
        """The config's "queue_limit": is there room for one more request?  True counts it in `in_flight`; the caller
        takes it out again when the request ends."""
        with self.status_lock:
            waiting = max(self.in_flight - 1, self.status["queued"])        # (the second: background responses too)
            if self.queue_limit and waiting >= self.queue_limit:
                return False
            self.in_flight += 1
            return True

    def _turn_over(self, wrote_s: float, prompt: int, wrote: int, left: int, cost: float | None,
                   holds: bool = False) -> bool:
        """Turn-taking: should the running answer make room now?  `wrote_s`: how long it has written this turn;
        `prompt`, `wrote`: the tokens this turn began with and has added; `left`: how many it may still write; `cost`:
        what going on after its last pause cost it (seconds; None: not paused yet); `holds`: the engine keeps the
        answer's state, so nothing is read again."""
        if not self.main_first.waits() or left < TURN_MIN_LEFT:
            return False
        if cost is None:
            cost = statistics.median(self.switch_s) if self.switch_s else 0.0
        if prompt < TURN_KEPT_FROM and not holds:
            cost = max(cost, (prompt + wrote) / TURN_READ_RATE)
        if wrote_s < min(max(self.turn_s, TURN_COST * cost), max(self.turn_s, TURN_MAX_S)) or cost > TURN_MAX_COST_S:
            return False
        with self.status_lock:
            return len(self.paused) < TURN_PAUSED and \
                sum(self.paused.values()) + prompt + wrote <= TURN_PAUSED_TOKENS

    def _clean_cut(self, seg) -> bool:
        """Does the wrap-up read as the same tokens when the conversation comes back as text?  After a full stop it does
        not ("." and the wrap-up's blank line are one token then), and the next turn would leave the cached tokens here."""
        extra = self.tok.encode(REASONING_WRAP_UP, parse_special=True)
        whole = self.tok.encode(self.tok.decode(seg[-16:]) + REASONING_WRAP_UP, parse_special=True)
        return whole[-len(extra) - 1:] == seg[-1:] + extra

    def _run(self, ids, thinking, tools, max_new, sampling, cancel, force=None,
             declared_only=False, raw=False, no_calls=False) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..}).
        `force` (forced_call): the opening of the call the reply must make - see prepare()."""
        request, notes = sampling, {}                  # notes: REPLY_NOTES
        defaults = {**self.sampling_defaults, **self.shared}   # the config's, then the Chat settings shared with apps
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        if tools:
            sampling = penalty_api.with_tools(sampling)
        seed = (sampling or {}).get("seed")
        seeded = isinstance(seed, int) and not isinstance(seed, bool) and seed > 0      # it asked for the same text again
        sampling = with_request_seed(sampling)
        # #123: read after the merge, so a budget shared through POST /settings is seen like the other keys
        budget = self.reasoning_budget(sampling) if thinking else None
        if budget and max_new and max_new > 0:
            # #984: a budget at or near max_tokens never fires before the reply is cut off while still thinking, so
            # it has no answer.  Close the thinking early enough to leave room for one.
            reserve = min(max(ANSWER_RESERVE_MIN, max_new // 4), max_new // 2)
            if budget > max_new - reserve:
                print(f"[strata] thinking capped at {max_new - reserve} of max_tokens {max_new} to leave room for "
                      f"the answer (budget {budget})", flush=True)
                asked_budget, budget = budget, max(1, max_new - reserve)
                note = budget_note(request, asked_budget, budget, max_new)
                if note:
                    notes["strata_thinking_budget"] = note
        parser = OutputParser(thinking=thinking, tools=tools, stream_tools=True, recover=self.tool_call_recovery,
                              declared_only=declared_only or no_calls,
                              deferred=self.undeclared_tool_calls == "call" and not no_calls)   # 0.95 (#4622): the default, every name is a call
        if raw:
            parser = completions_api.RawParser()
        # C4: parallel_tool_calls false / disable_parallel_tool_use: the reply ends at its first complete call
        single, one_done = bool(tools) and one_call_only(sampling), False
        think_end_id = None if raw else getattr(self, "think_end_id", None)
        if think_end_id is not None:
            parser.end_tokens = 0       # token mode: only the end-of-thinking token closes the reasoning

        def feed_token(t):
            """detok.push(t) for the parser, counting the end-of-thinking token first (token mode)."""
            if t == think_end_id and parser.end_tokens is not None:
                parser.end_tokens += 1
            return detok.push(t)
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        run_tok, run_len, repeated = None, 0, False     # #606: the current run of one repeated token
        loop_period = 0                                 # 11-15: the repeated block's length when a content loop ended it
        on = (sampling or {}).get("answer_loop_stop")
        answer_loop = AnswerLoop() if (self.answer_loop_stop if on is None else on) and not raw else None
        list_loop = None                                # 1.0: (lines, copies) of a list in the answer that starts over
        thinking_n = 0                                  # tokens written while thinking (Responses' reasoning_tokens)
        stop_list = stop_strings(sampling)
        stops = StopMatcher(stop_list) if stop_list else None

        def cut(evs):
            """The events with the answer's text cut at a stop string (OpenAI stop, Anthropic stop_sequences)."""
            if stops is None:
                return evs
            out = []
            for ev in evs:
                if stops.hit is not None:
                    break                               # nothing after the stop string is sent
                if ev.kind == "content":
                    text = stops.push(ev.text or "")
                    if text:
                        out.append(Event("content", text))
                    continue
                held = stops.flush()                    # a stop string does not run across a tool call or thinking
                if held:
                    out.append(Event("content", held))
                out.append(ev)
            return out
        opening = []                                    # without thinking the prompt ends with the forced opening:
        if force and not thinking:                      # the parser reads it as if the model had written it
            opening, force = parser.feed(force), None
        tail = ""                                       # the last characters written (the newlines before a call)
        answered, close_retried = False, False          # #1053: content or a call came out; the thinking was closed
        nf_retried = False                              # #879: the request was sent again after non-finite logits
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        recovery_count, reasoning_text, repeat_coverage = 0, "", 0.0
        looped, next_loop_check = False, LOOP_CHECK_EVERY       # #728: reasoning that repeats whole passages
        to_answer = thinking and self.reasoning_loop_recovery == "answer"   # a loop closes the thinking, once a reply
        loop_len, loop_at = 0, 0                        # the repeated passage's length; where it was seen
        raw_ids = []                                    # every generated id (STRATA_DEBUG: dump raw model text)
        emb, self.embeddings.path = getattr(self.embeddings, "path", None), None   # this run's to delete now
        img_keys, self.embeddings.keys = getattr(self.embeddings, "keys", None), None
        if emb and img_keys:
            sampling = {**(sampling or {}), "strata_img_keys": img_keys}   # #2228: sent beside the embeddings file
        # Only a DONE line replaces engine.last, so a request that died, errored or was disconnected must not have
        # the PREVIOUS request's decode figures recorded as its own: each pass keeps its own DONE (a segment) if
        # one arrived.  A reasoning-budget continuation is another native generation, not another API request,
        # so the generated reasoning must not become this request's cached input (#615).
        segments = []
        whole = False                                   # the reply ran to its end (or the user's stop)
        trace = getattr(self.request_trace, "record", None)
        waiting = time.perf_counter()
        # #465: with "parallel" (the engine's batch slots) requests run at once: each keeps its own status and rate
        # window (self.status says busy while any runs); one at a time they are self.status / self.rate, as before
        par = bool(getattr(self.engine, "batch", 0))
        st = {} if par else self.status
        rate = collections.deque(maxlen=32) if par else self.rate
        with self.status_lock:
            self.status["queued"] += 1
        # 0.94 (serve/helpers.py): a prompt suggestion yields the turn to the main conversation, and so does a
        # background response (which is not stopped for it)
        order = self.main_first if not par else None
        low = (sampling or {}).get("strata_background") is True
        helper = bool((sampling or {}).get("strata_preemptible"))
        # STRATA_READ_TOGETHER (off by default): the engine can read this prompt together with another waiting one.  Only text with a
        # kept start, no schema, no scores; the same API key and steering strengths.  "strata_tune": {"read_together": false} = alone
        tune = (sampling or {}).get("strata_tune") if isinstance((sampling or {}).get("strata_tune"), dict) else {}
        together = 0 if par or emb or raw or helper or low else self.together()
        read = (ids, (getattr(self.requester, "owner", None), tune.get("focus"), tune.get("focus2"))) if together and (sampling or {}).get("strata_sys_end") \
            and tune.get("read_together") is not False \
            and not (sampling or {}).get("strata_score") and not grammar_api.engine_key(sampling, getattr(self.engine, "info", None)) else None
        place = order.enter(cancel, helper or low, stoppable=not low, read=read) if order else None
        # Turn-taking.  Not for a prompt suggestion (it is stopped instead) or pictures (the engine does not keep such a
        # conversation).  A request with its own seed only while the engine can hold the answer: else it cannot go on with
        # the same random draws.  Never for a reply the engine holds to a JSON schema (below, once the engine has started)
        shares = order is not None and self.turn_s > 0 and not (helper and not low) and not emb
        hold = Hold() if shares else None
        hold_ok, parked, resent, stop_s = True, False, 0, 0.0   # no hold was refused; one waits in the engine; its tokens
        #                                                         that come again; how long the engine took to pause
        holds = False                                   # this request has the engine's turn (self.fifo)
        cost, went_on, held = None, None, []            # the last resume's cost; when it began; the pass's earlier tokens

        def give_back():
            nonlocal holds
            if holds:
                holds = False
                self.fifo.release()

        def others_turn():
            """Pause this answer: the others' turn, then its own again.  Keep-alives while it waits; False when it was
            cancelled meanwhile.  Its status is kept here, since self.status is the running request's."""
            nonlocal st, rate, place, holds, went_on
            t0 = time.time()
            with self.status_lock:
                st, rate = dict(self.status), collections.deque(maxlen=32)
                self.status["busy"] = False
                self.status.pop("tail", None)
                self.status.pop("tool", None)
                self.status["queued"] += 1              # nothing may unload the model now
                self.paused[id(st)] = len(prompt)
                if trace is not None:
                    trace["state"] = "paused"
            key, old = id(st), place
            place = order.enter(cancel, old["pre"], stoppable=False, resume=True)    # in line before the turn is free
            order.leave(old)
            give_back()
            try:
                while not order.acquire(place, self.fifo, QUEUE_BEAT_S):
                    if cancel.is_set():
                        return False
                    yield "ping", "paused"
                holds = True
                order.took(place)
            finally:
                with self.status_lock:
                    self.status["queued"] -= 1
                    self.paused.pop(key, None)
                    st["paused_s"] = st.get("paused_s", 0.0) + time.time() - t0
            self.ensure_loaded()                        # it may have died in someone else's turn
            with self.status_lock:
                self.status.pop("paused_s", None)
                self.status.update((k, v) for k, v in st.items() if k != "queued")
                st, rate = self.status, self.rate
                rate.clear()
                if trace is not None:
                    trace["state"] = "generating"
            went_on = time.perf_counter()
            return True
        try:
            # --batch: the engine runs several requests at once (StrataEngine.generate_batched orders them)
            turn = contextlib.ExitStack()
            if place is not None:
                turn.callback(lambda: order.leave(place))
            if not getattr(self.engine, "batch", 0):
                # #1619: a request waiting for the single turn sends a keep-alive every QUEUE_BEAT_S, so a client with
                # a stream idle timeout does not abort a healthy queued request (and its retry read the prompt again);
                # a client that left while queued gives its place up instead of taking the turn only to cancel there
                got = False
                try:
                    while not got:
                        got = order.acquire(place, self.fifo, QUEUE_BEAT_S) if order else \
                            self.fifo.acquire(timeout=QUEUE_BEAT_S)
                        if got:
                            holds = True
                            turn.callback(give_back)
                        elif cancel.is_set():
                            break
                        else:
                            yield "ping", None
                except BaseException:                    # the consumer closed us at a ping: no longer queued
                    with self.status_lock:
                        self.status["queued"] -= 1
                    turn.close()
                    raise
                if not got:                              # cancelled while queued
                    with self.status_lock:
                        self.status["queued"] -= 1
                    turn.close()
                    yield "done", {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None,
                                   "reasoning_tokens": 0, "reasoning_recoveries": 0}
                    return
            if place is not None:
                order.took(place)
            if timing.ON:
                timing.stamp("turn")
            with turn:
                try:
                    with self.status_lock:
                        if trace is not None:
                            trace["queue_s"] += round(time.perf_counter() - waiting, 3)
                            trace["state"] = "generating"
                        if not par:
                            self.status["queued"] -= 1
                    # issue #27: it died in an earlier request (or was unloaded) - start it again instead of failing
                    # (parallel requests do not hold the fifo: one of them starts it, the others wait for that).
                    # #1603: a parallel request stays counted as queued until it is registered as running below -
                    # waiting here for the fifo (an image encode, a /v1/vram resize) left it neither - and one on a
                    # loaded engine has nothing to start, so it does not wait for the fifo at all
                    try:
                        if not par:
                            self.ensure_loaded()
                        elif not (self.loaded() and not self._vision_down()):
                            with self.fifo:
                                self.ensure_loaded()
                    except BaseException:
                        if par:
                            with self.status_lock:
                                self.status["queued"] -= 1
                        raise
                    if grammar_api.engine_key(sampling, getattr(self.engine, "info", None)):
                        shares, hold = False, None      # never paused: the reply's grammar would begin anew after it
                    if timing.ON:
                        timing.stamp("loaded")
                    with self.status_lock:
                        if par:
                            self.status["queued"] -= 1
                        st.pop("paused_s", None)
                        st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids),
                                  generated=0, started=time.time(), first_token=None, tool=None, tail="", reasoning_tail="", output_tail="",
                                  max_tokens=max_new, reasoning_recoveries=0, thinking_budget=budget,
                                  _owner=getattr(self.requester, "owner", None))
                        if par:
                            self.live_reqs[id(st)] = (st, rate)
                            self.status.update(st)
                        self.last_request_at = time.time()
                        rate.clear()                    # the previous request's samples must not leak into this one
                    before = getattr(self.engine, "last", None)
                    last_print = time.time()
                    prompt, thought = ids, 0            # thought: the reasoning tokens so far (the budget's count)
                    asked = len(ids)                    # the prompt's own tokens; the reply so far follows them
                    for ev in opening:
                        yield "event", ev
                    resumed = False                     # this pass goes on after a pause
                    while True:
                        segment_before = getattr(self.engine, "last", None)
                        segments_before = len(segments)     # (#879: a pass sent again leaves no segment)
                        in_hold = hold is not None and self.turn_hold and getattr(self.engine, "holds", False)
                        shaped = penalty_api.going_on(sampling, len(prompt) - asked) if len(prompt) > asked else sampling
                        more = {"hold": hold} if in_hold else {}
                        if read and place is not None and prompt is ids:     # the first pass: with the prompts that wait
                            others = order.read_with(place, together - 1, TOGETHER_WAIT_S)
                            if others:
                                more["others"] = others
                        gen = self.engine.generate(prompt, max_new - n, shaped, cancel, embeddings=emb) if emb \
                            else self.engine.generate(prompt, max_new - n, shaped, cancel, **more)
                        recover_prompt = None
                        seg, wrap, leaving = [], False, False   # this pass's tokens; the budget is reached; closed
                        nonfinite = False               # #879: the engine ended this pass on non-finite logits
                        opens = False                   # the thinking is over: write the forced call's opening
                        pause, began = False, None      # the others' turn now; this pass's first token's time
                        if not resumed:
                            held = []
                        try:
                            # A value the frontend holds back (a tool call's array or object argument is sent
                            # whole, once complete) can keep the stream silent for minutes while tokens are
                            # generated; a client's idle timeout then ends the request.  Send the same keep-alive
                            # the engine's heartbeat sends when nothing has gone out for KEEPALIVE_S.
                            last_out = time.perf_counter()
                            for t in gen:
                                if t is None:               # heartbeat while the engine is quiet
                                    last_print = self._progress(last_print, st=st)
                                    last_out = time.perf_counter()
                                    yield "ping", "paused" if went_on is not None else None
                                    continue
                                if began is None:
                                    began, parked = time.perf_counter(), False
                                    if went_on is not None:     # what the pause cost: reading its last tokens again, or
                                        #                         putting its state away and back
                                        exact = in_hold and getattr(self.engine, "reused", 0) == len(prompt)
                                        again_s, went_on = began - went_on, None
                                        cost = again_s + stop_s
                                        with self.status_lock:
                                            st["paused_s"] += again_s
                                            if exact or len(prompt) - len(held) >= TURN_KEPT_FROM:
                                                self.switch_s.append(cost)
                                            self.totals["pauses"] = self.totals.get("pauses", 0) + 1
                                            self.totals["pauses_held"] = self.totals.get("pauses_held", 0) + exact
                                            self.totals["pause_cost_s"] = round(
                                                self.totals.get("pause_cost_s", 0.0) + cost, 3)
                                n += 1
                                if timing.ON and n == 1:
                                    timing.stamp("first token")
                                if place is not None and n == 1:
                                    order.first_token(place)    # a suggestion told to stop ends here
                                if trace is not None and trace["first_token_s"] is None:
                                    with self.status_lock:
                                        trace["first_token_s"] = round(time.perf_counter() - trace["_clock"], 3)
                                if t in self.stop_ids:
                                    if force and parser.state == "reasoning" and parser.buf == THINK_END:
                                        opens = True    # #537: the held </think> was the end: the call opens there
                                        break
                                    finish = "stop"
                                    raw_ids.append(t)
                                    break
                                if t == think_end_id and think_end_id is not None and answered and \
                                        getattr(self, "think_end_stops_answer", False) and think_end_ends_answer(parser):
                                    # 1.0 (Straydog b6a912f): a second end of thinking after the answer has started
                                    # ends the reply there.  As text the model read it as a new start and wrote its
                                    # answer again (a routing bias raises its odds: Straydog measured 0.007 -> 0.15-0.5)
                                    finish = "stop"
                                    raw_ids.append(t)
                                    print("[strata] the end of thinking again after the answer: the reply ends there",
                                          flush=True)
                                    break
                                raw_ids.append(t)
                                seg.append(t)
                                thinking_n += parser.state in ("reasoning", "rcall")
                                run_len = run_len + 1 if t == run_tok else 1
                                run_tok = t
                                if self.repeat_stop_tokens and run_len >= self.repeat_stop_tokens:
                                    if to_answer and parser.state == "reasoning" and \
                                            run_len < self.repeat_stop_tokens + LOOP_ANSWER_WAIT:
                                        loop_len, loop_at = 1, loop_at or n     # closed below, at a clean cut
                                    else:
                                        repeated = True     # #606: a degenerate output, not an answer: end it here
                                        break
                                if self.loop_stop_repeats and n % LOOP_STOP_EVERY == 0 and \
                                        len(raw_ids) >= LOOP_STOP_MIN * self.loop_stop_repeats:
                                    loop_period = periodic_tail(raw_ids, self.loop_stop_repeats)
                                    if loop_period and to_answer and parser.state == "reasoning":
                                        loop_len, loop_at, loop_period = loop_period, loop_at or n, 0
                                    elif loop_period:
                                        repeated = True     # a content loop: ended as "length", as #606
                                        break
                                piece = feed_token(t)
                                tail = (tail + piece)[-2:]
                                evs = cut(parser.feed(piece))
                                self._note(n, evs, st, rate)
                                last_print = self._progress(last_print, st=st)
                                for ev in evs:
                                    if self.reasoning_loop_recovery and not to_answer and ev.kind == "reasoning":
                                        reasoning_text += ev.text or ""
                                    if ev.kind in ("content", "tool_start", "tool_call"):
                                        answered = True
                                    yield "event", ev
                                    if answer_loop is not None and ev.kind == "content" and list_loop is None:
                                        list_loop = answer_loop.feed(ev.text or "")
                                    if single and ev.kind == "tool_call":
                                        one_done = True     # nothing after the first call is sent
                                        break
                                if one_done:
                                    finish = "stop"         # gen.close() below STOPs the engine
                                    break
                                if list_loop and not (stops is not None and stops.hit is not None):
                                    break                   # ended as "length", as the loops above
                                if evs:
                                    last_out = time.perf_counter()
                                elif time.perf_counter() - last_out >= KEEPALIVE_S:
                                    last_out = time.perf_counter()
                                    yield "ping", None
                                if stops is not None and stops.hit is not None:
                                    finish = "stop"         # gen.close() below STOPs the engine, as for a stop token
                                    break
                                if to_answer and parser.state == "reasoning":
                                    if not loop_len and n >= next_loop_check:
                                        next_loop_check = n + LOOP_CHECK_EVERY
                                        loop_len = repeating_tail(raw_ids[-LOOP_ANSWER_WINDOW:], LOOP_ANSWER_TOKENS,
                                                                  LOOP_ANSWER_COPIES)
                                        loop_at = n
                                    # the budget's clean point (below); a call held back in the thinking is not cut either
                                    if loop_len and not parser.buf and not parser.pending and not detok.pending() and (
                                            n >= loop_at + WRAP_WAIT or self._clean_cut(held[-16:] + seg)):
                                        wrap = True
                                        break
                                elif (self.reasoning_loop_recovery and self.reasoning_loop_recovery != "answer"
                                        and not recovery_count and parser.state == "reasoning"
                                        and n >= next_loop_check and not parser.buf and not parser.pending
                                        and not detok.pending()):
                                    next_loop_check = n + LOOP_CHECK_EVERY
                                    repeat_coverage = reasoning_repeat_coverage(reasoning_text)
                                    if repeat_coverage >= LOOP_COVERAGE:
                                        if self.reasoning_loop_recovery == "stop":
                                            looped = True        # #728: end the reply here, as for a repeated token
                                            break
                                        if not emb:              # "recover": not for a request with pictures
                                            recover_prompt = focused_recovery_prompt(self.tok, ids, raw_ids)
                                            if recover_prompt is not None:
                                                break
                                if budget and parser.state == "reasoning":
                                    thought += 1
                                    # at a clean point: no tag held back, no character split across tokens
                                    # (and, for a few tokens, one the next prompt will be split at the same way)
                                    if thought >= budget and not parser.buf and not detok.pending() and (
                                            thought >= budget + WRAP_WAIT or max_new - n < ANSWER_RESERVE_MIN - WRAP_WAIT
                                            or self._clean_cut(held[-16:] + seg)):
                                        wrap = True
                                        break
                                if force:
                                    if any(ev.kind in ("tool_start", "tool_call") for ev in evs):
                                        force = None    # the model is writing a call of its own
                                    elif parser.state == "content" and not parser.buf and not detok.pending():
                                        opens = True
                                        break
                                # turn-taking: any token will do, since the text's state (a half character, tag, call or
                                # stop string) stays here and only the tokens go back to the engine
                                if shares and (not seeded or in_hold and hold_ok) and self._turn_over(
                                        time.perf_counter() - began, len(prompt), len(seg), max_new - n, cost,
                                        in_hold and hold_ok):
                                    pause = True
                                    if in_hold:
                                        hold.pause = True
                                    break
                        except EngineNonFinite:
                            nonfinite = True
                        except EngineDied as e:
                            finish = "error"
                            self._say_died(e)
                            raise
                        except ValueError as e:             # the engine's ERR line (it may have ended after it)
                            finish = "error"
                            print(f"[strata] the engine reported an error: {e}", flush=True)
                            raise
                        except GeneratorExit:               # the client went away: an engine that never acknowledges
                            leaving = True                  # the STOP below is ended, but no error replaces this
                            raise
                        finally:
                            closing = time.perf_counter()
                            try:
                                gen.close()             # STOP+drain to THIS request's DONE while still holding the
                                #                         fifo, so a stop-token break can't leave the shared engine
                                #                         queue mid-drain for the next request to read as its own DONE
                            except EngineSilent as e:   # #481: the STOP was never acknowledged: the engine is ended
                                finish = "error"
                                self._say_died(e)
                                if not leaving and not cancel.is_set():
                                    raise
                            finally:
                                if pause:
                                    parked = in_hold and hold.pause
                            segment_done = getattr(self.engine, "last", None)
                            if segment_done is not None and segment_done is not segment_before:
                                segments.append(dict(segment_done))
                                if resumed:             # reading its own words again is not the request's prompt
                                    segments[-1]["prompt_ms"] = 0.0
                                    if in_hold and segments[-1].get("reused") == len(prompt):   # nor do they count twice
                                        segments[-1]["generated"] = max(0, segments[-1]["generated"] - resent)
                        resumed, resent, stop_s = False, 0, 0.0
                        if pause and not cancel.is_set():
                            prompt, held = prompt + seg, held + seg
                            resumed = True
                            if parked:
                                resent, stop_s = hold.unread, time.perf_counter() - closing
                                ended = segment_done.get("finish") if segment_done is not segment_before else "cancel"
                                if max_new - n < 1 or ended != "cancel" and not hold.unread:
                                    # every token is here (and 0 more would mean "no limit"): done, and the hold dropped
                                    finish = "stop" if ended == "stop" else "length"
                                    self.engine.drop(hold, now=True)
                                    parked = False
                                    break
                                if ended != "cancel":   # the answer had ended before the pause came: its last tokens
                                    sampling = resumed_sampling(sampling, n)        # are there already
                                    continue
                                hold_ok = hold.kept
                            waiting_now = sum(1 for e in order.line if not e["cancel"].is_set())
                            print(f"[strata] taking turns: paused at {n} tokens after {time.perf_counter() - began:.1f} s of "
                                  f"writing, {waiting_now} waiting" + (f"; the last pause cost {cost:.1f} s" if cost else ""),
                                  flush=True)
                            try:
                                if (yield from others_turn()):
                                    sampling = resumed_sampling(sampling, n)
                                    continue
                            except (EngineDied, EngineStuck, GpuBusy):
                                finish = "error"
                                raise
                        if nonfinite and not cancel.is_set():
                            # #879: the engine emitted none of the poisoned window's tokens and reads its next prompt
                            # from token 0.  Nothing sent yet: the same request once more, unseen by the client
                            if n == 0 and not nf_retried:
                                nf_retried = True
                                # the retry reads from token 0: its DONE, not this one's, says what was reused
                                del segments[segments_before:]
                                print("[strata] the engine's logits became non-finite before the first token (#879); it "
                                      "dropped its cached state: sending the request again once", flush=True)
                                continue
                            if n == 0:
                                finish = "error"
                                print("[strata] the engine's logits became non-finite again on the retry (#879): the "
                                      "request ends with an error", flush=True)
                                raise EngineNonFinite("the model's output became non-finite (NaN) twice in a row "
                                                      "(#879); the engine has dropped its cached state - send the "
                                                      "request again")
                            print(f"[strata] the engine's logits became non-finite after {n} tokens (#879): the reply "
                                  "ends here as \"length\"; the engine dropped its cached state, so the next request "
                                  "reads its prompt from the start", flush=True)
                            finish = "length"
                            break
                        if recover_prompt is not None and not cancel.is_set() and n < max_new:
                            recovery_count += 1
                            # Only the two settings that keep the same words coming are raised (temperature to at
                            # least 1.0, presence penalty to at least 1.5): a client's top_p and top_k are never
                            # touched, and its own request dict is copied, not changed.
                            want = (max(1.0, float((sampling or {}).get("temperature") or 0)),
                                    max(1.5, float((sampling or {}).get("presence_penalty") or 0)))
                            if want != tuple(float((sampling or {}).get(k) or 0)
                                             for k in ("temperature", "presence_penalty")):
                                sampling = {**(sampling or {}), "temperature": want[0], "presence_penalty": want[1]}
                            prompt, asked = recover_prompt, len(recover_prompt) - len(raw_ids)
                            with self.status_lock:
                                st["reasoning_recoveries"] = recovery_count
                            if trace is not None:
                                trace["reasoning_recoveries"] = recovery_count
                                trace["reasoning_repeat_coverage"] = round(repeat_coverage, 3)
                            print(f"[strata] repeated reasoning detected at {n} tokens "
                                  f"(coverage={repeat_coverage:.3f}); resuming the same output with the low-effort "
                                  "instruction (reasoning_loop_recovery)", flush=True)
                            continue
                        if (self.reasoning_close_retry and thinking and finish == "stop" and not close_retried
                                and not answered and not wrap and not opens and parser.state == "reasoning"
                                and parser.buf != THINK_END         # #537: not after a held </think>, the end
                                and not parser.call_waits()         # its call is the answer (OutputParser.pending)
                                and (stops is None or stops.hit is None) and not cancel.is_set()):
                            # #1053: the model wrote its reasoning and stopped before </think>: the client would get
                            # an empty answer.  Close the thinking once and let it answer.
                            close_retried = True
                            extra = self.tok.encode(REASONING_CLOSE, parse_special=True)
                            if max_new - n - len(extra) >= 1:
                                print("[strata] the reply ended inside its thinking with no answer: closing the "
                                      "thinking once and continuing (reasoning_close_retry)", flush=True)
                                for t in extra:
                                    n += 1
                                    raw_ids.append(t)
                                    thinking_n += parser.state in ("reasoning", "rcall")
                                    evs = cut(parser.feed(feed_token(t)))
                                    self._note(n, evs, st, rate)
                                    for ev in evs:
                                        yield "event", ev
                                prompt = prompt + seg + extra
                                finish = "length"
                                continue
                        if not (wrap or opens) or cancel.is_set():
                            break
                        # #123: the thinking reached reasoning_budget_tokens.  Close it the way the model would (a
                        # short wrap-up and </think>) and let it answer: the next pass's prompt is this one plus what
                        # was generated plus the wrap-up, so the engine continues from the prefix it already holds.
                        # A forced call (tool_choice) is opened the same way: after the wrap-up, or where the
                        # thinking ended, after the blank line the template puts before a call.
                        if wrap:
                            budget = st["thinking_budget"] = None
                            text = REASONING_WRAP_UP + (self.FORCE_LEAD + force if force else "")
                        else:
                            text = "\n" * (2 - (len(tail) - len(tail.rstrip("\n")))) + force
                        force = None
                        extra = self.tok.encode(text, parse_special=True)
                        if max_new - n - len(extra) < 1:
                            break                       # no room left to answer: "length", as without a budget
                        if wrap and loop_len and to_answer:     # (a budget reached at this token closes it just the same)
                            to_answer, run_len, recovery_count, repeat_coverage = False, 0, 1, 1.0
                            with self.status_lock:
                                st["reasoning_recoveries"] = 1
                            if trace is not None:
                                trace["reasoning_recoveries"], trace["reasoning_repeat_coverage"] = 1, 1.0
                            print(f"[strata] the thinking repeated one {loop_len}-token passage over and over at {n} tokens: "
                                  "closing it so that the model answers (\"reasoning_loop_recovery\": \"answer\" in "
                                  "strata-<model>.json; false turns this off)", flush=True)
                        elif wrap:
                            print(f"[strata] thinking budget reached ({thought} tokens): wrapping up the thinking",
                                  flush=True)
                        for t in extra:
                            n += 1
                            raw_ids.append(t)
                            thinking_n += parser.state in ("reasoning", "rcall")
                            evs = cut(parser.feed(feed_token(t)))
                            self._note(n, evs, st, rate)
                            for ev in evs:
                                yield "event", ev
                        if stops is not None and stops.hit is not None:
                            finish = "stop"
                            break
                        prompt = prompt + seg + extra
                    whole = True
                    if cancel.is_set():
                        finish = "cancel"
                    elif looped:
                        print(f"[strata] the thinking repeated the same passages (coverage={repeat_coverage:.3f}) at "
                              f"{n} tokens: ended as \"length\" (reasoning_loop_recovery: \"stop\" in "
                              "strata-<model>.json; remove it to turn this off)", flush=True)
                    elif list_loop and finish == "length":
                        notes["strata_answer_loop"] = {"lines": list_loop[0], "copies": list_loop[1]}
                        print(f"[strata] the answer wrote the same {list_loop[0]} line(s) {list_loop[1]} times in a row at {n} tokens: "
                              "ended as \"length\" (answer_loop_stop, in the request or strata-<model>.json)", flush=True)
                    elif repeated and loop_period:
                        print(f"[strata] the reply repeated one {loop_period}-token passage {self.loop_stop_repeats} "
                              f"times in a row at {n} tokens: ended as \"length\" (loop_stop_repeats in "
                              "strata-<model>.json; 0 turns this off)", flush=True)
                    elif repeated:
                        print(f"[strata] the reply repeated one token (id {run_tok}) "
                              f"{run_len} times in a row: ended as \"length\" (repeat_stop_tokens in "
                              "strata-<model>.json; 0 turns this off). If a new request with a short prompt does the "
                              "same, restart the server and report it (#606)", flush=True)
                except GeneratorExit:                   # the client disconnected mid-stream
                    finish = "disconnect"
                    raise
                finally:
                    # #266: settle this request's status, history and totals while still holding the fifo: once
                    # it is released the next request sets its own status, which this must not record or clear
                    with self.status_lock:
                        self._note_finished(finish, whole, n)
                        if st.get("busy"):
                            last = request_stats(segments)          # only this request's own DONEs count
                            started = st.get("started", time.time())
                            cvec = (getattr(self.engine, "info", {}) or {}).get("cvec", 0)
                            loaded = str(cvec) not in ("0", "", "None")
                            hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                            # #588: the share the GPU read over PCIe (--pcie-frac) or another GPU computed - not in
                            # the hit rate's lookups, which is the VRAM share of the rest (None: an older engine)
                            routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
                            pcie_share = round(last["offloaded"] / routed, 3) \
                                if last.get("offloaded") is not None and routed else None
                            seen = prompt_tokens_seen(len(ids), last)   # #471: < len(ids) when cancelled mid-read
                            self.history.append({
                                "projection": (sampling or {}).get("experimental_speed_projection") is not False
                                if loaded else None,
                                "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                                "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
                                # the request's whole prompt, and the tokens read of it (None: an older engine)
                                "prompt_total": len(ids), "prompt_read": last.get("prompt_read"),
                                "reasoning_recoveries": recovery_count,
                                "reasoning_repeat_coverage": round(repeat_coverage, 3),
                                "engine_generated": last.get("generated"),
                                "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                                "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                                if n and last.get("generated") and last.get("decode_ms") else None,
                                "hit_rate": hit_rate, "pcie_share": pcie_share, "ram_blobs": last.get("ram_blobs"),
                                "file_blobs": last.get("file_blobs"), "file_mb": last.get("file_mb"),
                                # #457: the speculative drafts from the DONE line (None: the engine did not say)
                                "drafts_offered": last.get("drafts_offered"),
                                "drafts_accepted": last.get("drafts_accepted"),
                                **({"paused_s": round(st["paused_s"], 1)} if st.get("paused_s") else {})})
                            t = self.totals
                            t["requests"] += 1
                            t["prompt_tokens"] += seen
                            t["reused"] += last.get("reused") or 0
                            t["output_tokens"] += n
                            t["prompt_ms"] += last.get("prompt_ms") or 0.0
                            t["decode_ms"] += last.get("decode_ms") or 0.0
                            t["drafts_offered"] += last.get("drafts_offered") or 0
                            t["drafts_accepted"] += last.get("drafts_accepted") or 0
                            ft0 = st.get("first_token")             # this request's own (#465: one per request)
                            self.latencies.observe(ft0 - started if ft0 else None, n,
                                                   (last.get("decode_ms") or 0.0) / 1000, time.time() - started)
                            fresh = getattr(self.engine, "last", None)
                            if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                                timings = request_timings(seen, n, last)
                                self.last_timings = dict(timings, at=int(time.time())) if timings else None
                            self.last_request_at = time.time()
                            now = time.time()
                            el = now - st.get("started", now)
                            ft = st.get("first_token")
                            rate = n / max(1e-6, now - ft - st.get("paused_s", 0.0)) if ft else 0.0
                            hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                            if hit_msg and pcie_share:
                                hit_msg += f" (+{pcie_share*100:.1f}% of the routed experts over PCIe)"
                            print(f"[strata] done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                                  f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
                            if finish == "length" and parser.state in ("reasoning", "rcall"):   # #530
                                print("[strata] the reply reached max tokens while still thinking, so it has no "
                                      "answer: a thinking budget (reasoning_budget_tokens, in the request or in "
                                      "strata-<model>.json for every request) leaves room to answer", flush=True)
                            if os.environ.get("STRATA_DEBUG") and raw_ids:
                                print(f"[strata] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                        st["busy"] = False
                        st.pop("tail", None)                     # #212: the answer's end is not kept once it is done
                        st.pop("tool", None)
                        if par:
                            self.live_reqs.pop(id(st), None)
                            if self.live_reqs:              # the newest request still running
                                self.status.update(list(self.live_reqs.values())[-1][0])
                            else:
                                self.status.update(busy=False)
                                self.status.pop("tail", None)
                                self.status.pop("tool", None)
        finally:
            if parked:                                  # nobody comes back for the held answer
                self.engine.drop(hold)
            if emb:
                Path(emb).unlink(missing_ok=True)
        for ev in cut(parser.finish(finish)):
            if not one_done:                            # C4: a second call held in the parser is not sent
                yield "event", ev
                one_done = single and ev.kind == "tool_call"
        if parser.rescued or parser.refused:
            self.totals["tool_calls_from_reasoning"] = self.totals.get("tool_calls_from_reasoning", 0) + parser.rescued
            print(f"[strata] tool calls inside the thinking: {parser.rescued} read as calls, {parser.refused} kept as "
                  f"reasoning (quoted, or the turn did not end on a stop)", flush=True)
        rejected = []
        if getattr(parser, "unread", 0):
            named = getattr(parser, "unread_names", None)
            print(f"[strata] tool_choice none: the model wrote {parser.unread} tool call(s) anyway; they went back as "
                  "text" if no_calls else
                  f"[strata] {parser.unread} tool call(s) in the answer named a tool the request did not declare and "
                  "went back as text" + (f"; the names the model wrote: {', '.join(named)}" if named else "")
                  + "; the response carries them as strata_rejected_tool_calls "
                  "(\"undeclared_tool_calls\": \"text\" is set; \"call\", the default, returns them as calls)", flush=True)
            with self.status_lock:
                self.totals["tool_calls_unread"] = self.totals.get("tool_calls_unread", 0) + parser.unread
            # #3796: the same names for the client (a machine-readable marker next to the text, which stays as the model wrote it)
            rejected = [{"name": nm, "reason": "tool_choice none" if no_calls else "undeclared"} for nm in named or []]
        if stops is not None and stops.hit is None and stops.held and not one_done:
            yield "event", Event("content", stops.flush())     # the held tail was not a stop string after all
        if stops is not None and stops.hit is not None and finish == "length":
            finish = "stop"         # the stop string's end was held in the parser when the last token allowed arrived
        done = {"finish": finish, "completion_tokens": n, "reused": (timings or {}).get("cache_n", 0),
                "timings": timings, "reasoning_tokens": thinking_n,
                "reasoning_recoveries": recovery_count}
        if stops is not None and stops.hit is not None:
            done["stop_sequence"] = stops.hit
        if rejected:
            done["rejected_tool_calls"] = rejected
        unheld = grammar_api.not_held(sampling, segments)
        if unheld:
            done["format"] = unheld
        if notes:
            done["notes"] = notes
        yield "done", done


def seconds_setting(cfg: dict, key: str, default: float) -> float:
    """A number of seconds, 0 or more, from the config; anything else stops the start with a line that names it."""
    v = cfg.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v < float("inf"):
        raise SystemExit(f"[strata] config \"{key}\" must be a number of seconds, 0 or more, not {v!r}")
    return float(v)


def queue_limit_setting(cfg: dict) -> int:
    v = cfg.get("queue_limit")
    if v is None:
        return 0
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise SystemExit(f"[strata] config \"queue_limit\" must be a whole number >= 0 (0 = no limit), not {v!r}")
    return v


def undeclared_tool_calls_setting(cfg: dict) -> str:
    """0.95 (Strata #4622): the config's "undeclared_tool_calls": "call" (the default, when neither the config nor
    STRATA_UNDECLARED_TOOL_CALLS names it - upstream 31c02061's deliberate behaviour: an agent still gets a call of a
    tool the request did not declare, and can answer the model with the tool names it has) returns it as a tool call;
    "text" (opt-in, Strata's own default) keeps it as the text the model wrote, with strata_rejected_tool_calls beside
    it.  Anything else stops the start."""
    mode = cfg.get("undeclared_tool_calls")
    if mode is None:                                  # the environment names it too (STRATA_UNDECLARED_TOOL_CALLS); the config wins
        mode = os.environ.get("STRATA_UNDECLARED_TOOL_CALLS") or "call"
    if mode not in ("text", "call"):
        raise SystemExit(f"[strata] config \"undeclared_tool_calls\" must be \"text\" or \"call\", not {mode!r}")
    return mode


def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    """#471: the prompt tokens a request got through - all of them, unless the engine's DONE line says a cancel stopped
    its prompt read part-way (then the reused ones plus those read).  /metrics' history and totals count these, so a
    cancelled read is neither recorded as the whole prompt nor given a rate from tokens it never read.  An engine
    before 0.1.36 does not say (no `prompt_read`): the whole prompt, as before."""
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, int(last.get("reused") or 0) + int(read))


def carry_leg(carry: dict, leg: dict) -> None:
    """#1869: a request that decoded in a batch slot and went back to the solo path ends with the solo path's DONE, which
    replaces the engine's figures: keep the slot leg's decode time, tokens and prompt figures to add to it."""
    carry["decode_ms"] = carry.get("decode_ms", 0.0) + float(leg.get("decode_ms") or 0.0)
    carry["generated"] = carry.get("generated", 0) + int(leg.get("generated") or 0)
    carry.setdefault("prompt_ms", float(leg.get("prompt_ms") or 0.0))
    if leg.get("prompt_read") is not None:
        carry.setdefault("prompt_read", int(leg["prompt_read"]))


def add_carry(carry: dict, last: dict) -> dict:
    """The request's totals: the earlier legs' decode time and tokens plus the final one's; the prompt figures of the leg
    that read the prompt (the solo continuation reads next to nothing)."""
    out = {**last, "decode_ms": float(last.get("decode_ms") or 0.0) + carry.get("decode_ms", 0.0),
           "generated": int(last.get("generated") or 0) + carry.get("generated", 0),
           "prompt_ms": max(float(last.get("prompt_ms") or 0.0), carry.get("prompt_ms", 0.0))}
    if "prompt_read" in carry:
        out["prompt_read"] = carry["prompt_read"]
    return out


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    if last.get("prompt_read") is not None and last.get("finish") != "cancel":
        # #1870: the engine says how many prompt tokens it read: the slot's own session may have held the rest
        # (not the conversation cache), so the rate is not made of tokens it never read
        cache_n = max(cache_n, max(0, prompt_tokens - int(last["prompt_read"])))
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def request_stats(segments: list[dict]) -> dict:
    """Keep input/cache accounting at the original API boundary and total native work across continuations."""
    if not segments:
        return {}
    result = dict(segments[-1])
    for key in ("reused", "prompt_read"):
        if key in segments[0]:
            result[key] = segments[0][key]
        else:
            result.pop(key, None)
    for key in ("prompt_ms", "decode_ms", "generated", "drafts_offered", "drafts_accepted",
                "hits", "lookups", "offloaded", "ram_blobs", "file_blobs", "file_mb"):
        if any(segment.get(key) is not None for segment in segments):
            result[key] = sum(segment.get(key) or 0 for segment in segments)
    return result


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set STRATA_DEBUG=1 to enable."""
    if not os.environ.get("STRATA_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[strata] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names, force=None, only=False):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's).

    `hub`: the MCP hub, or anything with its settings / routes() / call() (0.94: serve/server_tools.Runner, the
    request's server tools).  `force`: the first round's forced call (Service.run's).

    `only`: the request brought no tools of its own (the chat page), so nobody could answer a call to a tool that was
    not offered: the model reads that there is none, instead of the answer ending on a call the page does not show."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel, force=force):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and (only or ev.call.name in mcp_names):
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        if run_them and rounds >= max_rounds:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
            run_them = False
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        force = None
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds,
                          **({} if c.name in mcp_names else {"unknown": True})}      # (`only`: nothing runs)
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    if c.name not in mcp_names:              # (`only`)
                        text = (f"error: there is no tool named {c.name!r}. Tools: {', '.join(sorted(mcp_names))}. "
                                "Use one of them, or answer without a tool.") if mcp_names else \
                            "error: no tools are available for this answer. Answer without one."
                        box["r"] = {"ok": False, "text": text, "chars": len(text), "truncated": False, "ms": 0}
                        return
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[strata] tool {c.name if c.name in mcp_names else "(unknown)"}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")},
                          **{k: r[k] for k in ("block", "result_type", "usage_key") if k in r}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()} if reasoning else {}),
                         "tool_calls": [{"function": {"name": c.name, "arguments": c.arguments}} for c in calls]})
        messages += [{"role": "tool", "content": r} for r in results]
        try:
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, cancel=cancel)
        except ClientGone:                                      # #1999: the client left while a picture was prepared
            done = {**done, "finish": "cancel"}
            break
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI
# The engine's last PP line stops short of the prompt: up to `--short-read` tokens (generate.cpp's `short_read`, 64 by
# default) are read through the verify windows instead of the batched path, so the batched path never reports the whole
# prompt.  A PP that close to the end says the prompt is read.  It matters because a prompt shorter than one `--prefill`
# chunk sends exactly one PP, that one: a client would see a bar that appears already full.  Such a line is dropped, and
# the answer's first token ends the progress for the client anyway.
PP_DONE_TAIL = 64


def prompt_progress(svc: Service):
    """The last PP line as llama.cpp's `prompt_progress`, so a client written for llama.cpp reads both servers: the
    same four fields, `time_ms` elapsed since prompt reading started, and `processed` counting from token 0 so that a
    client takes the reused prefix out with `cache` (llama.cpp's rule: the timed progress is
    `(processed-cache)/(total-cache)`).  None when there is nothing to say: no PP yet, or the line that says the prompt
    is read.  An engine too old to print RESUME gives `cache` 0, which only makes a reused prefix count as work."""
    engine = svc.engine
    if getattr(engine, "batch", 0):      # --batch: the engine's progress is one global line, not this request's
        return None
    progress = getattr(engine, "progress", None)
    if not progress:
        return None
    read, total = progress
    if total <= 0 or total - read <= PP_DONE_TAIL:
        return None
    return {"total": int(total), "cache": int(getattr(engine, "reused", 0) or 0), "processed": int(read),
            "time_ms": int(getattr(engine, "progress_ms", 0) or 0)}


def openai_tool_delta(index: int, call=None, arguments: str | None = None) -> dict:
    """One entry of a chunk's delta.tool_calls, in the shape strict clients parse (OpenCode reportedly fails on
    `"name": null`): a call's first entry (`call` given) carries its id, type and function name, the later ones only
    `arguments`.  No key is ever null: a name that is not known (None, empty) is left out."""
    out: dict = {"index": index}
    fn: dict = {}
    if call is not None:
        if call.id:
            out["id"] = call.id
        out["type"] = "function"
        if isinstance(call.name, str) and call.name:
            fn["name"] = call.name
    if arguments is not None:
        fn["arguments"] = arguments
    out["function"] = fn
    return out


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None, force=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which only the web app reads.  `force`: see Service.run."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    model = svc.model_for(req)
    # llama.cpp's flag, and its default: a client that wants prompt progress asks for it, and nothing changes for one
    # that does not.  Strata already sends a keep-alive comment on every PP line, so this only fills that line in.
    want_progress = bool(req.get("return_progress"))

    def chunk(delta, finish=None):
        if "tool_calls" in delta and not delta["tool_calls"]:   # never an empty tool_calls array (OpenCode)
            delta = {k: v for k, v in delta.items() if k != "tool_calls"}
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    finished = set()                               # ... and the ones whose final tool_call came (#211)
    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                                       declared_only=True):
        if kind == "ping":
            # a PP line: the prompt is being read and there is nothing to say yet.  It used to be only the SSE comment;
            # now it carries the progress when the client asked, and stays the comment when there is nothing to report.
            # ("paused": an answer that waits for its next turn; the progress is another request's)
            pp = prompt_progress(svc) if want_progress and x != "paused" else None
            yield None if pp is None else {**chunk({}), "prompt_progress": pp}
        elif kind == "mcp":
            c = chunk({})                              # without the Messages API's result block (a web search's)
            c["strata_mcp"] = {k: v for k, v in x.items() if k not in ("block", "result_type", "usage_key")}
            yield c
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield chunk({"reasoning_content": ev.text})
            elif ev.kind == "content" and ev.text:
                yield chunk({"content": ev.text})
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [openai_tool_delta(streamed[ev.call.id], ev.call, "")]})
            elif ev.kind == "tool_args":
                if ev.text:                                 # later pieces: only arguments, never an empty one
                    yield chunk({"tool_calls": [openai_tool_delta(streamed[ev.call.id], None, ev.text)]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
            elif ev.kind == "tool_call":
                yield chunk({"tool_calls": [openai_tool_delta(calls, ev.call,
                                                              json.dumps(ev.call.arguments, ensure_ascii=False))]})
                calls += 1
        else:
            # a streamed call without its final tool_call is one the output ended inside: not "tool_calls" (#211)
            whole = calls and streamed.keys() <= finished
            finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            if x.get("rejected_tool_calls"):
                last["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796: only when a call was refused as undeclared
            if x.get("format"):
                last["strata_format"] = x["format"]     # 1.0: the schema was not enforced to the end
            last.update(x.get("notes") or {})           # REPLY_NOTES
            yield last


def token_limit(value, name: str):
    """0.95 (Niko1221/Strata 0bf27a4be): a reply's token limit (max_tokens, max_completion_tokens) is a whole number.
    None stays None; an int, a whole float (4096.0) or a string of digits with an optional sign ("1024", as int() took
    it) is converted, a non-positive one meaning the default as before.  A boolean, a fraction (2.5, "2.5"), another
    string or type, infinity or NaN is a ValueError (a 400): int() turned true into 1 and 2.5 into 2, and inf crashed."""
    if value is None or value == "":                # (an empty string read as absent before too)
        return None
    if isinstance(value, str) and re.fullmatch(r"\s*[+-]?[0-9]+\s*", value):
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{name} must be a whole number: 1 or more, or -1 or 0 for no cap")
    return int(value)


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last, mcp = [], [], {}, None, []
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        if c.get("strata_mcp"):
            mcp.append(c["strata_mcp"])
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    if last["choices"][0]["finish_reason"] != "tool_calls":
        calls = [c for c in calls if _is_json(c["function"]["arguments"])]   # a call the output ended inside (#211)
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    if mcp:
        msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if last.get("timings"):
        out["timings"] = last["timings"]
    if last.get("strata_rejected_tool_calls"):
        out["strata_rejected_tool_calls"] = last["strata_rejected_tool_calls"]
    if last.get("strata_format"):
        out["strata_format"] = last["strata_format"]
    out.update({k: last[k] for k in REPLY_NOTES if last.get(k)})
    return out


RETRY_MESSAGE = ("Your last answer did not pass the check of its format: {error}\nAnswer the request again with the corrected "
                 "JSON only.")


def format_retried(run, again, validator, cancel, prompt_tokens):
    """The config's "structured_output_retry": Service.run's items with one more attempt when the finished answer is not
    the JSON that was asked for.  The answer's text is held until it passed; `again(text, error, used)` gives the second
    attempt's (prompt tokens, items), or None when there is no room for one.  Its answer goes out as it is (the caller
    checks it), and the counts at the end are both attempts'."""
    held, text, calls, last, items = [], [], False, time.monotonic(), run
    try:
        for kind, x in run:
            if kind == "event" and x.kind == "content" and not calls:
                held.append((kind, x))
                text.append(x.text or "")
                if time.monotonic() - last >= 1:
                    last = time.monotonic()
                    yield "ping", "paused"
                continue
            if kind == "event" and x.kind in ("tool_start", "tool_call") and not calls:
                calls = True                        # a turn that calls a tool is not the final answer
                yield from held
                held = []
            if kind != "done":
                yield kind, x
                continue
            second = None
            if not calls and x["finish"] == "stop" and not cancel.is_set():
                try:
                    validated_json("".join(text), validator, "stop")
                except StructuredOutputError as e:
                    second = again("".join(text), str(e)[:1000], x["completion_tokens"])
                    if second is not None:
                        print(f"[strata] structured output: the reply does not fit the schema; asking once more (structured_output_retry)",
                              flush=True)
            if second is None:
                yield from held
                yield kind, x
                return
            more, items = second
            for kind2, y in items:
                if kind2 == "done":
                    y = {**y, "prompt_tokens": prompt_tokens + more,
                         **{k: (x.get(k) or 0) + (y.get(k) or 0) for k in ("completion_tokens", "reasoning_tokens", "reused")}}
                yield kind2, y
    finally:
        run.close()
        items.close()


def structured_chunks(chunks, validator):
    """Buffer structured streams so a client never receives unvalidated content."""
    buffered = []
    heartbeat = time.monotonic()
    try:
        for chunk in chunks:
            progress = chunk is not None and "prompt_progress" in chunk
            if chunk is not None and not progress:
                buffered.append(chunk)      # a progress chunk carries no content: there is nothing in it to validate
            if chunk is None or progress or time.monotonic() - heartbeat >= 1:
                heartbeat = time.monotonic()
                yield chunk if progress else None
        result = openai_collect(buffered)
        choice = result["choices"][0]
        if choice["message"].get("tool_calls"):
            # C4 (#782's rule, as /v1/responses): a turn that calls a tool is not the final answer - sent as it is
            yield from buffered
            return
        try:
            content = validated_json(choice["message"]["content"], validator, choice["finish_reason"])
        except StructuredOutputError as e:
            raise grammar_api.noted(e, result.get("strata_format")) from None
        yield buffered[0]
        delta = {"content": content}
        if choice["message"].get("reasoning_content"):
            delta["reasoning_content"] = choice["message"]["reasoning_content"]
        yield {**buffered[0], "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        yield buffered[-1]
    finally:
        chunks.close()


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, run=None,
                     server=None):
    """`run`: the events to read instead of Service.run's (C4: checked for strict tools; 0.94: run_with_mcp driving
    the request's server tools, whose ("mcp", {...}) items become server_tool_use and *_tool_result blocks);
    `server`: the request's server_tools.Context."""
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.model_for(req), "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed, finished = set(), set()              # calls sent piece by piece; those whose final tool_call came (#211)
    srv_ids, srv_names, srv_shown, srv_uses = {}, {}, set(), {}   # 0.94: the server tools' calls
    events = run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                                 declared_only=True)

    def server_use(cid, name, arguments):
        nonlocal index, open_kind
        if open_kind is not None:
            yield close()
        open_kind = None
        index += 1
        srv_shown.add(cid)
        yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": {
            "type": "server_tool_use", "id": srv_ids.setdefault(cid, server_tools_api.server_tool_id()),
            "name": name, "input": {}}}
        yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
            "type": "input_json_delta", "partial_json": json.dumps(arguments or {}, ensure_ascii=False)}}
        yield close()
    for kind, x in events:
        if kind == "ping":
            yield None
            continue
        if kind == "mcp":
            e = x.get("event")
            if e in ("start", "call"):
                srv_names[x["id"]] = x["name"]
            if e == "call":
                yield from server_use(x["id"], x["name"], x.get("arguments"))
            elif e == "result":
                name = srv_names.get(x["id"])
                entry = (server.server.get(name) if server is not None else None) or (None, None)
                rtype = x.get("result_type") or (entry[0].result_type if entry[0] else None)
                if rtype is None:
                    continue
                if x["id"] not in srv_shown:            # announced but never run (a client call in the same answer)
                    yield from server_use(x["id"], name, {})
                block = x.get("block") or {"type": rtype + "_error", "error_code": "unavailable"}
                key = x.get("usage_key") or (entry[0].usage_key if entry[0] else None)
                if key and x.get("ok"):                 # the calls that ran (an error is not a use)
                    srv_uses[key] = srv_uses.get(key, 0) + 1
                index += 1
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": {
                    "type": rtype, "tool_use_id": srv_ids[x["id"]], "content": block}}
                yield close()
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                finished.add(ev.call.id)
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if open_kind is not None:
                yield close()
            stop = "stop_sequence" if x.get("stop_sequence") is not None else \
                "tool_use" if used_tool and streamed <= finished and x["finish"] == "stop" else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts, Anthropic's way: input_tokens leaves out what the conversation cache already held,
            # which is cache_read_input_tokens (message_start could only say the whole prompt).  At least the last
            # prompt token is always read, and Claude Code takes an input_tokens of 0 as "not given" and keeps
            # message_start's whole prompt beside cache_read_input_tokens: the prompt counted twice (#1013)
            total_in = int(x.get("prompt_tokens") or len(ids))       # run_with_mcp: the last round's prompt
            reused = max(0, min(x.get("reused") or 0, total_in - 1))
            usage = {"input_tokens": total_in - reused, "cache_read_input_tokens": reused,
                     "output_tokens": x["completion_tokens"]}
            if srv_uses:
                usage["server_tool_use"] = dict(srv_uses)
            delta = {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")}
            title = request_title(req)                     # DeepSeek's title extension (none unless asked)
            if title:
                delta["title"] = title
            delta_event = {"type": "message_delta", "delta": delta, "usage": usage}
            if x.get("rejected_tool_calls"):
                delta_event["strata_rejected_tool_calls"] = x["rejected_tool_calls"]     # #3796
            if x.get("format"):
                delta_event["strata_format"] = x["format"]
            delta_event.update(x.get("notes") or {})       # REPLY_NOTES
            yield "message_delta", delta_event
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            try:
                b["input"] = json.loads(b.pop("_json") or "{}")
            except ValueError:                     # a call the output ended inside (#211): it has no input to give
                blocks.pop()
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
            if e.get("strata_rejected_tool_calls"):
                msg["strata_rejected_tool_calls"] = e["strata_rejected_tool_calls"]
            if e.get("strata_format"):
                msg["strata_format"] = e["strata_format"]
            msg.update({k: e[k] for k in REPLY_NOTES if e.get(k)})
    msg["content"] = blocks
    return msg


# DeepSeek's own API paths (deepseek-ai/chat-demo, 11-15): its Anthropic-compatible API lives under /anthropic/v1/ and
# its speech under /v1/tools/asr and /v1/tools/tts.  The request path is rewritten once, in parse_request, so the API
# key, CORS, the Anthropic error format and every route see our own /v1/ path.  /v1/tools/tts keeps its path: its body
# is translated (Handler._tools_tts).
def deepseek_api_path(path: str) -> str:
    if path.startswith("/anthropic/v1/"):
        return path[len("/anthropic"):]
    if path.split("?")[0].rstrip("/") == "/v1/tools/asr":
        return "/v1/audio/transcriptions" + ("?" + path.split("?", 1)[1] if "?" in path else "")
    return path


def request_title(req: dict):
    """DeepSeek's `title: {"enabled": true}` extension: a short conversation title in the last message_delta.  Ours is
    the first line of the first user message (as Codex's thread titles, responses._title_text), so no second
    generation runs.  None when the request does not ask for one."""
    t = req.get("title")
    if not (isinstance(t, dict) and t.get("enabled") is True):
        return None
    users = [m for m in req.get("messages") or [] if isinstance(m, dict) and m.get("role") == "user"]
    return responses_api._title_text({"input": users[:1]}) if users else None


_MD_FENCE = re.compile(r"```.*?(?:```|$)", re.S)
# the rules _md_links / _md_cites follow, in linear time (as regexes they rescan to the end at every "[" / "【" that has
# no "]" / "】" after it: quadratic on a request of many of them)
_MD_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_CITE = re.compile(r"\[\^?\d+\]|【[^】]*】")


def _md_links(text: str) -> str:
    """_MD_LINK.sub(r"\1", text): [label](target) and ![label](target) -> label, scanning once.  A label runs to the first
    "]" after its "[", which must be followed by "(", and the target to the first ")" after that."""
    out, last, i, n = [], 0, 0, len(text)
    rb = rp = 0   # the next "]" / ")" at or after where the scan needs one (-1: none left)
    while i < n:
        j = i + 1 if text[i] == "!" and i + 1 < n and text[i + 1] == "[" else i if text[i] == "[" else -1
        if j >= 0:
            if rb != -1 and rb <= j:
                rb = text.find("]", j + 1)
            if rb == -1:
                break   # no "]" after this "[": no link can start here or later
            if rb + 1 < n and text[rb + 1] == "(":
                if rp != -1 and rp <= rb + 1:
                    rp = text.find(")", rb + 2)
                if rp == -1:
                    break   # no ")" left: no later link can close either
                out.append(text[last:i])
                out.append(text[j + 1:rb])
                i = last = rp + 1
                continue
        i += 1
    out.append(text[last:])
    return "".join(out)


def _md_cites(text: str) -> str:
    """_MD_CITE.sub("", text): citation marks [12] / [^3] and 【...】 out, scanning once."""
    out, last, i, n = [], 0, 0, len(text)
    rc = 0   # the next "】" at or after the scan's need (-1: none left)
    while i < n:
        c = text[i]
        if c == "[":
            k = i + 2 if i + 1 < n and text[i + 1] == "^" else i + 1
            d = k
            while d < n and text[d].isdecimal():
                d += 1
            if d > k and d < n and text[d] == "]":
                out.append(text[last:i])
                i = last = d + 1
                continue
        elif c == "【" and rc != -1:
            if rc <= i:
                rc = text.find("】", i + 1)
            if rc != -1:
                out.append(text[last:i])
                i = last = rc + 1
                continue
        i += 1
    out.append(text[last:])
    return "".join(out)


def tts_plain_text(text: str) -> str:
    """DeepSeek's TTS `filter_markdown`: drop code blocks, tables and citation marks, keep link text, strip the marks
    that would be read out (# * _ ` >)."""
    text = _md_links(_MD_FENCE.sub(" ", text))
    text = _md_cites(text)
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("|")]
    text = "\n".join(re.sub(r"^\s*(?:#{1,6}\s+|>\s?|[-*+]\s+)", "", ln) for ln in lines)
    text = re.sub(r"[*_`~]+", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


# Anthropic's error types by HTTP status (its API answers {"type": "error", "error": {"type", "message"}})
ANTHROPIC_PATHS = ("/v1/messages", "/v1/messages/count_tokens")
ANTHROPIC_ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                         404: "not_found_error", 413: "request_too_large", 415: "invalid_request_error",
                         429: "rate_limit_error", 503: "overloaded_error", 529: "overloaded_error"}
ANTHROPIC_ERRORS = set(ANTHROPIC_ERROR_TYPES.values()) | {"api_error"}


def anthropic_error(code: int, obj):
    """An error body in Anthropic's envelope: {"type": "error", "error": {"type": <one of Anthropic's types>, "message",
    ...}}; the server's own type (model_busy, structured_output_failed, ...) and code stay beside it."""
    if not isinstance(obj, dict) or obj.get("type") == "error" or not isinstance(obj.get("error"), dict):
        return obj
    err = dict(obj["error"])
    kind = err.get("type")
    if kind not in ANTHROPIC_ERRORS:
        if kind is not None:
            err.setdefault("code", kind)
        err["type"] = ANTHROPIC_ERROR_TYPES.get(code, "api_error")
    err.setdefault("message", "")
    return {**{k: v for k, v in obj.items() if k != "error"}, "type": "error", "error": err}


# ------------------------------------------------------------------------------------------------ model metadata
STARTED_AT = int(time.time())       # /v1/models' "created": when this server started


def model_fields(svc) -> dict:
    """The fields agents read from a /v1/models entry beside OpenAI's id/object: Anthropic's (type, display_name,
    created_at), the context under the names the OpenAI ecosystem uses (context_length: OpenRouter / LM Studio,
    max_model_len: vLLM, context_window / max_input_tokens / max_output_tokens: LiteLLM and agents) and what the
    model can do.  max_output_tokens is the context: a request's answer may use whatever its prompt leaves."""
    ctx, started = svc.reported_ctx(), int(getattr(svc, "started_at", None) or STARTED_AT)
    return {"created": started, "owned_by": "strata", "type": "model",
            "display_name": getattr(svc, "display_name", None) or svc.model,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
            "context_length": ctx, "max_context_length": ctx, "max_model_len": ctx, "context_window": ctx,
            "max_input_tokens": ctx, "max_output_tokens": ctx,
            "capabilities": {"chat": True, "streaming": True, "tools": True, "tool_choice": True,
                             "parallel_tool_calls": True, "reasoning": True, "structured_output": True,
                             "vision": svc.vision is not None, "embeddings": False}}


def model_entries(svc) -> tuple[list, bool]:
    """/v1/models' entries (the chat model and its aliases while it is loaded - or listed as unloaded when it loads on
    use -, the image model, the sidecars) and whether the chat model counts as loaded.  GET /v1/models/{id} reads one."""
    loaded = svc.loaded()
    model = {"id": svc.model, "object": "model", "status": {"value": "loaded"},
             "meta": {"n_ctx": svc.reported_ctx()},
             "architecture": {"input_modalities": ["text", "image"] if svc.vision is not None else ["text"],
                              "output_modalities": ["text"]},
             **model_fields(svc)}
    if not loaded and (svc.idle_unload_s or getattr(svc.engine, "unloaded", False)):
        model["status"] = {"value": "unloaded"}   # like llama-server's router: listed, loads on use
        loaded = True
    if svc.aliases:                       # #297: the aliases, and each one listed under its own id
        model["aliases"] = list(svc.aliases)
    data = [model, *({**model, "id": x, "alias_of": svc.model} for x in svc.aliases)]
    data = data if loaded else []
    if svc.images is not None:            # the image model: POST /v1/images/generations
        data.append({"id": svc.images.model, "object": "model", "status": {"value": "loaded"},
                     "architecture": {"input_modalities": ["text"], "output_modalities": ["image"]}})
    for kind in ("embeddings", "rerank"):   # 0.94: the sidecars' models (started on first use)
        side = svc.sidecars.get(kind)
        if side is not None:
            data.append({"id": side.model, "object": "model", "owned_by": "strata",
                         "status": {"value": "loaded" if side.alive() else "unloaded"},
                         "architecture": {"input_modalities": ["text"], "output_modalities":
                                          ["embedding" if kind == "embeddings" else "score"]},
                         "endpoints": ["/v1/embeddings"] if kind == "embeddings" else
                         ["/v1/rerank", "/rerank"]})
    return data, loaded


def effort_levels() -> list[str]:
    """The reasoning levels a request can name that differ from each other (frontend.effort_kwargs, which a model
    adapter replaces with its own): low / medium / high, and max where it is more than high (DeepSeek V4.1)."""
    import serve.frontend as fe
    levels, seen = [], []
    for name in ("low", "medium", "high", "max"):
        try:
            kw = fe.effort_kwargs(name)
        except ValueError:
            continue
        if kw not in seen:
            seen.append(kw)
            levels.append(name)
    return levels


CODEX_LEVEL_TEXT = {"low": "Fast responses with lighter reasoning", "medium": "Balanced reasoning",
                    "high": "Thorough reasoning (the model's default)", "max": "The most reasoning the model does"}


def codex_catalog(svc) -> dict:
    """A Codex model catalog ({"models": [ModelInfo]}, Codex's `model_catalog_json`), in the shape DeepSeek's Codex
    guide ships: the context window Codex should plan with, the reasoning levels, the freeform apply_patch tool,
    shell_command and parallel calls.  Codex needs base instructions for a catalog model: the config's
    "codex_base_instructions_file" (a text file) gives them, else the entry has none (DETAILS.md says what to do)."""
    ctx = svc.reported_ctx()
    levels = effort_levels()
    default = svc.effort_default()
    default = default if default in levels else "high" if "high" in levels else (levels[-1] if levels else None)
    base = ""
    path = getattr(svc, "codex_base_instructions_file", None)
    if path:
        try:
            base = Path(path).read_text(encoding="utf-8")
        except OSError as e:
            print(f"[strata] codex_base_instructions_file: {e}", flush=True)
    entries = []
    for slug in [svc.model, *svc.aliases]:
        entries.append({
            "slug": slug, "display_name": getattr(svc, "display_name", None) or slug,
            "description": "Served by Strata on this PC", "default_reasoning_level": default,
            "supported_reasoning_levels": [{"effort": x, "description": CODEX_LEVEL_TEXT[x]} for x in levels],
            "shell_type": "shell_command", "visibility": "list", "supported_in_api": True, "priority": 1,
            "availability_nux": None, "upgrade": None, "base_instructions": base,
            "supports_reasoning_summaries": False, "default_reasoning_summary": "none",
            "support_verbosity": False, "default_verbosity": None, "apply_patch_tool_type": "freeform",
            "web_search_tool_type": "text", "truncation_policy": {"mode": "tokens", "limit": 10000},
            "supports_parallel_tool_calls": True, "supports_image_detail_original": False,
            "context_window": ctx, "max_context_window": ctx, "effective_context_window_percent": 95,
            "experimental_supported_tools": [],
            "input_modalities": ["text", "image"] if svc.vision is not None else ["text"],
            "prefer_websockets": False, "supports_search_tool": False})
    return {"models": entries}


def models_key_entries(svc) -> list | None:
    """C2 / R-14 (opt-in, STRATA_SERVE_MODELS_KEY=1 - old name STRATA_P3_SERVER_MODELS_KEY - default off): newer Codex builds refresh their model list from
    the provider's /models and decode {"models": [ModelInfo]}; on our OpenAI list they fail ("missing field models")
    and run on fallback metadata.  Writing the key is not neutral: once it decodes, Codex takes the entry's
    base_instructions as its system prompt, its truncation policy, apply_patch type and context window - another
    prompt, so other Codex output.  Hence off by default, and written only when the config's
    codex_base_instructions_file gives non-empty instructions (an empty base_instructions gives Codex no system
    prompt at all).  The entries are /v1/codex/models.json's (codex_catalog); "data" is unchanged beside them.
    Idea: jesdga95/basalt f038ebd3e (which writes its OpenAI entries under both keys)."""
    if renamed_env("STRATA_SERVE_MODELS_KEY", "STRATA_P3_SERVER_MODELS_KEY", "0").strip() in ("", "0", "off", "false", "no"):
        return None
    entries = codex_catalog(svc)["models"]
    if not entries or not all((e.get("base_instructions") or "").strip() for e in entries):
        return None
    return entries


def structured_anthropic(events, validator):
    """C4: `output_config.format` on /v1/messages - the events held until the answer is checked, as
    structured_chunks does for chat.  The text blocks become one text block holding the validated JSON (after the
    thinking); a turn that calls a tool is sent as it is (its schema is for the final answer).  Heartbeats pass."""
    buffered = []
    heartbeat = time.monotonic()
    try:
        for item in events:
            if item is not None and item[0] == "message_start":
                yield item                  # no content in it; a stream's pings may only follow it
                continue
            if item is not None:
                buffered.append(item)
            if item is None or time.monotonic() - heartbeat >= 1:
                heartbeat = time.monotonic()
                yield None
        kinds = {e["index"]: e["content_block"]["type"] for name, e in buffered if name == "content_block_start"}
        if "tool_use" in kinds.values():
            yield from buffered
            return
        text = "".join(e["delta"]["text"] for name, e in buffered
                       if name == "content_block_delta" and e["delta"]["type"] == "text_delta")
        delta = next((e for name, e in buffered if name == "message_delta"), None)
        stop = (delta or {}).get("delta", {}).get("stop_reason")
        try:
            content = validated_json(text, validator, "stop" if stop in ("end_turn", "stop_sequence") else
                                     "length" if stop == "max_tokens" else stop)
        except StructuredOutputError as e:
            raise grammar_api.noted(e, (delta or {}).get("strata_format")) from None
        index, renumber = -1, {}
        for name, e in buffered:
            if name in ("content_block_start", "content_block_delta", "content_block_stop"):
                if kinds.get(e["index"]) == "text":
                    continue
                if e["index"] not in renumber:
                    index += 1
                    renumber[e["index"]] = index
                yield name, {**e, "index": renumber[e["index"]]}
                continue
            if name == "message_delta":
                index += 1
                yield "content_block_start", {"type": "content_block_start", "index": index,
                                              "content_block": {"type": "text", "text": ""}}
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": content}}
                yield "content_block_stop", {"type": "content_block_stop", "index": index}
            yield name, e
    finally:
        events.close()


# ------------------------------------------------------------------------------------------------ HTTP
CHUNKED_BODY_MAX = 256 << 20                # #893: the most a Transfer-Encoding: chunked body may hold (read into memory)


def body_limit() -> int:
    """The most a request body may hold, in bytes (read into memory): 256 MiB, which is a million-token conversation
    with room to spare; STRATA_MAX_BODY_MIB changes it (0 or an unreadable value: the default).  A larger one is
    answered 413 before it is read (a Content-Length of 10 TB used to be read until the client gave up)."""
    try:
        mib = int(os.environ.get("STRATA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return mib << 20 if mib > 0 else CHUNKED_BODY_MAX


class BadBody(Exception):
    """A request body that cannot be read (a malformed or oversized chunked body): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


# Half of a character beyond U+FFFF (JavaScript cuts strings between the two halves of an emoji) has no UTF-8 form: it
# could not be tokenized or sent, a 400 - and again on every later turn, since clients resend the conversation.
_HALF_IN_BODY = re.compile(rb"\\u[dD][89a-fA-F]|\xed[\xa0-\xbf]")
_HALF = re.compile("[\ud800-\udfff]")


def whole_characters(value):
    """A parsed JSON body with every lone surrogate in its strings replaced by U+FFFD; whole pairs are joined."""
    if isinstance(value, str):
        return value.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace") if _HALF.search(value) else value
    if isinstance(value, list):
        return [whole_characters(v) for v in value]
    if isinstance(value, dict):
        return {whole_characters(k): whole_characters(v) for k, v in value.items()}
    return value


def request_json(body: bytes):
    try:
        value = json.loads(body)
        return whole_characters(value) if _HALF_IN_BODY.search(body) else value
    except RecursionError:
        raise ValueError("the JSON is nested too deeply") from None


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection

        record = None                                       # #332: this request's monitor record, if kept
        watch_done = None                                   # #430 #431: stops this request's disconnect watcher
        body_read = False                                   # whether a handler took this request's body
        raw_body = None                                     # R8: the JSON body as it came (count_tokens' memo key)
        DRAIN_SECONDS = 5                                   # the longest an unread body is read and dropped

        def log_message(self, fmt, *args):
            pass

        def setup(self):
            super().setup()
            self.rfile.close()
            self.reader = limits.RequestReader(self.connection, HEADER_TIMEOUT_S, BODY_TIMEOUT_S)
            self.rfile = io.BufferedReader(self.reader)

        def handle_one_request(self):
            self.answer_started = False
            super().handle_one_request()
            self._drain_body()

        def send_response(self, code, message=None):
            self.answer_started = True                 # a malformed-request answer can only replace one not yet begun
            super().send_response(code, message)

        def _chunked(self) -> bool:
            """#893: a body sent as Transfer-Encoding: chunked (a relay or proxy that does not buffer it).  By RFC 9112
            it wins over a Content-Length."""
            te = self.headers.get("Transfer-Encoding", "") or ""
            return te.split(",")[-1].strip().lower() == "chunked"

        def _read_chunked(self, limit: int, keep: bool = True, deadline: float | None = None) -> bytes:
            """Decode a chunked body: at most `limit` bytes (BadBody 413 beyond it - the size is checked before a chunk
            is read, so a huge announced chunk is never allocated), BadBody 400 for a malformed one.  keep=False reads
            and drops it (the drain); `deadline` (monotonic) ends the read early."""
            parts, total = [], 0
            while True:
                if deadline is not None:
                    wait = deadline - time.monotonic()
                    if wait <= 0:
                        return b"".join(parts)
                    self.connection.settimeout(wait)
                line = self.rfile.readline(1025)
                if not line.endswith(b"\n"):
                    raise BadBody(400, "malformed chunked request body")
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise BadBody(400, "malformed chunk size in the request body") from None
                if size < 0:
                    raise BadBody(400, "malformed chunk size in the request body")
                if size == 0:
                    for _ in range(64):                       # the trailers, including the final blank line
                        trailer = self.rfile.readline(8193)
                        if trailer == b"\r\n":
                            return b"".join(parts)
                        if not trailer.endswith(b"\r\n"):
                            raise BadBody(400, "malformed or incomplete chunked request trailers")
                    raise BadBody(400, "too many chunked request trailers")
                total += size
                if total > limit:
                    self.close_connection = True
                    raise BadBody(413, f"the request body is larger than {limit >> 20} MiB")
                left = size
                while left > 0:
                    piece = self.rfile.read(min(left, 1 << 20))
                    if not piece:
                        raise BadBody(400, "the chunked request body ended early")
                    left -= len(piece)
                    if keep:
                        parts.append(piece)
                if self.rfile.read(2) != b"\r\n":
                    raise BadBody(400, "malformed chunked request body")

        def _body(self) -> bytes:
            self.body_read = True
            try:
                return self._read_body(body_limit())
            except TimeoutError:
                self.close_connection = True
                raise BadBody(408, "the request body did not arrive in time (STRATA_REQUEST_READ_TIMEOUT_S sets how long "
                                   "it may stop, in seconds)") from None

        def _read_body(self, limit: int) -> bytes:
            if self._chunked():
                return self._read_chunked(limit)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True               # the body is not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(STRATA_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _drain_body(self):
            """An answer sent before the body was read (a 401, a 403, /load, a method with no handler) must not close
            the connection on unread bytes: the close then sends a reset, and a client that sends its body after the
            headers (http.client, urllib, requests) gets a connection error instead of the answer.  So the body is
            read and dropped here, once, after an answer, in pieces so that its size is never held in memory.  What
            has not arrived DRAIN_SECONDS later is left unread: the limit is time, so that a conversation of many
            megabytes, at any speed the client has, still gets its answer."""
            headers = getattr(self, "headers", None)
            if self.body_read or headers is None:
                return
            if self._chunked():
                try:
                    self._read_chunked(body_limit(), keep=False, deadline=time.monotonic() + self.DRAIN_SECONDS)
                except (BadBody, OSError):
                    self.close_connection = True
                return
            try:
                left = int(headers.get("Content-Length", 0))
            except ValueError:
                return
            if left <= 0:
                return
            deadline = time.monotonic() + self.DRAIN_SECONDS
            try:
                while left > 0 and (wait := deadline - time.monotonic()) > 0:
                    self.connection.settimeout(wait)         # a client that never sends what it announced
                    piece = self.rfile.read1(min(left, 1 << 20))   # one socket read: read() would wait for it all
                    if not piece:
                        break
                    left -= len(piece)
            except OSError:
                pass

        def parse_request(self):
            """Without an API key, every request (any method) first passes the Host check: DNS rebinding protection
            (host_allowed).  With a key a rebinding page cannot authenticate, so the check is skipped: tunnels and
            proxies that pass their own name on keep working."""
            if not super().parse_request():
                return False
            self.reader.body()
            self.path = deepseek_api_path(self.path)      # DeepSeek's /anthropic/v1/... and /v1/tools/asr paths
            host = self.headers.get("Host")
            if svc.api_key or host_allowed(host, svc.host_names, "*" in svc.allowed_hosts):
                return True
            print(f"[strata] refused a request for Host {host!r} from {self.client_address[0]}: not a name this server "
                  f"answers to (add it to \"allowed_hosts\" in the config or STRATA_ALLOWED_HOSTS, or set an API key)",
                  flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"Host {host!r} is not allowed (DNS rebinding protection). Reaching Strata under this "
                             f"name on purpose? Add it to \"allowed_hosts\" in the config (strata-<model>.json) or to "
                             f"the STRATA_ALLOWED_HOSTS environment variable, or set an API key (\"api_key\"), which "
                             f"turns this check off"}})
            return False

        def _foreign_page(self, body: bool = True) -> bool:
            """Without an API key, a /v1 POST from a browser page of another site (any site can POST text/plain
            there without a CORS preflight) would burn GPU time: an Origin header must name an allowed page, and
            then the body must be JSON.  No Origin (curl, the SDKs, other servers): any content type, as before.
            0.95 (Niko1221/Strata e23bad99b): an Origin header present but empty is another site too, and GET /v1
            runs the same check (body=False: no content type to check)."""
            origin = self.headers.get("Origin")
            if svc.api_key or origin is None:
                return False
            if not origin_allowed(origin, self.headers.get("Host"), svc.host_names,
                                  [*svc.trusted_origins, *svc.cors_origins]):
                print(f"[strata] refused an API request from the web page {origin!r} (no API key; add its host to "
                      f"\"allowed_hosts\" or its origin to \"cors_origins\" in the config)", flush=True)
                self._json(403, {"error": {"type": "forbidden", "message":
                                 f"web pages of {origin} may not use this server without an API key; set \"api_key\", "
                                 f"or add the page's host to \"allowed_hosts\" (or its origin to \"cors_origins\") "
                                 f"in the config"}})
                return True
            if body and not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return True
            return False

        def end_headers(self):
            # HTTP/1.0 without keep-alive: the server closes the connection after every response.  Say so, or a
            # client that pools connections (.NET's SocketsHttpHandler) can put its next request on this socket
            # before the close reaches it, and that request fails with "response ended prematurely" without the
            # server ever reading it (a .NET agent app, 2026-10-03: 25 of ~1000 requests, 1-24 ms after the previous answer).
            self.send_header("Connection", "close")
            super().end_headers()

        def _watch_client(self, cancel: threading.Event) -> None:
            """#430 #431: cancel the request as soon as its client hangs up.  A non-streamed request writes nothing
            until it ends, and a streamed one only a keep-alive per prompt chunk (and the first write after a hang-up
            usually still succeeds), so a dropped request kept the engine busy until its answer or the whole prompt
            was done.  Every 0.5 s: the socket readable with nothing to read (EOF) means the client closed it.  A
            request is HTTP/1.0 and fully read here, so no later bytes are expected - data is not a hang-up."""
            done = self.watch_done = threading.Event()
            sock = self.connection

            def watch():
                while not done.wait(0.5) and not cancel.is_set():
                    try:
                        readable, _, _ = select.select([sock], [], [], 0)
                        gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                    except (ConnectionError, TimeoutError):
                        gone = True
                    except (OSError, ValueError):            # the socket was closed here: the request has ended
                        return
                    if gone and not done.is_set():
                        self._note(outcome="disconnected")
                        cancel.set()
                        return

            threading.Thread(target=watch, daemon=True, name="strata-client-watch").start()

        def _note(self, **values):
            """#332: what the monitor shows about this request (nothing when the monitor is off)."""
            if self.record is not None:
                with svc.status_lock:
                    self.record.update(values)

        def _cors(self):
            """#321: CORS headers for an API path (/v1/*, Ollama's) and an origin the config lists in cors_origins - nothing
            otherwise, so a browser keeps every other page away from the API, /settings, /unload and the MCP tools."""
            path = self.path.split("?")[0]
            if not svc.cors_origins or not (path.startswith("/v1/") or path.rstrip("/") in ollama_api.PATHS):
                return
            origin = (self.headers.get("Origin") or "").rstrip("/")
            if "*" in svc.cors_origins:
                allow = "*"
            elif origin and origin in svc.cors_origins:
                allow = origin
                self.send_header("Vary", "Origin")
            else:
                return
            self.send_header("Access-Control-Allow-Origin", allow)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            # the headers the preflight asks for (SDKs add their own; "*" does not cover Authorization)
            asked = self.headers.get("Access-Control-Request-Headers")
            self.send_header("Access-Control-Allow-Headers",
                             asked or "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta")
            self.send_header("Access-Control-Max-Age", "600")

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; the headers only for cors_origins
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_HEAD(self):
            """A reachability probe (Claude Code's `HEAD /api/hello` warm-up): 200 with no body for /api/hello, the
            root page, /health and /v1/models; 404 for anything else.  The API key is checked as GET checks it (a 401,
            no body); the Host check ran in parse_request."""
            path = self.path.split("?")[0].rstrip("/")
            if path not in ("", "/api/hello", "/health", "/api/health", "/v1/models", "/models",
                            "/api/tags", "/api/version"):
                code = 404
            elif path not in ("", "/health", "/api/health") and not self._key_ok():
                code = 401
            else:
                code = 200
            self.send_response(code)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _json(self, code, obj, headers=None):
            if code >= 400 and getattr(self, "path", "").split("?")[0].rstrip("/") in ANTHROPIC_PATHS:
                obj = anthropic_error(code, obj)            # Anthropic's envelope on its own endpoints
            if self.record is not None:
                with svc.status_lock:
                    self.record["http_status"] = code
                    raw = json.dumps(obj, ensure_ascii=False, indent=2)
                    self.record.update(response=raw[:262144], response_truncated=len(raw) > 262144)
                    for key in ("error", "usage", "timings"):
                        if key in obj:
                            self.record[key] = obj[key]
            if code >= 400 and getattr(self, "path", "").split("?")[0].rstrip("/") in ollama_api.PATHS:
                obj = ollama_api.error_body(obj)            # Ollama's {"error": "text"} (the monitor keeps ours)
            body = json.dumps(obj, ensure_ascii=False).encode()
            if timing.ON:
                timing.stamp("first sent")                    # (the whole answer, without streaming)
            if self.watch_done is not None:                  # upstream #107: the answer is whole; a client that closes on its
                self.watch_done.set()                        # last byte has not hung up.  A failed send still lands in OSError.
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in (headers or {}).items():
                self.send_header(k, str(v))
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _raw(self, code, body: bytes, content_type: str):
            """local (Indra's Mirror): a passthrough response - the voice sidecar's own bytes (e.g. WAV)."""
            self.send_response(code)
            self.send_header("Content-Type", content_type or "application/octet-stream")
            self._cors()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _tools_tts(self):
            """DeepSeek's POST /v1/tools/tts {text, voice_id, format: pcm, filter_markdown} -> our sidecar's OpenAI
            /v1/audio/speech {input, voice, response_format}.  pcm is raw 24 kHz 16-bit mono, as DeepSeek's.  An unknown
            voice_id (DeepSeek's stella / tide) gets the sidecar's default voice."""
            try:
                req = request_json(self._body() or b"{}")
                if not isinstance(req, dict) or not isinstance(req.get("text"), str):
                    raise ValueError("send {\"text\": ...}")
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            if svc.voice_servers.get("tts") is None:   # no speech sidecar: the 404 before any work on the text
                self._json(404, {"error": {"message": "no tts server configured (add a \"voice\" block)"}})
                return
            text = tts_plain_text(req["text"]) if req.get("filter_markdown") else req["text"]
            if not text.strip():
                self._json(400, {"error": {"type": "invalid_request_error", "message": "no text left to speak"}})
                return
            out = {"input": text, "response_format": str(req.get("format") or "pcm")}
            if req.get("voice_id"):
                out["voice"] = str(req["voice_id"])
            self._audio("/v1/audio/speech", body=json.dumps(out, ensure_ascii=False).encode("utf-8"),
                        content_type="application/json")

        def _audio(self, path, body=None, content_type=None):
            """local (Indra's Mirror): proxy an audio request to the voice sidecar, starting it lazily and
            touching it so the idle watcher leaves it alone while a clip is transcribed (or spoken).  `body` /
            `content_type`: an already-read (translated) request, as _tools_tts sends."""
            kind = "asr" if path == "/v1/audio/transcriptions" else "tts"
            server = svc.voice_servers.get(kind)
            if server is None:
                if body is None:
                    self._drain_body()
                self._json(404, {"error": {"message": f"no {kind} server configured (add a \"voice\" block)"}})
                return
            if body is None:
                body = self._body()
            try:
                server.ensure()
            except RuntimeError as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return
            server.touch()
            try:
                status, out, ctype = server.forward(path, body, content_type or self.headers.get("Content-Type", ""))
            finally:
                server.touch()
            self._raw(status, out, ctype)

        def _extract(self):
            """POST /v1/extract {"name": "report.pdf", "data": "<base64 or a data: URL>", "media_type": optional}: the
            document's prompt text (serve/documents.py), what it costs in tokens and roughly how long the model takes
            to read it the first time.  The web chat shows that before sending; nothing goes to the model here."""
            try:
                req = request_json(self._body() or b"{}")
                if not isinstance(req, dict) or not isinstance(req.get("data"), str):
                    raise ValueError("send {\"name\": ..., \"data\": base64}")
                mt, data = documents._data_url(req["data"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            name = str(req.get("name") or "document")
            doc = documents.extract(data, name, str(req.get("media_type") or mt))
            text = doc.render()
            tokens = len(svc.tok.encode(text))
            self._json(200, {"name": name, "type": documents.KIND_NAMES.get(doc.kind, doc.kind), "pages": doc.pages,
                             "chars": len(doc.text), "tokens": tokens, "error": doc.error or None,
                             "note": doc.note or None, "read_seconds": round(documents.estimate_seconds(tokens), 1),
                             "text": text})

        def _key_ok(self) -> bool:
            """No API key is set, or the request carries it (Authorization: Bearer, or x-api-key)."""
            return not svc.api_key or key_matches(self._given_key(), svc.api_key) or self._limited()

        def _limited(self) -> bool:
            """The request carries an inference-only key."""
            return bool(svc.inference_key) and (key_matches(self._given_key(), svc.inference_key)
                                                and not key_matches(self._given_key(), svc.api_key))

        def _inference_only(self, what: str) -> None:
            self._json(403, {"error": {"type": "permission_error", "message":
                             f"this API key may only ask the models: {what} needs the server's full API key"}})

        def _given_key(self) -> str:
            auth = self.headers.get("Authorization", "")
            return auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")

        def _authorized(self) -> bool:
            if self._key_ok():
                path = self.path.split("?")[0].rstrip("/")
                allowed = INFERENCE_ROUTES.get(self.command)
                if self._limited() and not (allowed and allowed.fullmatch(path)):
                    self._inference_only(f"{self.command} {path or '/'}")
                    return False
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            # /models and /models/{id} (llama-server's names for /v1/models) answer the same as /v1: the same check
            if (path.startswith("/v1/") or path == "/models" or path.startswith("/models/")
                    or path in ollama_api.PATHS) and self._foreign_page(body=False):
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".png": "image/png",              # the app icons ("Add to Home
                         ".webmanifest": "application/manifest+json"}               # Screen" on a phone)
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/metrics":
                from serve import prometheus
                if prometheus.wants_prometheus(self.headers.get("Accept", ""), urlsplit(self.path).query):
                    if self._authorized():   # a scraper: the text format, vLLM's names (serve/prometheus.py)
                        body = prometheus.render(svc.metrics(), svc.latencies.snapshot()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", prometheus.CONTENT_TYPE)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                    return
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path, viewer=self._response_owner()))
                return
            if path == "/api/requests" and svc.api_monitor:
                if self._authorized():
                    request_id = parse_qs(urlsplit(self.path).query).get("id", [None])[0]
                    records = svc.request_records(request_id, self._response_owner())
                    self._json(404 if records is None else 200,
                               {"error": {"message": "request no longer retained"}} if records is None else
                               records if request_id else {"requests": records, "retention": 100, "persistent": False,
                                                          "loaded": svc.loaded(), "auto_load": hasattr(svc.engine, "restart")})
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/config":                            # #564: the Settings view's keys of the run config
                if self._authorized():
                    self._config_get()
                return
            if path == "/setup" and SETUP is not None:       # the Setup card (a launcher's models and switches)
                if self._authorized():
                    out = SETUP.get()
                    if svc.api_key and (out.get("phone") or {}).get("key"):
                        out["phone"] = {**out["phone"], "key": self._given_key()}   # the caller's own, not the first
                    self._json(200, out)
                return
            if path.startswith("/v1/responses/"):            # 0.94: a stored or background response
                if self._authorized():
                    self._response_resource()
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    # ... and who gets a search from the chat page (its web search switch; None: not set up)
                    self._json(200, {**(svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0}),
                                     "web_search": websearch.service()})
                return
            if path == "" or (path == "/api-monitor" and svc.api_monitor):
                body = (ROOT / "serve" / "web" / ("monitor.html" if path else "index.html")).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                # 0.94 (clickjacking): another site may not frame the page and trick a click on the Setup card
                self.send_header("Content-Security-Policy", "frame-ancestors 'self'")
                self.send_header("X-Frame-Options", "SAMEORIGIN")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/health", "/api/health"):
                self._json(200, {"status": "ok", "max_context": svc.reported_ctx(), "model": svc.model,
                                 "display_name": getattr(svc, "display_name", None),
                                 "images": svc.vision is not None,
                                 "images_missing": svc.vision_missing if svc.vision is None else "", "api_key": bool(svc.api_key),
                                 "image_generation": svc.images is not None,
                                 # the chat's microphone and read-aloud buttons (serve/speech.py, started on first use)
                                 "voice": {"asr": "asr" in svc.voice_servers, "tts": "tts" in svc.voice_servers},
                                 "loaded": svc.loaded(), "service": "strata", **loadstate.health(svc)})
            elif path.startswith("/v1/images/files/"):
                # response_format url: the name (32 random hex digits) is the access, as an OpenAI image URL is
                f = svc.images.file(path[len("/v1/images/files/"):]) if svc.images is not None else None
                if f is None:
                    self._json(404, {"error": {"message": "not found (the server keeps the newest images only)"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "private, max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():                  # #212: it shows the end of the last answer
                    return
                with svc.status_lock:
                    s = status_for(svc.status, self._response_owner())
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if s.get("first_token"):
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                for k in ("started", "first_token"):
                    s.pop(k, None)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    data, loaded = model_entries(svc)
                    # Anthropic's list fields beside OpenAI's (Claude Code's gateway model discovery reads this list)
                    listing = {"object": "list", "data": data, "has_more": False,
                               "first_id": data[0]["id"] if data else None,
                               "last_id": data[-1]["id"] if data else None}
                    codex_models = models_key_entries(svc) if loaded else None
                    if codex_models:
                        listing["models"] = codex_models
                    self._json(200, listing)
            elif path.startswith(("/v1/models/", "/models/")):
                # 0.95 (Strata 0.2.17): OpenAI's GET /v1/models/{id} - the listing's entry with that id (an alias's
                # own entry included), or OpenAI's 404 for an id the server does not list
                if self._authorized():
                    from urllib.parse import unquote
                    mid = unquote(path.split("/models/", 1)[1])
                    entry = next((m for m in model_entries(svc)[0] if m.get("id") == mid), None)
                    if entry is not None:
                        self._json(200, entry)
                    else:
                        self._json(404, {"error": {"message": f"The model '{mid}' does not exist",
                                                   "type": "invalid_request_error", "param": "model",
                                                   "code": "model_not_found"}})
            elif path in ollama_api.GET_PATHS:
                if self._authorized():
                    self._ollama_get(path)
            elif path == "/v1/codex/models.json":            # a Codex model catalog (model_catalog_json)
                if self._authorized():
                    self._json(200, codex_catalog(svc))
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                        # llama.cpp's name for what the slot's context holds: the running request's prompt size,
                        # kept after it ends (the conversation cache carries it on).  A front-end's context meter
                        # divides it by n_ctx; without the key it reads 0 % against Strata forever (#562).
                        in_use = int(svc.status.get("prompt_tokens") or 0)
                        st = status_for(svc.status, self._response_owner())
                    # local: the extra slot keys (?verbose=1) - phase/progress/live text; /metrics carries the same,
                    # /slots keeps llama-server's exact shape by default so upstream's contract tests still hold
                    verbose = parse_qs(urlsplit(self.path).query).get("verbose", ["0"])[0] not in ("0", "", "false", "no")
                    if getattr(svc.engine, "batch", 0) and hasattr(svc.engine, "slots_view"):
                        # --batch: one entry per slot (the same view /metrics has), not one for the whole engine
                        n_ctx = svc.reported_ctx()
                        slots = [{"id": s["slot"], "n_ctx": n_ctx, "is_processing": s["state"] != "idle",
                                  "n_prompt_tokens": int(s.get("prompt_tokens") or s.get("held_tokens") or 0)}
                                 for s in svc.engine.slots_view()]
                    else:
                        slot = {"id": 0, "n_ctx": svc.reported_ctx(), "is_processing": busy,
                                "n_prompt_tokens": in_use}
                        if verbose:
                            slot.update({"phase": st.get("phase") if busy else None,
                                         "generated": st.get("generated") if busy else None,
                                         "elapsed_s": round(time.time() - st["started"], 1)
                                         if busy and st.get("started") else None,
                                         "reasoning": st.get("reasoning_tail") if busy else None,
                                         "content": st.get("output_tail") if busy else None})
                        slots = [slot]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            else:
                self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            limits.set_client(lambda: limits.hung_up(self.connection))    # a client that leaves ends its documents
            try:
                self._post()
            except BadBody as e:                              # #893: a malformed or oversized chunked body
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
            finally:
                if timing.ON:                                 # 0.94 (opt-in): the request's timing line
                    timing.finish()

        def _post(self):
            if not self._authorized():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            if timing.ON and path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses",
                                      *ollama_api.RUN_PATHS):
                timing.start(path)
            svc.requester.owner = self._response_owner()
            svc.requester.limited = self._limited()
            counted = False                                  # this request is in svc.in_flight
            if (path.startswith("/v1/") or path in ("/tokenize", "/detokenize", "/apply-template", "/rerank",
                                                        *ollama_api.PATHS)) and self._foreign_page():
                return
            if path in ("/v1/audio/transcriptions", "/v1/audio/speech"):   # local: the voice sidecar
                self._audio(path)
                return
            if path == "/v1/tools/tts":                   # DeepSeek's TTS request, spoken by our sidecar
                self._tools_tts()
                return
            if path == "/v1/extract":                     # a document's text, token count and first-read time
                self._extract()
                return
            if path == "/settings":
                self._settings()
                return
            if path == "/config":
                self._config_post()
                return
            if path == "/setup" and SETUP is not None:
                self._setup_post()
                return
            if path in ("/unload", "/load") and not self._control_body():
                return
            # JSON from Strata's own page only, as /settings: else a plain form POST from any site unloads the model
            if path in ("/unload", "/load") and not self._own_page("the model can be loaded or unloaded"):
                return
            # the same for the slot files: else any site could overwrite a saved conversation or replace the live one
            if path.startswith("/slots/") and not self._own_page("conversations can be saved or restored"):
                return
            if path == "/unload":                            # give the GPU back now (between requests)
                try:
                    wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                         svc.UNLOAD_WAIT_S)
                    r = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                self._json(409 if r == "busy" else 200, {"status": r})
                return
            if path == "/load":                              # load now, e.g. ahead of a request
                try:
                    svc.load(again=True)
                    self._json(200, {"status": "loaded"})
                except EngineStuck as e:
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                except EngineDied as e:
                    self._json(503, {"error": {"type": "server_error", "message": died_message(e)}})
                except GpuBusy as e:
                    ra = getattr(e, "retry_after", None)
                    self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                               headers={"Retry-After": int(ra)} if ra else None)
                return
            try:
                self.raw_body = self._body() or b"{}"
                req = request_json(self.raw_body)
                if timing.ON:
                    timing.stamp("parsed")
                if not isinstance(req, dict):
                    raise ValueError("send a JSON object")
                if svc.requester.limited:
                    if req.get("strata_mcp"):
                        return self._inference_only("using this server's MCP tools (strata_mcp)")
                    if path in ollama_api.RUN_PATHS and ollama_api.load_or_unload(req) == "unload":
                        return self._inference_only("unloading the model (keep_alive 0)")
                    if LIVE_KNOBS and isinstance(req.get("strata_tune"), dict):     # they would stay for everybody
                        req["strata_tune"] = {k: v for k, v in req["strata_tune"].items() if k not in LIVE_KNOB_KEYS}
                if path == "/v1/responses/input_tokens":     # OpenAI's token count for a Responses request
                    self._input_tokens(req)
                    return
                if path in ("/tokenize", "/detokenize", "/apply-template"):   # llama.cpp's text tools
                    self._text_tools(path, req)
                    return
                if path.startswith("/v1/responses/"):        # 0.94: cancel a background response
                    self._response_cancel(path)
                    return
                if path in ("/v1/load", "/v1/unload"):
                    if not self._own_page("the model can be loaded or unloaded"):
                        return
                    if req.get("model") not in (None, svc.model):
                        self._json(404, {"error": {"message": "model not found"}})
                        return
                    if path == "/v1/unload":
                        wait_s = unload_wait(parse_qs(urlsplit(self.path).query).get("wait", [None])[0],
                                             svc.UNLOAD_WAIT_S)
                        result = svc.unload_waiting(wait_s) if wait_s else svc.unload()
                        if result == "busy":
                            raise ModelBusy("a request is running or queued")
                    else:
                        if not svc.fifo.acquire(blocking=False):
                            raise ModelBusy("a request is running or queued")
                        try:
                            with svc.status_lock:
                                if svc.status.get("busy") or svc.status.get("queued"):
                                    raise ModelBusy("a request is running or queued")
                            svc._try_again()                # asked for by the user, as POST /load
                            svc.ensure_loaded()
                            svc.last_request_at = time.time()
                        finally:
                            svc.fifo.release()
                        result = "loaded"
                    self._json(200, {"status": result, **svc.v1_status()})
                    return
                if path == "/v1/vram":                       # #533: give VRAM back to other programs, or take it
                    if not self._own_page("the VRAM reserve can be changed"):
                        return
                    r = req.get("reserve_mib")
                    if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
                        raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
                    try:
                        self._json(200, svc.vram(r))
                    except EngineDied as e:
                        self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                    return
                if path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses",
                            *ollama_api.RUN_PATHS):
                    if path in ollama_api.RUN_PATHS and req.get("stream") is None:
                        req["stream"] = True                 # Ollama's default
                    self.record = svc.begin_request(path, req, self._response_owner())
                    counted = svc.place_free()
                    if not counted:
                        text = (f"{svc.queue_limit} requests are waiting already (queue_limit in the server's config): "
                                "try again later")
                        self._json(429, responses_error_body(text, "rate_limit_error", code="rate_limit_exceeded"),
                                   headers={"Retry-After": QUEUE_RETRY_S})
                        return
                if path == "/v1/responses":
                    self._responses(req)
                elif path.startswith("/slots/"):
                    query = parse_qs(self.path.partition("?")[2])
                    try:
                        code, body = svc.slot_action(path[len("/slots/"):], (query.get("action") or [""])[0],
                                                     req.get("filename"))
                    except EngineDied as e:                  # EngineSilent included: the engine was ended
                        if svc._note_death():
                            svc._give_up(e)
                        then = getattr(e, "gave_up", None) or "the next request starts the engine again"
                        code, body = 500, {"error": {"code": 500, "message": f"{e}; {then}", "type": "server_error"}}
                    self._json(code, body)
                elif path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/completions":
                    self._completions(req)
                elif path in ollama_api.RUN_PATHS:
                    self._ollama_run(path, req)
                elif path == "/api/show":
                    self._ollama_show(req)
                elif path == "/v1/decide":                   # local: one-token decisions (voice turn-taking)
                    self._decide(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                elif path == "/v1/messages/count_tokens":
                    self._count_tokens(req)
                elif path == "/v1/images/generations":
                    self._images(req)
                elif path in ("/v1/embeddings", "/v1/rerank", "/rerank"):   # 0.94: the lazy sidecars
                    self._sidecar("embeddings" if path == "/v1/embeddings" else "rerank", req)
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except EngineNonFinite as e:                    # #879, twice: not the request's fault
                print(f"[strata] 503: {e}", flush=True)
                self._json(503, responses_error_body(str(e), "server_error") if path == "/v1/responses"
                           else {"error": {"type": "server_error", "message": str(e)}})
            except ValueError as e:
                # (the text can quote the request: it goes to the client; the numbers of a full context are fine)
                print(f"[strata] 400 invalid request: {e if isinstance(e, ContextOverflow) else quietlog.where(e)}", flush=True)
                if path == "/v1/responses":
                    self._json(400, responses_error_body(str(e)))
                else:
                    # the context error has OpenAI's code on Chat Completions and text completions, as on Responses
                    # (/v1/messages turned it into Anthropic's wording already; Ollama's API sends the text alone)
                    code = {"code": "context_length_exceeded"} if isinstance(e, ContextOverflow) else {}
                    self._json(400, {"error": {"type": "invalid_request_error", **code, "message": str(e)}})
            except ModelBusy as e:
                self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
            except StructuredOutputError as e:
                self._json(502, {"error": {"type": "structured_output_failed", "code": "structured_output_failed",
                                          "message": str(e)}})
            except (GpuBusy, EngineStarting) as e:
                ra = getattr(e, "retry_after", None)       # #1997 / #1994: a refusal that is worth retrying
                self._json(503, {"error": {"type": "server_error", "message": str(e)}},
                           headers={"Retry-After": int(ra)} if ra else None)
            except (TypeError, KeyError, AttributeError, IndexError, UnicodeError, AssertionError, RecursionError,
                    OverflowError) as e:
                # (AssertionError: DeepSeek's encoder checks a request with asserts, e.g. a tool named "a::b::c";
                # RecursionError, OverflowError: JSON nested too deeply for a handler, a number too large for one)
                # a body that is JSON but the wrong shape ("messages": 5, a content part that is a number): a 400 that
                # says so, with the way to it in the log, instead of a dropped connection - unless the answer began
                if getattr(self, "answer_started", False):
                    raise
                print("[strata] 400 malformed request:\n" + quietlog.trace(e), flush=True)
                body = {"error": {"type": "invalid_request_error",
                                  "message": f"the request is malformed ({type(e).__name__}: {e})"}}
                self._json(400, responses_error_body(body["error"]["message"]) if path == "/v1/responses" else body)
            except EngineDied as e:                          # before the answer started (not streamed)
                self._json(503, {"error": {"type": "server_error", "message": died_message(e)}})
            except EngineStuck as e:                         # an unload or restart that could not end the engine
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})

            except ClientGone:                               # #1999: the client left while the request was prepared
                self._note(outcome="disconnected")
            except OSError:
                self._note(outcome="disconnected")
                raise                                        # as before #332: the server's own handling
            finally:
                if counted:
                    with svc.status_lock:
                        svc.in_flight -= 1
                svc.drop_embeddings()                        # the images' file of a request that never got to run()
                if self.watch_done is not None:
                    self.watch_done.set()
                record = self.record
                if record is not None:
                    with svc.status_lock:
                        record["wallclock_s"] = round(time.perf_counter() - record["_clock"], 3)
                        record["finished_at"] = time.time()
                        record["state"] = "error" if record.get("error") else record.get("outcome", "completed")
                    svc.request_trace.record = None

        def _images(self, req):
            """POST /v1/images/generations (serve/images.py): one sd-cli job in the GPU's turn."""
            gen = svc.images
            if gen is None:
                self._json(404, {"error": {"type": "invalid_request_error", "code": "images_not_set_up",
                                           "message": "image generation is not set up on this server (run setup "
                                                      "with --images qwen-image)"}})
                return
            job = images_api.parse_request(req, gen.cfg)        # ImageRequestError (a ValueError): 400
            svc.last_request_at = time.time()
            cancel = threading.Event()
            self._watch_client(cancel)
            print(f"[strata] image: {job['width']}x{job['height']}, n={job['n']}, {job['steps']} steps, "
                  f"seed {job['seed']}", flush=True)
            try:
                with images_api.gpu_turn(svc, gen, job, cancel) as policy:
                    images, figures = gen.run(job, cancel)
            except images_api.ImageJobFailed as e:
                self._json(500, {"error": {"type": "server_error", "code": "image_generation_failed",
                                           "message": str(e)}})
                return
            figures["gpu_policy"] = policy
            print(f"[strata] image done in {figures['seconds']:.1f} s ({policy})", flush=True)
            host = self.headers.get("Host") or f"{self.server.server_address[0]}:{self.server.server_address[1]}"
            scheme = "https" if (self.headers.get("X-Forwarded-Proto") or "").lower() == "https" else "http"
            self._json(200, gen.response(images, job, figures, f"{scheme}://{host}"))

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model not in svc.model_names():
                self._json(404, {"error": {"message": "model not found"}})
                return
            if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed")
                      or svc.PENALTIES and k in ("repetition_penalty", "presence_penalty", "frequency_penalty",
                                                 "penalty_last_n")}
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.reported_ctx(), "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "batch", 0) or 0)),   # #1004: the batch slots
                     "model_alias": svc.model, "chat_template": svc.template.source,
                     "chat_template_caps": svc.template.caps,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": hasattr(svc.engine, "restart"),
                     "is_sleeping": not svc.loaded()}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            info = getattr(svc.engine, "info", None) or {}
            if penalty_api.has(info):
                props["sampling_penalties"] = penalty_api.supported(info)
            version = info.get("version")
            if version:
                props["build_info"] = "Strata " + str(version)
            self._json(200, props)

        def _control_body(self) -> bool:
            """Consume the unused control body before replying/closing (Windows otherwise sends a TCP reset)."""
            if self._chunked():
                self.body_read = True
                try:
                    self.connection.settimeout(2.0)
                    self._read_chunked(65536, keep=False)
                except BadBody as e:
                    self._json(e.status, {"error": {"message": f"control request: {e}"}})
                    return False
                except OSError:
                    self._json(400, {"error": {"message": "incomplete control request body"}})
                    return False
                return True
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": {"message": "invalid Content-Length"}})
                return False
            if not 0 <= length <= 65536:
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
            timeout = self.connection.gettimeout()
            try:
                self.connection.settimeout(2.0)
                complete = len(self.rfile.read(length)) == length
            except OSError:
                complete = False
            finally:
                self.connection.settimeout(timeout)
                self.body_read = True                    # nothing left for the drain to wait for (#594)
            if not complete:
                self._json(400, {"error": {"message": "incomplete control request body"}})
            return complete

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server never grants) and no foreign Origin: a web page elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            if self._foreign_origin():
                self._json(403, {"error": {"message": f"{what} only from Strata's own page (or an origin in the "
                                                      f"config's trusted_origins)"}})
                return False
            return True

        def _page_search(self, req):
            """The chat page's web search for this answer (`"strata_web": true`) -> the server_tools.Runner to offer, or
            None when the request was refused here.  The query leaves the PC, so only the page itself may ask for it:
            unlike _own_page, a request without an Origin (no browser) is refused too.  Search only, no page fetch, and
            never beside MCP tools: text from the web must not reach tools that run with the user's rights."""
            what = "web search in the chat can be used"
            if not self._own_page(what):
                return None
            if not self.headers.get("Origin"):
                self._json(403, {"error": {"message": f"{what} only from the chat page (API clients: web_search on "
                                                      "/v1/messages or /v1/responses)"}})
                return None
            if not websearch.searching():
                raise ValueError("web search is not set up on this server (Setup tab > Web search)")
            if req.get("strata_mcp") or req.get("tools"):
                raise ValueError("web search in the chat cannot be combined with other tools")
            if req.get("response_format"):
                raise ValueError("web search in the chat cannot be combined with a response_format")
            return server_tools_api.Runner(websearch.codex_context({}), svc.server_tool_rounds)

        def _config_get(self):
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                cfg = runconfig.load(svc.config_path)
            except (OSError, ValueError) as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be read: {e}"}})
                return
            self._json(200, runconfig.view(cfg, svc.config_path))

        def _setup_post(self):
            """The Setup card's Apply - JSON from this server's own page only, as /config."""
            body = self._body()
            if not self._own_page("the setup can be changed"):
                return
            try:
                out = SETUP.post(svc, request_json(body or b"{}"))
                if svc.api_key and out.get("api_key"):
                    out["api_key"] = self._given_key()
                self._json(200, out)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})

        def _config_post(self):
            """#564: change a few documented keys of the run config - JSON from Strata's own page only, as
            /settings (the key is checked before); every other key of the file stays as it is."""
            body = self._body()
            if not self._own_page("the run config can be changed"):
                return
            if not svc.config_path:
                self._json(404, {"error": {"message": "this server was started without a run config"}})
                return
            try:
                req = request_json(body or b"{}")
                with svc.config_lock:
                    cfg = runconfig.load(svc.config_path)
                    new, changed = runconfig.apply(cfg, req.get("set") if isinstance(req, dict) else None)
                    if changed:
                        bak = runconfig.save(svc.config_path, new)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except OSError as e:
                self._json(500, {"error": {"type": "server_error", "message": f"the run config cannot be written: {e}"}})
                return
            if changed:
                print(f"[strata] the Settings view changed {', '.join(changed)} in {Path(svc.config_path).name} "
                      f"(the earlier file: {bak.name}); used from the next start", flush=True)
            self._json(200, {**runconfig.view(new, svc.config_path), "changed": changed})
        def _foreign_origin(self) -> bool:
            """A web page of another origin sent this.  The Origin must be this server's own address (host and port),
            or an origin the config trusts (trusted_origins: the web app behind a reverse proxy or tunnel); no Origin
            is a client that is no browser.  Headers a proxy adds (X-Forwarded-*, CF-Ray, CF-Connecting-IP) prove
            nothing about the page that sent the request, so they open nothing."""
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return bool(origin) and origin.split("://", 1)[-1] != self.headers.get("Host", "") and \
                origin not in svc.trusted_origins

        def _no_local_images(self, messages):
            """A web page of another origin must not have a file on this computer read as an image.  Without an
            api_key, _foreign_page refuses such a page unless cors_origins lets it in - and a page cors_origins lets
            in (["*"]: every page) could name any file and, CORS allowing, read what the model says about it.  data:
            and http(s) images are the page's own to send; files come from Strata's own page, a trusted origin or a
            client that is no browser.  ValueError (a 400)."""
            if self._foreign_origin() and any(not src.startswith(("data:", "http://", "https://"))
                                              for src in images_of(messages)):
                raise ValueError("a web page of another origin cannot have a file on this computer read as an "
                                 "image: send it as a data: URL (or add the page's origin to the config's "
                                 "trusted_origins)")

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = request_json(body or b"{}")
                if not isinstance(req, dict) or "defaults" not in req:
                    self._json(400, {"error": {"type": "invalid_request_error",
                                              "message": 'the body must be {"defaults": {...}} to set them, '
                                                         'or {"defaults": null} to clear them'}})
                    return
                shared = svc.set_shared(req["defaults"])
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[strata] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[strata] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self, content_type="text/event-stream"):
            # token frames are small and flushed as they come; Nagle would hold one for the peer's delayed ACK
            # (~40 ms) on its way to the client (Project Maya #626)
            try:
                import socket
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self._note(http_status=200)
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")   # nginx and similar proxies pass each event at once
            self._cors()
            self.end_headers()
            if STREAM_WRITE_TIMEOUT_S > 0:                # a stuck write raises TimeoutError (an OSError): a disconnect
                try:
                    self.connection.settimeout(STREAM_WRITE_TIMEOUT_S)
                    self.wfile = ProgressWriter(self.connection)
                except OSError:
                    pass

        def _capture(self, items, api):
            """Retain bounded input/output for the monitor without changing the API response (the items as they
            are when the monitor is off)."""
            if self.record is None:
                return items
            return self._captured(items, api)

        def _captured(self, items, api):
            try:
                for item in items:
                    if item is not None:
                        if api == "openai":
                            choice = item["choices"][0]
                            delta = choice.get("delta") or {"content": choice.get("text", "")}   # (a text completion)
                            content, reasoning = delta.get("content", ""), delta.get("reasoning_content", "")
                            usage, timings = item.get("usage"), item.get("timings")
                        elif api == "responses":
                            kind = item["type"]
                            content = item["delta"] if kind == "response.output_text.delta" else ""
                            reasoning = item["delta"] if kind == "response.reasoning_text.delta" else ""
                            usage, timings = (item.get("response") or {}).get("usage"), None
                        else:
                            _, event = item
                            delta = event.get("delta", {})
                            content, reasoning = delta.get("text", ""), delta.get("thinking", "")
                            usage, timings = event.get("usage"), None
                        with svc.status_lock:
                            for name, value in (("output", content), ("reasoning", reasoning)):
                                if value:
                                    combined = self.record[name] + value
                                    self.record[name] = combined[:262144]
                                    self.record[name + "_truncated"] |= len(combined) > 262144
                            if usage:
                                self.record["usage"] = usage
                            if timings:
                                self.record["timings"] = timings
                    yield item
            finally:
                items.close()

        def _decide(self, req):
            """local (Indra's Mirror) POST /v1/decide {"messages": [...], "options": ["WAIT", "RESPOND"],
            "bias": {"WAIT": 0.85}, "keep": false}: the chat prompt with thinking off, and the first answer token's
            log-probs of each option's first token (the engine's score= key) - no text is written.  -> {"choice",
            "index", "probs" (over the options), "logprobs", "coverage", "top_token", "prompt_tokens", "ms"}.
            `keep`: checkpoint the decision's session so the next call that extends it (a longer transcript) reuses it;
            off by default, so a side decision leaves the conversation cache to the conversations."""
            t0 = time.perf_counter()
            if getattr(svc.engine, "batch", 0):
                raise ValueError("/v1/decide: not supported with continuous batching (--batch)")
            options = req.get("options")
            firsts = decide_option_tokens(svc.tok, options)
            scored: dict = {}
            sub = {"messages": req.get("messages"), "max_tokens": 1, "temperature": 0,
                   "chat_template_kwargs": {"enable_thinking": False},
                   "strata_score": firsts, "strata_score_out": scored}
            if not req.get("keep"):
                sub["strata_checkpoint"] = False
            messages, _tools, kw = openai_to_messages(sub)
            self._no_local_images(messages)
            svc.load()
            cancel = threading.Event()
            self._watch_client(cancel)
            ids, thinking, _ = svc.prepare(messages, None, kw, 1, req=sub, cancel=cancel)
            for _item in svc.run(ids, thinking, None, 1, sub, cancel):
                pass
            if cancel.is_set():
                return
            out = decide_result(options, firsts, scored, req.get("bias"))
            if out.get("top_token"):
                try:
                    out["top_token"]["text"] = svc.tok.decode([out["top_token"]["id"]])
                except Exception:
                    pass
            last = getattr(svc.engine, "last", {}) or {}
            out.update(prompt_tokens=len(ids), reused_tokens=last.get("reused"),
                       prompt_ms=last.get("prompt_ms"), ms=round((time.perf_counter() - t0) * 1000.0, 1))
            self._json(200, out)

        def _format_retry(self, validator, messages, shown, kw, max_req, req, cancel, ids, start):
            """start(ids, thinking, max_new)'s items with "structured_output_retry" (format_retried), or None when it does
            not apply.  A reply that goes on a message of the client's has no second attempt."""
            if not svc.structured_retry or validator is None or getattr(validator, "prefill", None):
                return None

            def again(text, error, used):
                left = max_req - used if max_req > 0 else 0          # max_tokens is for both
                if max_req > 0 and left < 1:
                    return None
                asked = [*messages, {"role": "assistant", "content": text},
                         {"role": "user", "content": RETRY_MESSAGE.format(error=error)}]
                try:
                    ids2, thinking2, max_new2 = svc.prepare(asked, shown, kw, left, req=req, cancel=cancel)
                except (ValueError, ClientGone):                     # no room in the context; the client left
                    return None
                return len(ids2), start(ids2, thinking2, max_new2)
            return lambda run: format_retried(run, again, validator, cancel, len(ids))

        def _openai(self, req, reply=None):
            """`reply(chunks, cancel)`: sends the answer in another API's shape (_ollama_run)."""
            req = svc.with_shared(req, "openai")
            if req.get("n") not in (None, 0, 1):      # one answer came back for n=3, without a word
                raise ValueError("n: this server writes one answer per request")
            if (req.get("logprobs") or req.get("top_logprobs")) and not svc.__dict__.get("logprobs_noted"):
                svc.logprobs_noted = True             # not refused: some clients always ask and never read them
                print("[strata] /v1/chat/completions: a client asked for logprobs, which this server does not return; "
                      "the answer goes out without them (said once)", flush=True)
            web = None
            if req.get("strata_web") is True:
                web = self._page_search(req)
                if web is None:
                    return
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            messages, tools, kw = openai_to_messages(req)
            require_messages(messages)                # 0.95: an empty conversation is a 400, as OpenAI answers it, not a reply to nothing
            self._no_local_images(messages)
            listed, tools = svc.split_tools(req.get("tool_choice"), tools)   # "none": the reply may call none
            check_named_tool(req.get("tool_choice"), tools, req.get("tools"))
            force = forced_call(req.get("tool_choice"), tools)      # a bad value is a 400 before anything is sent
            # C4: with tools the format is for the final answer, as on /v1/responses (#782); not with MCP tools
            messages, validator = prepare_format(req.get("response_format"), messages,
                                                 with_tools=svc.format_with_tools(listed, tools),
                                                 position=svc.format_instruction)
            if validator is not None and req.get("strata_mcp"):
                raise ValueError("structured response_format with MCP tools is not supported")
            strict = strict_tool_validators(req.get("tools") if tools else None)   # C4: "strict": true tools
            svc.load()
            limit_new = token_limit(req.get("max_completion_tokens"), "max_completion_tokens")
            limit_old = token_limit(req.get("max_tokens"), "max_tokens")      # (both checked, whichever is used)
            max_req = max_new = (limit_new if req.get("max_completion_tokens") else limit_old) or 0   # 0/-1: the rest
            bias_api.validate_request(req, svc.engine, len(getattr(svc.tok, "tokens", ())) or None)
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            none_kept = svc.tool_choice_none == "keep" and tool_choice_of(req.get("tool_choice"))[0] == "none"
            own = {t.get("name") for t in listed or [] if isinstance(t, dict)}   # #592: a second line of defence
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                if none_kept:                                 # tool_choice "none": listed like the request's own, not run
                    listed, use_mcp = server_tools_api.UncallableTools((listed or []) + extra) or None, False
                else:
                    use_mcp = bool(extra)
                    listed = tools = (tools or []) + extra or None
            if web is not None:
                listed = tools = web.definitions()
            no_calls = isinstance(listed, server_tools_api.UncallableTools)
            if force and use_mcp:
                raise ValueError("a forced tool_choice with MCP tools is not supported")
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            ids, thinking, max_new = svc.prepare(messages, listed, kw, max_new, force=force, req=req, cancel=cancel)
            _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
            if validator is not None or strict:
                req = grammar_api.attach(req, req.get("response_format"), tools, req.get("tools"))
            if validator is not None:
                req = penalty_api.json_answer(req)
            run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               {t["name"] for t in extra}, only=not own) if use_mcp else None
            if web is not None:
                run = run_with_mcp(svc, web, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                                   web.names(), only=True)
            if req.get("strata_web") is False and run is None and not own and validator is None and not no_calls:
                # the chat page with no tools in this answer: a chat that searched before still shows its calls to the
                # model, which may write another one
                run = run_with_mcp(svc, server_tools_api.Runner(server_tools_api.Context(), svc.server_tool_rounds),
                                   messages, None, kw, ids, thinking, max_new, max_req, req, cancel, set(), only=True)
            if strict and run is None:
                run = strict_checked(svc.run(ids, thinking, tools, max_new, req, cancel, force=force), strict)
            if no_calls:
                run = svc.run(ids, thinking, None, max_new, req, cancel, no_calls=True)
            if web is None:
                def start(ids, thinking, max_new):
                    if no_calls:
                        return svc.run(ids, thinking, None, max_new, req, cancel, no_calls=True)
                    return strict_checked(svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                                  declared_only=not strict), strict)
                retry = self._format_retry(validator, messages, listed, kw, max_req, req, cancel, ids, start)
                run = retry(run if run is not None else start(ids, thinking, max_new)) if retry else run
            chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run, force=force)
            if validator is not None:
                chunks = structured_chunks(chunks, validator)
            chunks = self._capture(chunks, "openai")
            if reply is not None:
                return reply(chunks, cancel)
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks))
            self._openai_stream(req, chunks, cancel)

        def _completions(self, req, reply=None):
            """POST /v1/completions (serve/completions.py): the prompt as it is, without the chat template.  `reply`:
            see _openai."""
            req = dict(svc.with_shared(req, "openai"))
            for key in ("strata_prefix", "strata_sys_end"):   # places in a chat prompt: nothing here
                req.pop(key, None)
            size = len(getattr(svc.tok, "tokens", ())) or None
            bias_api.normalize(req.get("logit_bias"), size)
            completions_api.check_request(req)                # every bad value is a 400 before anything is sent
            stop_strings(req)
            check_request_sampling(req)
            max_new = token_limit(req.get("max_tokens"), "max_tokens")
            ids = completions_api.prompt_ids(req, svc.tok)
            if not ids:
                raise ValueError("prompt is empty")
            svc.load()
            bias_api.validate_request(req, svc.engine, size)
            max_new = svc.fit_answer(ids, max_new)
            cancel = threading.Event()
            self._watch_client(cancel)
            chunks = self._capture(completions_api.chunks(svc, req, ids, max_new, cancel), "openai")
            if reply is not None:
                return reply(chunks, cancel)
            if not req.get("stream"):
                return self._json(200, completions_api.collect(chunks))
            self._openai_stream(req, chunks, cancel)

        def _ollama_get(self, path):
            """Ollama's GET /api/version, /api/tags and /api/ps (serve/ollama.py)."""
            if path == "/api/version":
                return self._json(200, {"version": ollama_api.VERSION})
            try:
                size = os.path.getsize(getattr(svc.engine, "model_path", None) or "")   # (a split model: its first file)
            except OSError:
                size = 0
            self._json(200, ollama_api.ps(svc, size) if path == "/api/ps" else ollama_api.tags(svc, STARTED_AT, size))

        def _ollama_show(self, req):
            out = ollama_api.show(svc, req, STARTED_AT, effort_levels())
            if out is None:
                return self._json(404, {"error": {"message": f"model '{req.get('model') or req.get('name')}' not found"}})
            self._json(200, out)

        def _ollama_run(self, path, req):
            """Ollama's POST /api/chat and /api/generate: the same request on Chat Completions' or text completions'
            path, the answer as NDJSON (or one object) in Ollama's shape."""
            started, model = time.perf_counter(), req.get("model") or ollama_api.tagged(svc.model)
            what = ollama_api.load_or_unload(req)
            if what == "unload":                              # as /unload: Strata's own page or a program, no other page
                if not self._own_page("the model can be loaded or unloaded"):
                    return
                if svc.unload() == "busy":
                    raise ModelBusy("a request is running or queued")
            elif what == "load":
                svc.load()
            if what:
                return self._json(200, ollama_api.loaded(path, model, what))

            def reply(chunks, cancel):
                items = ollama_api.answers(path, model, chunks, started, KEEPALIVE_S)
                if req["stream"] is False:
                    return self._json(200, ollama_api.collect(path, items))
                self._sse("application/x-ndjson")
                try:
                    for item in items:
                        self.wfile.write(json.dumps(item, ensure_ascii=False).encode() + b"\n")
                        self.wfile.flush()
                except OSError:
                    self._note(outcome="disconnected")
                    cancel.set()                              # client went away: stop the engine
                    chunks.close()
                except (EngineDied, StructuredOutputError, ValueError) as e:   # after the 200: an error object ends it
                    why = died_message(e) if isinstance(e, EngineDied) else str(e)
                    self._note(error={"type": "server_error", "message": why})
                    self.wfile.write(json.dumps({"error": why}, ensure_ascii=False).encode() + b"\n")

            if path == "/api/generate" and ollama_api.is_completion(req):
                return self._completions(ollama_api.completion_request(req), reply)
            self._openai(ollama_api.chat_request(req, svc.effort_default(), effort_levels()), reply)

        def _openai_stream(self, req, chunks, cancel):
            """Chat Completions' and text completions' chunks as server-sent events."""
            self._sse()
            # 0.95 (Niko1221/Strata 517e0baa5): OpenAI's contract - with stream_options.include_usage the usage rides
            # in its own last chunk, "choices": [] (LiteLLM, the AI SDK read it there).  Without it (or with a value
            # that is not an object) the stream is unchanged.
            opts = req.get("stream_options")
            split_usage = isinstance(opts, dict) and bool(opts.get("include_usage"))
            try:
                for c in chunks:
                    if c is None:
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    elif split_usage and c.get("usage") is not None:
                        head = {k: v for k, v in c.items() if k != "usage"}
                        tail = {"id": c["id"], "object": c["object"], "created": c["created"], "model": c["model"],
                                "choices": [], "usage": c["usage"]}
                        for part in (head, tail):
                            self.wfile.write(b"data: " + json.dumps(part, ensure_ascii=False).encode() + b"\n\n")
                    else:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                    if timing.ON and c is not None and any(
                            (c["choices"][0].get("delta") or c["choices"][0]).get(k) for k in (
                                "content", "reasoning_content", "tool_calls", "text")):
                        timing.stamp("first sent")
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()                                 # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                err = {"error": {"type": "server_error", "message": died_message(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except StructuredOutputError as e:
                err = {"error": {"type": "structured_output_failed", "code": "structured_output_failed", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = {"error": {"type": "server_error", "message": str(e)}}   # headers are sent, so no 400 now
                self._note(error=err["error"])
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

        def _responses_ready(self, req, events):
            """Send a finished Responses result that did not run on the engine."""
            if not req.get("stream"):
                return self._json(200, responses_api.collect(events))
            self._sse()
            try:
                for e in events:
                    self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                     json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                self._note(outcome="disconnected")

        def _responses(self, req):
            """#451: POST /v1/responses - OpenAI's Responses API, stateless (serve/responses.py), on the chat path.
            Errors use the Responses format; once the stream has started they arrive as a response.failed event.
            0.94: `store`, `previous_response_id` and `background` (serve/response_store.py, response_jobs.py)."""
            owner = self._response_owner()
            try:
                req, history = self._responses_state(req, owner)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            try:
                title = (responses_api.thread_title_events(req, svc.model_for(req))
                         if svc.codex_thread_titles else None)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            if title is not None:
                return self._responses_ready(req, title)
            if req.get("background"):
                return self._responses_background(req, owner, history)
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            try:
                ids, thinking, tools, max_new, asm, validator, req, force, strict = self._responses_prepare(req, cancel)
            except ClientGone:
                self._note(outcome="disconnected")
                return
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ModelBusy as e:
                return self._json(409, responses_error_body(str(e), "server_error", code="model_busy"))
            except (GpuBusy, EngineStarting, EngineStuck, EngineDied) as e:
                return self._json(503, responses_error_body(died_message(e) if isinstance(e, EngineDied) else str(e),
                                                            "server_error", code="server_error"))
            self._responses_stored(asm, req, history)
            items = self._responses_events(ids, thinking, tools, max_new, asm, validator, req, cancel,
                                           getattr(self, "server_run", None), force, strict)
            if history is not None:
                items = self._responses_keep(items, owner, history)
            items = self._capture(items, "responses")
            if not req.get("stream"):
                try:
                    result = responses_api.collect(items)
                except StructuredOutputError as e:
                    return self._json(502, responses_error_body(str(e), "server_error",
                                                                code="structured_output_failed"))
                except EngineDied as e:
                    return self._json(503, responses_error_body(died_message(e), "server_error",
                                                                code="server_error"))
                except EngineNonFinite as e:                 # #879, twice: not the request's fault
                    return self._json(503, responses_error_body(str(e), "server_error", code="server_error"))
                except ValueError as e:                      # the engine's ERR line
                    return self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
                return self._json(200, result)
            self._sse()
            last = time.monotonic()

            def send(e):
                self.wfile.write(f"event: {e['type']}\n".encode() + b"data: " +
                                 json.dumps(e, ensure_ascii=False).encode() + b"\n\n")

            try:
                for e in items:
                    if e is None:
                        # Codex's idle timeout (5 minutes by default) counts events, not SSE comments: while a long
                        # prompt is read, a response.in_progress every 15 s tells it the server is still working
                        if time.monotonic() - last >= 15:
                            send(asm.in_progress())
                            last = time.monotonic()
                        else:
                            self.wfile.write(b": keep-alive\n\n")
                    else:
                        send(e)
                        last = time.monotonic()
                    self.wfile.flush()
                    if timing.ON and e is not None and str(e.get("type", "")).endswith(".delta"):
                        timing.stamp("first sent")
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()                                 # client went away: stop the engine
                items.close()
            except EngineDied as e:                          # mid-stream: response.failed, then the stream ends
                self._responses_failed(asm, died_message(e), "server_error", send)
            except StructuredOutputError as e:
                self._responses_failed(asm, str(e), "structured_output_failed", send)
            except ValueError as e:                          # the engine's ERR after the stream started
                self._responses_failed(asm, str(e), "server_error", send)

        # ---- 0.94: stored and background responses (serve/response_store.py, serve/response_jobs.py; Maya's, MIT)
        def _response_owner(self):
            """Whose request this is: stored responses and the monitor's texts belong to the API key that made them
            (its hash); without a key, to everyone here."""
            return hashlib.sha256(self._given_key().encode()).hexdigest() if svc.api_key else "public"

        def _response_lookup(self, owner, response_id):
            try:
                return svc.response_jobs.get(owner, response_id)
            except KeyError:
                return svc.responses.get(owner, response_id)

        def _responses_state(self, req, owner):
            """-> (the request with previous_response_id's conversation put in front of its input, the input items
            to keep when it is stored - None when it is not)."""
            store = req.get("store") if isinstance(req.get("store"), bool) else svc.responses_store_default
            if req.get("background") not in (None, False, True):
                raise ResponsesError("background must be true or false", "background")
            if req.get("background") and not store:
                raise ResponsesError("a background response is kept until it is read: send \"store\": true",
                                     "background")
            prev = req.get("previous_response_id")
            if prev is not None:
                if not isinstance(prev, str) or not prev:
                    raise ResponsesError("previous_response_id must be a response id", "previous_response_id")
                try:
                    stored = self._response_lookup(owner, prev)
                except KeyError:
                    raise ResponsesError(f"no stored response {prev!r}: responses are kept only when sent with "
                                         "\"store\": true, in memory, for an hour", "previous_response_id",
                                         "previous_response_not_found") from None
                except StoreBusy as e:
                    raise ResponsesError(str(e), "previous_response_id", "server_error", status=503) from None
                if stored["response"].get("status") not in ("completed", "incomplete"):
                    raise ResponsesError("the previous response has not finished", "previous_response_id",
                                         status=409)
                added = req.get("input", [])
                if isinstance(added, str):
                    added = [{"type": "message", "role": "user", "content": added}]
                if not isinstance(added, list):
                    raise ResponsesError("input must be a string or an array of input items", "input")
                req = {**req, "input": stored["input"] + stored["response"]["output"] + added}
                req.pop("previous_response_id")
                req["_previous_response_id"] = prev
            if not store:
                return req, None
            try:
                return req, store_api.input_items(req.get("input") if req.get("input") is not None else [])
            except ValueError as e:
                raise ResponsesError(str(e), "input") from None

        def _responses_stored(self, asm, req, history):
            asm.response["previous_response_id"] = req.get("_previous_response_id")
            asm.response["store"] = history is not None
            asm.response["background"] = bool(req.get("background"))

        def _responses_events(self, ids, thinking, tools, max_new, asm, validator, req, cancel, server_run,
                              force=None, strict=None):
            """The response's events (None for a keep-alive), from the engine's (or, with a server tool, from
            run_with_mcp's); `force` (C4: a forced tool_choice) and `strict` (strict tools' validators) as
            _responses_prepare gives them."""
            def check(text, finish):
                try:
                    return validated_json(text, validator, finish)
                except StructuredOutputError as e:
                    raise grammar_api.noted(e, (done or {}).get("format")) from None

            done = None
            yield from asm.start()
            if server_run:                               # 0.94: the hosted web_search runs here
                runner, messages, shown, kw = server_run
                source = run_with_mcp(svc, runner, messages, shown, kw, ids, thinking, max_new,
                                      req.get("max_output_tokens") or 0, req, cancel, runner.names(), force=force)
            else:
                def start(ids, thinking, max_new):
                    return svc.run(ids, thinking, tools, max_new, req, cancel, **({"force": force} if force else {}),
                                   **({"no_calls": True} if getattr(asm, "no_calls", False) else {}))
                source = start(ids, thinking, max_new)
                retry = self._format_retry(validator, *asm.asked, req.get("max_output_tokens") or 0, req, cancel, ids, start)
                source = retry(source) if retry else source
            source = strict_checked(source, strict)
            queries = {}
            for kind, x in source:
                if kind == "ping":
                    yield None
                elif kind == "event":
                    yield from asm.feed(x)
                elif kind == "mcp":
                    if x["event"] == "call":
                        queries[x["id"]] = (x.get("arguments") or {}).get("query")
                    elif x["event"] == "result" and not x.get("skipped"):
                        yield from asm.web_search_call(queries.get(x["id"]), x.get("text") or "")
                elif kind == "done":
                    done = x
            if done is not None and done["finish"] != "cancel" and not cancel.is_set():
                yield from asm.finish(done, check)

        def _responses_keep(self, items, owner, history):
            """The events as they are; a finished response is stored on its way out."""
            try:
                for e in items:
                    if e is not None and e.get("type") in ("response.completed", "response.incomplete"):
                        try:
                            svc.responses.put(owner, e["response"], history)
                        except ValueError as err:            # too big for the store: answered, not kept
                            e["response"]["store"] = False
                            print(f"[strata] /v1/responses: not stored ({err})", flush=True)
                    yield e
            finally:
                items.close()

        def _responses_background(self, req, owner, history):
            """background: true - queued, answered at once with the queued response; it runs at a priority below
            requests that wait for their answer (serve/helpers.MainFirst) and is read with GET /v1/responses/{id}."""
            initial = responses_api.Assembler(req, svc.model_for(req), 0, {}, False).response
            initial.update(status="queued", background=True, store=True,
                           previous_response_id=req.get("_previous_response_id"))
            handler, limited = self, svc.requester.limited

            def work(cancel, rid):
                svc.requester.owner, svc.requester.limited = owner, limited
                job_req = {**req, "strata_background": True, "stream": False}
                ids, thinking, tools, max_new, asm, validator, job_req, force, strict =                     handler._responses_prepare(job_req, cancel)
                asm.response.update(id=rid, created_at=initial["created_at"])
                handler._responses_stored(asm, req, history)
                for e in handler._responses_events(ids, thinking, tools, max_new, asm, validator, job_req, cancel,
                                                   getattr(handler, "server_run", None), force, strict):
                    if e is not None:
                        yield e["type"], e
            try:
                out = svc.response_jobs.submit(owner, initial, history, work)
            except JobError as e:
                return self._json(e.status, responses_error_body(str(e), "server_error", code="server_error"))
            if req.get("stream"):
                return self._background_stream(owner, out["id"])
            return self._json(200, out)

        def _background_stream(self, owner, response_id, after=-1):
            try:
                svc.response_jobs.check_cursor(owner, response_id, after)
            except KeyError:
                return self._json(409, responses_error_body("this response's events are no longer kept; retrieve it "
                                                            "without stream", "invalid_request_error"))
            except JobError as e:
                return self._json(e.status, responses_error_body(str(e), "invalid_request_error"))
            with svc.response_jobs.reader(owner, response_id, after) as events:
                self._sse()
                try:
                    for item in events:
                        if item is None:
                            self.wfile.write(b": keep-alive\n\n")
                        else:
                            name, payload = item
                            after = payload["sequence_number"]
                            self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                             json.dumps(payload, ensure_ascii=False).encode() + b"\n\n")
                        self.wfile.flush()
                except (JobError, KeyError) as exc:
                    payload = {"type": "error", "code": "event_history_unavailable", "param": None,
                               "message": str(exc), "sequence_number": after + 1}
                    try:
                        self.wfile.write(b"event: error\ndata: " + json.dumps(payload).encode() + b"\n\n")
                    except OSError:
                        pass
                except OSError:
                    pass

        def _response_resource(self, delete=False):
            """GET /v1/responses/{id} (?stream=true&starting_after=N for a background one), GET .../input_items,
            DELETE /v1/responses/{id}."""
            parts = self.path.split("?")[0].rstrip("/")[len("/v1/responses/"):].split("/")
            query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            if len(parts) > 2 or not parts[0] or (len(parts) == 2 and (parts[1] != "input_items" or delete)):
                return self._json(404, responses_error_body("not found", code="not_found"))
            owner = self._response_owner()
            try:
                if delete:
                    removed = False
                    for store in (svc.response_jobs, svc.responses):
                        try:
                            store.delete(owner, parts[0])
                            removed = True
                        except KeyError:
                            pass
                    if not removed:
                        raise KeyError(parts[0])
                    return self._json(200, {"id": parts[0], "object": "response.deleted", "deleted": True})
                stored = self._response_lookup(owner, parts[0])
                if len(parts) == 1 and query.get("stream") == ["true"]:
                    if set(query) - {"stream", "starting_after", "include"}:
                        raise ValueError("retrieve accepts stream=true and starting_after")
                    after = int(query["starting_after"][0]) if "starting_after" in query else -1
                    if after < -1:
                        raise ValueError("starting_after must be 0 or more")
                    return self._background_stream(owner, parts[0], after)
                self._json(200, store_api.input_page(stored["input"] or [], query) if len(parts) == 2
                           else stored["response"])
            except KeyError:
                self._json(404, responses_error_body(f"no stored response {parts[0]!r}", code="not_found"))
            except (JobError, StoreBusy) as e:
                self._json(getattr(e, "status", 503), responses_error_body(str(e), "server_error"))
            except ValueError as e:
                self._json(400, responses_error_body(str(e)))

        def _response_cancel(self, path):
            parts = path[len("/v1/responses/"):].split("/")
            if len(parts) != 2 or parts[1] != "cancel":
                return self._json(404, responses_error_body("not found", code="not_found"))
            owner = self._response_owner()
            try:
                out = svc.response_jobs.cancel(owner, parts[0])
            except KeyError:
                try:
                    out = svc.responses.get(owner, parts[0])["response"]
                except KeyError:
                    return self._json(404, responses_error_body(f"no background response {parts[0]!r}",
                                                                code="not_found"))
                if not out.get("background"):
                    return self._json(400, responses_error_body("only a background response can be cancelled"))
            self._json(200, out)

        def do_DELETE(self):
            if not self._authorized() or self._foreign_page():
                return
            if self.path.split("?")[0].startswith("/v1/responses/"):
                self._response_resource(delete=True)
            else:
                self._json(404, {"error": {"message": "not found"}})

        def _responses_failed(self, asm, message, code, send):
            e = asm.failed(message, code)
            self._note(error=e["response"]["error"])
            try:
                send(e)
                self.wfile.flush()
            except OSError:
                pass

        def _responses_tools(self, req):
            """-> (the tools the prompt lists, the tools the reply may call, names, hosted tools left out, the Runner of
            the web search or None): one rule for /v1/responses and its token count."""
            none = req.get("tool_choice") == "none"
            keep = svc.tool_choice_none == "keep"
            tools, names, skipped = responses_api.request_tools(req, keep_none=keep)
            runner = None
            web = next((t for t in req.get("tools") or [] if isinstance(t, dict) and t.get("type") in
                        responses_api.WEB_SEARCH_TOOLS), None) if websearch.searching() else None
            if web is not None and (keep or not none) and "web_search" not in names:
                # 0.94: Codex's hosted web_search runs here (serve/websearch.py) as the server tool web_search
                wctx = websearch.codex_context(web)
                kind, entry = wctx.server["web_search"]
                tools = (tools or []) + [kind.definition(entry, wctx)]
                skipped = [k for k in skipped if k not in responses_api.WEB_SEARCH_TOOLS]
                runner = server_tools_api.Runner(wctx, svc.server_tool_rounds)
            listed, tools = svc.split_tools(req.get("tool_choice"), tools)
            return listed, tools, names, skipped, runner if tools else None

        def _responses_prepare(self, req, cancel=None):
            responses_api.check_request(req)
            messages = responses_api.input_messages(req)
            listed, tools, names, skipped, self.server_run = self._responses_tools(req)
            kw = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()})
            try:
                self._no_local_images(messages)              # as on the chat route: no file read for a foreign page
            except ValueError as e:
                raise ResponsesError(str(e), "input") from None
            try:
                messages, validator = prepare_format(responses_api.text_format(req), messages,
                                                     with_tools=svc.format_with_tools(listed, tools),
                                                     position=svc.format_instruction)
            except ValueError as e:
                raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
            noted = svc.__dict__.setdefault("hosted_tools_noted", set())   # said once per tool, not per request
            if set(skipped) - noted:
                print(f"[strata] /v1/responses: left out the hosted tools {', '.join(api_names(set(skipped) - noted))} "
                      f"(this server cannot run them)", flush=True)
                noted.update(skipped)
            # C4: a forced tool_choice ("required", a named function), written as on chat and messages
            choice = responses_api.tool_choice(req, names)
            try:
                check_named_tool(choice, tools, responses_api.all_tools(req))
            except ValueError as e:
                raise ResponsesError(str(e), "tool_choice") from None
            force = forced_call(choice, tools) if tools else None
            forcing = {"force": force} if force else {}       # (a request without one: prepare() as before)
            try:
                strict = strict_tool_validators(responses_api.strict_tools(req) if tools else None)
            except ValueError as e:
                raise ResponsesError(str(e), "tools") from None
            if req.get("max_output_tokens") is None and "max_tokens" in svc.shared:   # the shared Chat settings
                req = {**req, "max_output_tokens": svc.shared["max_tokens"]}
            try:
                svc.reasoning_budget(req)                    # a bad value is a 400 before anything is sent
            except ValueError as e:
                raise ResponsesError(str(e), "reasoning_budget_tokens") from None
            try:
                stop_strings(req)
            except ValueError as e:
                raise ResponsesError(str(e), "stop") from None
            try:
                check_request_sampling(req)                   # the request is also the sampling dict (see below)
            except ValueError as e:                           # its message starts with the field's name: the param
                raise ResponsesError(str(e), str(e).partition(":")[0]) from None
            try:
                bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            except ValueError as e:
                raise ResponsesError(str(e), "logit_bias") from None
            svc.load()
            # #924 (opt-in): a Codex compaction request is rendered with its conversation's tools, so its prompt
            # starts as the cached one did; the parser and the response keep the request's own tools
            shown = responses_api.prompt_tools(req, listed) if svc.codex_compaction_cache else listed
            try:
                try:
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, req.get("max_output_tokens") or 0, req=req,
                                                          cancel=cancel, **forcing)
                except ValueError:
                    if shown is listed:
                        raise
                    shown = listed                           # too long with the kept tools: the request as sent
                    ids, thinking, max_new = svc.prepare(messages, shown, kw, req.get("max_output_tokens") or 0, req=req,
                                                          cancel=cancel, **forcing)
            except ResponsesError:
                raise
            except ValueError as e:                          # too long for the context, an image without vision
                raise ResponsesError(str(e), "input", "context_length_exceeded" if "context" in str(e) else None) \
                    from None
            if self.server_run is not None:
                self.server_run = (self.server_run, messages, shown, kw)
            if svc.codex_compaction_cache:
                responses_api.prompt_made(req, shown)
            _debug_req("responses", req, messages, tools, max_new, thinking, len(ids))
            include = req.get("include") if isinstance(req.get("include"), list) else []
            asm = responses_api.Assembler(req, svc.model_for(req), len(ids), names,
                                          "reasoning.encrypted_content" in include, validator is not None)
            asm.no_calls = isinstance(listed, server_tools_api.UncallableTools)      # read by _responses_events
            asm.asked = messages, shown, kw                                          # ... for a second attempt
            if validator is not None or strict:
                try:
                    req = grammar_api.attach(req, responses_api.text_format(req), tools, responses_api.strict_tools(req),
                                             "text.format")
                except ValueError as e:
                    raise ResponsesError(str(e), "text.format" if validator is not None else "tools") from None
            if validator is not None:
                req = penalty_api.json_answer(req)
            # the request is also the sampling dict, as on the chat path (temperature, top_p, top_k, seed, ...)
            return ids, thinking, tools, max_new, asm, validator, req, force, strict

        def _counted(self, api, count) -> int:
            """R8: a token count, memoized by the request body and what else shapes the prompt (the shared Chat
            settings, the config's effort and format placement).  A count renders and tokenizes the whole prompt on
            the request's thread, where it competes with a running request's prepare() for the GIL; agents ask for
            the same count again and again (Claude Code's context figure), so the answer is kept (a small LRU)."""
            key = hashlib.sha256(json.dumps([api, svc.shared, svc.config_effort, svc.format_instruction,
                                             svc.anthropic_think_unasked], sort_keys=True, default=str).encode()
                                 + b"\0" + (self.raw_body or b"")).hexdigest()
            with svc.count_cache_lock:
                if key in svc.count_cache:
                    svc.count_cache.move_to_end(key)
                    return svc.count_cache[key]
            n = count()
            with svc.count_cache_lock:
                svc.count_cache[key] = n
                while len(svc.count_cache) > COUNT_CACHE_MAX:
                    svc.count_cache.popitem(last=False)
            return n

        def prompt_text(self, messages, tools, kw) -> str:
            """The prompt as text: what encode_prompt tokenizes (a literal tag in a message stays that text)."""
            if isinstance(tools, server_tools_api.UncallableTools):
                messages = server_tools_api.with_no_call_note(messages)
            marked, marked_tools, changed = mark_think_literals(messages, tools, svc.literals)
            prompt = svc.render_prompt(marked, marked_tools, kw)
            return unmark_think_literals(prompt, svc.literals)[0] if changed else prompt

        def _input_tokens(self, req0):
            """POST /v1/responses/input_tokens: OpenAI's token count of a Responses request - the prompt /v1/responses
            would read (instructions, input, tools, text.format), rendered and tokenized; the model does not run.
            0.94: a previous_response_id counts the stored conversation in front of the input."""
            def count():
                req, _ = self._responses_state(req0, self._response_owner())
                responses_api.check_request(req)
                messages = responses_api.input_messages(req)
                listed, tools, _names, _skipped, _runner = self._responses_tools(req)
                kw = responses_api.template_kwargs(req, {"reasoning_effort": svc.effort_default()})
                try:
                    messages, _ = prepare_format(responses_api.text_format(req), messages,
                                                 with_tools=svc.format_with_tools(listed, tools),
                                                 position=svc.format_instruction)
                except ValueError as e:
                    raise ResponsesError(str(e).replace("response_format", "text.format"), "text.format") from None
                return svc.count_prompt(messages, listed, kw)
            try:
                # a stored conversation is the key holder's and can change: not memoized
                n = count() if req0.get("previous_response_id") is not None else self._counted("responses", count)
            except ResponsesError as e:
                return self._json(e.status, e.body())
            except ValueError as e:
                return self._json(400, responses_error_body(str(e)))
            self._json(200, {"object": "response.input_tokens", "input_tokens": n})

        def _text_tools(self, path, req):
            """llama.cpp's /tokenize {"content", "parse_special" (true), "with_pieces" (false)} -> {"tokens"};
            /detokenize {"tokens"} -> {"content"}; /apply-template {"messages", "tools", ...} (a chat request) ->
            {"prompt"}: the prompt this server would read for it, as text.  No model is needed."""
            tok = svc.tok
            if path == "/tokenize":
                content = req.get("content")
                if not isinstance(content, str):
                    raise ValueError("content: the text to tokenize (a string)")
                ids = tok.encode(content, parse_special=req.get("parse_special", True) is not False)
                if not req.get("with_pieces"):
                    return self._json(200, {"tokens": ids})
                piece_bytes = getattr(tok, "token_bytes", None)
                out = []
                for i in ids:
                    raw = piece_bytes(i) if piece_bytes else tok.decode([i]).encode("utf-8")
                    try:
                        piece = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        piece = list(raw)                    # a piece that is part of a character: its bytes
                    out.append({"id": i, "piece": piece})
                return self._json(200, {"tokens": out})
            if path == "/detokenize":
                ids, size = req.get("tokens"), len(getattr(tok, "tokens", ()) or ())
                if not isinstance(ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0
                                                        and (not size or i < size) for i in ids):
                    raise ValueError("tokens: a list of token ids" + (f" (0 to {size - 1})" if size else ""))
                return self._json(200, {"content": tok.decode(ids)})
            messages, tools, kw = openai_to_messages(req)
            listed, tools = svc.split_tools(req.get("tool_choice"), tools)
            messages, _ = prepare_format(req.get("response_format"), messages,
                                         with_tools=svc.format_with_tools(listed, tools),
                                         position=svc.format_instruction)
            self._json(200, {"prompt": self.prompt_text(messages, listed, kw)})

        def _sidecar(self, kind, req):
            """0.94 (serve/embeddings.py): POST /v1/embeddings (OpenAI) and /v1/rerank (Jina / Cohere) through a small
            model's server, started on first use; the main model's queue is not involved."""
            side = svc.sidecars.get(kind)
            if side is None:
                self._json(404, {"error": {"type": "invalid_request_error", "message":
                                           f"no {kind} model is configured (add an \"{kind}\" block to the config; "
                                           "see docs/DETAILS.md)"}})
                return
            if kind == "embeddings":
                body = embeddings_api.embeddings_request(req)
            else:
                body = embeddings_api.rerank_request(req)
            try:
                status, out = side.post("/v1/embeddings" if kind == "embeddings" else "/v1/rerank",
                                        {"model": side.model, **body})
            except RuntimeError as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return
            if status != 200:
                self._json(status if 400 <= status < 600 else 502, out if isinstance(out, dict) and "error" in out
                           else {"error": {"type": "server_error", "message": f"the {kind} server answered {status}"}})
                return
            self._json(200, embeddings_api.embeddings_response(req, out, side.model) if kind == "embeddings" else
                       embeddings_api.rerank_response(req, out, side.model, body["documents"]))

        def _count_tokens(self, req):
            """Anthropic's token count, which Claude Code asks for its context figures: the prompt this server would
            read for the same request, rendered and tokenized - the model does not run."""
            def count():
                shared = svc.with_shared(req, "anthropic")
                messages, tools, kw = anthropic_to_messages(shared, svc.anthropic_think_unasked)
                stop_strings(shared)                          # the same 400 as the request itself would get
                check_request_sampling(shared)                # ... likewise a sampling field of the wrong type
                listed, tools = svc.split_tools(shared.get("tool_choice"), tools)   # as _anthropic renders it
                try:
                    messages, _ = prepare_format(anthropic_format(shared), messages,
                                                 with_tools=svc.format_with_tools(listed, tools),
                                                 position=svc.format_instruction)
                except ValueError as e:
                    raise ValueError(str(e).replace("response_format", "output_config.format")) from None
                return svc.count_prompt(messages, listed, kw)
            self._json(200, {"input_tokens": self._counted("anthropic", count)})

        def _anthropic(self, req):
            helper = helper_calls.classify(req) if svc.helper_calls else None
            if helper is not None:
                print(f"[strata] helper call: {helper}", flush=True)
                if self.record is not None:
                    self.record["helper"] = helper
            events = None
            if helper == helper_calls.QUOTA:              # answered here: the model is not needed (nor started)
                events = helper_calls.quota_events(svc.model_for(req))
            elif svc.helper_lane is not None and svc.helper_lane.takes(helper):
                got = svc.helper_lane.answer(req)          # 0.94 (opt-in): the small model beside the main one
                if got is not None:
                    text, stop, usage = got
                    print(f"[strata] helper call: {helper} answered by the helper lane", flush=True)
                    events = helper_calls.text_events(svc.model_for(req), text, stop,
                                                      int(usage.get("prompt_tokens") or 1),
                                                      int(usage.get("completion_tokens") or 1))
            if events is not None:
                if not req.get("stream"):
                    return self._json(200, anthropic_collect(events))
                self._sse()
                for name, e in events:
                    self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                     json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
                return
            svc.load()
            req = svc.with_shared(req, "anthropic")
            messages, tools, kw, stx = anthropic_request(req, svc.anthropic_think_unasked)
            require_messages(messages)                # 0.95: as on chat
            req, kw = helper_calls.apply(helper, req, kw)
            self._no_local_images(messages)
            listed, tools = svc.split_tools(req.get("tool_choice"), tools)   # Anthropic's {"type": "none"}: no calls
            check_named_tool(req.get("tool_choice"), tools, req.get("tools"))
            force = forced_call(req.get("tool_choice"), tools)        # "any" / {"type": "tool", "name": N}
            # C4: output_config.format (JSON schema): prompt + validate, as response_format on chat
            try:
                messages, validator = prepare_format(anthropic_format(req), messages,
                                                     with_tools=svc.format_with_tools(listed, tools),
                                                     position=svc.format_instruction)
            except ValueError as e:
                raise ValueError(str(e).replace("response_format", "output_config.format")) from None
            strict = strict_tool_validators(req.get("tools") if tools else None)
            max_req = max_new = token_limit(req.get("max_tokens"), "max_tokens") or 0   # 0/-1: the rest of the context
            # 0.94 (serve/server_tools.py): the server tools this request declared run here, mid-answer
            runner = server_tools_api.Runner(stx, svc.server_tool_rounds) if stx.server and tools else None
            if runner is not None:                     # web fetch: only a URL the conversation already names
                stx.seen = "\n".join(str(m.get("content") or "") for m in messages)
            svc.reasoning_budget(req)                         # a bad value is a 400 before anything is sent
            stop_strings(req)                                 # ... and so is a bad stop / stop_sequences
            check_request_sampling(req)                       # ... and a sampling field of the wrong type
            bias_api.normalize(req.get("logit_bias"), len(getattr(svc.tok, "tokens", ())) or None)
            cancel = threading.Event()
            self._watch_client(cancel)                       # #430 #431 (#1999: before prepare, which can take long)
            try:
                ids, thinking, max_new = svc.prepare(messages, listed, kw, max_new, force=force, req=req, cancel=cancel)
            except ContextOverflow as e:                     # Anthropic's wording first: Claude Code compacts on it
                raise ValueError(e.anthropic_message()) from None
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            if validator is not None or strict:
                req = grammar_api.attach(req, anthropic_format(req), tools, req.get("tools"), "output_config.format")
            if validator is not None:
                req = penalty_api.json_answer(req)
            run = run_with_mcp(svc, runner, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                               runner.names(), force=force) if runner else None
            if strict:                                  # C4: strict tools checked, server tools or not
                run = strict_checked(run if run is not None else
                                     svc.run(ids, thinking, tools, max_new, req, cancel, force=force), strict)
            if isinstance(listed, server_tools_api.UncallableTools):
                run = svc.run(ids, thinking, None, max_new, req, cancel, no_calls=True)
            if runner is None:
                def start(ids, thinking, max_new):
                    if isinstance(listed, server_tools_api.UncallableTools):
                        return svc.run(ids, thinking, None, max_new, req, cancel, no_calls=True)
                    return strict_checked(svc.run(ids, thinking, tools, max_new, req, cancel, force=force,
                                                  declared_only=not strict), strict)
                retry = self._format_retry(validator, messages, listed, kw, max_req, req, cancel, ids, start)
                run = retry(run if run is not None else start(ids, thinking, max_new)) if retry else run
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel, force=force, run=run,
                                      server=stx)
            if validator is not None:
                events = structured_anthropic(events, validator)
            events = self._capture(events, "anthropic")
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            started, last = False, time.monotonic()
            try:
                for item in events:
                    if item is None and started and time.monotonic() - last >= ANTHROPIC_PING_S:
                        # C8: while a long prompt is read, Anthropic's own keep-alive - a ping event (the official
                        # API sends them; a client's idle watchdog may count events, not SSE comments)
                        item = ("ping", {"type": "ping"})
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        started, last = started or name == "message_start", time.monotonic()
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
                    if timing.ON and item is not None and item[0] == "content_block_delta":
                        timing.stamp("first sent")
            except OSError:
                self._note(outcome="disconnected")
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": died_message(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except StructuredOutputError as e:               # C4: the JSON answer or a strict call failed its check
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self._note(error=err["error"])
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # socketserver listens with a backlog of 5: a burst of 30-40 clients at once got "connection reset by peer" on the
    # first ones (measured on 4 x R9700, also with one request at a time); the requests wait in the server, not the kernel
    # (STRATA_HTTP_BACKLOG overrides it)
    request_queue_size = max(5, int(os.environ.get("STRATA_HTTP_BACKLOG") or 256))

    def server_bind(self):
        # http.server's own server_bind also asks socket.getfqdn(host) for a server_name nothing here reads; a PC whose
        # reverse lookup stalls (a dead DNS server, a broken resolver) waited that long before it listened
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        # a client that hangs up, or stops reading a stream (STREAM_WRITE_TIMEOUT_S), needs no stack trace
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            print("[strata] an error ended a request:\n" + quietlog.trace(sys.exc_info()[1]), file=sys.stderr, flush=True)

    def server_close(self):
        # the hardware sampler serve() started for this server stops with it (test isolation: every Service a test
        # started used to leave its sampler running, 21 of them after test_responses, which slowed test_parallel's timing)
        tel = getattr(getattr(self, "svc", None), "telemetry", None)
        if tel is not None and hasattr(tel, "close"):
            tel.close()
        super().server_close()


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux ends the engine mid-answer when memory runs out (issue #27) and Windows
    pages to disk; say so at start instead of after a lost answer."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(f"[strata] WARNING: RAM is tight - the model's experts take {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + ("Linux may stop the engine in the middle of an answer. " if os.name != "nt" else
                 "Windows will slow down (paging to disk). ")
              + "Close other programs, or run START-HERE --setup and pick a smaller size (Q2_0 / IQ2_XS).", flush=True)


def warn_budget_over_ram(args) -> str | None:
    """#1080: an explicit `--resident-budget-gib N` bigger than the RAM this PC has free (or than its total beside
    ~6 GB for everything else) pushes experts into swap or the file tier: decode that is "dead slow" until the number is
    removed.  A warning at start, never a refusal (recommend, never force).  -> the sentence printed, or None."""
    try:
        budget = float(args[list(args).index("--resident-budget-gib") + 1])
    except (ValueError, IndexError):
        return None
    try:
        import psutil
        vm = psutil.virtual_memory()
        total, free = vm.total / 2**30, vm.available / 2**30
    except Exception:  # noqa: BLE001 - psutil is optional here
        return None
    if budget <= free and budget <= total - 6:
        return None
    msg = (f"WARNING: the RAM budget for experts is {budget:g} GiB (--resident-budget-gib), but this PC has "
           f"{free:.0f} GiB free of {total:.0f} GiB: what does not fit goes to swap or is read from disk, which can make "
           "decoding very slow. Lower it (setup sizes it for this PC) or remove the argument to let the engine choose.")
    print("[strata] " + msg, flush=True)
    return msg


DESKTOP_FREE_MIB = 2048          # #560 #516: below this, an AMD card that also drives a Linux desktop can run out
DESKTOP_RESERVE_MIB = 3072       # what kept KDE/Wayland alive beside a full expert cache in both reports


def linux_desktop(env=None) -> bool:
    """A graphical session on Linux (Wayland or X): its compositor, browser and apps take VRAM after the model has."""
    env = os.environ if env is None else env
    return os.name != "nt" and sys.platform != "darwin" and bool(env.get("WAYLAND_DISPLAY") or env.get("DISPLAY"))


def desktop_vram_note(backend, vram_free_mib, args: list, desktop: bool) -> str:
    """#560 #516: on Linux, when the desktop needs VRAM the AMD card does not have, amdgpu moves GPU memory (the expert
    cache, ~24 GB) to system RAM, which the experts already fill - the OOM killer then ends the compositor.  The
    default reserve (700 MiB) is sized for a card without a desktop.  A recommendation, nothing changes: "" when it
    does not apply."""
    if backend != "hip" or not desktop or not isinstance(vram_free_mib, int) or vram_free_mib >= DESKTOP_FREE_MIB:
        return ""
    try:
        reserve = int(args[args.index("--vram-reserve-mib") + 1]) if "--vram-reserve-mib" in args else 700
    except (ValueError, IndexError):
        reserve = 700
    if reserve >= DESKTOP_RESERVE_MIB:
        return ""
    return (f"[strata] note: {vram_free_mib} MiB of VRAM free with the model loaded. If this AMD card also drives your "
            "desktop and the desktop or apps crash after the start (the driver moves the expert cache to RAM and "
            "the OOM killer ends the session), keep more VRAM free: ./setup.sh --vram-reserve-mib "
            f"{DESKTOP_RESERVE_MIB} (remembered; the expert cache gets "
            f"{(DESKTOP_RESERVE_MIB - reserve) / 1024:.1f} GB less, a few % of speed)")


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def host_name(value) -> str:
    """The name in a Host header (or an origin's host[:port]): "Example.com:8080" -> "example.com",
    "[::1]:8095" -> "::1"; "" when it is malformed."""
    v = (value or "").strip().lower()
    if v.startswith("["):
        name, sep, rest = v[1:].partition("]")
        return name if sep and (not rest or (rest[:1] == ":" and rest[1:].isdigit())) else ""
    if v.count(":") == 1:
        v, port = v.split(":")
        if not port.isdigit():
            return ""
    elif ":" in v:                                       # a bare IPv6 address (a config entry)
        return v
    v = v.rstrip(".")
    return v if v and all(c.isalnum() or c in "-._" for c in v) else ""


def _is_ip(name: str) -> bool:
    import ipaddress
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        return False


def _name_in(name: str, names) -> bool:
    """`name` is one of `names`, or below an entry that starts with a dot (".example.com")."""
    return name in names or any(n.startswith(".") and (name.endswith(n) or name == n[1:]) for n in names)


def allowed_hosts_of(value, env: str = "") -> list[str]:
    """The config's allowed_hosts (a name or a list) plus $STRATA_ALLOWED_HOSTS (comma-separated): host names, "*" or
    ".example.com" (it and every name below it).  A scheme, port or path is dropped ("https://a.example.com:8443/"
    -> "a.example.com"); a wrong entry stops the start (ValueError)."""
    items = [] if value in (None, "") else [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise ValueError("allowed_hosts: expected a host name or a list of them")
    out = []
    for raw in items + [x for x in env.split(",") if x.strip()]:
        x = raw.strip().lower()
        if x == "*":
            out.append(x)
            continue
        x = x.split("://", 1)[-1].split("/", 1)[0]
        dot = x.startswith(".")
        name = host_name(x[1:] if dot else x)
        if not name:
            raise ValueError(f"allowed_hosts: {raw!r} is not a host name like strata.example.com")
        out.append("." + name if dot else name)
    return list(dict.fromkeys(out))


def host_names_for(bind_host: str, allowed_hosts=(), trusted_origins=()) -> set[str]:
    """Every name this server answers to besides an IP address: localhost, the address it listens on, the config's
    allowed_hosts and trusted_origins' hosts, and - listening beyond this PC (0.0.0.0 or a LAN address) - this PC's
    name and LAN addresses (the LAN addresses matter for the Origin check, which takes no IP on trust)."""
    names = set(LOOPBACK_NAMES)
    bind = host_name(bind_host)
    if bind and bind not in ("0.0.0.0", "::"):
        names.add(bind)
    if bind not in LOOPBACK_NAMES:
        try:
            pc = socket.gethostname().lower()
            names.update((pc, pc + ".local"))
        except OSError:
            pass
        names.update(("host.docker.internal", *lan_addresses()))
    names.update(x for x in allowed_hosts if x != "*")
    names.update(filter(None, (host_name(o.split("://", 1)[-1]) for o in trusted_origins)))
    return names


def host_allowed(host, names, any_host=False) -> bool:
    """DNS rebinding: a web page of another site whose name its DNS points at 127.0.0.1 reaches this server as the
    same origin, so the browser lets it read every answer.  Its requests carry that site's name in Host, so only
    the names this server answers to pass.  An IP address passes (a page served from an IP is that IP's own page;
    rebinding needs a name), as does "*.localhost" (browsers never ask DNS for it) and a request without a Host
    header (HTTP/1.0 clients; browsers always send one)."""
    if any_host or not (host or "").strip():
        return True
    name = host_name(host)
    return bool(name) and (_is_ip(name) or name == "localhost" or name.endswith(".localhost")
                           or _name_in(name, names))


def this_pc_only(host) -> bool:
    """True when `host` is reachable from this PC alone: localhost or a loopback address (127.0.0.0/8, ::1)."""
    h = (host or "").strip().strip("[]").lower()
    if h in ("localhost", ""):
        return h == "localhost"
    try:
        import ipaddress
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False   # a name other than localhost may resolve anywhere


# 1.0: what an "inference_key" may reach besides the pages that need no key.  Everything else, routes added later too, is a
# 403 (Handler._authorized): settings, load and unload, the monitor, saved conversations, documents, pictures, voice.
INFERENCE_ROUTES = {
    "GET": re.compile(r"/v1/models|/models|(/v1)?/models/.+|/v1/codex/models\.json|/api/(version|tags|ps)"
                      r"|/v1/responses/[^/]+(/input_items)?"),              # (a stored response: of the same key only)
    "POST": re.compile(r"/v1/(chat/completions|completions|messages|messages/count_tokens|responses|responses/input_tokens)"
                       r"|/v1/responses/[^/]+/cancel|/api/(chat|generate|show)"),
    "DELETE": re.compile(r"/v1/responses/[^/]+")}


def inference_key_of(value, api_key) -> list[str]:
    """The inference-only keys ("inference_key" in the config, STRATA_INFERENCE_KEY), in api_key's forms.  ValueError when
    they would not limit anything: no full key beside them (then nobody needs a key), or one that is a full key too."""
    keys = key_list(api_key_of(value))
    if keys and not api_key:
        raise ValueError("an inference_key needs an api_key beside it: without one, anyone who reaches this server has "
                         "full control")
    if any(key_matches(k, api_key) or key_matches(k.encode().decode("latin-1"), api_key) for k in keys):
        raise ValueError("the inference_key is an api_key too, which has full control: use two different keys")
    return keys


def open_without_key(host, api_key, cfg, env) -> bool:
    """0.94: True = refuse to start.  Listening beyond this PC (0.0.0.0, a LAN address, a host name) with no API key
    let anyone on the network use the model and read its requests; it used to be only a warning.  "allow_no_key": true
    in the config, or STRATA_ALLOW_NO_KEY=1, keeps the old behaviour on a network the user trusts."""
    if api_key or this_pc_only(host):
        return False
    return not (cfg.get("allow_no_key") is True or str(env.get("STRATA_ALLOW_NO_KEY", "")).strip() == "1")


def key_list(value) -> list[str]:
    """#1344: the keys a server accepts.  --api-key / STRATA_API_KEY / "api_key" take llama.cpp's form, several keys
    separated by commas ("k1,k2"; spaces around each are dropped), or a list in the config ("api_key": ["k1", "k2"],
    the way to give a key that contains a comma).  A list is taken as it is."""
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value if str(k)]
    return [k.strip() for k in str(value).split(",") if k.strip()]


def api_key_of(value):
    """The key as a client can send it (#725).  An HTTP header loses the spaces and line ends around its value, so a
    key kept with them (a config file or an environment file with CRLF line ends, a quoted " key ") matched no
    request: every client got 401 with the right key.  A value that is only such characters raises ValueError, it
    never means "no key" (#213).  #1344: a config list of keys returns the list (each key stripped, none empty); a
    string stays a string (its commas separate keys, see key_list)."""
    if isinstance(value, (list, tuple)):
        keys = [str(k).strip() for k in value]
        if not keys or any(not k for k in keys):
            raise ValueError("an API key was given but it is empty")
        return keys
    key = "" if value is None else str(value)
    if key and not key_list(key):
        raise ValueError("an API key was given but it is empty")
    return key.strip()


def key_matches(given: str, key) -> bool:
    """given: a header's value as http.server read it, each byte one character.  A key with characters outside ASCII
    arrives as UTF-8 from most clients and as Latin-1 from some; the right key passes in both forms (#725: the
    bytes were re-encoded before, so a UTF-8 key never matched).  Constant-time (#213).  #1344: `key` may name several
    keys (see key_list); the given one must match any, and every key is compared whatever the outcome."""
    raw = given.encode("latin-1", "replace")
    ok = False
    for k in key_list(key):
        ok |= hmac.compare_digest(raw, k.encode())
        try:
            ok |= hmac.compare_digest(raw, k.encode("latin-1"))
        except UnicodeEncodeError:
            pass
    return ok


def origin_allowed(origin: str, host, names, origins=()) -> bool:
    """A browser page's Origin that may use the model without an API key: this server's own page (the Origin is the
    request's own Host), a page on one of the names this server answers to (any port), or an origin the config lists
    (trusted_origins, cors_origins).  Unlike the Host check no IP passes on trust: a page served from any other IP is
    another site.  "null" (a sandboxed frame, a file:// page) does not pass: any site can send it.  An origin of another
    scheme (chrome-extension://, moz-extension://, an Electron app's app://) does: no web site can send one."""
    origin = (origin or "").strip().rstrip("/")
    if origin in origins or "*" in origins:             # cors_origins ["*"]: the config lets every page in
        return True
    scheme, sep, rest = origin.lower().partition("://")
    if not sep or not scheme:
        return False
    if scheme not in ("http", "https"):
        return True
    if host and rest == host.strip().lower():
        return True
    name = host_name(rest)
    return bool(name) and (name in LOOPBACK_NAMES or name.endswith(".localhost") or _name_in(name, names))


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.svc = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def origins_of(value, key: str, wildcard: bool) -> list[str]:
    """#321: a config's origin list ("https://chat.example.com" or a list of them) - scheme://host[:port], no path;
    "*" only where `wildcard` allows it.  A wrong entry stops the start rather than opening less or more than meant."""
    if value is None or value == "" or value == []:
        return []
    items = [value] if isinstance(value, str) else value
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise SystemExit(f"[strata] {key}: expected an origin or a list of origins")
    out = []
    for x in items:
        x = x.strip().rstrip("/")
        if x == "*" and wildcard:
            out.append(x)
            continue
        scheme, sep, rest = x.partition("://")
        if scheme not in ("http", "https") or not sep or not rest or "/" in rest or "*" in rest:
            raise SystemExit(f"[strata] {key}: {x!r} is not an origin like https://chat.example.com"
                             + ("" if wildcard else " (no wildcards here)"))
        out.append(x)
    return out


SHARED_KEYS = ("reasoning_effort", "reasoning_budget_tokens", "temperature", "top_p", "top_k", "seed", "max_tokens",
               "experimental_speed_projection")


def clean_shared_defaults(d) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":
            if value not in ("none", "low", "medium", "high"):
                raise ValueError("reasoning_effort: none, low, medium or high")
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise ValueError("top_k: an integer 1..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "reasoning_budget_tokens":                 # #123: 0 means no budget, so 0 is allowed here
            if not number or value != int(value) or value < 0:
                raise ValueError("reasoning_budget_tokens: a whole number of tokens (0: no budget)")
            value = int(value)
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise ValueError("experimental_speed_projection: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p") else value
    return out


def split_joined_args(cfg: dict) -> None:
    """#2267: an engine option written as ONE element of the config's "args" - "--ple-io mmap" or "--ple-io=mmap" - reaches
    the engine as a single argument ("unknown argument: --ple-io mmap"; the usual form is two elements, "--ple-io",
    "mmap").  Recommend, never force: such an element is split into the flag and its value, and said at startup.  Only an
    element that starts with a flag name (--letters-digits-dashes) followed by a space or "=" is touched, and never one
    that sits in the value place of the flag before it."""
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    out, changed = [], []
    for a in args:
        m = re.match(r"^(--[A-Za-z0-9][A-Za-z0-9-]*)(?:\s+|=)(\S.*)$", a) if isinstance(a, str) else None
        prev = out[-1] if out else None
        in_value_place = isinstance(prev, str) and re.match(r"^--[A-Za-z0-9][A-Za-z0-9-]*$", prev) is not None
        if m is None or in_value_place:
            out.append(a)
            continue
        out += [m.group(1), m.group(2).strip()]
        changed.append(a)
    if changed:
        cfg["args"] = out
        print("[strata] the config's args hold " + ", ".join(repr(c) for c in changed) + " as one element each: split into the "
              'flag and its value (write them as two elements, e.g. "--ple-io", "mmap")', flush=True)


def read_config(path) -> dict:
    """The run config's JSON.  A mistake in it (a missing comma between two args, a trailing comma) is said with its
    place in the file instead of a traceback (#2267: editing "args" by hand is where it happens)."""
    text = Path(path).read_text(encoding="utf-8-sig")   # Notepad adds a BOM
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise SystemExit(f"[strata] {path} is not valid JSON: {e.msg} at line {e.lineno}, column {e.colno}. Check the commas "
                         'between the entries of "args" (each option and each value is its own quoted entry, e.g. '
                         '"--ple-io", "mmap",) and that no entry is followed by a comma at the end of a list.') from None


def lift_reasoning_effort_arg(cfg: dict) -> None:
    """#1641: "--reasoning-effort high" in a config's "args" is meant for the thinking level, which is not an engine
    option (the engine stopped at the unknown flag).  It is the config's "reasoning_effort" (none, low, medium or high:
    the level for requests that name none), so the flag is taken out of the engine's arguments and becomes that key
    unless the config already has one; said at startup."""
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    out, value, i = [], None, 0
    while i < len(args):
        a = args[i]
        if a == "--reasoning-effort" and i + 1 < len(args):
            value, i = args[i + 1], i + 2
        elif isinstance(a, str) and a.startswith("--reasoning-effort="):
            value, i = a.partition("=")[2], i + 1
        else:
            out.append(a)
            i += 1
    if value is None:
        return
    cfg["args"] = out
    if cfg.get("reasoning_effort") is None:
        cfg["reasoning_effort"] = value
    print("[strata] '--reasoning-effort' in the config's args is not an engine option: taken out of them. The thinking "
          "level is the config's 'reasoning_effort' key (outside 'args'); it is used as " +
          f"{cfg['reasoning_effort']!r}", flush=True)


# #1819: llama.cpp clients call the repetition penalty and its window repeat_penalty / repeat_last_n; they are the
# same settings as repetition_penalty / penalty_last_n (the /props answer already reports them under those names)
SAMPLING_ALIASES = {"repeat_penalty": "repetition_penalty", "repeat_last_n": "penalty_last_n"}


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty (also written repeat_penalty), frequency_penalty, penalty_last_n (also
    repeat_last_n), seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = {}
    block = dict(cfg.get("sampling") or {})
    for alias, canon in SAMPLING_ALIASES.items():      # #1819: llama.cpp's names for the same two fields
        if block.get(alias) is not None:
            if block.get(canon) is not None:
                raise SystemExit(f"[strata] config sampling: both {alias!r} and {canon!r} are set; they are the same "
                                 f"setting, keep one")
            block[canon] = block.pop(alias)
    for key, value in block.items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"[strata] config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[strata] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[strata] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise SystemExit(f"[strata] config sampling.top_k={value!r}: the sampled path takes an integer 1..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"[strata] config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"[strata] config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"[strata] config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < 0:
                raise SystemExit(f"[strata] config sampling.penalty_last_n={value!r}: expected a non-negative integer")
            out[key] = int(value)
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"[strata] config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise SystemExit(f"[strata] config sampling.experimental_speed_projection={value!r}: expected true or "
                                 "false (the default for requests that leave it out, when the engine has the vector)")
            out[key] = value
        else:
            print(f"[strata] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def start_replicas(cfg: dict, groups: list[list[int]], exe: str, effort_end: list[str], lazy: bool):
    """Opt-in data-parallel replicas (serve/replicas.py): one StrataEngine per card group, each with its own cards, log
    and CPU cores, started together; the ReplicaEngine in front spreads the requests."""
    from serve import replicas as rp
    n = len(groups)
    cpus = rp.cpu_sets(n, cfg.get("replica_cpus") is not False)
    print(f"[strata] {n} replicas on the cards {' | '.join(','.join(map(str, g)) for g in groups)}"
          f"{' (own CPU cores each)' if cpus else ''}: requests go to the least busy one, a conversation back to its own",
          flush=True)
    engines: list = [None] * n
    errors: list = []

    def one(i: int):
        rc = rp.replica_cfg(cfg, i, groups[i])
        try:
            engines[i] = StrataEngine(exe, engine_args(rc) + effort_end, cwd=rc.get("cwd"), log=rc.get("log"),
                                      env=child_env(rc), lazy=lazy, cpus=cpus[i] if cpus else None)
        except BaseException as e:        # noqa: BLE001
            errors.append((i, e))
    rc0 = rp.replica_cfg(cfg, 0, groups[0])
    warn_budget_over_ram(engine_args(rc0) if "args" in rc0 else [])
    if os.environ.get("STRATA_REPLICA_START", "") == "serial":
        for i in range(n):
            one(i)
    else:
        ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if errors:
        for e in engines:
            if e is not None:
                try:
                    e.close()
                except Exception:        # noqa: BLE001
                    pass
        i, e = errors[0]
        raise SystemExit(f"[strata] replica {i} did not start: {e}")
    load = int(cfg.get("replica_load_tokens") or rp.LOAD_TOKENS)
    return rp.ReplicaEngine(engines, load_tokens=load)


def check_request_sampling(req) -> None:
    """A request's sampling field of the wrong JSON type ("temperature": "0.7", "top_k": 40.0, "seed": true) is a 400
    that names the field, as the same value is through POST /settings or the run config.  Unchecked, the value
    replaced the configured default in run()'s merge and sampling_keys dropped it, so the reply was greedy.  Only
    types are checked: a number (int or float, never bool) for temperature, top_p, min_p and the three penalties; an
    integer (never bool or float) for top_k, penalty_last_n and seed.  Ranges behave as before (a temperature <= 0 is
    greedy, top_k 0 or above 64 is clamped, a seed <= 0 is unset), and an absent or null field is not checked."""
    penalty_api.clean(req)
    if isinstance(req, dict) and not isinstance(req.get("answer_loop_stop"), (bool, type(None))):
        raise ValueError("answer_loop_stop: true or false")
    if isinstance(req, dict):      # #1819: llama.cpp's names; the OpenAI-style field wins when both are sent
        if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
            req["repetition_penalty"] = req["repeat_penalty"]
        rl = req.get("repeat_last_n")
        if req.get("penalty_last_n") is None and isinstance(rl, int) and not isinstance(rl, bool) and rl > 0:
            req["penalty_last_n"] = rl      # 0 and -1 (off / the whole context) keep the engine's default window
    for key, integer in (("temperature", False), ("top_p", False), ("min_p", False), ("presence_penalty", False),
                         ("frequency_penalty", False), ("repetition_penalty", False), ("top_k", True),
                         ("penalty_last_n", True), ("seed", True)):
        value = (req or {}).get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.strip():      # some clients send numbers as strings: read and used
            try:
                num = float(value)
                num = int(num) if integer and num == int(num) else (num if not integer else None)
                if integer and num is None:
                    raise ValueError
                if not integer and re.fullmatch(r"\s*[+-]?\d+\s*", value):
                    num = int(value)
            except (ValueError, OverflowError):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}") from None
            if num != num or num in (float("inf"), float("-inf")):
                raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")
            req[key] = value = num
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise ValueError(f"{key}: {'an integer' if integer else 'a number'}")
        # JSON has no NaN or infinity, but Python reads them; a longer integer has no float (a 64-bit seed passes)
        if value.bit_length() > 64 if isinstance(value, int) else not math.isfinite(value):
            raise ValueError(f"{key}: out of range")


# the API's model name per model family (the GGUF architecture, "arch" in the config) when the config names none
FAMILY_MODEL_NAMES = {"qwen4exp": "qwen3.8-flash-next", "qwen35moe": "qwen3.6-35b-a3b"}


def default_model_name(cfg: dict) -> str:
    """The config's "model_name", else its family's name ("arch": qwen4exp, qwen35moe), else Flash-Next's."""
    return cfg.get("model_name") or FAMILY_MODEL_NAMES.get(cfg.get("arch") or "qwen4exp", "qwen3.8-flash-next")


def main() -> int:
    """The server.  While it runs its console output goes through a queue (serve/console_out.py): a console window in
    QuickEdit selection (a click into it) blocked every print(), and with it the thread that held the engine's turn."""
    from serve import console_out
    with console_out.decoupled():
        return _main()


def _main() -> int:
    quietlog.install()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "strata"], default="mock")
    ap.add_argument("--config", help="strata engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); also $STRATA_API_KEY. "
                         "Several keys: separate them with commas (key1,key2), as llama.cpp does")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--lazy", action="store_true", help="start the API unloaded (the engine and the vision encoder start with the first request)")
    ap.add_argument("--background-load", action="store_true",
                    help="answer at once and load the model in the background: with --open the chat page opens "
                         "right away and shows the start's steps (a failed start still ends the server with code 1)")
    ap.add_argument("--mock-load-s", type=float, default=None, metavar="SECONDS",
                    help="--engine mock only: the mock can be paused and resumed and takes this long to load "
                         "(the web page's loading screen and Pause button without a GPU)")
    ap.add_argument("--api-monitor", action="store_true",
                    help="the API request monitor at /api-monitor: keeps the last 100 requests' prompts and answers in "
                         "memory (also \"api_monitor\": true in the config; off by default)")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help="unload the model after this many seconds without requests, so other programs (games, other "
                         "model servers) can use the VRAM; the next request loads it again (also \"idle_unload_s\" "
                         "in the config; default: never)")
    ap.add_argument("--min-free-vram-mib", type=int, default=None,
                    help="load an unloaded model only when this much VRAM is free, else answer 503 (also "
                         "\"min_free_vram_mib\" in the config; default: always load)")
    ap.add_argument("--before-load", help="a command run before the model is loaded again (e.g. to unload another "
                                          "server's model; also \"before_load\" in the config, a string or a list)")
    ap.add_argument("--slot-save-path", default=None, metavar="DIR",
                    help="enable POST /slots/0?action=save|restore {\"filename\": NAME} (llama-server's API): the "
                         "conversation the engine holds, to or from DIR/NAME (also \"slot_save_path\" in the config)")
    ap.add_argument("--replicas", type=int, default=None, metavar="N",
                    help="data-parallel replicas (opt-in): cut the \"gpu\" list into N equal groups and run one engine on "
                         "each, requests spread over them (also \"replicas\" in the config: a number, or "
                         "[{\"gpus\": [0, 1]}, {\"gpus\": [2, 3]}])")
    a = ap.parse_args()
    cfg = read_config(a.config) if a.config else {}
    split_joined_args(cfg)
    lift_reasoning_effort_arg(cfg)
    if a.replicas is not None:
        cfg["replicas"] = a.replicas
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError as e:
        ap.error(listen_problem(a.host, a.port, e))
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    tpath = Path(a.tokenizer)
    if not (tpath / "vocab.json").exists() and (tpath / "tokenizer" / "vocab.json").exists():
        tpath = tpath / "tokenizer"    # the HF repos ship the files in tokenizer/ (Xolotl #14): point there, not one up
        print(f"tokenizer: using {tpath}", file=sys.stderr)
    if a.engine == "strata" and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing: {tpath} must directly hold vocab.json, merges.txt and "
                 f"token_type.json (point the config's \"tokenizer\" at the folder that has them); run setup again")
    if (tpath / "vocab.json").exists():
        import strata_tokenizer as ST
        vocab = json.loads((tpath / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for t, i in vocab.items():
            tokens[i] = t
        merges = (tpath / "merges.txt").read_text(encoding="utf-8").split("\n")
        types = json.loads((tpath / "token_type.json").read_text())
        tok = ST.Tokenizer(tokens, merges, types)
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    if a.engine == "strata":
        if not cfg:
            ap.error("--engine strata needs --config")
        vision = None
        picture_files.sweep_soon()                      # what closed windows and crashes left in the temp folder
        env = child_env(cfg)
        sampling_defaults = sampling_defaults_from_config(cfg)
        penalty_api.configure(cfg)
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[strata] sampling defaults from the config: {pretty}", flush=True)
        lazy = a.lazy or a.background_load or cfg.get("lazy_load") is True
        if cfg.get("vision"):
            elastic = cfg["vision"].get("elastic") is True and cfg.get("vram_elastic") is True
            print("the vision encoder starts with the first picture (elastic) ..." if elastic else
                  "loading the vision encoder ..." if not lazy else
                  "vision encoder unloaded; it starts with the model ...", flush=True)
            # relative paths are the config's cwd's, as for the engine below
            vcfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                        if k in ("exe", "mmproj", "model") and isinstance(v, str) and not os.path.isabs(v) else v)
                    for k, v in cfg["vision"].items()}
            if vcfg.get("elastic") is True and cfg.get("vram_elastic") is not True:
                print('[strata] the vision section\'s "elastic" needs "vram_elastic": true (the expert cache gives the '
                      "encoder its VRAM): the encoder starts with the model instead", flush=True)
                vcfg["elastic"] = False
            vision = Vision(vcfg, log=open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None,
                            env=vision_env(cfg, env), lazy=lazy)
            picture_files.on_window_close(vision.window_closed)
        print("model unloaded; the first request loads it ..." if lazy and not a.background_load else
              "loading the model (the first start takes a minute or two) ...", flush=True)
        warn_budget_over_ram(engine_args(cfg) if "args" in cfg else [])      # #1080
        if layer_split_of(cfg):
            try:
                split = layer_split_value(cfg)          # #644: before the (minutes-long) start
            except ValueError as e:
                raise SystemExit(f"[strata] config {e}")
            print(f"[strata] layer split across GPUs {gpu_list(cfg)} ({split})", flush=True)
        elif len(gpu_list(cfg)) > 1:
            print(f"[strata] GPUs {gpu_list(cfg)}: the later card(s) serve as the peer expert tier (--peer-device)",
                  flush=True)
        # a relative "exe" is the config's cwd's: Windows' CreateProcess resolves "engine/strata.exe" against nothing
        # it is told about (WinError 2), so it is made absolute here
        exe = cfg["exe"] if os.path.isabs(cfg["exe"]) else os.path.abspath(os.path.join(cfg.get("cwd") or ".", cfg["exe"]))
        try:
            silence = engine_silence_s(cfg)             # #481: checked before the (minutes-long) start
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        try:
            effort_end = effort_end_args(cfg, exe, tok)  # #458
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        from serve import replicas as rp
        try:
            groups = rp.gpu_groups(cfg)
        except rp.ReplicaConfigError as e:
            raise SystemExit(f"[strata] config {e}")
        if groups:
            engine = start_replicas(cfg, groups, exe, effort_end or [], lazy)
        else:
            engine = StrataEngine(exe, engine_args(cfg) + (effort_end or []), cwd=cfg.get("cwd"), log=cfg.get("log"),
                                  env=env, lazy=lazy)
        engine.silence_s = silence                      # an attribute of its own: restart() keeps it

        def engine_notes(engine=engine, groups=groups):
            warn_tight_ram(engine.info.get("arena_mib"))
            note = desktop_vram_note(cfg.get("backend"), engine.info.get("vram_free_mib"), engine.spawn[1],
                                     linux_desktop()) if not groups else None
            if note:                                    # #560 #516: before --open starts a browser on that card
                print(note, flush=True)
        if not a.background_load:
            engine_notes()
    else:
        effort_end = None
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."]), None, {}
        if a.mock_load_s is not None:                   # the loading screen and Pause button, without a GPU
            engine = loadstate.LoadingMock(engine, a.mock_load_s, start_loaded=not a.background_load)
    # the model's own chat template (exported with its tokenizer), else the original model's
    tpl = tpath / "chat_template.jinja"
    svc = Service(engine, tok, ChatTemplate(tpl if tpl.exists() else ROOT / "serve/chat_template.jinja"),
                  model_name=default_model_name(cfg), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or cfg.get("fit_max_tokens") is True)
    svc.reasoning_close_retry = cfg.get("reasoning_close_retry") is True    # #1053: opt-in, off by default
    if not isinstance(cfg.get("structured_output_retry", False), bool):
        raise SystemExit("[strata] config \"structured_output_retry\" must be true or false, not "
                         f"{cfg['structured_output_retry']!r}")
    svc.structured_retry = cfg.get("structured_output_retry") is True       # opt-in, off by default
    svc.turn_s = seconds_setting(cfg, "turn_seconds", TURN_SECONDS)
    svc.queue_limit = queue_limit_setting(cfg)
    if svc.turn_s and not getattr(engine, "batch", 0):
        print(f"[strata] several users take turns of about {svc.turn_s:g} s of writing or more (turn_seconds in the config; "
              "0 = one whole answer after the other)", flush=True)
    # the name the dashboard shows beside the model id, e.g. "DeepSeek-V4.1-Flash-1017 · dsx 2-bit" (optional)
    vm = cfg.get("vision_missing")
    svc.vision_missing = vm if isinstance(vm, str) else ""
    dn = cfg.get("display_name")
    svc.display_name = dn.strip() if isinstance(dn, str) and dn.strip() else None
    if cfg.get("images"):                               # image generation (serve/images.py), set up by setup --images
        icfg = {k: (os.path.abspath(os.path.join(cfg.get("cwd") or ".", v))
                    if k in ("exe", "diffusion_model", "vae", "llm", "out_dir") and isinstance(v, str)
                    and not os.path.isabs(v) else v)
                for k, v in cfg["images"].items()}
        try:
            svc.images = images_api.ImageGen(icfg, log=open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None)
        except ValueError as e:
            raise SystemExit(f"[strata] config: {e}")
        gone = svc.images.missing()
        if gone:
            print(f"[strata] image generation: missing {', '.join(gone)} - requests fail until setup --images has run "
                  "again", flush=True)
        print(f"[strata] image generation: {svc.images.model} {icfg.get('quant') or ''} on "
              f"{icfg.get('backend') or '?'} (POST /v1/images/generations; GPU policy {svc.images.policy})", flush=True)
    if cfg.get("prevent_sleep") is not None and not isinstance(cfg["prevent_sleep"], bool):
        raise SystemExit(f"[strata] config \"prevent_sleep\" must be true or false, not {cfg['prevent_sleep']!r}")
    from serve.keepawake import KeepAwake
    svc.keep_awake = KeepAwake.create(cfg.get("prevent_sleep") is True)      # #1727: opt-in, Windows only
    if cfg.get("reasoning_effort") is not None:         # #1641: the thinking level of requests that name none
        try:
            svc.config_effort = clean_shared_defaults({"reasoning_effort": cfg["reasoning_effort"]}).get("reasoning_effort")
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        if svc.config_effort:
            print(f"[strata] thinking level: {svc.config_effort} (reasoning_effort in the config; a request, or the "
                  "Chat settings shared with other apps, can set its own)", flush=True)
    svc.codex_thread_titles = cfg.get("codex_thread_titles") is True    # #923: opt-in, off by default
    rr = cfg.get("restore_reasoning", True)             # serve/reasoning_memory.py (on unless turned off)
    if not isinstance(rr, bool):
        raise SystemExit(f"[strata] config \"restore_reasoning\" must be true or false, not {rr!r}")
    svc.reasoning_memory.on = rr
    svc.reasoning_memory.bind(cfg.get("model_key"))     # R-6: ds41_local.py's key of the loaded model (None: unkeyed)
    svc.codex_compaction_cache = cfg.get("codex_compaction_cache") is True   # #924: opt-in, off by default
    try:
        svc.set_aliases(cfg.get("aliases"))             # #297: other names the model answers to
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.aliases:
        print(f"[strata] model aliases: {', '.join(svc.aliases)}", flush=True)
    if ("STRATA_API_KEY" in os.environ and not os.environ["STRATA_API_KEY"].strip()) or             any(x == "--api-key" and i + 1 < len(sys.argv) and not sys.argv[i + 1].strip() or x.strip() == "--api-key="
                for i, x in enumerate(sys.argv)):
        # #213: an empty key would switch authentication off without a word
        print("[strata] an API key was given but it is empty: set a key, or leave --api-key / STRATA_API_KEY out",
              file=sys.stderr)
        return 2
    try:
        svc.api_key = api_key_of(a.api_key or cfg.get("api_key", ""))
    except ValueError as e:
        print(f'[strata] {e}: set a key, or leave --api-key / STRATA_API_KEY / "api_key" out', file=sys.stderr)
        return 2
    try:
        svc.inference_key = inference_key_of(os.environ.get("STRATA_INFERENCE_KEY", "").strip() or cfg.get("inference_key", ""),
                                             svc.api_key)
    except ValueError as e:
        print(f"[strata] {e}", file=sys.stderr)
        return 2
    if svc.inference_key:
        print(f"[strata] {len(svc.inference_key)} inference-only key(s): requests to the models, nothing else", flush=True)
    if not svc.api_key and "api_key" in cfg:             # #569: written, but empty: the server has none (a warning, not a stop)
        print("[strata] the api_key in the config is empty: this server has no API key (anyone who can reach it can "
              "use it); set one, or leave api_key out", file=sys.stderr, flush=True)
    if open_without_key(a.host, svc.api_key, cfg, os.environ):
        print(f"[strata] refusing to listen on {a.host} without an API key: anyone on your network could use the model "
              f"and read its requests.  Set \"api_key\" in the config (or STRATA_API_KEY), listen on 127.0.0.1, or - on "
              f"a network you trust - set \"allow_no_key\": true in the config (or STRATA_ALLOW_NO_KEY=1).",
              file=sys.stderr, flush=True)
        return 2
    Vision.local_files = this_pc_only(a.host) or cfg.get("image_local_files") is True
    svc.cors_origins = origins_of(cfg.get("cors_origins"), "cors_origins", wildcard=True)
    svc.trusted_origins = origins_of(cfg.get("trusted_origins"), "trusted_origins", wildcard=False)
    try:
        svc.allowed_hosts = allowed_hosts_of(cfg.get("allowed_hosts"), os.environ.get("STRATA_ALLOWED_HOSTS", ""))
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if svc.allowed_hosts:
        print("[strata] Host check off: any name reaches this server (allowed_hosts \"*\")" if "*" in svc.allowed_hosts
              else f"[strata] also answers to the host names {', '.join(svc.allowed_hosts)} (allowed_hosts)", flush=True)
    global LIVE_KNOBS
    LIVE_KNOBS = live_knobs(cfg, os.environ)
    if LIVE_KNOBS:
        print(f"[strata] live_engine_knobs: requests may change {', '.join(LIVE_KNOB_KEYS)} for every later request",
              flush=True)
    svc.api_monitor = a.api_monitor or cfg.get("api_monitor") is True
    if svc.api_monitor:
        print("[strata] API request monitor on (/api-monitor): the last 100 requests' prompts and answers are kept in "
              "memory" + ("" if svc.api_key else "; anyone who can reach this server can read them (no API key)"),
              flush=True)
    if svc.cors_origins:
        print(f"[strata] CORS on /v1/* for {', '.join(svc.cors_origins)}"
              + ("" if svc.api_key or "*" not in svc.cors_origins else
                 " - WARNING: any web page may use the model (no API key)"), flush=True)
    svc.idle_unload_s = a.idle_unload if a.idle_unload is not None else float(cfg.get("idle_unload_s") or 0)
    svc.min_free_vram_mib = a.min_free_vram_mib if a.min_free_vram_mib is not None else \
        int(cfg.get("min_free_vram_mib") or 0)
    svc.before_load = a.before_load or cfg.get("before_load") or None
    try:
        svc.before_load_timeout_s = float(cfg.get("before_load_timeout_s") or svc.before_load_timeout_s)
    except (TypeError, ValueError):
        print("[strata] \"before_load_timeout_s\" in the config is not a number; using "
              f"{svc.before_load_timeout_s:g} s", flush=True)
    svc.before_load_ignore_failure = cfg.get("before_load_ignore_failure") is True
    svc.before_load_strict = cfg.get("before_load_strict") is True
    # --slot-save-path is relative to the working directory the server was started in; the config's slot_save_path
    # to the config's "cwd" (the engine's folder) when it has one.  Either way the engine gets an absolute path.
    if a.slot_save_path or cfg.get("slot_save_path"):
        try:
            svc.slot_save_path = slot_save_dir(a.slot_save_path) if a.slot_save_path else \
                slot_save_dir(cfg["slot_save_path"], cfg.get("cwd"))
        except (ValueError, OSError) as e:
            raise SystemExit(f"[strata] {e}")
        print(f"[strata] slot save/restore on: {svc.slot_save_path} (session files are kept until deleted: "
              "about 1.2 GB per 63K-token conversation; restore only files this server wrote)", flush=True)
    mode = str(cfg.get("anthropic_thinking") or "model")   # #278: "on_request" = only when the request asks
    if mode not in ("model", "on_request"):
        raise SystemExit(f"[strata] config anthropic_thinking must be \"model\" or \"on_request\", not {mode!r}")
    svc.anthropic_think_unasked = mode == "model"
    hc = cfg.get("claude_code_helpers", True)           # 0.94: serve/helpers.py (on unless turned off)
    if not isinstance(hc, bool):
        raise SystemExit(f"[strata] config \"claude_code_helpers\" must be true or false, not {hc!r}")
    svc.helper_calls = hc
    try:                                                # 0.94: serve/loop_guard.py (on unless turned off)
        svc.loop_guard_repeats = loop_guard.setting(cfg.get("loop_guard"))
        svc.loop_guard_window = loop_guard.window_setting(cfg.get("loop_guard"))
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}") from None
    tm = cfg.get("timing", False)                       # 0.94 (opt-in): serve/timing.py, also STRATA_TIMING=1
    if not isinstance(tm, bool):
        raise SystemExit(f"[strata] config \"timing\" must be true or false, not {tm!r}")
    if tm:
        timing.ON = True
    if timing.ON:
        print("[strata] timing on: one line per request with the ms between its steps (serve/timing.py)", flush=True)
    rsd =cfg.get("responses_store_default", False)     # 0.94: store a response that does not say (OpenAI's default)
    if not isinstance(rsd, bool):
        raise SystemExit(f"[strata] config \"responses_store_default\" must be true or false, not {rsd!r}")
    svc.responses_store_default = rsd
    ts = cfg.get("tool_search", "on")                   # 0.94: serve/toolsearch.py ("off": deferred tools listed as before)
    if ts not in ("on", "off"):
        raise SystemExit(f"[strata] config \"tool_search\" must be \"on\" or \"off\", not {ts!r}")
    server_tools_api.TOOL_SEARCH = ts == "on"
    # opt-in: tool_choice "none" keeps the tools in the prompt (Service.split_tools); STRATA_TOOL_CHOICE_NONE wins
    tcn = os.environ.get("STRATA_TOOL_CHOICE_NONE", "").strip() or cfg.get("tool_choice_none", "drop")
    if tcn not in ("drop", "keep"):
        raise SystemExit(f"[strata] config \"tool_choice_none\" must be \"drop\" or \"keep\", not {tcn!r}")
    svc.tool_choice_none = tcn
    if tcn == "keep":
        print("[strata] tool_choice none keeps the tools in the prompt (tool_choice_none: keep)", flush=True)
    position = str(cfg.get("format_instruction") or "end")   # C4: "start" = in the first system message, as 0.93
    if position not in DIRECTIVE_POSITIONS:
        raise SystemExit(f"[strata] config format_instruction must be \"end\" or \"start\", not {position!r}")
    svc.format_instruction = position
    cbi = cfg.get("codex_base_instructions_file")         # /v1/codex/models.json: Codex's base instructions
    svc.codex_base_instructions_file = str(Path(cfg.get("cwd") or ".") / cbi) if isinstance(cbi, str) and cbi else None
    recovery =cfg.get("tool_call_recovery", False)     # opt-in: see OutputParser's recover
    if not isinstance(recovery, bool):
        raise SystemExit(f"[strata] config \"tool_call_recovery\" must be true or false, not {recovery!r}")
    svc.tool_call_recovery = recovery
    svc.undeclared_tool_calls = undeclared_tool_calls_setting(cfg)
    etu = cfg.get("env_to_user", False)                # opt-in: see frontend._env_to_user
    if not isinstance(etu, bool):
        raise SystemExit(f"[strata] config \"env_to_user\" must be true or false, not {etu!r}")
    import serve.frontend as _frontend
    _frontend.ENV_TO_USER = etu
    inl = cfg.get("inline_system", False)               # opt-in (#110): mid-conversation system messages stay system
    if not isinstance(inl, bool):
        raise SystemExit(f"[strata] config \"inline_system\" must be true or false, not {inl!r}")
    _frontend.LATE_SYSTEM_INLINE = inl
    rs = cfg.get("repeat_stop_tokens", REPEAT_STOP_TOKENS)   # #606: opt-out with 0
    if isinstance(rs, bool) or not isinstance(rs, int) or rs < 0:
        raise SystemExit(f"[strata] config \"repeat_stop_tokens\" must be a whole number >= 0 (0 = off), not {rs!r}")
    svc.repeat_stop_tokens = rs
    ls = cfg.get("loop_stop_repeats", LOOP_STOP_REPEATS)    # 11-15: a content loop; opt-in (8 suggested), 0 off
    if isinstance(ls, bool) or not isinstance(ls, int) or ls < 0 or ls == 1:
        raise SystemExit(f"[strata] config \"loop_stop_repeats\" must be 0 (off) or a whole number >= 2, not {ls!r}")
    svc.loop_stop_repeats = ls
    svc.answer_loop_stop = cfg.get("answer_loop_stop", False)
    if not isinstance(svc.answer_loop_stop, bool):
        raise SystemExit(f"[strata] config \"answer_loop_stop\" must be true or false, not {svc.answer_loop_stop!r}")
    dm = cfg.get("default_max_tokens", DEFAULT_MAX_TOKENS)  # 11-15: the cap without a request max_tokens; 0 = none
    if isinstance(dm, bool) or not isinstance(dm, int) or dm < 0:
        raise SystemExit(f"[strata] config \"default_max_tokens\" must be a whole number >= 0 (0 = the rest of the "
                         f"context), not {dm!r}")
    svc.default_max_tokens = dm
    svc.effort_end = bool(effort_end)                  # #458: "effort_position": "end" with an engine that has it
    if cfg.get("reasoning_budget_tokens") is not None:  # #123: a default thinking budget for every request
        try:
            svc.reasoning_budget_tokens = cfg["reasoning_budget_tokens"]
            budget = svc.reasoning_budget({})
        except ValueError as e:
            raise SystemExit(f"[strata] config {e}")
        if budget:
            print(f"[strata] thinking budget: {budget} tokens (reasoning_budget_tokens; a request can set its own)",
                  flush=True)
    svc.reasoning_loop_recovery = loop_recovery(cfg.get("reasoning_loop_recovery", False), svc.LOOP_RECOVERY)
    svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on (issue #51)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    if a.engine == "strata" and groups:                 # replicas: every card of every group
        svc.gpu_indices = [c for g in groups for c in g]
        svc.gpu_index = svc.gpu_indices[0]
    svc.backend = cfg.get("backend")                    # "hip": the AMD cards' readings come from sysfs (#301)
    if a.config:
        svc.config_path = a.config                      # #564: the web page's Settings view
    if a.config:                                        # how long the last start took (the loading screen's estimate)
        loadstate.last_start_path = str(Path(a.config).with_suffix("")) + ".last-start.json"
        lk = cfg.get("load_key") if isinstance(cfg.get("load_key"), str) else cfg.get("model_key")   # R-6: + drafter
        loadstate.model_key = lk if isinstance(lk, str) else None
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        try:
            svc.shared = clean_shared_defaults(json.loads(Path(svc.shared_path).read_text(encoding="utf-8")))
            if svc.shared:
                print("[strata] other apps use the Chat settings: " +
                      ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
        except (OSError, ValueError):
            svc.shared = {}
    for kind in ("embeddings", "rerank"):              # 0.94: serve/embeddings.py (off unless configured)
        if cfg.get(kind):
            try:
                svc.sidecars[kind] = embeddings_api.Sidecar(kind, cfg[kind], gpu_list(cfg) or [0])
            except (ValueError, TypeError) as e:
                raise SystemExit(f"[strata] config {kind}: {e}")
            side = svc.sidecars[kind]
            print(f"[strata] /v1/{kind}: {side.model} on {side.where()}, started with the first request", flush=True)
    if cfg.get("helper_lane"):                          # 0.94 (opt-in): Claude Code's titles on a small model
        lane_cfg = cfg["helper_lane"]
        try:
            side = embeddings_api.Sidecar("helper", lane_cfg, gpu_list(cfg) or [0])
            svc.helper_lane = helper_calls.HelperLane(side, lane_cfg.get("classes"),
                                                      int(lane_cfg.get("max_tokens", 512)))
        except (ValueError, TypeError) as e:
            raise SystemExit(f"[strata] config helper_lane: {e}")
        svc.sidecars["helper"] = side
        print(f"[strata] helper lane: {side.model} on {side.where()} answers Claude Code's "
              f"{', '.join(sorted(svc.helper_lane.classes))} calls (started with the first one)", flush=True)
    embeddings_api.start_idle_stop(svc.sidecars)
    try:                                                # 0.94: serve/websearch.py (off unless configured)
        websearch.configure(cfg.get("web_tools"), public_url=public_url, public_peer=public_peer, mcp_hub=hub)
    except ValueError as e:
        raise SystemExit(f"[strata] config {e}")
    if websearch.describe():
        print(f"[strata] web tools on: {websearch.describe()} (queries leave this PC; see docs/DETAILS.md)",
              flush=True)
    if hub is not None:
        import atexit
        svc.mcp = hub
        print(f"[strata] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    httpd = serve(svc, host=a.host, port=a.port)
    svc.start_idle_unload()
    # opt-in: unload when another program (a game) takes the graphics card while this server is idle (autopause.py)
    try:
        svc.auto_pause_mib = max(0, int(cfg.get("auto_pause_mib") or 0))
    except (TypeError, ValueError):
        raise SystemExit(f"[strata] config \"auto_pause_mib\" must be a number of MiB, not {cfg.get('auto_pause_mib')!r}")
    from serve import autopause
    autopause.start(svc)
    if svc.auto_pause_mib:
        print(f"[strata] auto-pause: the model unloads when another program takes the graphics card while it is idle "
              f"({svc.auto_pause_mib} MiB or a steady load)", flush=True)
    if cfg.get("vision") and cfg["vision"].get("lazy"):    # local: lazy vision
        svc.start_lazy_vision(lazy_vision_reserve(cfg), float(cfg["vision"].get("lazy_idle_s", 300)))
    voice_cfg = cfg.get("voice") or {}                     # local: the voice sidecar (ASR/TTS)
    if voice_cfg:
        servers = {kind: VoiceServer(kind, voice_cfg[kind]) for kind in ("asr", "tts")
                   if isinstance(voice_cfg.get(kind), dict) and voice_cfg[kind].get("cmd")}
        svc.voice_servers = servers
        if servers:
            start_lazy_voice(svc, servers, float(voice_cfg.get("lazy_idle_s", 120)))
    svc.start_vision_idle()
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host

    def say_ready():
        print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, Anthropic: /v1/messages, "
              f"context {engine.max_context} tokens{', images on' if vision else ''}"
              f"{', API key required' if svc.api_key else ''})", flush=True)
        print(f"       open http://{here}:{a.port}/ in a browser to chat; close this window to stop the model",
              flush=True)
    if a.background_load:
        print(f"[strata] the chat page is open at http://{here}:{a.port}/ - it shows the start; the model loads now "
              "(1-3 minutes) ...", flush=True)
        start_in_background(svc, say_ready, engine_notes if a.engine == "strata" else None)
    else:
        say_ready()
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/   (API: http://{ip}:{a.port}/v1)", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/", flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key; the web page asks for it)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Strata " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open and cfg.get("open_browser") is not False:   # #609: the config's "open_browser": false wins (an older
        import webbrowser                                  # run-<model>.bat still passes --open)
        webbrowser.open(f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}/")
    # #96: docker stop sends SIGTERM, which Python ignores by default, so the container's PID 1 would be killed after
    # the grace period with the engine still running. SIGTERM takes Ctrl+C's path below (QUIT to the engine).
    # SIGINT keeps Python's own handler, so Ctrl+C and a second Ctrl+C work as before.
    def on_sigterm(signum, frame):
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
    except (ValueError, OSError, AttributeError):         # not the main thread
        pass
    try:
        while True:
            time.sleep(1)                               # Windows never delivers Ctrl+C to an untimed Event.wait()
    except KeyboardInterrupt:
        print("\n[strata] stopping (Ctrl+C again to end the engine at once) ...", flush=True)
        closers = [httpd.shutdown, getattr(engine, "close", None), vision.shutdown if vision else None,
                   hub.close if hub is not None else None]
        # local: the voice sidecar's children too - without this a SIGTERM left the ASR/TTS server running
        # (and holding ~1.4 GiB of VRAM) after the server that started it was gone
        closers += [v.stop for v in svc.voice_servers.values()]
        closers += [s.stop for s in svc.sidecars.values()]          # 0.94: the embeddings / rerank servers
        closers.append(lambda: svc.response_jobs.close(timeout=2))  # 0.94: background responses are cancelled
        for close in filter(None, closers):
            try:
                close()
            except KeyboardInterrupt:                   # a second Ctrl+C: don't wait for the engine to free its memory
                if getattr(engine, "proc", None):
                    engine.proc.kill()
        try:
            from serve import cache_drop
            cache_drop.drop_after_exit(engine)           # opt-in (STRATA_DROP_CACHE_ON_EXIT=1), default unchanged
        except Exception as e:  # noqa: BLE001 - never block the exit
            print(f"[strata] could not release the model files' cache: {e}", flush=True)
        print("[strata] stopped", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
