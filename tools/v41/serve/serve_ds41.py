#!/usr/bin/env python3
"""Strata's API server (~/AI/Strata/serve/server.py: OpenAI + Anthropic endpoints, streaming, sessions, llama.cpp-style
metrics) in front of the DeepSeek-V4.1-Flash engine (`ds41_generate --serve`).  The server is Qwen3.8's; this shim
swaps in V4.1's pieces (same shape as ~/AI/Strata-GLM/tools/glm/serve/serve_glm.py):

- tokenizer: the GGUF's BPE (tokenizer dir from export_tokenizer.py) with llama.cpp's `joyai-llm` pre-split
  (Strata-DS4's strata_tokenizer.py; == HF tokenizers on 465,645 tokens)
- chat template: DeepSeek's own encoder (dsv41_encoding.encode_messages), not Jinja
- reasoning effort: V4.1's numeric 1-100 ("Reasoning Effort: N" system prefix).  Names as DwarfStar's server
  (antirez/ds4 ds4_server.c parse_reasoning_effort_name + ds4_deepseek41_reasoning_effort_text): high / xhigh = 75,
  max = 100, a number 1-100 as given, none / 0 = thinking off; low = 50 (DeepSeek's encoder), medium = 62
- end of turn: <｜end▁of▁sentence｜>
- tool calls: DSML (`<｜DSML｜ invoke name="X">` + `<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>`,
  note the LEADING SPACE in the tag names) parsed as DeepSeek's parse_tool_calls does; the `calls` wrapper is
  stripped from the stream.  A value may carry DwarfStar's escape of its own closing tag (ds4_tool_text.h): undone.

  serve_ds41.py --engine strata --config strata-ds41.json --port 8150
"""
import io
import json
import math
import os
import re
import sys
import threading
from array import array
if os.name == "nt":   # 0.95 (Niko1221/Strata 6f6099fe6): no _wmi (a 0xC0000005 crash on Python 3.12+), as serve/server.py
    sys.modules.setdefault("_wmi", None)
from pathlib import Path

HERE = Path(__file__).resolve().parent
V41 = HERE.parent
# xolotl: the server is THIS tree's serve/ (it used to import ~/AI/Strata's, a separate upstream checkout at 0.1.39)
STRATA = V41.parent.parent
sys.path.insert(0, str(STRATA))
sys.path.insert(0, str(STRATA / "tools"))
sys.path.insert(0, str(V41.parent))          # tools/: strata_tokenizer.py with the joyai-llm pre-split
sys.path.insert(0, str(V41))

import strata_tokenizer as ST  # noqa: E402
assert "joyai-llm" in getattr(ST, "PRE_PATTERNS", {}), ST.__file__
import dsv41_encoding as E  # noqa: E402
from serve import frontend as F  # noqa: E402
from serve import json_grammar as grammar_api  # noqa: E402
from serve import server as S  # noqa: E402

# ---- tokenizer: the server builds ST.Tokenizer(tokens, merges, types); give it V4.1's pre-split
_Tok = ST.Tokenizer


class Ds41Tokenizer(_Tok):
    def __init__(self, tokens, merges, token_types=None, pre="joyai-llm", **k):
        super().__init__(tokens, merges, token_types, pre="joyai-llm", **k)
        self._literal = {i: t.encode("utf-8") for t, i in self.special_tokens.items()}

    def token_bytes(self, i: int) -> bytes:
        # V4.1's special tokens (<｜User｜>, <｜end▁of▁sentence｜>, ...) are not in the byte alphabet: they decode to
        # their own text, as llama.cpp detokenizes control / user-defined tokens (Qwen's are ASCII, so never hit this)
        lit = self._literal.get(i)
        return lit if lit is not None else super().token_bytes(i)


ST.Tokenizer = Ds41Tokenizer

# ---- reasoning effort: client spellings -> template kwargs (reasoning_effort = an int 1-100, or thinking off)
EFFORT = {"none": 0, "off": 0, "disabled": 0, "false": 0, "minimal": 50, "low": 50, "medium": 62, "high": 75,
          "xhigh": 75, "max": 100, "maximum": 100, "ultra": 100}   # "ultra": DeepSeek's API name for its top level


def effort_kwargs(value) -> dict:
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key.isdigit() and 0 <= int(key) <= 100:
        level = int(key)
    elif key in EFFORT:
        level = EFFORT[key]
    else:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high, max or 1-100")
    return {"enable_thinking": False} if level == 0 else {"reasoning_effort": level}


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget: under 2K low, under 8K medium, else high (as the server's own)."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": 50 if n < 2048 else 62 if n < 8192 else 75}


for mod in (F, S):
    if hasattr(mod, "effort_kwargs"):
        mod.effort_kwargs = effort_kwargs
    if hasattr(mod, "budget_effort"):
        mod.budget_effort = budget_effort


def _level(effort):
    """Whatever reaches the template (ours, or the server's own names) -> 1..100, or None for the default (75)."""
    if effort is None or effort == "":
        return None
    if isinstance(effort, int):
        return max(1, min(100, effort))
    key = str(effort).strip().lower()
    if key.isdigit():
        return max(1, min(100, int(key)))
    return EFFORT.get(key) or None


# ---- chat template: DeepSeek's encoder
GEN_SUFFIXES = (E.ASSISTANT_SP_TOKEN + E.thinking_start_token, E.ASSISTANT_SP_TOKEN + E.thinking_end_token)


def _text(content):
    # "\n\n" between text items, as DeepSeek's encoder joins a list's text (11-15 sweep; frontend.TEXT_PART_SEP below)
    if content is None or isinstance(content, str):
        return content
    return "\n\n".join(p.get("text", "") for p in content
                       if isinstance(p, dict) and p.get("type") in ("text", "input_text", None))


F.TEXT_PART_SEP = "\n\n"     # the server's own joins (frontend._text_of, Anthropic text blocks) as the encoder joins


def to_encoder_messages(messages, tools):
    out = []
    for m in messages:
        m = dict(m)
        content = m.get("content")
        if isinstance(content, list) and any(p.get("type") in ("image", "image_url", "input_image")
                                              for p in content if isinstance(p, dict)):
            m["content"] = [{**p, "type": "image_url" if p.get("type") == "input_image" else
                            "text" if p.get("type") == "input_text" else p.get("type")}
                            for p in content if isinstance(p, dict)]
        else:
            m["content"] = _text(content)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict(c.get("function") or {})
                fn.setdefault("arguments", "{}")
                calls.append({"type": "function", "id": c.get("id"), "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    if tools:   # the server passes flat {"name", "description", "parameters"}; the encoder wants OpenAI's wrapper
        tools = [t if "function" in t else {"type": "function", "function": t} for t in tools]
        if out and out[0].get("role") == "system":
            out[0] = dict(out[0], tools=tools)
        else:
            out.insert(0, {"role": "system", "content": "", "tools": tools})
    return out


def _insert_turn(prompt, at: int, tag: str):
    """The assistant marker and a thinking tag at prompt[at], as the encoder writes them (tokens, not text)."""
    start = at + len(E.ASSISTANT_SP_TOKEN)
    end, spans = start + len(tag), prompt.special_spans
    return E._Prompt(prompt[:at] + E.ASSISTANT_SP_TOKEN + tag + prompt[at:],
                     tuple(s for s in spans if s[1] <= at) + ((at, start), (start, end)) +
                     tuple((a + end - at, b + end - at) for a, b in spans if a >= at))


class Ds41Template:
    """Stands in for F.ChatTemplate: render(messages, tools, add_generation_prompt, **kwargs) -> prompt text."""
    source = "{# DeepSeek-V4.1: rendered by serve_ds41.py with DeepSeek's encoder (dsv41_encoding.py) #}"

    def __init__(self, path=None):
        pass

    @property
    def caps(self):
        """The template's capabilities (/props: chat_template_caps).  Known, not probed: the server's probe looks for
        Qwen's <tool_call> text, so it said that DeepSeek's prompt has no tools.  supports_preserve_reasoning is
        llama.cpp's question - does a chat without tools keep its earlier turns' thinking: no (with tools it does)."""
        return {"supports_tools": True, "supports_tool_calls": True, "supports_system_role": True,
                "supports_parallel_tool_calls": True, "supports_preserve_reasoning": False}

    def render(self, messages, tools=None, add_generation_prompt=True, **kw):
        mode = "chat" if kw.get("enable_thinking") is False else "thinking"
        # the encoder writes the thinking of every turn when there are tools, else of those after the last user message:
        # there a turn with thinking only (cut off by max_tokens, or a client that sends the call as a message of its own)
        # stays.  Elsewhere it would be an answer with nothing in it, and is left out.
        shown = None if mode == "chat" else 0 if tools else 1 + max(
            (i for i, m in enumerate(messages) if m.get("role") == "user" or (m.get("role") == "system" and i)), default=-1)
        enc = to_encoder_messages(F.without_empty_turns(messages, shown), tools)
        # 11-15 (vllm#46256, found in spark-ds41f): a conversation that ENDS with an assistant message is a prefill -
        # Anthropic's assistant prefill, DeepSeek's API ("a trailing assistant message continues it"), an agent's
        # compaction call.  The encoder closed it with <｜end▁of▁sentence｜>, so the model was asked to write after
        # its own end of text.  DeepSeek's own wo_eos leaves it open: the reply continues the message.  Only for a
        # render that asks for a reply: a finished history (add_generation_prompt=False) keeps the end token, as the
        # reference template writes it (the server's effort_end then sees full != mine + suffix and renders full).
        prefill = add_generation_prompt and enc and enc[-1].get("role") == "assistant" and not enc[-1].get("tool_calls")
        if prefill:
            enc[-1] = {**enc[-1], "wo_eos": True}
        effort = _level(kw.get("reasoning_effort"))
        prompt = E.encode_messages(enc, thinking_mode=mode, reasoning_effort=effort)
        # vLLM #77450: DeepSeek's encoder starts no assistant turn after a LEADING system message - neither when it is
        # the only turn (the model went on with the system text) nor before an assistant message.  The tag is the one the
        # encoder writes after a user message there.
        if messages and enc[0].get("role") == "system" and (
                add_generation_prompt if len(enc) == 1 else enc[1].get("role") == "assistant"):
            head = prompt if len(enc) == 1 else E.encode_messages(enc[:1], thinking_mode=mode, reasoning_effort=effort)
            thinks = mode == "thinking" and (bool(tools) or E.find_last_user_index(enc) <= 0)
            prompt = _insert_turn(prompt, len(head), E.thinking_start_token if thinks else E.thinking_end_token)
        # 11-15 sweep (vLLM continue_final_message): a prefill that holds only reasoning continues the REASONING - the
        # encoder closes it ("<think>Let me</think>"), which asked for the answer instead
        if prefill and mode == "thinking" and not (enc[-1].get("content") or "").strip() \
                and (enc[-1].get("reasoning_content") or "").strip() and prompt.endswith(E.thinking_end_token):
            prompt = prompt[:-len(E.thinking_end_token)]
        if not add_generation_prompt:
            for s in GEN_SUFFIXES:
                if prompt.endswith(s):
                    return prompt[:-len(s)]
        return prompt


F.ChatTemplate = Ds41Template
S.ChatTemplate = Ds41Template

# ---- (STRATA_SHARED_PREFIX=1, the launcher's default; read by the engine too): each request names where its system + tools
# block ends (sys_end=), and the engine keeps a restore point there that other conversations with that block resume from
S.SHARED_PREFIX = (os.environ.get("STRATA_SHARED_PREFIX") or "").startswith("1")


def engine_env(argv, environ):
    """The environment as the engine will see it: the config's "env" (the launcher's own defaults are there) over ours."""
    env = dict(environ)
    try:
        with open(argv[argv.index("--config") + 1], encoding="utf-8-sig") as f:
            env.update({str(k): str(v) for k, v in (json.load(f).get("env") or {}).items()})
    except (ValueError, IndexError, OSError, AttributeError):
        pass   # no config, or one the server itself reports
    return env


def prompt_disk_needs_sys_end(argv, environ):
    """STRATA_PROMPT_DISK=<folder> (opt-in): the engine also keeps those restore points as files, and turns them on when
    STRATA_SHARED_PREFIX is unset (ds41_generate.cpp: a value other than 1 keeps them off) - so the requests must carry
    sys_end= then too."""
    env = engine_env(argv, environ)
    if not (env.get("STRATA_PROMPT_DISK") or "").strip(' \t\r\n"'):
        return False
    sp = env.get("STRATA_SHARED_PREFIX") or ""
    return not sp or sp.startswith("1")


if prompt_disk_needs_sys_end(sys.argv, os.environ):
    S.SHARED_PREFIX = True


# ---- 1.0: STRATA_COMMON_START=1 (off): programs that ask many things about one long text often send it in the user's message,
# where the system + tools block's restore point does not reach.  The last prompts' token ids are kept here, and the second
# request (=3: the third) that opens the same way and then differs names that place in sys_end=: the engine saves its restore
# point there while it reads (about 2 KB a token), and the next ones start from it.  The engine's pool keeps its limits (4
# points, 2 GiB, oldest out first).
def _common_start_at(v) -> int:
    v = (v or "").strip()
    return 0 if v in ("", "0") or not v.isdigit() else 3 if v == "3" else 2


COMMON_START = _common_start_at(engine_env(sys.argv, os.environ).get("STRATA_COMMON_START"))
COMMON_KEPT = 8            # prompts remembered (4 bytes a token)
COMMON_NEAR = 512          # two questions may open with the same words too: a place named this near before stays
COMMON_MIN_GAIN = 1024     # past the system + tools block's end, or that one stays


def _same_start(a, b) -> int:
    """how many leading ids two array("i") have in common"""
    lo, hi = 0, min(len(a), len(b)) + 1            # a[:lo] == b[:lo]; hi: too many
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


def _from_snapshot(old: int, same: int, now: int) -> bool:
    """whether the engine resumes a prompt of `now` tokens inside the snapshot of one of `old` tokens that shares its first
    `same`: at a multiple of 512, 128 tokens or more before the end (STRATA_ENC_BOUND), in the last 1,024 that the snapshot
    keeps (STRATA_SNAP_TAIL).  Every conversation that goes on does."""
    return min(same, now - 128) // 512 * 512 >= old - 1024


def _shared_start_ds41(self, ids, n, req):
    named = req.get("strata_prefix")               # the client's own mark (resolve_prefix made it {"tokens": N} or {})
    named = named.get("tokens") if isinstance(named, dict) else None
    if isinstance(named, int) and named > n:
        return named
    if not COMMON_START:
        return n
    now, eos = array("i", ids), self.tok.encode(E.eos_token, parse_special=True)[-1]
    with _common_lock:
        kept = self.__dict__.setdefault("_common_kept", [])          # [ids, the place named for it or 0], oldest first
        same = [_same_start(x, now) for x, _ in kept]
        i = max(range(len(kept)), key=lambda k: (same[k], k), default=-1)
        place = 0
        if i >= 0 and (same[i] in (len(now), len(kept[i][0])) or _from_snapshot(len(kept[i][0]), same[i], len(now))):
            if same[i] == len(now):
                place = kept[i][1]
            del kept[i]                                              # this prompt takes its place
        elif len(kept) >= COMMON_START - 1:
            c = sorted(same)[1 - COMMON_START]                       # what enough earlier requests share with this one
            # (an answer after it: a conversation again, one that lost an answer's thinking, say)
            if c >= n + COMMON_MIN_GAIN and eos not in now[c:]:
                place = max((m for s, (_, m) in zip(same, kept) if m and m <= s and 0 <= c - m < COMMON_NEAR), default=c)
        kept.append([now, place])
        del kept[:-COMMON_KEPT]
        if place and not self.__dict__.get("_common_said"):
            self._common_said = True
            print(f"[strata] STRATA_COMMON_START: in use: requests share their first {place} tokens (said once)", flush=True)
    return place or n


_common_lock = threading.Lock()
S.Service.shared_start = _shared_start_ds41

# ---- end of turn
S.IM_END = E.eos_token
_svc_init = S.Service.__init__


def _svc_init_ds41(self, engine, tokenizer, template, *a, **k):
    _svc_init(self, engine, tokenizer, template, *a, **k)
    # REPLACE, not add to: the server also encodes Qwen's "<|endoftext|>", which V4.1's vocabulary splits into plain
    # pieces ("<", "|", ...) - every DSML tag would then end the reply
    eos = tokenizer.encode(E.eos_token, parse_special=True)
    assert len(eos) == 1, eos
    self.stop_ids = set(eos)
    self.effort_end = False      # #458's tail-turn trick is Qwen text; V4.1's effort lives in the first system turn
    # 1.0: opt-in (STRATA_THINK_END_STOP=1): a second end-of-thinking token after the answer has started ends the reply
    # (server.think_end_ends_answer).  Off by default (unset or 0): the tag stays text, as before - an answer that writes
    # the tag unquoted ("The model emits </think> at the end.") would otherwise be cut, and our release routing showed
    # no leaked </think> in the bake-offs, so the guard is insurance only
    self.think_end_stops_answer = os.environ.get("STRATA_THINK_END_STOP", "0").strip() == "1"
    # 0.95: V4.1's turn, tool-call and DSML tokens (<｜User｜>, <｜Assistant｜>, ｜DSML｜, <dsml:, ...) are USER_DEFINED -
    # type 4, matched even without parse_special - so one written inside a message (a pasted transcript, a file an agent
    # reads, a tool result) became the real token: a forged turn or tool call.  Each gets a mark like the control tokens
    # (text inside a message, the template's own tokens unchanged).  The marks start above every mark in use; the image
    # placeholder's moves there too (its old fixed U+F0E20 was also a control token's mark).
    lit = dict(self.literals)
    base = max(map(ord, lit.values())) + 1
    lit[E.IMAGE_PLACEHOLDER] = chr(base)
    controls = set(getattr(tokenizer, "control_tokens", ()))
    extra = [t for t in getattr(tokenizer, "special_tokens", {}) if t not in controls and t not in lit]
    for k, t in enumerate(extra, 1):
        lit[t] = chr(base + k)
    self.literals = dict(sorted(lit.items(), key=lambda t: -len(t[0])))   # longest first, as the tokenizer matches


S.Service.__init__ = _svc_init_ds41

# ---- 1.0 (1214's encoding.py, DS discussion #36, Straydog 8126db4): every added token written inside a message is
# text - except the eight grounding markers (<｜ref｜>, <｜box｜>, <｜point｜>, <｜polygon｜> and their closings) in an
# ASSISTANT turn: its content, its reasoning and its calls' argument names and values (E._assistant_content), which
# the model writes and gets back.  The marks above made them text there too; here they go back to the markers.
GROUNDING = tuple(E._GROUNDING_TOKENS)
_mark_literals = S.mark_think_literals


def _unmark_deep(v, back):
    if isinstance(v, str):
        for mark, tag in back.items():
            v = v.replace(mark, tag)
        return v
    if isinstance(v, dict):
        return {_unmark_deep(k, back) if isinstance(k, str) else k: _unmark_deep(x, back) for k, x in v.items()}
    if isinstance(v, list):
        return [_unmark_deep(x, back) for x in v]
    return v


def _json_args(raw):
    """A call's arguments given as JSON text (once or twice encoded, as the encoder reads them) -> the object, so a
    marker written with JSON escapes (\\uff5c) is seen - and marked - like the same text written plainly."""
    v = raw
    for _ in range(2):
        if not isinstance(v, str):
            break
        try:
            v = json.loads(v)
        except ValueError:
            return raw
    return v if isinstance(v, dict) else raw


def _mark_literals_ds41(messages, tools, tags=F.LITERAL_TAGS):
    fixed = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function") if isinstance(c, dict) else None
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str) and "\\u" in fn["arguments"]:
                    c = {**c, "function": {**fn, "arguments": _json_args(fn["arguments"])}}
                calls.append(c)
            m = {**m, "tool_calls": calls}
        fixed.append(m)
    marked, marked_tools, changed = _mark_literals(fixed, tools, tags)
    back = {tags[g]: g for g in GROUNDING if g in tags}
    if not changed:
        return messages, tools, False          # nothing to mark (escaped or not): the same objects, as before
    if not back:
        return marked, marked_tools, changed
    out = []
    for m in marked:
        if isinstance(m, dict) and m.get("role") == "assistant":
            m = dict(m)
            for key in ("content", "reasoning_content"):
                if key in m:
                    m[key] = _unmark_deep(m[key], back)
            if isinstance(m.get("tool_calls"), list):
                # only a call that had arguments gets them back: a missing key would otherwise render as a parameter
                m["tool_calls"] = [{**c, "function": {**c["function"], "arguments":
                                                      _unmark_deep(c["function"]["arguments"], back)}}
                                   if isinstance(c, dict) and isinstance(c.get("function"), dict)
                                   and "arguments" in c["function"] else c
                                   for c in m["tool_calls"]]
        out.append(m)
    return out, marked_tools, changed


S.mark_think_literals = _mark_literals_ds41


# ---- the dashboard's routing note (Service.mode_note): the config's decode biases until a request names its own
def _config_routing():
    """(route_bias, route_bias_file, protect, pool) from the --config the server was started with; the engine's
    defaults (1.0 / 0.6, no smart router) for what it doesn't set."""
    try:
        cfg = json.load(open(sys.argv[sys.argv.index("--config") + 1], encoding="utf-8"))
    except (ValueError, IndexError, OSError):
        return 1.0, 0.6, 0, 0
    args, env = [str(x) for x in cfg.get("args", [])], cfg.get("env") or {}
    def flag(name, dflt):
        try:
            return float(args[args.index(name) + 1])
        except (ValueError, IndexError):
            return dflt
    def rank(name):
        try:
            return max(0, int(env.get(name, 0)))
        except (TypeError, ValueError):
            return 0
    return flag("--route-bias", 1.0), flag("--route-bias-file", 0.6), rank("STRATA_RB_PROTECT"), rank("STRATA_RB_POOL")


_ROUTING = _config_routing()


def _routing_note(rb, rbf, protect, pool):
    if protect or pool:
        return f"smart routing (top {protect}, pool {pool}, {rb:g} / {rbf:g})"
    if rb == 0 and rbf == 0:
        return "exact routing"
    for name, (a, b) in (("light", (0.25, 0.15)), ("fast", (0.5, 0.3))):
        if abs(rb - a) < 1e-9 and abs(rbf - b) < 1e-9:
            return f"{name} routing ({rb:g} / {rbf:g})"
    return f"route bias {rb:g} / {rbf:g}"


_svc_init_routing = S.Service.__init__


def _svc_init_note(self, *a, **k):
    _svc_init_routing(self, *a, **k)
    self.mode_note = _routing_note(*_ROUTING)


S.Service.__init__ = _svc_init_note


def _expand_images_ds41(self, ids, encoded):
    marker = self.tok.encode(E.IMAGE_PLACEHOLDER, parse_special=True)
    if len(marker) != 1:
        raise ValueError("the tokenizer must encode the image marker as one token")
    out, k = [], 0
    for token in ids:
        if token == marker[0]:
            if k == len(encoded):
                raise ValueError("the prompt and its images do not match")
            out.extend([token] * encoded[k][1])
            k += 1
        else:
            out.append(token)
    if k != len(encoded):
        raise ValueError("the prompt and its images do not match")
    return out


S.Service.expand_image_tokens = _expand_images_ds41
_Vision = S.Vision
DETAIL_LOW_TOKENS = 256
IMAGE_TOKENS, IMAGE_MIN_PIXELS, IMAGE_PATCH, IMAGE_CELL = 1024, 295936, 14, 42   # V4.1's vision_config (cell: 3 patches)


def image_tokens(width: int, height: int, most: int = IMAGE_TOKENS) -> int:
    """The prompt tokens of a picture: vision/deepseek/image_processor.py's plan_image_grid and num_image_tokens (that
    file needs PyTorch, which the server does not load)."""
    if 0 < width * height < IMAGE_MIN_PIXELS:
        ratio = (IMAGE_MIN_PIXELS / (width * height)) ** 0.5
        width, height = int(width * ratio), int(height * ratio)

    def size(h, w):                      # in whole patches -> rows x (columns + the end of the row) + start and end
        return math.ceil(h / 3) * (math.ceil(w / 3) + 1) + 2
    n = size(math.ceil(height / IMAGE_PATCH), math.ceil(width / IMAGE_PATCH))
    if n <= most:
        return n
    r = height / width
    w = math.sqrt((most - 2) / r + 0.25) - 0.5
    if w < 1:                            # very tall: one column
        return (most - 2) // 2 * 2 + 2
    if w * r < 1:                        # very wide: one row
        return most
    beta = min(math.floor(w) * IMAGE_CELL / width, math.floor(w * r) * IMAGE_CELL / height)
    return size(math.floor(height * beta / IMAGE_PATCH), math.floor(width * beta / IMAGE_PATCH))


VISION_REPAIR = ("pictures are not working: the image encoder did not start ({}).  Running 'Enable Pictures.bat' in the "
                 "DeepSeek folder checks its parts (PyTorch, the vision file) and repairs them; then start again")


class Ds41Vision(_Vision):
    """Run the reference-based encoder with the server's existing cache and ENC protocol."""

    def __init__(self, cfg, log=None, env=None, lazy=False):
        super().__init__(cfg, log=log, env=env, lazy=True)
        args, log, env = self.spawn
        args = [cfg.get("python") or sys.executable, str(V41 / "vision" / "ds41_vision.py"), *args[1:]]
        if cfg.get("reference_dir"):
            args += ["--reference-dir", os.path.abspath(cfg["reference_dir"])]
        if cfg.get("dtype"):     # "bf16" on a GPU: half the weights' VRAM (DeepSeek's reference runs the ViT in bf16)
            args += ["--dtype", str(cfg["dtype"])]
        self.spawn = (args, log, env)
        # OpenAI's detail "low": at most DETAIL_LOW_TOKENS per picture instead of up to 1,024 (a 1024x701 picture: 230
        # tokens instead of 444, read in 5.0 instead of 11.5 s on 6 CPU threads; 11-07).  Still above the model's
        # minimum picture area (295,936 px = 184 tokens for a square)
        top = int(cfg.get("max_tokens") or 1024)
        self.DETAIL_TOKENS = {"low": DETAIL_LOW_TOKENS} if DETAIL_LOW_TOKENS < top else {}
        self.most_tokens = top
        self.start_failed = None     # why the resident encoder could not start: text goes on (_vision_down_ds41)
        if not lazy and not self.lazy_vision and not self.elastic:
            try:
                self._start()
            except RuntimeError as e:   # a broken PyTorch (or file) must not stop the model: text works, pictures say why
                self.start_failed = str(e)
                print(f"[strata] pictures: the image encoder did not start ({e}); the model starts without pictures - "
                      f"each picture tries it again", flush=True)

    def image_tokens(self, source, detail=None) -> int:
        """A picture's tokens from its width and height, for a token count.  One that is not in the request itself (a URL,
        a file) is not fetched to be counted: it counts as the largest, as does one that cannot be read."""
        most = self.DETAIL_TOKENS.get(detail, self.most_tokens)
        if not source.startswith("data:"):
            return most
        try:
            from PIL import Image
            with Image.open(io.BytesIO(self.load(source)), formats=S.PICTURE_FORMATS) as im:
                size = im.size
                if im.format in ("JPEG", "WEBP") and im.getexif().get(0x0112) in (5, 6, 7, 8):   # normalize() turns it
                    size = size[::-1]
            return image_tokens(*size, most)
        except Exception:   # noqa: BLE001 - a count only: the request itself says what is wrong with the picture
            return most

    def encode(self, source, keep=(), detail=None):
        # the resident encoder died, timed out (STRATA_VISION_ENCODE_S) or never started: the base class writes to the
        # dead process and pictures stayed broken until a restart of the server - start it again for this picture
        if not self.alive() and not self.lazy_vision and not self.elastic:
            print("[strata] pictures: starting the image encoder again ...", flush=True)
            try:
                self.restart()
            except RuntimeError as e:
                self.start_failed = str(e)
                raise ValueError(VISION_REPAIR.format(e)) from None
            self.start_failed = None
        try:
            return super().encode(source, keep, detail)
        except RuntimeError as e:   # a lazy encoder starts inside the base encode(): its failure is the picture's 400
            raise ValueError(VISION_REPAIR.format(e)) from None


S.Vision = Ds41Vision
_vision_down, _ensure_loaded = S.Service._vision_down, S.Service.ensure_loaded
VISION_START_FAILED = "the vision encoder failed to start"     # Service.ensure_loaded's EngineDied for it


def _vision_down_ds41(self):
    """The server restarts a resident encoder that is down before every engine load and request, and its failure was
    an EngineDied: every text request answered 503, and with --background-load (the launcher) the start itself ended
    with code 1.  An encoder that could not start does not hold the model back: each picture tries it again."""
    return _vision_down(self) and not getattr(self.vision, "start_failed", None)


def _ensure_loaded_ds41(self):
    try:
        return _ensure_loaded(self)
    except S.EngineDied as e:
        v = self.vision
        if v is None or not str(e).startswith(VISION_START_FAILED) or getattr(v, "start_failed", None):
            raise
        v.start_failed = str(e)
        print(f"[strata] pictures: {e}; the model goes on without pictures - each picture tries the encoder again",
              flush=True)
    return _ensure_loaded(self)


S.Service._vision_down = _vision_down_ds41
S.Service.ensure_loaded = _ensure_loaded_ds41
_start_lazy_vision = S.Service.start_lazy_vision


def _start_lazy_vision_ds41(self, reserve_mib, idle_s):
    # ds41_generate has no VRAM command (it answers ERR unsupported command): lazy mode's make-room step would send
    # it and read the engine's output lines for the answer - outside a request's turn it can take an answer's lines.  The engine says it is not elastic; the encoder only
    # starts and stops (on the engine's card it then needs the room --vram-margin leaves).
    self.engine.info["vram_elastic"] = False
    _start_lazy_vision(self, reserve_mib, idle_s)


S.Service.start_lazy_vision = _start_lazy_vision_ds41

# ---- tool calls: DSML
CALLS_OPEN = f"<{E.dsml_token}{E.tool_calls_block_name}>"           # <｜DSML｜ calls>
CALLS_CLOSE = f"</{E.dsml_token}{E.tool_calls_block_name}>"
INVOKE_OPEN = f"<{E.dsml_token}{E.tool_call_tag_name}"               # <｜DSML｜ invoke   (name="X">)
INVOKE_CLOSE = f"</{E.dsml_token}{E.tool_call_tag_name}>"
P_OPEN = f"<{E.dsml_token}{E.tool_parameter_tag_name}"
P_CLOSE = f"</{E.dsml_token}{E.tool_parameter_tag_name}>"
_P_RE = re.compile(r' name="(.*?)" string="(true|false)">(.*?)' + re.escape(P_CLOSE), re.DOTALL)


def unescape(value: str) -> str:
    """DwarfStar escapes a value's own closing tag as &lt;... (and &amp; chains before it); DeepSeek's encoder never
    escapes, so only that exact spelling is undone."""
    tail = P_CLOSE[1:]
    return re.sub(r"&((?:amp;)*)lt;" + re.escape(tail),
                  lambda m: ("&" + m.group(1)[:-4] + "lt;" if m.group(1) else "<") + tail, value)


def ds41_call_end(text: str) -> int:
    return text.find(INVOKE_CLOSE)


# ---- a parameter's schema (upstream b48bf015, Basalt #208): `anyOf` / `oneOf` / type lists count, and so does a tool
# whose parameters are themselves a union.  Without this `anyOf: [integer, null]` read as "no type", so a tag with no
# string=... came back as the text "7", and string="false" on a text parameter turned "123" into a number.
def _deref(root, s, depth=0):
    while isinstance(s, dict) and isinstance(s.get("$ref"), str) and s["$ref"].startswith("#/") and depth < 16:
        at = root
        for key in s["$ref"][2:].split("/"):
            at = at.get(key) if isinstance(at, dict) else None
        s, depth = at, depth + 1
    return s


def _alternatives(s):
    return [alt for k in ("anyOf", "oneOf") for alt in (s.get(k) if isinstance(s.get(k), list) else [])]


def _param_types(root, s, depth=0) -> set:
    """The types a parameter may have; empty when nothing says."""
    s = _deref(root, s)
    if not isinstance(s, dict) or depth > 16:
        return set()
    t = s.get("type")
    out = set(t) if isinstance(t, list) else {t} if isinstance(t, str) else set()
    for alt in _alternatives(s) + (s["allOf"] if isinstance(s.get("allOf"), list) else []):
        out |= _param_types(root, alt, depth + 1)
    if not out:                                   # no type anywhere: the values it lists say it
        for v in [s["const"]] if "const" in s else s["enum"] if isinstance(s.get("enum"), list) else []:
            out.add(_json_type(v))
    return out


def _json_type(v) -> str:
    return ("null" if v is None else "boolean" if isinstance(v, bool) else "integer" if isinstance(v, int) else
            "number" if isinstance(v, float) else "string" if isinstance(v, str) else
            "array" if isinstance(v, list) else "object")


def _tool_props(spec) -> tuple:
    """(the tool's parameters, its properties by name): a union's variants take part, the first to name one wins."""
    root = (spec or {}).get("parameters") or {}
    if not isinstance(root, dict):
        return {}, {}
    props, todo, seen = dict(root.get("properties") or {}), _alternatives(root), 0
    while todo and seen < 256:
        seen += 1
        v = _deref(root, todo.pop(0))
        if isinstance(v, dict):
            for k, val in (v.get("properties") or {}).items():
                props.setdefault(k, val)
            todo += _alternatives(v)
    return root, props


def _param_kind(spec, name) -> str:
    """"text" when the value stays text, "text?" when the text null is None too, "json" when it is decoded, "either"
    when text is one of several types: decoded when the value is one of the others."""
    root, props = _tool_props(spec)
    if name not in props:
        return "json"
    types = _param_types(root, props[name])
    if "string" not in types:
        return "json"
    return "either" if types - {"string", "null"} else "text?" if "null" in types else "text"


# 1.0: a strict tool's call held to its schema while it is written (serve/json_grammar.py): how a call is spelled
grammar_api.MARKUP = {
    "marker": E.dsml_token, "calls_open": CALLS_OPEN, "invoke_open": INVOKE_OPEN + ' name="', "name_close": '">',
    "param_open": P_OPEN + ' name="', "str_true": ' string="true">', "str_false": ' string="false">',
    "param_close": P_CLOSE, "invoke_close": INVOKE_CLOSE,
    "param_kind": lambda schema, name: _param_kind({"parameters": schema}, name)}


def _unwrapped(args: dict, schema) -> dict:
    """SGLang #38924 / vLLM #71135: the model sometimes writes all arguments as one object in a parameter "arguments" or
    "input".  When the tool declares no such parameter and does declare every name in the object, they are its arguments."""
    if len(args) != 1:
        return args
    (key, value), (root, props) = next(iter(args.items())), _tool_props(schema)
    if key not in ("arguments", "input") or key in props or not (props or "properties" in root):
        return args
    if isinstance(value, str):
        try:
            value = F.value_json(value)
        except ValueError:
            return args
    return value if isinstance(value, dict) and all(k in props for k in value) else args


def ds41_parse_tool_call(body: str, schema=None):
    lit = lambda s: s.replace(LITERAL_LT, "<")     # tag-like text inside a value (_spell_tags) is the value's text
    m = re.match(r'\s*name="(.*?)">', body, re.DOTALL)
    if not m or ADDED_END in body:
        raise ValueError("malformed tool call: " + lit(body[:80]))
    args = {}
    for key, is_str, value in _P_RE.findall(body[m.end():]):   # (0.95: after a value's end is found - a parameter
        key, value = lit(key), unescape(lit(value))               # close inside it stays its text)
        kind = _param_kind(schema, key)
        if is_str == "true" or kind == "text":
            args[key] = value
        elif kind == "text?":
            args[key] = None if value.strip() == "null" else value
        elif kind == "either":                     # written as JSON (string="false"): kept when the schema allows its type
            root, props = _tool_props(schema)
            try:
                v = F.value_json(value)
                t, types = _json_type(v), _param_types(root, props[key])
                fits = t in types or (t == "integer" and "number" in types) or \
                    (t == "number" and "integer" in types and v.is_integer())
            except ValueError:
                fits = False
            args[key] = v if fits else value
        else:
            try:
                args[key] = F.value_json(value)
            except ValueError:
                args[key] = value
            root, props = _tool_props(schema)
            if isinstance(args[key], str) and "boolean" in _param_types(root, props.get(key)):
                word = args[key].strip().lower()       # 0.95 (Abyss 66e4aa6): `True` / `False`, as written with thinking off
                args[key] = {"true": True, "false": False}.get(word, args[key])
    return F.ToolCall(name=lit(m.group(1)), arguments=_unwrapped(args, schema))


_OPENER_NAME = re.compile(r'name="([^"\n]*)"\s*>')


def ds41_opener_name(after: str):
    """frontend.opener_name for DSML (0.95, undeclared_tool_calls): `after` follows `<｜DSML｜ invoke` (whitespace
    dropped) -> the tool's name; None while it is still arriving; "" when it cannot be read (the call reads as before)."""
    m = _OPENER_NAME.match(after)
    if m:
        return m.group(1)
    if "\n" not in after and len(after) < 400 and ('name="'.startswith(after) or after.startswith('name="')):
        return None
    return ""


F.opener_name = ds41_opener_name
F.CALL_START, F.CALL_END = INVOKE_OPEN, INVOKE_CLOSE
# xolotl: the 0.1.44 parser treats a call opener as a call only when Qwen's `<function=` follows it (else it is
# prose naming the format); this model's follower is DSML (` name="...">`), so with FUNC_START = "" that guard always passes -
# the pre-0.1.44 behaviour.  Only the opt-in tool_call_recovery reads FUNC_START otherwise (off here).
F.FUNC_START = ""
F.call_end = ds41_call_end
F.parse_tool_call = ds41_parse_tool_call
_op_init, _op_feed, _op_finish = F.OutputParser.__init__, F.OutputParser.feed, F.OutputParser.finish
WRAPPERS = (CALLS_OPEN, CALLS_CLOSE)
THINK_END = E.thinking_end_token


# ---- low-bit quants' spellings of the tags (upstream #110): a quant sometimes writes a call's tags without the ｜DSML｜
# token - `< invoke name="write">` - or with a backslash (ASCII or U+FF3C) or a misspelled token (＼DSML＼) in its place,
# and markers can differ within one call.  As text those calls reached clients as the answer, which ends an agent's run.
# Every tag goes through here first and comes out in the one spelling the rest of this file reads.  Without the real
# token a tag opens a call only inside a calls block, for a declared tool, or at the start of a line outside code, so
# `< invoke name="rm">` in prose stays text; `<invoke>` (no marker) is never a tag.  A stray short word in the marker's
# place - `<name invoke name="read_file">`, the UD-IQ2_XXS default's first tag in a measured agent trace (greedy, bias
# 0.28) - is a tag only between a calls block's other tags (the calls / invoke states), never in prose or in a value.
_M = r"(?P<tok>｜DSML｜\s*)?(?(tok)|(?:[\\＼｜]DSML[\\＼｜]\s*|[\\＼]\s*|(?P<stray>[A-Za-z_]{1,12})?\s+))"
_ANY_TAG = re.compile(rf'<(?P<end>/?){_M}(?:(?:tool_|function_)?(?P<calls>calls)|(?P<word>invoke|parameter)'
                      r'(?:\s+name\s*=\s*"(?P<name>[^"]*)")?(?:\s+string\s*=\s*"(?P<s>true|false)")?)\s*(?P<void>/\s*)?>')
_TAG_HEAD = re.compile(r"^</?(?:｜(?:D(?:S(?:M(?:L(?:｜)?)?)?)?)?|[\\＼](?:D(?:S(?:M(?:L(?:[\\＼｜])?)?)?)?)?)?$")   # "<", "<｜DS", "</＼DSM"
_TAG_REST = re.compile(rf"^</?{_M}(?P<rest>[^<>]*)$")
_TAG_WORDS = ("calls", "tool_calls", "function_calls", "invoke", "parameter")
_TAG_MAX = 600                  # a longer `<...` is text, not held any further
# ds4 QA (antirez fc6414c, MIT): a tag's spelling inside a parameter's value - `</｜DSML｜ invoke>` or `</｜DSML｜ calls>` in
# a file being written - is the value's text, as DeepSeek's own parser reads it (a value ends only at its parameter's
# closing tag).  It leaves _spell_tags as LITERAL_LT + the rest, so neither the wrapper strip nor the call's end
# (ds41_call_end) takes it for a tag; the parsed call and the events have the "<" back.
LITERAL_LT = "<" + chr(0xE000)  # (a private-use character: "<" followed by it is not text a model writes)
# A closing tag this file adds to a call in the thinking, where only a call the model finished itself may run (#804):
# with this in its body the call is not read (ds41_parse_tool_call) and stays thinking; _literal_back takes it out.
ADDED_END = "<" + chr(0xE001)
# The calls block's own tags in the thinking: to the parser they are whitespace (a call in the thinking runs only with
# nothing but whitespace after it), and _think_tags writes them out again, so text the model quotes or drafts there
# reaches the client - and through it the next turn's prompt - as the model wrote it.
THINK_MARKS = {"\x1c\x1d": CALLS_OPEN, "\x1d\x1c": CALLS_CLOSE}
_OPEN_MARK = "\x1c\x1d"
_VALUE_LOOK_MAX = 1 << 15       # a missing parameter close decided after this much text at the most


def _tag_of(s: str):
    """The tag `s` is, or None.  `/>` closes only an invoke that names its tool (vLLM #77892, SGLang #23915:
    `<｜DSML｜ invoke name="submit"/>` is a whole call without arguments); on any other tag it is text, as before."""
    m = _ANY_TAG.fullmatch(s)
    return m if m and _is_tag(m) else None


def _is_tag(m) -> bool:
    return not m["void"] or (m["word"] == "invoke" and not m["end"] and m["name"] is not None)


def _tags_in(text: str):
    return filter(_is_tag, _ANY_TAG.finditer(text))


def _maybe_tag(s: str, inside: bool = False) -> bool:
    """`s` starts with '<' and has no '>' yet: it may still become a tag (`inside`: between a calls block's tags)."""
    if len(s) > _TAG_MAX:
        return False
    if _TAG_HEAD.match(s) or (inside and re.fullmatch(r"</?[A-Za-z_]{1,12}", s)):
        return True
    m = _TAG_REST.match(s)
    if m is None or (m["stray"] and not inside):
        return False
    rest = m.group("rest")
    if any(w.startswith(rest) for w in _TAG_WORDS):
        return True
    return any(rest.startswith(w) and rest[len(w)].isspace() and ("\n" not in rest if w[0] in "ip" else not rest[len(w):].strip())
               for w in _TAG_WORDS)                    # the word is whole: invoke's and parameter's attributes are arriving


def _tag_line_done(self, line: str):
    """A whole line of text between calls: the open code fence (0.95, Strata 0.2.9 #4702: closed only by a run of at
    least as many of its character) and the indented code block (#4703: 4 spaces or a tab after a blank line), as
    frontend.OutputParser._track follows them."""
    s = line.lstrip()
    was_fenced = bool(self.tag_fence)
    if self.tag_fence:
        if len(s) - len(s.lstrip(self.tag_fence[0])) >= len(self.tag_fence):
            self.tag_fence = ""
    elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
        self.tag_fence = s[0] * (len(s) - len(s.lstrip(s[0])))
    if was_fenced or self.tag_fence:
        self.tag_blank = self.tag_indented = False
    elif not s:
        self.tag_blank = True
    elif line.startswith(("    ", "\t")):
        self.tag_indented = self.tag_blank or self.tag_indented
        self.tag_blank = False
    else:
        self.tag_blank = self.tag_indented = False


def _tag_text(self, text: str, out: list):
    out.append(text)
    if self.tag_state in ("calls", "invoke"):    # between a block's tags: _orphan_close and _only_tags read it
        self.tag_between.append(text)
    if self.tag_state != "text":     # a call's own text (a value may hold a fence of its own) is not prose
        return
    buf = self.tag_line + text
    if self.tag_answer and THINK_END in buf:         # written again in the answer: the text after it starts afresh
        buf = buf.rsplit(THINK_END, 1)[1]
        self.tag_fence, self.tag_blank, self.tag_indented = "", False, False
    *done, self.tag_line = buf.split("\n")
    for line in done:
        _tag_line_done(self, line)


def _tag_in_code(self) -> bool:
    """The next character is inside a code fence or an indented code block (0.95, Strata 0.2.9): a call written
    there - even with the real ｜DSML｜ token - is an example, never run."""
    return bool(self.tag_fence) or ((self.tag_blank or self.tag_indented) and self.tag_line.startswith(("    ", "\t")))


def _param_is_string(self, tool: str, name: str) -> str:
    """A parameter tag written without string=...: as the declared type says, a string if nothing does."""
    spec = self.schemas.get(tool)
    root, props = _tool_props(spec)
    types = _param_types(root, props.get(name))
    kind = _param_kind(spec, name)                      # with null: "false", the parser reads the null
    return "true" if not types or kind == "text" or (kind == "either" and "null" not in types) else "false"


def _ticks_open(line: str) -> bool:
    """The end of `line` is inside inline code: a run of backticks is closed by a run of the same length."""
    run = 0
    for ticks in re.findall("`+", line):
        run = len(ticks) if not run else 0 if len(ticks) == run else run
    return bool(run)


def _only_tags(self) -> bool:
    """Nothing but whitespace since the open call's last tag: its closing tag was left out.  With text there it is
    prose about the format, and no closing tag is added to it."""
    return not "".join(self.tag_between).strip()


def _orphan_close(self, m) -> bool:
    """An invoke or parameter closing tag with no call open - left over, or written twice - is markup the model did not
    mean as text: it is dropped (True).  Kept (False): in the thinking, in a code fence, an indented code block or
    backticks, and a spelling without the DSML marker in the middle of a line of prose."""
    if not self.tag_answer:
        return False
    if self.tag_state == "calls":                      # (the line tracking of _tag_text stands still between calls)
        text = "".join(self.tag_between)
        line, code = text.rsplit("\n", 1)[-1], text.count("```") % 2
    else:
        line, code = self.tag_line, _tag_in_code(self)
    if code or _ticks_open(line) or not ("DSML" in m[0] or not line.strip()):
        return False
    _say_dropped(self, m[0])
    return True


def _say_dropped(self, tag: str):
    """One log line per reply that lost a leftover closing tag, so a missing piece of text can be explained."""
    if not self.tag_dropped:
        self.tag_dropped = True
        word = next((w for w in ("parameter", "invoke", "calls") if w in tag), "an unfinished one")   # not its text
        print(f"[strata] a leftover closing tag was dropped from the answer: {word} (logged once per reply)", flush=True)


def _tag(self, m, out: list) -> bool:
    """The tag `m` at this state -> its one spelling in `out`, True; False when here it is not a tag."""
    word, end, st = "calls" if m["calls"] else m["word"], bool(m["end"]), self.tag_state
    added = "" if self.tag_answer else ADDED_END
    if m["stray"] and st not in ("calls", "invoke"):
        return False
    if st == "param":
        if word == "parameter" and end:
            out.append(P_CLOSE); self.tag_state, self.tag_between = "invoke", []
            return True
        if word == "invoke" and end:                # the value's closing tag was left out
            out.append(added + P_CLOSE + INVOKE_CLOSE); self.tag_state, self.tag_between = "calls", []
            return True
        return False
    if end and not m["calls"] and st != "invoke" and _orphan_close(self, m):
        return True
    if word == "parameter":
        if st != "invoke" or end or m["name"] is None:
            return False
        out.append(f'{P_OPEN} name="{m["name"]}" string="{m["s"] or _param_is_string(self, self.tag_tool, m["name"])}">')
        self.tag_state, self.tag_quoted = "param", 0
        return True
    if word == "invoke":
        if end:
            if st != "invoke":
                return False
            out.append(INVOKE_CLOSE); self.tag_state, self.tag_between = "calls", []
            return True
        if m["name"] is None or (st == "invoke" and not _only_tags(self)):
            return False
        if st == "invoke":                 # the call before it was not closed: two calls, not one with both's parameters
            out.append(added + INVOKE_CLOSE)
        if st == "text" and not m["tok"] and (self.tag_fence or self.tag_line.count("`") % 2 or
                                               (m["name"] not in self.schemas and self.tag_line.strip())):
            return False
        if st == "text" and _tag_in_code(self):    # 0.95: a call shown in code
            return False
        # a self-closing call has no close to wait for, so what only names it must not run it: never in backticks, and
        # outside a calls block only at the start of a line (and with no text after it: _void_is_text)
        line = self.tag_line if st == "text" else "".join(self.tag_between).rsplit("\n", 1)[-1]
        if m["void"] and (_ticks_open(self.tag_line) or (not self.tag_block and line.strip())):
            return False
        if st == "calls" and not self.tag_answer and self.tag_line.strip():
            return False                   # thinking: the block opened mid-sentence, so its calls are quoted (#1058)
        if st == "text":
            self.tag_block = False
        out.append(f'{INVOKE_OPEN} name="{m["name"]}">' + (INVOKE_CLOSE if m["void"] else ""))
        self.tag_state, self.tag_tool, self.tag_between = "calls" if m["void"] else "invoke", m["name"], []
        return True
    if end:
        if st == "text":
            if self.tag_answer and m[0] == CALLS_CLOSE and not _tag_in_code(self):    # _strip_wrappers takes it out
                _say_dropped(self, m[0])
            return False
        if st == "invoke" and _only_tags(self):   # the last call's own closing tag was left out: the block's end ends it too
            out.append(added + INVOKE_CLOSE)   # (a call that stops with neither tag stays unfinished)
        out.append(CALLS_CLOSE); self.tag_state, self.tag_block = "text", False
        return True
    if st != "text" or (not m["tok"] and (self.tag_fence or self.tag_line.strip())) or _tag_in_code(self):
        return False
    out.append(CALLS_OPEN); self.tag_state, self.tag_between, self.tag_block = "calls", [], True
    return True


def _value_goes_on(rest: str, final: bool):
    """An invoke close inside a value: is it the value's text (True: a parameter close comes before the calls block
    ends or another call opens, as DeepSeek's parser reads it) or the end of a call whose value's closing tag the model
    left out (False, upstream #110's recovery)?  None: not known yet, hold it.  A stray-word invoke open (measured)
    counts as another call opening: after that invoke close _tag takes it for one, as it does between call tags."""
    for t in _tags_in(rest):
        if t["stray"]:
            if t["word"] == "invoke" and not t["end"]:
                return False
            continue
        if t["word"] == "parameter" and t["end"]:
            return True
        if (t["calls"] and t["end"]) or (t["word"] == "invoke" and not t["end"]):
            return False
    return False if final or len(rest) > _VALUE_LOOK_MAX else None


def _param_close_goes_on(rest: str, final: bool):
    """0.95 (spark-ds41f 74e45310): a parameter close inside a value - DSML has no escaping, so a file about DSML holds
    one with the real token - ends the value only when, past whitespace, the call's structure follows it: another
    parameter, the call's end, the calls block's end, another call, or the end of the text.  Anything else after it
    (text, a second parameter close) and it is the value's text (True).  None: not known yet, hold it."""
    s = rest.lstrip()
    if not s:
        return False if final or len(rest) > _VALUE_LOOK_MAX else None
    if s[0] != "<":
        return True
    gt = s.find(">")
    if gt < 0:
        if final:
            return False                             # cut inside the next tag: the value ended, as before
        return None if _maybe_tag(s, True) else True
    t = _tag_of(s[:gt + 1])
    if t is None:
        return True
    if t["calls"]:
        return not t["end"]
    if t["word"] == "invoke":
        return not (t["end"] or t["name"] is not None)
    return bool(t["end"]) or t["name"] is None       # a parameter open follows: the value ended


def _void_is_text(rest: str, final: bool):
    """A self-closing call outside a calls block, alone on its line: text (True) unless only whitespace or another call
    follows - prose shows the tag that way too.  None: not known yet, hold it."""
    while True:
        s = rest.lstrip()
        if not s:
            return False if final else None
        gt = s.find(">")
        if s[0] != "<" or (gt < 0 and (final or not _maybe_tag(s))):
            return True
        if gt < 0:
            return None
        t = _tag_of(s[:gt + 1])
        if t is None or t["stray"] or t["word"] == "parameter" or t["end"]:
            return True
        if not t["void"]:                            # a call, or a calls block, opens
            return False
        rest = s[gt + 1:]


def _quoted_close_goes_on(rest: str, final: bool, depth: int):
    """lucebox 39b9cfb9: a parameter close the structure follows, inside a call the value quotes (`depth` of them still
    open).  It is the quoted call's text (True) only when that reading holds: the quoted calls close and then a
    parameter close ends the value.  Otherwise (an invoke open quoted alone) it ends the value (False), as before."""
    for t in _tags_in(rest):
        if t["stray"] or t["calls"]:
            continue
        if t["word"] == "invoke":
            if t["void"]:                            # opens and closes itself
                continue
            depth += -1 if t["end"] else t["name"] is not None
            depth = max(depth, 0)
        elif t["end"] and depth == 0:
            goes_on = _param_close_goes_on(rest[t.end():], final)
            if goes_on is None:
                return None
            if not goes_on:
                return True
    return False if final or len(rest) > _VALUE_LOOK_MAX else None


def _spell_tags(self, delta: str, final: bool) -> str:
    """One delta of the model's text with its tags in the one spelling, holding a `<...` until it is decided."""
    buf, out = self.tag_hold + delta, []
    while buf:
        lt = buf.find("<")
        if lt < 0:
            _tag_text(self, buf, out); buf = ""
            break
        if lt:
            _tag_text(self, buf[:lt], out); buf = buf[lt:]
        gt = buf.find(">")
        if gt < 0 and _maybe_tag(buf, self.tag_state in ("calls", "invoke")):
            if final and self.tag_state == "invoke":     # cut inside the open call's next tag: no prose (_only_tags)
                out.append(buf); buf = ""
            elif final:
                _tag_text(self, buf, out); buf = ""
            break
        m = _tag_of(buf[:gt + 1]) if gt >= 0 else None
        literal = False
        if m is not None and m["void"] and (self.tag_state == "text" or (self.tag_state == "calls" and not self.tag_block)):
            literal = _void_is_text(buf[gt + 1:], final)
            if literal is None:
                break
        if m is not None and self.tag_state == "param" and m["word"] and not m["stray"]:
            if m["end"] and self.tag_quoted and m["word"] == "invoke":
                literal = True                       # lucebox 39b9cfb9: the end of a call the value quotes is text
                self.tag_quoted -= 1
            elif m["end"] and self.tag_quoted:       # a parameter close inside it: text if that reading holds
                literal = _param_close_goes_on(buf[gt + 1:], final)
                if literal is False:
                    literal = _quoted_close_goes_on(buf[gt + 1:], final, self.tag_quoted)
                if literal is None:
                    break
            elif m["end"]:
                literal = (_value_goes_on if m["word"] == "invoke" else _param_close_goes_on)(buf[gt + 1:], final)
                if literal is None:
                    break                            # undecided: held (inside a call nothing is sent yet anyway)
            elif m["word"] == "invoke" and m["name"] is not None and not m["void"]:
                self.tag_quoted += 1                 # a call the value quotes opens (text: no call opens inside a value)
        if m is not None and not literal and _tag(self, m, out):
            buf = buf[gt + 1:]
        else:                                        # text; a tag's spelling inside a value: LITERAL_LT
            # 0.95: so is a real tag shown in code - neither the wrapper strip nor the call's opening takes it
            quoted = m is not None and (self.tag_state == "param" or (self.tag_state == "text" and _tag_in_code(self))
                                        or m["void"] or (not self.tag_answer and m["word"] == "invoke" and not m["end"]
                                                         and self.tag_state == "calls"))
            _tag_text(self, LITERAL_LT if quoted else "<", out); buf = buf[1:]
    self.tag_hold = buf
    return "".join(out)


def _op_init_ds41(self, *a, **k):
    _op_init(self, *a, **k)
    self.stream_tools = False          # the streaming scanner reads Qwen's <function=...> body
    self.dsml_hold = ""
    self.echo_check, self.echo_hold = True, ""
    self.tag_hold, self.tag_state, self.tag_tool, self.tag_line, self.tag_fence = "", "text", None, "", ""
    self.tag_blank = self.tag_indented = False         # 0.95: the indented code block (_tag_line_done)
    self.tag_quoted = 0                # calls a value quotes, still open (_spell_tags)
    self.tag_block = False             # the calls stand in a calls block (its opening tag was written)
    self.tag_called = False            # a whole call went out (_op_finish_ds41: an unfinished one after it is not shown)
    self.tag_dropped = False           # a leftover closing tag was dropped and logged (_say_dropped)
    self.tag_between = []              # the text since the last tag of a calls block (_orphan_close, _only_tags)
    self.tag_answer = self.state != "reasoning"        # the thinking is over (_answer_starts)
    self.tag_think, self.tag_last, self.tag_wait = "", "", False       # </think> read as text (_feed_thinking)
    self.leak_tail, self.leak_seen = "", False
    self.think_open, self.think_rescued = "", 0        # the end of the thinking from a calls block's opening tag on (_think_tags)


# What closes the thinking for the model (reasoning_budget_tokens; the opt-in reasoning_close_retry), as DeepSeek's encoder
# writes it: </think> right after the thinking's last character and the answer right after </think>.  The server's own
# constants put line breaks around the tag (Qwen's format): the answer started off the template, and with tools the next
# turn's prompt left the cached tokens there.  Before a forced call the server adds FORCE_LEAD (the encoder's blank line).
S.REASONING_WRAP_UP = S.REASONING_WRAP_UP.split("</think>")[0].rstrip("\n") + "</think>"
S.REASONING_CLOSE = "</think>"

# 2026-10-19: after the server closes a thinking budget with REASONING_WRAP_UP, the 1017 sometimes repeats that sentence
# as the first line of its answer (seen in the probe runs: the sentence correctly in the thinking AND again in the
# answer).  Drop an exact repeat at the very start of the answer; anything else passes through unchanged.
WRAP_SENTENCE = S.REASONING_WRAP_UP.split("</think>")[0].strip()


def _drop_wrap_echo(self, evs):
    out = []
    for ev in evs:
        if not self.echo_check or ev.kind != "content":
            if self.echo_check and self.echo_hold and ev.kind != "reasoning":   # flush a held prefix before anything else
                out.append(F.Event("content", self.echo_hold)); self.echo_hold = ""; self.echo_check = False
            out.append(ev)
            continue
        self.echo_hold += ev.text
        head = self.echo_hold.lstrip()
        if not head or WRAP_SENTENCE.startswith(head):
            continue                                   # still could be the echo: hold it
        self.echo_check = False
        if head.startswith(WRAP_SENTENCE):
            rest = head[len(WRAP_SENTENCE):].lstrip("\n")
            if rest:
                out.append(F.Event("content", rest))
        else:
            out.append(F.Event("content", self.echo_hold))
        self.echo_hold = ""
    return out


def _strip_wrappers(self, delta: str, final: bool) -> str:
    """Drop <｜DSML｜ calls> / </｜DSML｜ calls> from the stream, holding a partial one until it is decided.  In the thinking
    they become THINK_MARKS."""
    buf = self.dsml_hold + delta
    if self.tag_answer:
        for w in WRAPPERS:
            buf = buf.replace(w, "")
    else:
        for mark, w in THINK_MARKS.items():
            buf = buf.replace(w, mark)
    keep = 0 if final else self._hold(buf, WRAPPERS)
    self.dsml_hold = buf[len(buf) - keep:] if keep else ""
    return buf[:len(buf) - keep] if keep else buf


def _with_think_tags(text: str) -> str:
    for mark, w in THINK_MARKS.items():
        text = text.replace(mark, w)
    return text


def _think_tags(self, evs, final: bool = False):
    """THINK_MARKS in the thinking's text -> the tags the model wrote.  An opening tag at the end of the thinking so far
    waits: in front of a call that runs it is that call's markup and is dropped; in front of anything else it is text."""
    out = []
    for ev in evs:
        if ev.kind == "reasoning":
            text, self.think_open = self.think_open + ev.text, ""
            at = text.rfind(_OPEN_MARK)
            if at >= 0 and not text[at:].strip():
                text, self.think_open = text[:at], text[at:]
            if not text:
                continue
            ev.text = _with_think_tags(text)
        elif self.think_open and ev.kind != "reasoning":
            text, self.think_open = self.think_open, ""
            ran = ev.kind == "tool_call" and self.rescued > self.think_rescued
            text = re.sub("[\x1c\x1d]", "", text) if ran else _with_think_tags(text)
            if text:
                out.append(F.Event("reasoning", text))
        self.think_rescued = self.rescued
        out.append(ev)
    if final and self.think_open:
        out.append(F.Event("reasoning", _with_think_tags(self.think_open)))
        self.think_open = ""
    return out


def _literal_back(evs):
    """LITERAL_LT -> "<" in the text of events (a call cut off inside a value and sent as text keeps its own text)."""
    for ev in evs:
        if ADDED_END in ev.text:
            ev.text = ev.text.replace(ADDED_END, "")
        if LITERAL_LT in ev.text:
            ev.text = ev.text.replace(LITERAL_LT, "<")
    return evs


# R-5: DSML markup that reached an answer as text.  V4 -> V4.1 renamed the tags and vLLM's parser then passed every
# call through as plain text, with no error, for ~12 days; a new checkpoint can do the same to us.  This only counts
# and logs (once per answer, with the text around it) - the events are never changed.  A model explaining DSML in
# prose is counted too: the count is a signal to read the log, not a verdict.
_LEAK_RE = re.compile(r'｜DSML｜|[\\＼]DSML[\\＼]|<\s*/?\s*(?:invoke|parameter)\s+name\s*=\s*"')
_LEAK_TAIL = 48                  # longer than any marker the pattern matches: one split across two deltas is still seen
DSML_LEAKS = {"answers": 0}


def _leak_watch(self, evs):
    if getattr(self, "leak_seen", True):
        return evs
    try:
        for ev in evs:
            if ev.kind != "content" or not ev.text:
                continue
            buf = self.leak_tail + ev.text
            m = _LEAK_RE.search(buf)
            if m is None:
                self.leak_tail = buf[-_LEAK_TAIL:]
                continue
            self.leak_seen = True
            DSML_LEAKS["answers"] += 1
            print(f"[strata] DSML-looking text left in an answer (count {DSML_LEAKS['answers']} since start)", flush=True)
            break
    except Exception:   # noqa: BLE001 - a counter: never fail a request over it
        pass
    return evs


def _feed_tags(self, text: str, final: bool = False):
    """Text through the tag spelling and the wrapper strip into the parser; `final`: nothing of it stays held."""
    kept = self._release_held(False) if self.held and text.strip() else []   # (markup that is dropped below counts too)
    return kept + _op_feed(self, _strip_wrappers(self, _spell_tags(self, text, final), final))


def _answer_starts(self):
    """The thinking is over: a call, a value or a code fence it wrote about and left open does not reach into the answer."""
    self.tag_answer = True
    self.tag_state, self.tag_tool, self.tag_line, self.tag_fence = "text", None, "", ""
    self.tag_blank = self.tag_indented = False
    self.tag_quoted, self.tag_between, self.tag_block = 0, [], False


def _feed_thinking(self, delta: str, final: bool = False):
    """Feed while the thinking runs.  Its end also ends what _spell_tags holds back or has open: the thinking before it
    is settled as at the end of a reply, and the answer starts afresh.  Which </think> is the end is the parser's own
    rule: the end-of-thinking token the server counted (end_tokens; the tag written as text is thinking), or without
    such a token the text, unless it is quoted (_quoted_think_end)."""
    if self.tag_answer:
        return _feed_tags(self, delta, final)
    if self.end_tokens is not None:
        at = delta.rfind(THINK_END) if self.end_tokens > 0 else -1
        if at < 0:
            return _feed_tags(self, delta, final)
        count, self.end_tokens = self.end_tokens, 0    # a </think> in the text held back is not the token
        out = _feed_tags(self, delta[:at], True)
        self.end_tokens = count
        out += _op_feed(self, THINK_END)
        _answer_starts(self)
        return out + _feed_tags(self, delta[at + len(THINK_END):], final)
    buf, out, start = self.tag_think + delta, [], 0
    self.tag_think = ""
    if self.tag_wait and buf:                          # the character after a </think> that follows a quote
        self.tag_wait = False
        if buf[0] in "\r\n":
            _answer_starts(self)
            return _feed_tags(self, buf, final)
    while True:
        at = buf.find(THINK_END, start)
        if at < 0:
            keep = 0 if final else self._hold(buf[start:], (THINK_END,))
            text, self.tag_think = buf[:len(buf) - keep], buf[len(buf) - keep:]
            self.tag_last = text[-1:] or self.tag_last
            return out + _feed_tags(self, text, final)
        end = at + len(THINK_END)
        quoted = (buf[at - 1] if at else self.tag_last) in ('"', "'", "`")
        if quoted and buf[end:end + 1] not in ("", "\r", "\n"):
            start = end                                # quoted: thinking
            continue
        out += _feed_tags(self, buf[:at], True) + _op_feed(self, THINK_END)
        if quoted and not buf[end:]:
            self.tag_last, self.tag_wait = ">", True
            return out
        _answer_starts(self)
        return out + _feed_tags(self, buf[end:], final)


def _op_feed_ds41(self, delta: str):
    evs = _feed_thinking(self, delta)
    self.tag_called = self.tag_called or any(e.kind == "tool_call" for e in evs)
    return _leak_watch(self, _literal_back(_drop_wrap_echo(self, _think_tags(self, evs))))


def _say_unfinished(named: bool, size: int):
    print(f"[strata] the reply ended inside an unfinished tool call ({'its tool named' if named else 'no name yet'}, {size} characters): it is "
          "left out of the answer; the calls before it were sent", flush=True)


def _drop_cut_tag(self):
    """The reply ends on a tag that is still arriving, after a whole call: it is not shown.  Only where a tag of the
    calls block can stand, or at the start of a line with the real token - else it is text ("x <")."""
    tag = self.tag_hold
    if _only_tags(self) if self.tag_state in ("calls", "invoke") else (
            self.tag_state == "text" and tag.startswith(("<｜", "</｜")) and not self.tag_line.strip() and not _tag_in_code(self)):
        self.tag_hold = ""
        if tag.startswith("</"):
            _say_dropped(self, tag)
        elif self.state != "call":                  # (a call that is open is logged as a whole)
            name = re.search(r'name\s*=\s*"([^"]*)', tag)
            _say_unfinished(bool(name), len(tag))


def _drop_cut_call(self):
    """The reply ends inside a call, after a whole one: its markup is not shown.  A tag that prose names, with text after
    it, opened no call (_only_tags): that stays text."""
    if self.state == "call" and (self.tag_state == "param" or (self.tag_state == "invoke" and _only_tags(self))):
        _say_unfinished(bool(self.tag_tool), len(self.buf))
        self.buf = ""


def _op_finish_ds41(self, *a, **k):   # *a/**k: the 0.1.44 server's finish(reason=...)
    if (a[0] if a else k.get("reason")) not in (None, "stop") and self.state in ("content", "call", "json"):
        # upstream #106: the turn was cut (max_tokens, a cancel, an error) inside DSML - `<｜DSML｜ inv` before a call,
        # a call without its end, or `</｜DSML｜ calls` after a whole one.  None of it is text the model meant, and as
        # content it reached clients as DSML in the answer (an agent read it as the answer).  What is held here is only
        # ever a tag that may still be arriving or an unfinished call (never streamed: stream_tools is off), so a cut
        # drops nothing else; a natural stop keeps it as text, as before.
        self.dsml_hold, self.buf, self.tag_hold = "", "", ""
    if self.tag_called and self.tag_answer and self.tag_hold:
        _drop_cut_tag(self)
    out = _feed_thinking(self, "", True) if self.tag_hold or self.dsml_hold or self.tag_think else []
    if self.tag_called or any(e.kind == "tool_call" for e in out):
        _drop_cut_call(self)
    out = _drop_wrap_echo(self, _think_tags(self, out + _op_finish(self, *a, **k), True))
    if self.echo_hold:                 # ended while matching: the whole sentence = the echo, a part of it = real text
        if self.echo_hold.strip() != WRAP_SENTENCE:
            out.append(F.Event("content", self.echo_hold))
        self.echo_hold = ""
    return _leak_watch(self, _literal_back(out))


F.OutputParser.__init__ = _op_init_ds41
F.OutputParser.feed = _op_feed_ds41
F.OutputParser.finish = _op_finish_ds41
S.OutputParser = F.OutputParser

# ---- tool_choice (forced calls, as upstream 34ac0f1): the server writes the call's opening itself and the model goes
# on from it, so the opening must be DSML the way DeepSeek's encoder writes an assistant call - the frontend's is Qwen's
# `<function=X>`, which this model would continue as plain text.  "required" with several tools opens only the calls
# block and the model writes the whole `<｜DSML｜ invoke name="X">` (0.95, Strata 0.2.12 PR #4828: from a written
# `<function=` Qwen3.8 went on with names no tool has, 0 of 24 forced runs made a call, 24 of 24 after; ours stopped
# after ` name="`, mid-tag and mid-token); a named tool (or the one tool) is opened whole.  With thinking the server
# puts the blank line before it (after </think>); without, the prompt ends with </think> (or a prefill's text), so
# prepare() adds it there (FORCE_LEAD).
_forced_call = F.forced_call


def ds41_forced_call(tool_choice, tools):
    qwen = _forced_call(tool_choice, tools)   # the same decisions, and the same log line for a choice it cannot honour
    if qwen is None:
        return None
    m = re.search(r"<function=([^>\n]+)>", qwen)
    return CALLS_OPEN + "\n" + (INVOKE_OPEN + ' name="' + m.group(1) + '">\n' if m else "")


S.forced_call = ds41_forced_call
S.Service.FORCE_LEAD = "\n\n"


def _reply_thinks_ds41(self, ids, kwargs) -> bool:
    """A conversation that ends with an assistant message is continued (Ds41Template.render): when that message has text,
    its thinking is closed before it, so the reply is answer text - read as thinking, it came back as reasoning only,
    ignored the stop strings and got the thinking budget's wrap-up written into it.  The prompt decides: the template's
    last thinking tag (one written inside a message is plain text, never this token)."""
    if kwargs.get("enable_thinking", True) is False:
        return False
    start, end = (self.tok.encode(t, parse_special=True)[0] for t in (E.thinking_start_token, E.thinking_end_token))
    return next((t == start for t in reversed(ids) if t in (start, end)), True)


S.Service.reply_thinks = _reply_thinks_ds41

# ---- the chat page's Setup card (setup_panel.py): model, speed or quality, multi-GPU.  Apply needs a new start, because the
# launcher sizes the memory for each model: the server exits with 75 and Start DeepSeek.bat runs it again; the page waits.
import subprocess  # noqa: E402
import setup_panel as _setup  # noqa: E402


class _Setup:
    @staticmethod
    def get():
        return _setup.catalog()

    @staticmethod
    def post(svc, req):
        if req.get("firewall") in ("add", "remove"):    # the user's click; Windows asks (UAC) before anything changes
            on = _setup.change_firewall(req["firewall"] == "add")
            return {"firewall": on}
        if req.get("check_update") is True:             # the user's click, and only that, asks GitHub
            out = _setup.update_check.check()
            print(f"[strata] update check (asked on the Setup tab): {out['message']}", flush=True)
            return out
        if not _setup.needs_restart(req):               # auto-pause: saved, and in effect now
            s = _setup.apply(req)
            svc.auto_pause_mib = int(s.get("auto_pause_mib") or 0)
            return {"restarting": False, "auto_pause_mib": svc.auto_pause_mib}
        with svc.status_lock:
            if svc.status.get("busy") or svc.status.get("queued"):
                raise ValueError("a request is running: try again when it has finished")
        s = _setup.apply(req)

        def restart():
            _time.sleep(0.5)                     # the page gets its answer first
            for close in (getattr(svc.engine, "close", None), svc.vision.shutdown if svc.vision else None):
                try:
                    if close:
                        close()
                except Exception as e:
                    print(f"[strata] while stopping for the restart: {e}", flush=True)
            from serve import console_out
            console_out.drain()          # os._exit skips the console queue's own end
            os._exit(_setup.RESTART_EXIT)
        _th.Thread(target=restart, daemon=True).start()
        out = {"restarting": True}
        if req.get("phone"):                            # the page keeps the key: from now on this PC's page needs it too
            key = svc.api_key[0] if isinstance(svc.api_key, list) and svc.api_key else svc.api_key
            out["api_key"] = (key or "").split(",")[0].strip() or s.get("phone_key") or ""
        return out


S.SETUP = _Setup


def _watch_started(svc):
    """The model is up: the page's choice is kept (a failed start goes back to the one before it)."""
    while not svc.loaded():
        _time.sleep(2)
    _setup.started()


# ---- multi-GPU: ds41_helper beside the engine.  In a Windows job that ends with this process, so closing the window
# frees the second card; started before each engine start (an engine that stops tells the helper to stop too).  A
# helper that stops never stops the model: ds41_helper_guard.py runs the engine on one card instead.
import ds41_helper_guard as _hg  # noqa: E402
_HELPER = None
_helper_job = None
_GUARD = _hg.HelperGuard()


def _start_helper():
    global _HELPER, _helper_job
    plan_file = HERE / "local" / "helper.json"
    if _GUARD.off or not plan_file.exists() or (_HELPER is not None and _HELPER.poll() is None):
        return
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(plan["gpu"])}
    log_path = HERE / "local" / "helper.log"
    log = open(log_path, "ab")
    log_at = log.tell()
    try:
        _HELPER = subprocess.Popen([plan["exe"]] + plan["args"], env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL)
    except OSError as e:                   # no ds41_helper.exe (an engine build without it): one card
        _GUARD.off = f"{os.path.basename(plan['exe'])}: {e.strerror or e}"
        _GUARD.say(f"[strata] the second card's helper stopped ({_GUARD.off}): running on one card")
        return
    print(f"[strata] multi-GPU: helper started on {plan['gpu_name']}", flush=True)
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.CreateJobObjectW.restype = ctypes.c_void_p
        k.OpenProcess.restype = ctypes.c_void_p

        class Info(ctypes.Structure):      # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
            _fields_ = [("pad0", ctypes.c_byte * 16), ("flags", ctypes.c_uint32), ("rest", ctypes.c_byte * 124)]
        if _helper_job is None:
            _helper_job = k.CreateJobObjectW(None, None)
            info = Info()
            info.flags = 0x2000            # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            k.SetInformationJobObject(ctypes.c_void_p(_helper_job), 9, ctypes.byref(info), ctypes.sizeof(info))
        h = k.OpenProcess(0x0101, False, _HELPER.pid)      # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        k.AssignProcessToJobObject(ctypes.c_void_p(_helper_job), ctypes.c_void_p(h))
    _GUARD.started(_HELPER, log_path, log_at)


_engine_init = S.StrataEngine.__init__


def _engine_init_helper(self, *a, **k):
    _start_helper()
    _GUARD.init(_engine_init, self, a, k)


S.StrataEngine.__init__ = _engine_init_helper

# Why the engine ended, for the server window: the server's own version reads only "strata" / "ERR" log lines and else
# guesses at RAM; this engine's lines start with ds41_ / ds4_moe.
ISSUES = "github.com/musicurgy/delta-inference-engine/issues"
_ENGINE_LINE = ("ds4", "[ds4", "strata", "ERR")
_GPU_FAULT = re.compile(r"GPU is in a fault|unspecified launch failure|illegal (?:memory access|address|instruction)|"
                        r"misaligned address|invalid program counter|hardware stack error|uncorrectable|launch timed out")


def _death_note_ds41(self) -> str:
    if getattr(self, "silent_note", None):          # the server ended it, not the engine itself
        return re.sub(r"github\.com/Niko1221/Strata/issues(/\d+)?", ISSUES, self.silent_note)
    text = ""
    try:
        with open(self.log_path, "rb") as f:
            size = f.seek(0, 2)
            start = getattr(self, "log_start", None) or 0   # the log is appended to: only this start's lines
            f.seek(max(start if start <= size else 0, size - 262144))
            text = f.read().decode("utf-8", "replace")
    except (OSError, TypeError, AttributeError):
        pass
    lines = [x.strip() for x in text.splitlines() if x.strip().startswith(_ENGINE_LINE)]
    hang = next((x for x in reversed(lines) if "issue #29" in x), "")
    if hang:
        return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log line: "
                f"{hang.replace(' (issue #29)', '')} - please report it at {ISSUES}.")
    proc = self.proc                                 # None while a restart has not started the next one yet
    rc = proc.poll() if proc is not None else None
    ended = "The engine exited" + (f" (code {rc})" if rc is not None else "")
    err = getattr(self, "last_err", None)
    last = lines[-1] if lines else ""
    fault = next((x for x in reversed(lines) if _GPU_FAULT.search(x)), "")
    if not fault and last.startswith("ds4") and last.endswith("unknown error"):   # CUDA's text after a driver reset
        fault = last
    note = ended + (f" after it reported: {err}." if err else ".")
    if fault or (err and _GPU_FAULT.search(err)):
        note += " The graphics driver reset or the graphics card had an error."
    if fault or last:
        note += f" Its last log line: {fault or last}"
        return f"{note} - if it happens again, please report it at {ISSUES} with the log."
    return f"{note} See the log; if it happens again, please report it at {ISSUES}."


S.StrataEngine.death_note = _death_note_ds41
_svc_init_started = S.Service.__init__


def _svc_init_watch(self, *a, **k):
    _svc_init_started(self, *a, **k)
    _th.Thread(target=_watch_started, args=(self,), daemon=True).start()


S.Service.__init__ = _svc_init_watch

# ---- full text log (llama.cpp-style): every request's thinking / answer / tool calls as they are generated, so a run
# can be watched (`tail -f`) and checked afterwards (loops, what it was thinking).  OFF by default (2026-10-25, the
# user: nothing from a prompt is written to the machine unless a flag asks for it - prompts and answers live in memory
# only and are gone when the server stops).  STRATA_TEXT_LOG=<path> turns it on; "0" / unset = off.
import threading as _th
import time as _time

_TEXT_LOG = os.environ.get("STRATA_TEXT_LOG", "")
if _TEXT_LOG in ("0", "1"):   # "1" is not a path: on needs a file name
    _TEXT_LOG = ""
_text_lock = _th.Lock()
_text_state = {"kind": None}
_KIND_LABEL = {"reasoning": "thinking", "content": "answer", "tool_start": "tool call", "tool_call": "tool call"}


def _text_write(s: str):
    if not _TEXT_LOG or _TEXT_LOG == "0":
        return
    try:
        with _text_lock, open(_TEXT_LOG, "a", encoding="utf-8") as f:
            f.write(s)
    except OSError:
        pass


_svc_note, _svc_run = S.Service._note, S.Service.run


def _note_ds41(self, n, evs, st=None, rate=None):
    out = []
    for ev in evs:
        if not ev.text:
            continue
        label = _KIND_LABEL.get(ev.kind, ev.kind)
        if label != _text_state["kind"]:
            _text_state["kind"] = label
            out.append(f"\n--- {label} ---\n")
        out.append(ev.text)
    if out:
        _text_write("".join(out))
    return _svc_note(self, n, evs, st, rate)


# a model name ending in one of these (a config alias) = that routing for the request, for the strata_tune keys the
# request doesn't name: -exact = no decode biases (quality mode), -fast = the stronger 0.5 / 0.3 nudge (speed mode); the
# plain name gets the config's --route-bias / --route-bias-file
ROUTE_SUFFIXES = {"-exact": {"route_bias": 0.0, "route_bias_file": 0.0},
                  "-fast": {"route_bias": 0.5, "route_bias_file": 0.3}}


S.Service.PENALTIES = property(lambda self: S.penalty_api.supported(getattr(self.engine, "info", None)))   # 1.0
S.Service.LOOP_RECOVERY = False      # "recover" swaps the other model's effort sentence, which DeepSeek's prompt does not have


def _say_penalties(self, sampling):
    """one line, the first time a request (or the config's "sampling") sets a penalty: what it does here"""
    given = sampling if isinstance(sampling, dict) else {}
    named = S.penalty_api.named({**self.sampling_defaults, **self.shared, **{k: v for k, v in given.items() if v is not None}})
    if not named or getattr(self, "_penalties_said", False) or not self.loaded():   # (not started yet: not known)
        return
    self._penalties_said = True
    named = ", ".join(f"{k}={v}" for k, v in named.items())
    if self.PENALTIES:
        print(f"[strata] {named}: over the answer's last 64 tokens (penalty_last_n: another window, and the thinking too); "
              "not inside tool calls and JSON answers (said once)", flush=True)
    else:
        print(f"[strata] {named}: no effect: {S.penalty_api.why_not(getattr(self.engine, 'info', None))} (said once)", flush=True)


# 1.0: "route_bias" as a plain field of a request (Ollama: in its options), 0 to 1; 0 = exact, as the -exact name.
# "strata_tune" wins over it, and it wins over the model name's suffix
_check_sampling = S.check_request_sampling


def _check_sampling_ds41(req):
    _check_sampling(req)
    v = req.get("route_bias") if isinstance(req, dict) else None
    if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1):
        raise ValueError("route_bias: a number from 0 (exact, slower) to 1; without it the server's own setting is used")
    tune = req.get("strata_tune") if isinstance(req, dict) else None
    for k in ("focus", "focus2") if isinstance(tune, dict) else ():      # (the engine says when no steering file is loaded)
        v = tune.get(k)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 2):
            raise ValueError(f"strata_tune.{k}: a number from 0 (without the steering file) to 2")


S.check_request_sampling = _check_sampling_ds41


def _answer_bias():
    """STRATA_ANSWER_ROUTE_BIAS as the engine gets it (the config's "env" first), or None"""
    try:
        env = json.load(open(sys.argv[sys.argv.index("--config") + 1], encoding="utf-8")).get("env") or {}
    except (ValueError, IndexError, OSError):
        env = {}
    try:
        return max(0.0, float(env.get("STRATA_ANSWER_ROUTE_BIAS", os.environ.get("STRATA_ANSWER_ROUTE_BIAS"))))
    except (TypeError, ValueError):
        return None


_ANSWER_BIAS = _answer_bias()


def _reply_bias(tune, base, answer):
    """what "timings" says of a reply's route bias: the request's own, which holds for all of it, else the server's"""
    v = tune.get("route_bias")
    if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 8:      # (as sampling_keys sends it)
        return {"route_bias": float(v)}
    return {"route_bias": base, **({"route_bias_answer": answer} if answer not in (None, base) else {})}


def _run_ds41(self, ids, thinking, tools, max_new, sampling, cancel, **kw):   # **kw: the server's newer keywords (0.1.44: force=)
    model = sampling.get("model") if isinstance(sampling, dict) else None
    suffix = next((s for s in ROUTE_SUFFIXES if isinstance(model, str) and model.endswith(s)), None)
    plain = sampling.get("route_bias") if isinstance(sampling, dict) else None      # (checked: _check_sampling_ds41)
    if suffix or plain is not None:
        tune = dict(sampling.get("strata_tune") or {}) if isinstance(sampling.get("strata_tune"), dict) else {}
        own = (ROUTE_SUFFIXES[suffix] if plain is None else {} if tune.get("route_bias") is not None else
               ROUTE_SUFFIXES["-exact"] if plain == 0 else {"route_bias": float(plain)})
        for k, v in own.items():
            tune.setdefault(k, v)
        sampling = {**sampling, "strata_tune": tune}
    tune = sampling.get("strata_tune") if isinstance(sampling, dict) and isinstance(sampling.get("strata_tune"), dict) else {}
    def num(k, dflt):
        v = tune.get(k)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e6 else dflt
    self.mode_note = _routing_note(num("route_bias", _ROUTING[0]), num("route_bias_file", _ROUTING[1]),
                                   int(num("route_protect", _ROUTING[2])), int(num("route_pool", _ROUTING[3])))
    _say_penalties(self, sampling)
    t0 = _time.time()
    _text_state["kind"] = None
    _text_write(f"\n\n===== {_time.strftime('%Y-%m-%d %H:%M:%S')}  request: prompt {len(ids):,} tokens, max {max_new}, "
                f"thinking {'on' if thinking else 'off'}, tools {len(tools or [])} =====\n")
    end = "(stream closed)"
    try:
        for item in _svc_run(self, ids, thinking, tools, max_new, sampling, cancel, **kw):
            if item[0] == "done" and isinstance(item[1], dict):
                d = item[1]
                end = f"finish {d.get('finish')}, {d.get('completion_tokens')} tokens"
                if d.get("timings"):
                    item = item[0], {**d, "timings": {**d["timings"], **_reply_bias(tune, _ROUTING[0], _ANSWER_BIAS)}}
            yield item
    finally:
        _text_write(f"\n===== end: {end}, {_time.time() - t0:.1f} s =====\n")


S.Service._note = _note_ds41
S.Service.run = _run_ds41


# ---- 1.0: "parallel": N in the config is --batch N, batch slots that ds41_generate does not have: it refused the option
# and the model did not start
def _parallel_args_ds41(cfg, args):
    n = cfg.get("parallel")
    if n not in (None, False) and (n is True or n != 1):
        print(f'[strata] "parallel": {n!r} is ignored: this engine writes one answer at a time, and several users take turns '
              '("turn_seconds")', flush=True)
    return []


S.parallel_args = _parallel_args_ds41

# ---- 1.0: turn-taking between waiting requests is on for this engine: it keeps the conversations it switches between
S.TURN_SECONDS = 2.0

def _port_taken(argv):
    """the port this start asks for, if another program listens on it already - said before the engine loads, in the
    launcher's words (the server's own check comes after a minute of loading and names --port, which a
    Start DeepSeek.bat user does not pass)"""
    import socket
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv[:-1] else 8095
    host = argv[argv.index("--host") + 1] if "--host" in argv[:-1] else "127.0.0.1"
    try:                                   # Windows lets 127.0.0.1 bind beside a listener on 0.0.0.0 (phone access)
        socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
        return port
    except OSError:
        pass
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host if host not in ("", "0.0.0.0") else "127.0.0.1", port))
        return None
    except OSError as e:
        return port if (getattr(e, "winerror", None) or e.errno) in (10048, 98) else None
    finally:
        s.close()


if __name__ == "__main__":
    for i, v in enumerate(sys.argv[:-1]):   # paths are the caller's; the server runs from Strata's directory
        if v in ("--config", "--tokenizer", "--mcp-config"):
            sys.argv[i + 1] = os.path.abspath(sys.argv[i + 1])
    taken = _port_taken(sys.argv)
    if taken:
        print(f"[strata] Port {taken} is already in use: DeepSeek is probably running already (another window), or "
              f"another program uses it.\n[strata] Close that, or set DS41_PORT in ds41-paths.bat to another port, then "
              f"start again.", file=sys.stderr, flush=True)
        sys.exit(1)
    os.chdir(str(STRATA))
    try:
        sys.exit(S.main())
    except S.EngineDied as e:   # the engine stopped while starting: its reason and log lines, without Python's traceback
        msg = str(e)
        print(f"\n[strata] {msg}", file=sys.stderr, flush=True)
        if "failed to initialize CUDA" in msg or "no cuda backend" in msg:
            print("[strata] CUDA could not start on this PC: it needs NVIDIA driver 580 or newer and an RTX 20 / GTX 16 "
                  "series card or newer (README.md, \"What you need\").", file=sys.stderr, flush=True)
        print("[strata] For a bug report: \"Start DeepSeek (debug).bat\" packs this and everything else needed into one "
              "zip.", file=sys.stderr, flush=True)
        sys.exit(1)
