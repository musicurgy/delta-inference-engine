"""Repetition, frequency and presence penalties for an engine that says `penalties=1` in its INFO line (1.0,
ds41_penalty.hpp): whether they are used, and the GEN keys that carry a request's.

Off unless the config says "sampling_penalties": true or STRATA_SAMPLING_PENALTIES=1 does (0: off, whatever the config
says).  Many clients send small penalties by default; until 1.0 this engine ignored them, and they can spoil long texts
and code.  Off, a request's penalties are accepted and do nothing, as before.

On, they count the reply's tokens, never the prompt's: the last 64 of the answer.  A request that sends penalty_last_n gets
that window, in the thinking too (thinking and answer apart).  They are left out inside tool calls and in an answer that has
to be JSON, and with tools they never make the opening of a call less likely.  Values out of range are brought into it.
STRATA_PENALTIES=0 turns them off in every case.
"""
import os

WINDOW = 65536                      # the longest window (ds41_penalty.hpp kWindow)
NEUTRAL = {"repetition_penalty": 1, "frequency_penalty": 0, "presence_penalty": 0}
RANGES = {"repetition_penalty": (0.1, 10), "frequency_penalty": (-2, 2), "presence_penalty": (-2, 2)}
MARKS = ("strata_reply", "strata_json", "strata_tools")     # the server's own notes in the sampling dict
ENABLED = False                     # configure()


def configure(cfg) -> None:
    global ENABLED
    env = os.environ.get("STRATA_SAMPLING_PENALTIES", "").strip()
    ENABLED = env != "0" if env else (cfg or {}).get("sampling_penalties") is True
    if ENABLED:
        s = (cfg or {}).get("sampling")
        for k, v in named(s if isinstance(s, dict) else {}).items():
            if v != _inside(k, v):
                print(f"[strata] config sampling.{k}={v}: {_inside(k, v)} is used, the nearest value this engine takes", flush=True)


def has(info) -> bool:
    return (info or {}).get("penalties") == 1


def supported(info) -> bool:
    return ENABLED and has(info) and os.environ.get("STRATA_PENALTIES", "1").strip() != "0"


def why_not(info) -> str:
    """Why a penalty does nothing here."""
    if not has(info):
        return "this engine has no repetition, frequency or presence penalty"
    if not ENABLED:
        return 'penalties are off; "sampling_penalties": true in the config or STRATA_SAMPLING_PENALTIES=1 turns them on'
    return "STRATA_PENALTIES=0 turns the penalties off"


def named(sampling) -> dict:
    """The penalties that are set and not neutral (a repetition penalty of 0 or less is none)."""
    s = sampling or {}
    return {k: s[k] for k, off in NEUTRAL.items()
            if isinstance(s.get(k), (int, float)) and not isinstance(s[k], bool) and s[k] != off
            and (k != "repetition_penalty" or s[k] > 0)}


def _inside(k, v):
    lo, hi = RANGES[k]
    return min(hi, max(lo, v))


def clean(req) -> None:
    """A client's request: the marks are the server's to set, and its penalty_last_n wins over its repeat_last_n."""
    if isinstance(req, dict):
        for k in MARKS:
            req.pop(k, None)
        if req.get("penalty_last_n") is not None:
            req.pop("repeat_last_n", None)


def window(sampling):
    """penalty_last_n for the engine; None: not given, 0: no penalties.  llama.cpp's -1 is the whole reply."""
    n = sampling.get("repeat_last_n")           # (a request's 0 and -1 stay under this name: server.check_request_sampling)
    if isinstance(n, bool) or n not in (0, -1):
        n = sampling.get("penalty_last_n")
    if not isinstance(n, int) or isinstance(n, bool):
        return None
    return WINDOW if n < 0 else min(n, WINDOW)


def going_on(sampling, n: int):
    """The settings for the pass that goes on after `n` tokens of the reply, which the prompt now ends with."""
    return {**sampling, "strata_reply": n} if ENABLED and named(sampling) else sampling


def with_tools(sampling):
    """The settings of a reply that may call a tool."""
    return {**sampling, "strata_tools": True} if ENABLED and named(sampling) else sampling


def json_answer(req: dict) -> dict:
    """The request, marked: its answer has to be JSON."""
    return {**req, "strata_json": True} if ENABLED else req


def engine_key(sampling, info) -> str:
    s = sampling or {}
    on = named(s) if supported(info) else None
    if not on:
        return ""
    last, held = window(s), s.get("strata_json") is True
    if last == 0 or (held and last is None):        # (without a window only the answer has them)
        return ""
    keys = "".join(f" {key}={float(_inside(k, on[k]))!r}" for k, key in (
        ("repetition_penalty", "rep_pen"), ("frequency_penalty", "freq_pen"), ("presence_penalty", "pres_pen")) if k in on)
    if last:
        keys += f" pen_last_n={last}"
    if held:
        keys += " pen_answer=0"
    if s.get("strata_tools") is True:
        keys += " pen_tools=1"
    n = s.get("strata_reply")
    if isinstance(n, int) and not isinstance(n, bool) and 0 < n < 2 ** 31:
        keys += f" pen_reply={n}"
    return keys


def without(sampling: dict, info) -> dict:
    """The settings for the older penalty_* keys (other engines): none of them where engine_key speaks."""
    return {k: v for k, v in sampling.items() if k not in NEUTRAL} if supported(info) else sampling
