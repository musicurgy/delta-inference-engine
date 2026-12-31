#!/usr/bin/env python3
"""ds41_local.py - turn a serve config into this machine's config (the Windows launchers and bench scripts).

    ds41_local.py IN.json OUT.json     writes OUT with the settings below filled in, prints what it chose

* ${XO_ROOT} (this repository) and ${DS41_MODELS} (the folder with the model files, default: models/ in this repository;
  set it in ds41-paths.bat) are expanded in every string, as is any other %VAR% / ${VAR} the environment has.
* ${DS41_GGUF} / ${DS41_ENGRAM}: the main model and where the engine reads its Engram tables - both the ds4 Q2 GGUF
  (it carries them), or in an install from before 2026-10-27 the slim copy and DeepSeek's shards in engram/.  Set
  DS41_GGUF, or pick a model with Choose Model.bat (model-choice.txt), to run a GSQ or Unsloth model: an Unsloth GGUF
  reads its own Engram tables, a GSQ build the ds4 Q2 GGUF's.
* ${DS41_EXL3}: a folder of EXL3 routed experts (the quality mode, bertholomus' 2.5 bpw: Choose Model.bat downloads it
  into exl3/ and names the folder in model-choice.txt).  The engine then runs the default GGUF's dense layers and Engram
  with these experts (--exl3 FOLDER, added to the args here).
* "--arena-gib" "auto": the pinned/locked RAM arena that holds the routed experts the GPU cache cannot.  It is sized
  from the installed RAM: total - DS41_RAM_RESERVE_GIB (default 28 GiB, 32 on 128 GB PCs: the engine's own ~12-14 GiB outside the
  arena - dense half, KV, prefill buffers, Engram hot set; measured - plus ~14 GiB for Windows and other programs;
  a 64 GB PC gets about a 35 GiB arena, a 96 GB PC about 67), capped at 140 GiB
  (15,102 of the 15,360 experts; more buys nothing).  192 GB -> 140 GiB, 128 GB -> ~95 GiB: the other experts are
  read from the NVMe drive on demand (O_DIRECT), so less RAM costs speed, not correctness.  DS41_ARENA_GIB=N overrides.
* DS41_LOW_RAM=1 (or =N GiB): a smaller arena with the same quality, for a PC that needs its RAM for other things - the
  arena holds LOW_RAM_FRACTION of the model's experts (UD-IQ2_XXS: 110 of 146 GiB) and the drive's experts are not
  avoided (--route-bias-file 0), so routing is chosen as with the full arena (not bit-identical: the VRAM cache's
  bias still follows timing).  Agreement with DeepSeek measured the same; costs ~10% of writing speed (low_ram_arena).
* "model_name" / "display_name": named after the model file the engine loads (deepseek-v4.1-flash-1017-ds4-q2 /
  -gsq-iq2_xs / -ud-iq1_s ...; "DeepSeek V4.1 Flash · Unsloth UD-IQ1_S"), so /v1/models and the chat page say which
  one runs.  A model_name of your own in the config is kept.  The server answers any model name a client sends.
* "vision" (pictures, on by default since 0.94): DS41_VISION, else vision-choice.txt:
    on (default)      the second card when the Setup card's multi-GPU switch is on and there is one, else the CPU
    cpu               the CPU (no VRAM)
    gpu:N             card N (nvidia-smi's number)
    main (old: gpu)   the engine's card: the fastest, but its ~1.5 GiB come out of the expert cache
    off               text only
  Set up (setup's pictures step: DeepSeek-V4.1-Flash-1017-Vision.gguf in the model folder, PyTorch in .venv - the CUDA
  build only when the choice is a card; DeepSeek's image code ships in tools/v41/vision/deepseek), the server runs
  tools/v41/vision/ds41_vision.py beside the engine and the engine gets --vision.  A card without PyTorch's CUDA build:
  the CPU, said in one line.  On the multi-GPU helper's card the helper holds VISION_GPU_GIB less.  On but not set up:
  one line saying what is missing, and the model starts text only.
  "ds41_local.py --vision-setup" prints what the launchers need: the plan (off / cpu / cuda) and the PyTorch there is.
  "--vision-keep [CHOICE]" prints the choice Enable Pictures.bat saves, "--voice-keep [CHOICE]" Enable Voice.bat's,
  "--torch-state" and "--voice-state cpu|gpu" what a repair has to do.
* "web_tools" (web search for Claude Code / Codex, off by default): the Setup tab's choice (delta-settings.json), unless
  the config has its own block.
"""
import base64
import csv
import ctypes
import glob
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import sysconfig
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cpu_level  # noqa: E402  (same folder)
import ckpt  # noqa: E402  (tools/v41/ckpt.py: the checkpoint table, data/ds41/checkpoints.json)

ROOT =os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ARENA_CAP_GIB = 140
KEEP_ALL_RAM_GIB = 80                                             # below: the drafter keeps fewer experts (96,64,32)
# the checkpoint's row in data/ds41/checkpoints.json (DS41_CHECKPOINT picks another than the default): its file names
try:
    CK = ckpt.row()
except ckpt.TableError as _e:
    sys.exit(f"ds41_local: {_e}")
_DE = CK.get("derived") or {}
Q2_FILE = ((CK.get("models") or {}).get("ds4_q2") or {}).get("file") or ""
SLIM_FILE = ((CK.get("models") or {}).get("ds4_q2") or {}).get("slim") or ""


def keep_values(de):
    """(small, big) STRATA_DSPARK_KEEP values for a checkpoint row's "derived" block: <keep file>:96,64,32 (below
    KEEP_ALL_RAM_GIB) and <keep file>:112,80,48 (Start DeepSeek.bat's value on cards of 22 GB+); (None, None) when the
    row has no keep file (keep null: the drafter keeps all its experts)."""
    k = (de or {}).get("keep")
    return (f"{k}:96,64,32", f"{k}:112,80,48") if k else (None, None)


DSPARK_KEEP_SMALL, DSPARK_KEEP_BIG = keep_values(_DE)
# engine settings for this model, carried in the config's "env" (the server starts the engine with them - this script's
# own environment does not reach it)
ENGINE_ENV = {}
BIG_ARENA_CAP_GIB, BIG_RAM_RESERVE_GIB = 158, 20.0   # files with bigger experts (below: measured)
FULL_ARENA_CAP_GIB = 147   # UD-IQ2_XXS on 192 GB: holds every expert (146.4 GiB as loaded).  It was 150, with the same RAM
                           # used: the engine allocates what it loads (ds41_moe.cpp), the size is only an upper limit


def full_arena(experts, total):
    """the arena (GiB) that holds all `experts` GiB of a split file whose experts are a little over ARENA_CAP_GIB, on a PC
    with `total` GiB of RAM: at most FULL_ARENA_CAP_GIB, with BIG_RAM_RESERVE_GIB kept back"""
    return min(FULL_ARENA_CAP_GIB, math.ceil(experts) + 4, int(total - BIG_RAM_RESERVE_GIB))


def page_settings():
    """delta-settings.json: the chat page's Setup card (setup_panel.py)"""
    try:
        with open(os.path.join(ROOT, "delta-settings.json"), encoding="utf-8-sig") as f:
            s = json.load(f)
        return s if isinstance(s, dict) else {}
    except (OSError, ValueError):
        return {}


def page_access(cfg, s):
    """the chat page's Setup tab: "Use from your phone" listens on every network (0.0.0.0) with an API key - the key
    already in the config, else the one the switch made (delta-settings.json, not in git); off: the config's own host
    (this PC only by default).  "auto_pause_mib" (0 = off) goes into the config as well."""
    if s.get("phone") and (cfg.get("api_key") or s.get("phone_key")):
        if not cfg.get("api_key"):
            cfg["api_key"] = s["phone_key"]
        if str(cfg.get("host") or "127.0.0.1") in ("127.0.0.1", "localhost", "::1"):
            cfg["host"] = "0.0.0.0"
        print(f"ds41_local: Setup tab: reachable from other devices on this network (port {os.environ.get('DS41_PORT', '8080')}, "
              "API key required)")
    if isinstance(s.get("auto_pause_mib"), int) and s["auto_pause_mib"] > 0:
        cfg["auto_pause_mib"] = s["auto_pause_mib"]
    page_web(cfg, s)


WEB_KEY_FIELD = {"keenable": "keenable_api_key", "brave": "brave_api_key", "tavily": "tavily_api_key"}
WEB_NAMES = {"keenable": "Keenable", "brave": "Brave", "tavily": "Tavily", "searxng": "your SearXNG"}


def page_web(cfg, s):
    """the Setup tab's web search choice -> the config's "web_tools" block (serve/websearch.py).  The config's own block
    wins; a choice that cannot run (no key, no address) is said in one line and the model starts without web search."""
    w = s.get("web_search") if isinstance(s.get("web_search"), dict) else {}
    b = w.get("search")
    if b not in WEB_NAMES:
        return
    if cfg.get("web_tools"):
        print('ds41_local: web search: the config\'s own "web_tools" block is used, not the Setup tab\'s choice')
        return
    keys = w.get("keys") if isinstance(w.get("keys"), dict) else {}
    block = {"search": b, "fetch": w.get("fetch") is True}
    if keys.get(b) and b in WEB_KEY_FIELD:
        block[WEB_KEY_FIELD[b]] = str(keys[b])
    if b == "searxng":
        block["searxng_url"] = str(w.get("searxng_url") or "")
    if (b in ("brave", "tavily") and not keys.get(b)) or (b == "searxng" and not block["searxng_url"]):
        print(f"ds41_local: web search {WEB_NAMES[b]} has no {'address' if b == 'searxng' else 'API key'} - "
              "web search off (the Setup tab sets it)")
        return
    cfg["web_tools"] = block
    note = " - Keenable logs each query and your IP address" if b == "keenable" else ""
    print(f"ds41_local: web search on ({WEB_NAMES[b]}{', and reading pages' if block['fetch'] else ''}){note}; "
          "the Setup tab turns it off")


# Below LOW_RAM_GIB the 1-bit Unsloth files run at route bias 0.10 instead of the config's 0.28: fewer of their experts
# fit the RAM, and 0.28 then costs agreement (measured, real 64 / 96 GB, release engine: UD-IQ1_S 88.8 / 89.6% top-1 at
# 0.10 vs 86.6 / 87.9% at 0.28; UD-IQ1_M 89.9 / 90.0% vs 87.7 / 89.6%), while 0.10 still writes faster than UD-IQ2_XXS at
# 0.28 (UD-IQ1_S 39.9 / 44.9 vs 35.3 / 40.9 tok/s at the default sampling).  UD-IQ2_XXS and the others keep 0.28.
LOW_RAM_GIB = 110
LOW_RAM_BIAS = "0.10"


def low_ram_bias(gguf, ram_gib, cid=None):
    """ckpt.iq2_bias_64's for 1214's UD-IQ2_XXS with 64 GB, LOW_RAM_BIAS for an Unsloth UD-IQ1_S / UD-IQ1_M file, or 1214's UD-IQ2_XXS, on a PC under LOW_RAM_GIB, else "" (the
    config's bias).  It also keeps the checkpoint row's speed_env out (checkpoint_speed): no light-expert skip, and the drive
    penalty holds in the answer too, where much of the model is on the drive."""
    if ckpt.iq2_bias_64(gguf, cid, ram_gib):
        return ckpt.iq2_bias_64(gguf, cid, ram_gib)
    name = os.path.basename(str(gguf or "")).upper()
    # rounded like pick_model.ram_gb(), so the Setup card's default and the launcher agree right at the line
    if ram_gib is not None and round(ram_gib) < LOW_RAM_GIB and (
            re.search(r"UD-IQ1_[SM]\b", name) or str(cid) == "1214" and re.search(r"UD-IQ2_XXS\b", name)):
        return LOW_RAM_BIAS
    return ""


# DS41_LOW_RAM (12-14, measured on 192 GB, UD-IQ2_XXS 1017, 0.95.1): the arena at 124 / 110 GiB instead of 150 (then the default there) with the
# file penalty off kept the agreement with DeepSeek's answers (general 90.66 / 91.27% vs 90.70%, code + maths 94.19 /
# 94.82% vs 94.38%; NLL and KL the same) - the file penalty (--route-bias-file 0.3) is what costs agreement on a smaller
# arena (124 GiB with it: NLL 0.385 vs 0.378, KL 0.137 vs 0.133).  The engine committed 155 / 141 GiB instead of 176 and
# wrote 42.2 / 41.1 tok/s vs 45.6 (two 150 runs: 46.5 / 44.8): about one expert read from the drive per written token.
LOW_RAM_FRACTION = 0.75
LOW_RAM_MIN_GIB = 16


def low_ram_arena(arena, experts, env):
    """(arena GiB or None, line) for DS41_LOW_RAM: "1" / "on" = LOW_RAM_FRACTION of the routed experts (experts unknown:
    unchanged), a number = that many GiB (at least LOW_RAM_MIN_GIB).  None = leave the arena and the file penalty as
    they are: the switch is off, or the arena is already that small (a smaller PC: there the file tier is large and
    the drive's experts stay avoided, as before - turning that off costs far more speed).  DS41_ARENA_GIB wins over
    the size; the file penalty still goes to 0 when the switch takes effect."""
    v = str(env.get("DS41_LOW_RAM", "")).strip().lower()
    if v in ("", "0", "off", "no", "false"):
        return None, ""
    if v in ("1", "on", "yes", "true"):
        if not experts:
            return None, "ds41_local: DS41_LOW_RAM - the model's expert size is unknown here: arena unchanged"
        target = max(LOW_RAM_MIN_GIB, round(experts * LOW_RAM_FRACTION))
    else:
        try:
            target = float(v)
        except ValueError:
            sys.exit(f"ds41_local: DS41_LOW_RAM={v!r} - use 1 (or a size in GiB, at least {LOW_RAM_MIN_GIB})")
        if target < LOW_RAM_MIN_GIB:
            sys.exit(f"ds41_local: DS41_LOW_RAM={v} - at least {LOW_RAM_MIN_GIB} GiB")
    if env.get("DS41_ARENA_GIB", "").strip():
        target = arena
    elif arena is not None and arena <= target:
        return None, (f"ds41_local: DS41_LOW_RAM - the arena is already {arena:g} GiB (at most {target:g}): unchanged")
    return target, (f"ds41_local: low RAM: arena {target:g} GiB" + (f" (of {experts:.1f} GiB of experts)" if experts else "") +
                    ", the drive's experts not avoided (--route-bias-file 0): the same quality, ~10% slower")


# checkpoints with one setting instead of Fast / Quality (the Setup card then shows Standard and Most exact): 1214's own
# setting is a gentle 0.10 already, so a stronger or weaker nudge is nothing to ask the user about
ONE_SETTING = ("1214",)


def route_bias_choice(settings, gguf, ram_gib, cid=None):
    """(bias, why) from the Setup card's switch: Quality = 0.10, Most exact = 0, Fast = "" (the config's 0.28).  A switch
    the user never set (no "mode_chosen"; before 0.95 the page saved "fast" on every Apply) takes this PC's default:
    LOW_RAM_BIAS for a 1-bit file under LOW_RAM_GIB, else the config's.  bias "" = the config's.
    `cid` in ONE_SETTING: a saved Fast / Quality (chosen for 1017) does not change the bias, only Most exact does
    (Quality also means that nothing is skipped, saved_quality_env, and 0.10 where ckpt.iq2_bias_64 has more)."""
    mode = (settings or {}).get("mode")
    one = cid in ONE_SETTING
    quality = one and mode == "balanced"
    if one and mode in ("fast", "balanced"):
        mode = None
    if mode == "balanced":
        return "0.10", "Setup card: quality (route bias 0.10)"
    if mode == "exact":
        return "0", "Setup card: most exact"
    if mode == "fast" and (settings or {}).get("mode_chosen"):
        return "", ""
    rb = low_ram_bias(gguf, ram_gib, cid)
    if rb and quality:   # a saved Quality leans no more than usual
        rb = LOW_RAM_BIAS
    return rb, (f"{ram_gib:.0f} GiB of RAM, a {'2' if 'UD-IQ2' in os.path.basename(str(gguf or '')).upper() else '1'}-bit model: route bias {rb} ("
                + ("DS41_ROUTE_BIAS overrides" if one else "the Setup card's Fast or DS41_ROUTE_BIAS override") + " it)" if rb else "")


def saved_quality_env(settings, cid, env):
    """(engine env, launcher lines): someone who chose Quality (on 1017, or before an update) gets no light-expert skip
    on a ONE_SETTING checkpoint either; the Setup card says so.  The user's own STRATA_EXPERTS_SKIP_W wins."""
    if cid not in ONE_SETTING or (settings or {}).get("mode") != "balanced" or "STRATA_EXPERTS_SKIP_W" in env:
        return {}, []
    return {"STRATA_EXPERTS_SKIP_W": "0"}, ["ds41_local: Setup card: Quality was chosen: no light experts are skipped"]


def with_quality(ck_env, q_env):
    """the checkpoint row's engine env under a saved Quality (saved_quality_env): no skip, so the row's route bias stays flat"""
    return {**{k: v for k, v in ck_env.items() if not (q_env and k in ROWS_GROUP)}, **q_env}


def high_bias_warning(cid, env):
    """one line when 1214 runs with DS41_ROUTE_BIAS above 0.20 (0.95's 0.28 line left in ds41-paths.bat), else "" """
    try:
        rb = float(env.get("DS41_ROUTE_BIAS", ""))
    except ValueError:
        return ""
    if cid != "1214" or rb <= 0.20:
        return ""
    return (f"ds41_local: WARNING - DS41_ROUTE_BIAS={rb:g} is too high for 1214 and costs answer quality (at 0.28 about 10 "
            "points on our 99-question test).  Remove that line from ds41-paths.bat: 1214 then uses its own setting")


# a checkpoint row's speed-mode engine vars that go together: when the user sets one of a group, the row sets none of it
# (the engine reads an unset STRATA_ANSWER_ROUTE_BIAS_FILE as the answer bias itself)
SPEED_ENV_GROUPS = (("STRATA_ANSWER_ROUTE_BIAS", "STRATA_ANSWER_ROUTE_BIAS_FILE"),)
# a row with STRATA_ROUTE_BIAS_ROWS (0/0: no route bias while writing, stronger skips instead): one without the others is either
# as slow as exact routing or skips on top of the full bias, so they go together too
ROWS_GROUP = ("STRATA_ROUTE_BIAS_ROWS", "STRATA_EXPERTS_SKIP_W", "STRATA_EXPERTS_SKIP_ROWS", "STRATA_RB_MARGIN")


def checkpoint_speed(ck, env, rb):
    """(bias, engine env, launcher lines) for a checkpoint row's speed mode: its "route_bias", "route_margin" and
    "speed_env" (data/ds41/checkpoints.json).  The row applies only when `rb` (DS41_ROUTE_BIAS, else the Setup card or
    this PC's default) is empty; each engine var only when the user has not set it in `env` (a SPEED_ENV_GROUPS group
    only when the user set none of it).  A row without "route_bias" returns "" = the config's bias.
    1214 (12-25): flat 0.10 while thinking (0.20 before: twice the thinking loss), 0.10 for the answer (STRATA_ANSWER_ROUTE_BIAS,
    its file part 0), light-expert skip 0.10, no margin.  1017: flat 0.28, nothing else."""
    out, lines = {}, []
    if rb:
        return rb, out, lines
    cid = ck.get("id", "?")
    if ck.get("route_margin") is not None and "STRATA_RB_MARGIN" not in env:
        # a speed mode with a margin: the bias only breaks near-ties (|score - cutoff| < margin)
        out["STRATA_RB_MARGIN"] = str(ck["route_margin"])
        lines.append(f"ds41_local: checkpoint {cid}: route bias margin {ck['route_margin']} (only near-ties move)")
    se = ck.get("speed_env")
    if isinstance(se, dict):
        for k, v in se.items():
            group = next((g for g in SPEED_ENV_GROUPS + ((ROWS_GROUP,) if ROWS_GROUP[0] in se else ()) if k in g), (k,))
            if k.startswith("STRATA_") and not any(g in env for g in group):
                out[k] = str(v)
                lines.append(f"ds41_local: checkpoint {cid}: {k}={v} (its speed mode)")
    if ck.get("route_bias") is not None:
        # the checkpoint's own speed-mode bias: the config's 0.28 was tuned on 1017
        rb = str(ck["route_bias"])
        lines.append(f"ds41_local: checkpoint {cid}: route bias {rb} (its own speed-mode setting)")
    return rb, out, lines


def checkpoint_env(ck, env):
    """(engine env, launcher lines) a checkpoint row asks for whatever the speed mode is: its "engine_env"
    (data/ds41/checkpoints.json), each var only when the user has not set it in `env`.
    1214: STRATA_SINK_GUARD (its thinking-off replies broke after "How can" with exact routing too)."""
    out = {k: str(v) for k, v in (ck.get("engine_env") or {}).items() if k.startswith("STRATA_") and k not in env}
    return out, [f"ds41_local: checkpoint {ck.get('id', '?')}: {k}={v}" for k, v in out.items()]


def focus_env(ck, env):
    """(engine env, launcher lines) for STRATA_FOCUS=<steering file> and STRATA_FOCUS2=<a second one, subtracted> (ds41-paths.bat or
    the config's "env"; off by default): the full paths and the model's checkpoint, which the engine compares with the files'.
    A file that is not there is left out."""
    out, lines = {}, []
    for k in ("STRATA_FOCUS", "STRATA_FOCUS2"):
        p = str(env.get(k) or "").strip().strip('"').strip()
        if not p:
            continue
        full = os.path.join(ROOT, p).replace("\\", "/")   # (an absolute path stays as it is)
        if not os.path.isfile(full):
            out[k] = ""
            lines.append(f"ds41_local: WARNING - {k}: {full} is not there: the model runs without it")
            continue
        out[k] = full
        lines.append(f"ds41_local: {k}: {os.path.basename(full)} shortens the thinking and changes the answers")
        if not str(env.get("STRATA_FOCUS_CKPT") or "").strip() and ck.get("id"):
            out["STRATA_FOCUS_CKPT"] = str(ck["id"])
    return out, lines


def ram_gib():
    """(installed, free) RAM in GiB; free = what Windows can hand out now (its file cache counts as free)"""
    if os.name == "nt":
        class MS(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                        ("avail", ctypes.c_ulonglong), ("tpage", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong),
                        ("tvirt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong), ("aext", ctypes.c_ulonglong)]
        m = MS()
        m.len = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.total / 2**30, m.avail / 2**30
    page = os.sysconf("SC_PAGE_SIZE") / 2**30
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            free = next(int(x.split()[1]) / 2**20 for x in f if x.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        free = os.sysconf("SC_AVPHYS_PAGES") * page
    return page * os.sysconf("SC_PHYS_PAGES"), free


def total_ram_gib():
    return ram_gib()[0]


ENGINE_RAM_GIB = 16     # what the engine needs beside the expert arena (ram_reserve below: ~16 GiB, measured)
ENGINE_FLOOR_GIB = 3    # the engine refuses an arena that would leave less than this free (ds41_moe.hpp, mem_floor_gib)


def ram_needed(arena, experts):
    """GiB of RAM a start takes.  The arena holds at most the model's experts (GiB, None: unknown)."""
    return (min(arena, experts) if experts else arena) + ENGINE_RAM_GIB


def free_ram_warning(free, need):
    """one line when the free RAM (GiB) is less than the start needs (ram_needed), else "".  Said only: the arena stays
    as it is."""
    if free >= need:
        return ""
    fit = int(free - ENGINE_RAM_GIB)
    what = "the engine will probably refuse to start" if free < need - ENGINE_RAM_GIB + ENGINE_FLOOR_GIB else "Windows may run short and slow down"
    return (f"ds41_local: WARNING - {free:.0f} GiB of RAM are free and this start needs about {need:.0f}: {what}.  Close other "
            "big programs" + (f", or set DS41_ARENA_GIB={fit} in ds41-paths.bat (slower)" if fit >= LOW_RAM_MIN_GIB else ""))


def settled_free_ram(need, wait=2.0, tries=5):
    """the free RAM in GiB; while it is under `need` and still rising (an engine that just stopped gives its RAM back over
    some seconds), it is read again"""
    free = ram_gib()[1]
    for _ in range(tries):
        if free >= need:
            break
        time.sleep(wait)
        now = ram_gib()[1]
        rising, free = now > free + 1, now
        if not rising:
            break
    return free


# What a start takes beside the experts, in GiB of RAM (12-24, from saved runs: free RAM before a start - lowest free RAM
# of one sample each 30 s under load - the arena).  All experts in RAM: 192 GB, 20 minutes of mixed load with pictures on, 14.6.  Some on the
# drive (the prompt read-ahead's two buffers come on top): 15.2 at an arena of 130 with pictures, 14.3 on a 128 GB budget
# without (64 and 96 GB budgets with short prompts only: 9.5-11).  The resident picture encoder is 2.4 of it (it commits 3.9).  The parts: the drafter file's pages 2.7 (3.9 until its read-ahead left out the experts the load does not take), the
# prompt path's drive buffers 2, embeddings 0.7, CUDA and the driver ~1.5, the rest conversations and small buffers.
SIDE_GIB, SIDE_TIER_GIB, PICTURES_GIB = 12.0, 14.0, 2.4
# (Up to 5 more for half a minute after a stopped prompt, seen on 12-22, is gone: the expert cache grew back on the card before
# the stopped read had freed its buffers, and Windows moved 4-5 GiB of the card's memory to RAM.  The order is right since.)
LEAN_GIB = 4.0           # DS41_RAM_LEAN: the drafter's pages (2.7 at least) and the drive buffers (1.5-2), less rounding
FREE_WARN_GIB = 6.0      # less than this and a browser with some tabs already pushes Windows to its page file
FREE_WARN_SMALL_GIB = 3.0   # 64 / 96 GB PCs: the default leaves about 6 with 8 in use, and runs there took 3-4 less than SIDE_TIER_GIB
# Always, unless the user set the variable (0 turns one off): the RAM that does nothing once the engine runs.  1024 is the prompt
# buffers' own size, so they only shrink where no expert is on the drive - nothing reads them there.
IDLE_RAM_ENV = {"STRATA_DSPARK_TRIM": "1", "STRATA_CHUNK_BOUNCE_MIB": "1024"}
LEAN_ENV = {"STRATA_DSPARK_TRIM": "1", "STRATA_CHUNK_BOUNCE_MIB": "256", "STRATA_SERVE_CACHE_GIB": "4", "STRATA_RAM_WARN_GIB": "6"}


def is_on(v):
    return str(v or "").strip().lower() not in ("", "0", "off", "no", "false")


def ram_lean(env):
    """DS41_RAM_LEAN=1 (off by default): the engine gives back the RAM it does not need, with every expert where it was -
    the variables to add (one the user set stays).  Pictures then load with the first picture too (vision_lazy)."""
    return {k: v for k, v in LEAN_ENV.items() if not env.get(k, "").strip()} if is_on(env.get("DS41_RAM_LEAN")) else {}


def idle_ram(env):
    """IDLE_RAM_ENV's variables the user did not set"""
    return {k: v for k, v in IDLE_RAM_ENV.items() if not env.get(k, "").strip()}


def side_gib(arena, experts, pictures=False, lean=False):
    """GiB a running engine takes beside the experts it holds in RAM"""
    tier = experts is None or arena < experts
    return (SIDE_TIER_GIB if tier else SIDE_GIB) - (LEAN_GIB if lean else 0) + (PICTURES_GIB if pictures else 0)


def ram_line(free, arena, experts, pictures=False, lean=False):
    """the start's RAM line: what is free now, what this start takes, what other programs keep"""
    held = min(arena, experts) if experts else arena
    side = side_gib(arena, experts, pictures, lean)
    left = free - held - side
    line = (f"ds41_local: RAM: {free:.0f} GiB free now, this start takes about {held + side:.0f} (experts {held:.0f}, the rest "
            f"{side:.0f}): about {max(0.0, left):.0f} GiB stay free for other programs")
    if left >= (FREE_WARN_GIB if held >= 90 else FREE_WARN_SMALL_GIB):
        return line
    return (line + ".  WARNING: that is little - Windows may slow down or end a program.  Close big programs, or set in "
            "ds41-paths.bat " + ("" if lean else "DS41_RAM_LEAN=1 (about 4 GiB less, 6 with pictures on) or ") +
            f"DS41_KEEP_FREE_GIB={FREE_WARN_GIB + 4:.0f} (fewer experts in RAM, slower)")


def keep_free_arena(arena, experts, free, env, pictures=False, lean=False):
    """(arena GiB or None, line) for DS41_KEEP_FREE_GIB=N (off by default): the largest arena, up to the usual one, that
    leaves about N GiB of the RAM free now to other programs.  None = unchanged.  DS41_ARENA_GIB wins."""
    v = str(env.get("DS41_KEEP_FREE_GIB", "")).strip()
    if v.lower() in ("", "0", "off", "no", "false") or arena is None:
        return None, ""
    try:
        keep = float(v)
        if not 0 < keep < 1024:
            raise ValueError
    except ValueError:
        sys.exit(f"ds41_local: DS41_KEEP_FREE_GIB={v!r} - a number of GiB, e.g. 16")
    if env.get("DS41_ARENA_GIB", "").strip():
        return None, "ds41_local: DS41_KEEP_FREE_GIB is not used: DS41_ARENA_GIB sets the size"
    held = min(arena, experts) if experts else arena
    if free - held - side_gib(arena, experts, pictures, lean) >= keep:
        return None, f"ds41_local: DS41_KEEP_FREE_GIB={keep:g}: {arena:g} GiB of experts already leave that much free"
    # below the usual size some experts are on the drive, whatever the size: the drive buffers count
    fit = int(free - keep - side_gib(0, None, pictures, lean))
    low = fit < LOW_RAM_MIN_GIB
    fit = max(LOW_RAM_MIN_GIB, fit)
    if fit >= held:
        return None, f"ds41_local: DS41_KEEP_FREE_GIB={keep:g}: not reachable by a smaller size: arena unchanged"
    return float(fit), (f"ds41_local: DS41_KEEP_FREE_GIB={keep:g}: arena {fit} GiB instead of {arena:g} ({free:.0f} GiB free now)"
                        + (" - the smallest size; less than that stays free" if low else "") + ": more experts on the drive, slower")


def pictures_resident():
    """will the picture encoder run on the CPU from the start?"""
    try:
        return vision_place(vision_choice())[0] == "cpu" and not vision_lazy()
    except Exception:
        return True


def drafter_keep(ram_gib, env, de=None):
    """STRATA_DSPARK_KEEP for the engine, or None (as the launcher left it): the smaller counts (DSPARK_KEEP_SMALL,
    96,64,32) below KEEP_ALL_RAM_GIB when the launcher left the variable unset or empty, or at its 22 GB+ value, and the
    drafter runs.  None too when the checkpoint row (`de`, default this checkpoint's "derived") has no keep file."""
    small, big = keep_values(de) if de is not None else (DSPARK_KEEP_SMALL, DSPARK_KEEP_BIG)
    if not small:
        return None
    if ram_gib < KEEP_ALL_RAM_GIB and env.get("STRATA_SERVE_DSPARK") and env.get("STRATA_DSPARK_KEEP", "").strip() in ("", big):
        return small
    return None


def pick_note(model, ram_gib):
    """one line for someone whose PC has 60 to under 110 GiB of RAM and runs UD-IQ1_M, the pick there before 12-30: it stays
    (pick_model.pick_for is only asked for a new download), and UD-IQ2_XXS is what is recommended now.  Else "" """
    if not 60 <= round(ram_gib) < LOW_RAM_GIB or "UD-IQ1_M" not in os.path.basename(str(model or "").replace("\\", "/")).upper():
        return ""
    return ("ds41_local: note - your 1-bit model (UD-IQ1_M) stays in use.  For this much RAM the 2-bit UD-IQ2_XXS of 1214 is now "
            "recommended: slower, closer to the full model (Choose Model.bat, 301 GB)")


def small_pin(ram_gib, env):
    """"auto" for the engine in place of Start DeepSeek.bat's 48 GiB of pinned RAM (cards of 14 to under 20 GB) on a PC under
    110 GiB, else None.  Windows lets a card use about half of the RAM.  48 is more than the 35 GiB arena of a 64 GB PC (so all of
    it was pinned, or slices up to the driver's refusal) and all of a 96 GB PC's half: nothing is left there for the buffers
    that come later.  "auto" stops 4 GiB before that limit, as on bigger cards.  A size of the user's own stays."""
    pin = env.get("STRATA_ARENA_PIN_GIB", "").strip()
    return "auto" if pin == "48" == env.get("LAUNCHER_PIN", "").strip() and ram_gib < 110 else None


BIG_CARD_MIB = 24000   # nvidia-smi's MiB of a 24 GB card: 24564 (RTX 4090), 24576 (3090), 24463 (5090 laptop)


def big_card(vram):
    """24 GB of VRAM or more (`vram`: VRAM_MIB, "" = unknown).  Measured on 24 GB (RTX 3090) only; a 32 GB card gets the same
    settings: they need room, and it has more - until 1.0 it fell back to what an unknown card gets."""
    return vram.isdigit() and int(vram) >= BIG_CARD_MIB


def pin_live(ram_gib, gguf, ck, env, remote=False):
    """STRATA_PIN_LIVE for the engine ("4"), or None (nothing set).  Windows pins only about half of the RAM; with it the
    experts a conversation keeps missing move into the pinned part.  Only where it was measured: 110 to under 170 GiB of
    RAM with one card of 20 GB or more (VRAM_MIB, Start DeepSeek.bat) and UD-IQ2_XXS of 1017 / 1214, or 170 to under
    200 GiB with a card of 24 GB or more and 1214's, or 60 to under 110 GiB with 1214's UD-IQ1_M or UD-IQ2_XXS and such a card (12-24, RAM budgets of
    64 and 96 GB on a larger PC); the drafter on, no DS41_LOW_RAM.  A value of the user's, 0 too, always wins."""
    if "STRATA_PIN_LIVE" in env or remote or env.get("DS41_EXL3", "").strip():
        return None
    if env.get("DS41_LOW_RAM", "").strip().lower() not in ("", "0", "off", "no", "false"):
        return None
    if not env.get("STRATA_SERVE_DSPARK", "").strip() or str(ck) not in ("1017", "1214"):
        return None
    name = os.path.basename(str(gguf or "").replace("\\", "/"))
    vram = env.get("VRAM_MIB", "").strip()
    if not vram.isdigit():
        return None
    if "UD-IQ3_XXS" in name:   # ckpt.THREE_BIT's "pin"
        return ckpt.three_bit(name, ck, ram_gib).get("pin") if big_card(vram) else None
    if "UD-IQ1_M" in name:
        return "4" if 60 <= ram_gib < 110 and big_card(vram) and str(ck) == "1214" else None
    if "UD-IQ2_XXS" not in name:
        return None
    if 110 <= ram_gib < 170 and int(vram) >= 20000:
        return "4"
    if (60 <= ram_gib < 110 or 170 <= ram_gib < 200) and big_card(vram) and str(ck) == "1214":
        return "4"
    return None


# PCs with experts on the drive, reading prompts (small_pc_prompts).
# The drive reads the next layer's experts from 128 tokens on, and up to 1.5 GiB of them: on by default on the RAM sizes named here
# (RAM_CLASSES), where it was measured; () = nowhere.  12-30, limits of a 64 GB PC, UD-IQ1_M, two starts each way: first word of
# 4,000 new tokens 12.88 -> 11.56 s, of 8,000 14.24 -> 12.19 s; writing and the lowest free RAM the same.
# 96 GB, UD-IQ2_XXS: 4,000 11.58 -> 10.40 s, 8,000 12.54 -> 10.90 s (UD-IQ1_M there: 1-3%); lowest free RAM the same.
SMALL_PC_READ_AHEAD = ("64", "96")
SMALL_READ_AHEAD_FILES = ("UD-IQ1_M", "UD-IQ2_XXS")
SMALL_PC_CHUNK_CPU = False     # 64 / 96 GB, UD-IQ1_M: experts few tokens of a prompt need run on the processor (STRATA_CHUNK_CPU); off
# The same pinned RAM as before (3.5 GiB): 2 x 256 MiB for the reads on demand + 2 x 1536 for the read-ahead, not 2 x 1024 + 2 x 768.
SMALL_READ_AHEAD_ENV = {"STRATA_PREFILL_READAHEAD_NARROW": "1", "STRATA_BM_PREFILL_READAHEAD_MIB": "1536",
                        "MIMO_CHUNK_STAGE_MIB": "256", "STRATA_PREFILL_READAHEAD_FIT": "1"}
SMALL_CHUNK_CPU_ENV = {"STRATA_CHUNK_CPU": "3", "STRATA_CHUNK_CPU_BIG": "6", "STRATA_CHUNK_CPU_MAXN": "6144"}   # 0.7 GiB of rows, not 1.9


def small_pc_prompts(ram_gib, tier, gguf, ck, env, remote=False, own=None):
    """The engine variables that read prompts faster with one card of 24 GB or more, 1214's UD-IQ1_M or UD-IQ2_XXS and experts on
    the drive (`tier`), each part behind its switch above.  Not on smaller cards: their pieces on demand are 256 MiB already
    (small_card_prompts), so 1.5 GiB ones ahead would pin 1.5 GiB more RAM.  The read-ahead's variables: one the user set stays,
    and none is set with STRATA_BM_PREFILL_READAHEAD=0; with a MIMO_CHUNK_STAGE_MIB of the user's over 256 the read-ahead
    keeps its usual size, so that no more RAM is pinned than before.  STRATA_CHUNK_CPU: Start DeepSeek.bat sets
    3 / 6 / 16384 on every PC; empty or 0 = the user turned it off, and a value in the config's own "env" (`own`) stays."""
    vram = env.get("VRAM_MIB", "").strip()
    name = os.path.basename(str(gguf or "").replace("\\", "/"))
    if remote or not tier or not big_card(vram) or str(ck) != "1214" or env.get("DS41_EXL3", "").strip():
        return {}
    out = {}
    if any(RAM_CLASSES[c][0] <= ram_gib < RAM_CLASSES[c][1] for c in SMALL_PC_READ_AHEAD) and any(f in name for f in SMALL_READ_AHEAD_FILES) \
            and env.get("STRATA_BM_PREFILL_READAHEAD", "1").strip() not in ("", "0"):
        out.update({k: v for k, v in SMALL_READ_AHEAD_ENV.items() if k not in env})
        stage = str(env.get("MIMO_CHUNK_STAGE_MIB", "256")).strip()
        if not stage.isdigit() or int(stage) > 256:
            out.pop("STRATA_BM_PREFILL_READAHEAD_MIB", None)
    own = own or {}
    if SMALL_PC_CHUNK_CPU and 60 <= ram_gib < 110 and "UD-IQ1_M" in name and "STRATA_CHUNK_CPU" not in own and env.get("STRATA_CHUNK_CPU", "").strip() not in ("", "0"):
        out.update({k: v for k, v in SMALL_CHUNK_CPU_ENV.items() if k not in own})
    return out


WIDE_PROMPT_BATCH = 25344
WIDER_PROMPT_BATCH = 30208   # STRATA_PROMPT_SWEEP_POOL=1 (off by default): 59 sub-batches of 512


def long_prompt_batch(ram_gib, gguf, ck, args, env, remote=False):
    """The --prompt-batch for prompts longer than the config's 16384 tokens where a wider one was measured, or None (the
    config's).  12-23, 192 GB + RTX 3090, 1214 UD-IQ2_XXS: 47K-token prompts +7%, 120K +9.5%, writing the same; over 49K tokens of
    unseen text the loss moved by +0.11% (95%: -0.20 .. +0.41%), as much as between 8192 and 16384.  Only there: 170 GiB of RAM
    or more, one card of 24 GB or more, no DS41_LOW_RAM.  The engine takes only what fits the free VRAM.  A width of the user's
    (DS41_PROMPT_BATCH, STRATA_PROMPT_BATCH, STRATA_PROMPT_SWEEP_PB) always wins.
    STRATA_PROMPT_SWEEP_POOL=1 (not measured yet): 30208, which the engine then sizes by its counted budget: about 13.5 GiB
    with every buffer, of the 15.5 GiB a long prompt finds free on that card."""
    env = with_new_names(env)
    if remote or any(str(env.get(k, "")).strip() for k in ("DS41_PROMPT_BATCH", "STRATA_PROMPT_BATCH", "STRATA_PROMPT_SWEEP_PB",
                                                            "DS41_EXL3")):
        return None
    if env.get("DS41_LOW_RAM", "").strip().lower() not in ("", "0", "off", "no", "false"):
        return None
    if str(ck) != "1214" or "UD-IQ2_XXS" not in os.path.basename(str(gguf or "").replace("\\", "/")):
        return None
    vram = env.get("VRAM_MIB", "").strip()
    if not big_card(vram) or ram_gib < 170:
        return None
    if "--prompt-batch" not in args[:-1] or args[args.index("--prompt-batch") + 1] != "16384":
        return None
    return WIDER_PROMPT_BATCH if env.get("STRATA_PROMPT_SWEEP_POOL", "").strip()[:1] not in ("", "0") else WIDE_PROMPT_BATCH


# 12 and 16 GB cards, reading prompts: True = on by default there (small_card_prompts).  On since it was measured;
# DS41_SMALL_CARD_PROMPTS=1 / 0 decides for one start.
SMALL_CARD_PROMPTS = True
# With the usual settings a 12 GB card reads a prompt 512 tokens at a time, and every such batch copies nearly all experts to
# the card: an 8K prompt is 16 rounds of it.  These free the room for wider batches (counted from what the engine allocates):
#   the two halves that experts are copied through 256 MiB each, not 1 GiB (-1.5 GiB);
#   the wide layout from 513 tokens on (at 1,024 a prompt of 513 to 1,023 went through in two rounds, not one), its width counted (0.36 MiB a token), not by the rule fitted on a 32 GB card (0.95);
#   the context's memory for 131,072 tokens at first, more when a chat needs it (-0.8 GiB with a 1M context);
#   the processor's share of a prompt for batches of up to 1,024 tokens only (0.12 GiB of rows on the card, not 1.9).
SMALL_CARD_ENV = {"MIMO_CHUNK_STAGE_MIB": "256", "STRATA_WIDE_PROMPT": "1", "STRATA_WIDE_PROMPT_MIN": "513",
                  "STRATA_PROMPT_SWEEP_FIT": "1", "STRATA_PROMPT_SWEEP_SLACK_GIB": "0.3", "STRATA_KV_START": "131072",
                  "STRATA_PROMPT_SWEEP_POOL": "1", "STRATA_CHUNK_CPU_MAXN": "1024"}


def small_card_prompts(env, remote=False, own=None):
    """The engine variables for reading prompts on a card of 10 to under 20 GB (VRAM_MIB), or {} (another card, off, EXL3, a
    second card).  A variable the user set (`env`: the environment; `own`: the config's own "env") stays; STRATA_CHUNK_CPU_MAXN
    is in the environment on every PC (Start DeepSeek.bat), so only `own` counts there."""
    vram = str(env.get("VRAM_MIB", "")).strip()
    on = str(env.get("DS41_SMALL_CARD_PROMPTS", "")).strip() or ("1" if SMALL_CARD_PROMPTS else "0")
    if on == "0" or remote or not vram.isdigit() or not 10000 <= int(vram) < 20000 or env.get("DS41_EXL3", "").strip():
        return {}
    env, own = with_new_names(env), with_new_names(own or {})
    return {k: v for k, v in SMALL_CARD_ENV.items() if k not in own and (k not in env or k == "STRATA_CHUNK_CPU_MAXN")}


PROMPT_VARS = ("STRATA_WIDE_PROMPT", "STRATA_WIDE_PROMPT_MIN", "STRATA_BM_PREFILL_READAHEAD", "STRATA_ENGRAM_READAHEAD",
               "MIMO_CHUNK_STAGE_MIB")
# (new, old): switches renamed after the 0.95 release candidates.  The old name still counts when the new one is unset
# (here: with_new_names; the engine: ds41_env.hpp), so saved settings keep their effect.
RENAMED = (("STRATA_WIDE_PROMPT", "STRATA_D11_WIDE_PROMPT"), ("STRATA_WIDE_PROMPT_MIN", "STRATA_D11_WIDE_MIN"),
           ("STRATA_PROMPT_SWEEP_PB", "STRATA_P3_SWEEP_PB"), ("STRATA_PROMPT_SWEEP_FIT", "STRATA_P3_SWEEP_FIT"),
           ("STRATA_KV_GATHER", "STRATA_P3_KVGATHER"))


def with_new_names(env):
    """`env` (a new dict) with each old name's value also under its new name where the new name is unset."""
    out = dict(env)
    for new, old in RENAMED:
        if new not in out and old in out:
            out[new] = out[old]
    return out


def prompt_profile(arena, experts, env):
    """(engine env, launcher line) for the two prompt-speed settings, chosen by whether the routed experts fit in the RAM
    arena (no file tier) or not (some are read from the SSD).  Measured at 192 GB (UD-IQ2_XXS, no file tier) and 64 GB
    (UD-IQ1_S, file tier), prompt tok/s vs 0.95-rc with both on:
      file tier:    4K +3%, 8K +6.5%, 32K +40%  -> wide prompt from 6144 rows + prefill read-ahead
      no file tier: 4K -3%, 8K -3.5%, 32K +18%; read-ahead alone 4K -3%, 32K +5%; wide alone 32K +20%
                    -> wide prompt from 16384 rows only, no read-ahead
      no file tier, a 24 GB card (12-25, 192 GB + RTX 3090, 1214 UD-IQ2_XXS): wide from 11008 rows reads 12K-16K prompts in
                    16-17% less time (loss +0.003, 95% -0.003 .. +0.010 over 24 texts), experts streamed to the card in
                    256 MiB pieces instead of 1 GiB: 4-7% less at every size, the same answers.  Bigger cards get it too
                    (not measured); smaller ones: small_card_prompts
    `arena` / `experts` in GiB (None: unknown - the file-tier profile, the launcher's earlier default).  A variable the
    user set (in `env`, under its new or old name) is kept: not in the returned env."""
    env = with_new_names(env)
    if arena is None or experts is None:
        tier, why = True, "the experts' size or the arena is unknown"
    elif arena < experts:
        tier, why = True, f"routed experts {experts:.1f} GiB > arena {arena:g} GiB: a file tier"
    else:
        tier, why = False, f"routed experts {experts:.1f} GiB fit the arena {arena:g} GiB: no file tier"
    # 0.95: + STRATA_ENGRAM_READAHEAD=1 on the file-tier profile (measured at a real 128 / 96 GB: prompts +1-2.5%, exact)
    want = {"STRATA_WIDE_PROMPT": "1", "STRATA_WIDE_PROMPT_MIN": "6144", "STRATA_BM_PREFILL_READAHEAD": "1",
            "STRATA_ENGRAM_READAHEAD": "1"} if tier \
        else {"STRATA_WIDE_PROMPT": "1", "STRATA_WIDE_PROMPT_MIN": "16384"}
    vram = str(env.get("VRAM_MIB", "")).strip()
    if not tier and big_card(vram):
        want.update({"STRATA_WIDE_PROMPT_MIN": "11008", "MIMO_CHUNK_STAGE_MIB": "256"})
    out = {k: v for k, v in want.items() if k not in env}
    own = [f"{k}={env[k]}" for k in PROMPT_VARS if k in env]
    name = "wide prompt from 6144 tokens + prefill read-ahead" if tier else f"wide prompt from {want['STRATA_WIDE_PROMPT_MIN']} tokens, no read-ahead"
    line = f"ds41_local: prompt profile: {name} ({why})" + (f"; yours kept: {', '.join(own)}" if own else "")
    return out, line


def file_tier(arena, experts):
    """prompt_profile's choice: True = the file-tier profile (some experts read from the SSD, or the sizes unknown)."""
    return arena is None or experts is None or arena < experts


# STRATA_PROMPT_SWEEP_PB's default: the --prompt-batch the file-tier profile asks for when its batches are wide.  A
# 29.8K-token prompt at 16384 is two full sweeps of the file tier; at 32768 it is one where the VRAM allows - the engine
# takes only the width that fits (STRATA_PROMPT_SWEEP_FIT's counted budget, then a probe).  0 = the config's (16384):
# another width changes the text a little, as the free VRAM does by itself (12-23, 25344 against 16384: long_prompt_batch).
PROMPT_SWEEP_PB = 0


def sweep_fit_env(cur, pb, env):
    """The engine env a raised prompt batch brings: STRATA_PROMPT_SWEEP_FIT=1 (the counted wide budget, which keeps the
    prestage room) when `pb` is above the config's `cur`, unless the user set STRATA_PROMPT_SWEEP_FIT (or its old
    name); else {}."""
    env = with_new_names(env)
    if pb is None or cur is None or pb <= cur or "STRATA_PROMPT_SWEEP_FIT" in env:
        return {}
    out = {"STRATA_PROMPT_SWEEP_FIT": "1"}
    if "STRATA_PROMPT_SWEEP_SLACK_GIB" not in env:
        out["STRATA_PROMPT_SWEEP_SLACK_GIB"] = "0.3"   # the measured setting
    return out


def env_int(env, name):
    """A whole-number setting (>= 0) from `env`, None when unset or empty; a clear message (not a traceback) otherwise."""
    v = str(env.get(name, "")).strip()
    if not v:
        return None
    try:
        f = float(v)
    except ValueError:
        f = float("nan")
    if not (0 <= f < float("inf")) or f != int(f):
        sys.exit(f"ds41_local: {name}={v!r} is not a whole number of tokens (>= 0)")
    return int(f)


def prompt_batch(args, tier, wide, capped, env):
    """The --prompt-batch for this PC: (value or None to leave the config's, launcher line or None).

    * DS41_PROMPT_BATCH=N (or STRATA_PROMPT_BATCH, ds41-engine.sh's name for it, which Windows did not read before
      11-13): N, raised or lowered, over the config and every rule below - the sweep knob (16384 / 24576 / 32768).
      The engine still takes only what fits the free VRAM.  0 = the chunk path (no layer-major batch).
    * Else, on the file-tier profile with wide batches (`tier`, `wide`), and not for files whose bigger experts made
      expand() cap the batch (`capped`): STRATA_PROMPT_SWEEP_PB (default PROMPT_SWEEP_PB, 0 = off; wider is experimental)
      raises the config's value, never lowers it.
    A raised width also turns on the engine's counted budget (sweep_fit_env).
    `args` is the expanded engine args (read only); `env` the environment."""
    env = with_new_names(env)
    i = args.index("--prompt-batch") + 1 if "--prompt-batch" in args[:-1] else None
    cur = int(float(args[i])) if i is not None else None
    for name in ("DS41_PROMPT_BATCH", "STRATA_PROMPT_BATCH"):
        n = env_int(env, name)
        if n is not None:
            return n, f"ds41_local: prompt batch {n} ({name}; the config's {cur if cur is not None else 'none'})"
    if not (tier and wide) or capped or cur is None:
        return None, None
    n = env_int(env, "STRATA_PROMPT_SWEEP_PB")
    # 0.95: 32768 by default at <= 64 GB of RAM (measured at a real 64 GB: 32K prompts +13.4%, 40K +12.0%, writing flat;
    # 128 GB only +2-4% and 96 GB ~0, so the larger PCs keep the config's width)
    n = (32768 if total_ram_gib() <= 72 else PROMPT_SWEEP_PB) if n is None else n
    if n <= cur:
        return None, None
    return n, (f"ds41_local: prompt batch {n} (file tier with wide batches: a long prompt in fewer sweeps where the VRAM "
               f"allows; STRATA_PROMPT_SWEEP_PB=0 keeps the config's {cur})")


def big_prompt_cap(gguf_name, env, row=None):
    """1.0: the widest --prompt-batch for a file whose experts are bigger than the default's (None = the config's width).
    UD-IQ3_XXS 2048, the others 4096: set when a 4096 batch ran out of VRAM (0.93, before the prompt path had its smaller
    fallback buffer).  A 7K-token prompt then passes over every layer's experts four times instead of once.
    DS41_BIG_PROMPT_BATCH=N (off by default, not measured yet): N instead, 1 = the config's width, 0 = the caps.  Not set:
    "batch" of `row` (ckpt.three_bit: 1214's UD-IQ3_XXS only), on a card of 24 GB or more.  The engine still takes only what fits the free VRAM beside --prompt-margin.  DS41_PROMPT_BATCH wins over all of it."""
    cap = 2048 if "UD-IQ3_XXS" in os.path.basename(gguf_name) else 4096
    vram = str(env.get("VRAM_MIB", "")).strip()
    own = (row or {}).get("batch", "") if vram.isdigit() and int(vram) >= 24000 else ""
    n = env_int({"DS41_BIG_PROMPT_BATCH": str(env.get("DS41_BIG_PROMPT_BATCH", "")).strip() or own}, "DS41_BIG_PROMPT_BATCH")
    return cap if not n else None if n == 1 else n


def bias_3bit(gguf_name, cid, rb, ck_env, env, row=None):
    """(bias, engine env, launcher line) for 1214's Unsloth 3-bit files, which have accuracy to spare and more experts to
    fetch (both above 0, at most 0.3; not set: "bias" and "skip" of `row`, ckpt.three_bit; 0 = 1214's own):
    * DS41_BIAS_3BIT=B: B in place of 1214's own route bias, while it thinks and in the answer, and the penalty of 0.3 on
      experts on the drive in answers too;
    * DS41_SKIP_3BIT=S: STRATA_EXPERTS_SKIP_W=S in place of 1214's 0.1; none = nothing is skipped.
    Only for the checkpoint's own setting (`rb`, `ck_env`: checkpoint_speed's); engine settings of the user's stay."""
    def number(name, default):
        v = str(env.get(name, "")).strip().lower() or default
        if v == "none" and name == "DS41_SKIP_3BIT":
            return v
        try:
            x = float(v or 0)
        except ValueError:
            x = -1.0
        if not 0 <= x <= 0.3:
            sys.exit(f"ds41_local: {name}={v!r} is not a number from 0 (off) to 0.3")
        return x
    if str(cid) != "1214" or "UD-IQ3_" not in os.path.basename(str(gguf_name or "").replace("\\", "/")):
        return rb, ck_env, ""
    b, s = (number("DS41_" + k.upper() + "_3BIT", str((row or {}).get(k, ""))) for k in ("bias", "skip"))
    out, said = dict(ck_env), []
    if s and "STRATA_EXPERTS_SKIP_W" not in env:
        out["STRATA_EXPERTS_SKIP_W"] = "0" if s == "none" else f"{s:g}"
        said.append(("no light experts skipped" if s == "none" else f"light experts below {s:g} skipped") + " (DS41_SKIP_3BIT)")
    if not b:
        return rb, out, "ds41_local: 3-bit file: " + said[0] if said else ""
    said.insert(0, f"route bias {b:g} instead of {rb}, experts on the drive avoided in answers too (DS41_BIAS_3BIT)")
    if not any(k in env for k in ("STRATA_ANSWER_ROUTE_BIAS", "STRATA_ANSWER_ROUTE_BIAS_FILE")):
        out.update(STRATA_ANSWER_ROUTE_BIAS=f"{b:g}", STRATA_ANSWER_ROUTE_BIAS_FILE="0.3")
    return f"{b:g}", out, "ds41_local: 3-bit file: " + "; ".join(said)


ANSWER_DRIVE_2BIT = "0.3"   # answers with 128 GB of RAM: the penalty on experts on the drive, as while thinking ("" = off: the row's 0)


def answer_drive_2bit(gguf_name, cid, ram_gib, ck_env, env):
    """(engine env, launcher line): 1214's UD-IQ2_XXS on a PC of the 128 GB class avoids experts on the drive in answers too, with the
    penalty it has while it thinks (12-30, limits of a 128 GB PC, 24 GB card, one start each way: answers +15.0% +- 1.5).
    With 192 GB none is on the drive; under 110 GB answers are routed as the thinking already (low_ram_bias).  Only over the row's own 0 (`ck_env`,
    checkpoint_speed's), so a STRATA_ANSWER_ROUTE_BIAS or _FILE of the user's stays; not on a card under 20 GB (not measured) and
    not with DS41_LOW_RAM, which turns the penalty off."""
    vram = env.get("VRAM_MIB", "").strip()
    if not ANSWER_DRIVE_2BIT or str(cid) != "1214" or not RAM_CLASSES["128"][0] <= ram_gib < RAM_CLASSES["128"][1] \
            or "UD-IQ2_XXS" not in os.path.basename(str(gguf_name or "").replace("\\", "/")) or "STRATA_ANSWER_ROUTE_BIAS_FILE" not in ck_env \
            or vram.isdigit() and int(vram) < ckpt.IQ2_BIAS_64_MIN_MIB or env.get("DS41_EXL3", "").strip() \
            or env.get("DS41_LOW_RAM", "").strip().lower() not in ("", "0", "off", "no", "false"):
        return ck_env, ""
    return {**ck_env, "STRATA_ANSWER_ROUTE_BIAS_FILE": ANSWER_DRIVE_2BIT}, \
        f"ds41_local: {ram_gib:.0f} GiB of RAM: experts on the drive avoided in answers too (STRATA_ANSWER_ROUTE_BIAS_FILE={ANSWER_DRIVE_2BIT}; a value of your own wins)"


def big_expert_margins(gguf_name, env):
    """0.95: the VRAM margins for a file whose experts are bigger than the default's (MXFP4 / IQ3_S / Q3_K / 4-bit rows):
    (DS41_VRAM_MARGIN to set or None, the engine's --prompt-margin or None).  Their prompt path needs headroom the
    default's does not (UD-IQ3_XXS: a 4096-token batch at 2 GiB ran out of VRAM; 2048 at 3 GiB ran clean, measured) -
    but only while a prompt batch runs.  Kept free the whole time it cost ~170 expert slots in every decode (12.25 GiB
    instead of ~14.7).  So by default the headroom goes to the prompt path alone (--prompt-margin: its keep-cache borrow
    takes it from the cache and the regrow gives it back) and the slots keep the config's margin.  STRATA_BIG_BORROW=0
    restores the earlier rule (the margin for both); a DS41_VRAM_MARGIN of the user's wins as before (nothing set here)."""
    vm = "3" if "UD-IQ3_XXS" in os.path.basename(gguf_name) else "2"
    if "DS41_VRAM_MARGIN" in env:
        return None, None
    if (env.get("STRATA_BIG_BORROW") or "").strip() == "0":
        return vm, None
    return None, vm


def env_gib(name, default):
    """A GiB setting from the environment: a finite number >= 0, else a clear message (not a traceback)."""
    v = os.environ.get(name, "")
    if not v:
        return default
    try:
        f = float(v)
    except ValueError:
        f = float("nan")
    if not (f >= 0 and f != float("inf")):
        sys.exit(f"ds41_local: {name}={v!r} is not a number of GiB (ds41-paths.bat)")
    return f


def out_bias(args):
    """The --route-bias the expanded args carry (for the startup line)."""
    return args[args.index("--route-bias") + 1] if "--route-bias" in args else "-"


def ram_reserve(ram_gib):
    """GiB of the installed RAM the expert arena leaves free.  32 on 128 GB PCs: the engine needs ~16 GiB outside the arena
    (the drafter's file pages among them), and Windows and a browser want the rest (1.0: free RAM fell to 9.6 GB with 28
    there; 4-5 GiB of that came from stopped prompts, fixed since).  28 elsewhere, as before."""
    return 32.0 if 110 <= ram_gib < 170 else 28.0


def arena_gib():
    fixed = env_gib("DS41_ARENA_GIB", None)
    if fixed is not None:
        if fixed < 1:
            sys.exit(f"ds41_local: DS41_ARENA_GIB={fixed:g} - the expert arena needs at least 1 GiB")
        return fixed
    reserve = env_gib("DS41_RAM_RESERVE_GIB", ram_reserve(total_ram_gib()))
    return max(16.0, min(ARENA_CAP_GIB, int(total_ram_gib() - reserve)))


# The setting "Many questions about the same text": auto | on | off, on the chat page's Setup card ("repeat_text" in delta-settings.json, none =
# auto) or DS41_REPEAT_TEXT, which wins.  on = the two switches below, on any PC, and with 64 GB of RAM room for what they keep:
# every question about a text is kept as a chat and saves restore points of its own, and the lowest free RAM fell from 14.0 to 13.4 GB there
# (12-30); with 2 GiB less of experts in RAM, at most 1 GiB of kept chats (the engine's own limit is 8) and 0.5 GiB of restore points (2)
# it was 15.4.  off = none of it.  auto = the PCs in MEASURED's rows of the two switches (make_default.py writes them; never the 64 GB
# class, where the setting takes experts out of RAM, never beside a second card).  A STRATA_ value of the user's wins in each case.
REPEAT_TEXT = ("STRATA_SHARED_PREFIX_FINE", "STRATA_SHARED_PREFIX_TOP")
SMALL_POOLS_ARENA_GIB = 2
SMALL_POOLS_ENV = {"STRATA_SERVE_CACHE_GIB": "1", "STRATA_SHARED_PREFIX_GIB": "0.5"}


def repeat_text_choice(page, env):
    """("auto" | "on" | "off", a line for a DS41_REPEAT_TEXT that is none of them)"""
    names = {"on": "on", "1": "on", "yes": "on", "true": "on", "off": "off", "0": "off", "no": "off", "false": "off", "auto": "auto"}
    v = str(env.get("DS41_REPEAT_TEXT", "")).strip().lower()
    if v in names:
        return names[v], ""
    saved = page.get("repeat_text")
    saved = saved if saved in ("on", "off") else "auto"
    return saved, f"ds41_local: DS41_REPEAT_TEXT={v!r} is not auto, on or off - using {saved}" if v else ""


def repeat_text_auto(ram_gib):
    """does auto turn the setting on with this much RAM (and one card)?"""
    return set(REPEAT_TEXT) <= set(measured_defaults(ram_gib, {}))


def repeat_text_env(choice, md, env):
    """`md` (measured_defaults) with the setting's choice; a name the user set (`env`) stays out"""
    if choice == "off":
        return {k: v for k, v in md.items() if k not in REPEAT_TEXT}
    return {**md, **{k: "1" for k in REPEAT_TEXT if choice == "on" and not str(env.get(k, "")).strip()}}


def small_pools(ram_gib, arena, env):
    """(arena GiB or None = as it is, engine env) for the setting on a 64 GB PC; `arena`: the launcher's own choice, None when the config
    names one.  A value of the user's stays (`env`): the pools' limits, DS41_ARENA_GIB, DS41_RAM_RESERVE_GIB."""
    if not RAM_CLASSES["64"][0] <= ram_gib < RAM_CLASSES["64"][1] or str(env.get("STRATA_SHARED_PREFIX", "1")).strip() == "0" or \
            str(env.get(REPEAT_TEXT[0], "")).strip()[:1] not in ("", "1"):   # the user turned the switches off: nothing to make room for
        return None, {}
    own = arena is None or any(str(env.get(k, "")).strip() for k in ("DS41_ARENA_GIB", "DS41_RAM_RESERVE_GIB"))
    return None if own else max(16.0, arena - SMALL_POOLS_ARENA_GIB), {k: v for k, v in SMALL_POOLS_ENV.items() if not str(env.get(k, "")).strip()}


def own_route_bias(args):
    """The --route-bias the user edited in ds41-windows.json (0 = exact routing, as MODELS.md describes), or "" for the
    shipped 0.28: the checkpoint's own speed mode replaces only that one."""
    v = str(args[args.index("--route-bias") + 1]).strip() if "--route-bias" in args[:-1] else ""
    try:
        return "" if not v or float(v) == 0.28 else v
    except ValueError:
        return v   # reported as not a number below


# Switches on by default where they were measured (measured_defaults).  tools/v41/serve/make_default.py writes the rows:
# (variable, value, RAM classes, smallest card in MiB, also when a second card holds experts)
MEASURED = (
    ("STRATA_SPLIT_LIVE", "1", ("all",), 0, False),
    ("STRATA_D3_SPEC_YIELD", "1", ("64", "96", "128",), 0, False),
    ("STRATA_FG_PART_DMA", "1", ("64", "96", "128",), 0, False),
    ("STRATA_SHEXP_EARLY", "1", ("all",), 0, False),
    ("STRATA_GU2", "2", ("all",), 0, False),
    ("STRATA_SUM_ONE", "1", ("all",), 0, False),
    ("STRATA_TAP_ASYNC", "1", ("all",), 0, False),
    ("STRATA_HC_ONE", "1", ("all",), 0, False),
    ("STRATA_LRU_FREQ", "0.9", ("all",), 20000, False),
    ("STRATA_ENGRAM_READAHEAD", "1", ("192",), 0, False),
    ("STRATA_STAGE_AHEAD", "1", ("192",), 20000, False),
    ("STRATA_CHUNK_CPU_SHARE", "1", ("128", "192",), 20000, False),
    ("STRATA_KEEP_COUNT", "1", ("128", "192",), 20000, False),
    ("STRATA_COMMON_START", "1", ("192",), 0, False),
    ("STRATA_SHARED_PREFIX_FINE", "1", ("96", "128", "192",), 0, False),
    ("STRATA_CPU_SHARE_FIRST", "1", ("all",), 0, False),
    ("STRATA_POOL_DEP", "1", ("all",), 0, False),
    ("STRATA_SHARED_PREFIX_TOP", "1", ("96", "128", "192",), 0, False),
)
RAM_CLASSES = {"64": (60, 80), "96": (80, 110), "128": (110, 170), "192": (170, 1 << 20)}   # GiB Windows reports: from, below
# those of MEASURED that change answers: measured with 1214 and its standard setting, so only there (expand)
CHANGES_ANSWERS = ("STRATA_LATE", "STRATA_ACCEPT_LENIENT", "STRATA_EXPERTS_SKIP_DRIVE")


def measured_defaults(ram_gib, env, remote=False):
    """MEASURED's variables for this PC.  `env`: what the user set (the environment, the config's "env") - a name in it
    wins, 0 too, under its old name as well.  STRATA_LOOP_RECOVERY is the config's "reasoning_loop_recovery" (expand)."""
    env, out = with_new_names(env), {}
    vram = str(env.get("VRAM_MIB", "")).strip()
    for name, value, classes, mib, second in MEASURED:
        here = "all" in classes or any(RAM_CLASSES[c][0] <= ram_gib < RAM_CLASSES[c][1] for c in classes)
        if here and name not in env and (second or not remote) and (not mib or vram.isdigit() and int(vram) >= mib):
            out[name] = value
    return out


def expand(cfg):
    """The config with this machine's paths and arena size (a new dict; IN is not changed)."""
    os.environ.setdefault("XO_ROOT", ROOT.replace("\\", "/"))
    os.environ.setdefault("DS41_MODELS", os.path.join(ROOT, "models").replace("\\", "/"))
    m = os.environ["DS41_MODELS"].replace("\\", "/").rstrip("/")
    # the checkpoint's ds4 Q2 GGUF ("" when the checkpoint has none: a model must then be picked)
    full = m + "/" + Q2_FILE if Q2_FILE else ""
    old = not os.path.exists(full) and bool(SLIM_FILE) and os.path.exists(m + "/" + SLIM_FILE) and \
        os.path.exists(m + "/" + _DE.get("engram_dir", "engram") + "/model-00048-of-00048.safetensors")
    # the config's ${DS41_RANK}: the checkpoint's own rank file ("" when it has none)
    os.environ.setdefault("DS41_RANK", (os.environ["XO_ROOT"] + "/" + _DE["rank"]) if _DE.get("rank") else "")
    # model-choice.txt (Choose Model.bat, pick_model.py): another model to load - a file in the model folder or a full
    # path.  DS41_GGUF in the environment wins over it.
    if "DS41_GGUF" not in os.environ:
        try:
            with open(os.path.join(ROOT, "model-choice.txt"), encoding="utf-8-sig") as f:
                pick = f.readline().strip().strip('"')
        except OSError:
            pick = ""
        if pick:
            p = (pick if os.path.isabs(pick) else m + "/" + pick).replace("\\", "/")
            if os.path.isdir(p):   # an EXL3 folder: its experts on the default GGUF
                if os.path.exists(p + "/config.json"):
                    os.environ.setdefault("DS41_EXL3", p)
                else:
                    print(f"ds41_local: model-choice.txt names {pick}, a folder without config.json - loading the default")
            elif os.path.exists(p):
                os.environ["DS41_GGUF"] = p
            else:
                print(f"ds41_local: model-choice.txt names {pick}, which is not in {m} - loading the default")
    if "DS41_GGUF" not in os.environ and not old and not full:
        sys.exit(f"ds41_local: checkpoint {CK['id']} has no default model file - pick one with Choose Model.bat")
    os.environ.setdefault("DS41_GGUF", m + "/" + SLIM_FILE if old else full)
    if "DS41_ENGRAM" not in os.environ:
        # Engram: a split GGUF (Unsloth's, llama.cpp mainline's) carries its own tables - read them (IQ4_NL /
        # Q5_K up to UD-Q2_K_XL: measured as good as DeepSeek's exact FP8 tables, 89.3 vs 89.0% top-1 on UD-IQ1_S, and no second file
        # on another drive).  A GSQ build has none: the ds4 Q2 GGUF's (or an old install's shards).
        g = os.environ["DS41_GGUF"]
        own = "-00001-of-" in os.path.basename(g)
        t = None
        if own:
            # the engine's Engram row reader handles Q5_K (13), IQ4_NL (20) and MXFP8 (43) tables - Unsloth's Dynamic
            # V3.1 UD-IQ2_XXS / UD-Q2_K_XL (rev 60ad3651) store theirs as Q5_K: their own tables, measured as good as the
            # default's exact FP8 ones (93.14 vs 92.94% top-1, the same speed).  Any other type takes the default's FP8
            # tables - the default model must be installed then
            try:
                import gguf_head
                tt = gguf_head.tensor_types(g)   # the tables: per_layer_token_embd (Xolotl's name) or blk.N.engram_kv (llama.cpp's)
                t = gguf_head.engram_type(tt)
            except Exception as e:   # unreadable header: let the engine decide
                print(f"ds41_local: could not read {os.path.basename(g)}'s header ({e}); trying its own Engram tables")
                t = 20
            if t == 43:   # id 43 is also mainline ggml's F8_E4M3 (one byte a value): the engine reads only MXFP8 under it
                try:
                    if gguf_head.type43_layout(g, gguf_head.ENGRAM_NAME) == "f8_e4m3":
                        t = gguf_head.F8_E4M3
                except Exception:   # unreadable: as before, the engine decides
                    pass
            # STRATA_ENGRAM_Q6Q8=1: Q6_K (14) and Q8_0 (8) tables are read too, also where the default's could stand in;
            # 1214's UD-IQ3_XXS gets the switch below
            if t is not None and t not in gguf_head.engram_types(name=g):
                alt = m + "/" + _DE.get("engram_dir", "engram") if old else full
                if alt and os.path.exists(alt):
                    print(f"ds41_local: {os.path.basename(g)} stores its Engram tables as "
                          f"{gguf_head.GGML_TYPE_NAMES.get(t, t)} - using the default model's exact FP8 tables ({alt})")
                    own = False
                elif not full:   # 1214: no ds4 Q2 GGUF exists whose tables could stand in
                    sys.exit(f"ds41_local: {os.path.basename(g)} stores its Engram tables as "
                             f"{gguf_head.GGML_TYPE_NAMES.get(t, t)}, which this version cannot read, so this model cannot "
                             "start.  Pick another one with Choose Model.bat." +
                             ("  (STRATA_ENGRAM_Q6Q8=1 in ds41-paths.bat makes the engine read them; not measured with this file.)"
                              if t in gguf_head.ENGRAM_TYPES_Q6Q8 else ""))
                else:
                    sys.exit(f"ds41_local: {os.path.basename(g)} stores its Engram tables as "
                             f"{gguf_head.GGML_TYPE_NAMES.get(t, t)}, which this build cannot read, and the default model "
                             f"(its Engram tables) is not in {m}.  Install the default with Start DeepSeek.bat first.")
        os.environ["DS41_ENGRAM"] = g if own else m + "/" + _DE.get("engram_dir", "engram") if old else full
        if own and t != 43:   # the Engram hot set holds FP8 rows: a file with other tables would only log "SKIPPED"
            ENGINE_ENV["STRATA_ENGRAM_HOT"] = "0"   # "0" = no hot set (ds41_engram.cpp)
    import gguf_head
    if gguf_head.reads_own_q6k(os.environ["DS41_ENGRAM"]):
        ENGINE_ENV["STRATA_ENGRAM_Q6Q8"] = "1"
    # ${DS41_BUILD}: the first build this CPU can run - this PC's own (build-ds41.bat), the portable one (AVX2), the one
    # for older CPUs (cpu_level.py)
    if "DS41_BUILD" not in os.environ:
        folder, why = cpu_level.pick_build()
        if folder is None:
            sys.exit(f"ds41_local: {why}")
        os.environ["DS41_BUILD"] = folder

    def walk(v):
        if isinstance(v, str):
            return os.path.expandvars(v).replace("\\", "/") if ("$" in v or "%" in v) else v
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        return v

    out = walk(cfg)
    # the checkpoint's tokenizer export, when it has its own folder (the default's is the config's tokenizer/)
    tok = _DE.get("tokenizer_dir") or "tokenizer"
    if tok != "tokenizer" and out.get("tokenizer") == m + "/tokenizer":
        out["tokenizer"] = m + "/" + tok
    if out.get("log"):   # the server opens it for appending; a fresh clone has no logs/ folder
        os.makedirs(os.path.dirname(os.path.abspath(out["log"])), exist_ok=True)
    a = out.get("args", [])
    if "--rank" in a[:-1] and not a[a.index("--rank") + 1].strip():   # a checkpoint without a rank file yet
        i = a.index("--rank")
        del a[i:i + 2]
        print(f"ds41_local: checkpoint {CK['id']} has no rank file yet (data/ds41/checkpoints.json): the engine starts "
              "without --rank")
    auto = None
    for i, x in enumerate(a[:-1]):
        if x == "--arena-gib" and a[i + 1] == "auto":
            a[i + 1] = f"{arena_gib():g}"
            auto = float(a[i + 1])
    repeat, line = repeat_text_choice(page_settings(), os.environ)
    if line:
        print(line)
    less, pools = small_pools(total_ram_gib(), auto, {**(out.get("env") or {}), **os.environ}) if repeat == "on" else (None, {})
    if less is not None:
        a[a.index("--arena-gib") + 1] = f"{less:g}"
    if pools:
        ENGINE_ENV.update(pools)
        print("ds41_local: many questions about the same text, room for them with 64 GB of RAM: " + (f"arena {less:g} GiB, " if less is not None else "") + ", ".join(f"{k}={v}" for k, v in pools.items()))
    # the route bias: the config's 0.28 on every PC; DS41_ROUTE_BIAS overrides it (0 = exact routing, 0.10 = the
    # high-agreement setting: 91.8 / 92.8% next-token agreement with DeepSeek's API vs 90.2 / 92.4% at 0.28, for about
    # 18% of writing speed at 192 GB and 12-26% on 96 / 64 GB PCs - measured 2026-10-30 / 31)
    rb = os.environ.get("DS41_ROUTE_BIAS", "").strip()
    if not rb:      # the chat page's Setup card (Fast / Quality / Most exact), else this PC's default
        rb, why = route_bias_choice(page_settings(), os.environ.get("DS41_GGUF", ""), total_ram_gib(), CK.get("id"))
        if why:
            print(f"ds41_local: {why}")
    if not rb:
        rb = own_route_bias(a)
        if rb:
            print(f"ds41_local: route bias {rb} from your ds41-windows.json")
    # the checkpoint's own speed mode (its row in data/ds41/checkpoints.json) when nothing above chose a bias
    own_mode = not rb
    rb, ck_env, ck_lines = checkpoint_speed(CK, os.environ, rb)
    q_env, q_lines = saved_quality_env(page_settings(), CK.get("id"), os.environ)
    if own_mode and rb and not q_env:
        rb, ck_env, line = bias_3bit(os.environ.get("DS41_GGUF", ""), CK.get("id"), rb, ck_env, os.environ,
                                     ckpt.three_bit(os.environ.get("DS41_GGUF"), CK.get("id"), total_ram_gib()))
        ck_lines += [line] if line else []
        ck_env, line = answer_drive_2bit(os.environ.get("DS41_GGUF", ""), CK.get("id"), total_ram_gib(), ck_env, os.environ)
        ck_lines = [x for x in ck_lines if not (line and "STRATA_ANSWER_ROUTE_BIAS_FILE" in x)] + ([line] if line else [])
    ck_env, ck_lines = with_quality(ck_env, q_env), [x for x in ck_lines if not (q_env and any(k in x for k in ROWS_GROUP))] + q_lines
    ck_own, own_lines = checkpoint_env(CK, os.environ)
    for k, v in {**ck_env, **ck_own}.items():
        ENGINE_ENV.setdefault(k, v)
    for line in ck_lines + own_lines:
        print(line)
    for i, x in enumerate(a[:-1]):
        if x == "--route-bias":
            if rb:
                try:
                    float(rb)
                except ValueError:
                    sys.exit(f"ds41_local: DS41_ROUTE_BIAS={rb!r} is not a number (ds41-paths.bat, or --route-bias in ds41-windows.json)")
                a[i + 1] = rb
                # 0 means exact routing: the prompt path's own bias (--route-bias-file) goes to 0 as well
                if float(rb) == 0 and "--route-bias-file" in a[:-1]:
                    a[a.index("--route-bias-file") + 1] = "0"
                    print("ds41_local: DS41_ROUTE_BIAS=0 - exact routing (--route-bias 0, --route-bias-file 0)")
    fe, fe_lines = focus_env(CK, {**(out.get("env") or {}), **os.environ})
    ENGINE_ENV.update(fe)
    for line in fe_lines:
        print(line)
    x3 = os.environ.get("DS41_EXL3", "").strip().replace("\\", "/")
    if x3 and "--exl3" not in a:
        a += ["--exl3", x3]
    # Bigger experts than the default's (MXFP4 / IQ3_S / Q3_K / 4-bit rows: Unsloth UD-Q2_K_XL and up): the batch
    # prompt path sizes its buffers and the kept cache for the default's ~10 MB experts and ran out of VRAM on
    # UD-Q2_K_XL (measured: a 7K-token batch, then the cache regrow / c_bounce out of memory) - cap the prompt batch
    # at 4096 tokens and keep 2 GiB of VRAM free unless the user set DS41_VRAM_MARGIN
    big_experts = False   # (prompt_batch: the file-tier sweep width does not raise such a file's cap)
    try:
        import gguf_head
        big = {39, 21, 11, 12, 20, 23}   # MXFP4, IQ3_S, Q3_K, Q4_K, IQ4_NL, IQ4_XS
        ex = {v for k, v in gguf_head.tensor_types(os.environ["DS41_GGUF"]).items() if "_exps" in k or "experts" in k}
        if ex & big:
            big_experts = True
            names = sorted(gguf_head.GGML_TYPE_NAMES.get(t, str(t)) for t in ex & big)
            # UD-IQ3_XXS (the largest menu file): prompt batch 2048 and 3 GiB free - its first card at 4096 / 2 ran out
            # of VRAM in the prompt path (measured); 2048 / 3 ran clean at 27.8 tok/s (measured)
            pb_cap = big_prompt_cap(os.environ["DS41_GGUF"], os.environ, ckpt.three_bit(os.environ["DS41_GGUF"], CK.get("id"), total_ram_gib()))
            if pb_cap and "--prompt-batch" in a[:-1] and int(float(a[a.index("--prompt-batch") + 1])) > pb_cap:
                a[a.index("--prompt-batch") + 1] = str(pb_cap)
            # 0.95: the headroom goes to the prompt path only (big_expert_margins; STRATA_BIG_BORROW=0 = the earlier rule)
            vm, pm = big_expert_margins(os.environ["DS41_GGUF"], os.environ)
            if vm is not None:
                os.environ["DS41_VRAM_MARGIN"] = vm
            if pm is not None:
                if "--prompt-margin" in a[:-1]:
                    a[a.index("--prompt-margin") + 1] = pm
                else:
                    a += ["--prompt-margin", pm]
            # their experts outgrow the 140 GiB arena (UD-Q2_K_XL: ~177 GiB): on 192 GB of RAM the arena goes to
            # 158 GiB with 20 GiB kept back instead of 28 (measured: half the file tier, +2% +- 1.9%; ran clean on an
            # idle PC - other programs get ~8 GB).  Only where it is larger than the usual arena; DS41_ARENA_GIB /
            # DS41_RAM_RESERVE_GIB still win.  192 GB-class PCs only: below that the usual 28 GiB reserve stays.
            # 1214's UD-IQ3_XXS: 147 GiB on 192 GB (ckpt.THREE_BIT "arena"), as measured: about 11 GiB more stay free.
            if total_ram_gib() >= 170 and "DS41_ARENA_GIB" not in os.environ and "DS41_RAM_RESERVE_GIB" not in os.environ and "--arena-gib" in a[:-1]:
                i = a.index("--arena-gib")
                own_cap = ckpt.three_bit(os.environ["DS41_GGUF"], CK.get("id"), total_ram_gib()).get("arena") if total_ram_gib() < 200 else None
                bigger = min(int(own_cap or BIG_ARENA_CAP_GIB), int(total_ram_gib() - BIG_RAM_RESERVE_GIB))
                if bigger > float(a[i + 1]):
                    a[i + 1] = f"{bigger:g}"
                    names.append(f"arena {bigger:g} GiB")
            print(f"ds41_local: {os.path.basename(os.environ['DS41_GGUF'])} has "
                  f"{', '.join(n for n in names if not n.startswith('arena'))} experts (bigger than the "
                  f"default's): prompt batch {pb_cap or 'as for other files'}, " +
                  (f"{pm} GiB of VRAM kept free for prompt batches (borrowed from the expert cache)" if pm is not None
                   else f"{os.environ.get('DS41_VRAM_MARGIN')} GiB of VRAM kept free") +
                  "".join(f", {n}" for n in names if n.startswith("arena")))
        else:
            # experts a little over the usual arena (Unsloth UD-IQ2_XXS: 146 GiB vs 140): on 192 GB the arena covers
            # them all, up to FULL_ARENA_CAP_GIB with 20 GiB kept back (measured at 150: +2.5%, the file tier gone; 147 holds
            # every expert too - "15360 in the RAM arena (146.4 GiB), 0 file tier")
            # only split files (Unsloth's): ds4 Q2's 142.4 GiB at 147 measured -2.6% vs 140 (measured: 39.68 vs 40.72) -
            # its residency changes the text it writes, which drafts worse
            eg = gguf_head.expert_gib(os.environ["DS41_GGUF"]) if "-00001-of-" in os.path.basename(os.environ["DS41_GGUF"]) else None
            if eg and total_ram_gib() >= 170 and "DS41_ARENA_GIB" not in os.environ and "DS41_RAM_RESERVE_GIB" not in os.environ                     and "--arena-gib" in a[:-1] and eg > float(a[a.index("--arena-gib") + 1]):
                i = a.index("--arena-gib")
                cover = full_arena(eg, total_ram_gib())
                if cover > float(a[i + 1]):
                    a[i + 1] = f"{cover:g}"
                    print(f"ds41_local: {os.path.basename(os.environ['DS41_GGUF'])}'s experts are {eg:.1f} GiB: "
                          f"arena {cover:g} GiB")
        # Unsloth UD-IQ2_XXS: the dense half re-quantized to q5_K instead of q6_K - measured: +1.2% at greedy, the same
        # agreement with DeepSeek's API (91.07 / 94.50 vs 90.80 / 94.38%).  Only when the config's q6_K is in force.
        if "UD-IQ2_XXS" in os.path.basename(os.environ["DS41_GGUF"]) and os.environ.get("STRATA_DENSE_REQUANT", "q6_K") == "q6_K":
            ENGINE_ENV["STRATA_DENSE_REQUANT"] = "q5_K"
    except Exception as e:
        print(f"ds41_local: expert-type check skipped ({e})")
    # DS41_LOW_RAM: a smaller arena, the same routing (low_ram_arena)
    if "--arena-gib" in a[:-1] and not x3:
        try:
            import gguf_head
            eg_all = gguf_head.expert_gib(os.environ["DS41_GGUF"])
        except Exception:
            eg_all = None
        try:
            cur = float(a[a.index("--arena-gib") + 1])
        except ValueError:
            cur = None
        lr, lr_line = low_ram_arena(cur, eg_all, os.environ)
        if lr is not None:
            a[a.index("--arena-gib") + 1] = f"{lr:g}"
            if "--route-bias-file" in a[:-1]:
                a[a.index("--route-bias-file") + 1] = "0"
            else:
                a += ["--route-bias-file", "0"]
        if lr_line:
            print(lr_line)
        # DS41_KEEP_FREE_GIB: a size that leaves other programs N GiB (keep_free_arena), before the prompt profile reads it
        if is_on(os.environ.get("DS41_KEEP_FREE_GIB")) and cur is not None:
            now = lr if lr is not None else cur
            pics, lean = pictures_resident(), is_on(os.environ.get("DS41_RAM_LEAN"))
            want = (min(now, eg_all) if eg_all else now) + side_gib(now, eg_all, pics, lean)
            kf, kf_line = keep_free_arena(now, eg_all, settled_free_ram(want), os.environ, pics, lean)
            if kf is not None:
                a[a.index("--arena-gib") + 1] = f"{kf:g}"
            if kf_line:
                print(kf_line)
    ENGINE_ENV.update(idle_ram({**(out.get("env") or {}), **os.environ}))
    lean_env = ram_lean({**pools, **(out.get("env") or {}), **os.environ})   # (pools: smaller already) a value in the config's "env" stays too
    if lean_env:
        ENGINE_ENV.update(lean_env)
        print("ds41_local: DS41_RAM_LEAN: " + ", ".join(f"{k}={v}" for k, v in lean_env.items()) +
              "; pictures load with the first picture")
    # STRATA_CHUNK_CPU (Start DeepSeek.bat: 3): on 96 / 64 GB the CPU pool also serves the file tier and prompts read ~3.5%
    # slower at k=3 (B2's lowk, 11-03, ds4 Q2) - off below 110 GiB.  0.95.1: ON at 128 GB (it was off below 170): at a real
    # 128 GB (57 GiB pinned, UD-IQ2_XXS, two clean pairs) prompts of 200 / 500 / 4K tokens read 19 / 10 / 18%
    # faster (3.85 vs 4.77 s, 5.4 vs 6.1, 9.5 vs 11.6), 1K the same, writing unchanged
    if total_ram_gib() < 110 and os.environ.get("STRATA_CHUNK_CPU", "") not in ("", "0") and "STRATA_CHUNK_CPU" not in (cfg.get("env") or {}):
        ENGINE_ENV["STRATA_CHUNK_CPU"] = "0"
    # Start DeepSeek.bat sets the larger drafter counts (<keep>:112,80,48) on a card of 22 GB or more (measured, at
    # 192 GB: ~+3% writing).  The VRAM they take comes out of the expert cache, and on a 64 GB PC the cache's misses
    # come from the SSD: the placement simulator prices 194 fewer slots at -5.7% there and -0.8% at 96 GB.  Below
    # KEEP_ALL_RAM_GIB: the smaller counts (<keep>:96,64,32), until a 64 GB run decides.  A row without a keep file:
    # nothing set (the drafter keeps all its experts).
    keep = drafter_keep(total_ram_gib(), os.environ)
    if keep:
        ENGINE_ENV["STRATA_DSPARK_KEEP"] = keep
    # the prompt-speed profile: by whether the routed experts fit the arena (prompt_profile).  EXL3 experts are not
    # in the GGUF: their size is unknown here (the file-tier profile)
    try:
        arena = float(a[a.index("--arena-gib") + 1]) if "--arena-gib" in a[:-1] else None
    except ValueError:
        arena = None
    experts = None
    if not x3:
        try:
            import gguf_head
            experts = gguf_head.expert_gib(os.environ["DS41_GGUF"])
        except Exception:
            experts = None
    pe, line = prompt_profile(arena, experts, os.environ)
    ENGINE_ENV.update(pe)
    print(line)
    # the prompt batch width: DS41_PROMPT_BATCH, else the file-tier profile's wider batch (prompt_batch)
    w = with_new_names(os.environ).get("STRATA_WIDE_PROMPT", pe.get("STRATA_WIDE_PROMPT",
                                       with_new_names(out.get("env") or {}).get("STRATA_WIDE_PROMPT", "")))
    pb, pb_line = prompt_batch(a, file_tier(arena, experts), str(w).strip() not in ("", "0"), big_experts, os.environ)
    pb_cur = int(float(a[a.index("--prompt-batch") + 1])) if "--prompt-batch" in a[:-1] else None
    ENGINE_ENV.update(sweep_fit_env(pb_cur, pb, {**(out.get("env") or {}), **os.environ}))
    if pb is not None:
        if "--prompt-batch" in a[:-1]:
            a[a.index("--prompt-batch") + 1] = str(pb)
        else:
            a += ["--prompt-batch", str(pb)]
    if pb_line:
        print(pb_line)
    if ENGINE_ENV:
        out["env"] = {**(out.get("env") or {}), **ENGINE_ENV}
    # DS41_GPU (ds41-paths.bat: the card with the most VRAM unless set): the server starts the engine on the config's
    # "gpu" (it sets CUDA_VISIBLE_DEVICES from it, nvidia-smi's numbering), not on the launcher's environment
    g = os.environ.get("DS41_GPU", "").strip()
    if g:
        if not g.isdigit():
            sys.exit(f"ds41_local: DS41_GPU={g!r} is not a GPU number (nvidia-smi's index; ds41-paths.bat)")
        out["gpu"] = int(g)
    # DS41_VRAM_MARGIN=GiB (the user's, or set above for files with bigger experts): the VRAM kept free beside the expert cache
    margin = env_gib("DS41_VRAM_MARGIN", None)
    if margin is not None:
        if "--vram-margin" in a[:-1]:
            a[a.index("--vram-margin") + 1] = f"{margin:g}"
        else:
            a += ["--vram-margin", f"{margin:g}"]
    vision = vision_section(m, out.get("gpu"))
    if VISION_MISSING:
        out["vision_missing"] = ", ".join(VISION_MISSING)
    # the chat page's multi-GPU switch: the helper on the second card (serve_ds41.py starts it beside the engine), with
    # room left for the picture encoder and read-aloud when they share its card
    plan = helper_plan(out, a)
    voice = voice_section(m, out.get("gpu"), bool(plan))
    plan = share_card(plan, vision, voice)
    hf =os.path.join(os.path.dirname(os.path.abspath(__file__)), "local", "helper.json")
    if plan:
        os.makedirs(os.path.dirname(hf), exist_ok=True)
        with open(hf, "w", encoding="utf-8") as f:
            json.dump(plan, f)
        out["env"] = {**(out.get("env") or {}), "STRATA_DS41_REMOTE": plan["name"]}
        print(f"ds41_local: multi-GPU on: {plan['gpu_name']} holds experts ({plan['gib']:g} GiB)")
    elif os.path.exists(hf):
        os.remove(hf)
    # a pinned part that follows the conversation, on 128 and 192 GB PCs (pin_live)
    pl = pin_live(total_ram_gib(), os.environ.get("DS41_GGUF"), CK.get("id"), {**(out.get("env") or {}), **os.environ}, bool(plan))
    if pl:
        out["env"] = {**(out.get("env") or {}), "STRATA_PIN_LIVE": pl}
        print(f"ds41_local: STRATA_PIN_LIVE={pl}: experts this conversation keeps using move into the pinned RAM (0 = off)")
    # 16 GB cards: no more pinned RAM than Windows allows on a 64 / 96 GB PC (small_pin)
    sp = small_pin(total_ram_gib(), os.environ)
    if sp:
        out["env"] = {**(out.get("env") or {}), "STRATA_ARENA_PIN_GIB": sp}
        print("ds41_local: pinned RAM: as much as Windows allows here, less 4 GiB (not 48 GiB: too much for this PC)")
    # prompts with experts on the drive (small_pc_prompts), over the STRATA_CHUNK_CPU=0 above
    sp = small_pc_prompts(total_ram_gib(), file_tier(arena, experts), os.environ.get("DS41_GGUF"), CK.get("id"),
                          {**(out.get("env") or {}), **os.environ}, bool(plan), cfg.get("env"))
    if sp:
        out["env"] = {**(out.get("env") or {}), **sp}
        print("ds41_local: prompts on this PC: " + ", ".join(f"{k}={v}" for k, v in sp.items()))
    # measured switches (MEASURED), over the launcher's own values above, under the user's
    md = measured_defaults(total_ram_gib(), {**(cfg.get("env") or {}), **os.environ}, bool(plan))
    if not plan and ckpt.three_bit(os.environ.get("DS41_GGUF"), CK.get("id"), total_ram_gib()).get("drive"):   # experts on the drive at 192 GB
        md.update({k: "1" for k in ckpt.DRIVE_SWITCHES if k not in with_new_names({**(cfg.get("env") or {}), **os.environ})})
    if CK.get("id") not in ONE_SETTING or (page_settings() or {}).get("mode") in ("balanced", "exact"):   # Quality, Most exact
        md = {k: v for k, v in md.items() if k not in CHANGES_ANSWERS}
    md = repeat_text_env(repeat, md, with_new_names({**(cfg.get("env") or {}), **os.environ}))
    rt = {k: md.pop(k) for k in REPEAT_TEXT if k in md}
    if rt:
        print("ds41_local: many questions about the same text: on, " + ", ".join(f"{k}={v}" for k, v in rt.items()) +
              " (the Setup page or DS41_REPEAT_TEXT=off turns it off)")
        out["env"] = {**(out.get("env") or {}), **rt}
    if md:
        print("ds41_local: on by default on this PC: " + ", ".join(f"{k}={v}" for k, v in md.items()) + " (NAME=0 turns one off)")
        loop = md.pop("STRATA_LOOP_RECOVERY", None)
        if loop and "reasoning_loop_recovery" not in cfg:
            out["reasoning_loop_recovery"] = loop
        out["env"] = {**(out.get("env") or {}), **md}
    # long prompts in wider batches, on 192 GB PCs with a card of 24 GB or more (long_prompt_batch)
    lb = long_prompt_batch(total_ram_gib(), os.environ.get("DS41_GGUF"), CK.get("id"), a, {**(out.get("env") or {}), **os.environ}, bool(plan))
    if lb:
        out["env"] = {**(out.get("env") or {}), **sweep_fit_env(16384, lb, {**(out.get("env") or {}), **os.environ})}
        a[a.index("--prompt-batch") + 1] = str(lb)
        print(f"ds41_local: prompt batch {lb}: prompts over 16384 tokens are read faster (DS41_PROMPT_BATCH=16384 = the old width)")
    # prompts on 12 and 16 GB cards (small_card_prompts), over the prompt profile above
    sc = small_card_prompts(os.environ, bool(plan), cfg.get("env"))
    if sc and not big_experts:
        out["env"] = {**(out.get("env") or {}), **sc}
        print("ds41_local: prompts on this card: " + ", ".join(f"{k}={v}" for k, v in sc.items()) + " (DS41_SMALL_CARD_PROMPTS=0 = off)")
    if vision:
        out["vision"] = vision
        if "--vision" not in a:   # here, not by the server: it would add --vram-reserve-mib, which this engine refuses
            a.append("--vision")
    if voice:
        out["voice"] = voice
    return out


def share_card(plan, vision, voice=None):
    """The helper's plan with VISION_GPU_GIB fewer experts when the picture encoder runs on its card, VOICE_GPU_GIB fewer
    when read-aloud does (else unchanged)."""
    if not plan:
        return plan
    less = VISION_GPU_GIB if vision and vision.get("cuda_device") == plan["gpu"] else 0
    tts_env = ((voice or {}).get("tts") or {}).get("env") or {}
    if tts_env.get("CUDA_VISIBLE_DEVICES") == str(plan["gpu"]):
        less += VOICE_GPU_GIB
    if less:
        plan = {**plan, "gib": plan["gib"] - less, "args": list(plan["args"])}
        plan["args"][plan["args"].index("--gib") + 1] = f"{plan['gib']:g}"
    return plan


def helper_plan(out, a):
    """The Setup card's multi-GPU switch -> what ds41_helper needs, or None (off, no second card, or a card under 20 GB:
    the small-card profile has no room for the slots the helper's misses go through)."""
    if not page_settings().get("multi_gpu") or "--rank" not in a[:-1] or "-m" not in a[:-1]:
        return None
    import setup_panel
    gpus = setup_panel.list_gpus()
    h = setup_panel.helper_gpu(gpus, out.get("gpu"))
    me = next((g for g in gpus if g["index"] == out.get("gpu")), None)
    if not h or not me or me["mib"] < 20000:
        return None
    args = ["-m", a[a.index("-m") + 1], "--rank", a[a.index("--rank") + 1], "--device", "0",
            "--skip-gib", f"{me['mib'] / 1024 - 9.5:g}", "--gib", f"{h['mib'] / 1024 - 2.5:g}", "--name", "ds41_remote"]
    if "--exl3" in a[:-1]:
        args += ["--exl3", a[a.index("--exl3") + 1]]
    return {"exe": os.path.join(os.path.dirname(out["exe"]), "ds41_helper.exe"), "args": args, "gpu": h["index"],
            "gpu_name": h["name"], "gib": h["mib"] / 1024 - 2.5, "name": "ds41_remote"}


VISION_FILE = _DE.get("vision") or ""   # 1017: DeepSeek-V4.1-Flash-1017-Vision.gguf (nazeshinjite/...-1017-ds4-GGUF)
# on by default since 0.94 (the user, 11-07; off in 0.92 / 0.93), never on the engine's card unless asked: the CPU takes
# no VRAM (decode unchanged, measured); a second card reads a picture ~25x faster (RTX 3060, bf16: 0.41 vs 11.5 s on
# 6 CPU threads for a 1024x701 picture, 11-07)
VISION_DEFAULT = "on"
VISION_OFF = ("off", "0", "no", "none", "false", "disable", "disabled")
# what the encoder holds on a card: 1.4 GiB after its warm-up (bf16, a 1,001-token picture) + the CUDA context, 1.5 GiB
# measured on an RTX 3060 (11-07); the multi-GPU helper keeps this much fewer experts when they share its card
VISION_GPU_GIB = 2.0
# read-aloud (Kokoro, onnxruntime CUDA) on the helper's card: "about 1.5 GB" (voice_section's note); without this the
# helper's 2.5 GiB of headroom was all that was left for it
VOICE_GPU_GIB = 1.5


def vision_choice():
    v = os.environ.get("DS41_VISION", "").strip().lower()
    if not v:
        try:
            with open(os.path.join(ROOT, "vision-choice.txt"), encoding="utf-8-sig") as f:
                v = f.readline().strip().lower()
        except OSError:
            v = ""
    return v or VISION_DEFAULT


def vision_place(mode, engine_gpu=None, gpus=None):
    """Where pictures are read: ("off" | "cpu" | "gpu", the card's nvidia-smi number or None for the engine's own,
    a note for the startup line); (None, None, why) for a choice that is not one.  "on" / "auto": the multi-GPU
    helper's card when the Setup card's switch is on and such a card is there, else the CPU - never the engine's card
    by default (it would take the experts' VRAM)."""
    mode = (mode or VISION_DEFAULT).strip().lower()
    if mode in VISION_OFF:
        return "off", None, ""
    if engine_gpu is None:
        g = os.environ.get("DS41_GPU", "").strip()
        engine_gpu = int(g) if g.isdigit() else None
    if mode in ("on", "auto", "yes", "true", "1"):
        if not page_settings().get("multi_gpu"):
            return "cpu", None, ""
        import setup_panel
        h = setup_panel.helper_gpu(setup_panel.list_gpus() if gpus is None else gpus, engine_gpu)
        if h is None:
            return "cpu", None, "multi-GPU is on, but no second card was found"
        return "gpu", h["index"], f"on {h['name']}, GPU {h['index']}: the multi-GPU card"
    if mode == "cpu":
        return "cpu", None, ""
    main_card = "on the engine's card: its VRAM comes out of the expert cache"
    if mode in ("main", "gpu"):
        return "gpu", None, main_card
    m = re.fullmatch(r"(?:gpu|cuda)\s*[:=]?\s*(\d+)", mode)
    if m:
        n = int(m.group(1))
        if engine_gpu is not None and n == engine_gpu:
            return "gpu", None, main_card
        if gpus is None:
            import setup_panel
            gpus = setup_panel.list_gpus()
        if gpus and not any(x["index"] == n for x in gpus):
            return "cpu", None, f"there is no GPU {n} (nvidia-smi's numbers)"
        return "gpu", n, f"on GPU {n}"
    return None, None, f"pictures {mode!r} (DS41_VISION / vision-choice.txt): use on, cpu, gpu:N, main or off"


def vision_plan():
    """For the launchers (--vision-setup): "<plan> <torch>" - plan "off", "cpu" or "cuda" (pictures on a card: setup
    installs PyTorch's CUDA build, a 2.0 GB download), torch the PyTorch in this Python: "none", "cpu" or "cuda"."""
    where = vision_place(vision_choice())[0]
    return f"{'cuda' if where == 'gpu' else where or 'off'} {torch_build() or 'none'}"


def torch_build():
    """'cuda', 'cpu' or None (no PyTorch in this Python) - read from torch/version.py, without importing torch (~2 s)."""
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        return None
    where = list(spec.submodule_search_locations)[0]
    try:
        # pip writes the package's record last: without one the install was interrupted, and it is made again
        if not glob.glob(os.path.join(glob.escape(os.path.dirname(where)), "torch-*.dist-info", "RECORD")):
            return None
        with open(os.path.join(where, "version.py"), encoding="utf-8") as f:
            text = f.read()
    except OSError:
        return None
    return "cpu" if re.search(r"^cuda\s*(?::[^=]*)?=\s*None", text, re.M) else "cuda"


def vision_keep(asked=""):
    """The choice Enable Pictures.bat saves: the one asked for (None: it is not one), else the one there is; off or
    unreadable becomes "on"."""
    asked = asked.strip().lower()
    mode = asked or vision_choice()
    if vision_place(mode, gpus=[])[0] in (None, "off"):
        return None if asked else "on"
    return mode


def wheel_damage(site, dist):
    """The first file of an installed wheel (dist: "torch-*") that is missing or not as pip recorded it, or None.  All that
    the wheel put into site-packages counts: "import torch" needs torchgen/ too."""
    for rec in glob.glob(os.path.join(glob.escape(site), dist + ".dist-info", "RECORD")):
        with open(rec, encoding="utf-8", newline="") as f:
            for row in csv.reader(f):       # (not its scripts, "../../Scripts/...", nor pip's own notes)
                if len(row) != 3 or row[0].startswith("..") or ".dist-info/" in row[0] or row[0].endswith(".pyc"):
                    continue
                got = hashlib.sha256()
                try:
                    with open(os.path.join(site, row[0]), "rb") as g:
                        while part := g.read(1 << 20):
                            got.update(part)
                except FileNotFoundError:
                    return row[0]
                if row[1].startswith("sha256=") and \
                        base64.urlsafe_b64encode(got.digest()).rstrip(b"=").decode() != row[1][7:]:
                    return row[0]
    return None


def dist_infos(site, dist):
    return glob.glob(os.path.join(glob.escape(site), dist + ".dist-info"))


def package_site(module):
    """The site-packages folder that holds module, or where pip would put it"""
    spec = importlib.util.find_spec(module)
    where = list(spec.submodule_search_locations or ()) if spec else []
    return os.path.dirname(where[0]) if where else sysconfig.get_paths()["purelib"]


def package_state(module, label, dists, complete):
    """(state, why) for setup-ds41-models.bat: "missing"; "record" (an interrupted installation: pip calls it installed,
    but has no list of its files); "ok" (it loads, in a Python of its own, and complete() says so); "needs" (a package it
    uses is missing); "broken" (files gone or damaged); "fails" (its files are whole and it does not load: little free
    memory, a Windows runtime ... - not pip's to mend).  dists: its wheels ("torch-*"), the main one first."""
    site = package_site(module)
    for dist in dists:
        infos = dist_infos(site, dist)
        if infos and not any(os.path.exists(os.path.join(i, "RECORD")) for i in infos):
            return "record", f"the installation of {label} was interrupted: it is done again"
    if not dist_infos(site, dists[0]):
        return "missing", ""
    try:
        r = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True, errors="replace",
                           timeout=300)
        if r.returncode == 0 and complete():
            return "ok", ""
        said = (r.stderr.strip().splitlines() or [f"it ended with code {r.returncode}"])[-1][:300]
    except (OSError, subprocess.SubprocessError) as e:
        said = str(e)[:300]
    try:
        bad = next(filter(None, (wheel_damage(site, d) for d in dists)), None)
    except OSError as e:       # (a file that cannot be read now is not a damaged one)
        return "fails", f"{label} does not load ({said}), and its files cannot be checked ({e})"
    if bad:
        return "broken", f"the {label} in .venv does not load, {bad} is missing or damaged: it is installed again"
    m = re.match(r"ModuleNotFoundError: No module named '([^'.]+)", said)
    if m and m.group(1) != module:
        return "needs", f"{label} needs the package {m.group(1)}: it is installed"
    return "fails", (f"{label} is installed and its files are whole, but it does not load: {said}\n"
                     "It was left as it is.  If memory is short, close DeepSeek and other big programs, then try again.")


def torch_state():
    return package_state("torch", "PyTorch", ("torch-*",), torch_build)


def voice_state(dev):
    """package_state for voice's sherpa-onnx.  dev "gpu": its CUDA build (another build is "missing"); "cpu": either build
    does, and the CPU build needs its second wheel, sherpa-onnx-core."""
    site = package_site("sherpa_onnx")
    cuda = dist_infos(site, "sherpa_onnx-*+cuda*")
    if not cuda and (dev == "gpu" or not dist_infos(site, "sherpa_onnx_core-*")):
        return "missing", ""
    return package_state("sherpa_onnx", "sherpa-onnx", ("sherpa_onnx-*", "sherpa_onnx_core-*"),
                         lambda: dev != "gpu" or sherpa_cuda())


VISION_MISSING = []   # what vision_section found missing: the config's "vision_missing", for the server's answers


def vision_section(m, engine_gpu=None):
    """The server's "vision" section for the pictures choice, or None (off, or not set up: said in one line)."""
    VISION_MISSING.clear()
    where, dev, note = vision_place(vision_choice(), engine_gpu)
    if where is None:
        print(f"ds41_local: {note} - text only")
        return None
    if where == "off":
        return None
    side, ref = m + "/" + VISION_FILE, ROOT.replace("\\", "/") + "/tools/v41/vision/deepseek"
    missing = [os.path.basename(p) for p in (side, ref + "/vision.py") if not os.path.exists(p)]
    if not VISION_FILE:   # a checkpoint without a vision file (data/ds41/checkpoints.json) yet
        missing.insert(0, f"a vision file for checkpoint {CK['id']}")
    build = torch_build()
    if build is None:
        missing.append("PyTorch")
    if missing:
        VISION_MISSING.extend(missing)
        print(f"ds41_local: pictures are on but not set up - missing {', '.join(missing)}: text only.  "
              f"Enable Pictures.bat sets them up (Disable Pictures.bat turns them off)")
        return None
    if where == "gpu" and build != "cuda":
        print(f"ds41_local: pictures would run {note}, but this PyTorch is the CPU build: they run on the CPU.  "
              f"Enable Pictures.bat installs the CUDA build (a 2.0 GB download)")
        where, note = "cpu", ""
    elif note and where == "cpu":
        print(f"ds41_local: pictures on the CPU ({note})")
    v = {"exe": ROOT.replace("\\", "/") + "/tools/v41/vision/ds41_vision.py", "mmproj": side,
         "model": os.environ["DS41_GGUF"], "reference_dir": ref, "gpu": where == "gpu"}
    if where == "gpu":   # DS41_VISION_DTYPE=f32: the CPU's exact output, ~1.1 GB more VRAM
        v["dtype"] = os.environ.get("DS41_VISION_DTYPE", "").strip().lower() or "bf16"
        if dev is not None:   # the server starts the encoder with CUDA_VISIBLE_DEVICES=dev (server.vision_env)
            v["cuda_device"] = dev
        v["where"] = note
    else:   # i5-13600K: 6 threads 8.1 s for a 1024x701 photo, 14 threads 9.2 s (the E-cores slow it down)
        v["threads"] = max(1, min(6, os.cpu_count() or 1))
        if vision_lazy():
            # 1107 review: the CPU encoder holds 3.9 GB of RAM (4.3 GB peak; PyTorch alone 1.5 GB), taken from the
            # ~14 GiB the RAM reserve leaves Windows on a 64 / 96 GB PC.  There it starts with the first picture (a few
            # seconds, once) and stops after VISION_LAZY_IDLE_S without one; serve_ds41 skips lazy mode's VRAM step
            # (this engine has no VRAM command)
            v.update({"lazy": True, "lazy_idle_s": VISION_LAZY_IDLE_S, "lazy_reserve_mib": 0})
            print(f"ds41_local: pictures on the CPU, started with the first picture ({total_ram_gib():.0f} GiB of RAM)")
    return v


# 170 (1107 vision review, was 110): a 128 GB PC's arena is total - 28 = ~100 GiB, not capped, so it has the same
# headroom as a 64 GB one; only from ~168 GiB does the 140 GiB cap leave spare RAM for a resident encoder.
VISION_LAZY_BELOW_GIB, VISION_LAZY_IDLE_S = 170, 600


def vision_lazy():
    """A CPU encoder that starts with the first picture: under VISION_LAZY_BELOW_GIB of RAM, or DS41_VISION_LAZY=1
    (=0: resident whatever the RAM)."""
    v = os.environ.get("DS41_VISION_LAZY", "").strip()
    if v in ("0", "1"):
        return v == "1"
    return is_on(os.environ.get("DS41_RAM_LEAN")) or total_ram_gib() < VISION_LAZY_BELOW_GIB


# Voice (off by default): dictation and read-aloud, serve/speech.py run by sherpa-onnx, started on first use and stopped
# after VOICE_IDLE_S idle.  Enable Voice.bat (setup-ds41-models.bat voice cpu|gpu) downloads the models into
# <models>/speech and writes voice-choice.txt.
VOICE_ASR = "parakeet-tdt-0.6b-v3-int8"     # csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8 (CC-BY-4.0), 671 MB
VOICE_TTS = "kokoro-multi-lang-v1_0"        # csukuangfj/kokoro-multi-lang-v1_0 (Apache-2.0), 401 MB
VOICE_VAD = "silero_vad.onnx"               # Silero VAD (MIT), 0.6 MB: cuts long recordings at pauses
VOICE_IDLE_S = 600
# i5-13600K, efficiency cores, the model idle (11-07): dictation 0.66 s for a 5 s clip (4 threads); read-aloud 2.6 s
# for 5.1 s of speech at 4 threads, 1.7 s at 8.  Any core, 4 threads: 0.29 s and 1.0 s - but those are the expert
# threads' cores.  While the model writes, its expert pool uses every core, the efficiency cores too: read-aloud then
# took 16 s for 5.9 s of speech (6 threads), dictation 1-10 s.
VOICE_THREADS = {"asr": 4, "tts": 6}


def voice_choice():
    v = os.environ.get("DS41_VOICE", "").strip().lower()
    if not v:
        try:
            with open(os.path.join(ROOT, "voice-choice.txt"), encoding="utf-8-sig") as f:
                v = f.readline().strip().lower()
        except OSError:
            v = ""
    return v or "off"


def voice_keep(asked=""):
    """The choice Enable Voice.bat saves: cpu, gpu or gpu:N as asked for (None: it is not one), else the one there is;
    off or unreadable becomes "cpu"."""
    asked = asked.strip().lower()
    mode = asked or voice_choice()
    return mode if re.fullmatch(r"cpu|gpu(:\d+)?", mode) else None if asked else "cpu"


def sherpa_cuda():
    """True when the installed sherpa-onnx is its CUDA build (it carries onnxruntime's CUDA provider)."""
    spec = importlib.util.find_spec("sherpa_onnx")
    if spec is None or not spec.submodule_search_locations:
        return False
    lib = os.path.join(list(spec.submodule_search_locations)[0], "lib")
    return any(os.path.exists(os.path.join(lib, n))
               for n in ("onnxruntime_providers_cuda.dll", "libonnxruntime_providers_cuda.so"))


def voice_section(m, engine_gpu=None, helper_on=False):
    """The server's "voice" section (dictation + read-aloud), or None (off, or not set up: said in one line).
    "cpu": the efficiency cores of a hybrid Intel CPU (any core elsewhere); "gpu" / "gpu:N": read-aloud on a second
    NVIDIA card (dictation stays on the CPU: the int8 Parakeet is faster there - 0.66 s vs 0.87 s for a 5 s clip, 11-07;
    Kokoro on a 3060 0.47 s vs 2.6 s on the efficiency cores for 5.1 s of speech)."""
    mode = voice_choice()
    if mode in ("off", "0", "no", "none", "false"):
        return None
    if mode != "cpu" and not re.fullmatch(r"gpu(:\d+)?", mode):
        print(f"ds41_local: voice {mode!r} (DS41_VOICE / voice-choice.txt): use cpu, gpu or off - voice off")
        return None
    d = os.path.join(m, "speech")
    need = {"asr": os.path.join(d, VOICE_ASR, "encoder.int8.onnx"), "tts": os.path.join(d, VOICE_TTS, "model.onnx")}
    missing = [os.path.basename(os.path.dirname(p)) for p in need.values() if not os.path.exists(p)]
    if importlib.util.find_spec("sherpa_onnx") is None:
        missing.append("sherpa-onnx (the speech runtime)")
    if missing:
        print(f"ds41_local: voice is on but not set up - missing {', '.join(missing)}: voice off.  "
              f"Enable Voice.bat sets it up")
        return None
    env, device = {}, "cpu"
    if mode.startswith("gpu"):
        gpu = int(mode[4:]) if ":" in mode else None
        if gpu is None:
            import setup_panel
            h = setup_panel.helper_gpu(setup_panel.list_gpus(), engine_gpu)
            gpu = h["index"] if h else None
        if gpu is None or gpu == engine_gpu:
            print("ds41_local: voice on a second card was asked for, but there is none - voice on the CPU")
        elif not sherpa_cuda():
            print("ds41_local: voice on a second card needs sherpa-onnx's CUDA build (Enable Voice.bat gpu) - "
                  "voice on the CPU")
        else:
            # nvidia-smi's numbering, as the helper and the picture encoder use (not CUDA's fastest-first)
            env, device = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}, "cuda"
            if helper_on:
                print(f"ds41_local: voice shares GPU {gpu} with the multi-GPU helper (about 1.5 GB of it)")
    py = sys.executable.replace("\\", "/")
    script = ROOT.replace("\\", "/") + "/serve/speech.py"
    out = {"lazy_idle_s": VOICE_IDLE_S}
    for kind, port, folder in (("asr", 5110, VOICE_ASR), ("tts", 5210, VOICE_TTS)):
        args = ["-I", script, "--kind", kind, "--port", "{port}", "--model", os.path.join(d, folder).replace("\\", "/"),
                "--threads", str(VOICE_THREADS[kind]), "--device", device if kind == "tts" else "cpu",
                "--cpus", f"e{VOICE_THREADS[kind]}"]
        if kind == "asr" and os.path.exists(os.path.join(d, VOICE_VAD)):
            args += ["--vad", os.path.join(d, VOICE_VAD).replace("\\", "/")]
        out[kind] = {"cmd": py, "args": args, "port": port, "start_timeout_s": 180, "lazy_reserve_mib": 0,
                     "show_log": True, **({"env": env} if env and kind == "tts" else {})}
    return out


DEFAULT_NAME = "deepseek-v4.1-flash-1017-ds4-q2"   # the shipped config's model_name
ID_PREFIX = CK.get("model_id_prefix") or "deepseek-v4.1-flash"   # 1017: deepseek-v4.1-flash-1017


def model_names(path):
    """(model id, display name) for the model file the engine loads"""
    b = os.path.basename(path)
    low = b.lower()
    if low and low in (Q2_FILE.lower(), SLIM_FILE.lower()):
        tag, label = "ds4-q2", "ds4 Q2"
    elif low.startswith("ds41-gsq-") and low.endswith(".gguf"):          # a GSQ build: ds41-gsq-iq2_xs.gguf
        tag = "gsq-" + low[len("ds41-gsq-"):-len(".gguf")]
        label = "GSQ " + tag[4:].upper()
    elif re.search(r"UD-[A-Z0-9_]+", b):                                  # Unsloth: ...-UD-IQ1_S-00001-of-00005.gguf
        q = re.search(r"UD-[A-Z0-9_]+", b).group(0)
        tag, label = q.lower(), "Unsloth " + q
    else:                                                                 # any other GGUF: its own name
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", b[:-5] if low.endswith(".gguf") else b)
        tag, label = re.sub(r"[^a-z0-9._-]+", "-", stem.lower()).strip("-"), stem
    return f"{ID_PREFIX}-{tag}", f"DeepSeek V4.1 Flash · {label}"


def derived_in_use(cfg):
    """{role: path} of the checkpoint-derived files this config gives the engine and the server (R-2): the rank file,
    the drafter and its expert counts (KEEP), the Engram hot set, Engram tables in their own folder, the vision file,
    EXL3 experts, the tokenizer export.  The engine's environment is this process's (the launcher's) plus the config's
    "env" (ENGINE_ENV above wins)."""
    a = cfg.get("args", [])
    env = {**os.environ, **(cfg.get("env") or {})}
    root = cfg.get("cwd") or ROOT

    def at(p):
        return p if os.path.isabs(p) else os.path.join(root, p)
    files = {}
    if "--rank" in a[:-1]:
        files["rank"] = at(a[a.index("--rank") + 1])
    if env.get("STRATA_SERVE_DSPARK", "").strip():
        files["drafter"] = env["STRATA_SERVE_DSPARK"]
        keep = env.get("STRATA_DSPARK_KEEP", "").strip()
        if keep:   # <counts file>:<K>[,<K1>,<K2>] - a Windows path has a ':' of its own
            p, _, ks = keep.rpartition(":")
            files["keep"] = at(p if p and re.fullmatch(r"[\d,]+", ks) else keep)
    hot = env.get("STRATA_ENGRAM_HOT", "").strip()
    if hot and hot != "0":
        files["engram_hot"] = hot
    model = a[a.index("-m") + 1] if "-m" in a[:-1] else ""
    for i, x in enumerate(a[:-1]):
        if x == "--engram":
            for d in a[i + 1].split(";"):
                if d and d != model and os.path.isdir(d):
                    files["engram"] = d
    if cfg.get("vision") and cfg["vision"].get("mmproj"):
        files["vision"] = cfg["vision"]["mmproj"]
    if "--exl3" in a[:-1]:
        files["exl3"] = a[a.index("--exl3") + 1]
    if cfg.get("tokenizer"):
        files["tokenizer"] = cfg["tokenizer"]
    return files


def checkpoint_report(cfg):
    """R-2: which checkpoint the model is (its stamp, file name or GGUF metadata; data/ds41/checkpoints.json), one line
    on it, and a WARNING line for every derived file in use that was built from another checkpoint - and for a model
    of another checkpoint than the launcher's file names (DS41_CHECKPOINT).  The config gets "checkpoint",
    "model_key" (R-6: the main model's files + fingerprint - what the server keys the state learned from the model's
    weights by: the learned expert profile, the reasoning memory) and "load_key" (the model key plus the drafter and
    EXL3 files: what the load-time estimate depends on).  A drafter made again, or a start with or without it, changes
    "load_key" only.  Warnings only: nothing is refused here."""
    a = cfg.get("args", [])
    if "-m" not in a[:-1]:
        return
    model = a[a.index("-m") + 1]
    files = derived_in_use(cfg)
    try:
        mid, mfp, how = ckpt.which(model)
        _, warns = ckpt.check(model, files)
    except Exception as e:  # noqa: BLE001  (a broken stamp or table must not stop a start)
        print(f"ds41_local: checkpoint check skipped ({e})")
        return
    if mid is None:
        print(f"ds41_local: checkpoint of {os.path.basename(model)}: unknown (no stamp, and neither its name nor its "
              f"metadata names one) - derived files not checked")
    else:
        label = (ckpt.load()["checkpoints"].get(mid) or {}).get("label", mid)
        print(f"ds41_local: checkpoint {mid} ({label}, fingerprint {mfp or '?'}, by the model's {how})")
        if mid != CK["id"]:
            warns.insert(0, f"the model is checkpoint {mid}, but the launcher's file names are checkpoint {CK['id']}'s "
                            f"(DS41_CHECKPOINT / data/ds41/checkpoints.json 'default')")
    for w in warns:
        print(f"ds41_local: WARNING - {w}.  Rebuild it from this checkpoint (setup-ds41-models.bat) or pick the "
              f"matching model (Choose Model.bat): mixing checkpoints costs speed and drafts, never correctness")
    cfg["checkpoint"] = {"id": mid, "fingerprint": mfp, "how": how, "files": CK["id"]}
    try:
        cfg["model_key"] = ckpt.model_key([model], mfp)
        cfg["load_key"] = ckpt.model_key([model, files.get("drafter"), files.get("exl3")], mfp)
    except OSError as e:
        print(f"ds41_local: model key skipped ({e})")


# R-6: state that outlives a start and depends on the model's weights, keyed by the model key ("model_key" above:
# the main model only) - or, for the load-time estimate, by "load_key" (the model key + the drafter and EXL3 files).
#   on disk, ours:   <config>.last-start.json (the load-time estimate)            -> deleted here when load_key changes
#                    the config's "expert_profile_save" (opt-in, learned tier)    -> the server ignores and deletes it
#                                                                                    (<save>.model-key differs)
#   on disk, derived (rank, KEEP, drafter, vision, Engram hot set, tokenizer)     -> stamps + checkpoint_report()
#   the user's own:  "slot_save_path" session files                             -> left alone: the engine refuses a
#                                                                                    file saved with another model
#                                                                                    (conversation_file.cpp fingerprint)
#   in the engine process only (die with it; a model change is a new engine process): conversation cache slots,
#   snapshots + snapshot stack, keep-cache, the parked conversation, DSpark seed rows; in the server process only:
#   reasoning memory (bound to the key: serve/reasoning_memory.py), stored responses, the tokenizer's prefix memo,
#   the vision encoder's per-start temp folder
MODEL_KEY_FILE = "model-key.json"


def model_state(cfg, out_path):
    """R-6: the load key (the model key + drafter / EXL3 files) against the last start's (<config folder>/
    model-key.json); when it changed, the persisted state above that is ours - the load-time estimate - is cleared.
    The first start with this file only records the keys."""
    key = cfg.get("model_key")
    lkey = cfg.get("load_key") or key
    if not key:
        return
    d = os.path.dirname(os.path.abspath(out_path))
    path = os.path.join(d, MODEL_KEY_FILE)
    try:
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        prev, prev_l = rec.get("model_key"), rec.get("load_key") or rec.get("model_key")
    except (OSError, ValueError, AttributeError):
        prev = prev_l = None
    if prev == key and prev_l == lkey:
        return
    if prev_l and prev_l != lkey:
        cleared = []
        last = os.path.splitext(os.path.abspath(out_path))[0] + ".last-start.json"
        if os.path.exists(last):
            try:
                os.remove(last)
                cleared.append(os.path.basename(last))
            except OSError:
                pass
        what = (f"the model changed since the last start (key {prev} -> {key})" if prev != key else
                f"the drafter / EXL3 files changed since the last start (load key {prev_l} -> {lkey})")
        print(f"ds41_local: {what}" + (f": cleared {', '.join(cleared)}" if cleared else ""))
    a = cfg.get("args", [])
    try:
        with open(path + ".part", "w", encoding="utf-8") as f:
            json.dump({"model_key": key, "load_key": lkey,
                       "model": os.path.basename(a[a.index("-m") + 1]) if "-m" in a[:-1] else None,
                       "checkpoint": (cfg.get("checkpoint") or {}).get("id")}, f, indent=1)
        os.replace(path + ".part", path)
    except OSError:
        pass


def main():
    if sys.argv[1:] == ["--vision-setup"]:   # first-start.bat, setup-ds41-models.bat: "<plan> <torch>"
        print(vision_plan())
        return
    if sys.argv[1:2] == ["--vision-keep"]:   # setup-ds41-models.bat pictures [CHOICE]
        keep = vision_keep(" ".join(sys.argv[2:]))
        if keep is None:
            sys.exit(f"{' '.join(sys.argv[2:])!r} is not a place to read pictures: use on, cpu, gpu:N or main "
                     "(Disable Pictures.bat turns them off)")
        print(keep)
        return
    if sys.argv[1:2] == ["--voice-keep"]:    # setup-ds41-models.bat voice [CHOICE]
        keep = voice_keep(" ".join(sys.argv[2:]))
        if keep is None:
            sys.exit(f"{' '.join(sys.argv[2:])!r} is not a place to run voice: use cpu, gpu or gpu:N")
        print(keep)
        return
    # setup-ds41-models.bat, first-start.bat: one word for it, the reason for the user
    if sys.argv[1:] == ["--torch-state"] or sys.argv[1:] in (["--voice-state", "cpu"], ["--voice-state", "gpu"]):
        state, why = torch_state() if sys.argv[1] == "--torch-state" else voice_state(sys.argv[2])
        if why:
            print(why, file=sys.stderr)
        print(state)
        return
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    try:
        with open(sys.argv[1], encoding="utf-8-sig") as f:
            raw = json.load(f)
    except (OSError, ValueError) as e:
        sys.exit(f"ds41_local: cannot read {sys.argv[1]}: {e}")
    cfg = expand(raw)
    page_access(cfg, page_settings())
    args = cfg.get("args", [])
    if "-m" in args[:-1]:
        mid, shown = model_names(args[args.index("-m") + 1])
        if "--exl3" in args[:-1]:   # EXL3 experts on the default GGUF: named after the experts
            b = re.search(r"EXL3-([0-9.]+)bpw", args[args.index("--exl3") + 1], re.I)
            bpw = b.group(1) if b else ""
            mid = f"{ID_PREFIX}-exl3-{bpw}bpw" if bpw else f"{ID_PREFIX}-exl3"
            shown = f"DeepSeek V4.1 Flash · EXL3 {bpw} bpw".replace("  ", " ")
        if cfg.get("model_name", DEFAULT_NAME) == DEFAULT_NAME:
            cfg["model_name"] = mid
        cfg.setdefault("display_name", shown)
    checkpoint_report(cfg)
    warn = high_bias_warning((cfg.get("checkpoint") or {}).get("id"), os.environ)
    if warn:
        print(warn)
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True)
    model_state(cfg, sys.argv[2])
    # the PC stays awake while a request runs (serve/keepawake.py); set here, not in the tracked config, which users
    # edit (a changed line there would stop their git pull) - their own "prevent_sleep": false still wins
    cfg.setdefault("prevent_sleep", True)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    a = cfg.get("args", [])
    gib = a[a.index("--arena-gib") + 1] if "--arena-gib" in a else "?"
    # every file / folder the engine and server open at start (a missing one failed later, with a vaguer message)
    paths = [cfg.get("exe"), cfg.get("tokenizer")] + [a[i + 1] for i, x in enumerate(a[:-1])
                                                      if x in ("-m", "--rank", "--exl3")]
    paths += [d for i, x in enumerate(a[:-1]) if x == "--engram" for d in a[i + 1].split(";")]   # a list of folders
    missing = list(dict.fromkeys(p for p in paths if p and not os.path.exists(p)))   # (the model may be its Engram too)
    model = a[a.index("-m") + 1] if "-m" in a else "?"
    x3 = a[a.index("--exl3") + 1] if "--exl3" in a[:-1] else ""
    print(f"ds41_local: {total_ram_gib():.0f} GiB RAM -> expert arena {gib} GiB, route bias {out_bias(args)}; model {os.path.basename(model)}"
          + (f" with the EXL3 experts in {os.path.basename(x3)}" if x3 else "")
          + f" (Choose Model.bat picks another); models in {os.environ['DS41_MODELS']}")
    try:
        arena = float(gib)
    except ValueError:
        arena = None
    if arena and not missing:
        try:
            import gguf_head
            experts = None if x3 else gguf_head.expert_gib(model)
        except Exception:
            experts = None
        need = ram_needed(arena, experts)
        free = settled_free_ram(need)
        warn = free_ram_warning(free, need)
        if warn:
            print(warn)
        else:   # it fits: say what other programs keep, and warn when that is little
            v = cfg.get("vision") or {}
            print(ram_line(free, arena, experts, bool(v) and not v.get("gpu") and not v.get("lazy"),
                           is_on(os.environ.get("DS41_RAM_LEAN"))))
    # under ~110 GB of RAM the ds4 Q2 file reads most experts from the SSD (measured, an RTX 3090): one line on the
    # model that runs better there - 1214's UD-IQ2_XXS, the pick from 60 GB (pick_model.pick_for), or UD-IQ1_M below that
    if total_ram_gib() < 102 and os.path.basename(model) and os.path.basename(model) in (Q2_FILE, SLIM_FILE):
        q = "UD-IQ2_XXS" if round(total_ram_gib()) >= 60 else "UD-IQ1_M"
        print(f"ds41_local: tip - with this much RAM, Unsloth's {q} of 1214 writes faster than the ds4 Q2 file: Choose Model.bat, "
              f"'download Unsloth {q}'")
    if note := pick_note(model, total_ram_gib()):
        print(note)
    if cfg.get("vision"):
        where = (cfg["vision"].get("where") or "on the GPU") if cfg["vision"]["gpu"] else "on the CPU"
        if cfg["vision"].get("lazy"):
            where += ", loaded with the first picture"
        print(f"ds41_local: pictures on ({where}); Disable Pictures.bat turns them off")
    if cfg.get("voice"):
        env = cfg["voice"]["tts"].get("env") or {}
        print(f"ds41_local: voice on (read-aloud on {'GPU ' + env['CUDA_VISIBLE_DEVICES'] if env else 'the CPU'}, "
              f"dictation on the CPU; "
              f"the speech models start with the first use)")
    for p in missing:
        print(f"ds41_local: MISSING {p}  (see README.md, 'Setup')")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
