#!/usr/bin/env python3
"""Tests for setup_panel.py and pick_model.py --first (CPU, no model).  Run: python tools/v41/serve/test_setup_panel.py"""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  " + str(detail)[:300]))
    if not ok:
        FAILS.append(name)


def gguf(path, kv):
    """a GGUF with only metadata"""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    body = b""
    for k, v in kv.items():
        body += s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<I", 4) + struct.pack("<I", v))
    Path(path).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + body)


tmp = tempfile.mkdtemp()
models = os.path.join(tmp, "models")
os.makedirs(models + "/custom")
os.environ["DS41_MODELS"] = models
os.environ["DS41_RAM_GB"] = "192"
os.environ["DS41_GPU"] = "0"
import pick_model as P  # noqa: E402
import setup_panel as SP  # noqa: E402
P.ROOT = tmp
P.CHOICE = SP.P.CHOICE = os.path.join(tmp, "model-choice.txt")
SP.SETTINGS = os.path.join(tmp, "delta-settings.json")
SP.list_gpus = lambda: [{"index": 0, "name": "RTX 3090", "mib": 24576}, {"index": 1, "name": "RTX 3060", "mib": 12288}]

# the recommendation (1214, the default): UD-IQ2_XXS from 60 GB up and when the RAM is not known, UD-IQ1_M below; 1017 keeps
# UD-IQ1_M under 110 GB
for ram in (192, 128, 110, 109, 96, 64, 60, None):
    check(f"{ram} GB -> UD-IQ2_XXS", SP.recommended(ram) == SP.recommended(ram, "1214") == "UD-IQ2_XXS")
for ram in (59, 48, 32):
    check(f"{ram} GB -> UD-IQ1_M", SP.recommended(ram) == "UD-IQ1_M")
check("1017 keeps its picks", [SP.recommended(r, "1017") for r in (192, 110, 109, 64)] == ["UD-IQ2_XXS"] * 2 + ["UD-IQ1_M"] * 2)
check("the menu tags: 1214 by bits, 1017 by RAM", [P.quant_tag(q, c) for c in ("1214", "1017") for q in ("UD-IQ2_XXS", "UD-IQ1_M")]
      == [" (2-bit)", " (1-bit, faster)", " (110 GB and up)", " (under 110 GB)"])
check("UD-Q2_K_XL is the quality pick on 1017, not tried on 1214", P.quant_tag("UD-Q2_K_XL", "1017") == " (quality)"
      and P.quant_tag("UD-Q2_K_XL", "1214") == " (not tried on 1214)" and P.quant_tag("UD-IQ3_S", "1214") == "")
G24 = {"mib": 24576}
check("the card says what the second card turns off",
      "PIN_LIVE" in SP.multi_gpu_note(128, G24) and "wider" not in SP.multi_gpu_note(128, G24)
      and "PIN_LIVE" in SP.multi_gpu_note(192, G24) and "wider" in SP.multi_gpu_note(192, G24)
      and "PIN_LIVE" not in SP.multi_gpu_note(256, G24) and "wider" in SP.multi_gpu_note(256, G24)
      and all("PIN_LIVE" in SP.multi_gpu_note(r, G24) and "1214" in SP.multi_gpu_note(r, G24) and "wider" not in SP.multi_gpu_note(r, G24) for r in (64, 96))
      and all("speed-ups of 1.0 that were measured with one card only" in SP.multi_gpu_note(r, c) for r in (None, 32, 64, 128, 192) for c in (G24, None)))
check("nothing more is said where the engine's card never had it",
      SP.multi_gpu_note(128, {"mib": 16376}) == SP.multi_gpu_note(192, None) == SP.multi_gpu_note(32, G24)
      and "UD-IQ2_XXS" not in SP.multi_gpu_note(32, G24)
      and "PIN_LIVE" in SP.multi_gpu_note(128, {"mib": 32607}) and "wider" in SP.multi_gpu_note(192, {"mib": 32607}))
import ds41_local as DL
xxs = "x-1214-UD-IQ2_XXS-00001-of-00006.gguf"
check("the note follows ds41_local.py's own limits", all(
    ("PIN_LIVE" in SP.multi_gpu_note(r, {"mib": v})) == bool(DL.pin_live(r, xxs, "1214", {"VRAM_MIB": str(v), "STRATA_SERVE_DSPARK": "d"}))
    and ("wider" in SP.multi_gpu_note(r, {"mib": v})) == bool(DL.long_prompt_batch(r, xxs, "1214", ["--prompt-batch", "16384"], {"VRAM_MIB": str(v)}))
    for r in (64, 96, 110, 128, 169, 170, 192, 200, 256) for v in (12288, 16376, 20480, 24564, 32607)))
check("a small card: what the speeds mean for it, from 20 GB up nothing", all(P.card_note(m) == "" for m in (None, 0, 20475, 23028, 24576, 32607))
      and "three quarters" in P.card_note(16376) and "a little over a third" in P.card_note(12282) and "Yours has 12 GB" in P.card_note(12282)
      and "not start" in P.card_note(8188))
check("the 1-bit files are still offered", "UD-IQ1_S" in P.UNSLOTH_Q and "UD-IQ1_M" in P.UNSLOTH_Q)

# the Speed / Quality switch: this PC's default, the measured notes, a chosen Fast stays Fast
IQ1M = "unsloth/UD-IQ1_M/DeepSeek-V4.1-Flash-1017-UD-IQ1_M-00001-of-00005.gguf"   # 1017's numbers below
check("64 GB + UD-IQ1_M defaults to Quality", SP.default_mode(IQ1M, 64) == "balanced")
check("96 GB + UD-IQ1_S defaults to Quality", SP.default_mode("x-1017-UD-IQ1_S-00001-of-00005.gguf", 96) == "balanced")
check("128 GB + UD-IQ1_M and 64 GB + UD-IQ2_XXS default to Fast",
      SP.default_mode(IQ1M, 128) == "fast" and SP.default_mode("x-1017-UD-IQ2_XXS-00001-of-00006.gguf", 64) == "fast")
n = SP.mode_notes(IQ1M, 64)
check("notes at 64 GB, UD-IQ1_M", n["balanced"] == "89.9% agreement, 35 tok/s" and n["fast"] == "87.7% agreement, 42 tok/s"
      and n["exact"] == "91.2% agreement, 16 tok/s", n)
check("a cell that was not measured stays empty", SP.mode_notes(IQ1M, 192)["balanced"] == "", SP.mode_notes(IQ1M, 192))
IQ1M_14, IQ2_14 = IQ1M.replace("1017", "1214"), "DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
check("1214 has one setting beside Most exact, with its own speeds and no 1017 numbers",
      SP.mode_notes(IQ2_14, 192) == {"auto": f"{P.SPEED_1214[0]:.0f} tok/s", "exact": ""}
      and [SP.mode_notes(IQ2_14, r)["auto"] for r in (128, 96, 64)] == [f"{x:.0f} tok/s" for x in P.SPEED_1214[1:]], SP.mode_notes(IQ2_14, 192))
check("1214's UD-IQ1_M under 110 GB: the same setting name, its own speeds",
      [SP.mode_notes(IQ1M_14, r)["auto"] for r in (192, 96, 64)] == ["", *(f"{x:.0f} tok/s" for x in P.SPEED_1214_1BIT)]
      and {SP.default_mode(f, r) for f in (IQ1M_14, IQ2_14) for r in (64, 96, 128, 192)} == {"auto"})
check("1017 keeps its three choices", list(SP.mode_notes(IQ1M, 64)) == ["fast", "balanced", "exact"])
import ds41_local as _L  # noqa: E402
check("a saved Quality is shown on 1214 as a third choice, only where Standard skips",
      set(SP.mode_notes(IQ2_14, 192, None, "balanced")) == {"auto", "exact", "balanced"}
      and set(SP.mode_notes(IQ1M_14, 64, None, "balanced")) == {"auto", "exact"}
      and set(SP.mode_notes(IQ2_14, 192, None, "fast")) == {"auto", "exact"})
check("the page is told where Standard skips", SP.skips_light(IQ2_14, 192) and not SP.skips_light(IQ2_14, 64)
      and not SP.skips_light(IQ1M_14, 64) and not SP.skips_light(IQ1M, 192))
check("page and launcher agree on who has one setting", SP.ONE_SETTING == _L.ONE_SETTING)
IQ3_14 = IQ2_14.replace("IQ2", "IQ3")
check("1214's 3-bit file: its own speed, and the page is told that it leans more", SP.mode_notes(IQ3_14, 192)["auto"] == "36 tok/s"
      and [SP.leans_more(IQ3_14, r) for r in (192, 128, 96, 64)] == [True, True, True, True] and not SP.leans_more(IQ2_14, 192)
      and [SP.skips_light(IQ3_14, r) for r in (192, 128, 96, 64)] == [True, True, False, False])
check("an own model has no notes", not any(SP.mode_notes("custom/mine.gguf", 64).values()))
check("64 GB and 1214's 2-bit file: the page is told that it leans more there", [SP.leans_for_ram(IQ2_14, r) for r in (192, 128, 96, 64, None)] == [False] * 3 + [True, False]
      and not SP.leans_for_ram(IQ1M_14, 64) and not SP.leans_for_ram(IQ3_14, 64) and not SP.leans_for_ram(IQ2_14.replace("1214", "1017"), 64))
check("own-model rows carry the switch's default", all("default_mode" in r and "modes" in r for r in SP.catalog(models)["models"]))
check("an old page's saved fast is not a choice", SP.chosen_mode({"mode": "fast"}) is None)
check("a chosen fast is", SP.chosen_mode({"mode": "fast", "mode_chosen": True}) == "fast")
check("quality / exact are always choices", SP.chosen_mode({"mode": "balanced"}) == "balanced" and SP.chosen_mode({"mode": "exact"}) == "exact")

# the custom check
good = models + "/custom/mine.gguf"
gguf(good, {"general.architecture": "deepseek41", "deepseek41.expert_count": 384})
gguf(models + "/custom/split-00001-of-00003.gguf", {"general.architecture": "deepseek41", "deepseek41.expert_count": 384})
gguf(models + "/custom/split-00002-of-00003.gguf", {"general.architecture": "deepseek41"})
part = next(x for x in SP.custom_models(models) if x["name"] == "split-00001-of-00003.gguf")
check("a split model with a file missing is refused, and which one is said", not part["ok"] and "split-00003-of-00003.gguf" in part["why"], part)
gguf(models + "/custom/split-00003-of-00003.gguf", {"general.architecture": "deepseek41"})
gguf(models + "/custom/llama.gguf", {"general.architecture": "qwen3"})
gguf(models + "/custom/pruned.gguf", {"general.architecture": "deepseek41", "deepseek41.expert_count": 192})
Path(models + "/custom/junk.gguf").write_bytes(b"not a model")
# 0.96: files made to break the reader, and EXL3 folders with an odd config.json, are refused in words as well
deep = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1) + b"k" + struct.pack("<I", 9) + struct.pack("<IQ", 9, 1) * 5000
Path(models + "/custom/deep.gguf").write_bytes(deep)
Path(models + "/custom/long.gguf").write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 63))
gguf(models + "/custom/named.gguf", {"general.architecture": "x" * 5000})
for name, text in (("odd-number", "5"), ("odd-deep", "[" * 100000)):
    os.makedirs(models + "/custom/" + name)
    Path(models + f"/custom/{name}/config.json").write_text(text)
odd = {x["name"]: x for x in SP.custom_models(models)}
for name in ("deep.gguf", "long.gguf", "named.gguf", "odd-number", "odd-deep"):
    check(f"{name} is refused with a short reason", not odd[name]["ok"] and 0 < len(odd[name]["why"]) < 300, odd[name])
    p = models + "/custom/" + name
    shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
c = {x["name"]: x for x in SP.custom_models(models)}
check("a DeepSeek GGUF passes", c["mine.gguf"]["ok"] and c["mine.gguf"]["needs_default"], c.get("mine.gguf"))
check("a split model's first file passes, on its own", c["split-00001-of-00003.gguf"]["ok"] and not c["split-00001-of-00003.gguf"]["needs_default"])
check("later shards are not listed", "split-00002-of-00003.gguf" not in c)
check("another architecture is refused", not c["llama.gguf"]["ok"] and "qwen3" in c["llama.gguf"]["why"], c["llama.gguf"])
check("a pruned model is refused", not c["pruned.gguf"]["ok"] and "384" in c["pruned.gguf"]["why"])
check("a broken file is refused", not c["junk.gguf"]["ok"])

# the list, without the default installed
cat = SP.catalog(models)
check("the page gets the second card's note", cat["multi_gpu_note"] == SP.multi_gpu_note(192, SP.engine_card(cat["gpus"])) != "")
ids = {m["id"]: m for m in cat["models"]}
check("the catalog is JSON", bool(json.dumps(cat)))
check("custom models are listed", "custom/mine.gguf" in ids)
check("a custom one-file model needs the ds4 Q2 file", "ds4 Q2" in ids["custom/mine.gguf"]["blocked"], ids["custom/mine.gguf"])
check("a custom split model does not", ids["custom/split-00001-of-00003.gguf"]["blocked"] == "")
check("the second card is found", cat["helper_gpu"] and cat["helper_gpu"]["index"] == 1, cat["helper_gpu"])
# a card older than RTX 20 is never the second card (no code for it in the CUDA 13 builds); unknown cc still counts
pascal = [{"index": 0, "name": "RTX 3090", "mib": 24576, "cc": 8.6}, {"index": 1, "name": "Tesla P40", "mib": 24576, "cc": 6.1},
          {"index": 2, "name": "RTX 2080 Ti", "mib": 11264, "cc": 7.5}]
check("a Pascal card is passed over", (SP.helper_gpu(pascal, 0) or {}).get("index") == 2, SP.helper_gpu(pascal, 0))
check("only a Pascal card: none", SP.helper_gpu(pascal[:2], 0) is None)
twins = [{"index": 0, "name": "RTX 3090", "mib": 24576, "lanes": 16}, {"index": 1, "name": "RTX 3060", "mib": 12288, "lanes": 1},
         {"index": 2, "name": "RTX 3060", "mib": 12288, "lanes": 4}]
check("two equal cards: the wider link", (SP.helper_gpu(twins, 0) or {}).get("index") == 2, SP.helper_gpu(twins, 0))
check("no cc read: the card counts", (SP.helper_gpu([pascal[0], {"index": 1, "name": "x", "mib": 12288}], 0) or {}).get("index") == 1)
check("UD-IQ2_XXS is shown as recommended here", any(m["recommended"] and "UD-IQ2_XXS" in m["name"] for m in cat["models"]))

# apply: refused changes write nothing
for bad, why in (({"model": "nope.gguf"}, "unknown model"), ({"model": "custom/mine.gguf"}, "blocked"), ({"mode": "turbo"}, "bad mode")):
    try:
        SP.apply(bad)
        check(f"refused: {why}", False)
    except ValueError:
        check(f"refused: {why}", not os.path.exists(P.CHOICE) and not os.path.exists(SP.SETTINGS))

# apply, then a failed start goes back; a good start keeps it
Path(P.CHOICE).write_text("old.gguf\n", encoding="utf-8")
SP.apply({"model": "custom/split-00001-of-00003.gguf", "mode": "exact", "multi_gpu": True})
s = SP.load_settings()
check("apply writes the choice", Path(P.CHOICE).read_text().strip() == "custom/split-00001-of-00003.gguf" and s["mode"] == "exact" and s["multi_gpu"])
check("rollback restores the model", SP.rollback() and Path(P.CHOICE).read_text().strip() == "old.gguf")
check("rollback happens once", not SP.rollback())
SP.apply({"model": "custom/split-00001-of-00003.gguf"})
SP.started()
check("a start that worked keeps the choice", not SP.rollback() and "split" in Path(P.CHOICE).read_text())
# a full drive: Apply fails with the old choice whole, not with an empty model-choice.txt (then the next start said the
# main model was missing, or loaded another one)
import builtins
_open = builtins.open


class _Full:
    def __init__(self, f):
        self.f = f

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.f.close()

    def write(self, text):
        raise OSError(28, "No space left on device")


def _full_open(p, mode="r", *a, **k):
    f = _open(p, mode, *a, **k)
    return _Full(f) if "w" in mode and "model-choice" in str(p) else f


P.write_choice("old.gguf")
builtins.open = _full_open
try:
    SP.apply({"model": "custom/split-00001-of-00003.gguf"})
    failed = False
except OSError:
    failed = True
finally:
    builtins.open = _open
check("a full drive leaves the choice as it was", failed and Path(P.CHOICE).read_text() == "old.gguf\n" and not os.path.exists(P.CHOICE + ".tmp"))
SP.rollback()
check("... also after the rollback", Path(P.CHOICE).read_text() == "old.gguf\n")
P.write_choice("custom/split-00001-of-00003.gguf")
check("the mode survives", SP.load_settings().get("mode") == "exact")
_keep = SP.load_settings()
SP.apply({"mode": "auto"})
check("Standard takes the saved choice away", not {"mode", "mode_chosen"} & set(SP.load_settings()) and SP.catalog(models)["mode"] is None)
SP.save_settings({"mode": "balanced", "mode_chosen": True, "multi_gpu": False})     # as 0.95.1 saved Quality
_cat = SP.catalog(models)
_r14 = [r for r in _cat["models"] if r.get("checkpoint") == "1214" and r["skips"]]
check("after an update a saved Quality still shows on 1214, and Standard is the way back", _cat["mode"] == "balanced"
      and all({"auto", "balanced"} <= set(r["modes"]) and r["default_mode"] == "auto" for r in _r14), _r14[:1])
SP.apply({"mode": "auto"})
check("... and after Standard it is gone", all("balanced" not in r["modes"] for r in SP.catalog(models)["models"] if r.get("checkpoint") == "1214"))
# "Many questions about the same text": saved like the others, Automatic never; a choice saved before it was there still loads
SP.save_settings({"mode": "exact", "mode_chosen": True, "multi_gpu": False})
check("an older saved choice loads: automatic", SP.catalog(models)["repeat_text"]["choice"] == "auto" and SP.catalog(models)["mode"] == "exact")
for _v in ("on", "off"):
    SP.apply({"repeat_text": _v})
    check(f"{_v} is kept, beside the rest", SP.load_settings() == {"mode": "exact", "mode_chosen": True, "multi_gpu": False, "repeat_text": _v}
          and SP.catalog(models)["repeat_text"]["choice"] == _v)
SP.apply({"mode": "exact", "multi_gpu": False})                      # a page from before the update sends no repeat_text
check("a page without it leaves it", SP.load_settings().get("repeat_text") == "off")
try:
    SP.apply({"repeat_text": "maybe"})
    check("refused: a repeat_text that is none of the three", False)
except ValueError:
    check("refused: a repeat_text that is none of the three", SP.load_settings().get("repeat_text") == "off")
SP.apply({"repeat_text": "auto"})
check("Automatic takes the saved choice away", "repeat_text" not in SP.load_settings())
check("it needs a restart", SP.needs_restart({"repeat_text": "on"}))
_rows, DL.MEASURED = DL.MEASURED, tuple((k, "1", ("96", "128", "192"), 0, False) for k in DL.REPEAT_TEXT)
_st = lambda ram: tuple(SP.repeat_text_state({}, ram)[k] for k in ("auto_on", "costs", "measured"))      # noqa: E731
check("what the page says about this PC", [_st(r) for r in (32, 64, 96, 128, 192, None)]
      == [(False, False, False), (False, True, True), (True, False, True), (True, False, True), (True, False, True), (False, False, True)],
      [_st(r) for r in (32, 64, 96, 128, 192, None)])
DL.MEASURED = _rows
for _k in ("DS41_REPEAT_TEXT", "STRATA_SHARED_PREFIX_FINE"):
    os.environ[_k] = "0"
    check(f"{_k} is named as what wins", SP.repeat_text_state({"repeat_text": "on"}, 192)["override"] == _k)
    del os.environ[_k]
SP.save_settings(_keep)
_js = Path(SP.ROOT, "serve", "web", "app.js").read_text(encoding="utf-8")
_html = Path(SP.ROOT, "serve", "web", "index.html").read_text(encoding="utf-8")
check("the page has a button and a line for every choice", all(f'data-v="{k}"' in _html and f"{k}: \"" in _js for k in SP.MODES) and 'data-v="auto"' in _html)
_seg = _html.split('id="setup-repeat"')[1].split("</div>")[0]
check("the page has the three choices and sends the one that is set", all(f'data-v="{k}"' in _seg for k in SP.REPEAT_TEXT) and "repeat_text: setupRepeat" in _js
      and "Normal chats don't get faster." in _js)
SP.save_settings({**SP.load_settings(), "pending": "old.gguf"})      # hand-edited: not an object
check("a malformed pending is dropped, not a traceback", not SP.rollback() and "pending" not in SP.load_settings())

# the first start's picker, as a user answers it
p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input="", capture_output=True, text=True,
                   env={**os.environ, "DS41_MODELS": os.path.join(tmp, "m2"), "DS41_RAM_GB": "115", "DS41_CHECKPOINT": "1214"})
check("--first on 1214: UD-Q2_K_XL is not called the quality pick", "UD-Q2_K_XL (not tried on 1214)" in p.stdout
      and "(quality)" not in p.stdout, p.stdout[-600:])
env = {**os.environ, "DS41_MODELS": os.path.join(tmp, "m2"), "DS41_RAM_GB": "115", "DS41_CHECKPOINT": "1017"}
p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input="1\n", capture_output=True, text=True, env=env)
check("--first: the default exits 10", p.returncode == 10 and "recommended" in p.stdout, (p.returncode, p.stdout[-300:], p.stderr[-300:]))
p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input="7\n", capture_output=True, text=True, env=env)
check("--first: the quality picks are offered", "UD-Q2_K_XL" in p.stdout and "UD-IQ3_XXS (most exact)" in p.stdout, p.stdout[-300:])
check("--first: none explains and exits 11", p.returncode == 11 and "custom" in p.stdout, (p.returncode, p.stdout[-300:], p.stderr[-300:]))
with tempfile.TemporaryDirectory() as _d:   # a model folder that cannot be made (its drive is not connected)
    Path(_d, "file").write_text("x")
    p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input="1\n", capture_output=True, text=True,
                       env={**env, "DS41_MODELS": str(Path(_d, "file", "models"))})
check("--first: a model folder that cannot be made is said, no traceback", p.returncode == 1 and "cannot be used" in p.stderr
      and "Traceback" not in p.stderr, (p.returncode, p.stderr[-300:]))
p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input="x\n9\n1\n", capture_output=True, text=True, env=env)
check("--first: bad answers ask again", p.returncode == 10 and p.stdout.count("Please type one of the numbers") == 2,
      (p.returncode, p.stdout[-300:]))
# the recommended row is Enter's - checked on the menu, without downloading it
for ck, none in (("1017", "7"), ("1214", "6"), ("1214", "5")):
    for ram in ("115", "96", "64", "192") if none != "5" else ("56",):      # (under 60 GB UD-IQ3_XXS is not offered)
        want = "UD-IQ2_XXS" if ck == "1214" and ram != "56" or int(ram) >= 110 else "UD-IQ1_M"
        p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input=none + "\n", capture_output=True,
                           text=True, env={**env, "DS41_RAM_GB": ram, "DS41_CHECKPOINT": ck})
        rec = [l for l in p.stdout.splitlines() if "<- recommended" in l]
        check(f"--first {ck} at {ram} GB: {want} is the recommended row and Enter's",
              p.returncode == 11 and len(rec) == 1 and want in rec[0] and f"Enter = {rec[0].split('.')[0].strip()}" in p.stdout,
              p.stdout[-400:])
# 12-21: a fresh 1214 install (no DS41_CHECKPOINT, no model: the default) has no ds4 Q2 GGUF - the menu offers neither it
# and shows 1214's own numbers; UD-IQ3_XXS reads its own Engram tables, with what it costs
env14 = {k: v for k, v in env.items() if k != "DS41_CHECKPOINT"}
p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input="6\n", capture_output=True, text=True,
                   env={**env14, "DS41_RAM_GB": "192"})
check("--first 1214: no ds4 Q2 row, 5 picks + none, UD-IQ3_XXS with its cost and not recommended",
      p.returncode == 11 and "ds4 Q2" not in p.stdout.split("None:")[0] and "   6. None" in p.stdout
      and "UD-IQ3_XXS (most exact, slower)  395 GB" in p.stdout and "long prompts take longer" in p.stdout
      and not any("recommended for" in l for l in p.stdout.splitlines() if "UD-IQ3_XXS" in l)
      and "Flash 1214" in p.stdout and "Flash-1017" not in p.stdout and "ds4 Q2" not in p.stdout, (p.returncode, p.stdout[-900:]))
l2 = next((l for l in p.stdout.splitlines() if "UD-IQ2_XXS" in l), "")
check("--first 1214: UD-IQ2_XXS shows 1214's speeds, not 1017's", f"{P.SPEED_1214[0]:g} / {P.SPEED_1214[1]:g} /" in l2 and "93.4%" in l2 and "44 / 44" not in l2, l2)
l1 = next((l for l in p.stdout.splitlines() if "UD-IQ1_S" in l), "")
check("--first 1214: a quant not measured on 1214 shows no number", "50 / 49" not in l1 and "89.1%" not in l1, l1)

# 12-22: a new copy of Delta on an existing model folder (model-choice.txt stayed in the old copy): the installed model
# comes first and Enter takes it - it used to start a 301 GB download of the default checkpoint
with tempfile.TemporaryDirectory() as td:
    qd, choice = Path(td) / "unsloth" / "UD-IQ2_XXS", Path(td) / "choice.txt"
    qd.mkdir(parents=True)
    shard = lambda i, ck="1017", q="UD-IQ2_XXS": f"DeepSeek-V4.1-Flash-{ck}-{q}-{i:05d}-of-00006.gguf"
    f17 = shard(1)
    for i in range(1, 7):
        (qd / shard(i)).write_bytes(b"x")
        if i != 4:   # the 4th was never checked
            (qd / (shard(i) + ".ok")).write_text("x")
    # --first in a process of its own (the active checkpoint is read at import), with a choice file of its own
    code = "import sys; sys.path.insert(0, sys.argv[1]); import pick_model as P; P.CHOICE = sys.argv[2]; sys.exit(P.first())"
    first = lambda inp: subprocess.run([sys.executable, "-c", code, str(HERE), str(choice)], input=inp, capture_output=True,
                                       text=True, env={**env14, "DS41_MODELS": td, "DS41_RAM_GB": "192"})
    p = first("6\n")
    check("--first: a model with an unchecked shard is not offered as installed",
          p.returncode == 11 and "already in your model folder" not in p.stdout, p.stdout[-600:])
    (qd / (shard(4) + ".ok")).write_text("x")
    p = first("\n")
    check("--first: an installed 1017 model is row 1, Enter's, and nothing is downloaded",
          p.returncode == 0 and "1. Unsloth UD-IQ2_XXS [1017]" in p.stdout and "Enter = 1" in p.stdout and "Downloading" not in p.stdout
          and choice.read_text(encoding="utf-8").strip() == "unsloth/UD-IQ2_XXS/" + f17, (p.returncode, p.stdout[-900:], p.stderr[-300:]))
    check("--first: 1214's downloads stay on the menu below it",
          "2. Unsloth UD-IQ1_S" in p.stdout and "4. Unsloth UD-IQ2_XXS" in p.stdout and "7. None" in p.stdout, p.stdout[-900:])
    for q in ("UD-IQ1_M", "UD-IQ2_XXS"):   # several installed: Enter takes this PC's recommended quant, 1214 before 1017
        (Path(td) / "unsloth" / q).mkdir(exist_ok=True)
        for i in range(1, 7):
            for e in ("", ".ok"):
                (Path(td) / "unsloth" / q / (shard(i, "1214", q) + e)).write_text("x")
    p = first("\n")
    check("--first: of several installed models Enter takes the recommended one",
          p.returncode == 0 and "1. Unsloth UD-IQ2_XXS [1214]" in p.stdout and "2. Unsloth UD-IQ2_XXS [1017]" in p.stdout
          and "3. Unsloth UD-IQ1_M [1214]" in p.stdout and "1214" in choice.read_text(encoding="utf-8"), p.stdout[-900:])

p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input="6\n", capture_output=True, text=True, env={**env14, "VRAM_MIB": "12288"})
check("the first start says it on a 12 GB card", "Yours has 12 GB" in p.stdout, (p.returncode, p.stdout[-900:], p.stderr[-300:]))
# 12-30: 2-bit became the pick with 96 / 64 GB.  Who has UD-IQ1_M keeps it: no download, no switch
with tempfile.TemporaryDirectory() as td:
    choice = Path(td) / "choice.txt"
    base = {**env14, "DS41_MODELS": td}
    def run(what, inp, ram, free=10 ** 13):      # every download fails loudly; the drive's free space is made up
        code = ("import sys, collections; sys.path.insert(0, sys.argv[1]); import pick_model as P; P.CHOICE = sys.argv[2]\n"
                "P.download_unsloth = lambda m, q, cid=None: sys.exit('DOWNLOAD ' + q)\n"
                f"P.shutil.disk_usage = lambda p: collections.namedtuple('U', 'free')({free})\n"
                "sys.argv[1:] = sys.argv[3:]\nsys.exit(P.main())")
        return subprocess.run([sys.executable, "-c", code, str(HERE), str(choice), *what], input=inp, capture_output=True, text=True,
                              env={**base, "DS41_RAM_GB": str(ram)})
    def shards(n, ck):
        d = Path(td) / "unsloth" / "UD-IQ1_M"
        d.mkdir(parents=True, exist_ok=True)
        for i in range(1, n + 1):
            f = d / f"DeepSeek-V4.1-Flash-{ck}-UD-IQ1_M-{i:05d}-of-00005.gguf"
            f.write_bytes(b"x")
            Path(f"{f}.ok").write_text("x")
        return f"unsloth/UD-IQ1_M/DeepSeek-V4.1-Flash-{ck}-UD-IQ1_M-00001-of-00005.gguf"
    for ram in (96, 64):
        p = run(["--first"], "\n", ram)
        check(f"{ram} GB, nothing there: Enter gets the 2-bit file", "DOWNLOAD UD-IQ2_XXS" in p.stderr, (p.stdout[-600:], p.stderr[-300:]))
    p = run(["--first"], "\n", 64, 290 * 10 ** 9)
    check("too little room for it: refused before the download, and the file that fits is named", p.returncode == 1 and not choice.exists()
          and "it needs ~321 GB" in p.stderr and "UD-IQ1_M (~250 GB" in p.stderr and "DOWNLOAD" not in p.stderr, p.stderr[-400:])
    check("... or none is", "UD-IQ1_M" not in run(["--first"], "\n", 64, 200 * 10 ** 9).stderr)
    shards(3, "1214")
    p = run(["--first"], "\n", 64)
    check("a UD-IQ1_M download that was cut off goes on with Enter", "DOWNLOAD UD-IQ1_M" in p.stderr, (p.stdout[-900:], p.stderr[-300:]))
    for ck in ("1017", "1214"):
        shutil.rmtree(Path(td) / "unsloth")
        mine = shards(5, ck)
        for ram in (96, 64):
            choice.unlink(missing_ok=True)
            p = run(["--first"], "\n", ram)
            check(f"UD-IQ1_M [{ck}] is there, {ram} GB: a new copy's first start takes it with Enter", p.returncode == 0 and "DOWNLOAD" not in p.stderr
                  and choice.read_text(encoding="utf-8").strip() == mine, (p.returncode, p.stdout[-900:], p.stderr[-300:]))
            p = run([], "\n", ram)
            check(f"UD-IQ1_M [{ck}], {ram} GB: Enter in Choose Model keeps it, 2-bit is marked", p.returncode == 0 and "Nothing changed" in p.stdout
                  and choice.read_text(encoding="utf-8").strip() == mine and any("<- now" in l and "UD-IQ1_M" in l for l in p.stdout.splitlines())
                  and [("UD-IQ2_XXS (2-bit)" in l) for l in p.stdout.splitlines() if "<- recommended" in l] == [True], p.stdout[-1800:])

# ---- 12-21: every checkpoint on the menus; 1017's and 1214's Unsloth files share unsloth/<quant>/ ------------------
import builtins  # noqa: E402
import contextlib  # noqa: E402
import importlib  # noqa: E402
import io  # noqa: E402
m3 = os.path.join(tmp, "m3")


def load_as(**over):
    """pick_model again, as a launcher with these variables would see it (setup_panel's P is the same module)"""
    for k in ("DS41_CHECKPOINT", "DS41_GGUF"):
        os.environ.pop(k, None)
    os.environ.update({"DS41_MODELS": m3, "DS41_RAM_GB": "192", **over})
    importlib.reload(P)
    P.ROOT = tmp
    P.CHOICE = os.path.join(tmp, "model-choice.txt")


def fake(q, cid, n=6, ok=True, name=None):
    d = os.path.join(m3, "unsloth", q)
    os.makedirs(d, exist_ok=True)
    f = name or f"DeepSeek-V4.1-Flash-{cid}-{q}-00001-of-{n:05d}.gguf"
    Path(d, f).write_bytes(b"x")
    if ok:
        Path(d, f + ".ok").write_text("x\n")
    for g in P.ckpt.shards_missing(os.path.join(d, f)) if ok else ():     # a whole download: its other files too
        Path(d, g).write_bytes(b"x")
    return f"unsloth/{q}/{f}"


def menu(answer):
    """pick_model's Choose Model menu with this answer: (exit code, what it printed)"""
    old_in, old_argv = builtins.input, sys.argv
    builtins.input, sys.argv = (lambda *_: answer), ["pick_model.py"]
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            try:
                rc = P.main()
            except SystemExit as e:
                rc = e.code
    finally:
        builtins.input, sys.argv = old_in, old_argv
    return rc, out.getvalue()


f17 = fake("UD-IQ2_XXS", "1017")
f17q2 = os.path.join(m3, "DeepSeek-V4.1-Flash-1017-Q2.gguf")
Path(f17q2).write_bytes(b"")
Path(P.CHOICE).write_text(f17 + "\n")
load_as(DS41_GGUF=os.path.join(m3, f17))      # an existing 1017 install (model-choice.txt: 1017 UD-IQ2_XXS)
check("a 1017 install's checkpoint is 1017", P.CK["id"] == "1017")
check("the menus offer 1214 and 1017", [c["id"] for c in P.menu_cks()] == ["1214", "1017"])
check("1214's quants: UD-IQ3_XXS with its own Engram tables, UD-IQ3_S not (no ds4 Q2 GGUF), its own numbers",
      P.unsloth_q("1214", False)["UD-IQ3_XXS"] == (395, "35.6 / 27.3 / 23.7 / 17.6", "94.8%", "Q6_K") and "UD-IQ3_S" not in P.unsloth_q("1214", False) and P.unsloth_q("1214", False)["UD-IQ2_XXS"][1:3] == (" / ".join(f"{x:g}" for x in P.SPEED_1214), "93.4%")
      and P.unsloth_q("1214", False)["UD-IQ1_S"][1:3] == ("-", "-") and P.unsloth_q("1017")["UD-IQ2_XXS"][1] == "44 / 44 / 42 / 36")
# 12-24: every offered file must be able to start: its Engram tables' type (the published headers', HEADER_BY_CK / the 1017
# rows) is one the engine reads, or the checkpoint has a ds4 Q2 GGUF whose tables stand in
import gguf_head  # noqa: E402
check("the menu's readable table names are the engine's types", set(P.READ_ENGRAM.values()) == set(gguf_head.ENGRAM_TYPES))
for cid in ("1214", "1017"):
    c_ = P.ck_files(cid)
    check(f"every {cid} quant on the menus can start", c_["unsloth_q"] and all(
        row[3] in P.READ_ENGRAM or (cid, q, row[3]) == ("1214", "UD-IQ3_XXS", "Q6_K") or (row[3] == "the default's" and c_["q2"]) for q, row in c_["unsloth_q"].items()), c_["unsloth_q"])
check("1214: only the files with tables the engine reads are offered",
      list(P.ck_files("1214")["unsloth_q"]) == ["UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-Q2_K_XL", "UD-IQ3_XXS", "UD-Q8_K_XL"], P.ck_files("1214")["unsloth_q"])
os.environ["STRATA_ENGRAM_Q6Q8"] = "0"
check("STRATA_ENGRAM_Q6Q8=0 takes UD-IQ3_XXS off again", "UD-IQ3_XXS" not in P.ck_files("1214")["unsloth_q"])
del os.environ["STRATA_ENGRAM_Q6Q8"]
check("1017 keeps all nine; UD-IQ3_S (Q6_K tables) reads the ds4 Q2 GGUF's", len(P.ck_files("1017")["unsloth_q"]) == 9
      and P.ck_files("1017")["unsloth_q"]["UD-IQ3_S"][3] == "the default's")
check("should 1214 get a ds4 Q2 GGUF, they are back with 1214's sizes", P.unsloth_q("1214", True)["UD-Q4_K_XL"][::3] == (507, "the default's")
      and P.unsloth_q("1214", True)["UD-Q3_K_XL"][0] == 491 and P.unsloth_q("1017")["UD-Q3_K_XL"][0] == 485)
os.environ["STRATA_ENGRAM_Q6Q8"] = "1"
u_ = P.ck_files("1214")["unsloth_q"]
check("STRATA_ENGRAM_Q6Q8=1: 1214's four files with Q6_K / Q8_0 tables are offered, three as not measured", len(u_) == 9 and all(
    u_[q][1:] == ("-", "-", e) for q, e in (("UD-IQ3_S", "Q6_K"), ("UD-Q3_K_XL", "Q8_0"), ("UD-Q4_K_XL", "Q8_0"))), u_)
check("... and 1017's rows stay", P.unsloth_q("1017")["UD-IQ3_XXS"][3] == "the default's")
del os.environ["STRATA_ENGRAM_Q6Q8"]
check("1214's Unsloth download is pinned", P.ck_files("1214")["rev"] == "d84dcdef7b153330554f89c54070152486b12b8f")
check("1017's file is not 1214's", P.unsloth_first(m3, "UD-IQ2_XXS") == f17 and P.unsloth_first(m3, "UD-IQ2_XXS", "1214") is None)
rc, out = menu("")
check("Choose Model lists no 1214 file that cannot start, 1017's stay", not any("[1214]" in l and q in l for l in out.splitlines()
      for q in ("UD-IQ3_S", "UD-Q3_K_XL", "UD-Q4_K_XL")) and "download Unsloth UD-IQ3_XXS (most exact, slower) [1214]" in out and "download Unsloth UD-Q8_K_XL [1214]" in out
      and all(f"download Unsloth {q} [1017]" in out for q in ("UD-IQ3_S", "UD-Q3_K_XL", "UD-Q4_K_XL", "UD-Q8_K_XL")), out[-2500:])
check("Choose Model on a 1017 install offers 1214's downloads", rc == 0 and "download Unsloth UD-IQ2_XXS (2-bit) [1214]" in out
      and "1214 (new default)" in out and "download Unsloth UD-IQ2_XXS (110 GB and up) [1017]" not in out, out[-1500:])
l14 = next((l for l in out.splitlines() if "UD-IQ2_XXS (2-bit) [1214]" in l), "")
check("its 1214 row is the recommended one, with 1214's numbers", "<- recommended" in l14 and f"{P.SPEED_1214[0]:g} / {P.SPEED_1214[1]:g} /" in l14, l14)
check("the 1017 file is 'now'", any("<- now" in l and "[1017]" in l and "UD-IQ2_XXS" in l for l in out.splitlines()), out[-1500:])
cat = SP.catalog(m3)
by = {r["id"]: r for r in cat["models"]}
check("the Setup card lists 1214's file (not installed) beside 1017's", "1214/UD-IQ2_XXS" in by and not by["1214/UD-IQ2_XXS"]["installed"]
      and by[f17]["installed"] and by[f17]["current"] and by["1214/UD-IQ2_XXS"]["checkpoint"] == "1214", list(by))
check("the card's 1214 row: 1214's speeds, no agreement (another measure than 1017's)",
      by["1214/UD-IQ2_XXS"]["speed"] == f"{P.SPEED_1214[0]:g} tok/s" and by["1214/UD-IQ2_XXS"]["agreement"] == ""
      and by[f17]["agreement"] == "91.1%"
      and by["1214/UD-IQ2_XXS"]["modes"]["auto"] == f"{P.SPEED_1214[0]:.0f} tok/s" and by["1214/UD-IQ2_XXS"]["default_mode"] == "auto" and by["1214/UD-IQ2_XXS"]["recommended"], by["1214/UD-IQ2_XXS"])
check("the card keeps 1017's ds4 Q2 row", by.get("DeepSeek-V4.1-Flash-1017-Q2.gguf", {}).get("installed"), list(by))

f14 = fake("UD-IQ2_XXS", "1214")                  # 1214's UD-IQ2_XXS downloaded into the same folder
check("both in one folder: each checkpoint finds its own",
      P.unsloth_first(m3, "UD-IQ2_XXS", "1017") == f17 and P.unsloth_first(m3, "UD-IQ2_XXS", "1214") == f14)
rc, out = menu("")
n14 = next((l.split(".")[0].strip() for l in out.splitlines() if "Unsloth UD-IQ2_XXS (2-bit) [1214]" in l
            and "download" not in l), None)
check("both listed as installed, no 1214 download of that quant", n14 and "download Unsloth UD-IQ2_XXS (2-bit) [1214]" not in out, out[-1500:])
rc, out = menu(n14 or "x")
import ckpt  # noqa: E402
check("picking the 1214 file writes it and switches the launcher to 1214",
      rc == 0 and Path(P.CHOICE).read_text().strip() == f14 and "switches to 1214" in out
      and ckpt.active_id(env={"DS41_MODELS": m3}, root=tmp) == "1214", (rc, out[-400:]))
by = {r["id"]: r for r in SP.catalog(m3)["models"]}
check("the card: both installed, the 1214 one current", by[f14]["installed"] and by[f14]["current"] and by[f17]["installed"]
      and not by[f17]["current"], [(k, v["installed"], v["current"]) for k, v in by.items()])
load_as(DS41_GGUF=os.path.join(m3, f14))
check("a 1214 user's menu keeps 1017's files (to go back)", any("[1017]" in l and "UD-IQ2_XXS" in l and "download" not in l
                                                                 for l in menu("")[1].splitlines()))
fake("UD-IQ1_M", "1017")
os.remove(f17q2)
check("no UD-IQ3_XXS [1017] download without 1017's ds4 Q2 GGUF (it reads its Engram tables)",
      "download Unsloth UD-IQ3_XXS (most exact) [1017]" not in menu("")[1])
Path(f17q2).write_bytes(b"")
check("... and offered with it", "download Unsloth UD-IQ3_XXS (most exact) [1017]" in menu("")[1])
check("a generic name (the 0910 base's row matches it) is no checkpoint's own: it counts for the one asked for",
      P.unsloth_first(m3, "UD-Q4_K_XL") is None and fake("UD-Q4_K_XL", "", name="DeepSeek-V4.1-Flash-UD-Q4_K_XL-00001-of-00006.gguf")
      and P.unsloth_first(m3, "UD-Q4_K_XL", "1214") and P.unsloth_first(m3, "UD-Q4_K_XL", "1017"))
check("1017's UD-IQ1_M does not count as 1214's (1214's download stays offered)",
      P.unsloth_first(m3, "UD-IQ1_M") is None and "download Unsloth UD-IQ1_M (1-bit, faster) [1214]" in menu("")[1])
check("a file no checkpoint's name claims counts for the one asked for",
      P.unsloth_first(m3, "UD-Q2_K_XL") is None and fake("UD-Q2_K_XL", "", name="mine-UD-Q2_K_XL-00001-of-00006.gguf").startswith("unsloth/")
      and P.unsloth_first(m3, "UD-Q2_K_XL", "1214") and P.unsloth_first(m3, "UD-Q2_K_XL", "1017"))

# 12-24: a re-uploaded file with other tables than the menu's: refused from the published header, before the download
import types  # noqa: E402
hub = types.ModuleType("huggingface_hub")
hub.HfApi = lambda: types.SimpleNamespace(list_repo_files=lambda repo, revision=None: [
    f"UD-Q8_K_XL/x-{i:05d}-of-00002.gguf" for i in (1, 2)] + ["UD-Q8_K_XL/readme.txt", "UD-IQ1_S/x-00001-of-00002.gguf",
                                                  "UD-IQ3_XXS/x-00001-of-00001.gguf"])
hub.hf_hub_url = lambda repo, f, revision=None: f"{repo}@{revision}/{f}"
real_hub, real_remote, real_run = sys.modules.get("huggingface_hub"), gguf_head.remote_engram_type, P._download
asked, started = [], []


def header_says(t, cid, q2=False, q="UD-Q8_K_XL"):
    """what download_unsloth does when the header shows type t: (its exit, was a download started, printed)"""
    def remote(urls):
        asked[:] = urls
        if isinstance(t, Exception):
            raise t
        return t
    gguf_head.remote_engram_type = remote
    started.clear()
    P._download = lambda hf, args, name: started.append(args) or 1
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            P.download_unsloth(m3 if q2 else os.path.join(tmp, "m2"), q, cid)
        except SystemExit as e:
            return str(e), bool(started), out.getvalue()


try:
    sys.modules["huggingface_hub"] = hub
    got = header_says(8, "1214")
    check("Q8_0 tables: refused before anything is downloaded, with the reason", not got[1] and "Q8_0" in got[0]
          and "cannot start" in got[0] and "ds4 Q2" not in got[0], got)
    check("the pinned revision's shards of that quant are asked", len(asked) == 2 and all(
        "@d84dcdef7b153330554f89c54070152486b12b8f/UD-Q8_K_XL/x-0000" in u for u in asked), asked)
    check("one byte a value under type 43 is refused too", not header_says(gguf_head.F8_E4M3, "1214")[1])
    check("1017 without its ds4 Q2 GGUF: refused, and named", not header_says(14, "1017")[1] and "ds4 Q2" in header_says(14, "1017")[0])
    check("1017's UD-IQ3_XXS without it, picked at the first start (which gets the ds4 Q2 GGUF next): the download starts",
          header_says(14, "1017", q="UD-IQ3_XXS")[1])
    check("1017 with it: the download starts (its tables stand in)", header_says(14, "1017", q2=True)[1])
    for t in (13, 20, 43, None):
        check(f"table type {t}: the download starts", header_says(t, "1214")[1])
    check("1214's UD-IQ3_XXS: Q6_K tables download without a switch, a re-made file with Q8_0 ones does not",
          header_says(14, "1214", q="UD-IQ3_XXS")[1] and not header_says(8, "1214", q="UD-IQ3_XXS")[1] and not header_says(14, "1214")[1])
    os.environ["STRATA_ENGRAM_Q6Q8"] = "1"
    check("STRATA_ENGRAM_Q6Q8=1: Q8_0 and Q6_K tables download, one byte a value still not", header_says(8, "1214")[1]
          and header_says(14, "1214")[1] and not header_says(gguf_head.F8_E4M3, "1214")[1])
    del os.environ["STRATA_ENGRAM_Q6Q8"]
    got = header_says(OSError("no network"), "1214")
    check("a header that cannot be read stops nothing and is said", got[1] and "could not be checked" in got[2], got)
finally:
    gguf_head.remote_engram_type, P._download = real_remote, real_run
    sys.modules.pop("huggingface_hub")
    if real_hub:
        sys.modules["huggingface_hub"] = real_hub

# ... and the launcher refuses such a file (downloaded with an older version) by name, before the engine starts
from test_gguf_head import write_gguf  # noqa: E402
with tempfile.TemporaryDirectory() as td:
    bad = os.path.join(td, "DeepSeek-V4.1-Flash-1214-UD-IQ3_S-00001-of-00001.gguf")
    write_gguf(bad, [(gguf_head.ENGRAM_NAME, [256, 4], 14, b"\0" * 840)])
    p = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import ds41_local as L; L.expand({'args': []})",
                        str(HERE)], capture_output=True, text=True, env={**env14, "DS41_MODELS": td, "DS41_GGUF": bad})
    check("the launcher: a 1214 file with Q6_K tables is refused, pointing at Choose Model", p.returncode == 1 and "Q6_K" in p.stderr
          and "Choose Model.bat" in p.stderr and "Install the default" not in p.stderr, (p.returncode, p.stderr[-400:]))
    for typ, size in ((14, 840), (8, 1088)):
        write_gguf(bad, [(gguf_head.ENGRAM_NAME, [256, 4], typ, b"\0" * size)])
        p = subprocess.run([sys.executable, "-c", "import os, sys; sys.path.insert(0, sys.argv[1]); import ds41_local as L; L.expand({'args': []}); "
                            "print('ENGRAM', os.environ['DS41_ENGRAM'], L.ENGINE_ENV.get('STRATA_ENGRAM_HOT'))", str(HERE)], capture_output=True,
                           text=True, env={**env14, "DS41_MODELS": td, "DS41_GGUF": bad, "DS41_BUILD": td, "STRATA_ENGRAM_Q6Q8": "1"})
        check(f"... with STRATA_ENGRAM_Q6Q8=1 its own type {typ} tables are used, without a hot set",
              f"ENGRAM {bad} 0" in p.stdout, (p.returncode, p.stdout[-300:], p.stderr[-400:]))

    good = os.path.join(td, "DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-00001-of-00001.gguf")
    write_gguf(good, [(gguf_head.ENGRAM_NAME, [256, 4], 14, b"\0" * 840)])
    run = lambda **e: subprocess.run([sys.executable, "-c", "import os, sys; sys.path.insert(0, sys.argv[1]); import ds41_local as L; L.expand({'args': []}); "
                                      "print('ENGRAM', os.environ['DS41_ENGRAM'], L.ENGINE_ENV.get('STRATA_ENGRAM_HOT'), L.ENGINE_ENV.get('STRATA_ENGRAM_Q6Q8'))", str(HERE)],
                                     capture_output=True, text=True, env={**env14, "DS41_MODELS": td, "DS41_GGUF": good, "DS41_BUILD": td, **e})
    p = run()
    check("... 1214's UD-IQ3_XXS starts without the switch: the engine gets it", f"ENGRAM {good} 0 1" in p.stdout, (p.returncode, p.stdout[-300:], p.stderr[-400:]))
    p = run(DS41_ENGRAM=good)
    check("... also with DS41_ENGRAM set by hand", f"ENGRAM {good} None 1" in p.stdout, (p.returncode, p.stdout[-300:], p.stderr[-400:]))
    p = run(STRATA_ENGRAM_Q6Q8="0")
    check("... and STRATA_ENGRAM_Q6Q8=0 refuses it", p.returncode == 1 and "Q6_K" in p.stderr, (p.returncode, p.stderr[-300:]))

# 1214's UD-IQ3_XXS: the seven files, their size, and where they are offered
fo = P.ck_files("1214")["files_of"]["UD-IQ3_XXS"]
check("the list: seven files with size and SHA-256, 395 GB as the menus say", len(fo) == 7 and round(sum(s for s, _ in fo.values()) / 1e9) == P.unsloth_q("1214", False)["UD-IQ3_XXS"][0]
      and all(__import__("re").fullmatch("[0-9a-f]{64}", h) and n == f"{P.file_start('1214', 'UD-IQ3_XXS')}{i:05d}-of-00007.gguf" for i, (n, (_, h)) in enumerate(fo.items(), 1)), fo)
_ram = P.ram_gb
try:
    seen = {}
    for r_ in (192, 60, 59, 32):
        P.ram_gb = lambda r_=r_: r_
        seen[r_] = ("UD-IQ3_XXS (most exact, slower) [1214]" in menu("")[1], "best accuracy" in menu("")[1], any(x["id"].endswith("1214/UD-IQ3_XXS") or x["id"] == "UD-IQ3_XXS" for x in SP.catalog(m3)["models"]
                    if x["checkpoint"] == "1214"))
finally:
    P.ram_gb = _ram
check("UD-IQ3_XXS is offered from 60 GB of RAM on, in Choose Model and on the Setup card", seen == {192: (True,) * 3, 60: (True,) * 3, 59: (False,) * 3, 32: (False,) * 3}, seen)
check("395 GB must fit", "Not enough space" in (P.space_missing(tmp, "UD-IQ3_XXS", 10 ** 6, 5, "1214") or ""))

# 12-22: an interrupted download: finished shards of this checkpoint and quant count, .incomplete files never
Q = "UD-IQ1_S"
fake(Q, "1017", ok=False)
fake(Q, "1214", ok=False)
cut = os.path.join(m3, "unsloth", ".cache", "huggingface", "download", Q)
os.makedirs(cut)
Path(cut, "abc.incomplete").write_bytes(b"x")
SIZE = {"1017": 100, "1214": 200, ".incomplete": 90}       # GB, as the fake files' sizes
real_size, real_free, real_dl = os.path.getsize, P.shutil.disk_usage, P.download_unsloth
import hf_get  # noqa: E402
real_tree = hf_get._tree_bytes
free_gb, tried = [0], []
try:
    os.path.getsize = lambda p: next((g * 10**9 for k, g in SIZE.items() if k in os.path.basename(str(p))), 0)
    P.shutil.disk_usage = lambda *_: types.SimpleNamespace(free=free_gb[0] * 10**9)
    hf_get._tree_bytes = lambda d, *_a, **_k: 90 * 10**9 if os.path.isdir(d) else 0
    P.download_unsloth = lambda *a: tried.append(a) or sys.exit("downloading")
    check("finished shards of each checkpoint count for it only",
          P.finished_bytes(m3, Q, "1214") == 200 * 10**9 and P.finished_bytes(m3, Q, "1017") == 100 * 10**9
          and P.finished_bytes(m3, "UD-IQ3_S", "1214") == 0)
    free_gb[0] = 53                                          # 233 + 20 - 200 = 53
    check("just enough with the finished shards", P.space_missing(m3, Q, 233, 20, "1214") is None)
    free_gb[0] = 52
    msg = P.space_missing(m3, Q, 233, 20, "1214") or ""
    check("1 GB less is refused; the message names what is there and the cut-off files",
          "~53 GB free in" in msg and "(besides the 200 GB already downloaded)" in msg and "90.0 GB of cut-off" in msg and ".cache" in msg, msg)
    free_gb[0] = 100
    check("1017's shards give 1214's credit nothing, and the other way round", P.space_missing(m3, Q, 233, 20, "1017"))
    for ck, want in (("1214", "downloading"), ("1017", "Not enough space")):
        try:
            P.get(Q, ck)
            got = "no exit"
        except SystemExit as e:
            got = str(e)
        check(f"--get {Q} {ck} with 100 GB free: {want}", want in got, got)
    out = menu("")[1]
    row14, row17 = (next((l for l in out.splitlines() if f"download Unsloth {Q}" in l and f"[{c}]" in l), "") for c in ("1214", "1017"))
    check("the menu's rows give the same credit", row14 and "too big" not in row14 and "too big" in row17, (row14, row17))
    n = row14.split(".")[0].strip()
    check("picking the 1214 row downloads it", menu(n)[0] == "downloading" and tried[-1][1:] == (Q, "1214"), tried)
finally:
    os.path.getsize, P.shutil.disk_usage, P.download_unsloth = real_size, real_free, real_dl
    hf_get._tree_bytes = real_tree
load_as()

# web search: the page's choice, checked; keys are kept per service and never sent back to the page
SP.CONFIG_TEMPLATE = os.path.join(tmp, "no-template.json")
check("web search starts off", SP.catalog(models)["web_search"]["search"] == "off")
for bad, word in (({"search": "google"}, "one of"), ({"search": "brave"}, "API key"), ({"search": "searxng"}, "address"),
                  ({"search": "searxng", "url": "ftp://x"}, "address"), ({"search": "tavily", "key": "a b"}, "look right"),
                  ("keenable", "one of")):
    try:
        SP.apply({"web_search": bad})
        check(f"web search {bad} is refused", False, "accepted")
    except ValueError as e:
        check(f"web search {bad} is refused ({word})", word in str(e), e)
check("a refused choice saved nothing", "web_search" not in SP.load_settings())
check("web search needs a restart", SP.needs_restart({"web_search": {"search": "off"}}))
SP.apply({"web_search": {"search": "keenable", "fetch": True}})
w = SP.catalog(models)["web_search"]
check("keenable without a key", w["search"] == "keenable" and w["fetch"] and not w["has_key"]["keenable"], w)
SP.apply({"web_search": {"search": "brave", "key": "BSA-secret"}})
w = SP.catalog(models)["web_search"]
check("brave with its key; fetch off unless asked", w["search"] == "brave" and w["has_key"]["brave"] and not w["fetch"], w)
check("the page never gets the key back", "BSA-secret" not in json.dumps(SP.catalog(models)))
SP.apply({"web_search": {"search": "brave"}})
check("a blank key keeps the saved one", SP.load_settings()["web_search"]["keys"]["brave"] == "BSA-secret")
SP.apply({"web_search": {"search": "off"}})
w = SP.load_settings()["web_search"]
check("off keeps the saved keys for next time", w["search"] == "off" and w["keys"] == {"brave": "BSA-secret"}, w)
try:
    SP.apply({"web_search": {"search": "brave", "clear_key": True}})
    check("forgetting brave's only key is refused", False, "accepted")
except ValueError:
    check("forgetting brave's only key is refused", SP.load_settings()["web_search"]["keys"]["brave"] == "BSA-secret")
SP.apply({"web_search": {"search": "brave", "key": "BSA-new", "clear_key": True}})
check("forget + a new key in one Save keeps the new key", SP.load_settings()["web_search"]["keys"]["brave"] == "BSA-new")
SP.apply({"web_search": {"search": "searxng", "url": "http://127.0.0.1:8888"}})
check("searxng with its address", SP.catalog(models)["web_search"]["searxng_url"] == "http://127.0.0.1:8888")
Path(SP.CONFIG_TEMPLATE).write_text(json.dumps({"web_tools": {"search": "searxng"}}))
check("a config with its own web_tools block shows it, and what it runs",
      SP.web_state()["own_config"] and SP.web_state()["own_search"] == "searxng", SP.web_state())
SP.apply({"web_search": {"search": "off"}})

# the version line and "Check for updates": GitHub is asked only by check(), and every answer is a plain sentence
import io  # noqa: E402
import urllib.error  # noqa: E402
U = SP.update_check
check("VERSION holds a version", U.key(U.version()) is not None and U.version() == (HERE.parents[2] / "VERSION").read_text().strip())
order = ["0.95", "0.95.1", "v0.96-rc1", "0.96-rc2", "0.96", "0.96.1", "0.97", "0.100", "1.0"]
check("versions compare as numbers, a pre-release before its release", [U.key(v) for v in order] == sorted(U.key(v) for v in order)
      and len({U.key(v) for v in order}) == len(order) and U.key("0.96") == U.key("0.96.0") == U.key("v0.96"))
check("what is no version", all(U.key(v) is None for v in ("", "latest", "0.96 <b>", "../0.96", "0.96/../x", "1" * 5000)))
check("the project comes from the release address", U.project("https://github.com/a/b/releases/latest/download/") == "a/b"
      and U.project("https://example.org/a/b/releases/") is None and U.project(None) is None and U.project("C:/x/") is None)
os.environ["DS41_RELEASE_URL"] = "https://github.com/some/fork/releases/latest/download/"
U.VERSION_FILE = os.path.join(tmp, "VERSION")
asked = []


def github(answer):
    def opener(req, timeout=None):
        asked.append((req.full_url, dict(req.header_items()), req.data))
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)
    return U.check(opener)


def release(tag):
    return json.dumps({"tag_name": tag, "html_url": "https://evil.example/"}).encode()


Path(U.VERSION_FILE).write_text("0.96\n")
for name, answer, status, word in (
        ("newer", release("0.97"), "newer", "0.97 is out; you have 0.96"), ("equal", release("0.96"), "current", "latest release"),
        ("older", release("0.95.1"), "ahead", "newer than the latest"),
        ("offline", urllib.error.URLError("no network"), "failed", "could not be reached"),
        ("a time-out", TimeoutError(), "failed", "could not be reached"),
        ("too many questions", urllib.error.HTTPError("u", 403, "x", {}, None), "failed", "in an hour"),
        ("no release", urllib.error.HTTPError("u", 404, "x", {}, None), "failed", "no release"),
        ("a proxy's page", b"<html>sign in</html>", "failed", "could not be read"), ("a list", b"[]", "failed", "could not be read"),
        ("not UTF-8", b"\xff\xfe", "failed", "could not be read"), ("no tag", b"{}", "failed", "could not be read"),
        ("a null tag", b'{"tag_name": null}', "failed", "could not be read"),
        ("a tag that is no version", release("<img src=x>"), "failed", "could not be read")):
    r = github(answer)
    check(f"update check: {name}", r["status"] == status and word in r["message"] and "evil" not in json.dumps(r)
          and r["url"].startswith("https://github.com/some/fork/releases"), r)
check("the request says nothing about this PC", all(u == "https://api.github.com/repos/some/fork/releases/latest" and d is None
      and set(h) == {"Accept", "User-agent"} and h["User-agent"] == "delta-inference-engine" for u, h, d in asked), asked[0])
os.remove(U.VERSION_FILE)
r = github(release("0.97"))
check("a copy without a VERSION file", U.version() == "" and r["status"] == "newer" and "does not say" in r["message"], r)
asked.clear()
os.environ["DS41_RELEASE_URL"] = "https://example.org/files/"
check("a release address that is not GitHub's: nothing is asked", github(release("9"))["status"] == "failed" and not asked)
was, U.check = U.check, lambda *a, **k: asked.append(a)
got = SP.catalog(models)["version"]
U.check = was
check("drawing the Setup tab asks nobody", got == "" and not asked)
del os.environ["DS41_RELEASE_URL"]
check("the click needs no restart", not SP.needs_restart({"check_update": True}))

# Windows' tools answer in Windows' language and the console's code page: Polish and German have bytes (0x88, 0x81) the
# Python default (cp1250; here cp1252's 0x81) cannot read, and then there was no text at all: with the firewall rule in
# place the whole Setup tab failed
if os.name == "nt":
    import drive_check
    import subprocess as _sp
    _run = _sp.run

    def _answer(text):
        return lambda cmd, **k: _run([sys.executable, "-c", f"import sys; sys.stdout.buffer.write({text!r})"], **k)
    try:
        _sp.run = _answer(b"Regel \x81\x88:  " + SP.rule_name(8080).encode() + b"\r\n")
        check("the firewall rule is found in an answer in another language", SP.firewall_rule(8080) is True)
        _sp.run = _answer(b"DRIVE|D|NVMe|SSD|Gr\x81n\r\nPAGEFILE|True\r\n")
        t, auto = drive_check.disk_types()
        check("the drives are read with a name in another language", t.get("D", ("",))[0] == "NVMe" and auto is True)
    finally:
        _sp.run = _run

print("all passed" if not FAILS else f"FAILED {len(FAILS)}")
sys.exit(1 if FAILS else 0)
