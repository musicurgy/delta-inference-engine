#!/usr/bin/env python3
"""Tests for setup_panel.py and pick_model.py --first (CPU, no model).  Run: python tools/v41/serve/test_setup_panel.py"""
import json
import os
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

# the recommendation: UD-IQ2_XXS from 110 GB up and when the RAM is not known, UD-IQ1_M below (at bias 0.10)
for ram in (192, 128, 115, 110, None):
    check(f"{ram} GB -> UD-IQ2_XXS", SP.recommended(ram) == "UD-IQ2_XXS")
for ram in (109, 96, 64):
    check(f"{ram} GB -> UD-IQ1_M", SP.recommended(ram) == "UD-IQ1_M")
check("the menu tags say which RAM each pick is for", P.TAG.get("UD-IQ2_XXS") == " (110 GB and up)" and P.TAG.get("UD-IQ1_M") == " (under 110 GB)")
check("the 1-bit files are still offered", "UD-IQ1_S" in P.UNSLOTH_Q and "UD-IQ1_M" in P.UNSLOTH_Q)

# the Speed / Quality switch: this PC's default, the measured notes, a chosen Fast stays Fast
IQ1M = "unsloth/UD-IQ1_M/x-UD-IQ1_M-00001-of-00005.gguf"
check("64 GB + UD-IQ1_M defaults to Quality", SP.default_mode(IQ1M, 64) == "balanced")
check("96 GB + UD-IQ1_S defaults to Quality", SP.default_mode("x-UD-IQ1_S-00001-of-00005.gguf", 96) == "balanced")
check("128 GB + UD-IQ1_M and 64 GB + UD-IQ2_XXS default to Fast",
      SP.default_mode(IQ1M, 128) == "fast" and SP.default_mode("x-UD-IQ2_XXS-00001-of-00006.gguf", 64) == "fast")
n = SP.mode_notes(IQ1M, 64)
check("notes at 64 GB, UD-IQ1_M", n["balanced"] == "89.9% agreement, 35 tok/s" and n["fast"] == "87.7% agreement, 42 tok/s"
      and n["exact"] == "91.2% agreement, 16 tok/s", n)
check("a cell that was not measured stays empty", SP.mode_notes(IQ1M, 192)["balanced"] == "", SP.mode_notes(IQ1M, 192))
check("an own model has no notes", SP.mode_notes("custom/mine.gguf", 64) == {"fast": "", "balanced": "", "exact": ""})
check("own-model rows carry the switch's default", all("default_mode" in r and "modes" in r for r in SP.catalog(models)["models"]))
check("an old page's saved fast is not a choice", SP.chosen_mode({"mode": "fast"}) is None)
check("a chosen fast is", SP.chosen_mode({"mode": "fast", "mode_chosen": True}) == "fast")
check("quality / exact are always choices", SP.chosen_mode({"mode": "balanced"}) == "balanced" and SP.chosen_mode({"mode": "exact"}) == "exact")

# the custom check
good = models + "/custom/mine.gguf"
gguf(good, {"general.architecture": "deepseek41", "deepseek41.expert_count": 384})
gguf(models + "/custom/split-00001-of-00003.gguf", {"general.architecture": "deepseek41", "deepseek41.expert_count": 384})
gguf(models + "/custom/split-00002-of-00003.gguf", {"general.architecture": "deepseek41"})
gguf(models + "/custom/llama.gguf", {"general.architecture": "qwen3"})
gguf(models + "/custom/pruned.gguf", {"general.architecture": "deepseek41", "deepseek41.expert_count": 192})
gguf(models + "/custom/toomany.gguf", {"general.architecture": "deepseek41", "deepseek41.expert_count": 512})
Path(models + "/custom/junk.gguf").write_bytes(b"not a model")
os.makedirs(models + "/custom/ISTA-1214", exist_ok=True)
gguf(models + "/custom/ISTA-1214/x-1214-IQ1_S-00001-of-00002.gguf", {"general.architecture": "deepseek41", "deepseek41.expert_count": 384})
gguf(models + "/custom/ISTA-1214/x-1214-IQ1_S-00002-of-00002.gguf", {"general.architecture": "deepseek41"})
gguf(models + "/custom/ISTA-1214/x-1214-Engram-IQ4_NL.gguf", {"general.architecture": "deepseek41"})
c = {x["name"]: x for x in SP.custom_models(models)}
sub = [x for x in SP.custom_models(models) if x["id"].startswith("custom/ISTA-1214/")]
check("a split model in its own folder is listed by its first shard, and nothing else there",
      [x["id"] for x in sub] == ["custom/ISTA-1214/x-1214-IQ1_S-00001-of-00002.gguf"] and sub[0]["ok"] and
      not sub[0]["needs_default"], sub)
check("a DeepSeek GGUF passes", c["mine.gguf"]["ok"] and c["mine.gguf"]["needs_default"], c.get("mine.gguf"))
check("a split model's first file passes, on its own", c["split-00001-of-00003.gguf"]["ok"] and not c["split-00001-of-00003.gguf"]["needs_default"])
check("later shards are not listed", "split-00002-of-00003.gguf" not in c)
check("another architecture is refused", not c["llama.gguf"]["ok"] and "qwen3" in c["llama.gguf"]["why"], c["llama.gguf"])
check("an expert-pruned model (a Coder) passes", c["pruned.gguf"]["ok"], c["pruned.gguf"])
check("more than 384 experts is refused", not c["toomany.gguf"]["ok"] and "384" in c["toomany.gguf"]["why"], c["toomany.gguf"])
check("a broken file is refused", not c["junk.gguf"]["ok"])

# the list, without the default installed
cat = SP.catalog(models)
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
check("the mode survives", SP.load_settings().get("mode") == "exact")
SP.save_settings({**SP.load_settings(), "pending": "old.gguf"})      # hand-edited: not an object
check("a malformed pending is dropped, not a traceback", not SP.rollback() and "pending" not in SP.load_settings())

# ---- split GSQ-RCO builds: install, reuse of files already here, the placeholder (Hugging Face mocked: no network)
import hashlib  # noqa: E402
m3 = os.path.join(tmp, "m3")
os.makedirs(m3)
os.environ["DS41_MODELS"] = m3
PUB = {}


def content(f):
    """a file's made-up bytes: one file name, one content (a file two builds share has one SHA-256 on Hugging Face)"""
    return os.path.basename(f).encode() * 4


for b in P.SPLIT.values():
    for f in b["files"]:
        data = content(f)
        PUB[f] = (hashlib.sha256(data).hexdigest() if f.endswith(".gguf") else None, len(data))
P.published_files = lambda repo, rev: PUB
DOWNLOADED = []


def fake_download(hf, args, name):
    d = args[args.index("--local-dir") + 1]
    for f in args[1:args.index("--revision")]:
        os.makedirs(os.path.dirname(os.path.join(d, f)), exist_ok=True)
        Path(d, f).write_bytes(content(f))
        DOWNLOADED.append(f)
    return 0


def fake_verify(cmd):
    d = cmd[cmd.index("--dir") + 1]
    bad = 0
    for f in cmd[cmd.index("--dir") + 2:]:
        p = os.path.join(d, f)
        if os.path.exists(p + ".ok"):
            continue
        got = hashlib.sha256(Path(p).read_bytes()).hexdigest() if os.path.exists(p) else None
        if got != PUB[f][0]:
            bad += 1
            continue
        Path(p + ".ok").write_text(got + "\n", encoding="ascii")
    return 1 if bad else 0


P._download = fake_download
real_call, real_usage = P.subprocess.call, P.shutil.disk_usage
P.subprocess.call = fake_verify
P.shutil.disk_usage = lambda path: type("U", (), {"free": 10**15})()

import ckpt  # noqa: E402
P.get_split("1214-IQ1_S")
ista = "gsq-rco/1214/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
check("split: ISTA's 1214 IQ1_S - five shards and the shared Engram file - goes into gsq-rco/1214/ and is chosen",
      len(DOWNLOADED) == 6 and "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" in DOWNLOADED and
      Path(P.CHOICE).read_text().strip() == ista and P.split_ready(m3, "1214-IQ1_S") == ista, (DOWNLOADED, Path(P.CHOICE).read_text()))
check("split: it is checkpoint 1214's model", ckpt.which(os.path.join(m3, ista), meta=False)[0] == "1214")
DOWNLOADED.clear()
P.get_split("1214-IQ1_M")
check("split: ISTA's IQ1_M downloads its five shards only (the Engram file is already there)",
      len(DOWNLOADED) == 5 and all("-IQ1_M-" in f for f in DOWNLOADED), DOWNLOADED)
first_keys = [k for k, *_ in P.first_picks()]
check("split: the first start offers ISTA's 1214 builds", {"1214-IQ1_S", "1214-IQ1_M", "1214-IQ2_XXS"} <= set(first_keys),
      first_keys)
# ISTA's IQ2_XXS already downloaded by hand into a folder of its own under custom/: linked, nothing downloaded
own = os.path.join(m3, "custom", "ISTA-1214-GSQ-RCO-IQ2_XXS")
os.makedirs(own)
for f in P.SPLIT["1214-IQ2_XXS"]["files"]:
    Path(own, f).write_bytes(content(f))
DOWNLOADED.clear()
P.get_split("1214-IQ2_XXS")
check("split: ISTA files already in custom/<folder>/ are used, nothing downloaded",
      DOWNLOADED == [] and P.split_ready(m3, "1214-IQ2_XXS") is not None, DOWNLOADED)
__import__("shutil").rmtree(os.path.join(m3, "custom"))
# files the user downloaded before, put in custom/ flat: checked and linked, not downloaded
coder_src = [f for f in P.SPLIT["1017-Coder-IQ2_XXS"]["files"] if f.endswith(".gguf")]
os.makedirs(os.path.join(m3, "custom"), exist_ok=True)
for f in coder_src:
    Path(m3, "custom", os.path.basename(f)).write_bytes(content(f))
DOWNLOADED.clear()
P.get_split("1017-Coder-IQ2_XXS")
cdir = os.path.join(m3, "gsq-rco", "1017-coder")
check("split: the Coder's files already in custom/ are used, only its kept-experts list is downloaded",
      DOWNLOADED == ["expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json"], DOWNLOADED)
check("split: the Coder's Engram file is its shard 6",
      Path(cdir, "IQ2_XXS", "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf").read_bytes()
      == content("DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"))
import ds41_local  # noqa: E402
check("split: the launcher finds the Coder's kept-experts list",
      (ds41_local.kept_experts_file(os.path.join(cdir, P.SPLIT["1017-Coder-IQ2_XXS"]["first"]), {}) or "").endswith(
          "Coder-IQ2_XXS.kept-experts.json"))
ckpt_coder = ckpt.which(os.path.join(cdir, P.SPLIT["1017-Coder-IQ2_XXS"]["first"]), meta=False)[0]
check("split: the Coder is checkpoint 1017's model", ckpt_coder == "1017", ckpt_coder)
coder_id = P.split_ready(m3, "1017-Coder-IQ2_XXS")
check("split: the Coder is chosen", coder_id and Path(P.CHOICE).read_text().strip() == coder_id, coder_id)
cat3 = {r["id"]: r for r in SP.catalog(m3)["models"]}
check("the Setup card lists the installed GSQ-RCO build", coder_id in cat3 and not cat3[coder_id]["blocked"], list(cat3))
# a damaged file is not reused by its name: the check fails, nothing is chosen
shutil_rm = __import__("shutil").rmtree
shutil_rm(os.path.join(m3, "custom"))
shutil_rm(cdir)
os.makedirs(os.path.join(m3, "custom"))
fx = P._CODER.format(2)
Path(m3, "custom", os.path.basename(fx)).write_bytes(b"X" * PUB[fx][1])   # same name and size, other bytes
Path(P.CHOICE).write_text("before\n", encoding="utf-8")
try:
    P.get_split("1017-Coder-IQ2_XXS")
    check("split: a damaged file stops the install", False)
except SystemExit as e:
    check("split: a damaged file stops the install", "SHA-256" in str(e) and Path(P.CHOICE).read_text() == "before\n", e)
# the placeholder: nothing to download; files put in its folder by hand are offered
try:
    P.get_split("1214-Coder")
    check("placeholder: refused", False)
except SystemExit as e:
    check("placeholder: says it is not released and where its files go", "not released" in str(e) and "1214-coder" in str(e), e)
check("placeholder: not ready without files", P.split_ready(m3, "1214-Coder") is None)
ph = os.path.join(m3, "gsq-rco", "1214-coder", "IQ2_XXS")
os.makedirs(ph)
gguf(os.path.join(ph, "DeepSeek-V4.1-Flash-1214-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf"),
    {"general.architecture": "deepseek41", "deepseek41.expert_count": 192})
ph_id = P.split_ready(m3, "1214-Coder")
check("placeholder: its files put there by hand are offered", ph_id == "gsq-rco/1214-coder/IQ2_XXS/"
      "DeepSeek-V4.1-Flash-1214-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf", ph_id)
cat3 = {r["id"]: r for r in SP.catalog(m3)["models"]}
check("the Setup card lists the placeholder's files put there by hand", ph_id in cat3, list(cat3))
os.environ["DS41_MODELS"] = models
P.subprocess.call, P.shutil.disk_usage = real_call, real_usage

# the first start's picker, as a user answers it
NONE = str(len(P.first_picks()) + 2)
env = {**os.environ, "DS41_MODELS": os.path.join(tmp, "m2"), "DS41_RAM_GB": "115"}
p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input="1\n", capture_output=True, text=True, env=env)
check("--first: the default exits 10", p.returncode == 10 and "recommended" in p.stdout, (p.returncode, p.stdout[-300:], p.stderr[-300:]))
p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input=NONE + "\n", capture_output=True, text=True, env=env)
check("--first: the quality picks are offered", "UD-Q2_K_XL" in p.stdout and "UD-IQ3_XXS (most exact)" in p.stdout, p.stdout[-300:])
check("--first: the GSQ-RCO builds are offered, the placeholder is not",
      "1214 GSQ-RCO IQ1_S" in p.stdout and "1017 GSQ-RCO Coder" in p.stdout and "PLACEHOLDER" not in p.stdout
      and "gsq-rco" in p.stdout, p.stdout[-600:])
check("--first: a Hugging Face link and local files have separate choices",
    "Download another model from a Hugging Face link" in p.stdout and "Use a model already on this PC" in p.stdout)
check("--first: none explains and exits 11", p.returncode == 11 and "custom" in p.stdout, (p.returncode, p.stdout[-300:], p.stderr[-300:]))
p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input=f"x\n{int(NONE) + 1}\n1\n", capture_output=True,
                   text=True, env=env)
check("--first: bad answers ask again", p.returncode == 10 and p.stdout.count("Please type one of the numbers") == 2,
      (p.returncode, p.stdout[-300:]))
# UD-IQ2_XXS is the recommended row (and Enter's) from 110 GB up, UD-IQ1_M below - checked on the menu, without downloading it
for ram, want in (("115", "UD-IQ2_XXS"), ("96", "UD-IQ1_M"), ("64", "UD-IQ1_M"), ("192", "UD-IQ2_XXS")):
    p = subprocess.run([sys.executable, str(HERE / "pick_model.py"), "--first"], input=NONE + "\n", capture_output=True, text=True,
                       env={**env, "DS41_RAM_GB": ram})
    rec = [l for l in p.stdout.splitlines() if "<- recommended" in l]
    check(f"--first at {ram} GB: {want} is the recommended row and Enter's",
          len(rec) == 1 and want in rec[0] and f"Enter = {rec[0].split('.')[0].strip()}" in p.stdout, p.stdout[-400:])

print("all passed" if not FAILS else f"FAILED {len(FAILS)}")
sys.exit(1 if FAILS else 0)
