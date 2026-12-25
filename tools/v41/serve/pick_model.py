#!/usr/bin/env python3
"""pick_model.py - choose the model "Start DeepSeek.bat" loads ("Choose Model.bat" runs it).

Lists the models in the model folder (DS41_MODELS, ds41-paths.bat) and the ones you can add:
  * the default: nazeshinjite's ds4 Q2 GGUF (DeepSeek's exact Engram tables inline);
  * ISTA-DASLab's GSQ-RCO quants (IQ2_XS / IQ2_XXS / IQ1_M), built here from their files by
    tools/v41/gsq_stream_merge.py - they read their Engram from the ds4 Q2 GGUF, so that file stays;
  * Unsloth's quants (UD-IQ1_S ... UD-Q8_K_XL), downloaded into unsloth/<quant>/ as they are (every file SHA-256
    checked).  Their files carry their own Engram tables (IQ4_NL / Q5_K - UD-IQ3_XXS's Q6_K ones are not read, it uses
    the default's -, measured as good as DeepSeek's exact
    FP8 tables on UD-IQ1_S -, exact from UD-Q3_K_XL), which the launcher reads (ds41_local.py).
  * the quality mode: bertholomus' EXL3 2.5 bpw routed experts (exllamav3's trellis format) on the default's dense layers
    and Engram, downloaded as they are into exl3/<repo name>/ (every shard SHA-256 checked); the launcher gives the
    engine --exl3 <that folder>.  It agrees more with DeepSeek's model than the default and writes slower.
  * split GSQ-RCO builds that carry their own Engram tables (ISTA-DASLab's 1214 builds with their shared Engram file,
    and 1017 Coder), downloaded as they are into gsq-rco/<1214 | 1017-coder>/ in the repository's layout (every .gguf
    SHA-256 checked).
    Files already on this PC - there, in custom/ or in another build's folder - are checked and linked, not downloaded
    again.  The launcher picks the checkpoint's own drafter, vision file and tokenizer from the model (ckpt.py).
The choice goes into model-choice.txt in this folder (one line: a path in the model folder, or a full path); the launcher
reads it.  Delete that file, or pick the default, to go back to the ds4 Q2 GGUF.
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")   # no usage reports to Hugging Face (downloads only)
import hashlib
import posixpath
import re
import shutil
import subprocess
import sys
import time
from urllib.parse import unquote, urlsplit

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CHOICE = os.path.join(ROOT, "model-choice.txt")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ckpt  # noqa: E402  (tools/v41/ckpt.py: the checkpoint table, data/ds41/checkpoints.json)

# the checkpoint's files and repositories come from its row in data/ds41/checkpoints.json (DS41_CHECKPOINT picks
# another row than the default, 1017; the menu's numbers are 1017's measurements, so it does not follow the chosen model)
try:
    CK = ckpt.row(ckpt.active_id(follow_model=False))
except ckpt.TableError as _e:
    sys.exit(f"pick_model: {_e}")
_MO = CK.get("models") or {}
Q2 = (_MO.get("ds4_q2") or {}).get("file")
SLIM = (_MO.get("ds4_q2") or {}).get("slim")   # an install from before 2026-10-27: the same model without its inline Engram tables
UNSLOTH = (_MO.get("unsloth") or {}).get("repo")
# the revision our numbers were measured on (2026-10-20): Unsloth re-made UD-IQ1_S / UD-IQ1_M / UD-Q2_K_XL on 10-28 with
# the same sizes and new content - pinned until the new files are measured
UNSLOTH_REV = (_MO.get("unsloth") or {}).get("revision")
# measured: the re-made UD-IQ1_S is closer to DeepSeek than the pinned one (89.1 / 91.5% vs 87.5 / 90.2% at bias 0.28), same size
# 0.94: the re-made UD-Q2_K_XL too (measured: a tie with the pinned one - general 95.08 vs 95.25%, code + maths 96.80 vs
# 96.60%, KL lower) - new downloads get Unsloth's latest; an existing install is not re-downloaded
UNSLOTH_REV_OF = dict((_MO.get("unsloth") or {}).get("revision_of") or {})
GB = 1e9
# Writing tok/s through the server at 192 / 128 / 96 / 64 GB of RAM: the Unsloth UD-IQ1_S / UD-IQ1_M / UD-IQ2_XXS /
# UD-IQ3_XXS rows are 0.95's (greedy whole-chat cards on real 192 / 128 / 96 / 64 GB, the release engine); the others are
# 0.93's ("-" = not measured).  The model to recommend: UD-IQ2_XXS from LOW_RAM_GB up, UD-IQ1_M below it.  On a 64 / 96 GB
# PC UD-IQ1_M at route bias 0.10 (the launcher sets it there: ds41_local.LOW_RAM_BIAS) agrees more than UD-IQ2_XXS at 0.28
# at about its speed, measured on real 64 / 96 GB with the release engine: 89.9 / 90.0% top-1 general agreement vs
# 87.8 / 89.5%, and 35.0 / 40.5 vs 35.3 / 40.9 tok/s at the default sampling (two seeds each).  UD-IQ1_S at 0.10 is the
# faster choice there (39.9 / 44.9 tok/s, 88.8 / 89.6%).
PICK = "UD-IQ2_XXS"
HIGH_RAM_PICK = PICK   # (0.93-0.94's name)
LOW_RAM_GB = 110
LOW_RAM_PICK = "UD-IQ1_M"
# (menu name, GB on disk, writing tok/s, top-1 agreement with DeepSeek's API on general text: at the shipped route bias 0.28 for
# the default and Unsloth (measured), exact routing for GSQ and EXL3, which were not measured at 0.28)
DEFAULT = ("ds4 Q2 GGUF", 366, "41 / 36 / 27 / 20", "89.9%")   # 96 / 64: measured (reserve 28 + read-ahead 8)
GSQ = {   # file -> name, GB without Engram, speed, agreement, ISTA build name
    "ds41-gsq-iq2_xs.gguf": ("GSQ IQ2_XS", 159, "38 / 26 / - / -", "90.0%", "IQ2_XS"),
    "ds41-gsq-iq2_xxs.gguf": ("GSQ IQ2_XXS", 142, "41 / 32 / - / -", "87.8%", "IQ2_XXS"),
    "ds41-gsq-iq1_m.gguf": ("GSQ IQ1_M", 125, "42 / 37.5 / 34 / 28", "85.5%", "IQ1_M"),
}
UNSLOTH_Q = {   # quant -> GB to download (its Engram included), speed, agreement, its Engram tables
    "UD-IQ1_S": (233, "50 / 49 / 44 / 40", "89.1%", "IQ4_NL"),   # 96 / 64: at bias 0.10 (43.9 / 40.3; 89.6 / 88.8%)   # 0.95: 49.8 / 48.9 / 48.5 / 45.0 tok/s; 89.1 / 91.5 / 95.3%, rev 8a6ec9cf
    "UD-IQ1_M": (250, "48 / 47 / 40 / 35", "89.4%", "IQ4_NL"),   # 96 / 64: at bias 0.10 (40.2 / 35.2; 90.0 / 89.9%)   # 0.95: 48.1 / 46.6 / 46.2 / 41.5 tok/s; 89.4% general at 192 GB
    "UD-IQ2_XXS": (301, "44 / 44 / 42 / 36", "91.1%", "Q5_K"),    # 0.95: 43.7 / 43.7 / 41.6 / 36.2 tok/s (44.6 at 192 on the final build); 91.1 / 94.5 / 95.9% at bias 0.28
    "UD-Q2_K_XL": (335, "31 / 27 / 23 / 15", "92.5%", "Q5_K"),    # 31.3 / 26.6 / 22.9 / 15.2 tok/s; 92.5 / 95.3 / 97.0% - the quality pick
    "UD-IQ3_XXS": (395, "28 / 26 / 23 / 19", "92.7%", "the default's"),   # 0.95: 27.8 / 25.8 / 23.2 / 18.7 tok/s (0.93: 28 / 23 / 18 / 12); 92.7 / 95.9 / 97.4%; its Q6_K Engram tables are not read (the default's)
    "UD-IQ3_S": (424, "-", "-", "IQ4_NL"),
    "UD-Q3_K_XL": (485, "-", "-", "exact"),
    "UD-Q4_K_XL": (501, "-", "-", "exact"),
    "UD-Q8_K_XL": (508, "-", "-", "exact"),
}
TAG = {"UD-Q2_K_XL": " (quality)", "UD-IQ3_XXS": " (most exact)", "UD-IQ2_XXS": " (110 GB and up)",
       "UD-IQ1_M": " (under 110 GB)", "UD-IQ1_S": " (fastest)"}   # the picks the menu text below explains
EXL3 = {   # folder in exl3/ -> name, GB to download, speed, agreement, Hugging Face repo
    "DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw": ("EXL3 2.5 bpw", 185, "25 / - / - / -", "94.4%",
                                             "bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw"),   # measured
}
# the menu's rows are 1017's measurements: a checkpoint without that file (or repository) offers none of them
EXL3 = {d: v[:4] + ((_MO.get("exl3") or {})[d],) for d, v in EXL3.items() if d in (_MO.get("exl3") or {})}
if not UNSLOTH:
    UNSLOTH_Q = {}
if not (_MO.get("gsq") or {}).get("repo"):
    GSQ = {}
EXL3_MIN_RAM_GB = 180   # its experts are 159 GiB: below ~192 GB of RAM most of them would come from the SSD (not measured)

# Split GSQ-RCO builds with their own Engram tables, pinned to the commit checked here.  Agreement column: the publisher's
# own number ("*": not measured here, not comparable with the other rows) - ISTA-DASLab's 1214 card: benchmark recovery
# against the base model (AIME25 / GPQA-Diamond / LiveCodeBench v6).
ISTA_1214 = ("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "02631ea947c2548e52b520d72a8fe63d43804bf5")   # 2026-12-24
CODER_1017 = ("ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF", "54229d38d588a66d1c6cff08af7b281b9326c656")
_ENGRAM_1214 = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"   # one file for all three builds (llama.cpp's --ple)


def _ista(build, gb, recovery, note=""):
    files = [f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-{build}-{i:05d}-of-00005.gguf" for i in range(1, 6)] + [_ENGRAM_1214]
    return {"name": "1214 GSQ-RCO " + build, "repo": ISTA_1214[0], "revision": ISTA_1214[1], "folder": "1214",
            "files": files, "first": files[0], "links": {}, "aliases": {}, "gb": gb, "agreement": f"{recovery}%*",
            "engram": "IQ4_NL", "note": note}


_CODER = "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-{:05d}-of-00006.gguf"
_ENGRAM_1017 = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
SPLIT = {   # key -> the build (gb: download size; a file two builds share - ISTA's Engram file - is fetched once)
    # ISTA-DASLab's 1214 builds: their routed experts per layer in Q1_0 ... IQ2_S (IQ1_S: 52 of 120 tensors Q1_0)
    "1214-IQ1_S": _ista("IQ1_S", 214.44, 98.9, "; one 96 GB PC: ~22 tok/s on coding with the shipped rank file"),
    "1214-IQ1_M": _ista("IQ1_M", 231.64, 100.2),
    "1214-IQ2_XXS": _ista("IQ2_XXS", 249.40, 99.7),
    "1017-Coder-IQ2_XXS": {
        "name": "1017 GSQ-RCO Coder IQ2_XXS", "repo": CODER_1017[0], "revision": CODER_1017[1],
        "folder": "1017-coder", "first": _CODER.format(1),
        "files": [_CODER.format(i) for i in range(1, 6)] + [
            _ENGRAM_1017, "expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json"],
        # the Engram file is the Coder's shard 6: the engine opens a split model's shards by their names
        "links": {_CODER.format(6): _ENGRAM_1017},
        "aliases": {_ENGRAM_1017: [os.path.basename(_CODER.format(6)),
                                   "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00006-of-00006.gguf"]},
        "gb": 182.72, "agreement": "-", "engram": "IQ4_NL", "note": "; for code: half the experts removed"},
    # PLACEHOLDER: not public yet (Hugging Face answers 401, 2026-12-19) - no file list, nothing to download.  Its files
    # put in gsq-rco/1214-coder/ by hand are offered as they are (not SHA-256 checked).
    "1214-Coder": {
        "name": "1214 GSQ-RCO Coder (PLACEHOLDER)", "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-Coder-GGUF",
        "revision": None, "folder": "1214-coder", "first": None, "files": [], "links": {}, "aliases": {},
        "gb": None, "agreement": "-", "engram": "-", "note": "", "placeholder": True},
}
SPLIT_ROOT = "gsq-rco"


def ram_gb():
    """this PC's RAM in GB (DS41_RAM_GB overrides: tests), or None"""
    v = os.environ.get("DS41_RAM_GB", "")
    if v.isdigit():
        return int(v)
    if os.name != "nt":
        return None
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong), ("tpage", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong),
                    ("tvirt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong), ("aext", ctypes.c_ulonglong)]
    m = MS()
    m.len = ctypes.sizeof(MS)
    return round(m.total / 2**30) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None


def models_dir():
    return os.environ.get("DS41_MODELS", os.path.join(ROOT, "models")).replace("/", os.sep).rstrip(os.sep)


def current():
    """the path model-choice.txt names (relative to the model folder, '/' separators), or None"""
    try:
        with open(CHOICE, encoding="utf-8-sig") as f:
            name = f.readline().strip().strip('"')
    except OSError:
        return None
    return name.replace("\\", "/") or None


def unsloth_first(m, q):
    """the first shard of an Unsloth quant in the model folder (relative path), or None"""
    d = os.path.join(m, "unsloth", q)
    if not os.path.isdir(d):
        return None
    for f in sorted(os.listdir(d)):
        if f.endswith(".gguf") and "-00001-of-" in f and os.path.exists(os.path.join(d, f + ".ok")):
            return f"unsloth/{q}/{f}"
    return None


def exl3_ready(m, d):
    """an EXL3 folder in exl3/ whose every shard has its .ok (hf_verify.py), relative path, or None"""
    p = os.path.join(m, "exl3", d)
    if not os.path.isdir(p):
        return None
    shards = [f for f in os.listdir(p) if f.endswith(".safetensors")]
    if not shards or not os.path.exists(os.path.join(p, "config.json")):
        return None
    if not all(os.path.exists(os.path.join(p, f + ".ok")) for f in shards):
        return None
    return f"exl3/{d}"


def split_dir(m, key):
    return os.path.join(m, SPLIT_ROOT, SPLIT[key]["folder"])


def split_ready(m, key):
    """the first shard (relative path) of a split GSQ-RCO build whose every .gguf is in place and checked (.ok), or None.
    The placeholder (no file list yet): a first shard put in its folder by hand."""
    b, d = SPLIT[key], split_dir(m, key)
    if b.get("placeholder"):
        for dp, dn, fn in os.walk(d):
            dn[:] = sorted(x for x in dn if x != ".cache")
            for f in sorted(fn):
                if f.endswith(".gguf") and "-00001-of-" in f:
                    return os.path.relpath(os.path.join(dp, f), m).replace(os.sep, "/")
        return None
    if not all(os.path.exists(os.path.join(d, f) + ".ok") for f in b["files"] if f.endswith(".gguf")):
        return None
    if not all(os.path.exists(os.path.join(d, f)) for f in list(b["files"]) + list(b["links"])):
        return None
    return f"{SPLIT_ROOT}/{b['folder']}/{b['first']}"


def where_note(m, key):
    """where files of this build that are already on the PC go, so they are used instead of downloaded"""
    b, d = SPLIT[key], split_dir(m, key)
    sub = sorted({os.path.dirname(f) for f in b["files"] if os.path.dirname(f)})
    return (f"Already downloaded?  Put the files in {d}" + (f" (keep the folders: {', '.join(sub)})" if sub else "")
            + f", or anywhere under {os.path.join(m, SPLIT_ROOT)} or {os.path.join(m, 'custom')}: they are checked "
            "(SHA-256) and used instead of downloaded.  A shard that another build already has is reused too.")


def _ok_sha(path):
    try:
        with open(path + ".ok", encoding="ascii") as f:
            return f.read().split()[0]
    except (OSError, IndexError):
        return None


def local_copies(m):
    """the .gguf files already under the model folder's gsq-rco/ and custom/"""
    out = []
    for top in (os.path.join(m, SPLIT_ROOT), os.path.join(m, "custom")):
        for dp, dn, fn in os.walk(top):
            dn[:] = [x for x in dn if x != ".cache"]
            out += [os.path.join(dp, f) for f in fn if f.endswith(".gguf")]
    return out


def reuse_plan(m, key, published):
    """[(file in the build, local file to link, its SHA-256 or None)] for the build's .gguf files not in place yet: a file
    whose .ok records the published SHA-256 (another build's identical shard), else one of the same name - or another
    name the publisher gave it - and size (checked by hf_verify once it is in place)."""
    b, d = SPLIT[key], split_dir(m, key)
    have = local_copies(m)
    plan = []
    for f in b["files"]:
        if not f.endswith(".gguf") or os.path.exists(os.path.join(d, f)):
            continue
        sha, size = published.get(f, (None, None))
        names = {os.path.basename(f), *b["aliases"].get(f, [])}
        dst = os.path.normcase(os.path.abspath(os.path.join(d, f)))
        by_name = None
        for p in have:
            if os.path.normcase(os.path.abspath(p)) == dst:
                continue
            s = _ok_sha(p)
            if sha and s == sha:
                plan.append((f, p, s))
                break
            if by_name is None and not (s and sha and s != sha) and os.path.basename(p) in names and size \
                    and os.path.getsize(p) == size:
                by_name = p
        else:
            if by_name:
                plan.append((f, by_name, None))
    return plan


def _place(src, dst):
    """dst as a hard link to src (no copy, no space), or a copy where a link cannot be made (another drive)"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copyfile(src, dst + ".part")
        os.replace(dst + ".part", dst)
        return "copied"


def published_files(repo, revision):
    """{path in the repository: (SHA-256 or None, bytes)}, from Hugging Face"""
    from huggingface_hub import HfApi
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    return {s.rfilename: (s.lfs.sha256 if getattr(s, "lfs", None) else None, s.size or 0) for s in info.siblings}


def _save_choice(f):
    with open(CHOICE, "w", encoding="utf-8") as fo:
        fo.write(f + "\n")


def _download(hf, args, name):
    """hf download ARGS through hf_get.py: the PC stays awake, one progress line, a stalled or failed download is
    started again (it resumes).  -> its exit code"""
    import hf_get
    return hf_get.run(args, hf_cmd=hf, label=name)


def _done_note(t0, name):
    """a Windows notification when a download took long (someone may have left it running)"""
    if time.time() - t0 > 120:
        import hf_get
        hf_get.notify(f"DeepSeek: {name} is ready", "Downloaded and checked. Start DeepSeek to use it.")


def download_exl3(m, d):
    """hf download REPO --local-dir <models>/exl3/<d>, then every shard's SHA-256 (hf_verify.py)"""
    from huggingface_hub import HfApi
    name, repo = EXL3[d][0], EXL3[d][4]
    files = [f for f in HfApi().list_repo_files(repo) if f.endswith(".safetensors")]
    hf = os.path.join(ROOT, ".venv", "Scripts", "hf.exe")
    py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    dst = os.path.join(m, "exl3", d)
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    r = _download([hf if os.path.exists(hf) else "hf"], [repo, "--local-dir", dst], name)
    if r != 0:
        sys.exit("The download stopped (above) - start Choose Model.bat again to go on where it was.")
    r = subprocess.call([py if os.path.exists(py) else sys.executable, os.path.join(ROOT, "tools", "v41", "hf_verify.py"),
                         "--repo", repo, "--dir", dst] + files)
    if r != 0:
        sys.exit("A file differs from its published SHA-256 (above): delete it and start Choose Model.bat again.")
    _done_note(t0, name)


def download_unsloth(m, q):
    """hf download unsloth/... --include q/* into <models>/unsloth, then every shard's SHA-256 (hf_verify.py)"""
    from huggingface_hub import HfApi
    rev = UNSLOTH_REV_OF.get(q, UNSLOTH_REV)
    files = [f for f in HfApi().list_repo_files(UNSLOTH, revision=rev)
             if f.startswith(q + "/") and f.endswith(".gguf")]
    if not files:
        sys.exit(f"{UNSLOTH} has no {q} files")
    hf = os.path.join(ROOT, ".venv", "Scripts", "hf.exe")
    py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    dst = os.path.join(m, "unsloth")
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    r = _download([hf if os.path.exists(hf) else "hf"], [UNSLOTH, "--revision", rev, "--include", q + "/*",
                                                         "--local-dir", dst], "Unsloth " + q)
    if r != 0:
        sys.exit("The download stopped (above) - start Choose Model.bat again to go on where it was.")
    r = subprocess.call([py if os.path.exists(py) else sys.executable, os.path.join(ROOT, "tools", "v41", "hf_verify.py"),
                         "--repo", UNSLOTH, "--revision", rev, "--dir", dst] + files)
    if r != 0:
        sys.exit("A file differs from its published SHA-256 (above): delete it and start Choose Model.bat again.")
    _done_note(t0, "Unsloth " + q)


def get_split(key):
    """install a split GSQ-RCO build into gsq-rco/<folder>/: reuse what is on this PC, download the rest, SHA-256 check
    every .gguf, make the links the engine opens it by, then make it the choice"""
    b = SPLIT[key]
    m = models_dir()
    os.makedirs(m, exist_ok=True)
    d = split_dir(m, key)
    f = split_ready(m, key)
    if b.get("placeholder") and not f:
        sys.exit(f"{b['name']}: {b['repo']} is not released yet - nothing to download.  When it is, copy its files "
                 f"(its folders as in the repository) into {d}; this menu then offers it.")
    if not f:
        print(where_note(m, key))
        try:
            pub = published_files(b["repo"], b["revision"])
        except Exception as e:   # offline, or Hugging Face unreachable
            sys.exit(f"Cannot read {b['repo']}'s file list from Hugging Face ({e}) - nothing changed.")
        gone = [x for x in b["files"] if x not in pub]
        if gone:
            sys.exit(f"{b['repo']} no longer has {', '.join(gone)} - nothing changed.")
        plan = reuse_plan(m, key, pub)
        os.makedirs(d, exist_ok=True)
        dev = os.stat(d).st_dev
        copies = sum(pub[x][1] for x, src, _ in plan if os.stat(src).st_dev != dev)
        reused = {x for x, _, _ in plan}
        todo = [x for x in b["files"] if x not in reused and not os.path.exists(os.path.join(d, x))]
        need = sum(pub[x][1] for x in todo) + copies
        free = shutil.disk_usage(m).free
        if free < need + 20 * GB:   # + the drafter, which the next start sets up (~16 GB at its peak)
            sys.exit(f"Not enough space for {b['name']}: it needs ~{need / GB + 20:.0f} GB free in {m}, "
                     f"there are {free / GB:.0f} GB.")
        for x, src, sha in plan:
            print(f"  {_place(src, os.path.join(d, x))}: {x}  <- {src}")
            if sha:
                with open(os.path.join(d, x) + ".ok", "w", encoding="ascii") as fo:
                    fo.write(sha + "\n")
        hf = os.path.join(ROOT, ".venv", "Scripts", "hf.exe")
        py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
        t0 = time.time()
        if todo:
            print(f"Downloading {len(todo)} file(s), {sum(pub[x][1] for x in todo) / GB:.1f} GB, into {d} - if it stops, "
                  "start again: it resumes.")
            r = _download([hf if os.path.exists(hf) else "hf"],
                          [b["repo"], *todo, "--revision", b["revision"], "--local-dir", d], b["name"])
            if r != 0:
                sys.exit("The download stopped (above) - start again to go on where it was.")
        ggufs = [x for x in b["files"] if x.endswith(".gguf")]
        r = subprocess.call([py if os.path.exists(py) else sys.executable, os.path.join(ROOT, "tools", "v41", "hf_verify.py"),
                             "--repo", b["repo"], "--revision", b["revision"], "--dir", d] + ggufs)
        if r != 0:
            sys.exit("A file differs from its published SHA-256 (above): delete it and start again.")
        if any(pub[x][0] and _ok_sha(os.path.join(d, x)) != pub[x][0] for x in ggufs):
            sys.exit("The verified hashes do not match the model file list: nothing changed.")
        for link, src in b["links"].items():
            if not os.path.exists(os.path.join(d, link)):
                print(f"  {_place(os.path.join(d, src), os.path.join(d, link))}: {link}  <- {src}")
        if todo:
            _done_note(t0, b["name"])
        f = split_ready(m, key)
        if not f:
            sys.exit("The files are there but the build is not complete - nothing changed.")
    _save_choice(f)
    print(f"Saved: Start DeepSeek.bat loads {f} (model-choice.txt).  Restart the server if it is running.")
    return 0


def get(q):
    """--get QUANT (first-start's low-RAM offer): download an Unsloth quant, SHA-256 check it, make it the choice"""
    if q in SPLIT:
        return get_split(q)
    if q not in UNSLOTH_Q:
        sys.exit(f"pick_model.py --get: {q} is not one of {', '.join(list(UNSLOTH_Q) + list(SPLIT))}")
    m = models_dir()
    os.makedirs(m, exist_ok=True)
    f = unsloth_first(m, q)
    if not f:
        gb = UNSLOTH_Q[q][0]
        free = shutil.disk_usage(m).free
        if free < (gb + 20) * GB:   # + the drafter, which the first start sets up next (~16 GB at its peak)
            sys.exit(f"Not enough space for Unsloth {q}: it needs ~{gb + 20} GB free in {m}, there are {free / GB:.0f} GB.")
        print(f"Downloading Unsloth {q} (~{gb} GB) into {os.path.join(m, 'unsloth', q)} - if it stops, start again: it resumes.")
        download_unsloth(m, q)
        f = unsloth_first(m, q)
        if not f:
            sys.exit("The download finished but its first file is not there.")
    with open(CHOICE, "w", encoding="utf-8") as fo:
        fo.write(f + "\n")
    print(f"Saved: Start DeepSeek.bat loads {f} (model-choice.txt).")
    return 0


def hf_link(link):
    """A Hugging Face model repo, folder, or GGUF file URL -> (repo, revision, path, is_file)."""
    u = urlsplit(link.strip())
    if u.scheme != "https" or u.netloc.lower() not in ("huggingface.co", "www.huggingface.co") or u.query or u.fragment:
        raise ValueError("Use an https://huggingface.co model link without a query or fragment.")
    parts = [unquote(x) for x in u.path.strip("/").split("/")]
    if len(parts) < 2 or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", x) for x in parts[:2]):
        raise ValueError("The link must name a model repository: https://huggingface.co/owner/repository")
    repo = "/".join(parts[:2])
    if len(parts) == 2:
        return repo, "main", "", False
    if len(parts) < 4 or parts[2] not in ("tree", "blob", "resolve") or not re.fullmatch(r"[A-Za-z0-9._-]+", parts[3]):
        raise ValueError("Use a repository, folder (tree), or GGUF file (blob/resolve) link; revisions cannot contain '/'.")
    path = "/".join(parts[4:])
    if any(not x or x in (".", "..") or "\\" in x or ":" in x or x.endswith((".", " ")) for x in parts[4:]):
        raise ValueError("The link contains an unsafe file path.")
    is_file = parts[2] != "tree"
    if is_file and not path.lower().endswith(".gguf"):
        raise ValueError("A file link must point to a .gguf model file.")
    return repo, parts[3], path, is_file


def hf_candidates(published, path="", is_file=False):
    """Complete GGUF models in a selected repository or folder, grouped by standard shard names."""
    files = set(published)
    models = []
    for f in sorted(files):
        if not f.lower().endswith(".gguf") or (is_file and f != path):
            continue
        if not is_file and path and not f.startswith(path.rstrip("/") + "/"):
            continue
        if any(not p or p in (".", "..") or "\\" in p or ":" in p or p.endswith((".", " ")) for p in f.split("/")):
            continue
        match = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", f, re.I)
        if match:
            count = int(match.group(2))
            if not 1 <= count <= 999 or int(match.group(1)) != 1:
                continue
            shards = [f[:match.start(1)] + f"{i:05d}" + f[match.end(1):] for i in range(1, count + 1)]
            if not all(s in files for s in shards):
                continue
        elif "-of-" in os.path.basename(f).lower():
            continue
        else:
            shards = [f]
        models.append((f, shards))
    return models


def get_hf_link():
    """Ask for a Hugging Face link, then install the selected model."""
    print("\n  Paste a Hugging Face model repository, folder, or GGUF file link.")
    print("  It must contain a DeepSeek-V4.1-Flash 1017 or 1214 GGUF supported by this engine, not safetensors or EXL3.")
    print("  For a split model, link its first -00001-of-...gguf file or its folder; all normally named shards must be there.")
    print("  Split models must include supported Engram tables, in their shards or in an Engram GGUF beside them (that file")
    print("  is downloaded too). A single GGUF also needs the matching ds4 Q2 model installed.")
    print("  Some GGUF quantizations and special shard layouts are not supported.")
    print("  Private or gated repositories require Hugging Face authentication.")
    try:
        link = input("  Model link (Enter = cancel): ").strip()
        if not link:
            return 11
        repo, revision, path, is_file = hf_link(link)
    except EOFError:
        return 11
    except ValueError as e:
        print(f"  {e} Nothing changed.")
        return 11
    return _get_hf_model(repo, revision, path, is_file)


def _drop_stale_markers(dst, files, pub):
    """Remove .ok markers that no longer match the published SHA-256 and size."""
    for f in files:
        marker = os.path.join(dst, *f.split("/")) + ".ok"
        if os.path.exists(marker) and (_ok_sha(marker[:-3]) != pub[f][0] or not os.path.isfile(marker[:-3]) or
                                       os.path.getsize(marker[:-3]) != pub[f][1]):
            os.remove(marker)


def _fetch_hf(repo, rev, dst, files, pub, m, name):
    """Ask, download and verify files into dst; True when every file has a matching marker."""
    need = sum(pub[f][1] for f in files if not os.path.exists(os.path.join(dst, *f.split("/")) + ".ok"))
    free = shutil.disk_usage(m).free
    if free < need + 20 * GB:
        print(f"  Not enough space: allow {need / GB + 20:.1f} GB free (including setup), {free / GB:.1f} GB available.")
        return False
    print(f"  Download/check up to {need / GB:.1f} GB in {dst}; allow another 20 GB for setup.")
    try:
        if input("  Continue? [y/N]: ").strip().lower() not in ("y", "yes"):
            print("  Nothing changed.")
            return False
    except EOFError:
        return False
    hf = os.path.join(ROOT, ".venv", "Scripts", "hf.exe")
    py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    if _download([hf if os.path.exists(hf) else "hf"], [repo, *files, "--revision", rev, "--local-dir", dst], name):
        print("  Download stopped. Choose the same link again to resume; the selected model was not changed.")
        return False
    if subprocess.call([py if os.path.exists(py) else sys.executable, os.path.join(ROOT, "tools", "v41", "hf_verify.py"),
                        "--repo", repo, "--revision", rev, "--dir", dst] + files):
        print("  Verification failed. The selected model was not changed.")
        return False
    if any(_ok_sha(os.path.join(dst, *f.split("/"))) != pub[f][0] or
           not os.path.isfile(os.path.join(dst, *f.split("/"))) or
           os.path.getsize(os.path.join(dst, *f.split("/"))) != pub[f][1] for f in files):
        print("  Verification did not produce matching markers for every file. The selected model was not changed.")
        return False
    return True


def _hf_engram_file(pub, first_file, cid):
    """The published Engram GGUF for a split model whose shards hold no tables (ISTA-DASLab's 1214 releases), found in
    the model's folder or its parent, where ds41_local looks; None if there is none or it has no SHA-256 and size."""
    here = posixpath.dirname(first_file)
    for p in sorted(pub):
        base = posixpath.basename(p).lower()
        if (not base.endswith(".gguf") or "engram" not in base or re.search(r"-\d{5}-of-\d{5}\.gguf$", base) or
                posixpath.dirname(p) not in (here, posixpath.dirname(here)) or not pub[p][0] or not pub[p][1]):
            continue
        other = re.search(r"-(1017|1214)-", base)
        if other and other.group(1) != cid:
            continue
        return p
    return None


def _get_hf_model(repo, revision, path, is_file):
    """Install the model after verification and compatibility checks."""
    import setup_panel as SP
    import gguf_head
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, revision=revision, files_metadata=True)
        rev = info.sha
        if not rev or not re.fullmatch(r"[a-fA-F0-9]{40}", rev):
            raise ValueError("Hugging Face did not return a commit for this revision")
        pub = {s.rfilename: (s.lfs.sha256 if getattr(s, "lfs", None) else None, s.size or 0) for s in info.siblings}
        candidates = hf_candidates(pub, path, is_file)
    except Exception as e:
        print(f"  Cannot read that link from Hugging Face ({e}). Nothing changed.")
        return 11
    if not candidates:
        print("  No complete, normally named GGUF model found there. For a split model link its first shard;"
              " special shard layouts are not supported by this option. Nothing changed.")
        return 11
    print(f"\n  {repo} at {rev[:12]}: choose a model (sizes include all GGUF shards):")
    for i, (first_file, shards) in enumerate(candidates, 1):
        print(f"   {i}. {first_file}  ({len(shards)} file(s), {sum(pub[x][1] for x in shards) / GB:.1f} GB)")
    try:
        answer = input("  Number (Enter = cancel): ").strip()
    except EOFError:
        return 11
    if not answer:
        return 11
    if not answer.isdigit() or not 1 <= int(answer) <= len(candidates):
        print("  Not on the list. Nothing changed.")
        return 11
    first_file, shards = candidates[int(answer) - 1]
    # Keep only an unambiguous matching expert map. ds41_local finds it in the parent expert-selection/ folder.
    stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$|\.gguf$", "", posixpath.basename(first_file), flags=re.I)
    parent = posixpath.dirname(posixpath.dirname(first_file))
    maps = [p for p in pub if posixpath.basename(p) == stem + ".kept-experts.json" and
            posixpath.dirname(p) in (posixpath.dirname(first_file), parent, (parent + "/" if parent else "") + "expert-selection")
            and pub[p][0] and pub[p][1]]
    if not maps and any(posixpath.basename(p) == stem + ".kept-experts.json" for p in pub):
        print("  Note: the matching kept-experts map has no usable published SHA-256 or is in another folder; it will not")
        print("  be downloaded. The launcher will rank the pruned experts in file order unless a map is supplied separately.")
    files = shards + maps
    if any(not pub[x][0] or not pub[x][1] for x in files):
        print("  Hugging Face did not publish a SHA-256 and size for every file. Nothing changed.")
        return 11
    m = models_dir()
    dst = os.path.join(m, "custom", "huggingface", *repo.split("/"), rev)
    os.makedirs(dst, exist_ok=True)
    _drop_stale_markers(dst, files, pub)
    ready = os.path.join(dst, *first_file.split("/")) + ".strata-ready"
    if os.path.exists(ready) and any(not os.path.exists(os.path.join(dst, *f.split("/")) + ".ok") for f in files):
        os.remove(ready)
    if not _fetch_hf(repo, rev, dst, files, pub, m, first_file):
        return 11
    model = os.path.join(dst, *first_file.split("/"))
    ok, why = SP.check_gguf(model)
    cid = ckpt.which(model)[0] if ok else None
    if not ok or cid not in ("1017", "1214"):
        reason = why if not ok else f"checkpoint {cid} is not supported by this installer" if cid else "its 1017/1214 checkpoint could not be identified"
        print(f"  Cannot select this model: {reason}. Nothing changed.")
        return 11
    override = os.environ.get("DS41_CHECKPOINT", "").strip()
    if override and override != cid:
        print(f"  This is checkpoint {cid}, but DS41_CHECKPOINT is set to {override}. Nothing changed.")
        return 11
    if len(shards) > 1:
        try:
            types = gguf_head.tensor_types(model)
            table, src = gguf_head.engram_table_type(types), model
            if table is None:   # ISTA-DASLab's 1214 builds: the tables in a separate Engram GGUF (llama.cpp's --ple)
                extra = _hf_engram_file(pub, first_file, cid)
                if extra is None:
                    raise ValueError("its Engram tables are missing (not in its shards, and no Engram GGUF beside it)")
                print(f"\n  {posixpath.basename(first_file)} keeps its Engram tables in {extra}, which it needs to run.")
                _drop_stale_markers(dst, [extra], pub)
                if not _fetch_hf(repo, rev, dst, [extra], pub, m, extra):
                    return 11
                src = os.path.join(dst, *extra.split("/"))
                extra_types = gguf_head.tensor_types(src)
                table = gguf_head.engram_table_type(extra_types)
                types = {**types, **extra_types}
            if table not in gguf_head.ENGRAM_TABLE_TYPES or (table == 43 and
                    gguf_head.type43_layout(src, "per_layer_token_embd.weight") != "mxfp8"):
                raise ValueError("its Engram tables are missing or use an unsupported type")
            unknown = sorted(set(types.values()) - gguf_head.KNOWN_TYPES)
            if unknown:
                raise ValueError(f"it contains unsupported tensor type IDs {unknown}")
        except (OSError, ValueError, KeyError, UnicodeError) as e:
            print(f"  Cannot select this model: {e}. Nothing changed.")
            return 11
    else:
        row = ckpt.row(cid)
        default = (row.get("models", {}).get("ds4_q2") or {}).get("file")
        if not default or not os.path.isfile(os.path.join(m, default)):
            print(f"  This single-file model needs checkpoint {cid}'s ds4 Q2 GGUF installed first. Nothing changed.")
            return 11
    choice = os.path.relpath(model, m).replace(os.sep, "/")
    with open(model + ".strata-ready", "w", encoding="ascii") as fo:
        fo.write(rev + "\n")
    _save_choice(choice)
    print(f"  Saved: {choice}. Checkpoint {cid}'s supporting files are set up at the next start.")
    print("  The header checks cannot guarantee that every model will run; restart the server if it is running.")
    return 0


def custom_help(m):
    print(f"""
  Your own model: make the folder {os.path.join(m, "custom")} and copy it there, then start again.
    - a GGUF of DeepSeek-V4.1-Flash-1017 or -1214 with all 384 experts, or an expert-pruned one (a GSQ-RCO Coder; put its
      kept-experts.json beside it): one .gguf file, or a split model's files together
      (a split model carries its own Engram tables; one .gguf file needs the ds4 Q2 GGUF installed as well)
    - or a folder of EXL3 experts (with its config.json), which also needs the ds4 Q2 GGUF
  A GSQ-RCO build this menu offers (ISTA-DASLab's 1214 builds and 1017 Coder) that you already downloaded:
  put its files in {os.path.join(m, SPLIT_ROOT)} or the custom folder and pick it in Choose Model.bat - it is
  checked and set up without downloading it again.
  Start DeepSeek.bat then offers it here, and the Setup card on the chat page lists it.  A file this engine cannot
  run is refused with the reason.
""")


def first_picks():
    """the first start's rows: (key, menu name, GB on disk, tok/s, agreement)"""
    picks = [("default", DEFAULT[0], DEFAULT[1], DEFAULT[2], DEFAULT[3])]
    for q in [q for q in ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-Q2_K_XL", "UD-IQ3_XXS") if q in UNSLOTH_Q]:
        gb, tps, agr, eng = UNSLOTH_Q[q]
        # a model that reads the default's Engram tables needs the default as well: the disk column counts both
        picks.append((q, "Unsloth " + q + TAG.get(q, ""), gb + (DEFAULT[1] if eng == "the default's" else 0), tps, agr))
    for k, b in SPLIT.items():
        if not b.get("placeholder"):
            picks.append((k, b["name"], round(b["gb"]), "- (not measured here)", b["agreement"]))
    return picks


def first():
    """--first: no model yet.  Exit 0 = a model is chosen and there, 10 = the default (setup-ds41-models.bat gets it),
    11 = none: the user brings their own."""
    import setup_panel as SP
    m = models_dir()
    os.makedirs(m, exist_ok=True)
    ram = ram_gb()
    rec = SP.recommended(ram)
    picks = first_picks()
    print("\n  Which model should this PC use?" + (f"  ({ram} GB of RAM)" if ram else ""))
    print("  Speeds are from an RTX 3090.  You can change this at any time with Choose Model.bat or the chat page.\n")
    print("       model                                     disk     writing tok/s at             agreement with")
    print("                                                          192 / 128 / 96 / 64 GB RAM   DeepSeek's API")
    best = 1
    for i, (key, name, gb, tps, agr) in enumerate(picks, 1):
        is_rec = key == rec
        best = i if is_rec else best
        print(f"   {i}. {name:<39} {gb:>4} GB   {tps:<28} {agr:<8}{'  <- recommended for this PC' if is_rec else ''}")
    print(f"   {len(picks) + 1}. Download another model from a Hugging Face link")
    print(f"   {len(picks) + 2}. Use a model already on this PC\n")
    if any(k in SPLIT for k, *_ in picks):
        print("  GSQ-RCO rows: their own Engram tables, SHA-256 checked; * = the publisher's own number (ISTA-DASLab: benchmark")
        print(f"  recovery vs the base model), not comparable with the rows above.  Already downloaded one?  Put its files under")
        print(f"  {os.path.join(m, SPLIT_ROOT)} or {os.path.join(m, 'custom')}: they are checked and used, not downloaded again.\n")
    while True:
        try:
            a = input(f"  Number (1-{len(picks) + 2}), Enter = {best}: ").strip() or str(best)
        except EOFError:
            a = str(best)
        if a.isdigit() and 1 <= int(a) <= len(picks) + 2:
            break
        print("  Please type one of the numbers.")
    if int(a) == len(picks) + 1:
        return get_hf_link()
    if int(a) == len(picks) + 2:
        base = Q2 if Q2 and os.path.isfile(os.path.join(m, Q2)) else SLIM if SLIM and os.path.isfile(os.path.join(m, SLIM)) else None
        local = [c for c in SP.custom_models(m) if c["ok"] and
             (not c["needs_default"] or SP.custom_default_present(m, c["id"], base))]
        if local:
            print("  Models found on this PC:")
            for i, c in enumerate(local, 1):
                print(f"   {i}. {c['id']}")
            try:
                answer = input("  Number (Enter = cancel): ").strip()
            except EOFError:
                return 11
            if not answer.isdigit() or not 1 <= int(answer) <= len(local):
                print("  Nothing changed.")
                return 11
            c = local[int(answer) - 1]
            _save_choice(c["id"])
            print(f"  Using your own model: {c['name']}")
            return 0
        custom_help(m)
        return 11
    key = picks[int(a) - 1][0]
    if key == "default":
        return 10
    if key in SPLIT:
        return get_split(key)
    rc = get(key)
    # exit 10 keeps first-start's default download going: this model reads the default's Engram tables
    return 10 if rc == 0 and UNSLOTH_Q[key][3] == "the default's" else rc


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--get":
        return get(sys.argv[2])
    if sys.argv[1:] == ["--first"]:
        return first()
    m = models_dir()
    if not os.path.isdir(m):
        sys.exit(f"No model folder at {m} yet - run Start DeepSeek.bat first: it sets up a model.")
    base = Q2 if Q2 and os.path.exists(os.path.join(m, Q2)) else SLIM if SLIM and os.path.exists(os.path.join(m, SLIM)) else None
    cur = current()
    now = cur if cur and os.path.exists(cur if os.path.isabs(cur) else os.path.join(m, cur)) else base
    ram = ram_gb()
    rec_q = LOW_RAM_PICK if ram is not None and ram < LOW_RAM_GB else PICK
    print(f"Model folder: {m}" + (f"   (this PC: {ram} GB of RAM)" if ram else "") + "\n")
    print("     model                                     disk     writing tok/s at             agreement with")
    print("                                                        192 / 128 / 96 / 64 GB RAM   DeepSeek's API")
    menu = []

    def row(kind, path, name, gb, tps, agr, note=""):
        menu.append((kind, path))
        mark = "  <- now" if kind == "use" and path == now else ""
        rec = "  <- recommended for this PC" if ("Unsloth " + rec_q + " ") in (name + " ") else ""
        print(f"  {len(menu):>2}. {name:<39} {gb:>4} GB   {tps:<28} {agr:<8}{note}{mark}{rec}")

    if base:
        row("use", base, *DEFAULT)
    for f, (name, gb, tps, agr, _) in GSQ.items():
        if os.path.exists(os.path.join(m, f)):
            row("use", f, name, gb, tps, agr, "  (+ the ds4 Q2 file's Engram)")
    for q, (gb, tps, agr, eng) in UNSLOTH_Q.items():
        p = unsloth_first(m, q)
        if p:
            row("use", p, "Unsloth " + q + TAG.get(q, ""), gb, tps, agr)
    for d, (name, gb, tps, agr, _) in EXL3.items():
        p = exl3_ready(m, d)
        if p and base:
            row("use", p, name, gb, tps, agr, "  (+ the ds4 Q2 file)")
    for k, b in SPLIT.items():
        p = split_ready(m, k)
        if p:
            row("use", p, b["name"], round(b["gb"] or 0) or "-", "-", b["agreement"], f"  ({b['engram']} Engram{b['note']})")
    import setup_panel as SP
    for c in SP.custom_models(m):
        if c["ok"] and (not c["needs_default"] or SP.custom_default_present(m, c["id"], base)):
            row("use", c["id"], c["name"] + " (your own)", "-", "-", "-")
    free = shutil.disk_usage(m).free

    def room(gb):   # what a build / download says when it would not fit (picking it is refused below)
        return "" if free >= (gb + 5) * GB else f"  - too big for this drive ({free / GB:.0f} GB free)"

    gsq_todo = [(f, k) for f, k in GSQ.items() if not os.path.exists(os.path.join(m, f))]
    if gsq_todo and base:
        print("\n  Build (ISTA-DASLab's GSQ-RCO experts into a copy of the ds4 Q2 GGUF; 20-30 min at 100 MB/s):")
        for f, (name, gb, tps, agr, _) in gsq_todo:
            row("build", f, "build " + name, gb, tps, agr, room(gb))
    uns_todo = [q for q in UNSLOTH_Q if not unsloth_first(m, q)]
    if uns_todo:
        print("\n  Download (Unsloth's GGUFs as they are, SHA-256 checked; 100 MB/s = ~40-90 min):")
        for q in uns_todo:
            gb, tps, agr, eng = UNSLOTH_Q[q]
            row("download", q, "download Unsloth " + q + TAG.get(q, ""), gb, tps, agr, f"  ({eng} Engram){room(gb)}")
    x3_todo = [d for d in EXL3 if not exl3_ready(m, d)]
    if x3_todo and base:
        print("\n  Download EXL3 2.5 bpw (exllamav3's format on the ds4 Q2 GGUF's dense layers; 100 MB/s = ~30 min; 192 GB of RAM")
        print("  and an internal NVMe drive).  Unsloth UD-Q2_K_XL above agrees more AND writes faster - prefer it:")
        for d in x3_todo:
            name, gb, tps, agr, _ = EXL3[d]
            small = ram is not None and ram < EXL3_MIN_RAM_GB
            row("download", d, "download " + name.split(" (")[0], gb, tps, agr,
                ("  - needs ~192 GB of RAM" if small else "") + room(gb))
    split_todo = [k for k in SPLIT if not split_ready(m, k)]
    if split_todo:
        print("\n  Download GSQ-RCO builds with their own Engram tables (no ds4 Q2 file needed; SHA-256 checked; not measured")
        print("  here - * = the publisher's own number: ISTA-DASLab's benchmark recovery vs the base model).  The 1214 builds")
        print("  set up 1214's own drafter, vision file and tokenizer at the next start and share one Engram file (fetched once).")
        print(f"  Already downloaded?  Put the files under")
        print(f"  {os.path.join(m, SPLIT_ROOT)} or {os.path.join(m, 'custom')}: they are checked and used, not downloaded again:")
        for k in split_todo:
            b = SPLIT[k]
            if b.get("placeholder"):
                print(f"      {b['name']}: not released yet ({b['repo']}) - put its files in {split_dir(m, k)}")
                continue
            row("split", k, "download " + b["name"], round(b["gb"]), "-", b["agreement"],
                f"  ({b['engram']} Engram{b['note']}){room(b['gb'])}")
    print("\n  Agreement: teacher-forced top-1 with DeepSeek's own model, general text, as shipped; exact routing for GSQ and")
    print("  EXL3 (code + maths in the README).  Unsloth UD-IQ2_XXS is the pick from 110 GB of RAM: 44 tok/s at 192 and 128 GB,")
    print("  91.1% (94.5% on code + maths).  Below 110 GB Unsloth UD-IQ1_M is: there the 1-bit files run at route bias 0.10, and")
    print("  UD-IQ1_M agrees more than UD-IQ2_XXS (89.9 vs 87.8% at 64 GB) at its speed; UD-IQ1_S is faster (40 vs 35 tok/s).  Unsloth UD-Q2_K_XL is the quality pick (31 tok/s, 92.5% / 95.3%) - it agrees more than EXL3 2.5 bpw")
    print("  and writes ~25% faster; UD-IQ3_XXS is the most exact (28 tok/s, 92.7% / 95.9%).  (Measured on an RTX 3090.)\n")
    print("\n  Other models:")
    menu.append(("hf-link", ""))
    print(f"  {len(menu):>2}. Download another model from a Hugging Face link")
    menu.append(("local-help", ""))
    print(f"  {len(menu):>2}. Use a model already on this PC (instructions)")
    pick = input(f"Number to use (1-{len(menu)}), Enter = keep the current one: ").strip()
    if not pick:
        print("Nothing changed.")
        return 0
    if not pick.isdigit() or not 1 <= int(pick) <= len(menu):
        sys.exit(f"'{pick}' is not on the list - nothing changed.")
    kind, f = menu[int(pick) - 1]
    if kind == "hf-link":
        return get_hf_link()
    if kind == "local-help":
        custom_help(m)
        return 0
    if kind == "split":
        return get_split(f)
    if kind == "build":
        name, gb, _, _, build = GSQ[f]
        free = shutil.disk_usage(m).free
        if free < (gb + 5) * GB:
            sys.exit(f"Not enough space for {name}: it needs ~{gb + 5} GB free in {m}, there are {free / GB:.0f} GB.")
        print(f"Building {f} (~{gb} GB) - it can be stopped and started again from the beginning.")
        py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
        r = subprocess.call([py if os.path.exists(py) else sys.executable,
                             os.path.join(ROOT, "tools", "v41", "gsq_stream_merge.py"),
                             "--ours", os.path.join(m, base), "--build", build, "--out", os.path.join(m, f)])
        if r != 0 or not os.path.exists(os.path.join(m, f)):
            sys.exit("The build stopped (above) - nothing changed.")
    elif kind == "download" and f in EXL3:
        name, gb = EXL3[f][0], EXL3[f][1]
        free = shutil.disk_usage(m).free
        if free < (gb + 5) * GB:
            sys.exit(f"Not enough space for {name}: it needs ~{gb + 5} GB free in {m}, there are {free / GB:.0f} GB.")
        print(f"Downloading {name} (~{gb} GB) into {os.path.join(m, 'exl3', f)} - if it stops, start again: it resumes.")
        download_exl3(m, f)
        f = exl3_ready(m, f)
        if not f:
            sys.exit("The download finished but a shard is not checked - nothing changed.")
    elif kind == "download":
        gb = UNSLOTH_Q[f][0]
        if UNSLOTH_Q[f][3] == "the default's" and base is None:
            sys.exit(f"Unsloth {f} reads its Engram tables from the ds4 Q2 GGUF, which is not in {m}: "
                     "download the ds4 Q2 GGUF first - nothing changed.")
        free = shutil.disk_usage(m).free
        if free < (gb + 5) * GB:
            sys.exit(f"Not enough space for Unsloth {f}: it needs ~{gb + 5} GB free in {m}, there are {free / GB:.0f} GB.")
        print(f"Downloading Unsloth {f} (~{gb} GB) into {os.path.join(m, 'unsloth', f)} - if it stops, start again: it resumes.")
        download_unsloth(m, f)
        f = unsloth_first(m, f)
        if not f:
            sys.exit("The download finished but its first file is not there - nothing changed.")
    with open(CHOICE, "w", encoding="utf-8") as fo:
        fo.write(f + "\n")
    print(f"Saved: Start DeepSeek.bat now loads {f} (in model-choice.txt).  Restart the server if it is running.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
