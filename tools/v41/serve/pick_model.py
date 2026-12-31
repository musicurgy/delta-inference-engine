#!/usr/bin/env python3
"""pick_model.py - choose the model "Start DeepSeek.bat" loads ("Choose Model.bat" runs it).

Lists the models in the model folder (DS41_MODELS, ds41-paths.bat) and the ones you can add:
  * the default: nazeshinjite's ds4 Q2 GGUF (DeepSeek's exact Engram tables inline);
  * ISTA-DASLab's GSQ-RCO quants (IQ2_XS / IQ2_XXS / IQ1_M), built here from their files by
    tools/v41/gsq_stream_merge.py - they read their Engram from the ds4 Q2 GGUF, so that file stays;
  * Unsloth's quants (UD-IQ1_S ... UD-Q8_K_XL), downloaded into unsloth/<quant>/ as they are (every file SHA-256
    checked).  Their files carry their own Engram tables (IQ4_NL / Q5_K, measured as good as DeepSeek's exact FP8 tables
    on UD-IQ1_S; exact in 1017's UD-Q3_K_XL and up), which the launcher reads (ds41_local.py).  Tables the engine cannot
    read (Q6_K: UD-IQ3_XXS, UD-IQ3_S; Q8_0: 1214's UD-Q3_K_XL, UD-Q4_K_XL) are replaced by the ds4 Q2 GGUF's; a
    checkpoint without one (1214) does not get those files offered, and a download checks the published header first.
  * the quality mode: bertholomus' EXL3 2.5 bpw routed experts (exllamav3's trellis format) on the default's dense layers
    and Engram, downloaded as they are into exl3/<repo name>/ (every shard SHA-256 checked); the launcher gives the
    engine --exl3 <that folder>.  It agrees more with DeepSeek's model than the default and writes slower.
The choice goes into model-choice.txt in this folder (one line: a path in the model folder, or a full path); the launcher
reads it.  Delete that file, or pick the default, to go back to the ds4 Q2 GGUF.
"R" on the menu removes the files of the checkpoint that is not in use, after a typed yes (remove_model.py).
"""
import os
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")   # no usage reports to Hugging Face (downloads only)
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CHOICE = os.path.join(ROOT, "model-choice.txt")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_head  # noqa: E402
import ckpt  # noqa: E402  (tools/v41/ckpt.py: the checkpoint table, data/ds41/checkpoints.json)

# the checkpoint's files and repositories come from its row in data/ds41/checkpoints.json: the active one (CK: DS41_CHECKPOINT,
# else the chosen model's, else the table's default) - and the menus offer every checkpoint's files (12-21: a 1017 install
# picks a 1214 file from the menu; model-choice.txt then names a 1214 file, which makes 1214 the active checkpoint)
try:
    TABLE = ckpt.load()
    CK = ckpt.row()
except ckpt.TableError as _e:
    sys.exit(f"pick_model: {_e}")
DEFAULT_ID = TABLE["default"]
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
# 0.93's ("-" = not measured).  The model to recommend: pick_for.  1017, on a 64 / 96 GB
# PC: UD-IQ1_M at route bias 0.10 (the launcher sets it there: ds41_local.LOW_RAM_BIAS) agrees more than UD-IQ2_XXS at 0.28
# at about its speed, measured on real 64 / 96 GB with the release engine: 89.9 / 90.0% top-1 general agreement vs
# 87.8 / 89.5%, and 35.0 / 40.5 vs 35.3 / 40.9 tok/s at the default sampling (two seeds each).  UD-IQ1_S at 0.10 is the
# faster choice there (39.9 / 44.9 tok/s, 88.8 / 89.6%).
PICK = "UD-IQ2_XXS"
HIGH_RAM_PICK = PICK   # (0.93-0.94's name)
LOW_RAM_GB = 110
LOW_RAM_PICK = "UD-IQ1_M"
# 1214 (12-30): UD-IQ2_XXS from this much RAM on; UD-IQ1_M is the faster choice there.  Below it nothing was measured and
# UD-IQ1_M stays the pick, as before.
MIN_2BIT_GB = 60


def pick_for(ram, cid):
    """the Unsloth quant recommended for checkpoint `cid` on a PC with `ram` GB (None = unknown)"""
    return LOW_RAM_PICK if ram is not None and ram < (LOW_RAM_GB if cid == "1017" else MIN_2BIT_GB) else PICK


# (menu name, GB on disk, writing tok/s, top-1 agreement with DeepSeek's API on general text: at the shipped route bias 0.28 for
# the default and Unsloth (measured), exact routing for GSQ and EXL3, which were not measured at 0.28)
DEFAULT = ("ds4 Q2 GGUF", 366, "41 / 36 / 27 / 20", "89.9%")   # 96 / 64: measured (reserve 28 + read-ahead 8)
GSQ = {   # file -> name, GB without Engram, speed, agreement, ISTA build name
    "ds41-gsq-iq2_xs.gguf": ("GSQ IQ2_XS", 159, "38 / 26 / - / -", "90.0%", "IQ2_XS"),
    "ds41-gsq-iq2_xxs.gguf": ("GSQ IQ2_XXS", 142, "41 / 32 / - / -", "87.8%", "IQ2_XXS"),
    "ds41-gsq-iq1_m.gguf": ("GSQ IQ1_M", 125, "42 / 37.5 / 34 / 28", "85.5%", "IQ1_M"),
}
UNSLOTH_Q = UNSLOTH_Q_1017 = {   # quant -> GB to download (its Engram included), speed, agreement, its Engram tables
    "UD-IQ1_S": (233, "50 / 49 / 44 / 40", "89.1%", "IQ4_NL"),   # 96 / 64: at bias 0.10 (43.9 / 40.3; 89.6 / 88.8%)   # 0.95: 49.8 / 48.9 / 48.5 / 45.0 tok/s; 89.1 / 91.5 / 95.3%, rev 8a6ec9cf
    "UD-IQ1_M": (250, "48 / 47 / 40 / 35", "89.4%", "IQ4_NL"),   # 96 / 64: at bias 0.10 (40.2 / 35.2; 90.0 / 89.9%)   # 0.95: 48.1 / 46.6 / 46.2 / 41.5 tok/s; 89.4% general at 192 GB
    "UD-IQ2_XXS": (301, "44 / 44 / 42 / 36", "91.1%", "Q5_K"),    # 0.95: 43.7 / 43.7 / 41.6 / 36.2 tok/s (44.6 at 192 on the final build); 91.1 / 94.5 / 95.9% at bias 0.28
    "UD-Q2_K_XL": (335, "31 / 27 / 23 / 15", "92.5%", "Q5_K"),    # 31.3 / 26.6 / 22.9 / 15.2 tok/s; 92.5 / 95.3 / 97.0% - the quality pick
    "UD-IQ3_XXS": (395, "28 / 26 / 23 / 19", "92.7%", "the default's"),   # 0.95: 27.8 / 25.8 / 23.2 / 18.7 tok/s (0.93: 28 / 23 / 18 / 12); 92.7 / 95.9 / 97.4%; its Q6_K Engram tables are not read (the default's)
    "UD-IQ3_S": (424, "-", "-", "the default's"),   # its own are Q6_K too
    "UD-Q3_K_XL": (485, "-", "-", "exact"),
    "UD-Q4_K_XL": (501, "-", "-", "exact"),
    "UD-Q8_K_XL": (508, "-", "-", "exact"),
}
# 1214's writing speed at 192 / 128 / 96 / 64 GB of RAM (tok/s, RTX 3090): UD-IQ2_XXS.  The one
# place in the code; the release's number table fills it in, so keep it on one line
SPEED_1214 = (49.8, 44.3, 36.1, 29.0)
SPEED_1214_1BIT = (39.7, 33.9)   # UD-IQ1_M at 96 / 64 GB, measured in the same runs as UD-IQ2_XXS's 33.9 / 27.6 (64 GB, at 0.10; 29.5 since: ckpt.iq2_bias_64)
# 1214's UD-IQ3_XXS as the launcher runs it, 192 GB and RTX 3090: tok/s at the four sizes, agreement (general, code + maths) and
# UD-IQ2_XXS's on the same test, the first word of a long prompt
Q3_1214 = {"tps": "35.6 / 27.3 / 23.7 / 17.6", "agree": ("94.8%", "96.7%"), "iq2": ("93.1%", "94.8%"), "first": "an 8,000-token prompt waits about 12 s"}
_S4 = [f"{x:g}" for x in SPEED_1214]
_S1 = [f"{x:g}" for x in SPEED_1214_1BIT]
# another checkpoint's measured numbers for these rows (writing tok/s at 192 / 128 / 96 / 64 GB, agreement); a row not
# listed shows "-" (not measured on that checkpoint).  1214: the speeds above, with the memory limits of a PC of that size.  Its
# agreement is teacher-forced with 1214's own answers (general; code + maths: UD-IQ2_XXS 95.1%, UD-IQ1_M 93.8%) - 1017's on the
# same test: 92.8 / 91.5%, so not the same measure as 1017's column (DeepSeek's API).
UNSLOTH_BY_CK = {
    "1214": {"UD-IQ2_XXS": (" / ".join(_S4), "93.4%"), "UD-IQ1_M": (f"- / - / {_S1[0]} / {_S1[1]}", "91.1%"),
             "UD-IQ3_XXS": (Q3_1214["tps"], Q3_1214["agree"][0])},   # (agreement as shipped, not with exact routing)
}
# another checkpoint's own download sizes and Engram tables where they differ from 1017's rows above, read from the
# published headers at the pinned revision (1017: 60ad3651 / 8a6ec9cf).  A type that is not in READ_ENGRAM is not read by
# the engine (gguf_head.ENGRAM_TYPES): such a file runs only with the checkpoint's ds4 Q2 GGUF beside it.
# Q6_K and Q8_0 are read with STRATA_ENGRAM_Q6Q8=1 (set in ds41-paths.bat): the menus then offer those files, "-" = not
# measured.  1214's UD-IQ3_XXS needs no switch (gguf_head.ENGRAM_Q6K_FILE).
READ_ENGRAM = {"IQ4_NL": 20, "Q5_K": 13, "exact": 43}
READ_ENGRAM_Q6Q8 = {"Q6_K": 14, "Q8_0": 8}
HEADER_BY_CK = {   # d84dcdef
    "1214": {"UD-IQ3_XXS": (395, "Q6_K"), "UD-IQ3_S": (424, "Q6_K"), "UD-Q3_K_XL": (491, "Q8_0"), "UD-Q4_K_XL": (507, "Q8_0")},
}
TAG = {"UD-Q2_K_XL": " (quality)", "UD-IQ3_XXS": " (most exact)", "UD-IQ2_XXS": " (110 GB and up)",
       "UD-IQ1_M": " (under 110 GB)", "UD-IQ1_S": " (fastest)"}   # the picks the menu text below explains
TAG_BY_CK = {"1214": {"UD-Q2_K_XL": " (not tried on 1214)", "UD-IQ3_XXS": " (most exact, slower)",
                       "UD-IQ2_XXS": " (2-bit)", "UD-IQ1_M": " (1-bit, faster)"}}   # TAG's words were measured on 1017
EXL3 = {   # folder in exl3/ -> name, GB to download, speed, agreement, Hugging Face repo
    "DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw": ("EXL3 2.5 bpw", 185, "25 / - / - / -", "94.4%",
                                             "bertholomus/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw"),   # measured
}
GSQ_ALL, EXL3_ALL = GSQ, EXL3


# files the menus offer for download only from this much RAM on (GB): on smaller PCs nearly every expert would come from the
# drive, and nobody has measured that.  A file that is already there can still be picked.
MIN_RAM_GB = {("1214", "UD-IQ3_XXS"): 60}


def offered(q, cid, ram):
    """is this quant offered for download on a PC with `ram` GB (None = unknown: yes)?"""
    return ram is None or ram >= MIN_RAM_GB.get((cid, q), 0)


def unsloth_q(cid, has_q2=True):
    """quant -> (GB, tok/s, agreement, Engram) for checkpoint `cid`: 1017's rows with that checkpoint's own numbers
    ("-" where not measured on it).  Without a ds4 Q2 GGUF (has_q2 False: 1214) the quants whose own Engram tables the
    engine cannot read are not offered: there is no default to read them from, so they could not start."""
    out = {}
    for q, (gb, tps, agr, eng) in UNSLOTH_Q_1017.items():
        gb, eng = HEADER_BY_CK.get(cid, {}).get(q, (gb, eng))
        if eng not in READ_ENGRAM and READ_ENGRAM_Q6Q8.get(eng) not in gguf_head.engram_types(name=file_start(cid, q)):
            eng = "the default's"
        if eng == "the default's" and not has_q2:
            continue
        if cid != "1017":
            tps, agr = UNSLOTH_BY_CK.get(cid, {}).get(q, ("-", "-"))
        out[q] = (gb, tps, agr, eng)
    return out


def file_start(cid, q):
    """how the names of the quant's files begin"""
    return f"DeepSeek-V4.1-Flash-{cid}-{q}-"


def quant_tag(q, cid):
    """what the menus say after quant q's name for checkpoint `cid` (TAG, or that checkpoint's own)"""
    return TAG_BY_CK.get(cid, {}).get(q, TAG.get(q, ""))


def ck_label(cid):
    """the checkpoint's name on the menus: 1214 (new default) / 1017"""
    return f"{cid} (new default)" if cid == DEFAULT_ID else cid


def ck_files(cid=None):
    """checkpoint `cid`'s (the active one's when None) model files and repositories for the menus"""
    r = CK if cid in (None, CK["id"]) else ckpt.row(cid, TABLE)
    mo = r.get("models") or {}
    q2, u = mo.get("ds4_q2") or {}, mo.get("unsloth") or {}
    x3 = mo.get("exl3") or {}
    return {"id": r["id"], "label": ck_label(r["id"]), "q2": q2.get("file"), "slim": q2.get("slim"),
            "unsloth": u.get("repo"), "rev": u.get("revision"), "rev_of": dict(u.get("revision_of") or {}),
            "files_of": dict(u.get("files_of") or {}),   # quant -> {file: [bytes, SHA-256]}
            "unsloth_q": unsloth_q(r["id"], bool(q2.get("file"))) if u.get("repo") else {},
            # the GSQ / EXL3 rows are 1017's files: a checkpoint without that repository offers none of them
            "gsq": dict(GSQ_ALL) if (mo.get("gsq") or {}).get("repo") else {},
            "exl3": {d: v[:4] + (x3[d],) for d, v in EXL3_ALL.items() if d in x3}}


def menu_cks():
    """the checkpoints the menus offer, in the table's order: every row with an Unsloth repository or a ds4 Q2 GGUF
    (not the "reference" base), the active one always"""
    out = []
    for cid in TABLE.get("order") or list(TABLE["checkpoints"]):
        c = ck_files(cid)
        if cid == CK["id"] or ((TABLE["checkpoints"][cid].get("status") != "reference") and (c["unsloth"] or c["q2"])):
            out.append(c)
    return out


def base_of(m, c):
    """checkpoint c's ds4 Q2 GGUF (or its slim copy) in the model folder (relative path), or None"""
    for f in (c["q2"], c["slim"]):
        if f and os.path.exists(os.path.join(m, f)):
            return f
    return None


_ACTIVE = ck_files()
UNSLOTH_Q, GSQ, EXL3 = _ACTIVE["unsloth_q"], _ACTIVE["gsq"], _ACTIVE["exl3"]
EXL3_MIN_RAM_GB = 180   # its experts are 159 GiB: below ~192 GB of RAM most of them would come from the SSD (not measured)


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


def make_folder(m):
    """the model folder, made when it is not there; a drive that is not connected is said in one line"""
    try:
        os.makedirs(m, exist_ok=True)
    except OSError as e:
        sys.exit(f"The model folder {m} cannot be used ({e.strerror or e}).  If its drive is not connected, connect it and "
                 "start again; to use another folder, change DS41_MODELS (in ds41-paths.bat, or in Windows' environment).")


def current():
    """the path model-choice.txt names (relative to the model folder, '/' separators), or None"""
    try:
        with open(CHOICE, encoding="utf-8-sig") as f:
            name = f.readline().strip().strip('"')
    except OSError:
        return None
    return name.replace("\\", "/") or None


def write_choice(f):
    """model-choice.txt := f, in one step: on a full drive the old choice stays, not an empty file"""
    tmp = CHOICE + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fo:
            fo.write(f + "\n")
        os.replace(tmp, CHOICE)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def unsloth_first(m, q, cid=None):
    """the first shard of checkpoint `cid`'s (the active one's when None) Unsloth quant in the model folder (relative
    path), or None.  1017's and 1214's files share unsloth/<quant>/: a file another checkpoint's name (or stamp) claims
    is not this one's (a file no row claims counts as this checkpoint's)."""
    cid = cid or CK["id"]
    d = os.path.join(m, "unsloth", q)
    if not os.path.isdir(d):
        return None
    for f in sorted(os.listdir(d)):
        if f.endswith(".gguf") and "-00001-of-" in f and os.path.exists(os.path.join(d, f + ".ok")):
            try:
                got = ckpt.which(os.path.join(d, f), TABLE, meta=False)[0]
            except Exception:   # noqa: BLE001  (an unreadable stamp: as if unknown)
                got = None
            if ckpt.is_reference(got, TABLE):   # a generic name the 0910 base's row matches: no checkpoint's own
                got = None
            if got in (cid, None):
                return f"unsloth/{q}/{f}"
    return None


def unsloth_there(m, q, cid=None):
    """unsloth_first's file when all the split model's files are there: a partly downloaded one cannot start, so the menus
    offer it as a download (which goes on), not as a model to use"""
    f = unsloth_first(m, q, cid)
    return f if f and not ckpt.shards_missing(os.path.join(m, f)) else None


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


def _download(hf, args, name):
    """hf download ARGS through hf_get.py: the PC stays awake, one progress line, a stalled or failed download is
    started again (finished files are kept).  -> its exit code"""
    import hf_get
    return hf_get.run(args, hf_cmd=hf, label=name)


RESUMES = "if it stops, start again: finished files are kept, a file that was cut off starts again"
STOPPED = "The download stopped (above) - start Choose Model.bat again: finished files are kept, a file that was cut off starts again."


def finished_bytes(m, q, cid=None):
    """bytes of checkpoint `cid`'s (the active one's when None) Unsloth quant already in the model folder: its finished
    shards, which a new try keeps.  Never the .incomplete files: Hugging Face's downloader starts those again.  A file
    whose name (or stamp) is not that checkpoint's counts nothing."""
    cid = cid or CK["id"]
    d = os.path.join(m, "unsloth", q)
    n = 0
    for f in os.listdir(d) if os.path.isdir(d) else ():
        p = os.path.join(d, f)
        try:
            if f.endswith(".gguf") and ckpt.which(p, TABLE, meta=False)[0] == cid:
                n += os.path.getsize(p)
        except Exception:   # noqa: BLE001  (an unreadable stamp or file: no credit)
            pass
    return n


def space_missing(m, q, gb, extra, cid=None):
    """why the Unsloth quant's download (gb GB, + extra to spare) does not fit in the model folder, or None"""
    free = shutil.disk_usage(m).free
    have = min(finished_bytes(m, q, cid), gb * GB)
    need = (gb + extra) * GB - have
    if free >= need:
        return None
    kept = f" (besides the {have / GB:.0f} GB already downloaded)" if have else ""
    msg = f"Not enough space for Unsloth {q}: it needs ~{need / GB:.0f} GB free in {m}{kept}, there are {free / GB:.0f} GB."
    small = ck_files(cid)["unsloth_q"].get(LOW_RAM_PICK, (0,))[0]
    if q == PICK and small and free + min(finished_bytes(m, LOW_RAM_PICK, cid), small * GB) >= (small + extra) * GB:
        msg += f"\nUnsloth {LOW_RAM_PICK} (~{small} GB, faster and a little less exact) would fit."
    left = os.path.join(m, "unsloth", ".cache", "huggingface", "download")
    import hf_get
    part = hf_get._tree_bytes(left, ".incomplete")
    if part:
        msg += (f"\n{part / GB:.1f} GB of cut-off downloads (.incomplete files) are in {left}: they are not used again. "
                "You can delete them when no download is running.")
    return msg


def _done_note(t0, name):
    """a Windows notification when a download took long (someone may have left it running)"""
    if time.time() - t0 > 120:
        import hf_get
        hf_get.notify(f"DeepSeek: {name} is ready", "Downloaded and checked. Start DeepSeek to use it.")


def stop_unverified(rc):
    """end here unless hf_verify.py's exit code says that every file matched"""
    if rc == 3:
        sys.exit("The published SHA-256 could not be read (above), so the download is not used yet.  Its files are kept: "
                 "start Choose Model.bat again when the internet connection works.")
    if rc != 0:
        sys.exit("A file differs from its published SHA-256 (above): delete it and start Choose Model.bat again.")


def download_exl3(m, d, entry=None):
    """hf download REPO --local-dir <models>/exl3/<d>, then every shard's SHA-256 (hf_verify.py); entry = its menu row
    (the active checkpoint's when None)"""
    from huggingface_hub import HfApi
    entry = entry or EXL3[d]
    name, repo = entry[0], entry[4]
    files = [f for f in HfApi().list_repo_files(repo) if f.endswith(".safetensors")]
    hf = os.path.join(ROOT, ".venv", "Scripts", "hf.exe")
    py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    dst = os.path.join(m, "exl3", d)
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    r = _download([hf if os.path.exists(hf) else "hf"], [repo, "--local-dir", dst], name)
    if r != 0:
        sys.exit(STOPPED)
    r = subprocess.call([py if os.path.exists(py) else sys.executable, os.path.join(ROOT, "tools", "v41", "hf_verify.py"),
                         "--repo", repo, "--dir", dst] + files)
    stop_unverified(r)
    _done_note(t0, name)


def refuse_unreadable(m, q, c, rev, files):
    """stop before the download when the quant's published header shows Engram tables the engine cannot read and there is
    no ds4 Q2 GGUF of the checkpoint to read them from (a re-upload can differ from the menu's table).  A header that
    cannot be read stops nothing: one line, and the download goes on.  A row the menu already lists as reading the ds4 Q2
    GGUF's tables is not asked: Choose Model offers it only beside that file, and --first downloads that file after it."""
    if c["unsloth_q"].get(q, ("",) * 4)[3] == "the default's":
        return
    from huggingface_hub import hf_hub_url
    try:
        t = gguf_head.remote_engram_type([hf_hub_url(c["unsloth"], f, revision=rev) for f in sorted(files)])
    except Exception as e:   # noqa: BLE001  (no network, a mirror without Range, an odd header)
        print(f"  (Unsloth {q}'s header could not be checked before the download: {e})")
        return
    if t is None or t in gguf_head.engram_types(name=file_start(c["id"], q)) or base_of(m, c):
        return
    sys.exit(f"Unsloth {q} for {c['id']} cannot start with this version: it stores its Engram tables as "
             f"{gguf_head.GGML_TYPE_NAMES.get(t, t)}, which the engine does not read" +
             (", and the ds4 Q2 GGUF, whose tables it could use, is not installed" if c["q2"] else "") +
             ".  Nothing was downloaded or changed; pick another model.")


def download_unsloth(m, q, cid=None):
    """hf download unsloth/... --include q/* into <models>/unsloth, then every shard's SHA-256 (hf_verify.py): checkpoint
    `cid`'s repository (the active one's when None)"""
    from huggingface_hub import HfApi
    c = ck_files(cid)
    UNSLOTH = c["unsloth"]
    rev = c["rev_of"].get(q, c["rev"]) or "main"   # a row that pins no revision: Unsloth's latest
    files = [f for f in HfApi().list_repo_files(UNSLOTH, revision=rev) if f.startswith(q + "/") and f.endswith(".gguf")]
    if not files:
        sys.exit(f"{UNSLOTH} has no {q} files yet - Unsloth publishes a new checkpoint's files some days after DeepSeek does. "
                 f"Try again later, or pick another checkpoint's model.")
    refuse_unreadable(m, q, c, rev, files)
    hf = os.path.join(ROOT, ".venv", "Scripts", "hf.exe")
    py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
    dst = os.path.join(m, "unsloth")
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    r = _download([hf if os.path.exists(hf) else "hf"], [UNSLOTH, "--revision", rev, "--include", q + "/*",
                                                         "--local-dir", dst], "Unsloth " + q)
    if r != 0:
        sys.exit(STOPPED)
    r = subprocess.call([py if os.path.exists(py) else sys.executable, os.path.join(ROOT, "tools", "v41", "hf_verify.py"),
                         "--repo", UNSLOTH, "--revision", rev, "--dir", dst] +
                        [f"--expect={q}/{n}={size}:{sha}" for n, (size, sha) in c["files_of"].get(q, {}).items() if f"{q}/{n}" in files] + files)
    stop_unverified(r)
    _done_note(t0, "Unsloth " + q)


def get(q, cid=None):
    """--get QUANT [CHECKPOINT]: download an Unsloth quant of the checkpoint (the active
    one's when None), SHA-256 check it, make it the choice"""
    try:
        uq = ck_files(cid)["unsloth_q"]
    except ckpt.TableError as e:
        sys.exit(f"pick_model.py --get: {e}")
    if q not in uq:
        sys.exit(f"pick_model.py --get: {q} is not one of {', '.join(uq)}")
    m = models_dir()
    make_folder(m)
    f = unsloth_first(m, q, cid)
    if not f or not whole(m, f):   # a shard is missing or was never checked: the download goes on there
        gb = uq[q][0]
        short = space_missing(m, q, gb, 20, cid)   # + the drafter, which the first start sets up next (~16 GB at its peak)
        if short:
            sys.exit(short)
        print(f"Downloading Unsloth {q} (~{gb} GB) into {os.path.join(m, 'unsloth', q)} - {RESUMES}.")
        download_unsloth(m, q, cid)
        f = unsloth_first(m, q, cid)
        if not f:
            sys.exit("The download finished but its first file is not there.")
    write_choice(f)
    print(f"Saved: Start DeepSeek.bat loads {f} (model-choice.txt).")
    return 0


def custom_help(m):
    if Q2:
        what = ("      (a split model carries its own Engram tables; one .gguf file needs the ds4 Q2 GGUF installed as well)\n"
                "    - or a folder of EXL3 experts (with its config.json), which also needs the ds4 Q2 GGUF\n")
    else:   # (1214: no ds4 Q2 GGUF to read Engram tables or dense layers from)
        what = "      (with its own Engram tables: a split model as Unsloth's)\n"
    print(f"""
  Your own model: make the folder {os.path.join(m, "custom")} and copy it there, then start again.
    - a GGUF of DeepSeek-V4.1-Flash-{CK["id"]} with all 384 experts: one .gguf file, or a split model's files together
{what}  Start DeepSeek.bat then offers it here, and the Setup card on the chat page lists it.  A file this engine cannot
  run is refused with the reason.
""")


def whole(m, f):
    """every shard of the split model file f is in the model folder and was checked (.ok)"""
    s = ckpt.SPLIT_RE.search(f)
    return bool(s) and all(os.path.exists(os.path.join(m, f"{f[:s.start()]}-{i:05d}-of-{s.group(2)}.gguf{e}"))
                           for i in range(1, int(s.group(2)) + 1) for e in ("", ".ok"))


def installed_unsloth(m):
    """[(quant, checkpoint id)] of the complete Unsloth quants in the model folder that can run as they are, of every
    checkpoint the menus offer.  A file no checkpoint's name claims is listed once."""
    out, seen = [], set()
    for c in menu_cks():
        for q, row in c["unsloth_q"].items():
            f = unsloth_first(m, q, c["id"])
            if f and f not in seen and whole(m, f) and (row[3] != "the default's" or base_of(m, c)):
                seen.add(f)
                out.append((q, c["id"]))
    return out


def first():
    """--first: no model yet.  Exit 0 = a model is chosen and there, 10 = the default (setup-ds41-models.bat gets it),
    11 = none: the user brings their own."""
    import setup_panel as SP
    m = models_dir()
    make_folder(m)
    ram = ram_gb()
    rec = SP.recommended(ram, CK["id"])
    # the active checkpoint's models (a fresh install: the table's default): the ds4 Q2 GGUF only where the checkpoint
    # has one (1214 has none; its UD-IQ3_XXS reads its own Engram tables)
    picks = [("default", DEFAULT[0], DEFAULT[1], DEFAULT[2], DEFAULT[3], "")] if Q2 else []
    here = sorted(installed_unsloth(m), key=lambda x: x[0] != rec)   # this PC's recommended quant first
    # a new copy of Delta on an old model folder: what is there comes first, and Enter takes it
    for q in [q for q in ("UD-IQ1_S", "UD-IQ1_M", "UD-IQ2_XXS", "UD-Q2_K_XL", "UD-IQ3_XXS") if q in UNSLOTH_Q and offered(q, CK["id"], ram)]:
        gb, tps, agr, eng = UNSLOTH_Q[q]
        # a model that reads the default's Engram tables needs the default as well: the disk column counts both
        picks.append((q, "Unsloth " + q + quant_tag(q, CK["id"]), gb + (DEFAULT[1] if eng == "the default's" else 0), tps, agr, ""))
    print(f"\n  Which model should this PC use?  DeepSeek V4.1 Flash {CK['id']}" + (f"  ({ram} GB of RAM)" if ram else ""))
    print("  Speeds are from an RTX 3090 (- = not measured on this checkpoint).  You can change this at any time with Choose Model.bat or the chat page.\n")
    if note := card_note(card_mib()):
        print(f"  {note}\n")
    print("       model                                     disk     writing tok/s at             agreement with")
    print("                                                          192 / 128 / 96 / 64 GB RAM   DeepSeek's API")
    best, new, going = 1, [], None
    for q, cid in here:
        _, tps, agr, _ = ck_files(cid)["unsloth_q"][q]
        new.append(((q, cid), f"Unsloth {q} [{cid}]", "-", tps, agr, "here"))
    picks = new + picks
    for i, (key, name, gb, tps, agr, is_here) in enumerate(picks, 1):
        if is_here:
            print(f"   {i}. {name:<39} {'':>4}      {tps:<28} {agr:<8}  <- already in your model folder, no download")
            continue
        is_rec = key == rec
        best = i if is_rec and not here else best
        going = i if key == LOW_RAM_PICK and finished_bytes(m, key, CK["id"]) else going
        part = 0 if key == "default" else finished_bytes(m, key, CK["id"]) / GB
        part = f"  <- partly there ({part:.0f} GB): the download goes on" if part >= 0.5 else ""
        print(f"   {i}. {name:<39} {gb:>4} GB   {tps:<28} {agr:<8}{'  <- recommended for this PC' if is_rec else ''}{part}")
    if going and not here and not finished_bytes(m, rec, CK["id"]):
        best = going   # a UD-IQ1_M download from before 2-bit was the pick here goes on with Enter, not a second one
    print(f"   {len(picks) + 1}. None: I will use my own model\n")
    if CK["id"] == "1214":
        print(AGREE_NOTE_1214 + ("\n" + Q3_NOTE_1214 if offered("UD-IQ3_XXS", "1214", ram) else "") + "\n")
    while True:
        try:
            a = input(f"  Number (1-{len(picks) + 1}), Enter = {best}: ").strip() or str(best)
        except EOFError:
            a = str(best)
        if a.isdigit() and 1 <= int(a) <= len(picks) + 1:
            break
        print("  Please type one of the numbers.")
    if int(a) == len(picks) + 1:
        for c in SP.custom_models(m):
            if c["ok"] and not c["needs_default"]:
                write_choice(c["id"])
                print(f"  Using your own model: {c['name']}")
                return 0
        custom_help(m)
        return 11
    key = picks[int(a) - 1][0]
    if isinstance(key, tuple):
        return get(*key)
    if key == "default":
        return 10
    rc = get(key)
    # exit 10 keeps first-start's default download going: this model reads the default's Engram tables
    return 10 if rc == 0 and UNSLOTH_Q[key][3] == "the default's" else rc


def card_note(mib) -> str:
    """what the speeds here (RTX 3090, 24 GB) mean for a card with `mib` MiB of VRAM: "" from 20 GB up or when it is unknown.
    12-30, a 12 GB RTX 3060 (PCIe x4) with 128 / 64 GB of RAM: 13.8 / 11.8 tok/s, 8,000 tokens in 33 / 39 s; a 3090 with the expert
    budget of a 16 GB card, 128 GB: 29; the 3090 itself 39 / 29.5"""
    if not mib or mib >= 20000:
        return ""
    if mib < 10000:
        return f"This graphics card has {mib / 1024:.0f} GB: the model will most likely not start on it."
    return (f"These speeds are from a 24 GB card.  Yours has {mib / 1024:.0f} GB: expect " +
            ("about three quarters of the writing speed, and slower long prompts." if mib >= 14000 else
             "a little over a third of the writing speed, and 30 to 40 seconds before the first word of 8,000 tokens."))


def card_mib():
    """the engine's card's VRAM in MiB: first-start's VRAM_MIB, else nvidia-smi's; None = unknown"""
    v = os.environ.get("VRAM_MIB", "").strip()
    if v.isdigit():
        return int(v)
    import setup_panel as SP
    return (SP.engine_card(SP.list_gpus()) or {}).get("mib")


AGREE_NOTE_1214 = ("  1214's agreement column is with exact routing (Most exact), against 1214's own answers.  The speed column is at\n"
                   "  the shipped setting, where UD-IQ2_XXS measured 92-93% and UD-IQ1_M about 91%.")
Q3_NOTE_1214 = ("  UD-IQ3_XXS (3-bit) has the best accuracy measured here: {} general, {} code + maths at the shipped setting,\n"
                "  where UD-IQ2_XXS has {} and {}.  It writes slower, and long prompts take longer: with 192 GB of RAM\n"
                "  {} for the first word.  UD-IQ2_XXS stays the recommended file.").format(*Q3_1214["agree"], *Q3_1214["iq2"], Q3_1214["first"])


def main():
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--get":
        return get(sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else None)
    if sys.argv[1:] == ["--first"]:
        return first()
    m = models_dir()
    if not os.path.isdir(m):
        sys.exit(f"No model folder at {m} yet - run Start DeepSeek.bat first: it sets up a model.")
    cks = menu_cks()
    multi = len(cks) > 1
    ids = [c["id"] for c in cks]
    rec_ck = DEFAULT_ID if DEFAULT_ID in ids else CK["id"]   # the recommendation is the default checkpoint's file

    def tag(c):   # the checkpoint on each row when the menu lists more than one
        return f" [{c['id']}]" if multi else ""

    bases = {c["id"]: base_of(m, c) for c in cks}
    base = bases.get(CK["id"])
    cur = current()
    now = cur if cur and os.path.exists(cur if os.path.isabs(cur) else os.path.join(m, cur)) else base
    ram = ram_gb()
    rec_q = pick_for(ram, rec_ck)
    print(f"Model folder: {m}" + (f"   (this PC: {ram} GB of RAM)" if ram else ""))
    print(f"Checkpoint now: DeepSeek V4.1 Flash {CK['id']}" +
          ("   (picking another checkpoint's model switches to that checkpoint)" if multi else "") + "\n")
    if note := card_note(card_mib()):
        print(f"{note}\n")
    print("     model                                     disk     writing tok/s at             agreement with")
    print("                                                        192 / 128 / 96 / 64 GB RAM   DeepSeek's API")
    menu, used = [], set()

    def row(kind, path, name, gb, tps, agr, note="", cid=None, rec=False):
        if kind == "use":
            if path in used:   # (a file no checkpoint's name claims is listed once)
                return
            used.add(path)
        menu.append((kind, path, cid or CK["id"]))
        mark = "  <- now" if kind == "use" and path == now else ""
        print(f"  {len(menu):>2}. {name:<39} {gb:>4} GB   {tps:<28} {agr:<8}{note}{mark}"
              f"{'  <- recommended for this PC' if rec else ''}")

    for c in cks:
        b, t = bases[c["id"]], tag(c)
        if b:
            row("use", b, DEFAULT[0] + t, *DEFAULT[1:], cid=c["id"])
        for f, (name, gb, tps, agr, _) in c["gsq"].items():
            if b and os.path.exists(os.path.join(m, f)):
                row("use", f, name + t, gb, tps, agr, "  (+ the ds4 Q2 file's Engram)", cid=c["id"])
        for q, (gb, tps, agr, eng) in c["unsloth_q"].items():
            p = unsloth_there(m, q, c["id"])
            if p:
                row("use", p, "Unsloth " + q + quant_tag(q, c["id"]) + t, gb, tps, agr, cid=c["id"],
                    rec=c["id"] == rec_ck and q == rec_q)
        for d, (name, gb, tps, agr, _) in c["exl3"].items():
            p = exl3_ready(m, d)
            if p and b:
                row("use", p, name + t, gb, tps, agr, "  (+ the ds4 Q2 file)", cid=c["id"])
    free = shutil.disk_usage(m).free

    def room(gb, have=0):   # what a build / download says when it would not fit (picking it is refused below)
        return "" if free + min(have, gb * GB) >= (gb + 5) * GB else f"  - too big for this drive ({free / GB:.0f} GB free)"

    for c in cks:
        b, t = bases[c["id"]], tag(c)
        gsq_todo = [(f, k) for f, k in c["gsq"].items() if not os.path.exists(os.path.join(m, f))]
        if gsq_todo and b:
            print("\n  Build (ISTA-DASLab's GSQ-RCO experts into a copy of the ds4 Q2 GGUF; 20-30 min at 100 MB/s):")
            for f, (name, gb, tps, agr, _) in gsq_todo:
                row("build", f, "build " + name + t, gb, tps, agr, room(gb), cid=c["id"])
        # (a quant that reads the ds4 Q2 GGUF's Engram tables - UD-IQ3_XXS, UD-IQ3_S - only where that file is installed)
        uns_todo = [q for q in c["unsloth_q"] if not unsloth_there(m, q, c["id"]) and offered(q, c["id"], ram)
                    and (b or c["unsloth_q"][q][3] != "the default's")]
        if uns_todo:
            print(f"\n  Download{' DeepSeek V4.1 Flash ' + c['label'] + ':' if multi else ''} Unsloth's GGUFs as they are, "
                  "SHA-256 checked; 100 MB/s = ~40-90 min:")
            for q in uns_todo:
                gb, tps, agr, eng = c["unsloth_q"][q]
                row("download", q, "download Unsloth " + q + quant_tag(q, c["id"]) + t, gb, tps, agr, f"  ({eng} Engram){room(gb, finished_bytes(m, q, c['id']))}",
                    cid=c["id"], rec=c["id"] == rec_ck and q == rec_q)
        x3_todo = [d for d in c["exl3"] if not exl3_ready(m, d)]
        if x3_todo and b:
            print("\n  Download EXL3 2.5 bpw (exllamav3's format on the ds4 Q2 GGUF's dense layers; 100 MB/s = ~30 min; 192 GB of RAM")
            print("  and an internal NVMe drive).  Unsloth UD-Q2_K_XL above agrees more AND writes faster - prefer it:")
            for d in x3_todo:
                name, gb, tps, agr, _ = c["exl3"][d]
                small = ram is not None and ram < EXL3_MIN_RAM_GB
                row("download", d, "download " + name.split(" (")[0] + t, gb, tps, agr,
                    ("  - needs ~192 GB of RAM" if small else "") + room(gb), cid=c["id"])
    if "1017" in ids:
        print(f"\n  {'1017: a' if multi else 'A'}greement: teacher-forced top-1 with DeepSeek's own model, general text, as shipped; exact routing for GSQ and")
        print(f"  EXL3 (code + maths in the README).  {'For 1017 ' if multi else ''}Unsloth UD-IQ2_XXS is the pick from 110 GB of RAM: 44 tok/s at 192 GB, ~42 at 128 GB,")
        print("  91.1% (94.5% on code + maths).  Below 110 GB Unsloth UD-IQ1_M is: there the 1-bit files run at route bias 0.10, and")
        print("  UD-IQ1_M agrees more than UD-IQ2_XXS (89.9 vs 87.8% at 64 GB) at its speed; UD-IQ1_S is faster (40 vs 35 tok/s).  Unsloth UD-Q2_K_XL is the quality pick (31 tok/s, 92.5% / 95.3%) - it agrees more than EXL3 2.5 bpw")
        print("  and writes ~25% faster; UD-IQ3_XXS is the most exact (28 tok/s, 92.7% / 95.9%).  (Measured on an RTX 3090.)")
    if "1214" in ids:
        print(f"\n  1214: UD-IQ2_XXS (2-bit) is the pick from {MIN_2BIT_GB} GB of RAM.  With 64 or 96 GB UD-IQ1_M (1-bit) is the faster choice:")
        print("  it writes about a sixth faster and agrees about 1-2 points less.  (Measured on an RTX 3090.)")
        if "1017" in ids:
            print("  1017's speeds below 192 GB are too high: they were measured with more pinned memory than")
            print("  such a PC gets.  With the right limit UD-IQ2_XXS writes ~42 tok/s at 128 GB.")
        print(AGREE_NOTE_1214)
        if offered("UD-IQ3_XXS", "1214", ram):
            print(Q3_NOTE_1214)
    print()
    if not menu:
        sys.exit("No model yet - run Start DeepSeek.bat first: it sets up a model.")
    import remove_model
    others = [(x["id"], remove_model.plan(m, x["id"], TABLE, UNSLOTH_Q_1017, GSQ_ALL, ROOT)) for x in cks if x["id"] != CK["id"]]
    other, files = next(((i, f) for i, f in others if f), (None, []))
    if files:
        print(f"   R. Remove {other}'s files ({sum(n for _, _, n in files) / GB:.0f} GB): it lists them and asks first\n")
    pick = input(f"Number to use (1-{len(menu)}){', R = remove' if files else ''}, Enter = keep the current one: ").strip()
    if files and pick.lower() == "r":
        model = ckpt.model_choice(root=ROOT) or (os.path.join(m, base) if base else "")
        return remove_model.run(m, CK["id"], other, files, remove_model.not_yet(CK["id"], TABLE, model, ROOT))
    if not pick:
        print("Nothing changed.")
        return 0
    if not pick.isdigit() or not 1 <= int(pick) <= len(menu):
        sys.exit(f"'{pick}' is not on the list - nothing changed.")
    kind, f, cid = menu[int(pick) - 1]
    c = next(x for x in cks if x["id"] == cid)
    b = bases[cid]
    if kind == "build":
        name, gb, _, _, build = c["gsq"][f]
        free = shutil.disk_usage(m).free
        if free < (gb + 5) * GB:
            sys.exit(f"Not enough space for {name}: it needs ~{gb + 5} GB free in {m}, there are {free / GB:.0f} GB.")
        print(f"Building {f} (~{gb} GB) - it can be stopped and started again from the beginning.")
        py = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
        r = subprocess.call([py if os.path.exists(py) else sys.executable,
                             os.path.join(ROOT, "tools", "v41", "gsq_stream_merge.py"),
                             "--ours", os.path.join(m, b), "--build", build, "--out", os.path.join(m, f)])
        if r != 0 or not os.path.exists(os.path.join(m, f)):
            sys.exit("The build stopped (above) - nothing changed.")
    elif kind == "download" and f in c["exl3"]:
        name, gb = c["exl3"][f][0], c["exl3"][f][1]
        free = shutil.disk_usage(m).free
        if free < (gb + 5) * GB:
            sys.exit(f"Not enough space for {name}: it needs ~{gb + 5} GB free in {m}, there are {free / GB:.0f} GB.")
        print(f"Downloading {name} (~{gb} GB) into {os.path.join(m, 'exl3', f)} - {RESUMES}.")
        download_exl3(m, f, c["exl3"][f])
        f = exl3_ready(m, f)
        if not f:
            sys.exit("The download finished but a shard is not checked - nothing changed.")
    elif kind == "download":
        gb = c["unsloth_q"][f][0]
        if c["unsloth_q"][f][3] == "the default's" and b is None:
            sys.exit(f"Unsloth {f} reads its Engram tables from the ds4 Q2 GGUF, which is not in {m}: "
                     "download the ds4 Q2 GGUF first - nothing changed.")
        short = space_missing(m, f, gb, 5, cid)
        if short:
            sys.exit(short)
        print(f"Downloading Unsloth {f} ({cid}, ~{gb} GB) into {os.path.join(m, 'unsloth', f)} - {RESUMES}.")
        download_unsloth(m, f, cid)
        f = unsloth_first(m, f, cid)
        if not f:
            sys.exit("The download finished but its first file is not there - nothing changed.")
    write_choice(f)
    print(f"Saved: Start DeepSeek.bat now loads {f} (in model-choice.txt).  Restart the server if it is running.")
    if cid != CK["id"]:
        print(f"That is checkpoint {cid}'s model: the launcher switches to {cid} with it (its drafter and other small files are"
              " set up at the next start).")
    return 0

if __name__ == "__main__":
    sys.exit(main())
