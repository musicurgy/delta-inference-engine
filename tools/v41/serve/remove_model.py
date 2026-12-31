"""remove_model.py - "Remove the other model's files" in Choose Model (pick_model.py): the files of the checkpoint that is
not in use (1017's after a switch to 1214, or the other way round), listed with their sizes and deleted after a typed yes.

Only files the checkpoint table (data/ds41/checkpoints.json) names for that checkpoint count: its ds4 Q2 GGUF (or an old
install's slim copy and Engram shards), Unsloth shards, GSQ builds, EXL3 shards, drafter, vision file and Engram hot set, each
with its .ok / .ckpt.json.  Never: a file whose stamp or name says another checkpoint, one that another row names too, one the
last start or a DS41_* / STRATA_* setting uses, one that lies outside the model folder through a link, and anything else
in the folder (custom\\, tokenizer\\, speech\\, DeepSeek's small files, cut-off downloads)."""
import json
import os
import re

import ckpt   # (tools/v41 is on sys.path: pick_model.py)

SIDECARS = (".ok", ckpt.STAMP_SUFFIX)
GB = 1e9


def _named(m, r, quants, gsq):
    """[(path relative to the model folder, what tells its checkpoint: a relative path)] row `r` names, there or not"""
    mo, de = r.get("models") or {}, r.get("derived") or {}
    q2 = mo.get("ds4_q2") or {}
    out = [(f, f) for f in (q2.get("file"), q2.get("slim"), de.get("drafter_source"), de.get("drafter_uniform"),
                            de.get("drafter"), de.get("vision"), de.get("engram_hot")) if f]
    if (mo.get("gsq") or {}).get("repo"):
        out += [(f, f) for f in gsq]

    def files(d, rx):   # the files of folder d the pattern names, a file whose .ok alone is left included
        p = os.path.join(m, d)
        names = {re.sub(r"(\.ok|\.ckpt\.json)$", "", f) for f in os.listdir(p)} if os.path.isdir(p) else ()
        return [f"{d}/{f}" for f in sorted(names) if re.fullmatch(rx, f)]
    if mo.get("unsloth"):
        for q in quants:
            out += [(f, f) for f in files(f"unsloth/{q}", rf"DeepSeek-V4\.1-Flash-{r['id']}-{re.escape(q)}-\d{{5}}-of-\d{{5}}\.gguf")]
    for d in mo.get("exl3") or {}:
        out += [(f, f"exl3/{d}") for f in files(f"exl3/{d}", r".+\.safetensors|config\.json")]
    # an install from before 2026-10-27: DeepSeek's Engram shards beside the slim copy (without it: not known whose)
    if q2.get("slim") and de.get("engram_dir") and os.path.exists(os.path.join(m, q2["slim"])):
        out += [(f"{de['engram_dir']}/{s}", q2["slim"]) for s in (r.get("deepseek") or {}).get("engram_shards_hint") or ()]
    return out


def _real(p):
    return os.path.normcase(os.path.realpath(p))


def _under(p, d):
    """is path `p` the file or folder `d`, or inside it?  (both from _real)"""
    return p == d or p.startswith(d.rstrip(os.sep) + os.sep)


def _settings_paths(root, env):
    """the files and folders the last start's config and the DS41_* / STRATA_* settings name"""
    vals = [v for k, v in env.items() if k.startswith(("DS41_", "STRATA_")) and k not in ("DS41_MODELS", "DS41_MODELS_W")]

    def walk(v):
        if isinstance(v, str):
            vals.append(v)
        elif isinstance(v, (list, dict)):
            for x in v.values() if isinstance(v, dict) else v:
                walk(x)
    try:
        with open(os.path.join(root, "tools", "v41", "serve", "local", "ds41-windows.json"), encoding="utf-8") as f:
            walk(json.load(f))
    except (OSError, ValueError):
        pass
    parts = {p.strip().strip('"') for v in vals for p in v.split(";")}
    return {_real(p) for p in parts if os.path.isabs(p) and os.path.exists(p)}


def plan(m, cid, table, quants, gsq, root, env=None):
    """[(relative path, [the paths to delete: the file, its .ok, its stamp], bytes)] of checkpoint `cid` in the model
    folder `m`"""
    env = os.environ if env is None else env
    rows = {c: {**r, "id": c} for c, r in table["checkpoints"].items()}
    shared = {f for c, r in rows.items() if c != cid for f, _ in _named(m, r, quants, gsq)}
    top = _real(m)
    used = [u for u in _settings_paths(root, env) if not _under(top, u)]   # (not the project folder models\ may lie in)
    out = []
    for f, tell in _named(m, rows[cid], quants, gsq):
        p = os.path.join(m, *f.split("/"))
        there = [x for x in [p] + [p + s for s in SIDECARS] if os.path.isfile(x)]
        if not there or f in shared:
            continue
        try:
            if ckpt.which(os.path.join(m, *tell.split("/")), table, meta=False)[0] != cid:
                continue
        except Exception:   # noqa: BLE001  (an unreadable stamp: not known whose)
            continue
        if not all(_under(_real(x), top) for x in there):
            continue
        if any(_under(x, u) for x in (_real(p), _real(ckpt.first_shard(p))) for u in used):
            continue
        out.append((f, there, sum(os.path.getsize(x) for x in there)))
    return out


def not_yet(cid, table, model, root):
    """why the other checkpoint's files must stay for now, or None: the model in use (`model`, a path) has to be there, be
    checkpoint `cid`'s, and have started: ds41_local.py's model-key.json names the last start's model, and the server's
    load time, written once a model has loaded, carries the same key (0.94 left one without a key: it proves nothing)"""
    sp = ckpt.SPLIT_RE.search(model or "")
    parts = [model[:sp.start()] + f"-{i:05d}-of-{sp.group(2)}.gguf" for i in range(1, int(sp.group(2)) + 1)] if sp else [model]
    if not model or not all(os.path.exists(p) for p in parts):
        return "the model in use is not complete in the model folder"
    if ckpt.which(model, table)[0] != cid:
        return "it is not known which checkpoint the model in use is"
    local = os.path.join(root, "tools", "v41", "serve", "local")
    try:
        with open(os.path.join(local, "model-key.json"), encoding="utf-8") as f:
            begun = json.load(f)
        with open(os.path.join(local, "ds41-windows.last-start.json"), encoding="utf-8") as f:
            loaded = json.load(f).get("model")
        started = bool(loaded) and loaded == (begun.get("load_key") or begun.get("model_key")) and begun.get("checkpoint") == cid
        # (an EXL3 choice is a folder: its experts go with another file)
        started = started and (os.path.isdir(model) or begun.get("model") == os.path.basename(model))
    except (OSError, ValueError, AttributeError):
        started = False
    if not started:
        return f"{cid} has not started on this PC yet with the model in use: start DeepSeek and ask it something first"
    return None


def in_use(path):
    """does a program have the file open?  (Windows: it cannot be opened alone)"""
    if os.name != "nt":
        return False
    import ctypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong,
                              ctypes.c_void_p]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k.CreateFileW(os.path.abspath(path), 0x80000000, 0, None, 3, 0, None)   # GENERIC_READ, no sharing, OPEN_EXISTING
    if h in (None, ctypes.c_void_p(-1).value):
        return True
    k.CloseHandle(h)
    return False


def run(m, cid, other, files, why):
    """list `files` (plan) of checkpoint `other`, ask, delete.  -> the exit code"""
    if why:
        print(f"\n{other}'s files stay for now: {why}.")
        return 1
    busy = [f for f, there, _ in files if in_use(there[0])]
    if busy:
        print(f"\nA program has {busy[0]} open: close DeepSeek's window first.  Nothing was deleted.")
        return 1
    print(f"\nThese are {other}'s files in {m} ({cid} is in use and does not need them):\n")
    for f, there, n in files:
        side = [s for s in SIDECARS if os.path.join(m, *f.split("/")) + s in there]
        print(f"  {n / GB:>8.2f} GB   {f}{'  (+ its ' + ', '.join(side) + ')' if side else ''}")
    total = sum(n for _, _, n in files)
    print(f"  {total / GB:>8.2f} GB   in all.  They are deleted for good, not moved to the Recycle Bin.\n")
    print(f"To use {other} again later, Choose Model.bat downloads (or builds) them again.  Everything else in the folder stays.")
    own = os.path.join(m, "custom")
    if any("/" not in f and "-Q2.gguf" in f for f, _, _ in files) and os.path.isdir(own) and os.listdir(own):
        print("A model of your own in custom\\ that reads the ds4 Q2 GGUF stops working without it.")
    try:
        yes = input("Type yes to delete them, Enter = keep them: ").strip().lower() == "yes"
    except EOFError:
        yes = False
    if not yes:
        print("Nothing was deleted.")
        return 0
    freed, failed = 0, 0
    for f, there, n in files:   # the file before its .ok: one that cannot be deleted keeps it
        try:
            for x in there:
                os.remove(x)
            freed += n
        except OSError as e:
            failed += 1
            print(f"  could not delete {f}: {e}")
    print(f"Deleted: {freed / GB:.1f} GB are free again." + (f"  {failed} files are still there (above)." if failed else ""))
    return 1 if failed else 0
