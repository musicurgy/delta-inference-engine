"""serve/picture_files.py - the encoded pictures on the drive: whose folder it is, and when it goes.

The image encoder hands a picture to the engine as a file, in the server's own folder `strata-vision-<8 characters>` in
the temp folder.  Ctrl+C removes that folder; a closed window, a crash or the Task Manager left it for good.  So a server holds a
lock in its folder (`claim`), removes the folder when its window is closed too (`on_window_close`), and at its start
removes folders of that name that are older than a day and that no running server holds (`sweep`).
"""
from __future__ import annotations

import os
import re
import secrets
import stat
import tempfile
import threading
import time
from pathlib import Path

NAME = re.compile(r"strata-vision-[a-z0-9_]{8}")        # tempfile.mkdtemp's names, nothing else
FILES = re.compile(r"[\w-]+\.(?:sve|img)|in-use")       # what a server puts there
LOCK = "in-use"
DAY_S = 24 * 3600


def _lock(f) -> bool:
    """The lock on an open file, or False when another process holds it.  It ends with the process, however that ends."""
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def claim(folder):
    """This server's hold on its folder: an open, locked file (closing it ends the hold).  None if it cannot be made."""
    try:
        f = open(Path(folder) / LOCK, "wb")
    except OSError:
        return None
    _lock(f)
    return f


def _plain(path, want) -> os.stat_result | None:
    """The entry itself, if it is a real folder / file (`want`): no link, no junction."""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    link = getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return st if want(st.st_mode) and not link else None


def _remove_old(folder: Path, now: float) -> int | None:
    """The bytes freed, or None: left as it is (too new, in use, a link, or something in it that is not ours)."""
    top = _plain(folder, stat.S_ISDIR)
    if top is None:
        return None
    newest, size, names = top.st_mtime, 0, sorted(os.listdir(folder))
    for n in names:
        st = _plain(folder / n, stat.S_ISREG)
        if st is None or not FILES.fullmatch(n):
            return None
        newest, size = max(newest, st.st_mtime), size + st.st_size
    if now - newest < DAY_S:
        return None
    if LOCK in names:
        with open(folder / LOCK, "r+b") as f:
            if not _lock(f):
                return None                             # its server runs
    # Windows does not rename a folder that an encoder (also one of an older version, without a lock) works in
    mine = folder.with_name("strata-vision-" + secrets.token_hex(4))
    os.rename(folder, mine)
    for n in names:
        os.unlink(mine / n)
    os.rmdir(mine)                                      # (only when empty)
    return size


def sweep(parent=None, now: float | None = None) -> int:
    """Remove the old folders directly in `parent` (the temp folder); how many went.  Never raises."""
    parent = Path(parent or tempfile.gettempdir())
    now = time.time() if now is None else now
    gone = freed = 0
    try:
        names = [n for n in os.listdir(parent) if NAME.fullmatch(n)]
    except OSError:
        return 0
    for n in names:
        try:
            size = _remove_old(parent / n, now)
        except OSError:                                 # in use, or not ours to remove
            continue
        if size is not None:
            gone, freed = gone + 1, freed + size
    if gone:
        print(f"[strata] pictures: removed {gone} old folder{'s' * (gone != 1)} of encoded pictures from the temp folder "
              f"({freed / 1048576:.0f} MiB)", flush=True)
    return gone


def sweep_soon() -> None:
    """sweep() beside the start: a slow drive does not hold the model back."""
    threading.Thread(target=sweep, name="strata-old-pictures", daemon=True).start()


_handler = None                                         # Windows calls it: it must stay alive


def on_window_close(clean) -> bool:
    """`clean()` once when the console window is closed, or at sign-out and shutdown: Windows ends the process right
    after, without Python's own way out.  It has about 5 seconds.  False elsewhere."""
    global _handler
    if os.name != "nt":
        return False
    import ctypes
    from ctypes import wintypes
    done = threading.Event()

    def closing(event):
        if event in (2, 5, 6) and not done.is_set():    # CTRL_CLOSE, CTRL_LOGOFF, CTRL_SHUTDOWN
            done.set()
            try:
                clean()
            except Exception:  # noqa: BLE001 - the process ends either way
                pass
        return False                                    # and on to the usual end

    kind = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.SetConsoleCtrlHandler.argtypes = (kind, wintypes.BOOL)
    _handler = kind(closing)
    return bool(k32.SetConsoleCtrlHandler(_handler, True))
