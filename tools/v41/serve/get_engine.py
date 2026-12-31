#!/usr/bin/env python3
r"""get_engine.py - download the prebuilt engine for this CPU from the project's GitHub Releases page, so no compiler,
CUDA Toolkit or Git is needed (first-start.bat offers it before building).

    get_engine.py            build-ds41-portable.zip (CPUs with AVX2), build-ds41-compat-avx.zip (AVX, no AVX2) or
                             build-ds41-compat.zip (older) -> unpacked into this folder under the same name
    get_engine.py --url      only prints where it would download from (exit 2 if it does not know)

Where from, first that is set: DS41_RELEASE_URL; the first line of tools/v41/serve/release-url.txt that is not a comment
or the placeholder; this clone's `origin` remote on GitHub (.../OWNER/REPO/releases/latest/download/).  The zip is
checked against the release's SHA256SUMS.txt before it is unpacked (a release without one - GitHub says "not found" -:
said, not checked).  When that file cannot be read for another reason, nothing is downloaded or changed.
The engine that is here stays until the new one is proven: the zip is unpacked beside it (<folder>.swap-new), its exe is
checked for this version's mark (cpu_level.ENGINE_MARK), then the two folders change places by renaming.
Exit 0 done, 1 failed (says why), 2 no release location known."""
import hashlib
import http.client
import os
import re
import shutil
import stat
import subprocess
import sys
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpu_level  # noqa: E402  (same folder)

ROOT = cpu_level.ROOT
URL_FILE = os.path.join(ROOT, "tools", "v41", "serve", "release-url.txt")


def release_base():
    v = os.environ.get("DS41_RELEASE_URL", "").strip()
    if v:
        return v.rstrip("/") + "/"
    try:
        with open(URL_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "OWNER/REPO" not in line:
                    return line.rstrip("/") + "/"
    except OSError:
        pass
    try:
        r = subprocess.run(["git", "-C", ROOT, "remote", "get-url", "origin"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=10, errors="replace")
        m = re.match(r"(?:https://github\.com/|git@github\.com:)([\w.-]+)/([\w.-]+?)(?:\.git)?/?$", r.stdout.strip())
        if r.returncode == 0 and m:
            return f"https://github.com/{m.group(1)}/{m.group(2)}/releases/latest/download/"
    except (OSError, subprocess.SubprocessError):
        pass
    return None


class ChecksumsUnread(Exception):
    """the release's SHA256SUMS.txt is there, or may be, but the zip's line could not be read"""


def checksum_text(raw):
    """a SHA256SUMS.txt's text: UTF-8, or UTF-16 as Windows PowerShell's `>` writes it, with or without a byte order mark"""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", "replace")
    if b"\0" in raw[:2]:                                     # (hex digits: the zero byte's place says the order)
        return raw.decode("utf-16-be" if raw[0] == 0 else "utf-16-le", "replace")
    return raw.decode("utf-8-sig", "replace")


def published_sha256(base, name):
    """the zip's SHA-256 from the release's SHA256SUMS.txt ("<hex> *<name>" lines, "./" before the name too), or None when the release has no such
    file (0.9 had none: "not found", nothing else).  Anything else is tried again, then ChecksumsUnread"""
    req = urllib.request.Request(base + "SHA256SUMS.txt", headers={"User-Agent": "ds41-first-start"})
    for wait in (2, 5, 10, None):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                text = checksum_text(r.read(1 << 16))
            for line in text.splitlines():
                parts = line.split()
                if len(parts) == 2 and re.sub(r"^\**(?:\./)?", "", parts[1]) == name and re.fullmatch(r"[0-9a-fA-F]{64}", parts[0]):
                    return parts[0].lower()
            why = f"it has no line for {name}"
        except (OSError, http.client.HTTPException) as e:                # (URLError and HTTPError are OSErrors)
            if getattr(e, "code", None) == 404 or isinstance(getattr(e, "reason", None), FileNotFoundError):
                return None
            why = str(e) or type(e).__name__
        if wait is None:
            raise ChecksumsUnread(why)
        time.sleep(wait)


def download(url, dst):
    """the file at url into dst; returns its SHA-256"""
    req = urllib.request.Request(url, headers={"User-Agent": "ds41-first-start"})
    h = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got, t0, last = 0, time.time(), 0.0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            h.update(b)
            got += len(b)
            if time.time() - last > 2:
                last = time.time()
                pct = f"{100 * got / total:5.1f}%" if total else ""
                print(f"\r  {got / 1e6:8.0f} MB {pct}  {got / 1e6 / max(1e-3, last - t0):6.1f} MB/s", end="", flush=True)
    print()
    if total and got != total:
        raise OSError(f"the download stopped at {got} of {total} bytes")
    return h.hexdigest()


def rename(src, dst):
    """os.rename, tried again for a few seconds: a virus scanner still reading freshly unpacked files blocks it"""
    for wait in (0.5, 1, 2, None):
        try:
            return os.rename(src, dst)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)


def swap_paths(folder):
    """(the engine folder, the new one's place while it is unpacked, the old one's place during the swap)"""
    dst = os.path.join(ROOT, folder)
    return dst, dst + ".swap-new", dst + ".swap-old"


def remove(d):
    """delete the folder; what cannot be deleted (in use) stays.  Read-only files too: a leftover of one would be in the way
    of every later swap"""
    shutil.rmtree(d, ignore_errors=True)
    if os.path.isdir(d):
        for p, _, files in os.walk(d):
            for f in files:
                try:
                    os.chmod(os.path.join(p, f), stat.S_IWRITE)
                except OSError:
                    pass
        shutil.rmtree(d, ignore_errors=True)


def recover(folder):
    """put right what a stop (power, a closed window) in the middle of an earlier swap left: the old engine goes back when
    no engine is in its place"""
    dst, new, old = swap_paths(folder)
    if os.path.isdir(old) and not os.path.exists(dst):
        rename(old, dst)
    for d in (new, old):
        remove(d)


def swap_in(z, folder):
    """unpack the checked zip beside the old engine, check the new exe, then swap.  Raises (BadZipFile, OSError) with the
    old engine in its place."""
    dst, new, old = swap_paths(folder)
    try:
        z.extractall(new)
        if not cpu_level.up_to_date(os.path.join(new, folder)):
            raise zipfile.BadZipFile("its engine is not the one this version of the scripts needs (an older release, or a "
                                     "virus scanner removed ds41_generate.exe)")
        had = os.path.exists(dst)
        if had:
            rename(dst, old)
        try:
            rename(os.path.join(new, folder), dst)
        except OSError:
            if had:
                rename(old, dst)
            raise
    finally:
        remove(new)
    # a running engine does not keep its folder from being renamed, only its own files from being deleted: the new one
    # is in place, and what is left of the old one goes at the next update (recover)
    remove(old)
    if os.path.isdir(old):
        print(f"  the old engine is still in use: close DeepSeek's window, then you can delete {old}")


def main():
    base = release_base()
    if base is None:
        print("No release location known (no GitHub 'origin' remote, no tools\\v41\\serve\\release-url.txt).")
        return 2
    name = cpu_level.release_zip()
    folder = name[:-4]
    url = base + name
    if sys.argv[1:] == ["--url"]:
        print(url)
        return 0
    tmp = os.path.join(ROOT, name + ".part")
    try:
        recover(folder)
    except OSError as e:
        print(f"  the engine folder cannot be changed ({e}): close DeepSeek's window, then start again.")
        return 1
    print(f"Downloading the prebuilt engine: {url}")
    try:
        want = published_sha256(base, name)
    except ChecksumsUnread as e:
        print(f"  the release's checksums (SHA256SUMS.txt) could not be read: {e}\n"
              "  Without them the download cannot be checked, so nothing was downloaded or replaced.  Check the internet\n"
              "  connection, then start again.")
        return 1
    try:
        got = download(url, tmp)
    except (OSError, http.client.HTTPException) as e:
        code = getattr(e, "code", None)
        print(f"  failed: {e}" + ("  (no such file on the Releases page yet)" if code == 404 else ""))
        if os.path.exists(tmp):
            os.remove(tmp)
        return 1
    try:
        if want is None:
            print("  (the release publishes no SHA256SUMS.txt: not checked)")
        elif got != want:
            raise zipfile.BadZipFile(f"its SHA-256 {got[:16]}... is not the release's {want[:16]}... (SHA256SUMS.txt)")
        else:
            print("  SHA-256 checked against the release's SHA256SUMS.txt")
        with zipfile.ZipFile(tmp) as z:
            bad = z.testzip()
            if bad is not None:
                raise zipfile.BadZipFile(f"damaged member {bad}")
            names = z.namelist()
            if f"{folder}/ds41_generate.exe" not in names:
                raise zipfile.BadZipFile(f"no {folder}/ds41_generate.exe in it")
            for n in names:   # only plain files inside that one folder
                if not n.startswith(folder + "/") or ".." in n.split("/") or ":" in n or n.startswith("/"):
                    raise zipfile.BadZipFile(f"unexpected entry {n!r}")
            swap_in(z, folder)
    except zipfile.BadZipFile as e:
        print(f"  the downloaded file is not a usable engine zip: {e}")
        return 1
    except OSError as e:   # a full drive, or a program has a file of the old engine's folder open
        print(f"  the new engine could not be put in place: {e}\n"
              "  Nothing was replaced.  Close DeepSeek's window if it is open, check the free space, then start again.")
        return 1
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f"  unpacked into {folder}\\")
    return 0


if __name__ == "__main__":
    sys.exit(main())
