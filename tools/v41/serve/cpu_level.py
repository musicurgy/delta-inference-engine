#!/usr/bin/env python3
r"""cpu_level.py - which engine build can run on this CPU.

    cpu_level.py                 prints this CPU's level: avx512, avx2, avx or sse
    cpu_level.py --pick-build    prints the engine build folder to use (exit 1 with an explanation if none fits)
    cpu_level.py --check         the same, silent when one fits
    cpu_level.py --release-zip   the prebuilt engine's file name for this CPU (build-ds41-portable / -compat-avx /
                                 -compat .zip)

The engine comes in four builds (build-ds41.bat): this PC's own (build-ds41\, built for the CPU it was built on),
the portable one (build-ds41-portable\, any CPU with AVX2: Intel 2013+ Haswell, every AMD Ryzen), one for CPUs with
AVX but not AVX2 (build-ds41-compat-avx\: Sandy / Ivy Bridge) and one for the oldest (build-ds41-compat\, any x86-64
CPU with SSE4.2: Intel 2008+; slower).  Each records the level it needs
in cpu-level.txt; a build without one is taken as this PC's own (older builds) or as its folder's floor.  An AVX2 build
on a CPU without AVX2 stops at its first AVX2 instruction (Windows: "illegal instruction", exit code 0xC000001D).
A build older than these scripts (one without ENGINE_MARK, the usual case after an update) is skipped as out of
date, so the first start offers the new one.  So is a build from before 0.92 where the project or
model folder's path has a letter outside A-Z (a user name with an accent, Cyrillic, Chinese ...): it opens none of its
files there."""
import ctypes
import mmap
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RANK = {"sse": 0, "avx": 1, "avx2": 2, "avx512": 3}
# folder -> the level it needs when it has no cpu-level.txt
BUILDS = [("build-ds41", None), ("build-ds41-portable", "avx2"), ("build-ds41-compat-avx", "avx"),
          ("build-ds41-compat", "sse")]
# text only the 1.0 engine contains: its start-up line for the light-expert skip (STRATA_EXPERTS_SKIP_W, ds41_generate.cpp),
# so an update from 0.95.x gets the 1.0 engine (expert skip, fused prompt kernels, drafter loaded in the background) and
# not just the new scripts.  Earlier marks: 0.95.1 its line for the cache seeded at start ("experts in VRAM at start"),
# 0.95 the --prompt-margin line (an engine without it stops at that option), 0.95's pre-release builds
# STRATA_X3's stats line ("dense graph launches/pass"), 0.94 bounded replay's start-up line, 0.93 the Q5_K Engram
# reader's message.  An older engine counts as out of date and is replaced, so an update gets the engine the launcher
# needs.
ENGINE_MARK = b"(STRATA_EXPERTS_SKIP_W, "
# text only an engine built with utf8.manifest contains: it opens paths with any letter; older ones only plain A-Z
# ones ("cannot open C:/Users/Jos?/..."), so they count as out of date where the project or model folder needs it
UTF8_MARK = b"activeCodePage"


def plain_paths():
    """are the project folder and the model folder (DS41_MODELS, set by ds41-paths.bat) plain ASCII?"""
    return all(p.isascii() for p in (ROOT, os.environ.get("DS41_MODELS", "")))


def level():
    """this CPU's level from the OS (no AVX instruction is run to find out); DS41_CPU_LEVEL overrides it (tests)"""
    forced = os.environ.get("DS41_CPU_LEVEL", "")
    if forced in RANK:
        return forced
    if os.name == "nt":
        k = ctypes.windll.kernel32
        # PF_AVX512F_INSTRUCTIONS_AVAILABLE 41, PF_AVX2_INSTRUCTIONS_AVAILABLE 40, PF_AVX_INSTRUCTIONS_AVAILABLE 39: true
        # only when the OS also saves the wider registers.  The engine's AVX2 code also uses FMA and F16C, which every
        # AVX2 CPU has.
        if k.IsProcessorFeaturePresent(41):
            return "avx512"
        if k.IsProcessorFeaturePresent(40):
            return "avx2"
        return "avx" if k.IsProcessorFeaturePresent(39) else "sse"
    flags = set()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("flags"):
                    flags = set(line.split(":", 1)[1].split())
                    break
    except OSError:
        return "avx2"   # unknown: assume the common case
    if "avx512f" in flags:
        return "avx512"
    if {"avx2", "fma", "f16c"} <= flags:
        return "avx2"
    return "avx" if "avx" in flags else "sse"


def needs(folder, floor):
    """the level a build folder needs, or None if it has no engine"""
    d = os.path.join(ROOT, folder)
    if not os.path.exists(os.path.join(d, "ds41_generate.exe")) and not os.path.exists(os.path.join(d, "ds41_generate")):
        return None
    try:
        with open(os.path.join(d, "cpu-level.txt"), encoding="utf-8") as f:
            v = f.read().strip()
        if v in RANK:
            return v
    except OSError:
        pass
    return floor or "sse"


def up_to_date(folder):
    """does the build's engine read the Engram tables from the model GGUF (this version's model layout), and open this
    install's paths?"""
    exe = os.path.join(ROOT, folder, "ds41_generate.exe")
    if not os.path.exists(exe):
        exe = exe[:-4]
    try:
        with open(exe, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            return mm.find(ENGINE_MARK) >= 0 and (os.name != "nt" or plain_paths() or mm.find(UTF8_MARK) >= 0)
    except (OSError, ValueError):
        return False


def ram_gb():
    """the installed RAM in GiB, rounded (0 when it cannot be read)"""
    if os.name != "nt":
        try:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
        except (ValueError, OSError):
            return 0

    class MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                   [(n, ctypes.c_ulonglong) for n in ("total", "avail", "tpf", "apf", "tv", "av", "aev")]
    m = MemStatus()
    m.dwLength = ctypes.sizeof(MemStatus)
    return round(m.total / 2**30) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else 0


def release_zip():
    """the prebuilt engine for this CPU on the Releases page"""
    r = RANK[level()]
    if r >= RANK["avx2"]:
        return "build-ds41-portable.zip"
    return "build-ds41-compat-avx.zip" if r >= RANK["avx"] else "build-ds41-compat.zip"


def pick_build():
    """(folder, None) of the first build this CPU can run, or (None, why)"""
    cpu = level()
    found, old = [], []
    for folder, floor in BUILDS:
        n = needs(folder, floor)
        if n is None:
            continue
        if not up_to_date(folder):
            old.append(folder)
            continue
        found.append(f"{folder} (needs {n})")
        if RANK[cpu] >= RANK[n]:
            return folder, None
    if not found and old:
        if not plain_paths():
            return None, (f"the engine in {', '.join(old)} is from an older version of this project (it cannot open files "
                          "in a folder whose path has letters outside A-Z, like this one's): it needs the new one.")
        # 0.94 (S9): the usual case is an update (the scripts are new, the engine is the old version's); the reason given
        # before ("it cannot read the Engram tables") was wrong for every engine since 2026-10-27
        return None, (f"the engine in {', '.join(old)} is older than this version of the scripts (an update):\n"
                      "the new engine replaces it.")
    if not found:
        return None, "No engine in this folder yet (normal on the first start):"
    return None, (f"this CPU supports {cpu.upper()} only, and the engine builds here need more: {', '.join(found)}.\n"
                  f"Use the build for this CPU: put the {release_zip()[:-4]} folder from the Releases page here, or run\n"
                  f"build-ds41.bat (it builds for this CPU).")


def main():
    a = sys.argv[1:]
    if a in (["--pick-build"], ["--check"]):
        folder, why = pick_build()
        if folder is None:
            print(why)
            return 1
        if a == ["--pick-build"]:
            print(folder)
        return 0
    if a == ["--release-zip"]:
        print(release_zip())
        return 0
    if a == ["--ram-gb"]:   # first-start's note when the PC has less RAM than the README asks for
        print(ram_gb())
        return 0
    print(level())
    return 0


if __name__ == "__main__":
    sys.exit(main())
