#!/usr/bin/env python3
r"""make_release.py - the prebuilt-engine zips for the GitHub Releases page (first-start.bat downloads them).

    make_release.py [OUT_DIR]     (default: dist\)

Zips build-ds41-portable\, build-ds41-compat-avx\ and build-ds41-compat\ (build-ds41.bat portable / compat-avx /
compat) - only what the engine needs, by a fixed list (PROGRAMS, the CUDA runtime's DLL_KINDS, cpu-level.txt): test
programs and anything else that lies in a build folder stay out.  A folder that is not there is skipped; one that lacks
a file of the list stops the run before any zip is made.  Under the folder's name, plus the license texts the binaries
carry (LICENSE.txt: this project's MIT license; THIRD-PARTY-NOTICES.txt: those of ggml, Basalt, Project Maya, exllamav3
and ds4, and NVIDIA's CUDA runtime DLLs) and the drafter's importance matrix (tools/v41/serve/drafter-imatrix.bin, read by
setup-ds41-models.bat beside v41_sidecar_requant.exe) - and prints each zip's size and SHA-256.  Upload all three to a release; get_engine.py
takes them from .../releases/latest/download/."""
import hashlib
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMATRIX = "drafter-imatrix.bin"   # tools/v41/serve/, packed beside the exe (dspark_think_blocks.py imatrix, 11-07)
FOLDERS = ("build-ds41-portable", "build-ds41-compat-avx", "build-ds41-compat")
# build-ds41.bat's targets, and the DLL kinds it copies beside them (exactly one version of each)
PROGRAMS = ("ds41_generate.exe", "ds41_helper.exe", "v41_sidecar_requant.exe", "ds41_engram_hot.exe")
DLL_KINDS = ("cudart64_", "cublas64_", "cublasLt64_")
NVIDIA_NOTE = ("cudart64_*.dll, cublas64_*.dll, cublasLt64_*.dll: NVIDIA CUDA runtime libraries, Copyright NVIDIA\n"
               "Corporation, redistributed unmodified under the NVIDIA CUDA Toolkit End User License Agreement\n"
               "(https://docs.nvidia.com/cuda/eula/).\n")

# parts of ggml, and of this engine, whose files name further authors; all under the MIT license's text above
GGML_PARTS = ("The same MIT license covers these parts, with their own copyright lines:\n"
              "- ggml's matrix kernels from llamafile: Copyright 2024 Mozilla Foundation\n"
              "- ggml's YaRN position code (https://github.com/jquesnelle/yarn): Copyright (c) 2023 Jeffrey Quesnelle and\n"
              "  Bowen Peng\n"
              "- the PTQ1_0 dot product from llama-tq (https://github.com/LL4nc33/llama-tq): Copyright (c) 2023-2026 The\n"
              "  ggml authors\n")


def notices():
    """(LICENSE.txt, THIRD-PARTY-NOTICES.txt) texts for the zips, with Windows line endings"""
    def read(*parts):
        with open(os.path.join(ROOT, *parts), encoding="utf-8") as f:
            return f.read().replace("\r\n", "\n")
    ggml = os.path.join("third_party", "llama.cpp", "LICENSE")
    if not os.path.exists(os.path.join(ROOT, ggml)):
        ggml = os.path.join("third_party", "ggml", "LICENSE")
    third = ("The engine (ds41_generate.exe and the tools beside it) is built with ggml / llama.cpp:\n\n"
             + read(ggml).rstrip("\n") + "\n\n" + GGML_PARTS + "\n"
             + "Two expert kernels (STRATA_DOWN72, STRATA_GU2) follow Basalt (https://github.com/jesdga95/basalt):\n\n"
             + read("third_party", "basalt", "LICENSE").rstrip("\n") + "\n\n"
             + "The EXL3 expert kernels are ported from Project Maya (https://github.com/mw00/project-maya):\n\n"
             + read("third_party", "project-maya", "LICENSE").rstrip("\n") + "\n\n"
             + "whose kernels follow exllamav3 (https://github.com/turboderp-org/exllamav3):\n\n"
             + read("third_party", "exllamav3", "LICENSE").rstrip("\n") + "\n\n"
             + "Some server fixes and parts of the drive reads follow ds4 (https://github.com/antirez/ds4):\n\n"
             + read("third_party", "ds4", "LICENSE").rstrip("\n") + "\n\n" + NVIDIA_NOTE)
    return read("LICENSE").replace("\n", "\r\n"), third.replace("\n", "\r\n")


def contents(src):
    """(the files of build folder `src` that go into its zip, what is wrong with it): the fixed list only"""
    there = {f.lower(): f for f in os.listdir(src) if os.path.isfile(os.path.join(src, f))}
    files, wrong = [], []
    for name in (*PROGRAMS, "cpu-level.txt"):
        if name in there:
            files.append(there[name])
        else:
            wrong.append(f"{name} is missing")
    for kind in DLL_KINDS:
        found = sorted(f for low, f in there.items() if re.fullmatch(re.escape(kind.lower()) + r"\d+\.dll", low))
        files += found
        if not found:
            wrong.append(f"{kind}<version>.dll is missing")
        elif len(found) > 1:
            wrong.append(f"more than one {kind}<version>.dll: {', '.join(found)}")
    return sorted(files), wrong


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "dist")
    plan, stop = [], False
    for folder in FOLDERS:                             # every folder is checked before the first zip is written
        src = os.path.join(ROOT, folder)
        how = f"build-ds41.bat {folder[len('build-ds41-'):]}"
        if not os.path.isdir(src):
            print(f"skip {folder}: not built (build it with {how})")
            continue
        files, wrong = contents(src)
        for w in wrong:
            print(f"STOP {folder}: {w} (build it again with {how})", file=sys.stderr)
        stop = stop or bool(wrong)
        plan.append((folder, src, files))
    if stop:
        print("No zip was made.", file=sys.stderr)
        return 1
    os.makedirs(out, exist_ok=True)
    made = 0
    lic, third = notices()
    for folder, src, files in plan:
        zpath = os.path.join(out, folder + ".zip")
        with zipfile.ZipFile(zpath + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for f in files:
                z.write(os.path.join(src, f), f"{folder}/{f}")
            # the drafter's importance matrix, beside v41_sidecar_requant.exe: setup-ds41-models.bat quantizes the drafter's
            # experts with it (0.94: +0.6% accepted drafts vs uniform weights at the same size)
            z.write(os.path.join(ROOT, "tools", "v41", "serve", IMATRIX), f"{folder}/{IMATRIX}")
            z.writestr(f"{folder}/LICENSE.txt", lic)
            z.writestr(f"{folder}/THIRD-PARTY-NOTICES.txt", third)
        os.replace(zpath + ".part", zpath)
        h = hashlib.sha256()
        with open(zpath, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        print(f"{zpath}: {os.path.getsize(zpath) / 1e6:.0f} MB, {len(files) + 3} files, sha256 {h.hexdigest()}")
        made += 1
    return 0 if made else 1


if __name__ == "__main__":
    sys.exit(main())
