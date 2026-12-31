#!/usr/bin/env python3
"""hf_verify.py - check downloaded files against the SHA-256 the Hugging Face repo publishes for them, and mark each one
that matches with NAME.ok (setup-ds41-models.bat skips a file that has its .ok; v41_sidecar.py reads only marked shards).

    hf_verify.py --repo deepseek-ai/DeepSeek-V4.1-Flash-1017 --dir models\\engram model-00044-of-00048.safetensors ...

Exit 1 when a file is missing or differs (a damaged or partial download: delete it and run the setup again), 3 when the
repo's hashes could not be read (nothing was checked; the files may be fine).
"""
import argparse
import hashlib
import os
import sys
import time

from huggingface_hub import HfApi


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(64 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--revision", default=None, help="a commit / branch of the repo (default: main)")
    ap.add_argument("--expect", action="append", default=[], metavar="NAME=SIZE:SHA256",
                    help="what this version knows of a file (data/ds41/checkpoints.json): it counts, not the repo's answer")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    known = {n: v.split(":") for n, _, v in (x.rpartition("=") for x in a.expect)}
    # nothing to ask the repo about when every file is known
    for wait in (2, 5, 10, None) if set(a.files) - set(known) else ():
        try:
            info = HfApi().model_info(a.repo, revision=a.revision, files_metadata=True)
            break
        except Exception as e:   # noqa: BLE001 - offline, a rate limit, a proxy's page: huggingface_hub has many
            if wait is None:
                print(f"  NOT CHECKED: the SHA-256 that {a.repo} publishes could not be read ({type(e).__name__}: {e}).\n"
                      "  The downloaded files are kept.  Check the internet connection, then start again.")
                sys.exit(3)
            time.sleep(wait)
    want = {s.rfilename: (s.lfs.sha256 if getattr(s, "lfs", None) else None) for s in info.siblings} if set(a.files) - set(known) else {}
    want.update({n: v[1] for n, v in known.items()})
    bad = 0
    for name in a.files:
        path = os.path.join(a.dir, name)
        if os.path.exists(path + ".ok"):
            print(f"  ok (checked before)  {name}")
            continue
        if not os.path.exists(path):
            print(f"  MISSING  {path}")
            bad += 1
            continue
        if name in known and os.path.getsize(path) != int(known[name][0]):
            print(f"  DIFFERS  {name}: {os.path.getsize(path)} bytes, not {known[name][0]} - delete it and run the setup again")
            bad += 1
            continue
        if want.get(name) is None:
            print(f"  NO HASH  {name}: the repo publishes no SHA-256 for it")
            bad += 1
            continue
        t0 = time.time()
        got = sha256(path)
        if got != want[name]:
            print(f"  DIFFERS  {name}: {got[:12]} (the repo's: {want[name][:12]}) - delete it and run the setup again")
            bad += 1
            continue
        open(path + ".ok", "w", encoding="ascii").write(got + "\n")
        print(f"  ok  {name}  ({os.path.getsize(path) / 1e9:.1f} GB checked in {time.time() - t0:.0f} s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
