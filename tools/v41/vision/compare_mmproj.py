"""compare_mmproj.py A.gguf B.gguf - compare two vision GGUFs (mmproj or sidecar) tensor by tensor.

Prints the metadata keys that differ, then per tensor: same name / shape / type / bytes, and for tensors whose bytes
differ the relative L2 difference and cosine (BF16 / F16 / F32 only).  Exit 0 when every tensor's bytes are equal
(only metadata differs), 1 otherwise.  Reads headers with ds41_vision.read_gguf_header; nothing is loaded whole.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ds41_vision import dequantize, ggml_nbytes, read_gguf_header  # noqa: E402


def tensor_bytes(path, data_start, off, n):
    with open(path, "rb") as f:
        f.seek(data_start + off)
        return f.read(n)


def main(a, b):
    ka, ta, da = read_gguf_header(a)
    kb, tb, db = read_gguf_header(b)
    print(f"A {a}: {len(ta)} tensors, {len(ka)} keys\nB {b}: {len(tb)} tensors, {len(kb)} keys")
    for k in sorted(set(ka) | set(kb)):
        va, vb = ka.get(k, "<missing>"), kb.get(k, "<missing>")
        if va != vb:
            print(f"  meta {k}: A={str(va)[:100]!r}  B={str(vb)[:100]!r}")
    ma = {n: (s, t, o) for n, s, t, o in ta}
    mb = {n: (s, t, o) for n, s, t, o in tb}
    only_a, only_b = sorted(set(ma) - set(mb)), sorted(set(mb) - set(ma))
    if only_a or only_b:
        print(f"  names only in A: {only_a[:10]} ({len(only_a)})\n  names only in B: {only_b[:10]} ({len(only_b)})")
    same = diff = 0
    worst = []
    for n in sorted(set(ma) & set(mb)):
        (sa, ya, oa), (sb, yb, ob) = ma[n], mb[n]
        if sa != sb or ya != yb:
            print(f"  {n}: shape/type A={sa}/{ya} B={sb}/{yb}")
            diff += 1
            continue
        nb = ggml_nbytes(sa, ya)
        ra, rb = tensor_bytes(a, da, oa, nb), tensor_bytes(b, db, ob, nb)
        if ra == rb:
            same += 1
            continue
        diff += 1
        x, y = dequantize(ra, ya).astype(np.float64), dequantize(rb, yb).astype(np.float64)
        rel = float(np.linalg.norm(x - y) / (np.linalg.norm(x) + 1e-30))
        cos = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
        frac = float(np.mean(x != y))
        worst.append((rel, n, cos, frac))
    for rel, n, cos, frac in sorted(worst, reverse=True)[:15]:
        print(f"  differs {n}: rel L2 {rel:.4g}, cosine {cos:.6f}, {100 * frac:.1f}% of elements differ")
    if worst:
        rels = [w[0] for w in worst]
        print(f"  differing tensors: median rel L2 {np.median(rels):.4g}, max {max(rels):.4g}")
    print(f"SUMMARY: {same} tensors byte-identical, {diff} differ, {len(only_a)} only in A, {len(only_b)} only in B")
    return 0 if diff == 0 and not only_a and not only_b else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
