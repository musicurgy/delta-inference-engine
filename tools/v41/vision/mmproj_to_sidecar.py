"""mmproj_to_sidecar.py - turn a llama.cpp mmproj of DeepSeek-V4.1-Flash (Unsloth's mmproj-BF16.gguf, clip projector
"deepseek41v") into the vision sidecar GGUF that ds41_vision.py reads (HF tensor names, BF16, deepseek4-vision.* keys).

    python tools/v41/vision/mmproj_to_sidecar.py --mmproj mmproj-BF16.gguf --template DeepSeek-V4.1-Flash-1017-Vision.gguf \
        --checkpoint 1214 --out DeepSeek-V4.1-Flash-1214-Vision.gguf [--check-against SIDECAR]

Why: 1017's sidecar comes from nazeshinjite/DeepSeek-V4.1-Flash-1017-ds4-GGUF; nobody publishes one for 1214, whose
vision tower differs from 1017's (every tensor of Unsloth's two mmproj files differs; 12-18).  Unsloth's mmproj holds the
same weights under llama.cpp's names, so the sidecar is a renaming:

    mm.1 / mm.2                      -> aligner.w1 / aligner.w2            (weight + bias)
    v.blk.N.attn_qkv / attn_out      -> vision.blocks.N.attn.wqkv / wo      (weight + bias)
    v.blk.N.ffn_gate + ffn_up        -> vision.blocks.N.mlp.w1              (concatenated along the output rows: gate first)
    v.blk.N.ffn_down                 -> vision.blocks.N.mlp.w2
    v.blk.N.ln1 / ln2                -> vision.blocks.N.norm1 / norm2
    v.post_ln                        -> vision.norm
    v.patch_embd                     -> vision.patch_embed.proj             (weight reshaped to the sidecar's [588, 1024])
    v.token_embd.img_start / img_end, v.image_newline -> image_start / image_end / image_newline

Every tensor is written as BF16 (the sidecar's type); the mmproj's F32 tensors (biases, norms) must be exact BF16 values
(they are: DeepSeek ships BF16) or the conversion stops.  Metadata: the template sidecar's keys, types and order, with the
general.* names / source for --checkpoint (data/ds41/checkpoints.json) and the mmproj's clip.* hyper-parameters checked
against the template's deepseek4-vision.* ones.  --check-against: every output tensor must be byte-identical to that
sidecar's (the 1017 self-test: Unsloth's 1017 mmproj -> nazeshinjite's 1017 sidecar).
"""
import argparse
import hashlib
import json
import os
import re
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ds41_vision import dequantize, ggml_nbytes, read_gguf_header  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
F32, BF16 = 0, 30

# --------------------------------------------------------------------- GGUF key/value with their types (copy as is)
_SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_kv_typed(path):
    """-> [(key, type, value, array element type or None)] in file order."""
    out = []
    with open(path, "rb") as f:
        rd = lambda fmt: struct.unpack(fmt, f.read(struct.calcsize(fmt)))

        def rs():
            (n,) = rd("<Q")
            return f.read(n).decode("utf-8")

        def val(ty):
            if ty == 8:
                return rs()
            if ty == 9:
                et, n = rd("<IQ")
                return (et, [val(et) for _ in range(n)])
            return rd("<" + _SC[ty])[0]

        assert f.read(4) == b"GGUF"
        rd("<I")
        _, n_kv = rd("<QQ")
        for _ in range(n_kv):
            k = rs()
            (ty,) = rd("<I")
            v = val(ty)
            if ty == 9:
                out.append((k, 9, v[1], v[0]))
            else:
                out.append((k, ty, v, None))
    return out


def _w_str(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _w_val(ty, v, et=None):
    if ty == 8:
        return _w_str(v)
    if ty == 9:
        body = b"".join(_w_val(et, x) for x in v)
        return struct.pack("<IQ", et, len(v)) + body
    return struct.pack("<" + _SC[ty], v)


def write_gguf(path, kv, tensors, align=32):
    """kv: [(key, type, value, et)]; tensors: [(name, ggml shape (ne0 first), type, bytes)]."""
    head = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)))
    for k, ty, v, et in kv:
        head += _w_str(k) + struct.pack("<I", ty) + _w_val(ty, v, et)
    off = 0
    offs = []
    for name, shape, ty, data in tensors:
        offs.append(off)
        off += (len(data) + align - 1) // align * align
    for (name, shape, ty, data), o in zip(tensors, offs):
        head += _w_str(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", ty, o)
    pad = (-len(head)) % align
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(head + b"\0" * pad)
        for (name, shape, ty, data), o in zip(tensors, offs):
            f.write(data)
            f.write(b"\0" * ((-len(data)) % align))
    os.replace(tmp, path)


# --------------------------------------------------------------------- conversion
def to_bf16_exact(x, name):
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    if np.any(u & 0xFFFF):
        raise SystemExit(f"{name}: F32 values are not exact BF16 - refusing to round")
    return (u >> 16).astype(np.uint16).tobytes()


def side_name(n):
    m = re.fullmatch(r"v\.blk\.(\d+)\.(\w+)\.(weight|bias)", n)
    if m:
        i, part, wb = m.groups()
        sub = {"attn_qkv": "attn.wqkv", "attn_out": "attn.wo", "ffn_down": "mlp.w2", "ln1": "norm1", "ln2": "norm2",
               "ffn_gate": "mlp.w1", "ffn_up": "mlp.w1"}[part]
        return f"vision.blocks.{i}.{sub}.{wb}"
    m = re.fullmatch(r"mm\.([12])\.(weight|bias)", n)
    if m:
        return f"aligner.w{m.group(1)}.{m.group(2)}"
    return {"v.post_ln.weight": "vision.norm.weight", "v.patch_embd.weight": "vision.patch_embed.proj.weight",
            "v.patch_embd.bias": "vision.patch_embed.proj.bias", "v.token_embd.img_start": "image_start",
            "v.token_embd.img_end": "image_end", "v.image_newline": "image_newline"}[n]


CLIP_VS_SIDECAR = {   # mmproj clip.* key -> template deepseek4-vision.* key (must agree)
    "clip.vision.block_count": "deepseek4-vision.block_count",
    "clip.vision.embedding_length": "deepseek4-vision.embedding_length",
    "clip.vision.feed_forward_length": "deepseek4-vision.feed_forward_length",
    "clip.vision.attention.head_count": "deepseek4-vision.attention.head_count",
    "clip.vision.projection_dim": "deepseek4-vision.projection_length",
    "clip.vision.patch_size": "deepseek4-vision.patch_size",
    "clip.vision.projector.scale_factor": "deepseek4-vision.downsample_ratio",
    "clip.vision.image_min_pixels": "deepseek4-vision.image.min_pixels",
    "clip.vision.attention.layer_norm_epsilon": "deepseek4-vision.attention.layer_norm_rms_epsilon",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--template", required=True, help="an existing sidecar (1017's): metadata keys, types and order")
    ap.add_argument("--checkpoint", required=True, help="the row in data/ds41/checkpoints.json the mmproj belongs to")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check-against", help="a sidecar every output tensor must equal byte for byte")
    a = ap.parse_args(argv)

    with open(os.path.join(REPO, "data", "ds41", "checkpoints.json"), encoding="utf-8") as f:
        row = json.load(f)["checkpoints"][a.checkpoint]
    ds = row["deepseek"]

    kmm, tmm, dmm = read_gguf_header(a.mmproj)
    ktp, ttp, _ = read_gguf_header(a.template)
    if kmm.get("clip.projector_type") != "deepseek41v":
        raise SystemExit(f"{a.mmproj}: projector {kmm.get('clip.projector_type')!r}, expected deepseek41v")
    for ck, sk in CLIP_VS_SIDECAR.items():
        cv, sv = kmm.get(ck), ktp.get(sk)
        if cv is None or sv is None or (abs(float(cv) - float(sv)) > 1e-12 * max(1.0, abs(float(sv)))):
            raise SystemExit(f"hyper-parameter mismatch: mmproj {ck}={cv!r} vs template {sk}={sv!r}")

    # tensors: read, rename, merge gate+up, convert to BF16
    src = {n: (s, t, o) for n, s, t, o in tmm}
    fd = open(a.mmproj, "rb")

    def load(n):
        s, t, o = src[n]
        fd.seek(dmm + o)
        raw = fd.read(ggml_nbytes(s, t))
        return dequantize(raw, t).reshape(s[::-1]), s, t, raw

    want = {n: s for n, s, t, o in ttp}   # the template's names and ggml shapes
    out = {}
    for n in src:
        sn = side_name(n)
        if n.endswith(("ffn_gate.weight", "ffn_up.weight")):
            if n.endswith("ffn_up.weight"):
                continue
            g, gs, gt, graw = load(n)
            u, us, ut, uraw = load(n.replace("ffn_gate", "ffn_up"))
            assert gt == ut == BF16 and gs == us, (n, gs, us, gt, ut)
            out[sn] = ((gs[0], gs[1] + us[1]), graw + uraw)   # rows (ne1) concatenated: gate rows, then up rows
            continue
        x, s, t, raw = load(n)
        data = raw if t == BF16 else to_bf16_exact(x, n)
        shape = s
        if sn in want and int(np.prod(want[sn])) == int(np.prod(s)) and tuple(want[sn]) != tuple(s):
            shape = tuple(want[sn])   # patch_embd: [14,14,3,1024] in the mmproj, [588,1024] in the sidecar (same order)
        out[sn] = (shape, data)
    fd.close()
    if set(out) != set(want):
        raise SystemExit(f"tensor set differs from the template: missing {sorted(set(want) - set(out))[:5]}, "
                         f"extra {sorted(set(out) - set(want))[:5]}")
    tensors = []
    for n, s, t, o in ttp:   # the template's order
        shape, data = out[n]
        if tuple(shape) != tuple(s):
            raise SystemExit(f"{n}: shape {shape} vs template {s}")
        assert len(data) == ggml_nbytes(shape, BF16)
        tensors.append((n, tuple(shape), BF16, data))

    # metadata: the template's, with this checkpoint's names
    kv = []
    for k, ty, v, et in read_kv_typed(a.template):
        if k == "general.name":
            v = f"DeepSeek V4.1 Flash {a.checkpoint} Vision Encoder"
        elif k == "general.source.url":
            v = "https://huggingface.co/" + ds["repo"]
        elif k == "general.source.revision":
            v = ds.get("weights_revision") or ds.get("revision") or v
        kv.append((k, ty, v, et))
    h = hashlib.sha256()
    with open(a.mmproj, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    kv.append(("deepseek4-vision.converted_from", 8,
               f"{os.path.basename(a.mmproj)} sha256 {h.hexdigest()} (tools/v41/vision/mmproj_to_sidecar.py)", None))
    write_gguf(a.out, kv, tensors, int(ktp.get("general.alignment", 32)))
    print(f"wrote {a.out}: {len(tensors)} tensors, {os.path.getsize(a.out)} bytes")

    if a.check_against:
        kc, tc, dc = read_gguf_header(a.check_against)
        ko, to, do = read_gguf_header(a.out)
        mc = {n: (s, t, o) for n, s, t, o in tc}
        bad = []
        with open(a.check_against, "rb") as fc, open(a.out, "rb") as fo:
            for n, s, t, o in to:
                cs, ct, co = mc[n]
                nb = ggml_nbytes(s, t)
                fc.seek(dc + co)
                fo.seek(do + o)
                if (cs, ct) != (s, t) or fc.read(nb) != fo.read(nb):
                    bad.append(n)
        print(f"check against {a.check_against}: {len(to) - len(bad)} of {len(to)} tensors byte-identical"
              + (f"; differ: {bad[:8]}" if bad else ""))
        return 1 if bad or len(to) != len(tc) else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
