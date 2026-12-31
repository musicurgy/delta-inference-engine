"""gguf_head.py - read a GGUF file's header only: the metadata keys and the tensor table (name, dims, type, offset),
without any third-party module.  The launcher uses it to see which type a split model stores its Engram tables in.

    from gguf_head import tensor_types
    tensor_types("model-00001-of-00007.gguf")  -> {"token_embd.weight": 8, "per_layer_token_embd.weight": 14, ...}
"""
import re
import struct

# GGUF value types (gguf.h)
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9
GGML_TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
                   11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
                   19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
                   27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 39: "MXFP4", 43: "MXFP8"}


MAX_HEADER = 64 << 20      # bytes read of one header (skipped number arrays aside); the largest tokenizers need under 20 MiB
MAX_ARRAY = 1 << 24        # elements of an array, and
MAX_DEPTH = 2              # arrays within arrays, as the engine's own reader (gguf_reader.hpp read_value)
MAX_DIMS = 4


class _R:
    """The header's values; one that no model has (too long, too deep, an unknown type) is a ValueError."""
    def __init__(self, f):
        self.f, self.left = f, MAX_HEADER

    def take(self, n):
        if n > self.left:
            raise ValueError("the GGUF header is too large")
        self.left -= n
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF header")
        return b

    def u(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def s(self):
        return self.take(self.u("<Q")).decode("utf-8", "replace")

    def value(self, t, depth=0):
        if t == STRING:
            return self.s()
        if t == ARRAY:
            if depth > MAX_DEPTH:
                raise ValueError("the GGUF header has arrays nested too deeply")
            at = self.u("<I")
            n = self.u("<Q")
            if n > MAX_ARRAY:
                raise ValueError("the GGUF header has an implausibly long array")
            if at in _SCALARS and n > 1 << 16:   # a big numeric array (a tokenizer's scores): skip it
                self.f.seek(n * struct.calcsize(_SCALARS[at]), 1)
                return None
            return [self.value(at, depth + 1) for _ in range(n)]
        if t not in _SCALARS:
            raise ValueError(f"the GGUF header has a value of the unknown type {t}")
        return self.u(_SCALARS[t])


def read_header(path):
    """(metadata dict, tensors list of (name, dims, ggml type, offset)) from the file's header"""
    meta, tensors, _ = _read_header(path)
    return meta, tensors


def _read_header(path):
    """read_header + the byte where the header ends (the data section starts at the next general.alignment)"""
    with open(path, "rb") as f:
        return _parse(f, path)


def _parse(f, path):
    """_read_header of an open file (a local one or a RangeFile); path = its name in the messages"""
    r = _R(f)
    if f.read(4) != b"GGUF":
        raise ValueError(f"{path}: not a GGUF file")
    version = r.u("<I")
    if version < 2:
        raise ValueError(f"{path}: GGUF version {version} is too old")
    n_tensors = r.u("<Q")
    n_kv = r.u("<Q")
    meta = {}
    for _ in range(n_kv):
        key = r.s()
        t = r.u("<I")
        meta[key] = r.value(t)
    tensors = []
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u("<I")
        if nd > MAX_DIMS:
            raise ValueError("the GGUF header has a tensor with too many dimensions")
        dims = [r.u("<Q") for _ in range(nd)]
        typ = r.u("<I")
        off = r.u("<Q")
        tensors.append((name, dims, typ, off))
    end = f.tell()
    return meta, tensors, end


# GGUF type ids the engine has a block layout for (block_geometry in include/strata/artifact/gguf_reader.hpp; checked by
# test_gguf_head.py).  Any other id - ik_llama's 144+ (IQK / trellis types), Q8_K, F64, TQ1_0 / TQ2_0, Q1_0 - the engine
# refuses by name (ds41_geometry.hpp ds41_type_known).
KNOWN_TYPES = frozenset({0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
                         29, 30, 39, 40, 42, 43, 143})


def layout43(dims, room):
    """what a type-43 tensor holds, from its dims and the bytes it has in the file (up to the next tensor or the end):
    "mxfp8" (Unsloth's Engram tables: one E8M0 scale + 32 E4M3 bytes per 32 values - what the engine reads),
    "f8_e4m3" (mainline ggml's GGML_TYPE_F8_E4M3 = 43, llama.cpp v0.9.0+: one byte a value, no block scale) or
    "unknown" (truncated).  The same rule as ds41_geometry.hpp ds41_type43_layout."""
    n = 1
    for d in dims:
        n *= d
    if dims and dims[0] % 32 == 0 and room >= n // 32 * 33:
        return "mxfp8"
    if room >= n:
        return "f8_e4m3"
    return "unknown"


def type43_layout(path, name):
    """layout43 of tensor `name` over the shards of the model `path` belongs to, or None when no shard holds it"""
    import os
    for p in split_paths(path):
        if not os.path.exists(p):
            continue
        meta, tensors, end = _read_header(p)
        got = _layout43_in(meta, tensors, end, os.path.getsize(p), name)
        if got:
            return got
    return None


def _layout43_in(meta, tensors, end, size, name):
    """layout43 of tensor `name` in one parsed shard of `size` bytes, or None when it is not there"""
    for tn, dims, _, off in tensors:
        if tn != name:
            continue
        align = meta.get("general.alignment") or 32
        payload = size - (end + align - 1) // align * align
        nxt = min((o for _, _, _, o in tensors if o > off), default=payload)
        return layout43(dims, min(nxt, payload) - off)
    return None


# the Engram table types the engine's row reader takes (ds41_engram.cpp open_gguf: Q5_K, IQ4_NL, MXFP8; checked by
# test_gguf_head.py).  A model with another type needs a ds4 Q2 GGUF's tables beside it (ds41_local.py), or cannot start.
ENGRAM_TYPES = (13, 20, 43)
ENGRAM_TYPES_Q6Q8 = (14, 8)   # Q6_K, Q8_0: read too with STRATA_ENGRAM_Q6Q8=1 (engram_types)
ENGRAM_Q6K_FILE = "deepseek-v4.1-flash-1214-ud-iq3_xxs-"   # the one file whose Q6_K tables are read without the switch: it was measured
ENGRAM_NAME = "per_layer_token_embd.weight"
F8_E4M3 = "F8_E4M3 (type 43, one byte a value)"


def reads_own_q6k(name, env=None):
    """does file `name` get STRATA_ENGRAM_Q6Q8=1 from the launcher?  (ENGRAM_Q6K_FILE, unless the user set the switch)"""
    import os
    env = os.environ if env is None else env
    return not str(env.get("STRATA_ENGRAM_Q6Q8") or "").strip() and os.path.basename(str(name or "").replace("\\", "/")).lower().startswith(ENGRAM_Q6K_FILE)


def engram_types(env=None, name=""):
    """the table types the engine reads under `env` (os.environ) in the file `name`: ENGRAM_TYPES, with STRATA_ENGRAM_Q6Q8=1
    Q6_K and Q8_0 too (the engine reads the same switch: ds41_engram.cpp engram_q6q8), Q6_K alone in ENGRAM_Q6K_FILE"""
    import os
    env = os.environ if env is None else env
    return ENGRAM_TYPES + (ENGRAM_TYPES_Q6Q8 if env.get("STRATA_ENGRAM_Q6Q8") == "1" else (14,) if reads_own_q6k(name, env) else ())


def engram_type(types):
    """the ggml type id of the Engram tables in {tensor name: type} (Unsloth's name, or llama.cpp's blk.N.engram_kv), or
    None when no tensor has either name"""
    t = types.get(ENGRAM_NAME)
    return t if t is not None else next((v for k, v in types.items() if k.endswith(".engram_kv.weight")), None)


class RangeFile:
    """a published file read in small pieces (HTTP Range), as much of it as the header needs: read / seek / tell.
    size = the whole file's bytes.  A server that ignores Range is an error, never a whole download."""
    def __init__(self, url, timeout=30):
        self.url, self.timeout = url, timeout
        self.pos, self.size, self.got = 0, None, 0
        self.buf, self.at = b"", 0
        self.step = 1 << 20

    def _fetch(self, start, n):
        import urllib.request
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{start + n - 1}", "User-Agent": "delta-setup"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            m = re.match(r"bytes (\d+)-\d+/(\d+)$", r.headers.get("Content-Range") or "")
            if r.status != 206 or not m or int(m.group(1)) != start:
                raise ValueError("the server does not send parts of a file")
            self.size = int(m.group(2))
            b = r.read(n)
        self.got += len(b)
        return b

    def read(self, n):
        i = self.pos - self.at
        if not 0 <= i <= len(self.buf) - n:
            keep = self.buf[i:] if 0 <= i < len(self.buf) else b""
            start = self.pos + len(keep)
            if self.size is None or start < self.size:
                keep += self._fetch(start, max(n - len(keep), self.step))
                self.step = min(self.step * 2, 8 << 20)
            self.buf, self.at, i = keep, self.pos, 0
        b = self.buf[i:i + n]
        self.pos += len(b)
        return b

    def seek(self, n, whence=0):
        self.pos = self.pos + n if whence == 1 else n
        return self.pos

    def tell(self):
        return self.pos


def remote_engram_type(urls, open_url=RangeFile):
    """engram_type of a published split model, from its shards' headers alone (a few MB; the first shard, which holds the
    tokenizer, last).  A type 43 table with one byte a value (not MXFP8) gives F8_E4M3.  None = no shard has a tensor
    of that name (blk.N.engram_kv is no stand-in here: Unsloth's files have it beside the tables)."""
    urls = list(urls)
    for url in urls[:0:-1] + urls[:1]:
        f = open_url(url)
        meta, tensors, end = _parse(f, url.rsplit("/", 1)[-1])
        for name, _, typ, _ in tensors:
            if name == ENGRAM_NAME:
                return F8_E4M3 if typ == 43 and _layout43_in(meta, tensors, end, f.size, name) == "f8_e4m3" else typ
    return None


def split_paths(path):
    """every shard of a split model (<stem>-NNNNN-of-MMMMM.gguf) in order, or [path] for a single file"""
    m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(2))
    return [path[:m.start(1)] + f"{i:05d}" + path[m.end(1):] for i in range(1, n + 1)]


def tensor_types(path):
    """{tensor name: ggml type id} over every shard of the model (the first shard of a split may hold no tensors)"""
    out = {}
    import os
    for p in split_paths(path):
        if os.path.exists(p):
            out.update({name: typ for name, _, typ, _ in read_header(p)[1]})
    return out


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        tt = tensor_types(p)
        print(p, "-", len(tt), "tensors over", len(split_paths(p)), "shard(s)")
        for name, typ in tt.items():
            if "embd" in name or name.startswith("output") or "engram" in name:
                print(f"  {name:<36} {GGML_TYPE_NAMES.get(typ, typ)}")


# bytes a block / elements a block of the ggml types a routed-expert tensor can have (for expert_gib below)
_BLOCK = {0: (4, 1), 1: (2, 1), 30: (2, 1), 2: (18, 32), 8: (34, 32), 10: (84, 256), 11: (110, 256), 12: (144, 256),
          13: (176, 256), 14: (210, 256), 16: (66, 256), 17: (74, 256), 18: (98, 256), 19: (50, 256), 20: (18, 32),
          21: (110, 256), 22: (82, 256), 23: (136, 256), 39: (17, 32)}


def expert_gib(path):
    """the routed experts' size in GiB over every shard (from the tensor table: dims x the type's block size), or None
    when a type is unknown"""
    total = 0
    for p in split_paths(path):
        _, tensors = read_header(p)
        for name, dims, typ, _ in tensors:
            if "_exps" not in name and "experts" not in name:
                continue
            if typ not in _BLOCK:
                return None
            n = 1
            for d in dims:
                n *= d
            bb, be = _BLOCK[typ]
            total += n // be * bb
    return total / 1073741824.0
