#!/usr/bin/env python3
"""rank_from_routes.py - a --rank file (the order the engine fills its RAM arena and VRAM expert cache in) from the
routing the engine counted with STRATA_ROUTE_COUNTS, for a checkpoint that ships none (1214).

    set STRATA_ROUTE_COUNTS=C:\\models\\routes-1214.bin      then Start DeepSeek.bat and use the model as usual
    python tools\\v41\\rank_from_routes.py --model <first shard>.gguf C:\\models\\routes-1214.bin [more.bin ...]

Order: routed tokens per byte of the expert, hottest first, as v41_rank.py ranks 1017's calibration counts.  Experts
never routed follow in --prior's order (default: 1017's rank file), else layer by layer.  --out defaults to
<models>/rank-<checkpoint>-share.bin, which the launcher uses when the checkpoint ships no rank file.  The counts are
in the full model's expert ids, so they must come from a model with all 384 experts a layer (any quant of the
checkpoint: the router is the same); the launcher maps the rank to a pruned Coder's own ids.
"""
import argparse
import array
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "serve"))
import ckpt  # noqa: E402
import gguf_head  # noqa: E402

GIB = 1073741824
FULL_EXPERTS = 384   # DeepSeek-V4.1-Flash's routed experts a layer (ds41_local.FULL_EXPERTS)
# bytes / elements a block: gguf_head's table plus the expert types it leaves out
BLOCK = {**gguf_head._BLOCK, 3: (20, 32), 6: (22, 32), 7: (24, 32), 29: (56, 256), 42: (18, 64), 143: (28, 128)}


def model_shape(model):
    """(layers, experts, {layer: bytes of one expert}) - the routed layers only"""
    meta, _ = gguf_head.read_header(model)
    arch = meta.get("general.architecture") or "deepseek41"
    nl = meta.get(f"{arch}.block_count")
    ne = meta.get(f"{arch}.expert_count", meta.get(f"{arch}.n_routed_experts"))
    if not isinstance(nl, int) or not isinstance(ne, int) or nl < 1 or ne < 1:
        raise SystemExit(f"{os.path.basename(model)}: no block_count / expert_count in its header")
    size = {}
    for p in gguf_head.split_paths(model):
        for name, dims, typ, _ in gguf_head.read_header(p)[1]:
            if not name.startswith("blk.") or "_exps" not in name or typ in (26, 27):   # (the I32 type maps)
                continue
            if typ not in BLOCK:
                raise SystemExit(f"{name}: ggml type {typ} has no block size here")
            n = 1
            for d in dims:
                n *= d
            bb, be = BLOCK[typ]
            layer = int(name.split(".")[1])
            size[layer] = size.get(layer, 0) + n // be * bb
    return nl, ne, {l: b / ne for l, b in size.items()}


def read_counts(path, nl, ne):
    with open(path, "rb") as f:
        head = array.array("i")
        head.frombytes(f.read(16))
        if sys.byteorder != "little":
            head.byteswap()
        if list(head) != [ord("R"), ord("C"), nl, ne]:
            raise SystemExit(f"{path}: not a {nl} x {ne} STRATA_ROUTE_COUNTS file (another model's, or damaged)")
        n = array.array("Q")
        n.frombytes(f.read(8 * nl * ne))
    if sys.byteorder != "little":
        n.byteswap()
    if len(n) != nl * ne:
        raise SystemExit(f"{path}: truncated")
    return n


def read_prior(path, nl, ne):
    if not path or not os.path.exists(path):
        return []
    pairs = array.array("i")
    with open(path, "rb") as f:
        pairs.frombytes(f.read())
    if sys.byteorder != "little":
        pairs.byteswap()
    return [(pairs[i], pairs[i + 1]) for i in range(0, len(pairs) - 1, 2)
            if 0 <= pairs[i] < nl and 0 <= pairs[i + 1] < ne]


def models_dir():
    """the model folder the launcher uses: DS41_MODELS, else ds41-paths.bat's setting, else <repo>/models"""
    if os.environ.get("DS41_MODELS"):
        return os.environ["DS41_MODELS"]
    try:
        with open(os.path.join(ROOT, "ds41-paths.bat"), encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.lstrip().lower().startswith(("rem", "::")):
                    continue
                m = re.search(r'set "DS41_MODELS=([^"]+)"', line)
                if m:
                    return m.group(1).replace("%~dp0", ROOT + os.sep)
    except OSError:
        pass
    return os.path.join(ROOT, "models")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("counts", nargs="+", help="STRATA_ROUTE_COUNTS files (added together)")
    ap.add_argument("--model", required=True, help="the model the counts came from (its first shard)")
    ap.add_argument("--out", help="default: <models>/rank-<checkpoint>-share.bin")
    ap.add_argument("--prior", default=os.path.join(ROOT, "data", "ds41", "rank-1017-share.bin"),
                    help="the order of the experts never routed (default 1017's rank; '' = layer order)")
    a = ap.parse_args(argv)

    nl, ne, size = model_shape(a.model)
    if ne < FULL_EXPERTS:
        raise SystemExit(f"{os.path.basename(a.model)} keeps {ne} experts a layer: its counts are in its own expert ids. "
                         "Count on a model of the checkpoint with all of them.")
    cid = ckpt.which(a.model)[0]
    if cid is None:
        raise SystemExit(f"{os.path.basename(a.model)}: its checkpoint is unknown (set DS41_CHECKPOINT)")
    total = array.array("Q", bytes(8 * nl * ne))
    for p in a.counts:
        for i, v in enumerate(read_counts(p, nl, ne)):
            total[i] += v
    routed = sum(total)
    if routed == 0:
        raise SystemExit("no routed tokens counted yet: use the model for a while with STRATA_ROUTE_COUNTS set")

    seen = sorted(((total[l * ne + e] / size[l], l, e) for l in size for e in range(ne) if total[l * ne + e]),
                  key=lambda r: (-r[0], r[1], r[2]))
    order = [(l, e) for _, l, e in seen]
    placed = set(order)
    for le in read_prior(a.prior, nl, ne) + [(l, e) for l in sorted(size) for e in range(ne)]:
        if le[0] in size and le not in placed:
            placed.add(le)
            order.append(le)

    out = a.out or os.path.join(models_dir(), f"rank-{cid}-share.bin")
    if not os.path.isdir(os.path.dirname(os.path.abspath(out))):
        raise SystemExit(f"the folder of {out} does not exist: name the file with --out (the launcher looks for "
                         f"rank-{cid}-share.bin in your model folder, DS41_MODELS)")
    pairs = array.array("i", [x for le in order for x in le])
    if sys.byteorder != "little":
        pairs.byteswap()
    with open(out + ".tmp", "wb") as f:
        f.write(pairs.tobytes())
    os.replace(out + ".tmp", out)
    ckpt.write_stamp(out, "rank", cid, "STRATA_ROUTE_COUNTS: " + ", ".join(os.path.basename(p) for p in a.counts))

    print(f"{routed:,} routed (token, expert) pairs counted; {len(seen):,} of {len(size) * ne:,} experts routed at least once")
    cum_n, cum_b, marks = 0, 0.0, [8, 16, 32, 48, 64, 80, 100, 120]
    for l, e in order:
        cum_n += total[l * ne + e]
        cum_b += size[l]
        while marks and cum_b >= marks[0] * GIB:
            print(f"  the first {marks[0]:3d} GiB of experts take {100 * cum_n / routed:5.1f}% of the counted routing")
            marks.pop(0)
    print(f"wrote {len(order):,} (layer, expert) pairs to {out} (checkpoint {cid}); all experts {cum_b / GIB:.1f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
