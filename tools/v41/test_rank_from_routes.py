#!/usr/bin/env python3
"""rank_from_routes.py on a made-up 2-layer model: hottest per byte first, never-routed experts in the prior's order,
the checkpoint stamp, and the refusals.  No GPU, no model files.

    python tools/v41/test_rank_from_routes.py
"""
import array
import contextlib
import io
import os
import struct
import sys
import tempfile
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "serve"))
import ckpt  # noqa: E402
import rank_from_routes as R  # noqa: E402
from test_gguf_head import _str  # noqa: E402


def gguf(path, experts, types):
    """a header-only GGUF: block_count 2, `experts` a layer; layer l's gate/up/down experts of ggml type types[l]"""
    meta = [("general.architecture", 8, _str("deepseek41")), ("deepseek41.block_count", 4, struct.pack("<I", 2)),
            ("deepseek41.expert_count", 4, struct.pack("<I", experts))]
    tensors = [(f"blk.{l}.ffn_{r}_exps.weight", [256, 128, experts], t) for l, t in enumerate(types)
               for r in ("gate", "up", "down")]
    b = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, typ, v in meta:
        b += _str(k) + struct.pack("<I", typ) + v
    for name, dims, t in tensors:
        b += _str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", t, 0)
    with open(path, "wb") as f:
        f.write(b)


def counts(path, nl, ne, hot):
    n = [0] * (nl * ne)
    for (l, e), c in hot.items():
        n[l * ne + e] = c
    with open(path, "wb") as f:
        f.write(struct.pack("<4i", ord("R"), ord("C"), nl, ne) + struct.pack(f"<{nl * ne}Q", *n))


class RankFromRoutes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.model = os.path.join(self.d, "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00001.gguf")

    def run_tool(self, *args):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            R.main(list(args))
        return out.getvalue()

    def pairs(self, path):
        a = array.array("i")
        with open(path, "rb") as f:
            a.frombytes(f.read())
        return [(a[i], a[i + 1]) for i in range(0, len(a), 2)]

    def test_order_prior_and_stamp(self):
        gguf(self.model, 384, [41, 16])   # layer 0 Q1_0: 13,824 bytes an expert; layer 1 IQ2_XXS: 25,344
        c1, c2 = os.path.join(self.d, "a.bin"), os.path.join(self.d, "b.bin")
        counts(c1, 2, 384, {(1, 7): 100, (0, 3): 120})
        counts(c2, 2, 384, {(0, 3): 10, (0, 9): 5})
        prior = os.path.join(self.d, "prior.bin")
        with open(prior, "wb") as f:
            array.array("i", [1, 200, 0, 50]).tofile(f)
        out = os.path.join(self.d, "rank.bin")
        text = self.run_tool("--model", self.model, "--out", out, "--prior", prior, c1, c2)
        p = self.pairs(out)
        # per byte: (0,3) 130 / 13,824 beats (1,7) 100 / 25,344; then (0,9); then the prior; then layer order
        self.assertEqual(p[:5], [(0, 3), (1, 7), (0, 9), (1, 200), (0, 50)])
        self.assertEqual(len(p), 2 * 384)
        self.assertEqual(len(set(p)), 2 * 384)
        self.assertEqual(ckpt.read_stamp(out)["checkpoint"], "1214")
        self.assertIn("235 routed", text)

    def test_default_out_is_the_model_folder(self):
        gguf(self.model, 384, [41, 41])
        c = os.path.join(self.d, "c.bin")
        counts(c, 2, 384, {(0, 1): 3})
        models = os.path.join(self.d, "models")
        os.mkdir(models)
        with unittest.mock.patch.dict(os.environ, {"DS41_MODELS": models}):
            self.run_tool("--model", self.model, c)
        self.assertTrue(os.path.isfile(os.path.join(models, "rank-1214-share.bin")))
        with unittest.mock.patch.dict(os.environ, {"DS41_MODELS": os.path.join(self.d, "missing")}), \
                self.assertRaises(SystemExit) as e:
            self.run_tool("--model", self.model, c)
        self.assertIn("--out", str(e.exception))
        with unittest.mock.patch.dict(os.environ, {"DS41_MODELS": ""}):
            self.assertTrue(R.models_dir())   # ds41-paths.bat's setting (or <repo>/models)

    def test_refusals(self):
        gguf(self.model, 192, [41, 41])
        c = os.path.join(self.d, "c.bin")
        counts(c, 2, 192, {(0, 1): 1})
        with self.assertRaises(SystemExit):   # a pruned model: its ids are not the full model's
            self.run_tool("--model", self.model, "--out", os.path.join(self.d, "r.bin"), c)
        gguf(self.model, 384, [41, 41])
        with self.assertRaises(SystemExit):   # another model's counts
            self.run_tool("--model", self.model, "--out", os.path.join(self.d, "r.bin"), c)
        counts(c, 2, 384, {})
        with self.assertRaises(SystemExit):   # nothing counted yet
            self.run_tool("--model", self.model, "--out", os.path.join(self.d, "r.bin"), c)


if __name__ == "__main__":
    unittest.main()
