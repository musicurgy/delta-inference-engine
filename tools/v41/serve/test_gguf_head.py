"""gguf_head: the type table against the engine's block_geometry, and type 43's two layouts (Unsloth's MXFP8 Engram
tables vs mainline ggml's F8_E4M3) told apart from a tensor's room in the file (R-18).

    python tools/v41/serve/test_gguf_head.py      (no GPU, no model files)
"""
import os
import re
import struct
import sys
import tempfile
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gguf_head as H  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))


def _str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors, align=32):
    """a GGUF v3 file: general.alignment + `tensors` = [(name, dims, type, payload bytes)], payloads aligned"""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1)
    head += _str("general.alignment") + struct.pack("<II", 4, align)
    data, offs = b"", []
    for _, _, _, payload in tensors:
        data += b"\0" * (-len(data) % align)
        offs.append(len(data))
        data += payload
    for (name, dims, typ, _), off in zip(tensors, offs):
        head += _str(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", typ, off)
    head += b"\0" * (-len(head) % align)
    with open(path, "wb") as f:
        f.write(head + data)


class OddHeaders(unittest.TestCase):
    """1.0: a header that is not a real model's is a ValueError with a reason, quickly - never another exception, a long
    loop or a full memory."""

    def read(self, raw, n_tensors=0, n_kv=1):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, True)
        path = os.path.join(d, "x.gguf")
        with open(path, "wb") as f:
            f.write(b"GGUF" + struct.pack("<IQQ", 3, n_tensors, n_kv) + raw)
        return H.read_header(path)

    def test_refused_with_a_reason(self):
        array, huge = struct.pack("<I", H.ARRAY), (1 << 63) + 5
        cases = {
            "deep arrays": (_str("k") + array + (array + struct.pack("<Q", 1)) * 3000, {}),
            "a long string": (_str("k") + struct.pack("<IQ", H.STRING, huge) + b"abc", {}),
            "a string longer than the file": (_str("k") + struct.pack("<IQ", H.STRING, 1000) + b"abc", {}),
            "a long key": (struct.pack("<Q", 1 << 40), {}),
            "a long array of numbers": (_str("k") + array + struct.pack("<IQ", 12, huge), {}),
            "a long array of strings": (_str("k") + array + struct.pack("<IQ", H.STRING, 1 << 40), {}),
            "an unknown type": (_str("k") + struct.pack("<I", 99), {}),
            "an unknown type in an array": (_str("k") + array + struct.pack("<IQ", 99, 1), {}),
            "many dimensions": (_str("t") + struct.pack("<I", 1 << 31), {"n_kv": 0, "n_tensors": 1}),
            "many keys": (b"", {"n_kv": huge}), "many tensors": (b"", {"n_kv": 0, "n_tensors": huge}),
        }
        for what, (raw, counts) in cases.items():
            with self.subTest(what), self.assertRaisesRegex(ValueError, "GGUF"):
                self.read(raw, **counts)

    def test_the_whole_header_has_a_limit(self):
        with unittest.mock.patch.object(H, "MAX_HEADER", 1000), self.assertRaisesRegex(ValueError, "too large"):
            self.read(b"".join(_str(f"k{i}") + struct.pack("<I", H.STRING) + _str("x" * 50) for i in range(30)), n_kv=30)

    def test_what_real_files_hold_is_read(self):
        array = struct.pack("<I", H.ARRAY)
        raw = (_str("words") + array + struct.pack("<IQ", H.STRING, 3) + _str("a") + _str("") + _str("\u00e9")
               + _str("nested") + array + struct.pack("<IQ", H.ARRAY, 1) + struct.pack("<IQ", 4, 2) + struct.pack("<II", 7, 8)
               + _str("scores") + array + struct.pack("<IQ", 6, 70000) + bytes(4 * 70000)
               + _str("last") + struct.pack("<IB", 7, 1))
        meta, _ = self.read(raw, n_kv=4)
        self.assertEqual(meta, {"words": ["a", "", "\u00e9"], "nested": [[7, 8]], "scores": None, "last": 1})


class TypeTable(unittest.TestCase):
    def test_known_types_match_block_geometry(self):
        with open(os.path.join(REPO, "include", "strata", "artifact", "gguf_reader.hpp"), encoding="utf-8") as f:
            src = f.read()
        body = src[src.index("inline bool block_geometry("):]
        body = body[:body.index("default:")]
        ids = {int(x) for x in re.findall(r"case (\d+):", body)}
        self.assertEqual(ids, set(H.KNOWN_TYPES))

    def test_ik_and_newer_ids_unknown(self):
        for t in (15, 28, 34, 35, 41, 44, 144, 145, 149, 168):
            self.assertNotIn(t, H.KNOWN_TYPES)
        for t in (16, 20, 29, 42, 43, 143):
            self.assertIn(t, H.KNOWN_TYPES)


class Layout43(unittest.TestCase):
    def test_pure_rule(self):
        self.assertEqual(H.layout43([256, 100], 256 * 100 // 32 * 33), "mxfp8")
        self.assertEqual(H.layout43([256, 100], 256 * 100), "f8_e4m3")
        self.assertEqual(H.layout43([256, 100], 256 * 100 + 31), "f8_e4m3")   # (alignment padding)
        self.assertEqual(H.layout43([256, 100], 256 * 100 - 1), "unknown")
        self.assertEqual(H.layout43([100, 4], 400), "f8_e4m3")   # (rows not whole MXFP8 blocks)

    def _file(self, tensors):
        d = tempfile.mkdtemp()
        p = os.path.join(d, "m.gguf")
        write_gguf(p, tensors)
        self.addCleanup(lambda: (os.remove(p), os.rmdir(d)))
        return p

    def test_mxfp8_table_last_and_followed(self):
        n = 256 * 64
        mx = b"\1" * (n // 32 * 33)
        p = self._file([("output_norm.weight", [256], 0, b"\0" * 1024), ("per_layer_token_embd.weight", [256, 64], 43, mx)])
        self.assertEqual(H.type43_layout(p, "per_layer_token_embd.weight"), "mxfp8")
        p = self._file([("per_layer_token_embd.weight", [256, 64], 43, mx), ("output_norm.weight", [256], 0, b"\0" * 1024)])
        self.assertEqual(H.type43_layout(p, "per_layer_token_embd.weight"), "mxfp8")

    def test_plain_f8_table(self):
        n = 256 * 64
        p = self._file([("per_layer_token_embd.weight", [256, 64], 43, b"\1" * n), ("output_norm.weight", [256], 0, b"\0" * 1024)])
        self.assertEqual(H.type43_layout(p, "per_layer_token_embd.weight"), "f8_e4m3")
        p = self._file([("output_norm.weight", [256], 0, b"\0" * 1024), ("per_layer_token_embd.weight", [256, 64], 43, b"\1" * n)])
        self.assertEqual(H.type43_layout(p, "per_layer_token_embd.weight"), "f8_e4m3")

    def test_absent_and_header_unchanged(self):
        p = self._file([("output_norm.weight", [256], 0, b"\0" * 1024)])
        self.assertIsNone(H.type43_layout(p, "per_layer_token_embd.weight"))
        meta, tensors = H.read_header(p)
        self.assertEqual(meta["general.alignment"], 32)
        self.assertEqual(tensors, [("output_norm.weight", [256], 0, 0)])
        self.assertEqual(H.tensor_types(p), {"output_norm.weight": 0})


class EngramTables(unittest.TestCase):
    """which Engram tables the engine reads, and a published model's header read over HTTP Range"""
    def test_types_match_the_engine(self):
        with open(os.path.join(REPO, "tools", "v41", "engine", "ds41_engram.cpp"), encoding="utf-8") as f:
            src = f.read()
        with open(os.path.join(REPO, "tools", "v41", "engine", "ds41_engram.hpp"), encoding="utf-8") as f:
            src += f.read()
        test = src[src.index('m.find("per_layer_token_embd.weight"'):]
        test = test[:test.index("err =")]
        names = set(re.findall(r"\(uint32_t\) (k\w+)", test))
        ids = {int(re.search(rf"\b{n}\s*=\s*(\d+)", src).group(1)) for n in names}
        self.assertEqual(ids, set(H.ENGRAM_TYPES))
        # the opt-in types, and the switch both sides read
        opt = {int(re.search(rf"\b{n}\s*=\s*(\d+)", src).group(1)) for n in re.findall(r"\(int\) t->type == (k\w+) &&", src)}
        self.assertEqual(opt, set(H.ENGRAM_TYPES_Q6Q8))
        self.assertIn('getenv("STRATA_ENGRAM_Q6Q8")', src)
        for v, want in ((None, H.ENGRAM_TYPES), ("0", H.ENGRAM_TYPES), ("1", H.ENGRAM_TYPES + H.ENGRAM_TYPES_Q6Q8)):
            self.assertEqual(H.engram_types({} if v is None else {"STRATA_ENGRAM_Q6Q8": v}), want)
        own = "G:\\m\\UD-IQ3_XXS\\DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-00001-of-00007.gguf"      # one file gets the switch from the launcher
        self.assertEqual(H.engram_types({}, own), H.ENGRAM_TYPES + (14,))
        self.assertEqual(H.engram_types({"STRATA_ENGRAM_Q6Q8": "0"}, own), H.ENGRAM_TYPES)
        self.assertEqual(H.engram_types({"STRATA_ENGRAM_Q6Q8": "1"}, own), H.ENGRAM_TYPES + H.ENGRAM_TYPES_Q6Q8)
        for other in (own.replace("IQ3_XXS-", "IQ3_S-"), own.replace("1214", "1017"), "x-UD-IQ3_XXS-00001-of-00007.gguf", None):
            self.assertEqual(H.engram_types({}, other), H.ENGRAM_TYPES, other)

    def serve(self, files, ranges=True):
        import http.server
        import threading

        class Q(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                b = files[self.path.lstrip("/")]
                m = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range") or "")
                if ranges and m:
                    a, z = int(m.group(1)), min(int(m.group(2)), len(b) - 1)
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {a}-{z}/{len(b)}")
                    b = b[a:z + 1]
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                try:
                    self.wfile.write(b)
                except OSError:   # (the client hung up: a server without Range)
                    pass

            def log_message(self, *a):
                pass
        s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Q)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        return [f"http://127.0.0.1:{s.server_address[1]}/{n}" for n in sorted(files)]

    def shards(self, typ, payload, where=1):
        """three shards; `where` has the tables, the last one blk.1.engram_kv as BF16 (another tensor, Unsloth's files)"""
        d = tempfile.mkdtemp()
        out = {}
        for i in range(3):
            t = [("blk.1.engram_kv.weight", [256, 4], 30, b"\0" * 2048)] if i == 2 else [("a.weight", [256], 0, b"\0" * 1024)]
            if i == where:
                t.append((H.ENGRAM_NAME, [256, 64], typ, payload))
            p = os.path.join(d, "x")
            write_gguf(p, t)
            with open(p, "rb") as f:
                out[f"m-{i + 1:05d}-of-00003.gguf"] = f.read()
            os.remove(p)
        os.rmdir(d)
        return out

    def test_remote_header(self):
        n = 256 * 64
        for typ, size, want in ((14, n // 256 * 210, 14), (8, n // 32 * 34, 8), (13, n // 256 * 176, 13),
                                (43, n // 32 * 33, 43), (43, n, H.F8_E4M3)):
            for where in (0, 1, 2):
                self.assertEqual(H.remote_engram_type(self.serve(self.shards(typ, b"\1" * size, where))), want, (typ, where))
        self.assertIsNone(H.remote_engram_type(self.serve(self.shards(14, b"", where=9))))

    def test_header_longer_than_a_piece(self):
        """the tokenizer's strings and a skipped number array span several reads; the same result as from the file"""
        toks = b"".join(_str(f"token-{i:07d}") for i in range(120000))
        big = (1 << 16) + 5
        kv = _str("tokenizer.tokens") + struct.pack("<IIQ", 9, 8, 120000) + toks
        kv += _str("tokenizer.scores") + struct.pack("<IIQ", 9, 6, big) + b"\0" * (4 * big)
        head = b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + kv + _str(H.ENGRAM_NAME) + struct.pack("<IQQIQ", 2, 256, 64, 14, 0)
        data = head + b"\0" * (-len(head) % 32) + b"\1" * (3 << 20)
        url = self.serve({"m.gguf": data})[0]
        f = H.RangeFile(url)
        meta, tensors, end = H._parse(f, "m.gguf")
        self.assertEqual((len(meta["tokenizer.tokens"]), meta["tokenizer.tokens"][-1]), (120000, "token-0119999"))
        self.assertEqual((tensors, end, f.size), ([(H.ENGRAM_NAME, [256, 64], 14, 0)], len(head), len(data)))
        self.assertEqual(H.remote_engram_type([url]), 14)

    def test_no_range_is_an_error_and_a_cut_header_too(self):
        files = self.shards(14, b"\1" * (64 * 210))
        with self.assertRaises(ValueError):
            H.remote_engram_type(self.serve(files, ranges=False))
        with self.assertRaises(ValueError):
            H.remote_engram_type(self.serve({"m.gguf": files["m-00001-of-00003.gguf"][:40]}))


if __name__ == "__main__":
    unittest.main()
