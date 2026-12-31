"""tools/xolotl/ggml/xolotl-ggml.patch must compile with GCC: llama.cpp's ggml-cpu/ops.cpp does not include <cstring>, so
std::memcpy there compiles with MSVC but not with GCC 15 ("'memcpy' is not a member of 'std'") and the Linux build stops.

    python -m unittest serve.test_ggml_patch_std_mem -v
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

PATCH = Path(__file__).resolve().parents[1] / "tools" / "xolotl" / "ggml" / "xolotl-ggml.patch"
STD_MEM = re.compile(r"\bstd::(mem(cpy|set|move|cmp)|str(len|cmp|ncmp|str))\b")


class GgmlPatchStdMem(unittest.TestCase):
    def test_no_std_mem_without_cstring(self):
        bad, name, body = [], "", []

        def check():
            if not any(re.match(r"[+ ]#include <cstring>", x) for x in body):
                bad.extend(f"{name}: {x[1:].strip()}" for x in body if x.startswith("+") and STD_MEM.search(x))

        for line in PATCH.read_text(encoding="utf-8").splitlines():
            if line.startswith("diff --git "):
                check()
                name, body = line.split(" b/")[-1], []
            else:
                body.append(line)
        check()
        self.assertTrue(name)
        self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
