"""Rules the engine's source keeps, checked on the text (no compiler, no card): device memory belongs to one card, a prompt
layer that runs again is counted once, and a pass has its RAM before it starts.  ENGINE_SRC: another copy of tools/v41/engine."""
import glob
import os
import re
import unittest

SRC = os.environ.get("ENGINE_SRC") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine")


def read(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return re.sub(r"//[^\n]*", "", f.read())   # (without the comments)


def body(text, head):
    """The function whose definition starts with `head` (it ends at the first } in column 0)."""
    at = text.index(head)
    return text[at:text.index("\n}", at)]


class Rules(unittest.TestCase):
    def test_no_global_holds_a_cards_memory(self):
        """0.95: one buffer for the processor's prompt rows was shared by all the cards of --gpus"""
        bad = []
        for p in sorted(glob.glob(os.path.join(SRC, "ds41_*.cpp")) + glob.glob(os.path.join(SRC, "ds41_*.cu"))):
            t = read(os.path.basename(p))
            for name in re.findall(r"cudaMalloc(?:Async)?\(\s*(?:\(void\s*\*\*\)\s*)?&\s*([A-Za-z_]\w*)", t):
                if name.startswith("g_") or re.search(rf"^\s*static [\w:]+\s*\*\s*{name}\b", t, re.M):
                    bad.append(f"{os.path.basename(p)}: {name}")
        self.assertEqual(bad, [])

    def test_a_layer_that_runs_again_is_counted_once(self):
        b = body(read("ds41_moe.cpp"), "bool gpu_run_chunk(")
        self.assertEqual(b.count("rebal_count("), 1)
        self.assertNotIn("return false", b[b.index("rebal_count("):])

    def test_a_pass_has_its_read_buffer_before_it_starts(self):
        t = read("ds41_moe.cpp")
        self.assertNotIn("ftmp.resize", t)
        for f in ("bool gpu_run_n(", "bool gpu_run_n_ex("):
            b = body(t, f)
            self.assertLess(b.index("if (!pass_reads_fit("), b.index("im.pf_n"), f)
            self.assertNotIn("reserve_ftmp(", b, f)
        for f in ("bool Ds41MoeTier::run_multi(", "bool Ds41MoeTier::run_multi_to_dev("):
            self.assertIn("if (!gpu_run(", body(t, f), f)   # a pass that is refused runs token by token


if __name__ == "__main__":
    unittest.main()
