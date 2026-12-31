"""make_default.py on copies of the files, and ds41_local.measured_defaults: which PC gets what, the user's setting wins."""
import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import ds41_local as L  # noqa: E402
import make_default as M  # noqa: E402

CARD = {"VRAM_MIB": "24576"}


def files():
    out = {}
    for p in (M.LOCAL, M.TEST, M.DETAILS, M.CHANGES):
        with open(os.path.join(ROOT, p), encoding="utf-8", newline="") as f:
            out[p] = f.read()
    return out


def rows(text):
    return ast.literal_eval(re.search(r"^MEASURED = (\(.*?^\))", text.replace("\r\n", "\n"), re.M | re.S).group(1))


def on_top(n, c):
    """`n` for the PCs `c`, with what it was measured on top of"""
    if n in M.REPEAT_TEXT:      # one setting
        return " ".join(f"{x}:{c}" for x in M.REPEAT_TEXT)
    return (on_top(M.OVER[n], c) + " " if M.OVER.get(n) in LEFT else "") + f"{n}:{c}"


def pcs(n):
    """the lists of PCs a switch can be given"""
    if n in M.REPEAT_TEXT:
        return "192", "96,128,192"
    small = "64,96,128" + ("" if n in M.ONE_CARD else "+2gpu")
    return ("all",) if n == "LOOP_RECOVERY" else ("64", "64,96,128", small) if n in M.DRIVE else \
        ("192", "64,96,128", "all" + ("" if n in M.ONE_CARD else "+2gpu"))


def free(n):
    """can `n` be given to any PC, beside the defaults there are already?"""
    on = {r[0][7:]: r[2] for r in L.MEASURED}
    return not any(n in p and (set(p) - {n}) & set(on) for p in M.NOT_BOTH) and \
        (n not in M.OVER or (free(M.OVER[n]) if M.OVER[n] in LEFT else on[M.OVER[n]] == ("all",) and M.OVER[n] not in ONE))


def everything():
    """every switch that is left and free, but for the second one of two that exclude each other"""
    return " ".join(f"{n}:{'64,96,128' if n in M.DRIVE else '96,128,192' if n in M.REPEAT_TEXT else 'all'}" for n in LEFT if free(n) and n not in {b for _, b in M.NOT_BOTH})


ONE = {r[0][7:] for r in L.MEASURED if not r[4]}   # defaults, but not beside a second card
LEFT = [n for n in M.SWITCHES if "STRATA_" + n not in {r[0] for r in L.MEASURED}]   # not a default yet


class MakeDefault(unittest.TestCase):
    def apply(self, text):
        old = files()
        new = M.edit(old, M.parse(text))
        for p in new:
            self.assertEqual(new[p].count("\n"), new[p].count("\r\n") or new[p].count("\n"), p)   # line ends kept
        return old, new

    def suite(self, new):
        """serve/test_launcher_knobs.py on a copy with the edited files"""
        with tempfile.TemporaryDirectory() as d:
            for p in ("Start DeepSeek.bat", "tools/v41/serve/ds41-engine.sh", "serve/test_launcher_knobs.py"):
                os.makedirs(os.path.dirname(os.path.join(d, p)), exist_ok=True)
                shutil.copyfile(os.path.join(ROOT, p), os.path.join(d, p))
            for n in os.listdir(HERE):
                if n.startswith("strata-ds41") and n.endswith("-win.json"):
                    shutil.copyfile(os.path.join(HERE, n), os.path.join(d, "tools/v41/serve", n))
            for p in new:
                os.makedirs(os.path.dirname(os.path.join(d, p)), exist_ok=True)
                with open(os.path.join(d, p), "w", encoding="utf-8", newline="") as f:
                    f.write(new[p])
            compile(new[M.LOCAL], "ds41_local.py", "exec")
            r = subprocess.run([sys.executable, "serve/test_launcher_knobs.py"], cwd=d, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-1500:])

    def test_each_switch_alone(self):
        for n in filter(free, LEFT):
            for c in pcs(n):
                with self.subTest(n + ":" + c):
                    old, new = self.apply(on_top(n, c))
                    self.assertIn(("STRATA_" + n, M.SWITCHES[n][0]), [r[:2] for r in rows(new[M.LOCAL])])
                    for p in (M.LOCAL, M.DETAILS, M.CHANGES):
                        self.assertNotEqual(new[p], old[p], p)
                    self.assertNotIn(f'"STRATA_{n}"', new[M.TEST].split("off = (")[1].split("sh = script()")[0])
                    self.assertFalse(re.search(rf"`STRATA_{n}` \| off|`STRATA_{n}=[\d./]+`(?: or `\d`)? \((?:off|default 0)", new[M.DETAILS]))
                    mine = [b for b in re.split(r"\r?\n(?=- |  - |\| |\r?\n|`STRATA_)", new[M.DETAILS]) if re.match(rf"\s*(- )?(\| )?`STRATA_{n}\b", b)]
                    for b in mine:   # nothing that says "not measured" is left in its own entry
                        self.assertNotRegex(b, r"(?i)(?<!quality )not (compiled or )?measured (in the engine )?yet|new, not")
                    self.assertFalse(re.search(rf"[Oo]ff by default[^`\n]*`STRATA_{n}=", new[M.CHANGES]))
                    for m in re.finditer(rf"^- (?:(?!\r?\n *- |STRATA_).)*`STRATA_{n}=", new[M.CHANGES], re.M | re.S):
                        self.assertNotRegex(m.group(0), r"opt-in switch(?!; measured)|not measured yet:")

    def test_all_together_pass_the_launcher_suite(self):
        if LEFT:
            self.suite(self.apply(everything())[1] if everything() else files())

    def test_the_setting_for_many_questions_and_the_list_agree(self):
        self.assertEqual(tuple("STRATA_" + n for n in M.REPEAT_TEXT), L.REPEAT_TEXT)
        both = lambda c, t=None: f"SHARED_PREFIX_FINE:{c} SHARED_PREFIX_TOP:{t or c}"      # noqa: E731
        for bad in (both("all"), both("64"), both("64,96"), both("192+2gpu"), both("96,128,192", "96"), "SHARED_PREFIX_FINE:192", "SHARED_PREFIX_TOP:192"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                M.parse(bad)
        if not set(M.REPEAT_TEXT) <= set(LEFT):
            return
        for c, on, words in (("96,128,192", (False, True, True, True), "96, 128 and 192 GB of RAM"), ("96", (False, True, False, False), "96 GB of RAM")):
            _, new = self.apply(both(c))
            with mock.patch.object(L, "MEASURED", rows(new[M.LOCAL])):
                self.assertEqual(tuple(L.repeat_text_auto(r) for r in (63.8, 95.8, 127.7, 191.8)), on)
            self.assertIn("`auto` (the default): on with " + words, new[M.DETAILS])
            self.assertIn("**Automatic**, the default, is on with " + words, new[M.CHANGES])
            self.assertIn("(the Setup page or `DS41_REPEAT_TEXT=off` turns it off)", new[M.DETAILS])

    def test_the_order_of_the_list_does_not_matter(self):
        if set(LEFT) != set(M.SWITCHES):
            return
        got = rows(self.apply("SPLIT_CLOCK:192 XQ_EARLY:all CPU_SHARE_FIRST:all POOL_DEP:all SHEXP_EARLY:all SPLIT_LIVE:all")[1][M.LOCAL])
        self.assertEqual([r[0][7:] for r in got], ["SHEXP_EARLY", "SPLIT_LIVE", "XQ_EARLY", "CPU_SHARE_FIRST", "POOL_DEP", "SPLIT_CLOCK"])
        self.assertEqual(M.parse("GU2:64,96,128,192"), M.parse("GU2:all"))
        for bad in ("CPU_SHARE_FIRST:192 SPLIT_LIVE:192 POOL_DEP:64", "SPLIT_LIVE:192 SPLIT_CLOCK:192", "XQ_EARLY:192",
                    "SHARED_PREFIX_TOP:all", "SHEXP_EARLY:64 XQ_EARLY:all", "SPLIT_LIVE:all CPU_SHARE_FIRST:64,192 CPU_SHARE_MID:all",
                    "D3_SPEC_YIELD:all", "FG_PART_DMA:128,192", "KV_START:192+2gpu", "LATE:192+2gpu", "LATE=0.2/x:192", "GU2=1/2:all"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                self.apply(bad)
        self.apply("SPLIT_LIVE:all CPU_SHARE_FIRST:192 CPU_SHARE_MID:64,96,128")   # one of the two on each PC

    def test_which_pc_gets_what_of_a_likely_list(self):
        """the row of each switch as a PC sees it: small cards keep the memory, small PCs get the drive's switches"""
        if set(LEFT) != set(M.SWITCHES):
            return
        got = rows(self.apply("SPLIT_LIVE:all CPU_SHARE_FIRST:all D3_SPEC_YIELD:64,96,128 FG_PART_DMA:64,96,128 SHEXP_EARLY:all GU2:all "
                              "CACHE_PARK:all STAGE_AHEAD:192 KV_START:all LATE:192 KEEP_COUNT:all")[1][M.LOCAL])
        every = {"SPLIT_LIVE", "CPU_SHARE_FIRST", "POOL_DEP", "SHEXP_EARLY", "GU2"}
        drive, big = {"D3_SPEC_YIELD", "FG_PART_DMA"}, {"CACHE_PARK", "KV_START", "KEEP_COUNT"}
        with mock.patch.object(L, "MEASURED", got):
            for ram, mib, want in ((191.8, 24576, every | big | {"STAGE_AHEAD", "LATE"}), (191.8, 12288, every | {"LATE"}),
                                   (191.8, 16376, every | {"LATE"}), (127.7, 24564, every | big | drive), (63.8, 12282, every | drive),
                                   (95.8, 16376, every | drive)):
                with self.subTest(f"{ram} GB, {mib} MiB"):
                    self.assertEqual({k[7:] for k in L.measured_defaults(ram, {"VRAM_MIB": str(mib)})}, want)
            self.assertEqual(L.measured_defaults(191.8, {"VRAM_MIB": "24576"}, True), {})   # measured with one card

    def test_a_small_card_does_not_get_what_was_measured_on_a_big_one(self):
        if set(LEFT) != set(M.SWITCHES):
            return
        got, least = rows(self.apply("LRU_FREQ:all SUM_ONE:all")[1][M.LOCAL]), M.SWITCHES["LRU_FREQ"][1]
        with mock.patch.object(L, "MEASURED", got):
            for mib in (12288, 16376, 24576, 32607):
                self.assertEqual(set(L.measured_defaults(127.7, {"VRAM_MIB": str(mib)})),
                                 {"STRATA_SUM_ONE"} | ({"STRATA_LRU_FREQ"} if mib >= least else set()), mib)

    def test_what_it_refuses(self):
        for bad in ("SPLIT_LIVE", "SPLIT_LIVE:48", "NOPE:all", "SPLIT_LIVE:all SPLIT_LIVE:64", "SPLIT_LIVE=0:all",
                    "PF_AHEAD=x:all", "LOOP_RECOVERY=recover:all", "SPLIT_LIVE:all+3gpu", "ENGRAM_EARLY:192", "POOL_DEP:192"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                M.parse(bad)
        n = next((n for n in LEFT if free(n) and n not in M.OVER and n not in M.DRIVE), None)
        if n:
            with self.assertRaises(SystemExit):   # on already
                M.edit(self.apply(n + ":all")[1], M.parse(n + ":all"))

    def test_the_processors_early_start_is_a_pair_over_the_split(self):
        if not {"CPU_SHARE_FIRST", "SPLIT_LIVE"} <= set(LEFT):
            return
        for bad in ("CPU_SHARE_FIRST:192", "SPLIT_LIVE:128 CPU_SHARE_FIRST:192", "SPLIT_LIVE:192 CPU_SHARE_FIRST:all",
                    "PF_EARLY:192", "SPLIT_LIVE:128 PF_EARLY:192", "SPLIT_LIVE:all CPU_SHARE_FIRST:192+2gpu"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                self.apply(bad)
        _, new = self.apply("SPLIT_LIVE:all CPU_SHARE_FIRST:192")
        self.assertEqual(rows(new[M.LOCAL])[-2:], (("STRATA_CPU_SHARE_FIRST", "1", ("192",), 0, False), ("STRATA_POOL_DEP", "1", ("192",), 0, False)))
        self.assertIn("| `STRATA_POOL_DEP` | **on**, `1`: 192 GB PCs", new[M.DETAILS])
        self.assertNotIn("no gain measured in the engine", new[M.DETAILS])
        self.assertNotIn('"STRATA_POOL_DEP"', new[M.TEST])
        self.suite(new)

    def test_the_launchers_own_value_does_not_block_indexer_cand(self):
        """the engine refuses STRATA_INDEXER_CAND only above the candidate blocks' rows (2,048 blocks of 8): each
        launcher's STRATA_PASS_CAP_MIN, raised to a power of two, stays at or below them"""
        def read(p):
            with open(os.path.join(ROOT, p), encoding="utf-8") as f:
                return f.read()
        engine = read("tools/v41/engine/ds41_dense.cpp").split("indexer_cand_why_not(const", 1)[1].split("\n}", 1)[0]
        self.assertRegex(engine, r'getenv\("STRATA_PASS_CAP_MIN"\); v && !ds41_cand::floor_ok\(')
        seen = {"bat": re.findall(r"^set STRATA_PASS_CAP_MIN=(\d+)", read("Start DeepSeek.bat"), re.M),
                "sh": re.findall(r"STRATA_PASS_CAP_MIN:-(\d+)", read("tools/v41/serve/ds41-engine.sh"))}
        for n in os.listdir(HERE):
            if n.startswith("strata-ds41") and n.endswith("-win.json"):
                seen[n] = re.findall(r'"STRATA_PASS_CAP_MIN": "(\d+)"', read("tools/v41/serve/" + n))
        for n, v in seen.items():
            self.assertEqual(len(v), 1, n)
            self.assertLessEqual(1 << max(0, int(v[0]) - 1).bit_length(), 2048 * 8, n)


class MeasuredDefaults(unittest.TestCase):
    ROWS = (("STRATA_PREFILL_READAHEAD_FIT", "1", ("128", "192"), 0, False), ("STRATA_KEEP_COUNT", "1", ("all",), 20000, False),
            ("STRATA_CHUNK_BOUNCE_MIB", "256", ("128",), 0, True), ("STRATA_KV_GATHER", "1", ("all",), 0, True),
            ("STRATA_LOOP_RECOVERY", "answer", ("all",), 0, True))

    def test_the_rows_in_use(self):
        for name, value, classes, mib, second in L.MEASURED:
            self.assertIn(name.replace("STRATA_", "", 1), {*M.SWITCHES, *M.WITH.values()})
            self.assertTrue(classes == ("all",) or set(classes) <= set(L.RAM_CLASSES), name)

    def test_which_pc(self):
        with mock.patch.object(L, "MEASURED", self.ROWS):
            got = lambda ram, env=CARD, second=False: {k[7:] for k in L.measured_defaults(ram, env, second)}
            every = {"KEEP_COUNT", "KV_GATHER", "LOOP_RECOVERY"}
            self.assertEqual(got(63.8), every)
            self.assertEqual(got(95.8), every)
            self.assertEqual(got(127.7), every | {"PREFILL_READAHEAD_FIT", "CHUNK_BOUNCE_MIB"})
            self.assertEqual(got(191.8), every | {"PREFILL_READAHEAD_FIT"})
            self.assertEqual(got(127.7, CARD, True), {"CHUNK_BOUNCE_MIB", "KV_GATHER", "LOOP_RECOVERY"})
            for v in ("12288", ""):
                self.assertNotIn("KEEP_COUNT", got(191.8, {"VRAM_MIB": v}))

    def test_the_users_own_value_wins(self):
        with mock.patch.object(L, "MEASURED", self.ROWS):
            for name in [r[0] for r in self.ROWS] + ["STRATA_P3_KVGATHER"]:
                for v in ("0", "7"):
                    self.assertNotIn(name.replace("P3_KVGATHER", "KV_GATHER"), L.measured_defaults(127.7, {**CARD, name: v}))

    def expand(self, cfg=None, total=127.7, rows_=None, page=dict, ck=None, **env):
        import gguf_head as H
        keep = {k: v for k, v in os.environ.items() if not k.startswith(("DS41_", "STRATA_"))}
        keep.update({"DS41_GGUF": "G:/none/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf", "DS41_ENGRAM": "x",
                     "DS41_BUILD": "x", "DS41_MODELS": "G:/none", **CARD, **env})
        rows_ = self.ROWS if rows_ is None else rows_
        with mock.patch.dict(os.environ, keep, clear=True), mock.patch.object(L, "total_ram_gib", lambda: total), \
                mock.patch.object(L, "page_settings", page), mock.patch.object(L, "MEASURED", rows_), \
                mock.patch.object(L, "CK", {**L.CK, **({"id": ck} if ck else {})}), \
                mock.patch.object(H, "tensor_types", lambda p: {"blk.3.ffn_gate_exps.weight": 16}), \
                mock.patch.object(H, "expert_gib", lambda p: 146.1), mock.patch.dict(L.ENGINE_ENV, {}, clear=True):
            return L.expand({"args": ["--arena-gib", "auto"], **(cfg or {})})

    def test_what_changes_answers_stays_with_1214s_standard_setting(self):
        self.assertEqual({"STRATA_" + n for n, s in M.SWITCHES.items() if s[2] == M.LOSSY}, set(L.CHANGES_ANSWERS))
        lossy = tuple((n, "0.2", ("all",), 0, False) for n in L.CHANGES_ANSWERS) + (("STRATA_GU2", "2", ("all",), 0, True),)
        on = lambda **k: {n for n in (*L.CHANGES_ANSWERS, "STRATA_GU2") if n in self.expand(rows_=lossy, **k)["env"]}   # noqa: E731
        self.assertEqual(on(ck="1214"), {*L.CHANGES_ANSWERS, "STRATA_GU2"})
        self.assertEqual(on(ck="1214", page=lambda: {"mode": "fast"}), {*L.CHANGES_ANSWERS, "STRATA_GU2"})
        for how in ({"ck": "1017"}, {"ck": "1214", "page": lambda: {"mode": "balanced"}}, {"ck": "1214", "page": lambda: {"mode": "exact"}}):
            self.assertEqual(on(**how), {"STRATA_GU2"})

    def test_through_the_launchers_config(self):
        c = self.expand()
        self.assertEqual(c["env"]["STRATA_CHUNK_BOUNCE_MIB"], "256")   # over the launcher's own 1024
        self.assertEqual(c["env"]["STRATA_PREFILL_READAHEAD_FIT"], "1")
        self.assertEqual(c["reasoning_loop_recovery"], "answer")
        self.assertNotIn("STRATA_LOOP_RECOVERY", c["env"])
        c = self.expand(total=191.8)
        self.assertEqual(c["env"]["STRATA_CHUNK_BOUNCE_MIB"], "1024")
        c = self.expand({"reasoning_loop_recovery": False, "env": {"STRATA_KEEP_COUNT": "0"}}, STRATA_PREFILL_READAHEAD_FIT="0",
                        STRATA_CHUNK_BOUNCE_MIB="512")
        self.assertIs(c["reasoning_loop_recovery"], False)
        self.assertEqual(c["env"]["STRATA_KEEP_COUNT"], "0")
        self.assertNotIn("STRATA_PREFILL_READAHEAD_FIT", c["env"])      # the engine sees the environment's 0
        self.assertNotIn("STRATA_CHUNK_BOUNCE_MIB", c["env"])
        self.assertNotIn("reasoning_loop_recovery", self.expand(STRATA_LOOP_RECOVERY="0"))


if __name__ == "__main__":
    unittest.main()
