"""ds41_local.prompt_profile: the prompt-speed settings by whether the routed experts fit the RAM arena.

    python tools/v41/serve/test_ds41_local.py      (no GPU, no model files)
"""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds41_local as L  # noqa: E402


class FullArena(unittest.TestCase):
    """192 GB and UD-IQ2_XXS: the arena holds every expert (146.1 GiB in the file, 146.4 as loaded), at most 147 GiB"""
    def test_cap(self):
        for total in (170, 191.8, 255.8):
            self.assertEqual(L.full_arena(146.1, total), 147, total)
        self.assertEqual(L.full_arena(146.1, 166), 146)       # 20 GiB stay back
        self.assertEqual(L.full_arena(141.2, 191.8), 146)     # smaller experts: their size + 4
        self.assertEqual(L.full_arena(149.0, 191.8), 147)

    def expand(self, experts, name="DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf", total=191.8, **env):
        """the --arena-gib the launcher gives the engine for this file on a PC with `total` GiB of RAM"""
        import gguf_head as H
        keep = {k: v for k, v in os.environ.items() if not k.startswith(("DS41_", "STRATA_"))}
        keep.update({"DS41_GGUF": "G:/none/" + name, "DS41_ENGRAM": "x", "DS41_BUILD": "x", "DS41_MODELS": "G:/none", **env})
        with mock.patch.dict(os.environ, keep, clear=True), mock.patch.object(L, "total_ram_gib", lambda: total), \
                mock.patch.object(L, "page_settings", dict), mock.patch.object(H, "tensor_types", lambda p: {"blk.3.ffn_gate_exps.weight": 16}), \
                mock.patch.object(H, "expert_gib", lambda p: experts), mock.patch.dict(L.ENGINE_ENV, {}, clear=True):
            a = L.expand({"args": ["--arena-gib", "auto"]})["args"]
        return float(a[a.index("--arena-gib") + 1])

    def test_the_launcher_uses_it(self):
        self.assertEqual(self.expand(146.1), 147)
        self.assertEqual(self.expand(146.1, DS41_ARENA_GIB="150"), 150)   # a size of the user's wins
        self.assertEqual(self.expand(146.1, DS41_LOW_RAM="1"), 110)
        self.assertEqual(self.expand(120.5), 140)                         # they fit the usual arena
        self.assertEqual(self.expand(146.1, total=127.7), 95)             # 128 GB: 32 GiB kept back, as before


class SmallPcPrompts(unittest.TestCase):
    """small_pc_prompts: 24 GB card, 1214 UD-IQ1_M / UD-IQ2_XXS, experts on the drive; each part behind its switch"""
    G = "G:\\m\\DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf"
    E = {"VRAM_MIB": "24576", "STRATA_CHUNK_CPU": "3", "STRATA_CHUNK_CPU_BIG": "6", "STRATA_CHUNK_CPU_MAXN": "16384"}

    def on(self, ahead=True, cpu=True):
        return mock.patch.multiple(L, SMALL_PC_READ_AHEAD=("64", "96") if ahead else (), SMALL_PC_CHUNK_CPU=cpu)

    def test_as_shipped(self):
        """the read-ahead on each RAM size it was measured on, for the 2-bit and the 1-bit file; the processor's part off"""
        q2 = self.G.replace("IQ1_M", "IQ2_XXS")
        self.assertIn("64", L.SMALL_PC_READ_AHEAD)
        self.assertFalse(L.SMALL_PC_CHUNK_CPU)
        for c, ram in (("64", 63.8), ("96", 95.7), ("128", 127.7), ("192", 191.8)):
            for g in (self.G, q2):
                self.assertEqual(L.small_pc_prompts(ram, True, g, "1214", self.E), L.SMALL_READ_AHEAD_ENV if c in L.SMALL_PC_READ_AHEAD else {}, (ram, g))
        for g, vram in ((self.G.replace("IQ1_M", "IQ3_XXS"), "24576"), (q2, "12288"), (q2, "16376"), (q2, "")):
            self.assertEqual(L.small_pc_prompts(63.8, True, g, "1214", {**self.E, "VRAM_MIB": vram}), {}, (g, vram))
        self.assertEqual(L.small_pc_prompts(59.4, True, q2, "1214", self.E), {})
        self.assertEqual(L.small_pc_prompts(63.8, True, q2, "1214", {**self.E, "STRATA_BM_PREFILL_READAHEAD": "0"}), {})

    def test_each_switch(self):
        for ram in (63.8, 95.7):
            with self.on(False, False):
                self.assertEqual(L.small_pc_prompts(ram, True, self.G, "1214", self.E), {})
            with self.on(True, False):
                self.assertEqual(L.small_pc_prompts(ram, True, self.G, "1214", self.E), L.SMALL_READ_AHEAD_ENV)
            with self.on(False, True):
                self.assertEqual(L.small_pc_prompts(ram, True, self.G, "1214", self.E),
                                 {"STRATA_CHUNK_CPU": "3", "STRATA_CHUNK_CPU_BIG": "6", "STRATA_CHUNK_CPU_MAXN": "6144"})

    def test_only_there(self):
        with self.on():
            for ram, tier, g, ck, vram in ((127.7, True, self.G, "1214", "24576"), (191.8, True, self.G, "1214", "24576"),
                                           (48, True, self.G, "1214", "24576"), (63.8, False, self.G, "1214", "24576"),
                                           (63.8, True, self.G.replace("IQ1_M", "IQ3_XXS"), "1214", "24576"), (63.8, True, None, "1214", "24576"),
                                           (63.8, True, self.G, "1017", "24576"), (63.8, True, self.G, "1214", "12288"),
                                           (63.8, True, self.G, "1214", "")):
                self.assertEqual(L.small_pc_prompts(ram, tier, g, ck, {**self.E, "VRAM_MIB": vram}), {}, (ram, tier, g, ck, vram))
            self.assertEqual(L.small_pc_prompts(63.8, True, self.G.replace("IQ1_M", "IQ2_XXS"), "1214", self.E), L.SMALL_READ_AHEAD_ENV)   # not the processor's part
            self.assertEqual(L.small_pc_prompts(63.8, True, self.G, "1214", {**self.E, "DS41_EXL3": "x"}), {})
            self.assertEqual(L.small_pc_prompts(63.8, True, self.G, "1214", self.E, True), {})   # a second card holds experts

    def test_the_users_values_win(self):
        with self.on():
            e = L.small_pc_prompts(63.8, True, self.G, "1214", {**self.E, "STRATA_CHUNK_CPU": "0", "STRATA_PREFILL_READAHEAD_NARROW": "0"})
            self.assertEqual(e, {k: v for k, v in L.SMALL_READ_AHEAD_ENV.items() if k != "STRATA_PREFILL_READAHEAD_NARROW"})
            self.assertEqual(L.small_pc_prompts(63.8, True, self.G, "1214", {**self.E, "STRATA_BM_PREFILL_READAHEAD": "0"}),
                             L.SMALL_CHUNK_CPU_ENV)

    def test_never_more_pinned_ram_than_before(self):
        def pinned(user):      # GiB: two pieces for the reads on demand, two for the read-ahead
            env = {**user, **L.small_pc_prompts(63.8, True, self.G, "1214", {**self.E, **user})}
            return 2 * (int(env.get("MIMO_CHUNK_STAGE_MIB", 1024)) + int(env.get("STRATA_BM_PREFILL_READAHEAD_MIB", 768))) / 1024
        with self.on():
            for user in ({}, {"MIMO_CHUNK_STAGE_MIB": "1024"}, {"MIMO_CHUNK_STAGE_MIB": "512"}, {"MIMO_CHUNK_STAGE_MIB": "128"},
                         {"STRATA_BM_PREFILL_READAHEAD_MIB": "768"}):
                self.assertLessEqual(pinned(user), 3.5, user)
            self.assertEqual(pinned({"MIMO_CHUNK_STAGE_MIB": "1024", "STRATA_BM_PREFILL_READAHEAD_MIB": "1536"}), 5)   # both the user's own

    def test_the_launcher_uses_it(self):
        import gguf_head as H
        keep = {k: v for k, v in os.environ.items() if not k.startswith(("DS41_", "STRATA_", "MIMO_"))}
        keep.update({**self.E, "DS41_GGUF": self.G, "DS41_CHECKPOINT": "1214", "DS41_ENGRAM": "x", "DS41_BUILD": "x", "DS41_MODELS": "G:/none"})

        def env(total, own=None):
            with mock.patch.dict(os.environ, keep, clear=True), mock.patch.object(L, "total_ram_gib", lambda: total), \
                    mock.patch.object(L, "page_settings", dict), mock.patch.object(H, "tensor_types", lambda p: {"blk.3.ffn_gate_exps.weight": 16}), \
                    mock.patch.object(H, "expert_gib", lambda p: 123.1), mock.patch.dict(L.ENGINE_ENV, {}, clear=True):
                return L.expand({"args": ["--arena-gib", "auto"], **({"env": own} if own else {})})["env"]
        with self.on(False, False):
            off = env(63.8)
            self.assertEqual(off["STRATA_CHUNK_CPU"], "0")
            self.assertNotIn("STRATA_PREFILL_READAHEAD_NARROW", off)
            big = env(191.8)
        with self.on():
            self.assertEqual(env(63.8), {**off, **L.SMALL_READ_AHEAD_ENV, **L.SMALL_CHUNK_CPU_ENV})
            self.assertEqual(env(191.8), big)
            # a value in the config's own "env" wins over the launcher's 3 and over this
            e = env(63.8, {"STRATA_CHUNK_CPU": "0"})
            self.assertEqual(e["STRATA_CHUNK_CPU"], "0")
            self.assertNotIn("STRATA_CHUNK_CPU_MAXN", e)
            self.assertEqual(env(63.8, {"STRATA_CHUNK_CPU": "5"})["STRATA_CHUNK_CPU"], "5")
            self.assertEqual(env(63.8, {"STRATA_CHUNK_CPU_MAXN": "2048"})["STRATA_CHUNK_CPU_MAXN"], "2048")


class PageWeb(unittest.TestCase):
    """the Setup tab's web search choice -> the config's "web_tools" block"""
    def web(self, w, cfg=None):
        cfg = cfg if cfg is not None else {}
        L.page_web(cfg, {"web_search": w})
        return cfg.get("web_tools")

    def test_off_and_unknown_add_nothing(self):
        for w in ({"search": "off"}, {}, {"search": "google"}, "x"):
            self.assertIsNone(self.web(w))

    def test_keenable_with_and_without_a_key(self):
        self.assertEqual(self.web({"search": "keenable", "fetch": True, "keys": {}}),
                         {"search": "keenable", "fetch": True})
        self.assertEqual(self.web({"search": "keenable", "keys": {"keenable": "K", "brave": "B"}}),
                         {"search": "keenable", "fetch": False, "keenable_api_key": "K"})

    def test_brave_tavily_searxng(self):
        self.assertEqual(self.web({"search": "brave", "keys": {"brave": "B"}})["brave_api_key"], "B")
        self.assertEqual(self.web({"search": "tavily", "keys": {"tavily": "T"}})["tavily_api_key"], "T")
        self.assertEqual(self.web({"search": "searxng", "searxng_url": "http://s:1"})["searxng_url"], "http://s:1")

    def test_missing_key_or_address_starts_without_search(self):
        self.assertIsNone(self.web({"search": "brave", "keys": {}}))
        self.assertIsNone(self.web({"search": "searxng"}))

    def test_the_configs_own_block_wins(self):
        own = {"search": "searxng", "searxng_url": "http://mine"}
        self.assertEqual(self.web({"search": "keenable"}, {"web_tools": own}), own)

    def test_the_block_passes_the_servers_check(self):
        sys.path.insert(0, L.ROOT)
        from serve import websearch as W
        try:
            for w in ({"search": "keenable"}, {"search": "brave", "keys": {"brave": "B"}, "fetch": True},
                      {"search": "searxng", "searxng_url": "http://127.0.0.1:8888"}):
                self.assertEqual(W.configure(self.web(w))["search"], w["search"])
        finally:
            W.configure(None)


class PromptProfile(unittest.TestCase):
    def test_file_tier_wide_from_6144_and_read_ahead(self):   # 64 GB, UD-IQ1_S: arena 36 GiB
        env, line = L.prompt_profile(36.0, 120.5, {})
        self.assertEqual(env, {"STRATA_WIDE_PROMPT": "1", "STRATA_WIDE_PROMPT_MIN": "6144",
                               "STRATA_BM_PREFILL_READAHEAD": "1", "STRATA_ENGRAM_READAHEAD": "1"})
        self.assertIn("read-ahead", line)
        self.assertIn("file tier", line)

    def test_no_file_tier_wide_from_16384_no_read_ahead(self):   # 192 GB, UD-IQ2_XXS: arena 147 >= 146.1 GiB
        env, line = L.prompt_profile(147.0, 146.1, {})
        self.assertEqual(env, {"STRATA_WIDE_PROMPT": "1", "STRATA_WIDE_PROMPT_MIN": "16384"})
        self.assertIn("no file tier", line)
        self.assertIn("no read-ahead", line)

    def test_no_file_tier_on_a_card_of_24_gb_or_more(self):   # 192 GB + RTX 3090: wide from 11008, 256 MiB pieces
        env, line = L.prompt_profile(147.0, 146.1, {"VRAM_MIB": "24576"})
        self.assertEqual(env, {"STRATA_WIDE_PROMPT": "1", "STRATA_WIDE_PROMPT_MIN": "11008", "MIMO_CHUNK_STAGE_MIB": "256"})
        self.assertIn("wide prompt from 11008 tokens", line)
        for v in ("24463", "24564", "32607", "49140"):   # 5090 laptop, 4090, 5090, 48 GB
            self.assertEqual(L.prompt_profile(147.0, 146.1, {"VRAM_MIB": v})[0], env, v)
        for v in ("12288", "16384", ""):
            self.assertEqual(L.prompt_profile(147.0, 146.1, {"VRAM_MIB": v})[0]["STRATA_WIDE_PROMPT_MIN"], "16384")
        self.assertNotIn("MIMO_CHUNK_STAGE_MIB", L.prompt_profile(130.0, 146.1, {"VRAM_MIB": "24576"})[0])   # a file tier: as before
        env, line = L.prompt_profile(147.0, 146.1, {"VRAM_MIB": "24576", "MIMO_CHUNK_STAGE_MIB": "1024"})
        self.assertNotIn("MIMO_CHUNK_STAGE_MIB", env)
        self.assertIn("yours kept: MIMO_CHUNK_STAGE_MIB=1024", line)

    def test_equal_sizes_count_as_fitting(self):
        self.assertNotIn("STRATA_BM_PREFILL_READAHEAD", L.prompt_profile(146.0, 146.0, {})[0])

    def test_unknown_size_takes_the_file_tier_profile(self):   # EXL3 experts, or an unreadable header
        self.assertEqual(L.prompt_profile(140.0, None, {})[0]["STRATA_BM_PREFILL_READAHEAD"], "1")
        self.assertEqual(L.prompt_profile(None, 146.1, {})[0]["STRATA_WIDE_PROMPT_MIN"], "6144")

    def test_the_users_own_values_are_kept(self):
        user = {"STRATA_BM_PREFILL_READAHEAD": "0", "STRATA_WIDE_PROMPT_MIN": "8192"}
        env, line = L.prompt_profile(36.0, 120.5, user)
        self.assertEqual(env, {"STRATA_WIDE_PROMPT": "1", "STRATA_ENGRAM_READAHEAD": "1"})   # only what the user did not set
        self.assertIn("yours kept: STRATA_WIDE_PROMPT_MIN=8192, STRATA_BM_PREFILL_READAHEAD=0", line)
        env, _ = L.prompt_profile(150.0, 146.1, {"STRATA_WIDE_PROMPT": "0"})
        self.assertEqual(env, {"STRATA_WIDE_PROMPT_MIN": "16384"})

    def test_the_launcher_no_longer_sets_them(self):
        bat = os.path.join(L.ROOT, "Start DeepSeek.bat")
        with open(bat, "rb") as f:
            text = f.read()
        for name in L.PROMPT_VARS:
            self.assertNotIn(b"\r\nset " + name.encode() + b"=", text)
        self.assertNotIn(b"\n", text.replace(b"\r\n", b""))   # still CRLF


class PromptBatch(unittest.TestCase):   # the prompt batch width on Windows
    ARGS = ["--arena-gib", "36", "--prompt-batch", "16384", "--rank", "x"]

    def test_sweep_default_is_off_until_the_md5_gate(self):
        self.assertEqual(L.PROMPT_SWEEP_PB, 0)
        self.assertEqual(L.prompt_batch(self.ARGS, True, True, False, {}), (None, None))

    def test_file_tier_wide_raises_when_asked(self):
        pb, line = L.prompt_batch(self.ARGS, True, True, False, {"STRATA_PROMPT_SWEEP_PB": "32768"})
        self.assertEqual(pb, 32768)
        self.assertIn("STRATA_PROMPT_SWEEP_PB=0", line)

    def test_a_raised_width_turns_on_the_counted_budget(self):
        self.assertEqual(L.sweep_fit_env(16384, 32768, {}), {"STRATA_PROMPT_SWEEP_FIT": "1",
                                                             "STRATA_PROMPT_SWEEP_SLACK_GIB": "0.3"})
        self.assertEqual(L.sweep_fit_env(16384, 32768, {"STRATA_PROMPT_SWEEP_FIT": "0"}), {})   # the user's kept
        self.assertEqual(L.sweep_fit_env(16384, 8192, {}), {})    # lowered: the old width rule
        self.assertEqual(L.sweep_fit_env(16384, 16384, {}), {})
        self.assertEqual(L.sweep_fit_env(16384, None, {}), {})
        self.assertEqual(L.sweep_fit_env(None, 32768, {}), {})

    def test_no_file_tier_keeps_16384(self):
        self.assertEqual(L.prompt_batch(self.ARGS, False, True, False, {}), (None, None))

    def test_not_wide_or_big_experts_keep_the_config(self):
        self.assertEqual(L.prompt_batch(self.ARGS, True, False, False, {}), (None, None))
        self.assertEqual(L.prompt_batch(self.ARGS, True, True, True, {}), (None, None))

    def test_sweep_knob_sets_the_width_and_zero_turns_it_off(self):
        self.assertEqual(L.prompt_batch(self.ARGS, True, True, False, {"STRATA_PROMPT_SWEEP_PB": "24576"})[0], 24576)
        self.assertEqual(L.prompt_batch(self.ARGS, True, True, False, {"STRATA_PROMPT_SWEEP_PB": "0"}), (None, None))
        # it only raises: a smaller value leaves the config's
        self.assertEqual(L.prompt_batch(self.ARGS, True, True, False, {"STRATA_PROMPT_SWEEP_PB": "8192"}), (None, None))

    def test_ds41_prompt_batch_wins_both_ways(self):
        for env in ({"DS41_PROMPT_BATCH": "32768"}, {"STRATA_PROMPT_BATCH": "32768"}):
            pb, line = L.prompt_batch(self.ARGS, False, False, True, env)   # no file tier, not wide, big experts
            self.assertEqual(pb, 32768)
            self.assertIn(next(iter(env)), line)
        self.assertEqual(L.prompt_batch(self.ARGS, True, True, False, {"DS41_PROMPT_BATCH": "8192"})[0], 8192)
        both = {"DS41_PROMPT_BATCH": "24576", "STRATA_PROMPT_BATCH": "16384"}
        self.assertEqual(L.prompt_batch(self.ARGS, True, True, False, both)[0], 24576)
        self.assertEqual(L.prompt_batch(["--rank", "x"], False, False, False, {"DS41_PROMPT_BATCH": "4096"})[0], 4096)

    def test_bad_values_stop_with_a_message(self):
        for v in ("abc", "-1", "1.5", "inf", "nan"):
            with self.assertRaises(SystemExit):
                L.prompt_batch(self.ARGS, True, True, False, {"DS41_PROMPT_BATCH": v})
        self.assertEqual(L.prompt_batch(self.ARGS, True, True, False, {"DS41_PROMPT_BATCH": " "}), (None, None))
        self.assertEqual(L.prompt_batch(self.ARGS, True, True, False, {"DS41_PROMPT_BATCH": " ", "STRATA_PROMPT_SWEEP_PB": "32768"})[0], 32768)

    def test_file_tier_matches_the_profile(self):
        for arena, experts in ((36.0, 120.5), (150.0, 146.1), (146.0, 146.0), (None, 1.0), (1.0, None)):
            self.assertEqual(L.file_tier(arena, experts),
                             "STRATA_BM_PREFILL_READAHEAD" in L.prompt_profile(arena, experts, {})[0])


class BigExpertMargins(unittest.TestCase):   # f096: bigger experts' headroom for the prompt path only
    Q3 = "D:/models/unsloth/UD-IQ3_XXS/DeepSeek-V4.1-Flash-1017-UD-IQ3_XXS-00001-of-00007.gguf"
    Q2KXL = "D:/models/unsloth/UD-Q2_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf"

    def test_default_borrows_for_the_prompt_path(self):
        self.assertEqual(L.big_expert_margins(self.Q3, {}), (None, "3"))
        self.assertEqual(L.big_expert_margins(self.Q2KXL, {}), (None, "2"))

    def test_switch_restores_the_095_rule(self):
        self.assertEqual(L.big_expert_margins(self.Q3, {"STRATA_BIG_BORROW": "0"}), ("3", None))
        self.assertEqual(L.big_expert_margins(self.Q2KXL, {"STRATA_BIG_BORROW": " 0 "}), ("2", None))
        self.assertEqual(L.big_expert_margins(self.Q3, {"STRATA_BIG_BORROW": "1"}), (None, "3"))

    def test_the_users_margin_wins(self):
        for env in ({"DS41_VRAM_MARGIN": "2.5"}, {"DS41_VRAM_MARGIN": "2.5", "STRATA_BIG_BORROW": "0"}):
            self.assertEqual(L.big_expert_margins(self.Q3, env), (None, None))

    def test_the_engine_reads_the_prompt_margin_only_on_the_prompt_path(self):
        src = open(os.path.join(L.ROOT, "tools", "v41", "engine", "ds41_generate.cpp"), encoding="utf-8").read()
        self.assertIn('k == "--prompt-margin"', src)
        # the slot budgets (load, seed) still read --vram-margin; the borrow / batch width / sweep read prompt_margin()
        self.assertEqual(src.count("a.prompt_margin()"), 5)
        self.assertEqual(src.count("((double) fr - a.vram_margin_gib * 1073741824.0) / 1073741824.0"), 2)


class ThreeBit(unittest.TestCase):   # DS41_BIG_PROMPT_BATCH and DS41_BIAS_3BIT: off by default, 1.0
    Q3 = "G:/none/DeepSeek-V4.1-Flash-1214-UD-IQ3_XXS-00001-of-00007.gguf"
    Q2 = "G:/none/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
    KXL = "G:/none/DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL-00001-of-00007.gguf"

    def table(self, row):       # the switches themselves, whatever the shipped table says
        p = mock.patch.dict(L.ckpt.THREE_BIT, {k: row for k in L.ckpt.THREE_BIT})
        p.start()
        self.addCleanup(p.stop)

    def setUp(self):
        self.table({})

    def test_the_table_is_for_1214s_ud_iq3_xxs_only(self):
        self.table({"bias": "0.15", "skip": "0.13", "batch": "1", "pin": "4"})
        a, e = self.launch(self.Q3, STRATA_SERVE_DSPARK="d.gguf")
        self.assertEqual((a["--prompt-batch"], a["--route-bias"], e["STRATA_ANSWER_ROUTE_BIAS"], e["STRATA_ANSWER_ROUTE_BIAS_FILE"], e["STRATA_EXPERTS_SKIP_W"], e["STRATA_PIN_LIVE"]),
                         ("16384", "0.15", "0.15", "0.3", "0.13", "4"))
        kxl = self.launch(self.KXL)[0]                                  # bigger experts too, untested: 4096 and 0.10
        self.assertEqual((kxl["--prompt-batch"], float(kxl["--route-bias"])), ("4096", 0.1))
        self.assertEqual(self.launch(self.KXL, DS41_BIG_PROMPT_BATCH="1")[0]["--prompt-batch"], "16384")      # by hand it still goes up
        for f, ck in ((self.Q3.replace("IQ3_XXS", "IQ3_S"), "1214"), (self.Q3, "1017"), (None, "1214")):
            self.assertEqual(L.ckpt.three_bit(f, ck, 191.8), {})
        self.assertEqual(L.ckpt.three_bit(self.Q3, "1214", 32), {})
        for vram in ("16376", "", "[N/A]"):                             # the wide batch was tried on 24 GB only
            self.assertEqual(self.launch(self.Q3, VRAM_MIB=vram)[0]["--prompt-batch"], "2048")
        off = dict(DS41_BIAS_3BIT="0", DS41_SKIP_3BIT="0", DS41_BIG_PROMPT_BATCH="0", STRATA_PIN_LIVE="0")
        got = self.launch(self.Q3, **off)
        self.table({})
        self.assertEqual(got, self.launch(self.Q3, **off))              # 0 in all four = as without the table

    def test_the_drives_switches(self):
        both = L.ckpt.DRIVE_SWITCHES
        with mock.patch.object(L, "MEASURED", ()):
            self.assertFalse(set(both) & set(self.launch(self.Q3)[1]))
            self.table({"drive": "1"})
            self.assertEqual([self.launch(self.Q3)[1].get(k) for k in both], ["1", "1"])
            self.assertFalse(set(both) & set(self.launch(self.Q2)[1]))                                     # this file only
            e = self.launch(self.Q3, STRATA_FG_PART_DMA="0")[1]
            self.assertEqual([e.get(k) for k in both if k != "STRATA_FG_PART_DMA"], ["1"])
            self.assertNotEqual(e.get("STRATA_FG_PART_DMA"), "1")                                          # the user's 0 stays

    def test_other_cards(self):
        """12 and 16 GB: the batch and the pinned part measured with 24 GB stay out; 32 GB: as 24 GB"""
        self.table({"bias": "0.15", "batch": "16384", "pin": "4"})
        for ram in (63.8, 95.8, 191.8):
            for vram, want in (("12288", ("2048", None)), ("16376", ("2048", None)), ("24576", ("16384", "4")), ("32607", ("16384", "4"))):
                a, e = self.launch(self.Q3, ram=ram, VRAM_MIB=vram, STRATA_SERVE_DSPARK="d.gguf")
                self.assertEqual((a["--prompt-batch"], e.get("STRATA_PIN_LIVE")), want, (ram, vram))

    def test_the_arena_of_a_192_gb_pc(self):
        self.assertEqual(self.launch(self.Q3)[0]["--arena-gib"], "158")
        self.table({"arena": "147"})
        for ram, want in ((191.8, "147"), (175, "147"), (255.7, "158")):
            self.assertEqual(self.launch(self.Q3, ram=ram)[0]["--arena-gib"], want, ram)
        self.assertEqual(self.launch(self.KXL)[0]["--arena-gib"], "158")
        self.assertEqual(self.launch(self.Q3, DS41_ARENA_GIB="120")[0]["--arena-gib"], "120")
        self.assertEqual(self.launch(self.Q3, ram=127.7)[0]["--arena-gib"], self.launch(self.KXL, ram=127.7)[0]["--arena-gib"])

    def test_each_ram_size_has_its_own_row(self):
        for ram, key in ((191.8, (170, 1 << 20)), (127.7, (110, 170)), (95.8, (80, 110)), (63.8, (60, 80))):
            self.table({})
            L.ckpt.THREE_BIT[key] = {"bias": "0.2", "skip": "none"}
            for other in (191.8, 127.7, 95.8, 63.8):
                a, e = self.launch(self.Q3, ram=other)
                self.assertEqual((float(a["--route-bias"]), e["STRATA_EXPERTS_SKIP_W"]), (0.2, "0") if other == ram else (0.1, "0.1"), (ram, other))

    def test_the_prompt_batch_cap(self):
        kxl = BigExpertMargins.Q2KXL
        for env in ({}, {"DS41_BIG_PROMPT_BATCH": ""}, {"DS41_BIG_PROMPT_BATCH": " 0 "}):
            self.assertEqual((L.big_prompt_cap(self.Q3, env), L.big_prompt_cap(kxl, env)), (2048, 4096), env)
        for f in (self.Q3, kxl):
            self.assertEqual(L.big_prompt_cap(f, {"DS41_BIG_PROMPT_BATCH": "8192"}), 8192)
            self.assertIsNone(L.big_prompt_cap(f, {"DS41_BIG_PROMPT_BATCH": "1"}))      # the config's width
        with self.assertRaises(SystemExit):
            L.big_prompt_cap(self.Q3, {"DS41_BIG_PROMPT_BATCH": "wide"})

    def test_the_bias_only_for_1214s_own_setting_on_a_3bit_file(self):
        row = {"STRATA_EXPERTS_SKIP_W": "0.1", "STRATA_ANSWER_ROUTE_BIAS": "0.1", "STRATA_ANSWER_ROUTE_BIAS_FILE": "0"}
        on = {"DS41_BIAS_3BIT": "0.20"}
        for f, cid, env in ((self.Q3, "1214", {}), (self.Q3, "1214", {"DS41_BIAS_3BIT": "0"}), (self.Q2, "1214", on), (self.Q3, "1017", on), (None, "1214", on)):
            self.assertEqual(L.bias_3bit(f, cid, "0.1", row, env), ("0.1", row, ""))
        rb, env, line = L.bias_3bit(self.Q3, "1214", "0.1", row, on)
        self.assertEqual((rb, env), ("0.2", {**row, "STRATA_ANSWER_ROUTE_BIAS": "0.2", "STRATA_ANSWER_ROUTE_BIAS_FILE": "0.3"}))
        self.assertIn("DS41_BIAS_3BIT", line)
        self.assertEqual(L.bias_3bit(self.Q3, "1214", "0.1", {}, {**on, "STRATA_ANSWER_ROUTE_BIAS": "0.05"})[1], {})   # the user's answer bias stays
        for v in ("0.31", "-0.1", "x", "nan"):
            with self.assertRaises(SystemExit, msg=v):
                L.bias_3bit(self.Q3, "1214", "0.1", row, {"DS41_BIAS_3BIT": v})

    def test_the_skip_alone_and_together(self):
        row = {"STRATA_EXPERTS_SKIP_W": "0.1", "STRATA_ANSWER_ROUTE_BIAS": "0.1", "STRATA_ANSWER_ROUTE_BIAS_FILE": "0"}
        s = {"DS41_SKIP_3BIT": "0.20"}
        rb, env, line = L.bias_3bit(self.Q3, "1214", "0.1", row, s)
        self.assertEqual((rb, env), ("0.1", {**row, "STRATA_EXPERTS_SKIP_W": "0.2"}))
        self.assertIn("DS41_SKIP_3BIT", line)
        self.assertEqual(L.bias_3bit(self.Q3, "1214", "0.1", {}, {**s, "STRATA_EXPERTS_SKIP_W": "0"}), ("0.1", {}, ""))      # the user's own stays
        self.assertEqual(L.bias_3bit(self.Q2, "1214", "0.1", row, s), ("0.1", row, ""))
        rb, env, line = L.bias_3bit(self.Q3, "1214", "0.1", row, {**s, "DS41_BIAS_3BIT": "0.15"})
        self.assertEqual((rb, env), ("0.15", {"STRATA_EXPERTS_SKIP_W": "0.2", "STRATA_ANSWER_ROUTE_BIAS": "0.15", "STRATA_ANSWER_ROUTE_BIAS_FILE": "0.3"}))
        with self.assertRaises(SystemExit):
            L.bias_3bit(self.Q3, "1214", "0.1", row, {"DS41_SKIP_3BIT": "20"})

    def launch(self, gguf, page=None, ram=191.8, **env):
        """(arguments, engine env) the launcher gives the engine for a file with 3-bit experts"""
        import gguf_head as H
        keep = {k: v for k, v in os.environ.items() if not k.startswith(("DS41_", "STRATA_", "MIMO_"))}
        keep.update({"DS41_GGUF": gguf, "DS41_CHECKPOINT": "1214", "DS41_ENGRAM": "x", "DS41_BUILD": "x", "DS41_MODELS": "G:/none", "VRAM_MIB": "24576", **env})
        big = 16 if "IQ2" in gguf else 39
        with mock.patch.dict(os.environ, keep, clear=True), mock.patch.object(L, "total_ram_gib", lambda: ram), \
                mock.patch.object(L, "page_settings", lambda: page or {}), mock.patch.object(H, "tensor_types", lambda p: {"blk.3.ffn_down_exps.weight": big}), \
                mock.patch.object(H, "expert_gib", lambda p: 208.9), mock.patch.dict(L.ENGINE_ENV, {}, clear=True):
            c = L.expand({"args": ["--arena-gib", "auto", "--prompt-batch", "16384", "--route-bias", "0.28", "--route-bias-file", "0.3"]})
        return {k: v for k, v in zip(c["args"], c["args"][1:]) if k.startswith("--")}, c["env"]

    def test_a_16_gb_card_pins_no_more_than_a_64_or_96_gb_pc_allows(self):
        own = {"STRATA_ARENA_PIN_GIB": "48", "LAUNCHER_PIN": "48", "VRAM_MIB": "16376"}
        for ram, want in ((63.8, "auto"), (95.8, "auto"), (127.7, None), (191.8, None)):
            self.assertEqual(self.launch(self.Q2, ram=ram, **own)[1].get("STRATA_ARENA_PIN_GIB"), want, ram)
        for other in ({"LAUNCHER_PIN": ""}, {"STRATA_ARENA_PIN_GIB": "30", "LAUNCHER_PIN": ""}, {"STRATA_ARENA_PIN_GIB": "1", "LAUNCHER_PIN": "1"},
                      {"STRATA_ARENA_PIN_GIB": "auto", "LAUNCHER_PIN": "auto"}):   # the user's own size, a 12 GB card, a bigger one
            self.assertNotIn("STRATA_ARENA_PIN_GIB", self.launch(self.Q2, ram=63.8, **{**own, **other})[1], other)

    def test_two_bit_with_96_and_64_gb_gets_what_was_measured(self):
        for ram, batch, bias in ((95.8, "16384", 0.1), (63.8, "32768", 0.15)):
            a, e = self.launch(self.Q2, ram=ram, STRATA_SERVE_DSPARK="d.gguf")
            self.assertEqual((float(a["--route-bias"]), float(a["--route-bias-file"]), a["--prompt-batch"], float(a["--arena-gib"])),
                             (bias, 0.3, batch, {95.8: 67, 63.8: 35}[ram]), ram)
            self.assertEqual(e.get("STRATA_PIN_LIVE"), "4", ram)
            for k in ("STRATA_EXPERTS_SKIP_W", "STRATA_ANSWER_ROUTE_BIAS", "STRATA_ANSWER_ROUTE_BIAS_FILE"):   # not set: no skip, and
                self.assertNotIn(k, e, ram)                                                                 # the answer is routed as the thinking
            qa, qe = self.launch(self.Q2, page={"mode": "balanced"}, ram=ram, STRATA_SERVE_DSPARK="d.gguf")
            self.assertEqual((float(qa["--route-bias"]), qe["STRATA_EXPERTS_SKIP_W"]), (0.1, "0"))

    def test_a_12_or_16_gb_card_leans_no_more_with_64_gb(self):
        for vram, want in (("12282", "0.10"), ("16376", "0.10"), ("19999", "0.10"), ("20000", "0.15"), ("24576", "0.15"), ("", "0.15"), ("[N/A]", "0.15")):
            a, e = self.launch(self.Q2, ram=63.8, VRAM_MIB=vram)
            self.assertEqual((a["--route-bias"], a["--route-bias-file"]), (want, "0.3"), vram)
            self.assertNotIn("STRATA_EXPERTS_SKIP_W", e, vram)
        self.assertEqual(self.launch(self.Q2, ram=63.8, VRAM_MIB="12282", DS41_ROUTE_BIAS="0.15")[0]["--route-bias"], "0.15")      # the user's own wins

    def test_the_64_gb_class_leans_a_little_more_with_two_bit(self):
        bias = lambda f, ram, **k: float(self.launch(f, ram=ram, **k)[0]["--route-bias"])      # noqa: E731
        self.assertEqual([bias(self.Q2, r) for r in (59.7, 60, 63.8, 79.9, 80, 95.8, 109.4, 127.7, 191.8)], [0.1, 0.15, 0.15, 0.15] + [0.1] * 5)
        self.assertEqual(bias(self.Q2.replace("IQ2_XXS", "IQ1_M"), 63.8), 0.1)
        self.assertEqual(L.ckpt.iq2_bias_64(self.Q2, "1017", 63.8), "")
        self.assertEqual(L.ckpt.iq2_bias_64(self.KXL, "1214", 63.8), "")
        for v in ("0.10", "0", "0.2"):                                             # the user's own wins
            self.assertEqual(bias(self.Q2, 63.8, DS41_ROUTE_BIAS=v), float(v))
        self.assertEqual(self.launch(self.Q2, ram=63.8, STRATA_ANSWER_ROUTE_BIAS="0.05")[1].get("STRATA_ANSWER_ROUTE_BIAS"), None)   # (not set over it)
        self.assertEqual(bias(self.Q2, 63.8, page={"mode": "exact"}), 0)

    RT = tuple((k, "1", ("96", "128", "192"), 0, False) for k in L.REPEAT_TEXT)      # what make_default.py writes

    def repeat(self, ram, page=None, rows=RT, **k):
        """(arena, FINE, TOP, kept chats GiB, restore points GiB) the engine gets"""
        with mock.patch.object(L, "MEASURED", rows):
            a, e = self.launch(self.Q2, page=page, ram=ram, **k)
        return (float(a["--arena-gib"]), *(e.get(n) for n in (*L.REPEAT_TEXT, "STRATA_SERVE_CACHE_GIB", "STRATA_SHARED_PREFIX_GIB")))

    def test_many_questions_about_one_text_is_one_setting(self):
        for ram in (47.8, 63.8, 95.8, 127.7, 191.8):
            before = self.repeat(ram, rows=())
            self.assertEqual(before[1:], (None,) * 4)
            on = (before[0] - 2, "1", "1", "1", "0.5") if ram == 63.8 else (before[0], "1", "1", None, None)
            self.assertEqual(self.repeat(ram), before if ram < 80 else on, ram)                       # auto: from 96 GB up
            for rows in ((), self.RT):
                for how in ({"page": {"repeat_text": "on"}}, {"DS41_REPEAT_TEXT": "on"}, {"page": {"repeat_text": "off"}, "DS41_REPEAT_TEXT": "1"}):
                    self.assertEqual(self.repeat(ram, rows=rows, **how), on, (ram, how))
                for how in ({"page": {"repeat_text": "off"}}, {"DS41_REPEAT_TEXT": "off"}, {"page": {"repeat_text": "on"}, "DS41_REPEAT_TEXT": "0"}):
                    self.assertEqual(self.repeat(ram, rows=rows, **how), before, (ram, how))          # off: exactly as before
            for odd in ({"repeat_text": None}, {"repeat_text": True}, {"repeat_text": "x"}, {"mode": "exact"}):   # saved by hand or without it
                self.assertEqual(self.repeat(ram, page=odd), self.repeat(ram), odd)
        self.assertEqual(self.repeat(63.8)[0], 35)
        self.assertEqual(self.repeat(95.8, page={"repeat_text": "off"}, DS41_REPEAT_TEXT="auto")[1], "1")     # DS41_ wins, auto too
        self.assertEqual(self.repeat(95.8, page={"repeat_text": "off"}, DS41_REPEAT_TEXT="maybe")[1], None)   # not one of the three: the page's

    def test_the_users_own_values_win_over_the_setting(self):
        on = {"DS41_REPEAT_TEXT": "on"}
        self.assertEqual(self.repeat(63.8, DS41_ARENA_GIB="36", **on), (36, "1", "1", "1", "0.5"))
        self.assertEqual(self.repeat(63.8, DS41_RAM_RESERVE_GIB="30", **on)[0], 33)
        self.assertEqual(self.repeat(63.8, STRATA_SERVE_CACHE_GIB="4", **on), (33, "1", "1", None, "0.5"))     # (the engine sees the environment's 4)
        self.assertEqual(self.repeat(63.8, DS41_RAM_LEAN="1", **on)[3], "1")                                   # not lean's 4
        self.assertEqual(self.repeat(63.8, DS41_RAM_LEAN="1")[3], "4")
        self.assertEqual(self.repeat(63.8, STRATA_SHARED_PREFIX_FINE="0", **on), (35, None, "1", None, None))  # no room made for nothing
        self.assertEqual(self.repeat(63.8, STRATA_SHARED_PREFIX="0", **on)[0], 35)
        self.assertEqual(self.repeat(95.8, STRATA_SHARED_PREFIX_TOP="0")[1:3], ("1", None))

    def test_the_setting_beside_a_second_card(self):
        with mock.patch.object(L, "MEASURED", self.RT):
            md = L.measured_defaults(191.8, {}, True)
            self.assertEqual(L.repeat_text_env("auto", md, {}), {})
            self.assertEqual(set(L.repeat_text_env("on", md, {})), set(L.REPEAT_TEXT))
            self.assertEqual([L.repeat_text_auto(r) for r in (47.8, 63.8, 79.9, 80, 127.7, 191.8)], [False] * 3 + [True] * 3)

    def test_answers_avoid_the_drive_with_128_gb(self):
        both = ("STRATA_ANSWER_ROUTE_BIAS", "STRATA_ANSWER_ROUTE_BIAS_FILE")

        def got(f=self.Q2, ram=127.7, **k):
            a, e = self.launch(f, ram=ram, **k)
            return (float(a["--route-bias"]), float(a["--route-bias-file"]), *(float(e[x]) if x in e else None for x in both))
        self.assertEqual(got(), (0.1, 0.3, 0.1, 0.3))
        self.assertEqual(got(VRAM_MIB=""), (0.1, 0.3, 0.1, 0.3))
        self.assertEqual(self.launch(self.Q2, ram=127.7)[1]["STRATA_EXPERTS_SKIP_W"], "0.1")
        for ram, want in ((63.8, (0.15, 0.3, None, None)), (95.8, (0.1, 0.3, None, None)), (109.4, (0.1, 0.3, None, None)),
                          (110, (0.1, 0.3, 0.1, 0.3)), (169.9, (0.1, 0.3, 0.1, 0.3)), (191.8, (0.1, 0.3, 0.1, 0))):
            self.assertEqual(got(ram=ram), want, ram)
        with mock.patch.object(L, "ANSWER_DRIVE_2BIT", ""):
            self.assertEqual(got(), (0.1, 0.3, 0.1, 0))
        for k in ({"VRAM_MIB": "12282"}, {"VRAM_MIB": "16376"}, {"page": {"mode": "balanced"}}):     # not measured there; Quality leans no more
            self.assertEqual(got(**k), (0.1, 0.3, 0.1, 0), k)
        self.assertEqual(got(DS41_LOW_RAM="80")[1:], (0, 0.1, 0))
        self.assertEqual(got(self.Q2.replace("IQ2_XXS", "IQ1_M")), (0.1, 0.3, 0.1, 0))
        for k in both:                                                                             # the user's own wins, the pair together
            self.assertEqual(got(**{k: "0.05"})[2:], (None, None), k)
        for rb in ("0.10", "0.2"):
            self.assertEqual(got(DS41_ROUTE_BIAS=rb), (float(rb), 0.3, None, None))
        self.assertEqual(got(page={"mode": "exact"}), (0, 0, None, None))

    def test_one_line_for_who_has_the_1_bit_file(self):
        for f in ("G:/m/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf", "x-1017-UD-IQ1_M-00001-of-00005.gguf"):
            for ram in (59.7, 63.8, 95.8, 109.4):
                n = L.pick_note(f, ram)
                self.assertTrue("stays in use" in n and "UD-IQ2_XXS" in n and "\n" not in n, n)
            for ram in (31.9, 59.4, 109.6, 127.7, 191.8):
                self.assertEqual(L.pick_note(f, ram), "")
        for f in (self.Q2, self.Q3, "x-UD-IQ1_S-00001-of-00005.gguf", "", None):
            self.assertEqual(L.pick_note(f, 63.8), "")

    def test_through_the_launcher(self):
        a, e = self.launch(self.Q3)
        self.assertEqual((a["--prompt-batch"], a["--prompt-margin"], float(a["--route-bias"]), float(e["STRATA_ANSWER_ROUTE_BIAS"])), ("2048", "3", 0.1, 0.1))
        b, f = self.launch(self.Q3, DS41_BIG_PROMPT_BATCH="1", DS41_BIAS_3BIT="0.2")
        self.assertEqual((b["--prompt-batch"], b["--route-bias"]), ("16384", "0.2"))
        self.assertEqual({k for k in {**a, **b} if a.get(k) != b.get(k)}, {"--prompt-batch", "--route-bias"})          # nothing else moves
        self.assertEqual({k: v for k, v in f.items() if e.get(k) != v}, {"STRATA_ANSWER_ROUTE_BIAS": "0.2", "STRATA_ANSWER_ROUTE_BIAS_FILE": "0.3"})
        self.assertEqual(self.launch(self.Q3, DS41_BIG_PROMPT_BATCH="1", DS41_PROMPT_BATCH="4096")[0]["--prompt-batch"], "4096")
        self.assertEqual(self.launch(self.Q3, DS41_BIAS_3BIT="0.2", DS41_ROUTE_BIAS="0.05")[0]["--route-bias"], "0.05")
        self.assertEqual(float(self.launch(self.Q3, page={"mode": "exact"}, DS41_BIAS_3BIT="0.2")[0]["--route-bias"]), 0)      # Most exact stays exact
        self.assertEqual(float(self.launch(self.Q3, page={"mode": "balanced"}, DS41_BIAS_3BIT="0.2")[0]["--route-bias"]), 0.1)      # so does a saved Quality
        self.assertEqual(self.launch(self.Q3, page={"mode": "balanced"}, DS41_SKIP_3BIT="0.2")[1]["STRATA_EXPERTS_SKIP_W"], "0")
        self.assertEqual(self.launch(self.Q3, DS41_SKIP_3BIT="0.2")[1]["STRATA_EXPERTS_SKIP_W"], "0.2")
        self.assertEqual(self.launch(self.Q2), self.launch(self.Q2, DS41_BIG_PROMPT_BATCH="1", DS41_BIAS_3BIT="0.2"))      # 2-bit: no change at all


class ThreeBitDefaults(unittest.TestCase):      # ckpt.THREE_BIT as shipped
    launch, Q3 = ThreeBit.launch, ThreeBit.Q3
    WANT = {191.8: ('0.15', '0.1', '16384', '4'), 127.7: ('0.2', '0.1', '16384', None), 95.8: ('0.2', '0', '16384', '4'), 63.8: ('0.15', '0', '16384', '4')}
    OWN = (191.8, 127.7, 95.8, 63.8)
    DRIVE = (191.8,)

    def test_what_each_ram_size_gets(self):
        for ram, (bias, skip, batch, pin) in self.WANT.items():
            a, e = self.launch(self.Q3, ram=ram, STRATA_SERVE_DSPARK="d.gguf")
            self.assertEqual((f"{float(a['--route-bias']):g}", e["STRATA_EXPERTS_SKIP_W"], a["--prompt-batch"], e.get("STRATA_PIN_LIVE")), (bias, skip, batch, pin), ram)
            self.assertEqual((f"{float(e['STRATA_ANSWER_ROUTE_BIAS']):g}", float(e["STRATA_ANSWER_ROUTE_BIAS_FILE"])), (bias, 0.3 if ram in self.OWN else 0), ram)
            if ram > 170:      # below, make_default.py's rows bring them
                self.assertEqual([e.get(k) for k in L.ckpt.DRIVE_SWITCHES], ["1" if ram in self.DRIVE else None] * 2)

    def test_quality_and_most_exact_stay(self):
        for ram in self.WANT:
            self.assertEqual(float(self.launch(self.Q3, page={"mode": "exact"}, ram=ram)[0]["--route-bias"]), 0)
            a, e = self.launch(self.Q3, page={"mode": "balanced"}, ram=ram)
            self.assertEqual((float(a["--route-bias"]), e["STRATA_EXPERTS_SKIP_W"]), (0.1, "0"))


class EngineRequestLoop(unittest.TestCase):
    """What the engine's request loop keeps for the whole run must not come from the first request (ds41_generate.cpp)."""
    SRC = open(os.path.join(L.ROOT, "tools", "v41", "engine", "ds41_generate.cpp"), encoding="utf-8").read()

    def test_the_control_token_list_is_made_from_the_runs_switches(self):
        # made once; from sk_hold it stayed empty for good when the first request was one that repairs nothing
        at = self.SRC.index("static const std::vector<uint8_t> sk_ban")
        init = self.SRC[at:self.SRC.index("sink_special_set(", at)]
        self.assertNotIn("sk_hold", init)
        self.assertIn("sk.rep.usable(sk_x, sk.guard)", init)

    def test_a_refused_resume_keeps_only_a_plain_continuation(self):
        at = self.SRC.index("if (by_step && !cache_open)")
        self.assertIn("keep_refused(snap_len, reused, live_path)", self.SRC[at:self.SRC.index("ERR VRAM seed failed", at)])

    def test_scoring_like_the_server_finds_the_answer_phase_as_the_server_does(self):
        at = self.SRC.index("if (like_serve) {   // the continuation decodes")
        self.assertIn("sc_ans_rb >= 0.0f && tps.answer", self.SRC[at:at + 700])


class RenamedSwitches(unittest.TestCase):   # the 0.95-rc names still count, the new name wins
    def test_old_names_are_the_users(self):
        env, line = L.prompt_profile(150.0, 146.1, {"STRATA_D11_WIDE_PROMPT": "0"})
        self.assertEqual(env, {"STRATA_WIDE_PROMPT_MIN": "16384"})
        self.assertIn("yours kept: STRATA_WIDE_PROMPT=0", line)
        self.assertEqual(L.prompt_batch(PromptBatch.ARGS, True, True, False, {"STRATA_P3_SWEEP_PB": "24576"})[0], 24576)
        self.assertEqual(L.sweep_fit_env(16384, 32768, {"STRATA_P3_SWEEP_FIT": "0"}), {})

    def test_the_new_name_wins(self):
        env = L.with_new_names({"STRATA_D11_WIDE_MIN": "8192", "STRATA_WIDE_PROMPT_MIN": "4096"})
        self.assertEqual(env["STRATA_WIDE_PROMPT_MIN"], "4096")
        self.assertEqual(L.with_new_names({"STRATA_D11_WIDE_MIN": "8192"})["STRATA_WIDE_PROMPT_MIN"], "8192")


class DrafterKeep(unittest.TestCase):   # the drafter's expert counts from the checkpoint row's keep file
    ON = {"STRATA_SERVE_DSPARK": "d.gguf"}

    def test_a_row_with_keep(self):
        de = {"keep": "k.bin"}
        self.assertEqual(L.keep_values(de), ("k.bin:96,64,32", "k.bin:112,80,48"))
        self.assertEqual(L.drafter_keep(63.8, self.ON, de), "k.bin:96,64,32")
        self.assertEqual(L.drafter_keep(63.8, {**self.ON, "STRATA_DSPARK_KEEP": "k.bin:112,80,48"}, de), "k.bin:96,64,32")
        self.assertIsNone(L.drafter_keep(95.8, self.ON, de))

    def test_a_row_with_keep_null_sets_nothing(self):
        """keep null (a day-0 row whose counts are not measured yet): no "None:96,64,32" for the engine to open"""
        for de in ({"keep": None}, {"keep": ""}, {}):
            self.assertEqual(L.keep_values(de), (None, None))
            self.assertIsNone(L.drafter_keep(63.8, self.ON, de))
            self.assertIsNone(L.drafter_keep(63.8, {**self.ON, "STRATA_DSPARK_KEEP": ""}, de))
            self.assertIsNone(L.drafter_keep(63.8, {**self.ON, "STRATA_DSPARK_KEEP": "None:112,80,48"}, de))


class OwnRouteBias(unittest.TestCase):   # a value edited in ds41-windows.json wins over the checkpoint's speed mode
    def test_only_a_changed_value_is_the_users(self):
        for v, want in (("0.28", ""), ("0.280", ""), ("0", "0"), ("0.0", "0.0"), ("0.10", "0.10"), ("", ""), ("x", "x"), (0, "0"), (0.28, ""), (0.1, "0.1")):
            self.assertEqual(L.own_route_bias(["--ctx", "1", "--route-bias", v, "--route-bias-file", "0.3"]), want, v)
        self.assertEqual(L.own_route_bias(["--ctx", "1"]), "")

    def test_the_shipped_config_is_not_an_edit(self):
        import json, os
        with open(os.path.join(os.path.dirname(L.__file__), "ds41-windows.json"), encoding="utf-8") as f:
            self.assertEqual(L.own_route_bias(json.load(f)["args"]), "")

    def test_an_edited_value_drops_the_speed_mode(self):
        rb, env, _ = L.checkpoint_speed(L.ckpt.row("1214"), {}, "0")
        self.assertEqual((float(rb), env), (0.0, {}))


class RamReserve(unittest.TestCase):   # what the expert arena leaves free
    def test_only_128_gb_pcs_keep_more(self):
        for ram, want in ((31.9, 28), (63.8, 28), (95.8, 28), (109.9, 28), (110, 32), (127.7, 32), (169.9, 32), (170, 28), (191.8, 28)):
            self.assertEqual(L.ram_reserve(ram), want, ram)


class FreeRam(unittest.TestCase):   # the start's free-RAM check
    def test_quiet_pcs_get_no_warning(self):   # the arena of each PC size, Windows using ~8 GiB
        for total, arena, experts in ((63.8, 35, 110), (95.8, 67, 110), (127.7, 95, 146.1), (191.8, 150, 146.1), (191.8, 158, 177)):
            self.assertEqual(L.free_ram_warning(total - 8, L.ram_needed(arena, experts)), "", total)

    def test_a_busy_pc(self):
        w = L.free_ram_warning(104, L.ram_needed(95, 146.1))
        for part in ("104 GiB of RAM are free", "needs about 111", "Close other big programs", "DS41_ARENA_GIB=88", "slow down"):
            self.assertIn(part, w)
        self.assertNotIn("\n", w)
        self.assertIn("refuse to start", L.free_ram_warning(97, L.ram_needed(95, 146.1)))

    def test_too_little_for_any_arena_names_no_size(self):
        self.assertNotIn("DS41_ARENA_GIB", L.free_ram_warning(30, L.ram_needed(35, 110)))

    def test_only_the_experts_count(self):   # an arena bigger than the model's experts is not filled
        self.assertEqual(L.free_ram_warning(130, L.ram_needed(140, 110)), "")
        self.assertNotEqual(L.free_ram_warning(130, L.ram_needed(140, None)), "")

    def test_ram_still_coming_back_is_waited_for(self):
        for reads, want in (([20, 60, 115], 115), ([20, 60, 60], 60), ([20, 20], 20), ([115], 115)):
            with mock.patch.object(L, "ram_gib", side_effect=[(127.7, r) for r in reads]), mock.patch.object(L.time, "sleep"):
                self.assertEqual(L.settled_free_ram(111), want)

    def test_this_pc(self):
        total, free = L.ram_gib()
        self.assertTrue(0 < free <= total, (total, free))


class RamLeft(unittest.TestCase):   # what a start leaves to other programs
    def test_matches_the_saved_runs(self):   # free before, arena, experts, pictures resident -> lowest free measured
        for free, arena, experts, pics, low in ((181.7, 147, 146.1, True, 20.9), (170.4, 130, 146.1, True, 24.9),
                                                (126.2, 96, 146.1, False, 15.7)):
            left = free - min(arena, experts) - L.side_gib(arena, experts, pics)
            self.assertLess(abs(left - low), 1.6, (free, arena, left, low))

    def test_line(self):
        s = L.ram_line(181, 147, 146.1, True)
        self.assertIn("about 21 GiB stay free", s)
        self.assertNotIn("stopped", s)   # the 5 GiB after a stopped prompt are fixed in the engine
        self.assertNotIn("WARNING", s)
        s = L.ram_line(165, 147, 146.1, True)
        self.assertIn("WARNING", s)
        self.assertIn("DS41_RAM_LEAN=1", s)
        s = L.ram_line(159, 147, 146.1, False, True)
        self.assertIn("WARNING", s)
        self.assertNotIn("DS41_RAM_LEAN=1", s)
        for total, arena, experts in ((63.8, 35, 110), (95.8, 67, 110), (127.7, 95, 146.1), (191.8, 147, 146.1)):
            self.assertNotIn("WARNING", L.ram_line(total - 8, arena, experts, total > 170), total)
        self.assertNotIn("WARNING", L.ram_line(55, 36, 123))   # a 64 GB PC with 9 GB in use: the usual case
        self.assertIn("WARNING", L.ram_line(51, 36, 123))

    def test_keep_free(self):
        self.assertEqual(L.keep_free_arena(147, 146.1, 170, {}), (None, ""))
        self.assertEqual(L.keep_free_arena(147, 146.1, 170, {"DS41_KEEP_FREE_GIB": "0"}), (None, ""))
        self.assertIsNone(L.keep_free_arena(147, 146.1, 182, {"DS41_KEEP_FREE_GIB": "16"})[0])   # already leaves it
        n, line = L.keep_free_arena(147, 146.1, 166, {"DS41_KEEP_FREE_GIB": "16"})
        self.assertEqual(n, 136)
        self.assertGreaterEqual(166 - n - L.side_gib(n, 146.1), 16)
        self.assertIn("arena 136 GiB instead of 147", line)
        self.assertEqual(L.keep_free_arena(35, 110, 40, {"DS41_KEEP_FREE_GIB": "30"})[0], 16)   # never under the smallest
        n, line = L.keep_free_arena(120, 146.1, 130, {"DS41_KEEP_FREE_GIB": "16", "DS41_ARENA_GIB": "120"})
        self.assertIsNone(n)
        self.assertIn("DS41_ARENA_GIB", line)
        for v in ("lots", "-3", "nan"):
            with self.assertRaises(SystemExit):
                L.keep_free_arena(147, 146.1, 166, {"DS41_KEEP_FREE_GIB": v})

    def test_idle_ram(self):
        self.assertEqual(L.idle_ram({}), {"STRATA_DSPARK_TRIM": "1", "STRATA_CHUNK_BOUNCE_MIB": "1024"})
        self.assertEqual(L.idle_ram({"STRATA_DSPARK_TRIM": "0", "STRATA_CHUNK_BOUNCE_MIB": "256"}), {})

    def test_lean(self):
        self.assertEqual(L.ram_lean({}), {})
        self.assertEqual(L.ram_lean({"DS41_RAM_LEAN": "0"}), {})
        self.assertEqual(L.ram_lean({"DS41_RAM_LEAN": "1"}), L.LEAN_ENV)
        self.assertNotIn("STRATA_SERVE_CACHE_GIB", L.ram_lean({"DS41_RAM_LEAN": "1", "STRATA_SERVE_CACHE_GIB": "8"}))
        with mock.patch.object(L, "total_ram_gib", return_value=191.8):
            for env, want in (({}, False), ({"DS41_RAM_LEAN": "1"}, True), ({"DS41_RAM_LEAN": "1", "DS41_VISION_LAZY": "0"}, False)):
                with mock.patch.dict(L.os.environ, env):
                    for k in ("DS41_RAM_LEAN", "DS41_VISION_LAZY"):
                        if k not in env:
                            L.os.environ.pop(k, None)
                    self.assertEqual(L.vision_lazy(), want, env)


class SmallCardPrompts(unittest.TestCase):
    def test_no_prompt_that_needs_two_batches_of_512_is_left_out(self):
        self.assertEqual(L.SMALL_CARD_ENV["STRATA_WIDE_PROMPT_MIN"], "513")

    """small_card_prompts: 12 and 16 GB cards; off until measured"""
    def test_the_switch_and_a_request(self):      # (SMALL_CARD_PROMPTS as shipped may be either)
        p = mock.patch.object(L, "SMALL_CARD_PROMPTS", False)
        p.start()
        self.addCleanup(p.stop)
        for v in ("12282", "12288", "16376", "16380"):
            self.assertEqual(L.small_card_prompts({"VRAM_MIB": v}), {}, v)
            self.assertEqual(L.small_card_prompts({"VRAM_MIB": v, "DS41_SMALL_CARD_PROMPTS": "1"}), L.SMALL_CARD_ENV, v)
        with mock.patch.object(L, "SMALL_CARD_PROMPTS", True):
            self.assertEqual(L.small_card_prompts({"VRAM_MIB": "12288"}), L.SMALL_CARD_ENV)
            self.assertEqual(L.small_card_prompts({"VRAM_MIB": "12288", "DS41_SMALL_CARD_PROMPTS": "0"}), {})

    def test_only_there(self):
        with mock.patch.object(L, "SMALL_CARD_PROMPTS", True):
            for e in ({"VRAM_MIB": "8188"}, {"VRAM_MIB": "20475"}, {"VRAM_MIB": "24576"}, {"VRAM_MIB": ""}, {}, {"VRAM_MIB": "12288", "DS41_EXL3": "x"}):
                self.assertEqual(L.small_card_prompts(e), {}, e)
            self.assertEqual(L.small_card_prompts({"VRAM_MIB": "12288"}, True), {})

    def test_the_users_values_win(self):
        with mock.patch.object(L, "SMALL_CARD_PROMPTS", True):
            e = L.small_card_prompts({"VRAM_MIB": "12288", "STRATA_KV_START": "0", "STRATA_D11_WIDE_MIN": "6144", "STRATA_CHUNK_CPU_MAXN": "16384"})
            self.assertEqual(e, {k: v for k, v in L.SMALL_CARD_ENV.items() if k not in ("STRATA_KV_START", "STRATA_WIDE_PROMPT_MIN")})
            self.assertNotIn("STRATA_CHUNK_CPU_MAXN", L.small_card_prompts({"VRAM_MIB": "12288"}, False, {"STRATA_CHUNK_CPU_MAXN": "4096"}))


class LongPromptBatch(unittest.TestCase):   # 25344 only where it was measured
    F = "G:/m/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
    A = ["--prompt-batch", "16384", "--rank", "x"]
    ON = {"VRAM_MIB": "24576"}

    def test_192_gb_with_a_24_gb_card(self):
        for ram in (170, 191.8, 255.7):
            self.assertEqual(L.long_prompt_batch(ram, self.F, "1214", self.A, self.ON), 25344, ram)
        self.assertEqual(L.long_prompt_batch(191.8, self.F, "1214", self.A, {**self.ON, "DS41_LOW_RAM": "0"}), 25344)

    def test_a_bigger_card_is_not_held_back(self):   # until 1.0 a 32 GB card got the settings of an unknown one
        for v in ("24463", "32607", "49140"):
            self.assertEqual(L.long_prompt_batch(191.8, self.F, "1214", self.A, {"VRAM_MIB": v}), 25344, v)

    def test_the_counted_budget_with_the_pool_asks_for_more(self):
        for v, want in (("1", 30208), ("0", 25344), ("", 25344)):
            self.assertEqual(L.long_prompt_batch(191.8, self.F, "1214", self.A, {**self.ON, "STRATA_PROMPT_SWEEP_POOL": v}), want, v)
        self.assertEqual(30208 % 512, 0)
        self.assertIsNone(L.long_prompt_batch(127.7, self.F, "1214", self.A, {**self.ON, "STRATA_PROMPT_SWEEP_POOL": "1"}))

    def test_other_setups_keep_the_config(self):
        for ram in (63.8, 95.8, 127.7, 169.9):
            self.assertIsNone(L.long_prompt_batch(ram, self.F, "1214", self.A, self.ON), ram)
        for extra in ({"VRAM_MIB": "16380"}, {"VRAM_MIB": ""}, {"DS41_LOW_RAM": "1"}, {"DS41_EXL3": "x"}, {"DS41_PROMPT_BATCH": "16384"},
                      {"DS41_PROMPT_BATCH": "0"}, {"STRATA_PROMPT_BATCH": "32768"}, {"STRATA_PROMPT_SWEEP_PB": "0"}, {"STRATA_P3_SWEEP_PB": "0"}):
            self.assertIsNone(L.long_prompt_batch(191.8, self.F, "1214", self.A, {**self.ON, **extra}), extra)
        self.assertIsNone(L.long_prompt_batch(191.8, self.F, "1214", self.A, self.ON, remote=True))
        self.assertIsNone(L.long_prompt_batch(191.8, self.F, "1017", self.A, self.ON))
        for f in ("x-UD-IQ1_M-00001-of-00006.gguf", "", None):
            self.assertIsNone(L.long_prompt_batch(191.8, f, "1214", self.A, self.ON), f)
        for a in (["--prompt-batch", "4096", "x"], ["--rank", "x"], []):   # a file with bigger experts, or no batch
            self.assertIsNone(L.long_prompt_batch(191.8, self.F, "1214", a, self.ON), a)


class PinLive(unittest.TestCase):   # STRATA_PIN_LIVE: on only where it was measured
    F = "G:/m/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf"
    ON = {"STRATA_SERVE_DSPARK": "d.gguf", "VRAM_MIB": "24576"}

    def test_128_gb_with_a_24_gb_card(self):
        for ram in (110, 127.7, 128, 169.9):
            for ck in ("1214", "1017"):
                self.assertEqual(L.pin_live(ram, self.F, ck, self.ON), "4", (ram, ck))
        self.assertEqual(L.pin_live(127.7, self.F, "1214", {**self.ON, "VRAM_MIB": "20475"}), "4")
        self.assertEqual(L.pin_live(127.7, self.F, "1214", {**self.ON, "DS41_LOW_RAM": "0"}), "4")

    def test_192_gb_only_1214_on_a_24_gb_card(self):
        for ram in (170, 191.8, 199.9):
            self.assertEqual(L.pin_live(ram, self.F, "1214", self.ON), "4", ram)
            self.assertIsNone(L.pin_live(ram, self.F, "1017", self.ON), ram)
            self.assertIsNone(L.pin_live(ram, self.F, "1214", {**self.ON, "VRAM_MIB": "20475"}), ram)
        self.assertIsNone(L.pin_live(191.8, self.F, "1214", {**self.ON, "STRATA_PIN_LIVE": "0"}))
        self.assertIsNone(L.pin_live(191.8, self.F, "1214", {**self.ON, "DS41_LOW_RAM": "100"}))

    def test_a_bigger_card_is_not_held_back(self):
        for ram in (63.8, 95.8, 191.8):
            for v in ("24463", "32607", "49140"):
                self.assertEqual(L.pin_live(ram, self.F, "1214", {**self.ON, "VRAM_MIB": v}), "4", (ram, v))
        self.assertEqual(L.pin_live(63.8, self.F.replace("IQ2_XXS", "IQ1_M"), "1214", {**self.ON, "VRAM_MIB": "32607"}), "4")

    def test_64_and_96_gb_with_ud_iq1_m(self):
        f = "G:/m/UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf"
        for ram in (60, 63.8, 95.8, 109.9):
            self.assertEqual(L.pin_live(ram, f, "1214", self.ON), "4", ram)
            self.assertIsNone(L.pin_live(ram, f, "1017", self.ON), ram)
            self.assertIsNone(L.pin_live(ram, f, "1214", {**self.ON, "VRAM_MIB": "16380"}), ram)
            self.assertIsNone(L.pin_live(ram, f, "1214", {**self.ON, "STRATA_PIN_LIVE": "0"}), ram)
        for ram in (31.9, 59.9, 110, 127.7, 191.8):
            self.assertIsNone(L.pin_live(ram, f, "1214", self.ON), ram)

    def test_other_ram_sizes_stay_off(self):
        for ram in (31.9, 59.9, 200, 255.7):
            self.assertIsNone(L.pin_live(ram, self.F, "1214", self.ON), ram)

    def test_64_and_96_gb_with_1214s_ud_iq2_xxs(self):
        for ram in (60, 63.8, 95.8, 109.9):
            self.assertEqual(L.pin_live(ram, self.F, "1214", self.ON), "4", ram)
            self.assertIsNone(L.pin_live(ram, self.F, "1017", self.ON), ram)
            self.assertIsNone(L.pin_live(ram, self.F, "1214", {**self.ON, "VRAM_MIB": "20475"}), ram)
            self.assertIsNone(L.pin_live(ram, self.F, "1214", {**self.ON, "STRATA_PIN_LIVE": "0"}), ram)

    def test_other_setups_stay_off(self):
        for extra in ({"VRAM_MIB": "16380"}, {"VRAM_MIB": ""}, {"VRAM_MIB": "[N/A]"}, {"STRATA_SERVE_DSPARK": ""},
                      {"DS41_LOW_RAM": "1"}, {"DS41_LOW_RAM": "90"}, {"DS41_EXL3": "x"}):
            self.assertIsNone(L.pin_live(127.7, self.F, "1214", {**self.ON, **extra}), extra)
        self.assertIsNone(L.pin_live(127.7, self.F, "1214", {"STRATA_SERVE_DSPARK": "d.gguf"}))   # the card is unknown
        self.assertIsNone(L.pin_live(127.7, self.F, "1214", self.ON, remote=True))   # experts on a second card
        self.assertIsNone(L.pin_live(127.7, self.F, "sept", self.ON))
        self.assertIsNone(L.pin_live(127.7, self.F, None, self.ON))
        for f in ("x-UD-IQ1_M-00001-of-00006.gguf", "G:/UD-IQ2_XXS/x-UD-Q2_K_XL-00001-of-00006.gguf", "", None):
            self.assertIsNone(L.pin_live(127.7, f, "1214", self.ON), f)

    def test_the_users_value_wins(self):
        for v in ("0", "2", "8", ""):
            self.assertIsNone(L.pin_live(127.7, self.F, "1214", {**self.ON, "STRATA_PIN_LIVE": v}), v)


class LowRamBias(unittest.TestCase):
    def test_1bit_files_under_110_gib_get_010(self):
        for f in ("D:/models/unsloth/UD-IQ1_S/DeepSeek-V4.1-Flash-UD-IQ1_S-00001-of-00005.gguf", "x-ud-iq1_m-00001-of-00006.gguf"):
            for ram in (62.9, 95.9, 109.4):
                self.assertEqual(L.low_ram_bias(f, ram), "0.10", (f, ram))

    def test_others_keep_the_config(self):
        self.assertEqual(L.low_ram_bias("x-UD-IQ1_S-00001-of-00005.gguf", 127.9), "")
        self.assertEqual(L.low_ram_bias("x-UD-IQ1_S-00001-of-00005.gguf", 109.6), "")   # the page rounds it to 110 too
        self.assertEqual(L.low_ram_bias("x-UD-IQ1_S-00001-of-00005.gguf", None), "")
        for f in ("x-UD-IQ2_XXS-00001-of-00007.gguf", "x-UD-IQ3_XXS-00001-of-00009.gguf", "ds41-q2.gguf", "ds41-gsq-iq1_m.gguf", ""):
            self.assertEqual(L.low_ram_bias(f, 63.9), "", f)

    def test_1214s_ud_iq2_xxs_routes_like_ud_iq1_m_under_110_gib(self):
        f2, f1, row = "x-UD-IQ2_XXS-00001-of-00006.gguf", "x-UD-IQ1_M-00001-of-00005.gguf", L.ckpt.row("1214")
        for ram in (63.9, 95.9, 109.4):
            self.assertEqual(L.low_ram_bias(f2, ram, "1214"), "0.15" if ram < 80 else "0.10", ram)
            self.assertEqual(L.low_ram_bias(f2, ram, "1017"), "", ram)
            got = [L.checkpoint_speed(row, {}, L.route_bias_choice({}, f, ram, "1214")[0]) for f in (f2, f1)]
            self.assertEqual(got, [("0.15" if ram < 80 else "0.10", {}, []), ("0.10", {}, [])], ram)      # no skip, no answer bias of its own
        self.assertIn("2-bit", L.route_bias_choice({}, f2, 95.9, "1214")[1])
        self.assertEqual(L.low_ram_bias(f2, 109.6, "1214"), "")
        self.assertIn("STRATA_EXPERTS_SKIP_W", L.checkpoint_speed(row, {}, L.route_bias_choice({}, f2, 127.9, "1214")[0])[1])


class LowRamArena(unittest.TestCase):   # DS41_LOW_RAM: a smaller arena, the drive's experts not avoided
    def test_off_by_default(self):
        for v in ({}, {"DS41_LOW_RAM": ""}, {"DS41_LOW_RAM": "0"}, {"DS41_LOW_RAM": "off"}):
            self.assertEqual(L.low_ram_arena(150.0, 146.1, v), (None, ""), v)

    def test_on_is_three_quarters_of_the_experts(self):
        n, line = L.low_ram_arena(150.0, 146.1, {"DS41_LOW_RAM": "1"})
        self.assertEqual(n, 110)
        self.assertIn("--route-bias-file 0", line)

    def test_a_size(self):
        self.assertEqual(L.low_ram_arena(150.0, 146.1, {"DS41_LOW_RAM": "124"})[0], 124.0)

    def test_already_small_is_unchanged(self):   # a 128 / 96 / 64 GB PC: the arena is already smaller
        for arena in (99.0, 67.0, 110.0):
            n, line = L.low_ram_arena(arena, 146.1, {"DS41_LOW_RAM": "1"})
            self.assertIsNone(n, arena)
            self.assertIn("unchanged", line)

    def test_unknown_experts(self):
        n, line = L.low_ram_arena(150.0, None, {"DS41_LOW_RAM": "1"})
        self.assertIsNone(n)
        self.assertIn("unknown", line)

    def test_arena_gib_wins_over_the_size(self):
        self.assertEqual(L.low_ram_arena(130.0, 146.1, {"DS41_LOW_RAM": "1", "DS41_ARENA_GIB": "130"})[0], 130.0)

    def test_bad_values_stop(self):
        for v in ("lots", "8"):
            with self.assertRaises(SystemExit):
                L.low_ram_arena(150.0, 146.1, {"DS41_LOW_RAM": v})


class SetupSwitch(unittest.TestCase):
    IQ1M = "x-UD-IQ1_M-00001-of-00005.gguf"
    IQ2 = "x-UD-IQ2_XXS-00001-of-00006.gguf"

    def test_quality_and_exact_on_every_pc(self):
        for f in (self.IQ1M, self.IQ2):
            for ram in (63.9, 191.9):
                self.assertEqual(L.route_bias_choice({"mode": "balanced"}, f, ram)[0], "0.10")
                self.assertEqual(L.route_bias_choice({"mode": "exact"}, f, ram)[0], "0")

    def test_chosen_fast_is_fast_on_a_small_pc(self):
        self.assertEqual(L.route_bias_choice({"mode": "fast", "mode_chosen": True}, self.IQ1M, 63.9)[0], "")

    def test_unchosen_switch_takes_the_pc_default(self):
        for s in ({}, {"mode": "fast"}, None):   # "fast" without mode_chosen: what pre-0.95 pages saved on every Apply
            self.assertEqual(L.route_bias_choice(s, self.IQ1M, 63.9)[0], "0.10")
            self.assertEqual(L.route_bias_choice(s, self.IQ1M, 127.9)[0], "")
            self.assertEqual(L.route_bias_choice(s, self.IQ2, 63.9)[0], "")


class OneSetting(unittest.TestCase):   # 1214: no Fast / Quality, only the launcher's setting and Most exact
    def test_a_saved_fast_or_quality_does_nothing(self):
        for f in (SetupSwitch.IQ1M, SetupSwitch.IQ2):
            for ram in (63.9, 127.9, 191.9):
                want = L.route_bias_choice({}, f, ram, "1214")
                q = "0.10" if want[0] == "0.15" else want[0]            # (64 GB, UD-IQ2_XXS: Quality leans no more than usual)
                for s, b in (({"mode": "balanced"}, q), ({"mode": "balanced", "mode_chosen": True}, q), ({"mode": "fast", "mode_chosen": True}, want[0])):
                    self.assertEqual(L.route_bias_choice(s, f, ram, "1214")[0], b)
                self.assertEqual(L.route_bias_choice({"mode": "exact"}, f, ram, "1214")[0], "0")
        self.assertEqual(L.route_bias_choice({}, SetupSwitch.IQ1M, 63.9, "1214")[0], "0.10")
        self.assertEqual(L.route_bias_choice({}, SetupSwitch.IQ2, 191.9, "1214")[0], "")

    def test_a_saved_quality_skips_nothing(self):
        # as 0.95.1 wrote it: chosen on 1017, then the update and a 1214 model
        for s in ({"mode": "balanced", "mode_chosen": True}, {"mode": "balanced"}):
            self.assertEqual(L.saved_quality_env(s, "1214", {})[0], {"STRATA_EXPERTS_SKIP_W": "0"})
            self.assertEqual(L.saved_quality_env(s, "1214", {"STRATA_EXPERTS_SKIP_W": "0.05"})[0], {})     # the user's own wins
            self.assertEqual(L.saved_quality_env(s, "1017", {})[0], {})
        for s in ({}, None, {"mode": "fast", "mode_chosen": True}, {"mode": "fast"}, {"mode": "exact"}):
            self.assertEqual(L.saved_quality_env(s, "1214", {}), ({}, []))      # a saved Fast = Standard

    def test_a_saved_quality_through_the_launcher(self):
        # what main() does with them: Standard's bias and answer bias stay, only the skip goes
        row, f = L.ckpt.row("1214"), SetupSwitch.IQ2
        def run(s):
            rb, _ = L.route_bias_choice(s, f, 191.9, "1214")
            rb, env, _ = L.checkpoint_speed(row, {}, rb)
            return rb, {**env, **L.saved_quality_env(s, "1214", {})[0]}
        std, fast, qual = run({}), run({"mode": "fast", "mode_chosen": True}), run({"mode": "balanced", "mode_chosen": True})
        self.assertEqual(std, fast)
        self.assertEqual(float(std[1]["STRATA_EXPERTS_SKIP_W"]), 0.10)
        self.assertEqual(qual, (std[0], {**std[1], "STRATA_EXPERTS_SKIP_W": "0"}))

    def test_1017_keeps_its_choice(self):
        self.assertEqual(L.route_bias_choice({"mode": "balanced"}, SetupSwitch.IQ2, 191.9, "1017")[0], "0.10")
        self.assertEqual(L.route_bias_choice({"mode": "fast", "mode_chosen": True}, SetupSwitch.IQ1M, 63.9, "1017")[0], "")


class HighBias(unittest.TestCase):   # 0.95's DS41_ROUTE_BIAS=0.28 line left in ds41-paths.bat, on 1214
    def test_above_020_on_1214_only(self):
        for v in ("0.28", " 0.21", "1"):
            self.assertIn("ds41-paths.bat", L.high_bias_warning("1214", {"DS41_ROUTE_BIAS": v}), v)
            self.assertEqual(L.high_bias_warning("1017", {"DS41_ROUTE_BIAS": v}), "", v)
            self.assertEqual(L.high_bias_warning(None, {"DS41_ROUTE_BIAS": v}), "", v)
        for v in ("0.20", "0.2", "0.10", "0", "", "x"):
            self.assertEqual(L.high_bias_warning("1214", {"DS41_ROUTE_BIAS": v}), "", v)
        self.assertEqual(L.high_bias_warning("1214", {}), "")


class CheckpointSpeed(unittest.TestCase):   # a checkpoint row's speed mode (data/ds41/checkpoints.json), 12-21
    ANSWER = ("STRATA_ANSWER_ROUTE_BIAS", "STRATA_ANSWER_ROUTE_BIAS_FILE")

    def row(self, cid):
        return L.ckpt.row(cid)

    def test_1214_default_is_the_shipped_routing(self):
        # 12-25: 0.10 while thinking (0.20 before), STRATA_ANSWER_ROUTE_BIAS=0.10
        # STRATA_ANSWER_ROUTE_BIAS_FILE=0 STRATA_EXPERTS_SKIP_W=0.10, no margin
        rb, env, _ = L.checkpoint_speed(self.row("1214"), {}, "")
        self.assertEqual(float(rb), 0.10)
        self.assertEqual({k: float(v) for k, v in env.items()},
                         {"STRATA_ANSWER_ROUTE_BIAS": 0.10, "STRATA_ANSWER_ROUTE_BIAS_FILE": 0.0,
                          "STRATA_EXPERTS_SKIP_W": 0.10})
        self.assertNotIn("STRATA_RB_MARGIN", env)

    def test_1017_default_is_unchanged(self):
        r = self.row("1017")
        self.assertNotIn("route_margin", r)
        self.assertNotIn("speed_env", r)
        rb, env, _ = L.checkpoint_speed(r, {}, "")
        self.assertEqual(float(rb), 0.28)
        self.assertEqual(env, {})
        for k in self.ANSWER:
            self.assertNotIn(k, env)

    def test_a_chosen_bias_wins_and_the_row_adds_nothing(self):
        # DS41_ROUTE_BIAS, the Setup card's Quality / Most exact, a small PC's 1-bit default: rb comes in non-empty
        for cid in ("1214", "1017"):
            for rb in ("0", "0.10", "0.35"):
                self.assertEqual(L.checkpoint_speed(self.row(cid), {"DS41_ROUTE_BIAS": rb}, rb), (rb, {}, []))

    def test_the_setup_switch_on_each_checkpoint(self):
        """12-21: the page's Fast on 1214 is its speed mode (0.10 thinking / 0.10 answer / skip 0.10), not flat 0.28 (that
        scored ~52-55/99 on 1214); 1017's Fast stays flat 0.28.  Quality = flat 0.10 (1017) and Most exact = 0 on both, with no
        answer bias and no light-expert skip"""
        f = "x-UD-IQ2_XXS-00001-of-00006.gguf"
        def run(cid, s, ram=191.9):
            rb, _ = L.route_bias_choice(s, f, ram, cid)
            return L.checkpoint_speed(self.row(cid), {}, rb)[:2]
        fast = {"mode": "fast", "mode_chosen": True}
        rb, env = run("1214", fast)
        self.assertEqual(float(rb), 0.10)
        self.assertEqual({k: float(v) for k, v in env.items()}, {"STRATA_ANSWER_ROUTE_BIAS": 0.10,
                         "STRATA_ANSWER_ROUTE_BIAS_FILE": 0.0, "STRATA_EXPERTS_SKIP_W": 0.10})
        self.assertEqual(run("1214", {}), run("1214", fast))              # never set: the same
        rb, env = run("1017", fast)
        self.assertEqual((float(rb), env), (0.28, {}))
        self.assertEqual(run("1214", {"mode": "balanced"}), run("1214", {}))      # one setting: the same bias
        self.assertEqual(run("1017", {"mode": "balanced"}), ("0.10", {}))
        for cid in ("1214", "1017"):
            self.assertEqual(run(cid, {"mode": "exact"}), ("0", {}))

    def test_the_users_own_engine_vars_win(self):
        rb, env, _ = L.checkpoint_speed(self.row("1214"), {"STRATA_EXPERTS_SKIP_W": "0"}, "")
        self.assertEqual(float(rb), 0.10)
        self.assertNotIn("STRATA_EXPERTS_SKIP_W", env)
        self.assertEqual(float(env["STRATA_ANSWER_ROUTE_BIAS"]), 0.10)

    def test_the_answer_pair_goes_together(self):
        # the user's own answer bias without the file part: the engine's rule (file part = the answer bias) holds
        for k in self.ANSWER:
            _, env, _ = L.checkpoint_speed(self.row("1214"), {k: "0.05"}, "")
            for a in self.ANSWER:
                self.assertNotIn(a, env)
            self.assertIn("STRATA_EXPERTS_SKIP_W", env)

    def test_the_engine_vars_of_a_row_hold_in_every_mode(self):
        env, lines = L.checkpoint_env(self.row("1214"), {})
        self.assertEqual(env, {"STRATA_SINK_GUARD": "1"})
        self.assertEqual(len(lines), 1)
        self.assertEqual(L.checkpoint_env(self.row("1214"), {"STRATA_SINK_GUARD": "0"}), ({}, []))   # the user's wins
        self.assertEqual(L.checkpoint_env(self.row("1017"), {}), ({}, []))
        self.assertEqual(L.checkpoint_env(self.row("v41"), {}), ({}, []))

    def test_focus_names_the_models_checkpoint(self):
        self.assertEqual(L.focus_env(self.row("1214"), {}), ({}, []))
        self.assertEqual(L.focus_env(self.row("1214"), {"STRATA_FOCUS": " "}), ({}, []))
        here = os.path.abspath(__file__)
        env, lines = L.focus_env(self.row("1214"), {"STRATA_FOCUS": here})
        self.assertEqual(env, {"STRATA_FOCUS": here.replace("\\", "/"), "STRATA_FOCUS_CKPT": "1214"})
        self.assertEqual(len(lines), 1)
        # a path is seen from the program's folder; quotes around it do not count; the user's own checkpoint stays
        env, _ = L.focus_env(self.row("1017"), {"STRATA_FOCUS": '"tools/v41/ckpt.py"', "STRATA_FOCUS_CKPT": "1214"})
        self.assertEqual(env, {"STRATA_FOCUS": os.path.join(L.ROOT, "tools/v41/ckpt.py").replace("\\", "/")})
        env, lines = L.focus_env(self.row("1214"), {"STRATA_FOCUS": "no/such-1214.str"})
        self.assertEqual(env["STRATA_FOCUS"], "")
        self.assertIn("WARNING", lines[0])
        # the second file, alone or beside the first
        env, lines = L.focus_env(self.row("1214"), {"STRATA_FOCUS2": here})
        self.assertEqual((env, len(lines)), ({"STRATA_FOCUS2": here.replace("\\", "/"), "STRATA_FOCUS_CKPT": "1214"}, 1))
        env, lines = L.focus_env(self.row("1214"), {"STRATA_FOCUS": here, "STRATA_FOCUS2": "no/such-1214.str"})
        self.assertEqual((env["STRATA_FOCUS"], env["STRATA_FOCUS2"], len(lines)), (here.replace("\\", "/"), "", 2))

    def test_a_margin_row_still_works(self):   # the hook keeps route_margin for a future row
        r = {"id": "x", "route_bias": 0.28, "route_margin": 0.05}
        self.assertEqual(L.checkpoint_speed(r, {}, "")[1], {"STRATA_RB_MARGIN": "0.05"})
        self.assertEqual(L.checkpoint_speed(r, {"STRATA_RB_MARGIN": "-1"}, "")[1], {})
        self.assertEqual(L.checkpoint_speed({"id": "y"}, {}, ""), ("", {}, []))   # no row bias: the config's

    def test_a_row_without_a_bias_keeps_its_switches_together(self):
        row = {"id": "1214", "route_bias": 0.10, "speed_env": {"STRATA_ROUTE_BIAS_ROWS": "0/0", "STRATA_EXPERTS_SKIP_W": 0.13,
               "STRATA_EXPERTS_SKIP_ROWS": 0.13, "STRATA_ANSWER_ROUTE_BIAS": 0.10, "STRATA_ANSWER_ROUTE_BIAS_FILE": 0}}
        answer = {"STRATA_ANSWER_ROUTE_BIAS": "0.1", "STRATA_ANSWER_ROUTE_BIAS_FILE": "0"}
        rb, env, _ = L.checkpoint_speed(row, {}, "")
        self.assertEqual(rb, "0.1")      # above 0: the engine takes 0 as exact routing, without any skip
        self.assertEqual(env, {**answer, "STRATA_ROUTE_BIAS_ROWS": "0/0", "STRATA_EXPERTS_SKIP_W": "0.13", "STRATA_EXPERTS_SKIP_ROWS": "0.13"})
        for k in L.ROWS_GROUP:           # one of them is the user's: none of the row's, and the bias works as before
            self.assertEqual(L.checkpoint_speed(row, {k: "0.05"}, "")[1], answer)
        self.assertEqual(L.checkpoint_speed(row, {"DS41_ROUTE_BIAS": "0"}, "0"), ("0", {}, []))
        self.assertEqual(L.with_quality(env, L.saved_quality_env({"mode": "balanced"}, "1214", {})[0]), {**answer, "STRATA_EXPERTS_SKIP_W": "0"})
        self.assertEqual(L.with_quality(env, {}), env)

    def test_the_launcher_bat_sets_none_of_them(self):
        # Start DeepSeek.bat runs ds41_local.py with its own environment: a var it set would count as the user's
        with open(os.path.join(L.ROOT, "Start DeepSeek.bat"), encoding="utf-8", errors="replace") as f:
            bat = f.read().lower()
        for k in ("DS41_ROUTE_BIAS", "STRATA_RB_MARGIN", "STRATA_EXPERTS_SKIP_W") + self.ANSWER:
            self.assertNotIn(f"set {k.lower()}=", bat)
            self.assertNotIn(f'set "{k.lower()}=', bat)


if __name__ == "__main__":
    unittest.main()
