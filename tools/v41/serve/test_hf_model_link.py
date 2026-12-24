#!/usr/bin/env python3
"""Offline tests of the Hugging Face model-link installer."""
import hashlib
import io
import os
import struct
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(__file__))
import pick_model as P
import setup_panel as SP


def gguf(arch="deepseek41", engram=False, tensors=()):
    def string(s):
        data = s.encode()
        return struct.pack("<Q", len(data)) + data
    meta = string("general.architecture") + struct.pack("<I", 8) + string(arch)
    tensors = list(tensors) + ([("per_layer_token_embd.weight", 11)] if engram else [])
    body = b"".join(string(n) + struct.pack("<IQIQ", 1, 128, t, 0) for n, t in tensors)
    return b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1) + meta + body


class ModelLinkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.first = "IQ2/DeepSeek-V4.1-Flash-1214-00001-of-00002.gguf"
        self.second = self.first.replace("00001-of-", "00002-of-")
        self.files = {self.first: gguf(), self.second: gguf(engram=True)}
        self.rev = "a" * 40
        self.choice = self.root / "model-choice.txt"
        self.choice.write_text("old.gguf\n")
        self.patches = [patch.object(P, "CHOICE", str(self.choice)),
                patch.dict(os.environ, {"DS41_MODELS": str(self.models)}),
                        patch.object(P.shutil, "disk_usage", return_value=types.SimpleNamespace(free=10**14)),
                        patch.object(P.ckpt, "which", return_value=("1214", None, "name"))]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def api(self):
        siblings = [types.SimpleNamespace(rfilename=k, size=len(v), lfs=types.SimpleNamespace(sha256=hashlib.sha256(v).hexdigest()))
                    for k, v in self.files.items()]
        info = types.SimpleNamespace(sha=self.rev, siblings=siblings)
        return types.SimpleNamespace(HfApi=lambda **kwargs: types.SimpleNamespace(model_info=lambda *a, **kw: info))

    def download(self, hf, args, name):
        dst = Path(args[args.index("--local-dir") + 1])
        for name in args[1:args.index("--revision")]:
            target = dst / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self.files[name])
        return 0

    def verify(self, cmd):
        dst = Path(cmd[cmd.index("--dir") + 1])
        for name in cmd[cmd.index("--dir") + 2:]:
            p = dst / name
            Path(str(p) + ".ok").write_text(hashlib.sha256(p.read_bytes()).hexdigest())
        return 0

    def install(self, answers, verifier=None):
        with patch.dict(sys.modules, {"huggingface_hub": self.api()}), patch("builtins.input", side_effect=answers), \
             patch.object(P, "_download", side_effect=self.download), patch.object(P.subprocess, "call", side_effect=verifier or self.verify), \
             redirect_stdout(io.StringIO()) as out:
            result = P.get_hf_link()
        return result, out.getvalue()

    def test_links_and_incomplete_shards(self):
        self.assertEqual(P.hf_link("https://huggingface.co/org/repo/tree/main/IQ2"), ("org/repo", "main", "IQ2", False))
        self.assertEqual(P.hf_link("https://huggingface.co/org/repo/blob/main/one.gguf"), ("org/repo", "main", "one.gguf", True))
        for bad in ("http://huggingface.co/o/r", "https://hf-mirror.com/org/repo", "https://evil.example/o/r", "https://huggingface.co/o/r/blob/main/%2e%2e/a.gguf",
                    "https://huggingface.co/o/r/blob/main/a.safetensors"):
            with self.assertRaises(ValueError):
                P.hf_link(bad)
        self.assertEqual(P.hf_candidates({self.first: ("hash", 1)}), [])
        self.assertEqual(P.hf_candidates({k: ("hash", 1) for k in self.files}, self.second, True), [])

    def test_download_select_and_show_in_catalog(self):
        rc, output = self.install(["https://huggingface.co/org/repo/tree/main/IQ2", "1", "y"])
        self.assertEqual(rc, 0, output)
        choice = self.choice.read_text().strip()
        self.assertTrue(choice.endswith(self.first))
        self.assertTrue((self.models / choice).is_file())
        found = [c for c in SP.custom_models(str(self.models)) if c["id"] == choice]
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0]["ok"])
        self.assertFalse(found[0]["needs_default"])

    def test_cancel_and_verification_failure_never_change_choice(self):
        for answers, verifier in ((["https://huggingface.co/org/repo", "1", "n"], None),
                                  (["https://huggingface.co/org/repo", "1", "y"], lambda cmd: 1),
                                  (["https://huggingface.co/org/repo", "1", "y"], lambda cmd: 0)):
            rc, _ = self.install(answers, verifier)
            self.assertEqual(rc, 11)
            self.assertEqual(self.choice.read_text(), "old.gguf\n")
            self.assertEqual(SP.custom_models(str(self.models)), [])

    def test_missing_engram_and_wrong_architecture_are_not_selected(self):
        for data in ({self.first: gguf(), self.second: gguf()},
                     {self.first: gguf("qwen3"), self.second: gguf(engram=True)}):
            self.files = data
            rc, _ = self.install(["https://huggingface.co/org/repo", "1", "y"])
            self.assertEqual(rc, 11)
            self.assertEqual(self.choice.read_text(), "old.gguf\n")
            self.assertEqual(SP.custom_models(str(self.models)), [])

    def test_separate_engram_gguf_is_downloaded(self):
        # ISTA-DASLab's 1214 GSQ-RCO IQ1_S: Q1_0 experts, the Engram tables in their own GGUF beside the shards
        first = "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00002.gguf"
        engram = "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"
        self.files = {first: gguf(tensors=[("blk.0.ffn_gate_exps.weight", 41)]),
                      first.replace("00001-of-", "00002-of-"): gguf(),
                      engram: gguf(tensors=[("per_layer_token_embd.weight", 20)])}
        rc, output = self.install(["https://huggingface.co/org/repo", "2", "y", "y"])   # 1 = the Engram file itself
        self.assertEqual(rc, 0, output)
        self.assertIn(engram, output)
        dst = self.models / "custom" / "huggingface" / "org" / "repo" / self.rev
        self.assertTrue((dst / (engram + ".ok")).is_file())
        self.assertTrue(self.choice.read_text().strip().endswith(first))
        # declined: nothing selected
        self.choice.write_text("old.gguf\n")
        (dst / (engram + ".ok")).unlink()
        rc, _ = self.install(["https://huggingface.co/org/repo", "2", "y", "n"])
        self.assertEqual(rc, 11)
        self.assertEqual(self.choice.read_text(), "old.gguf\n")

    def test_single_file_needs_matching_default(self):
        self.files = {"DeepSeek-V4.1-Flash-1214.gguf": gguf()}
        rc, output = self.install(["https://huggingface.co/org/repo", "1", "y"])
        self.assertEqual(rc, 11, output)
        self.assertIn("needs checkpoint 1214", output)
        self.assertEqual(self.choice.read_text(), "old.gguf\n")

    def test_expert_map_and_checkpoint_override(self):
        name = "expert-selection/DeepSeek-V4.1-Flash-1214.kept-experts.json"
        self.files[name] = b'{}'
        with patch.dict(os.environ, {"DS41_CHECKPOINT": "1017"}):
            rc, output = self.install(["https://huggingface.co/org/repo", "1", "y"])
        self.assertEqual(rc, 11, output)
        self.assertIn("DS41_CHECKPOINT", output)
        self.assertEqual(self.choice.read_text(), "old.gguf\n")
        self.assertTrue((self.models / "custom" / "huggingface" / "org" / "repo" / self.rev / name).is_file())

if __name__ == "__main__":
    unittest.main()
