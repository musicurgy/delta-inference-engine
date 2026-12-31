#!/usr/bin/env python3
"""Tests for remove_model.py ("R" in Choose Model.bat).  CPU, no model: a made-up model folder with tiny files.
Run: python tools/v41/serve/test_remove_model.py"""
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for _k in ("DS41_CHECKPOINT", "DS41_GGUF"):
    os.environ.pop(_k, None)
os.environ["DS41_CHECKPOINT"] = "1214"   # pick_model reads its checkpoint once, at import
import pick_model as P  # noqa: E402
import remove_model as R  # noqa: E402

Q = "UD-IQ2_XXS"


def shard(cid, i, n=2, q=Q):
    return f"unsloth/{q}/DeepSeek-V4.1-Flash-{cid}-{q}-{i:05d}-of-{n:05d}.gguf"


OLD = [shard("1017", 1), shard("1017", 2), "DeepSeek-V4.1-Flash-1017-Q2.gguf", "DeepSeek-V4.1-Flash-1017-Vision.gguf",
       "V41-1017-MTP-iq2xxs-imx.gguf", "engram-hot-2g.bin", "ds41-gsq-iq1_m.gguf",
       "exl3/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw/model-00001-of-00001.safetensors"]
NEW = [shard("1214", 1), shard("1214", 2), "DeepSeek-V4.1-Flash-1214-Vision.gguf", "V41-1214-MTP-iq2xxs.gguf",
       "engram-hot-2g-1214.bin"]
OTHER = ["tokenizer/vocab.json", "custom/DeepSeek-V4.1-Flash-1017-mine.gguf", "speech/silero_vad.onnx", "deepseek/config.json",
         "V41-1017-notes.txt", "DeepSeek-V4.1-Flash-1017-backup.gguf", f"unsloth/{Q}/mine-1017.gguf",
         "unsloth/.cache/huggingface/download/x.incomplete", "engram/model-00047-of-00048.safetensors",
         "exl3/DeepSeek-V4.1-Flash-1017-EXL3-2.5bpw/README.md"]


class Remove(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, True)
        self.m = os.path.join(self.root, "models")      # the default place: inside the project folder
        for f in OLD + NEW + OTHER:
            self.put(f)
        for f in (OLD[0], OLD[2]):
            self.put(f + ".ok")
        self.local = os.path.join(self.root, "tools", "v41", "serve", "local")
        os.makedirs(self.local)
        self.started("1214")
        self.config({"cwd": self.root, "args": ["-m", self.at(NEW[0])]})
        Path(self.root, "model-choice.txt").write_text(NEW[0] + "\n")
        for p in (mock.patch.object(P, "ROOT", self.root), mock.patch.object(P, "CHOICE", os.path.join(self.root, "model-choice.txt")),
                  mock.patch.object(sys, "argv", ["pick_model.py"]), mock.patch.dict(os.environ, {"DS41_MODELS": self.m, "DS41_RAM_GB": "192"})):
            p.start()
            self.addCleanup(p.stop)

    def at(self, f):
        return os.path.join(self.m, *f.split("/"))

    def put(self, f, text="x" * 10):
        os.makedirs(os.path.dirname(self.at(f)), exist_ok=True)
        Path(self.at(f)).write_text(text)

    def started(self, cid, model=NEW[0], loaded="k"):
        """the last start: ds41_local.py's record, and the server's (it writes its own once the model has loaded)"""
        Path(self.local, "model-key.json").write_text(json.dumps({"load_key": "k", "checkpoint": cid, "model": os.path.basename(model)}))
        Path(self.local, "ds41-windows.last-start.json").write_text(json.dumps({"seconds": 50.0, "model": loaded}))

    def config(self, d):
        Path(self.local, "ds41-windows.json").write_text(json.dumps(d))

    def plan(self, cid="1017", env=None):
        return [f for f, _, _ in R.plan(self.m, cid, P.TABLE, P.UNSLOTH_Q_1017, P.GSQ_ALL, self.root, env or {})]

    def tree(self):
        return sorted(p.relative_to(self.m).as_posix() for p in Path(self.m).rglob("*") if p.is_file())

    def menu(self, *answers):
        """Choose Model with these answers -> (exit code, what it printed)"""
        out, left = io.StringIO(), list(answers)
        with contextlib.redirect_stdout(out), mock.patch("builtins.input", lambda *_: left.pop(0)):
            try:
                rc = P.main()
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue()

    def test_the_list_is_that_checkpoints_files_only(self):
        self.assertEqual(sorted(self.plan()), sorted(OLD))
        self.assertEqual(sorted(self.plan("1214")), sorted(set(NEW) - {NEW[0], NEW[1]}))   # the last start's model is used

    def test_yes_deletes_the_listed_files_and_nothing_else(self):
        rc, out = self.menu("R", "yes")
        self.assertEqual(rc, 0, out)
        for f in OLD:
            self.assertIn(f, out)
        self.assertIn("(+ its .ok)", out)
        self.assertEqual(self.tree(), sorted(NEW + OTHER))
        self.assertNotIn("R. Remove", self.menu("")[1])      # nothing left to offer
        self.assertEqual(Path(P.CHOICE).read_text().strip(), NEW[0])

    def test_anything_but_yes_keeps_them(self):
        before = self.tree()
        for a in ("", "y", "no", "R"):
            self.assertIn("Nothing was deleted", self.menu("r", a)[1], a)
        self.assertIn("Nothing changed", self.menu("")[1])
        self.assertEqual(self.tree(), before)

    def test_not_before_the_new_model_has_started(self):
        before = self.tree()
        self.started("1017")
        rc, out = self.menu("R", "yes")
        self.assertEqual(rc, 1)
        self.assertIn("1214 has not started on this PC yet", out)
        self.started("1214")
        os.remove(os.path.join(self.local, "ds41-windows.last-start.json"))   # begun, never loaded
        self.assertIn("has not started", self.menu("R", "yes")[1])
        self.started("1214", loaded=None)                    # 0.94's load time, still there: it has no key
        self.assertIn("has not started", self.menu("R", "yes")[1])
        self.started("1214", model="custom/other-1214.gguf")   # another file of 1214 has started, not this one
        self.assertIn("has not started", self.menu("R", "yes")[1])
        self.assertEqual(self.tree(), before)

    def test_not_without_a_model_in_use(self):
        """no model-choice.txt, no ds4 Q2 GGUF of 1214's: the model folder itself (its name may say 1214) is no model"""
        os.remove(P.CHOICE)
        self.m = os.path.join(self.root, "DeepSeek-1214")
        os.rename(os.path.join(self.root, "models"), self.m)
        os.environ["DS41_MODELS"] = self.m
        before = self.tree()
        self.assertIn("not complete", self.menu("R", "yes")[1])
        self.assertEqual(self.tree(), before)

    def test_not_while_the_new_model_is_incomplete(self):
        self.started("1214")
        os.remove(self.at(NEW[1]))
        self.assertIn("not complete", self.menu("R", "yes")[1])
        self.assertTrue(os.path.exists(self.at(OLD[0])))

    def test_files_a_setting_or_the_last_start_uses_stay(self):
        self.assertNotIn(OLD[2], self.plan(env={"DS41_ENGRAM": self.at(OLD[2])}))
        got = self.plan(env={"DS41_GGUF": self.at(OLD[0])})                    # the first shard names them all
        self.assertFalse({OLD[0], OLD[1]} & set(got))
        self.assertNotIn(OLD[-1], self.plan(env={"DS41_EXL3": os.path.dirname(self.at(OLD[-1]))}))
        self.config({"args": ["-m", self.at(NEW[0])], "env": {"X": self.at(OLD[4])}})
        self.assertNotIn(OLD[4], self.plan())

    def test_a_stamp_of_another_checkpoint_wins_over_the_name(self):
        self.put(OLD[4] + ".ckpt.json", json.dumps({"checkpoint": "1214"}))
        self.assertNotIn(OLD[4], self.plan())

    def test_an_old_installs_engram_shards_go_with_its_slim_copy(self):
        f = "engram/model-00047-of-00048.safetensors"
        self.assertNotIn(f, self.plan())
        self.put("ds4-q2-slim.gguf")
        self.assertIn(f, self.plan())

    @unittest.skipUnless(os.name == "nt", "Windows' file sharing")
    def test_an_open_file_stops_it(self):
        before = self.tree()
        with open(self.at(OLD[1]), "rb"):
            rc, out = self.menu("R", "yes")
        self.assertEqual(rc, 1)
        self.assertIn("close DeepSeek's window first", out)
        self.assertEqual(self.tree(), before)


if __name__ == "__main__":
    unittest.main()
