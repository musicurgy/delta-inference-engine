"""tools/v41/test_setup_space.py - the drafter plan setup_space.py gives first-start.bat (and its space check), which must
follow setup-ds41-models.bat's rules: 0.94's imatrix drafter first; from 0.93's, the new one is made only for free
(the full-size drafter still on disk) or when asked (drafter-imx / DS41_DRAFTER_IMX=1), else "opt-in"; 0.93's kept when
this engine cannot make the new one, never a loop of downloads.

    python -m unittest tools/v41/test_setup_space.py
"""
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import setup_space as S  # noqa: E402


class DrafterPlan(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.TemporaryDirectory()
        self.m = self.d.name
        self.env = mock.patch.dict(os.environ, {"DS41_NO_DRAFTER": "", "DS41_DRAFTER_IMX": ""})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.d.cleanup()

    def touch(self, name):
        open(os.path.join(self.m, name), "wb").close()

    def plan(self, usable):
        with mock.patch.object(S, "imatrix_usable", return_value=usable):
            return S.drafter_plan(self.m)

    def test_fresh_install_makes_it(self):
        self.assertEqual(self.plan(True), "make")
        self.assertEqual(self.plan(False), "make")      # the uniform one, as 0.93 made it

    def test_imx_present_is_done(self):
        self.touch(S.IMX_NAME)
        self.assertEqual(self.plan(True), "none")
        self.touch(S.UNIFORM_NAME)
        self.assertEqual(self.plan(True), "none")

    def test_093_install_without_source_is_opt_in(self):
        self.touch(S.UNIFORM_NAME)
        self.assertEqual(self.plan(True), "opt-in")     # no 7.9 GB download unasked

    def test_093_install_with_source_upgrades_free(self):
        self.touch(S.UNIFORM_NAME)
        self.touch(S.SOURCE_NAME)
        self.assertEqual(self.plan(True), "upgrade")    # made from the full-size drafter on disk, no download

    def test_093_install_asked_for_it_upgrades(self):
        self.touch(S.UNIFORM_NAME)
        with mock.patch.dict(os.environ, {"DS41_DRAFTER_IMX": "1"}):
            self.assertEqual(self.plan(True), "upgrade")

    def test_093_install_old_engine_keeps_uniform(self):
        self.touch(S.UNIFORM_NAME)
        self.touch(S.SOURCE_NAME)
        self.assertEqual(self.plan(False), "none")      # no download loop when the engine cannot use the matrix
        with mock.patch.dict(os.environ, {"DS41_DRAFTER_IMX": "1"}):
            self.assertEqual(self.plan(False), "none")

    def test_no_drafter_under_14_gb(self):
        with mock.patch.dict(os.environ, {"DS41_NO_DRAFTER": "1"}):
            self.assertEqual(self.plan(True), "none")

    def test_a_checkpoint_without_its_own_matrix_requantises_uniformly(self):
        """R-2: a row with no derived.drafter_imatrix never borrows 1017's"""
        with mock.patch.dict(S._DE, {"drafter_imatrix": None}):
            self.assertFalse(S.imatrix_usable())
        with mock.patch.dict(S._CK, {"id": "v41"}):   # 1017's matrix offered to another checkpoint
            self.assertFalse(S.imatrix_usable())

    def test_shipped_matrix_is_in_the_repo(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        p = os.path.join(root, "tools", "v41", "serve", "drafter-imatrix.bin")
        self.assertTrue(os.path.exists(p))
        with open(p, "rb") as f:
            self.assertEqual(int.from_bytes(f.read(4), "little"), 9)   # 3 blocks x w1 / w2 / w3

    def test_the_space_check_runs(self):
        """main() itself, with the three choice files read (model, pictures, voice): a picked model needs no main model"""
        import contextlib
        import io
        import tempfile
        with tempfile.TemporaryDirectory() as d, mock.patch.object(S, "ROOT", d):
            m = os.path.join(d, "models")
            os.makedirs(os.path.join(m, "custom"))
            for f, text in (("model-choice.txt", "custom/Gr\u00f6\u00dfe.gguf"), ("vision-choice.txt", "off"), ("voice-choice.txt", "off")):
                with open(os.path.join(d, f), "w", encoding="utf-8") as fo:
                    fo.write(text + "\n")
            env = {k: v for k, v in os.environ.items() if k not in ("DS41_VISION", "DS41_VOICE")}
            with mock.patch.dict(os.environ, {**env, "DS41_NO_DRAFTER": "1"}, clear=True), contextlib.redirect_stdout(io.StringIO()):
                self.assertIsNone(S.picked_model(m))                       # named, not there
                open(os.path.join(m, "custom", "Gr\u00f6\u00dfe.gguf"), "wb").close()
                self.assertTrue(S.picked_model(m))
                with mock.patch.object(S.sys, "argv", ["setup_space.py", m]):
                    self.assertEqual(S.main(), 0)
                for there, rc in ((m, 0), (os.path.join(d, "other"), 1)):
                    with mock.patch.object(S.sys, "argv", ["setup_space.py", "--picked", there]):
                        self.assertEqual(S.main(), rc)

    def test_a_cut_off_download_is_not_counted_as_done(self):
        """the downloader never goes on with an .incomplete file, so the whole model still has to fit beside it"""
        import contextlib
        import io
        import tempfile
        with tempfile.TemporaryDirectory() as d, mock.patch.object(S, "ROOT", d), mock.patch.object(S, "Q2_NAME", "q2.gguf"), \
                mock.patch.object(S, "Q2", 1000.0), mock.patch.object(S, "MARGIN", 0.0), \
                mock.patch.dict(os.environ, {"DS41_NO_DRAFTER": "1", "DS41_VISION": "off", "DS41_VOICE": "off", "DS41_SKIP_SPACE_CHECK": ""}):
            left = os.path.join(d, ".cache", "huggingface", "download")
            os.makedirs(left)
            with open(os.path.join(left, "q2.gguf.0a1b2c3d.incomplete"), "wb") as f:
                f.write(bytes(600))
            for free, rc in ((500, 1), (1000, 0)):
                with mock.patch.object(S.shutil, "disk_usage", return_value=mock.Mock(free=free)), \
                        mock.patch.object(S.sys, "argv", ["setup_space.py", d]), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(S.main(), rc)


if __name__ == "__main__":
    unittest.main()
