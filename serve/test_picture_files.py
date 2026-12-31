"""serve/test_picture_files.py - which folders of encoded pictures a server removes (serve/picture_files.py): old ones of
the exact name that no server holds, and nothing else.  Every folder is made in a temporary folder of the test's own; the
PC's real temp folder is never swept here.

    python -m unittest serve.test_picture_files -v
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import picture_files as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OLD = 3 * 24 * 3600


class Sweep(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.top = Path(t.name)

    def folder(self, name, files=("0a1b.sve",), age=OLD, parent=None):
        d = (parent or self.top) / name
        d.mkdir()
        for f in files:
            (d / f).write_bytes(b"x" * 10)
        self.age(d, age)
        return d

    @staticmethod
    def age(d, age):
        t = time.time() - age
        for p in [*d.iterdir(), d]:
            os.utime(p, (t, t))

    def sweep(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            n = P.sweep(self.top)
        return n, out.getvalue()

    def test_old_ones_go(self):
        self.folder("strata-vision-abcd1234")
        self.folder("strata-vision-ab_d1235", ())
        self.folder("strata-vision-abcd1236", ("in-use", "k.sve", "req-12.sve", "k.img"))      # its server is gone
        n, log = self.sweep()
        self.assertEqual((n, list(self.top.iterdir())), (3, []))
        self.assertIn("removed 3 old folders", log)
        self.assertEqual(self.sweep(), (0, ""))

    def test_everything_else_stays(self):
        self.folder("strata-vision-newfold1", age=3600)
        young = self.folder("strata-vision-newfile1")
        (young / "b.sve").write_bytes(b"new")                                                 # used an hour ago
        os.utime(young, (time.time() - OLD,) * 2)
        for name in ("strata-vision-", "strata-vision-toolong123", "strata-vision-Upper123", "strata-vision-test-abc",
                     "strata-images-abcd1234", "xstrata-vision-abcd1234", "strata-vision-a.cd1234"):
            self.folder(name)
        self.folder("strata-vision-foreign1", ("0a.sve", "letter.docx"))
        inner = self.folder("strata-vision-nested01")
        self.folder("deeper", parent=inner)
        self.age(inner, OLD)
        (self.top / "strata-vision-isafile1").write_bytes(b"x")
        os.utime(self.top / "strata-vision-isafile1", (time.time() - OLD,) * 2)
        before = sorted(str(p) for p in self.top.rglob("*"))
        self.assertEqual(self.sweep(), (0, ""))
        self.assertEqual(sorted(str(p) for p in self.top.rglob("*")), before)

    def link(self, at, to):
        if os.name == "nt":
            import _winapi
            _winapi.CreateJunction(str(to), str(at))
        else:
            os.symlink(to, at, target_is_directory=True)

    def test_a_link_is_not_followed(self):
        with tempfile.TemporaryDirectory() as other:
            keep = Path(other) / "0a1b.sve"
            keep.write_bytes(b"mine")
            os.utime(keep, (time.time() - OLD,) * 2)
            os.utime(other, (time.time() - OLD,) * 2)
            self.link(self.top / "strata-vision-linked01", other)
            holder = self.folder("strata-vision-holds001")
            self.link(holder / "k.sve", other)                                                # a link inside, too
            os.utime(holder, (time.time() - OLD,) * 2)
            self.assertEqual(self.sweep()[0], 0)
            self.assertEqual(keep.read_bytes(), b"mine")
            os.rmdir(holder / "k.sve") if os.name == "nt" else os.unlink(holder / "k.sve")
            os.rmdir(self.top / "strata-vision-linked01") if os.name == "nt" else os.unlink(self.top / "strata-vision-linked01")

    def test_a_running_server_keeps_its_folder(self):
        d = self.folder("strata-vision-running1")
        code = ("import sys, time; sys.path.insert(0, sys.argv[1]); from serve import picture_files as P\n"
                "hold = P.claim(sys.argv[2]); print('held', flush=True); time.sleep(60)")
        p = subprocess.Popen([sys.executable, "-B", "-c", code, str(ROOT), str(d)], stdout=subprocess.PIPE, text=True)
        try:
            self.assertEqual(p.stdout.readline().strip(), "held")
            self.age(d, OLD)                                                                  # idle for days
            self.assertEqual(self.sweep()[0], 0)
            self.assertTrue((d / "0a1b.sve").exists())
        finally:
            p.kill()                                                                          # as a crash: no cleanup
            p.wait()
            p.stdout.close()
        end, n = time.monotonic() + 20, 0
        while not n and time.monotonic() < end:         # (a venv's python.exe is a starter: the real one ends a moment later)
            n = self.sweep()[0]
            time.sleep(0.05)
        self.assertEqual(n, 1)

    @unittest.skipUnless(os.name == "nt", "Windows keeps a process's working folder")
    def test_an_older_versions_encoder_keeps_its_folder(self):
        d = self.folder("strata-vision-nolock01")
        p = subprocess.Popen([sys.executable, "-c", "print('up', flush=True); import time; time.sleep(60)"], cwd=d,
                             stdout=subprocess.PIPE, text=True)
        try:
            p.stdout.readline()
            self.assertEqual(self.sweep()[0], 0)
            self.assertTrue((d / "0a1b.sve").exists())
        finally:
            p.kill()
            p.wait()
            p.stdout.close()

    def test_a_folder_that_cannot_be_read_does_not_stop_it(self):
        self.assertEqual(P.sweep(self.top / "none"), 0)
        self.folder("strata-vision-first001")
        self.folder("strata-vision-second01")
        real = os.rename

        def rename(a, b):
            if "first001" in str(a):
                raise PermissionError
            real(a, b)
        with mock.patch.object(P.os, "rename", rename):
            self.assertEqual(self.sweep()[0], 1)
        self.assertEqual([p.name for p in self.top.iterdir()], ["strata-vision-first001"])


class TheServersOwn(unittest.TestCase):
    def vision(self, top):
        from serve import server
        v = server.Vision.__new__(server.Vision)
        v.dir = Path(top) / "strata-vision-own00001"
        v.dir.mkdir()
        v.hold, v.proc, v.stopped = P.claim(v.dir), None, True
        (v.dir / "k.sve").write_bytes(b"x")
        return v

    def test_stop_and_window_close_remove_it(self):
        for how in ("shutdown", "window_closed"):
            with self.subTest(how), tempfile.TemporaryDirectory() as t:
                v = self.vision(t)
                proc = v.proc = mock.Mock() if how == "window_closed" else None
                getattr(v, how)()
                self.assertFalse(v.dir.exists())
                if proc:
                    proc.kill.assert_called_once()
                getattr(v, how)()                                                             # twice is fine

    @unittest.skipUnless(os.name == "nt", "a console window")
    def test_a_closed_window_cleans_up(self):
        """A real console of its own, hidden, that gets Windows' close message."""
        code = ("import ctypes, sys, time; sys.path.insert(0, sys.argv[1]); from pathlib import Path\n"
                "from serve import picture_files as P\n"
                "f = Path(sys.argv[2]); P.on_window_close(lambda: (f / 'k.sve').unlink())\n"
                "(f / 'window').write_text(str(ctypes.windll.kernel32.GetConsoleWindow()))\n"
                "time.sleep(60)")
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "k.sve").write_bytes(b"x")
            si = subprocess.STARTUPINFO(dwFlags=subprocess.STARTF_USESHOWWINDOW, wShowWindow=0)
            p = subprocess.Popen([sys.executable, "-B", "-c", code, str(ROOT), t], startupinfo=si,
                                 creationflags=subprocess.CREATE_NEW_CONSOLE)
            try:
                end, said = time.monotonic() + 30, Path(t) / "window"
                while time.monotonic() < end and not (said.exists() and said.read_text()):
                    time.sleep(0.1)
                hwnd = int(said.read_text())
                if not hwnd:
                    self.skipTest("no console window here")
                import ctypes
                from ctypes import wintypes
                post = ctypes.WinDLL("user32").PostMessageW
                post.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
                post(hwnd, 0x0010, 0, 0)                                                      # WM_CLOSE
                p.wait(timeout=20)
                self.assertFalse((Path(t) / "k.sve").exists())
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()


if __name__ == "__main__":
    unittest.main()
