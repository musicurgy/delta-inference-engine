"""tools/xolotl/fetch-llama.sh over a checkout that carries an older release's patch: the new patch must go on, and what was
there must be kept (git stash).  A small local repository stands in for llama.cpp; no network."""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASH = next((b for b in (r"C:\Program Files\Git\bin\bash.exe", shutil.which("bash")) if b and Path(b).exists()), None)


def git(d, *a):
    return subprocess.run(["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@localhost", "-c", "core.autocrlf=false", *a],
                          check=True, capture_output=True, text=True).stdout


@unittest.skipUnless(BASH and shutil.which("git"), "needs bash and git")
class Update(unittest.TestCase):
    def test_older_patch_is_replaced(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            t = Path(t); up = t / "up"; up.mkdir(); git(up, "init", "-q")
            (up / "a.c").write_bytes(b"1\n2\n3\n"); git(up, "add", "."); git(up, "commit", "-q", "-m", "pin")
            pin = git(up, "rev-parse", "HEAD").strip()
            (up / "a.c").write_bytes(b"1\nnew\n3\n"); (up / "n.c").write_bytes(b"new file\n"); git(up, "add", "-N", "n.c")
            patch = git(up, "diff"); git(up, "reset", "-q", "--hard")
            r = t / "repo"; (r / "tools/xolotl/ggml").mkdir(parents=True); (r / "third_party").mkdir()
            sh = (ROOT / "tools/xolotl/fetch-llama.sh").read_text(encoding="utf-8")
            old = next(x for x in sh.splitlines() if x.startswith("PIN="))
            (r / "tools/xolotl/fetch-llama.sh").write_bytes(sh.replace(old, "PIN=" + pin).encode())
            (r / "tools/xolotl/ggml/xolotl-ggml.patch").write_bytes(patch.encode())
            dst = r / "third_party/llama.cpp"; git(t, "clone", "-q", str(up), str(dst)); git(dst, "config", "core.autocrlf", "false")
            (dst / "a.c").write_bytes(b"1\nold\n3\n"); (dst / "n.c").write_bytes(b"old file\n")      # the older release's patch
            for said in ("put aside", "already carries"):                                          # the update, then a second run
                p = subprocess.run([BASH, "tools/xolotl/fetch-llama.sh"], cwd=r, capture_output=True, text=True, env=dict(os.environ))
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertIn(said, p.stdout)
                self.assertEqual((dst / "a.c").read_bytes(), b"1\nnew\n3\n")
                self.assertEqual((dst / "n.c").read_bytes(), b"new file\n")
            self.assertEqual(git(dst, "show", "stash@{0}:a.c"), "1\nold\n3\n")                       # nothing lost


if __name__ == "__main__":
    unittest.main()
