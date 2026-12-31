"""The Windows setup scripts' rules that a unit test can reach (no GPU is used and nothing is downloaded).

S8 (0.94): setup-ds41-models.bat sets DS41_NO_DRAFTER itself on a card under 12 GB, so Enable Voice.bat and
Enable Pictures.bat (which call it without first-start.bat) no longer download and build the 7.9 GB drafter that
Start DeepSeek.bat never uses there, and the space check before the downloads does not count it.
S9 (0.94): an engine older than the scripts (the usual case after an update) is replaced with a message that says so,
not "it cannot read the Engram tables" (false for every engine since 2026-10-27, 0.93's included).
S10 (0.94): a ZIP copy's UPDATE.bat says to keep ds41-paths.bat (it holds the model folder), and its block still runs.

    python tools/v41/serve/test_setup_scripts.py
"""
from __future__ import annotations

import http.client
import io
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # hf_verify.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cpu_level  # noqa: E402
import get_engine  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
SETUP = ROOT / "setup-ds41-models.bat"
FIRST_START = ROOT / "tools" / "v41" / "serve" / "first-start.bat"
LAUNCHER = ROOT / "Start DeepSeek.bat"


def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def index(text: list[str], pattern: str) -> int:
    hits = [i for i, line in enumerate(text) if re.search(pattern, line)]
    if len(hits) != 1:
        raise AssertionError(f"{pattern!r}: {len(hits)} lines match, not 1")
    return hits[0]


class SmallCardDrafter(unittest.TestCase):
    NO_DRAFTER = r'^if defined VRAM_MIB if %VRAMN% LSS (\d+) set "DS41_NO_DRAFTER=1"$'

    def test_the_same_threshold_as_the_launcher(self):
        small = re.search(r'LSS (\d+) set "NODRAFTER=1"', LAUNCHER.read_text(encoding="utf-8"))
        for path in (SETUP, FIRST_START):
            with self.subTest(path.name):
                text = lines(path)
                self.assertEqual(re.match(self.NO_DRAFTER, text[index(text, self.NO_DRAFTER)]).group(1),
                                 small.group(1))

    def test_set_before_the_space_check_and_the_drafter_step(self):
        text = lines(SETUP)
        self.assertLess(index(text, r'^call \.\\ds41-paths\.bat$'), index(text, r"nvidia-smi .*-i %DS41_GPU%"))
        self.assertLess(index(text, self.NO_DRAFTER), index(text, r'^if not defined PICTURES if not defined VOICE if /i not "%~1"=="tokenizer" "%PY%" tools\\v41\\setup_space\.py "%M%"'))
        # Enable Pictures.bat: past the drafter
        self.assertLess(index(text, r"^if defined PICTURES goto main$"), index(text, r"^if defined DS41_NO_DRAFTER goto main$"))
        self.assertLess(index(text, self.NO_DRAFTER), index(text, r"^if defined DS41_NO_DRAFTER goto main$"))
        self.assertLess(index(text, r"^if defined VOICE goto voice$"), index(text, r"^if defined DS41_NO_DRAFTER goto main$"))
        # never cleared here: a DS41_NO_DRAFTER=1 from first-start.bat or the user's environment stands
        self.assertFalse([line for line in text if re.match(r'\s*set "DS41_NO_DRAFTER="', line)])

    def test_the_enable_scripts_go_through_it(self):
        for name, what in (("Enable Voice.bat", "voice"), ("Enable Pictures.bat", "pictures")):
            with self.subTest(name):
                text = (ROOT / name).read_text(encoding="utf-8")
                self.assertIn(f'call .\\setup-ds41-models.bat {what} %1', text)

    @unittest.skipUnless(os.name == "nt", "runs cmd.exe")
    def test_the_check_in_cmd(self):
        """The block itself, run by cmd.exe with a stand-in nvidia-smi that prints the card's memory."""
        text = lines(SETUP)
        block = text[index(text, r'^set "VRAM_MIB="$'):index(text, self.NO_DRAFTER) + 1]
        with tempfile.TemporaryDirectory() as d:
            Path(d, "nvidia-smi.bat").write_text("@echo off\r\necho %FAKE_VRAM%\r\n", encoding="ascii")
            harness = Path(d, "check.bat")
            harness.write_text("\r\n".join(["@echo off", "setlocal", 'set "DS41_GPU=0"', *block,
                                            "echo NO_DRAFTER=[%DS41_NO_DRAFTER%]", ""]), encoding="ascii")
            for vram, preset, want in (("12288", None, ""), ("12282", None, ""), ("8192", None, "1"), ("16376", None, ""),
                                       ("24576", None, ""), ("[N/A]", None, ""), ("No devices were found", None, ""),
                                       ("24576", "1", "1")):
                env = {k: v for k, v in os.environ.items() if k.upper() not in ("DS41_NO_DRAFTER", "FAKE_VRAM")}
                env.update(FAKE_VRAM=vram, PATH=d + os.pathsep + env.get("PATH", ""))
                if preset is not None:
                    env["DS41_NO_DRAFTER"] = preset
                with self.subTest(vram=vram, preset=preset):
                    r = subprocess.run(["cmd", "/d", "/c", str(harness)], cwd=d, env=env, capture_output=True,
                                       text=True, timeout=60)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertIn(f"NO_DRAFTER=[{want}]", r.stdout, r.stdout + r.stderr)


class PickedModelName(unittest.TestCase):
    """A model of the user's own (models\\custom) with letters outside A-Z in its name, picked on the Setup tab: the next
    start said "missing: the main model" and offered to download another one."""

    @unittest.skipUnless(os.name == "nt", "runs cmd.exe")
    def test_it_is_found(self):
        for path, var in ((FIRST_START, "OLD"), (SETUP, "SKIPMAIN")):
            text = lines(path)
            a = index(text, r'^set "PICK="$')
            b = max(i for i, line in enumerate(text) if line.startswith("if defined PICK ") and f'set "{var}=1"' in line)
            for name, there in (("Modell-Gr\u00f6\u00dfe.gguf", True), ("\u6a21\u578b.gguf", True), ("plain.gguf", True),
                                ("\u6a21\u578b.gguf", False), ("plain.gguf", False)):
                with self.subTest(path.name, name=name, there=there), tempfile.TemporaryDirectory() as d:
                    root = Path(d, "Delta (1) & \u00e9")
                    (root / "tools/v41").mkdir(parents=True)
                    (root / "models/custom").mkdir(parents=True)
                    (root / "data/ds41").mkdir(parents=True)
                    for f in ("tools/v41/setup_space.py", "tools/v41/ckpt.py", "data/ds41/checkpoints.json"):
                        (root / f).write_bytes((ROOT / f).read_bytes())
                    (root / "model-choice.txt").write_text(f"custom/{name}\n", encoding="utf-8")
                    if there:
                        (root / "models/custom" / name).write_bytes(b"GGUF")
                    block = "\r\n".join(text[a:b + 1]).replace('".venv\\Scripts\\python.exe"', '"%PY%"')
                    (root / "check.bat").write_text("\r\n".join([
                        "@echo off", "setlocal", 'cd /d "%~dp0"', 'set "ROOT=%CD%"', 'set "M=%CD%\\models"', f'set "{var}="',
                        block, f"echo FOUND=[%{var}%]", ""]), encoding="ascii")
                    r = subprocess.run(["cmd", "/d", "/c", ".\\check.bat"], cwd=root, env={**os.environ, "PY": sys.executable},
                                       capture_output=True, text=True, errors="replace", timeout=60)
                    self.assertIn(f"FOUND=[{'1' if there else ''}]", r.stdout, r.stdout + r.stderr)


class FolderNames(unittest.TestCase):
    """A second download of the ZIP lands in "...-main (1)": a path expanded inside for /f's in ( ... ) ended it at the ")"
    and stopped the script ("\\... was unexpected at this time").  The inner cmd expands it instead (%%M%%)."""
    PATHS = r"(?<!%)%(M|PY|D|ROOT|HF|SP|DS41_MODELS|~dp0)%?(?!%)"

    def loops(self):
        for path in (FIRST_START, SETUP, LAUNCHER, ROOT / "build-ds41.bat"):
            for line in lines(path):
                m = re.search(r'for /f "usebackq[^"]*" %%(\w) in \((`.*`)\)', line)
                if m and not line.startswith("rem"):
                    yield path, line, m

    def test_no_path_is_expanded_in_the_command(self):
        seen = [m.group(2) for _, _, m in self.loops()]
        self.assertGreater(len(seen), 10)
        # (a path inside one pair of quotes is safe; with cmd /c's extra pair around it all, the inner quotes end it)
        self.assertEqual([c for c in seen if c.startswith('`""') and re.search(self.PATHS, c)], [])

    @unittest.skipUnless(os.name == "nt", "runs cmd.exe")
    def test_the_loops_run_in_such_a_folder(self):
        import venv
        with tempfile.TemporaryDirectory() as d:
            root = Path(d, "Jos\u00e9 & Delta-main (1)")
            venv.EnvBuilder(with_pip=False).create(root / ".venv")
            for script in ("tools/v41/setup_space.py", "tools/v41/ckpt.py", "tools/v41/serve/cpu_level.py",
                           "tools/v41/serve/ds41_local.py"):
                (root / script).parent.mkdir(parents=True, exist_ok=True)
                (root / script).write_text("import sys; print('got', len(sys.argv), sys.argv[-1])", encoding="ascii")
            for path, line, m in self.loops():
                if ".venv" not in line and "%%PY%%" not in line:
                    continue
                command = re.sub(r" do .*", "", line[line.index("for /f"):]).replace("tokens=1,* delims==", "delims=")
                Path(d, "loop.bat").write_text("\r\n".join([
                    "@echo off", "setlocal", 'cd /d "%HERE%"', 'set "ROOT=%HERE%\\"', 'set "M=%HERE%\\models"', 'set "D=%HERE%"',
                    'set "PY=%HERE%\\.venv\\Scripts\\python.exe"',
                    re.sub(r'"usebackq[^"]*"', '"usebackq delims="', command) + " do echo [%%" + m.group(1) + "]", ""]), encoding="ascii")
                with self.subTest(file=path.name, line=line[:90]):
                    r = subprocess.run(["cmd", "/d", "/c", str(Path(d, "loop.bat"))], env={**os.environ, "HERE": str(root),
                                       "PYTHONIOENCODING": "utf-8"}, capture_output=True, timeout=60)
                    out = (r.stdout + r.stderr).decode("utf-8", "replace")
                    self.assertRegex(out, r"^\[got \d")
                    if "%%M%%" in line or "%%D%%" in line:
                        self.assertIn("(1)", out)


class OldEngine(unittest.TestCase):
    """cpu_level.py --check (first-start.bat step 3): what an engine older than the scripts is told."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        for p in (mock.patch.object(cpu_level, "ROOT", self.root),
                  mock.patch.dict(os.environ, {"DS41_CPU_LEVEL": "avx2", "DS41_MODELS": self.root})):
            p.start()
            self.addCleanup(p.stop)

    def engine(self, data: bytes, folder="build-ds41-portable"):
        os.makedirs(os.path.join(self.root, folder), exist_ok=True)
        with open(os.path.join(self.root, folder, "ds41_generate.exe"), "wb") as f:
            f.write(b"MZ engine " + data)

    def test_an_update_says_the_engine_is_older_than_the_scripts(self):
        self.engine(b"enc-bound? no: 0.93's Engram reader")
        folder, why = cpu_level.pick_build()
        self.assertIsNone(folder)
        self.assertIn("build-ds41-portable is older than this version of the scripts (an update)", why)
        self.assertIn("the new engine replaces it", why)
        self.assertNotIn("Engram", why)

    def test_the_current_engine_is_picked(self):
        self.engine(cpu_level.ENGINE_MARK + b" " + cpu_level.UTF8_MARK)
        self.assertEqual(cpu_level.pick_build(), ("build-ds41-portable", None))

    def test_an_engine_without_the_prompt_margin_is_out_of_date(self):
        # an engine from before --prompt-margin (it has the earlier 0.95 builds' mark) would refuse the option the launcher
        # passes for files with bigger experts: it is replaced like any older engine
        self.assertEqual(cpu_level.ENGINE_MARK, b"(STRATA_EXPERTS_SKIP_W, ")
        self.engine(b"dense graph launches/pass " + cpu_level.UTF8_MARK)
        folder, why = cpu_level.pick_build()
        self.assertIsNone(folder)
        self.assertIn("build-ds41-portable is older than this version of the scripts (an update)", why)

    def test_the_mark_is_in_the_engine_this_tree_builds(self):
        src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine", "ds41_generate.cpp"), encoding="utf-8").read()
        self.assertIn(cpu_level.ENGINE_MARK.decode(), src)   # a string the engine prints, so the compiled exe holds it
        self.assertIn('"--prompt-margin"', src)

    def test_a_095_engine_is_replaced_by_the_0951_one(self):
        # 0.95's engine has the --prompt-margin line but not the seeded-at-start line: an update replaces it
        self.engine(b"VRAM: the prompt path keeps " + cpu_level.UTF8_MARK)
        folder, why = cpu_level.pick_build()
        self.assertIsNone(folder)
        self.assertIn("older than this version of the scripts (an update)", why)

    def test_a_0951_engine_is_replaced_by_the_096_one(self):
        # 0.95.1's engine has the seeded-at-start line but not the light-expert skip line: an update replaces it
        self.engine(b"experts in VRAM at start VRAM: the prompt path keeps " + cpu_level.UTF8_MARK)
        folder, why = cpu_level.pick_build()
        self.assertIsNone(folder)
        self.assertIn("older than this version of the scripts (an update)", why)

    def test_a_path_with_other_letters_keeps_its_reason(self):
        self.engine(b"old")
        with mock.patch.dict(os.environ, {"DS41_MODELS": "C:/Users/Jos\u00e9/models"}):
            folder, why = cpu_level.pick_build()
        self.assertIsNone(folder)
        self.assertIn("letters outside A-Z", why)

    def test_no_engine_yet(self):
        self.assertEqual(cpu_level.pick_build(), (None, "No engine in this folder yet (normal on the first start):"))


class EngineSwap(unittest.TestCase):
    """get_engine.py: the old engine stays until the new one is downloaded, checked and in its place."""
    F = "build-ds41-portable"

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, self.root, True)
        self.data = b""
        self.sums = None
        for p in (mock.patch.object(cpu_level, "ROOT", self.root), mock.patch.object(get_engine, "ROOT", self.root),
                  mock.patch.object(get_engine.time, "sleep"), mock.patch.object(sys, "argv", ["get_engine.py"]),
                  mock.patch.object(get_engine, "published_sha256", lambda *_: self.sums),
                  mock.patch.object(get_engine, "download", self.download), mock.patch("builtins.print"),
                  mock.patch.dict(os.environ, {"DS41_CPU_LEVEL": "avx2", "DS41_MODELS": self.root,
                                               "DS41_RELEASE_URL": "http://127.0.0.1:9/"})):
            p.start()
            self.addCleanup(p.stop)
        self.put(self.F, b"old")
        self.good = b"MZ " + cpu_level.ENGINE_MARK + cpu_level.UTF8_MARK

    def put(self, folder, data):
        os.makedirs(os.path.join(self.root, folder), exist_ok=True)
        Path(self.root, folder, "ds41_generate.exe").write_bytes(data)

    def download(self, url, dst):
        with zipfile.ZipFile(dst, "w") as z:
            z.writestr(self.F + "/ds41_generate.exe", self.data)
            z.writestr(self.F + "/new.dll", b"x")
        return "0" * 64

    def exe(self):
        return Path(self.root, self.F, "ds41_generate.exe").read_bytes()

    def assert_clean(self):   # no .part, .swap-new or .swap-old left
        self.assertEqual(os.listdir(self.root), [self.F])

    def test_the_new_engine_replaces_the_old_one(self):
        self.data = self.good
        Path(self.root, self.F, "old.dll").write_bytes(b"x")
        self.assertEqual(get_engine.main(), 0)
        self.assertEqual(self.exe(), self.good)
        self.assertEqual(sorted(os.listdir(os.path.join(self.root, self.F))), ["ds41_generate.exe", "new.dll"])
        self.assert_clean()

    def test_read_only_files_of_the_old_engine_go_too(self):
        self.data = self.good
        dll = Path(self.root, self.F, "old.dll")
        dll.write_bytes(b"x")
        os.chmod(dll, 0o444)
        for _ in range(2):                                  # (a leftover would stop the second one)
            self.assertEqual(get_engine.main(), 0)
            self.assert_clean()

    def test_a_first_install(self):
        __import__("shutil").rmtree(os.path.join(self.root, self.F))
        self.data = self.good
        self.assertEqual(get_engine.main(), 0)
        self.assertEqual(self.exe(), self.good)
        self.assert_clean()

    def test_an_engine_without_the_mark_or_with_a_wrong_hash_changes_nothing(self):
        self.data = b"MZ an older release"
        self.assertEqual(get_engine.main(), 1)
        self.assertEqual(self.exe(), b"old")
        self.assert_clean()
        self.data, self.sums = self.good, "1" * 64
        self.assertEqual(get_engine.main(), 1)
        self.assertEqual(self.exe(), b"old")
        self.assert_clean()

    def test_a_swap_that_fails_puts_the_old_engine_back(self):
        self.data, real = self.good, os.rename

        def rename(a, b):
            if ".swap-new" in a:
                raise PermissionError(13, "in use")
            real(a, b)
        with mock.patch.object(get_engine.os, "rename", rename):
            self.assertEqual(get_engine.main(), 1)
        self.assertEqual(self.exe(), b"old")
        self.assert_clean()

    def test_a_full_drive_changes_nothing(self):
        self.data = self.good
        with mock.patch.object(zipfile.ZipFile, "extractall", side_effect=OSError(28, "No space left on device")):
            self.assertEqual(get_engine.main(), 1)
        self.assertEqual(self.exe(), b"old")
        self.assert_clean()

    @unittest.skipUnless(os.name == "nt", "Windows keeps a folder with an open file from being renamed")
    def test_an_engine_in_use_stays(self):
        self.data = self.good
        with open(os.path.join(self.root, self.F, "ds41_generate.exe"), "rb"):
            self.assertEqual(get_engine.main(), 1)
        self.assertEqual(self.exe(), b"old")
        self.assert_clean()

    @unittest.skipUnless(os.name == "nt", "a running Windows program")
    def test_a_running_engine_is_replaced_and_its_leftover_goes_next_time(self):
        self.data = self.good
        exe, old = Path(self.root, self.F, "ds41_generate.exe"), self.F + ".swap-old"
        exe.write_bytes(Path(os.environ["SystemRoot"], "System32", "PING.EXE").read_bytes())
        p = subprocess.Popen([str(exe), "-n", "60", "127.0.0.1"], stdout=subprocess.DEVNULL)
        try:
            self.assertEqual(get_engine.main(), 0)
            self.assertEqual(self.exe(), self.good)
            self.assertEqual(sorted(os.listdir(self.root)), [self.F, old])
        finally:
            p.kill()
            p.wait()
        self.assertEqual(get_engine.main(), 0)
        self.assert_clean()

    def test_a_stop_in_the_middle_of_a_swap_is_put_right(self):
        os.rename(os.path.join(self.root, self.F), os.path.join(self.root, self.F + ".swap-old"))
        self.put(self.F + ".swap-new", b"half")
        with mock.patch.object(get_engine, "download", side_effect=OSError("offline")):
            self.assertEqual(get_engine.main(), 1)
        self.assertEqual(self.exe(), b"old")
        self.assert_clean()


class Checksums(EngineSwap):
    """get_engine.py: only a release without a SHA256SUMS.txt (404) goes unchecked; one that cannot be read stops the
    update.  (EngineSwap's own tests run here too, with the real published_sha256 answering 404.)"""

    def setUp(self):
        real = get_engine.published_sha256
        super().setUp()
        self.asked = 0
        for p in (mock.patch.object(get_engine, "published_sha256", lambda *a: self.sums or real(*a)),
                  mock.patch.object(get_engine.urllib.request, "urlopen", self.urlopen)):
            p.start()
            self.addCleanup(p.stop)
        self.answer = 404

    def urlopen(self, req, timeout=None):
        self.asked += 1
        a = self.answer.pop(0) if isinstance(self.answer, list) else self.answer
        if isinstance(a, int):
            raise urllib.error.HTTPError(req.full_url, a, "x", {}, io.BytesIO())
        if isinstance(a, Exception):
            raise a
        r = io.BytesIO(a)
        r.headers = {"Content-Length": str(len(a))}
        return r

    def test_a_checksum_file_that_cannot_be_read_stops_the_update(self):
        self.data = self.good
        for answer in (503, 403, urllib.error.URLError("timed out"), TimeoutError("timed out"), ConnectionResetError(),
                       http.client.BadStatusLine("x"), b"<html>please sign in</html>",
                       b"%s *another.zip\n" % (b"1" * 64), b""):
            with self.subTest(answer=answer), \
                    mock.patch.object(get_engine, "download", side_effect=AssertionError("downloaded")):
                self.answer, self.asked = answer, 0
                self.assertEqual(get_engine.main(), 1)
                self.assertGreater(self.asked, 1)                      # tried again before it gave up
                self.assertEqual(self.exe(), b"old")
                self.assert_clean()

    def test_a_second_try_can_do_it(self):
        self.data = self.good
        self.answer = [503, b"%s *%s.zip\n" % (b"0" * 64, self.F.encode())]
        self.assertEqual(get_engine.main(), 0)
        self.assertEqual(self.exe(), self.good)

    def test_the_ways_a_checksum_file_is_written(self):
        sha = "ab" * 32
        for line in (f"{sha} *a.zip\n", f"{sha}  a.zip\r\n", f"{sha} *./a.zip\n", f"{sha}  ./a.zip\n", f"{'1' * 64} *b.zip\n{sha} *a.zip"):
            for enc in ("utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be"):
                with self.subTest(line=line[64:], enc=enc):
                    self.answer = line.encode(enc)
                    self.assertEqual(get_engine.published_sha256("http://127.0.0.1:9/", "a.zip"), sha)
        for line in (f"{sha} *x/a.zip\n", f"{sha} *../a.zip\n", f"{sha} *a.zip.old\n", f"{sha[1:]} *a.zip\n", "\ufeff"):
            for enc in ("utf-8", "utf-16"):
                with self.subTest(line=line[60:], enc=enc):
                    self.answer = line.encode(enc)
                    with self.assertRaises(get_engine.ChecksumsUnread):
                        get_engine.published_sha256("http://127.0.0.1:9/", "a.zip")

    def test_none_published(self):
        self.assertIsNone(get_engine.published_sha256("http://127.0.0.1:9/", "a.zip"))
        self.assertEqual(self.asked, 1)
        self.answer = urllib.error.URLError(FileNotFoundError(2, "no such file"))      # a release folder on this PC
        self.assertIsNone(get_engine.published_sha256("file:///x/", "a.zip"))


class PublishedHashes(unittest.TestCase):
    """hf_verify.py: hashes that cannot be read are not files that differ (nobody should delete 110 GB over it)."""

    def test_a_file_this_version_knows_needs_no_answer_from_the_repo(self):
        import hf_verify
        sha = __import__("hashlib").sha256(b"x").hexdigest()
        for size, want, code in ((1, sha, 0), (2, sha, 1), (1, "0" * 64, 1)):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(hf_verify, "HfApi", side_effect=AssertionError("asked")), \
                    mock.patch.object(sys, "argv", ["hf_verify.py", "--repo", "o/r", "--dir", d, f"--expect=a.gguf={size}:{want}", "a.gguf"]), \
                    mock.patch("builtins.print"), self.assertRaises(SystemExit) as e:
                Path(d, "a.gguf").write_bytes(b"x")
                hf_verify.main()
            self.assertEqual(e.exception.code, code, (size, want[:4]))

    def run_it(self, answers):
        import hf_verify
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, True)
        Path(d, "a.gguf").write_bytes(b"x")
        sha = hf_verify.sha256(os.path.join(d, "a.gguf"))
        info = types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename="a.gguf",
                                                                    lfs=types.SimpleNamespace(sha256=sha))])
        api = mock.Mock()
        api.return_value.model_info.side_effect = [info if a is None else a for a in answers]
        with mock.patch.object(hf_verify, "HfApi", api), mock.patch.object(hf_verify.time, "sleep"), \
                mock.patch.object(sys, "argv", ["hf_verify.py", "--repo", "o/r", "--dir", d, "a.gguf"]), \
                mock.patch("builtins.print"), self.assertRaises(SystemExit) as e:
            hf_verify.main()
        return e.exception.code, os.path.exists(os.path.join(d, "a.gguf.ok")), os.path.exists(os.path.join(d, "a.gguf"))

    def test_a_second_try(self):
        self.assertEqual(self.run_it([OSError("offline"), None]), (0, True, True))

    def test_never_read(self):
        self.assertEqual(self.run_it([OSError("offline")] * 9), (3, False, True))

    def test_choose_model_says_so(self):
        import pick_model
        with self.assertRaises(SystemExit) as e:
            pick_model.stop_unverified(3)
        self.assertIn("could not be read", e.exception.code)
        with self.assertRaises(SystemExit) as e:
            pick_model.stop_unverified(1)
        self.assertIn("differs", e.exception.code)
        pick_model.stop_unverified(0)


class ZipUpdate(unittest.TestCase):
    """README.md's Updating paragraph, and UPDATE.bat in a copy without .git (a ZIP): cmd.exe gets through its one
    ( ... ) block (an unescaped parenthesis in an echo there ends the block) and says to keep ds41-paths.bat."""

    def test_the_readme(self):
        text = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
        self.assertIn("With a ZIP, keep your `ds41-paths.bat` (it holds your model folder): copy it aside before "
                      "unpacking and back after, or re-enter your model folder when the first start asks", text)

    def test_an_edited_config(self):
        """The ZIP holds ds41-windows.json, so it replaces the user's: the changes are entered again in the new file (the
        old file copied back would drop what the new version adds to it)."""
        for name in ("README.md", "docs/delta/SETUP.md"):
            text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
            self.assertIn("If you edited `tools/v41/serve/ds41-windows.json` (`host`, `api_key`, `api_monitor`, ...), the "
                          "ZIP replaces it: copy it aside too, and after unpacking enter your own changes in the new "
                          "file. Do not copy the old file back over the new one", text, name)

    @unittest.skipUnless(os.name == "nt", "runs cmd.exe")
    def test_a_zip_copy_runs_through(self):
        with tempfile.TemporaryDirectory() as d:
            bat = Path(d, "UPDATE.bat")
            bat.write_bytes((ROOT / "UPDATE.bat").read_bytes())
            r = subprocess.run(["cmd", "/d", "/c", str(bat)], cwd=d, stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("This copy was not made with git", r.stdout)
        self.assertIn("Keep your ds41-paths.bat (it holds your model folder)", r.stdout)
        self.assertIn("when the first start asks where the model files go.", r.stdout)
        self.assertIn("If you edited tools\\v41\\serve\\ds41-windows.json (host, api_key, ...): the ZIP replaces it.", r.stdout)
        self.assertIn("the new version needs would be lost.", r.stdout)


class PicturesChoice(unittest.TestCase):
    """vision-choice.txt as Disable Pictures.bat and "setup-ds41-models.bat pictures [x]" write it.  `>file echo off`
    is cmd's ECHO OFF command and leaves an empty file, which ds41_local reads as the default "on" (11-08 review);
    `echo(off` writes the word."""

    @unittest.skipUnless(os.name == "nt", "runs cmd.exe")
    def test_disable_pictures_writes_off(self):
        with tempfile.TemporaryDirectory() as d:
            bat = Path(d, "Disable Pictures.bat")
            bat.write_bytes((ROOT / "Disable Pictures.bat").read_bytes())
            r = subprocess.run(["cmd", "/d", "/c", str(bat)], cwd=d, stdin=subprocess.DEVNULL, capture_output=True,
                               text=True, timeout=60)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(Path(d, "vision-choice.txt").read_text(encoding="ascii").strip(), "off")

    @unittest.skipUnless(os.name == "nt", "runs cmd.exe")
    def test_the_setup_writes_the_choice(self):
        """the line itself (which choice it is: test_first_start.py, the whole script)"""
        text = lines(SETUP)
        i = index(text, r'^if defined VNEW \(>')
        with tempfile.TemporaryDirectory() as d:
            harness = Path(d, "pictures.bat")
            harness.write_text("\r\n".join(["@echo off", 'set "VNEW=%~1"', text[i], "echo done", ""]), encoding="ascii")
            for arg, want in (("on", "on"), ("main", "main"), ("cpu", "cpu"), ("gpu:1", "gpu:1")):
                with self.subTest(arg=arg):
                    Path(d, "vision-choice.txt").unlink(missing_ok=True)
                    r = subprocess.run(["cmd", "/d", "/c", str(harness), arg], cwd=d,
                                       stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertEqual(r.stdout.strip(), "done", r.stdout)   # echo stays off
                    self.assertEqual(Path(d, "vision-choice.txt").read_text(encoding="ascii").strip(), want)


STUB = r"""
import os, sys
R = os.environ["T_ROOT"]
def rd(n, d=""):
    try:
        return open(os.path.join(R, n)).read().strip()
    except OSError:
        return d
def pop(n):
    lines = rd(n).splitlines()
    open(os.path.join(R, n), "w").write("\n".join(lines[1:]))
    return lines[0] if lines else ""
def log(x):
    with open(os.path.join(R, "flow.log"), "a") as f:
        f.write(x + "\n")
w = os.environ.get("T_WHAT") or sys.argv[1]
if w == "ckpt":
    ck = rd("ck.txt")
    print(f"CK_ID={ck}"); print(f"CK_KEEP=keep_{ck}.txt"); print("CK_DRAFT_IMX="); print("CK_Q2=")
elif w == "first-start":
    c = pop("fs.txt") or "0"; log(f"first-start {c}"); sys.exit(int(c))
elif w == "serve":
    code, _, newck = (pop("serve.txt") or "1").partition(",")
    with open(os.path.join(R, "env.log"), "a") as f:
        f.write(" ".join(os.environ.get(k, "-") for k in os.environ.get("T_SHOW", "").split(",") if k) + "\n")
    log(f"serve {'open' if '--open' in sys.argv else 'noopen'} {os.environ.get('STRATA_DSPARK_KEEP', '').split(':')[0]} {code}")
    if newck:
        open(os.path.join(R, "ck.txt"), "w").write(newck)
    sys.exit(int(code))
elif w == "rollback":
    c = pop("rb.txt") or "1"; log(f"rollback {c}")
    if c == "0":
        open(os.path.join(R, "ck.txt"), "w").write(rd("rb_ck.txt"))
    sys.exit(int(c))
"""


class CheckpointRestart(unittest.TestCase):
    """12-21 (review): the Setup card can now switch the checkpoint (1017 <-> 1214).  A restart (exit 75, or a rollback)
    that changes it starts Start DeepSeek.bat again from the top - first-start and the checkpoint's drafter / KEEP /
    hot set - without a second chat page; the same checkpoint goes straight back to the server as before.  Run in cmd
    with stand-ins for every Python step (the venv's python.exe copied beside them; no engine, nothing downloaded)."""

    def run_flow(self, ck, fs, serve, rb="", rb_ck="", vram="", paths="", env=None, folder="d", start="Start DeepSeek.bat"):
        cfg = Path(sys.prefix, "pyvenv.cfg")
        if os.name != "nt" or not cfg.exists():
            self.skipTest("needs cmd.exe and a venv python")
        with tempfile.TemporaryDirectory() as t:
            D = Path(t, folder)
            d = str(D)
            (D / ".venv" / "Scripts").mkdir(parents=True)
            (D / ".venv" / "Scripts" / "python.exe").write_bytes(Path(sys.executable).read_bytes())
            (D / ".venv" / "pyvenv.cfg").write_bytes(cfg.read_bytes())
            (D / "Start DeepSeek.bat").write_bytes(LAUNCHER.read_bytes())
            (D / "START-HERE.bat").write_bytes((ROOT / "START-HERE.bat").read_bytes())
            (D / "ds41-paths.bat").write_bytes(b'@echo off\r\nset "DS41_MODELS=%~dp0models"\r\nset DS41_GPU=0\r\nset DS41_PORT=8080\r\n' + paths.encode())
            if vram:
                (D / "nvidia-smi.bat").write_bytes(f"@echo {vram}\r\n".encode())
            (D / "stub.py").write_text(STUB)
            for rel, what in (("tools/v41/ckpt.py", "ckpt"), ("tools/v41/serve/ds41_local.py", "other"),
                              ("tools/v41/serve/windows_tips.py", "other"), ("tools/v41/serve/serve_ds41.py", "serve"),
                              ("tools/v41/serve/setup_panel.py", "rollback")):
                (D / rel).parent.mkdir(parents=True, exist_ok=True)
                (D / rel).write_text(f"import os, runpy\nos.environ['T_WHAT'] = '{what}'\n"
                                     f"runpy.run_path(os.path.join(os.environ['T_ROOT'], 'stub.py'), run_name='__main__')\n")
            (D / "tools/v41/serve/first-start.bat").write_bytes(
                b'@echo off\r\nset "T_WHAT=first-start"\r\n".venv\\Scripts\\python.exe" "%T_ROOT%\\stub.py"\r\n'
                b'set "RC=%errorlevel%"\r\nset "T_WHAT="\r\nexit /b %RC%\r\n')
            for n, v in (("ck.txt", ck), ("fs.txt", fs), ("serve.txt", serve), ("rb.txt", rb), ("rb_ck.txt", rb_ck)):
                (D / n).write_text(v)
            env = {**{k: v for k, v in os.environ.items()
                      if not k.startswith(("STRATA_", "DS41_", "CK_")) and k not in ("USER_PIN", "LAUNCHER_PIN")}, **(env or {})}
            env["PATH"] = d + os.pathsep + os.environ.get("PATH", "")   # the stand-in nvidia-smi before the real one
            r = subprocess.run(["cmd", "/d", "/c", ".\\" + start], cwd=d, stdin=subprocess.DEVNULL,
                               capture_output=True, text=True, timeout=120, env={**env, "T_ROOT": d})
            self.env_log = (D / "env.log").read_text().splitlines() if (D / "env.log").exists() else []
            flow = (D / "flow.log").read_text().splitlines() if (D / "flow.log").exists() else []
            return flow, r.stdout + r.stderr

    def pins(self, vram, paths="", **env):
        """STRATA_ARENA_PIN_GIB and USER_PIN as the server sees them: at the first start, after a restart on the same
        checkpoint and after one that switches it (the launcher starts over from the top)"""
        _, out = self.run_flow("1017", "0\n0", "75\n75,1214\n1", vram=vram, paths=paths,
                               env={**env, "T_SHOW": "STRATA_ARENA_PIN_GIB,USER_PIN"})
        self.assertEqual(len(self.env_log), 3, out)
        self.assertEqual(len(set(self.env_log)), 1, self.env_log)
        self.out = out
        return self.env_log[0]

    def test_the_pin_size_follows_the_card(self):
        self.assertEqual(self.pins("24576"), "auto -")
        self.assertEqual(self.pins("16376"), "48 -")
        self.assertEqual(self.pins("12288"), "1 -")

    def test_the_users_pin_size_wins(self):
        for vram in ("24576", "16376", "12288"):
            self.assertEqual(self.pins(vram, STRATA_ARENA_PIN_GIB="30"), "30 30", vram)
        self.assertEqual(self.pins("16376", STRATA_ARENA_PIN_GIB="48"), "48 48")
        self.assertEqual(self.pins("16376", paths="set STRATA_ARENA_PIN_GIB=20\r\n"), "20 20")
        # a second start in the same window: the first one's choice is not the user's
        self.assertEqual(self.pins("16376", STRATA_ARENA_PIN_GIB="48", LAUNCHER_PIN="48"), "48 -")

    def test_the_start_says_whose_pin_size_is_used(self):
        for vram, own in (("24576", "auto"), ("16376", "48"), ("12288", "1")):
            self.pins(vram, STRATA_ARENA_PIN_GIB="30")
            # at the first start and after the checkpoint switch, not after the plain restart
            self.assertEqual(self.out.count(f"Your STRATA_ARENA_PIN_GIB=30 is used (the launcher's own for this card: {own})."), 2, self.out)
            self.assertNotIn("the pinned RAM", self.out)
            self.assertNotIn("without the DSpark drafter", self.out)
        self.pins("12288")
        self.assertIn("without pinned RAM (it needs room the card lacks).", self.out)
        self.pins("10240")
        self.assertIn("without the DSpark drafter (it needs room the card lacks).", self.out)
        self.assertNotIn("Your STRATA_ARENA_PIN_GIB", self.out)

    def test_three_switches_can_be_set_before_starting(self):
        names = ("STRATA_SERVE_LOOKUP", "STRATA_TIER_BATCH_PCIE", "STRATA_SERVE_DSPARK_EVICT")
        for own, want in (({}, "14 0.5 4096"), (dict(zip(names, ("0", "0.35", "0"))), "0 0.35 0"),
                          ({"STRATA_TIER_BATCH_PCIE": "0.65"}, "14 0.65 4096")):
            _, out = self.run_flow("1017", "0\n0", "75\n75,1214\n1", env={**own, "T_SHOW": ",".join(names)})
            self.assertEqual(self.env_log, [want] * 3, out)

    def test_a_12_gb_card_frees_the_drafter_for_every_prompt_batch(self):
        for vram, want in (("12288", "1"), ("16376", "4096"), ("24576", "4096")):
            _, out = self.run_flow("1017", "0\n0", "75\n75,1214\n1", vram=vram, env={"T_SHOW": "STRATA_SERVE_DSPARK_EVICT"})
            self.assertEqual(self.env_log, [want] * 3, out)

    def test_same_checkpoint_goes_straight_back(self):
        flow, out = self.run_flow("1017", "0", "75\n1")
        self.assertEqual(flow, ["first-start 0", "serve open keep_1017.txt 75", "serve noopen keep_1017.txt 1", "rollback 1"], out)

    def test_a_folder_name_with_special_characters(self):
        for start in ("Start DeepSeek.bat", "START-HERE.bat"):
            flow, out = self.run_flow("1017", "0\n0", "75,1214\n1", folder="Delta! 100% ^it's %TEMP% & co (2)", start=start)
            self.assertEqual(flow, ["first-start 0", "serve open keep_1017.txt 75", "first-start 0",
                                    "serve noopen keep_1214.txt 1", "rollback 1"], out)
            self.assertNotIn("not recognized", out)
            self.assertNotIn("cannot find", out)

    def test_a_switch_sets_up_the_new_checkpoint(self):
        flow, out = self.run_flow("1017", "0\n0", "75,1214\n1")
        self.assertEqual(flow, ["first-start 0", "serve open keep_1017.txt 75", "first-start 0",
                                "serve noopen keep_1214.txt 1", "rollback 1"], out)
        self.assertIn("checkpoint 1214 now (was 1017)", out)

    def test_a_declined_setup_goes_back(self):
        flow, out = self.run_flow("1017", "0\n1\n0", "75,1214\n1", "0\n1", "1017")
        self.assertEqual(flow, ["first-start 0", "serve open keep_1017.txt 75", "first-start 1", "rollback 0",
                                "first-start 0", "serve noopen keep_1017.txt 1", "rollback 1"], out)


if __name__ == "__main__":
    unittest.main()
