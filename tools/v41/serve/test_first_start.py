"""first-start.bat, answered as a user answers it: a model that is there / partly there / not there, and Y / N / nonsense /
no console to answer.  The real scripts run in a folder of their own whose name has spaces, brackets and a letter outside
A-Z; nvidia-smi, the downloads, pip and the engine are stand-ins, so no GPU is used and nothing is downloaded.

The rules: a model that is there starts whatever is answered to the small parts; an end without a start always says why.

    python tools/v41/serve/test_first_start.py
"""
from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent), str(ROOT)]
import ckpt  # noqa: E402
import cpu_level  # noqa: E402
import drive_check  # noqa: E402
import ds41_local  # noqa: E402

VISION = "DeepSeek-V4.1-Flash-1214-Vision.gguf"
DRAFTER = "V41-1214-MTP-iq2xxs-imx.gguf"
QUANT = "unsloth/UD-IQ1_M"
SHARDS = [f"DeepSeek-V4.1-Flash-1214-UD-IQ1_M-{i:05d}-of-00003.gguf" for i in (1, 2, 3)]
ASK = "Download and prepare them now"

LOG = "import os, sys\nopen(os.environ['T_LOG'], 'a', encoding='utf-8').write(' '.join([{!r}, *sys.argv[1:]]) + '\\n')\n"
STUBS = {
    # the drives and the internet speed: not asked here
    "tools/v41/serve/drive_check.py": LOG.format("drive_check"),
    # a download: T_NET=0 = no internet
    "tools/v41/serve/hf_get.py": LOG.format("hf_get") + "sys.exit(0 if os.environ.get('T_NET') != '0' else 1)\n",
    "tools/v41/hf_verify.py": LOG.format("hf_verify"),
    "tools/v41/serve/export_tokenizer.py": LOG.format("tokenizer") +
        "os.makedirs(sys.argv[2], exist_ok=True)\nopen(os.path.join(sys.argv[2], 'vocab.json'), 'w').write('{}')\n",
}
# pip as the real one behaves with a package that has no RECORD (an interrupted installation): "already satisfied", and
# --force-reinstall cannot remove it; only --ignore-installed writes over it
PIP = LOG.format("pip") + """
if 'install' in sys.argv and os.environ.get('T_NET') == '0':
    sys.exit(1)
if 'torch==2.14.1' in sys.argv:
    site = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    info, pkg = os.path.join(site, 'torch-2.14.1.dist-info'), os.path.join(site, 'torch')
    if '--ignore-installed' not in sys.argv and os.path.isdir(info):
        if '--force-reinstall' not in sys.argv:
            sys.exit(0)
        if not os.path.exists(os.path.join(info, 'RECORD')):
            sys.exit('error: uninstall-no-record-file')
    for d in (info, pkg):
        os.makedirs(d, exist_ok=True)
    for f, text in ((os.path.join(pkg, '__init__.py'), ''), (os.path.join(info, 'RECORD'), ''),
                    (os.path.join(pkg, 'version.py'), 'cuda = ' + ("'13.0'" if 'cu130' in sys.argv[-1] else 'None'))):
        with open(f, 'w') as out:
            out.write(text)
if any(a.startswith('requirements-voice') for a in sys.argv):      # sherpa-onnx, the same way
    import glob, shutil
    site = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cuda = 'requirements-voice-gpu.txt' in sys.argv
    infos = glob.glob(os.path.join(site, 'sherpa_onnx-*' + ('+cuda*' if cuda else '') + '.dist-info'))
    if not infos or '--ignore-installed' in sys.argv or '--force-reinstall' in sys.argv:
        if '--force-reinstall' in sys.argv and not all(os.path.exists(os.path.join(i, 'RECORD')) for i in infos):
            sys.exit('error: uninstall-no-record-file')
        for d in glob.glob(os.path.join(site, 'sherpa_onnx*')):
            shutil.rmtree(d)
        files = ['sherpa_onnx/__init__.py'] + ['sherpa_onnx/lib/onnxruntime_providers_cuda.dll'] * cuda
        for f in files + ['sherpa_onnx-2.0.1%s.dist-info/RECORD' % ('+cuda12.cudnn9' * cuda)] + \
                ['sherpa_onnx_core-2.0.1.dist-info/RECORD'] * (not cuda):
            os.makedirs(os.path.dirname(os.path.join(site, f)), exist_ok=True)
            open(os.path.join(site, f), 'w').write(''.join(x + ',,\\n' for x in files) if 'onnx-2' in f else '')
"""


def pip_record(site, *folders):
    """pip's RECORD of these packages' files"""
    return "".join(f"{f.relative_to(site).as_posix()},sha256="
                   f"{base64.urlsafe_b64encode(hashlib.sha256(f.read_bytes()).digest()).rstrip(b'=').decode()},1\n"
                   for d in folders for f in sorted((site / d).rglob("*")) if f.is_file() and f.suffix != ".pyc")


@unittest.skipUnless(os.name == "nt", "runs cmd.exe")
class FirstStart(unittest.TestCase):
    FOLDER = "Delta \u00e9 (1) & co"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = root = Path(cls.tmp.name, cls.FOLDER)
        for d in ("tools/v41", "tools/v41/serve", "serve", "data/ds41"):
            (root / d).mkdir(parents=True, exist_ok=True)
            for f in (ROOT / d).iterdir():
                if f.is_file() and f.suffix in (".py", ".bat", ".json") and not f.name.startswith("test_") and \
                        f.stat().st_size < 3_000_000:
                    shutil.copyfile(f, root / d / f.name)
        for f in ("ds41-paths.bat", "setup-ds41-models.bat", "Enable Pictures.bat", "Enable Voice.bat", "SETUP.bat",
                  "Choose Model.bat", "requirements.txt", "requirements-voice.txt", "requirements-voice-gpu.txt"):
            shutil.copyfile(ROOT / f, root / f)
        for f, text in STUBS.items():
            (root / f).write_text(text, encoding="utf-8")
        eng = root / "build-ds41-portable"
        eng.mkdir()
        (eng / "ds41_generate.exe").write_bytes(b"MZ" + cpu_level.ENGINE_MARK + b" " + cpu_level.UTF8_MARK)
        (eng / "cpu-level.txt").write_text("sse")
        cls.bin = root / "bin"
        cls.bin.mkdir()
        (cls.bin / "nvidia-smi.bat").write_text(
            '@echo off\r\necho %*| findstr compute_cap >nul && echo 8.6&& exit /b 0\r\n'
            'echo %*| findstr driver_version >nul && echo 610.10&& exit /b 0\r\n'
            'if not defined T_VRAM set T_VRAM=24576\r\n'
            'echo %*| findstr index >nul && echo 0, %T_VRAM%&& exit /b 0\r\necho %T_VRAM%\r\n', encoding="ascii")
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root / ".venv")], check=True, timeout=120)
        cls.site = root / ".venv" / "Lib" / "site-packages"
        (cls.site / "pip").mkdir()
        (cls.site / "pip" / "__init__.py").write_text("")
        (cls.site / "pip" / "__main__.py").write_text(PIP, encoding="utf-8")
        for name in ("huggingface_hub", "tokenizers", "numpy", "jinja2"):
            (cls.site / f"{name}.py").write_text("")
        (root / ".venv/Scripts/hf.exe").write_bytes(b"")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        r = self.root
        self.models, self.log = r / "models", r / "log.txt"
        shutil.rmtree(self.models, ignore_errors=True)
        self.models.mkdir()
        for f in ("model-choice.txt", "vision-choice.txt", "voice-choice.txt", "log.txt"):
            (r / f).unlink(missing_ok=True)
        small = self.models / "deepseek-1214"                 # DeepSeek's small files (setup's step 2)
        small.mkdir()
        for f in ("model.safetensors.index.json", "config.json", "tokenizer.json", "tokenizer_config.json"):
            (small / f).write_text("{}")
        shutil.copyfile(r / "requirements.txt", r / ".venv/requirements.installed")
        (self.site / "numpy.py").write_text("")
        self.torch("cpu")
        self.sherpa(None)

    # -- the state
    def torch(self, build, loads=True, record=True):
        """a PyTorch in .venv; record=False: its installation was interrupted; loads: False or the error's code"""
        for n in ("torch", "torchgen", "torch-2.14.1.dist-info"):
            shutil.rmtree(self.site / n, ignore_errors=True)
        if build:
            (self.site / "torch").mkdir()
            (self.site / "torch/__init__.py").write_text("" if loads is True else loads or "raise ImportError('a DLL is missing')\n")
            (self.site / "torch/version.py").write_text(f"cuda = {None if build == 'cpu' else '13.0'!r}\n")
            info = self.site / "torch-2.14.1.dist-info"
            info.mkdir()
            (info / "METADATA").write_text("Name: torch\nVersion: 2.14.1\n")
            if record:
                (info / "RECORD").write_text(pip_record(self.site, "torch"))

    def sherpa(self, build, loads=True, recorded=True):
        """voice's sherpa-onnx in .venv: None, cpu or cuda"""
        for p in self.site.glob("sherpa_onnx*"):
            shutil.rmtree(p)
        if not build:
            return
        (self.site / "sherpa_onnx/lib").mkdir(parents=True)
        (self.site / "sherpa_onnx/__init__.py").write_text("" if loads is True else loads)
        if build == "cuda":
            (self.site / "sherpa_onnx/lib/onnxruntime_providers_cuda.dll").write_text("")
        for n in ("sherpa_onnx-2.0.1+cuda12.cudnn9",) if build == "cuda" else ("sherpa_onnx-2.0.1", "sherpa_onnx_core-2.0.1"):
            (self.site / f"{n}.dist-info").mkdir()
            if recorded:
                (self.site / f"{n}.dist-info/RECORD").write_text("" if "core" in n else pip_record(self.site, "sherpa_onnx"))

    def pip(self):
        return [x for x in self.did if x.startswith("pip install")]

    def model(self, shards=(0, 1, 2), chosen=True):
        q = self.models / QUANT
        q.mkdir(parents=True, exist_ok=True)
        for i in shards:
            (q / SHARDS[i]).write_bytes(b"GGUF")
            (q / (SHARDS[i] + ".ok")).write_text("x")
        if chosen:
            (self.root / "model-choice.txt").write_text(f"{QUANT}/{SHARDS[0]}\n", encoding="utf-8")

    def parts(self, *names):
        for n in names:
            p = self.models / {"tokenizer": "tokenizer/vocab.json", "drafter": DRAFTER, "vision": VISION + ".ok"}[n]
            p.parent.mkdir(exist_ok=True)
            p.write_text("{}")

    def talk(self, cmd, env, answers):
        """answers = [(what the question says, the answer)]: each is typed when its question is on the screen (a program
        reads everything that waits on a pipe, the next question's answer too)"""
        p = subprocess.Popen(cmd, cwd=self.root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, bufsize=0)
        stop = threading.Timer(120, p.kill)
        stop.start()
        out, seen, left = b"", 0, list(answers)
        try:
            while c := p.stdout.read(1):
                out += c
                if left and left[0][0].encode() in out[seen:]:
                    seen = len(out)
                    p.stdin.write(left.pop(0)[1].encode())
        finally:
            stop.cancel()
            p.stdin.close()
            p.stdout.close()
        self.assertEqual(left, [])
        return p.wait(), out

    def nobody(self, bat, env):
        """a console of its own (no window) and nobody at it -> the exit code, or "waits" when it still asks after 15 s"""
        out = self.root / "console.txt"
        p = subprocess.Popen(f'cmd /d /c "{bat} > console.txt 2>&1"', cwd=self.root, env=env,
                             creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            rc = p.wait(15)
        except subprocess.TimeoutExpired:
            rc = "waits"
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            p.wait(15)
        return rc, out.read_bytes()

    def run_bat(self, answers="", bat="tools/v41/serve/first-start.bat", args=(), **env):
        e = {k: v for k, v in os.environ.items() if not k.upper().startswith(("DS41_", "STRATA_", "PYTHON", "CK_"))}
        e.update({"PATH": f"{self.bin}{os.pathsep}{e['PATH']}", "T_LOG": str(self.log), "DS41_SKIP_SPACE_CHECK": "1",
                  "DS41_RAM_GB": "64", "PYTHONIOENCODING": "utf-8", **env})
        # (by its relative path, the folder as the working directory: cmd /c drops quotes around a name with "&")
        cmd = ["cmd", "/d", "/c", ".\\" + bat.replace("/", "\\"), *args]
        if answers is None:
            rc, out = self.nobody(cmd[-1], e)
        elif isinstance(answers, list):
            rc, out = self.talk(cmd, e, answers)
        else:
            r = subprocess.run(cmd, cwd=self.root, env=e, input=answers.encode("ascii"), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=180)
            rc, out = r.returncode, r.stdout
        self.out = out.decode("utf-8", "replace")
        self.did = self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []
        for bad in ("Traceback", "is not recognized", "was unexpected", "syntax of the command", "cannot find the path"):
            self.assertNotIn(bad, self.out)
        return rc

    def want(self, rc, *said, ask=None):
        for s in said:
            self.assertIn(s, self.out)
        self.assertEqual(self.rc, rc, self.out)
        if ask is not None:
            self.assertEqual(ASK in self.out, ask, self.out)

    # -- a model that is there
    def test_all_there_asks_nothing(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        self.rc = self.run_bat()
        self.want(0, ask=False)
        self.assertEqual(self.did, [])

    def test_model_found_in_the_menu_and_nothing_else_missing(self):
        """a new copy of Delta on an old model folder: Enter takes the model, and nothing is left to ask"""
        self.model(chosen=False); self.parts("tokenizer", "drafter", "vision")
        self.rc = self.run_bat("\n")
        self.want(0, "already in your model folder", ask=False)
        self.assertIn(SHARDS[0], (self.root / "model-choice.txt").read_text())
        # UD-IQ1_M, picked before 2-bit was recommended for 64 GB: the next start asks and gets nothing
        self.rc = self.run_bat()
        self.want(0, ask=False)
        self.assertFalse([d for d in self.did if not d.startswith("drive_check")], self.did)
        self.assertIn(SHARDS[0], (self.root / "model-choice.txt").read_text())

    def test_a_card_under_10_gb_is_asked_before_the_download(self):
        ask = "Download it anyway"
        for vram, answer, asked in (("8188", "N", True), ("8188", "Y6\n", True), ("12282", "6\n", False), ("16376", "6\n", False)):
            self.setUp()
            self.rc = self.run_bat(answer, T_VRAM=vram)
            self.assertEqual(ask in self.out, asked, (vram, self.out))
            if answer == "N":
                self.want(1, "Nothing was downloaded")
                self.assertEqual(self.did, [])
            else:
                self.assertIn("Which model should this PC use", self.out)
                self.assertIn("Yours has" if vram != "8188" else "This graphics card has 8 GB", self.out)

    def test_model_found_in_the_menu_then_n(self):
        """the bug: N to the drafter ended the start, without a word, although the model was there"""
        self.model(chosen=False); self.parts("tokenizer", "vision")
        self.rc = self.run_bat([("Enter = 1: ", "x\n"), ("Enter = 1: ", "99\n"), ("Enter = 1: ", "1\n"), ("[Y,N]?", "N")])
        self.want(0, "Please type one of the numbers", "Starting without the drafter", ask=True)
        self.assertNotIn("Starting without pictures", self.out)
        self.assertFalse([x for x in self.did if x.startswith("hf_get")])

    def test_small_parts_missing(self):
        self.model(); self.parts("tokenizer")
        self.torch(None)
        for answers in ("N\n", "qzN", ""):                 # N; nonsense first (choice takes only Y and N); no console
            with self.subTest(answers):
                self.rc = self.run_bat(answers)
                self.want(0, "Starting without the drafter", "Starting without pictures", "The model is there", ask=True)

    def test_nobody_at_the_window(self):
        """an autostart entry waited for ever at the question about PyTorch, although the model was there"""
        self.model(); self.parts("tokenizer", "drafter", "vision")
        self.torch(None)
        self.rc = self.run_bat(None, DS41_ASK_SECONDS="2")
        self.want(0, "it starts without them in 2 seconds", "Starting without pictures", ask=True)
        self.assertEqual(self.did, [])
        for odd in ("", "0", "x"):
            self.rc = self.run_bat("N", DS41_ASK_SECONDS=odd)
            self.want(0, "without them in 60 seconds", ask=True)
        self.rc = self.run_bat("Y", DS41_ASK_SECONDS="20")                    # somebody is there
        self.want(0, ask=True)
        self.assertTrue(self.pip())
        # without its tokenizer, or without a model, nothing can start: these wait
        (self.models / "tokenizer/vocab.json").unlink()
        self.rc = self.run_bat(None, DS41_ASK_SECONDS="1")
        self.want("waits", ask=True)
        self.assertNotIn("without them in", self.out)
        shutil.rmtree(self.models / QUANT)
        (self.root / "model-choice.txt").unlink()
        self.rc = self.run_bat([("Enter = ", "1\n"), ("[Y,N]?", "N")], DS41_CHECKPOINT="1017", DS41_ASK_SECONDS="1")
        self.want(1, "Without a model DeepSeek cannot start", ask=True)
        self.assertNotIn("without them in", self.out)

    def test_only_pytorch_missing(self):
        """an update into a new folder: the vision file is in the model folder, PyTorch is not in the new .venv"""
        self.model(); self.parts("tokenizer", "drafter", "vision")
        self.torch(None)
        self.rc = self.run_bat("N")
        self.want(0, "missing: PyTorch for pictures", "Starting without pictures", "Enable Pictures.bat", ask=True)
        self.rc = self.run_bat("Y")
        self.want(0)
        self.assertTrue([x for x in self.did if x.startswith("pip install") and "torch==2.14.1" in x], self.did)

    def test_tokenizer_missing(self):
        self.model(); self.parts("drafter", "vision")
        self.rc = self.run_bat("NN")
        self.want(1, "without the tokenizer", ask=True)
        self.rc = self.run_bat("NY")
        self.want(0, "Get only the tokenizer")
        self.assertTrue([x for x in self.did if x.startswith("tokenizer")])
        self.assertFalse([x for x in self.did if "MTP" in x or "Vision" in x], self.did)
        (self.models / "tokenizer/vocab.json").unlink()
        shutil.rmtree(self.models / "deepseek-1214")
        self.rc = self.run_bat("NY", T_NET="0")
        self.want(1, "tokenizer could not be set up", "internet")

    def test_a_12_gb_card_is_offered_the_drafter_and_starts_without_it(self):
        """1.0: an install on a 12 GB card has no drafter yet.  N, nobody there, no internet: it starts all the same"""
        for vram in ("12282", "11264"):                                                # under 12 GB: nothing to set up, nothing asked
            self.setUp()
            self.model(); self.parts("tokenizer", "vision")
            self.rc = self.run_bat("N", T_VRAM=vram)
            self.want(0, ask=vram == "12282")
            self.assertEqual("downloads 7.9 GB, keeps 4.2 GB" in self.out, vram == "12282", self.out)
        self.setUp()
        self.model(); self.parts("tokenizer", "vision")
        self.rc = self.run_bat(None, T_VRAM="12282", DS41_ASK_SECONDS="2")
        self.want(0, "Starting without the drafter", ask=True)
        self.assertEqual(self.did, [])
        self.rc = self.run_bat("Y", T_VRAM="12282", T_NET="0")
        self.want(0, "The model setup stopped", "The model itself is there: it starts now", ask=True)
        self.assertTrue([x for x in self.did if x.startswith("hf_get")])
        self.assertFalse(list(self.models.glob("*MTP*")))

    def test_y_without_internet_or_room_starts_the_model(self):
        self.model(); self.parts("tokenizer", "drafter")
        self.rc = self.run_bat("Y", T_NET="0")
        self.want(0, "The model setup stopped", "The model itself is there: it starts now", ask=True)
        self.torch(None); self.parts("vision")
        self.rc = self.run_bat("Y", T_NET="0")
        self.want(0, "PyTorch could not be installed", "The model itself is there")
        # a full drive: setup_space.py's answer
        space = self.root / "tools/v41/setup_space.py"
        text = space.read_text(encoding="utf-8")
        try:
            space.write_text(text.replace("free = shutil.disk_usage(m).free", "free = 0"), encoding="utf-8")
            (self.models / (VISION + ".ok")).unlink()
            self.rc = self.run_bat("Y", DS41_SKIP_SPACE_CHECK="")
            self.want(0, "Not enough free space", "The model itself is there")
        finally:
            space.write_text(text, encoding="utf-8")

    # -- partly there, not there
    def test_partly_there(self):
        self.model(shards=(0, 2)); self.parts("tokenizer", "drafter", "vision")
        self.rc = self.run_bat("6\n")
        self.want(1, "only partly there: 1 of its files", SHARDS[1], "Your own model", ask=False)

    def test_picked_model_gone(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        shutil.rmtree(self.models / "unsloth")
        self.rc = self.run_bat("6\n")
        self.want(1, "is not there any more", "Which model should this PC use", ask=False)

    def test_no_model(self):
        self.rc = self.run_bat("6\n")                          # "None: I will use my own model"
        self.want(1, "missing: the main model", "Your own model", ask=False)
        # 1017 has a ds4 Q2 GGUF, downloaded by the setup: N there
        self.rc = self.run_bat([("Enter = ", "1\n"), ("[Y,N]?", "N")], DS41_CHECKPOINT="1017")
        self.want(1, "Nothing was downloaded.  Without a model DeepSeek cannot start", ask=True)
        self.rc = self.run_bat([("Enter = ", "1\n"), ("[Y,N]?", "Y")], DS41_CHECKPOINT="1017", T_NET="0")
        self.want(1, "The model setup stopped", ask=True)
        self.assertNotIn("The model itself is there", self.out)

    # -- the Python environment
    def test_package_update_without_internet(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        (self.root / ".venv/requirements.installed").write_text("old")
        self.rc = self.run_bat(T_NET="0")
        self.want(0, "WARNING: the package update failed", "Starting with the packages already installed")
        # a first setup that was interrupted has no packages to start with
        (self.site / "numpy.py").unlink()
        self.rc = self.run_bat(T_NET="0")
        self.want(1, "Going on with the setup of the Python environment", "The package install failed")
        self.assertNotIn("WARNING", self.out)

    # -- pictures
    def test_a_cuda_pytorch_that_cannot_be_downloaded_keeps_the_old_one(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        (self.root / "vision-choice.txt").write_text("main\n")
        self.rc = self.run_bat("N")
        self.want(0, "Starting with pictures read on the CPU", ask=True)
        self.rc = self.run_bat("Y", T_NET="0")
        self.want(0, "PyTorch could not be installed", "The model itself is there")
        self.assertFalse([x for x in self.did if "uninstall" in x], self.did)

    def enable(self, answers="Yx", args=(), **env):
        self.log.unlink(missing_ok=True)
        self.rc = self.run_bat(answers, bat="Enable Pictures.bat", args=args, **env)

    def test_enable_pictures_repairs_a_broken_pytorch(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        self.enable("x")
        self.want(0, "Pictures are set up")
        self.assertEqual(self.did, [])
        self.torch("cpu", loads=False)
        (self.site / "torch/version.py").write_text("cuda = None  # damaged\n")
        self.enable("Nx")
        self.want(0, "torch/version.py is missing or damaged", "PyTorch (124 MB)", "Nothing was downloaded or changed")
        self.assertEqual(self.did, [])
        self.enable(T_NET="0")
        self.want(0, "PyTorch could not be installed", "Pictures are not set up yet")
        self.enable()
        self.want(0, "Pictures are set up")
        self.assertTrue([x for x in self.pip() if "--force-reinstall --no-deps torch==" in x], self.did)
        self.assertFalse([x for x in self.pip() if "--ignore-installed" in x], self.did)

    def test_torchgen_is_part_of_pytorch(self):
        """import torch needs torchgen/, from the same wheel: missing it was called another package (pip: nothing to do),
        damaged it was called whole"""
        self.model(); self.parts("tokenizer", "drafter", "vision")
        for damage in ("missing", "damaged"):
            with self.subTest(damage):
                self.torch("cpu", loads="import torchgen\n")
                gen = self.site / "torchgen"
                gen.mkdir()
                (gen / "__init__.py").write_text("")
                (self.site / "torch-2.14.1.dist-info/RECORD").write_text(
                    "../../Scripts/torchrun.exe,sha256=x,1\ntorch-2.14.1.dist-info/METADATA,sha256=x,1\n" +
                    pip_record(self.site, "torch", "torchgen"))
                self.enable("x")                              # whole: nothing to do
                self.want(0, "Pictures are set up")
                self.assertEqual(self.did, [])
                if damage == "missing":
                    shutil.rmtree(gen)
                else:
                    (gen / "__init__.py").write_bytes(b"\0\0\0")
                self.enable()
                self.want(0, "torchgen/__init__.py is missing or damaged", "Pictures are set up")
                self.assertIn("--force-reinstall --no-deps torch==", self.pip()[0])

    def test_a_whole_pytorch_that_does_not_load_is_left_alone(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        self.torch("cpu", loads="raise OSError('[WinError 1455] The paging file is too small')\n")
        self.enable()
        self.want(0, "its files are whole", "WinError 1455", "left as it is", "Pictures are not set up yet")
        self.assertEqual(self.did, [])
        self.assertIn("1455", (self.site / "torch/__init__.py").read_text())

    def test_a_package_pytorch_uses_is_missing(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        self.torch("cpu", loads="import sympy_not_there\n")
        self.enable()
        self.want(0, "PyTorch needs the package sympy_not_there", "Pictures are not set up yet")   # (the stand-in adds none)
        self.assertEqual([x for x in self.pip() if "--force-reinstall" in x or "--ignore-installed" in x], [])
        self.assertEqual(len(self.pip()), 1)

    def test_an_interrupted_pytorch_is_written_over(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        self.torch("cpu", record=False)
        self.rc = self.run_bat("Y")
        self.want(0, "missing: PyTorch for pictures", "installation of PyTorch was interrupted", ask=True)
        self.assertIn("--ignore-installed --no-deps torch==2.14.1", self.pip()[0])
        self.rc = self.run_bat("")                            # the next start asks nothing
        self.want(0, ask=False)
        self.torch("cpu", record=False)
        self.enable()
        self.want(0, "Pictures are set up")
        self.assertIn("--ignore-installed --no-deps torch==2.14.1", self.pip()[0])

    def test_enable_pictures_gets_only_what_pictures_need(self):
        """N to the drafter, then Enable Pictures.bat: it downloaded the drafter first, and without a model 1017's 366 GB"""
        (self.root / "voice-choice.txt").write_text("cpu\n")
        for ck in ("1214", "1017"):
            for net in ("1", "0"):
                with self.subTest(ck, net=net):
                    self.torch(None)
                    self.enable("Nx", DS41_CHECKPOINT=ck)
                    self.want(0, "the vision encoder (0.97 GB", "PyTorch (124 MB)", "Nothing was downloaded or changed")
                    self.assertEqual(self.did, [])
                    self.enable(DS41_CHECKPOINT=ck, T_NET=net)
                    self.want(0, "Pictures are set up" if net == "1" else "Pictures are not set up yet")
                    self.assertEqual([x for x in self.did if not re.match(r"(hf_get|hf_verify|pip) ", x)], [])
                    got = [x for x in self.did if x.startswith("hf_get")]
                    self.assertEqual(len(got), 1, self.did)
                    self.assertIn(f"-{ck}-Vision.gguf", got[0])
        self.enable("", DS41_CHECKPOINT="1214")               # no console to answer: nothing is downloaded
        self.assertEqual(self.did, [])

    def test_enable_pictures_keeps_the_choice(self):
        self.model(); self.parts("tokenizer", "vision")
        self.torch("cuda")
        choice = self.root / "vision-choice.txt"
        for was, args, now in (("gpu:1", (), "gpu:1"), ("main", (), "main"), ("cpu", (), "cpu"), ("off", (), "on"),
                               ("nonsense & more", (), "on"), (None, (), "on"), ("gpu:1", ("main",), "main"), ("off", ("gpu:2",), "gpu:2")):
            with self.subTest(was, args=args):
                choice.unlink(missing_ok=True)
                if was:
                    choice.write_text(was + "\n")
                self.enable("x", args=args)
                self.want(0, "Pictures are set up")
                self.assertEqual(choice.read_text().strip(), now)
        choice.write_text("off\n")
        self.torch(None)
        self.enable("Nx")                                     # N: pictures stay off
        self.assertEqual(choice.read_text().strip(), "off")
        self.enable("x", args=("sideways",))
        self.want(0, "is not a place to read pictures", "Pictures are not set up yet")
        self.assertEqual(choice.read_text().strip(), "off")
        self.enable("x", DS41_VISION="off")
        self.want(0, "DS41_VISION=off turns them off", "Pictures are not set up yet")

    # -- voice, and the setup by hand
    def test_enable_voice_gets_only_what_voice_needs(self):
        choice = self.root / "voice-choice.txt"
        models = ("parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx.ok", "kokoro-multi-lang-v1_0/model.onnx.ok", "silero_vad.onnx.ok")

        def voice(answers, args=(), **env):
            self.log.unlink(missing_ok=True)
            self.rc = self.run_bat(answers, bat="Enable Voice.bat", args=args, **env)
        self.torch(None)                                      # (nor PyTorch)
        for ck in ("1214", "1017"):                           # 1017 without a model: its 366 GB were next
            with self.subTest(ck):
                choice.unlink(missing_ok=True)
                self.sherpa(None)
                voice("Nx", DS41_CHECKPOINT=ck)
                self.want(0, "the speech models (1.1 GB", "sherpa-onnx, which runs them (28 MB)", "Nothing was downloaded or changed",
                          "Voice is not set up yet")
                self.assertEqual((self.did, choice.exists()), ([], False))
                voice("Yx", DS41_CHECKPOINT=ck, T_NET="0")
                self.want(0, "Voice is not set up yet")
                voice("Yx", DS41_CHECKPOINT=ck)
                self.want(0, "Voice is set up")
                self.assertEqual([x.split()[1] for x in self.did if x.startswith("hf_get")],
                                 ["csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", "csukuangfj/kokoro-multi-lang-v1_0",
                                  "csukuangfj/vad"])
                self.assertEqual(self.pip(), ["pip install -q --disable-pip-version-check -r requirements-voice.txt"])
                self.assertEqual(choice.read_text().strip(), "cpu")
        self.sherpa(None)
        voice("", DS41_CHECKPOINT="1214")                     # no console to answer
        self.assertEqual(self.did, [])
        for f in models:
            (self.models / "speech" / f).parent.mkdir(parents=True, exist_ok=True)
            (self.models / "speech" / f).write_text("x")
        self.sherpa("cuda")
        for was, args, now in (("gpu", (), "gpu"), ("gpu:2", (), "gpu:2"), ("cpu", (), "cpu"), ("off", (), "cpu"),
                               (None, ("gpu",), "gpu"), ("gpu", ("cpu",), "cpu")):
            with self.subTest(was, args=args):
                choice.unlink(missing_ok=True)
                if was:
                    choice.write_text(was + "\n")
                voice("x", args)
                self.want(0, "Voice is set up")
                self.assertEqual((self.did, choice.read_text().strip()), ([], now))
        voice("x", ("loud",))
        self.want(0, "is not a place to run voice", "Voice is not set up yet")
        voice("x", DS41_VOICE="off")
        self.want(0, "Voice is off: DS41_VOICE=off", "Voice is not set up yet")

    def test_a_speech_runtime_that_does_not_load(self):
        """the setup only looked whether it is there, the start imports it: "set up", and asked again at every start"""
        self.model(); self.parts("tokenizer", "drafter", "vision")
        for f in ("parakeet-tdt-0.6b-v3-int8/encoder.int8.onnx.ok", "kokoro-multi-lang-v1_0/model.onnx.ok", "silero_vad.onnx.ok"):
            (self.models / "speech" / f).parent.mkdir(parents=True, exist_ok=True)
            (self.models / "speech" / f).write_text("x")

        def damaged(build):
            self.sherpa(build)
            (self.site / "sherpa_onnx/__init__.py").write_bytes(b"\0\0")

        def no_core():
            self.sherpa("cpu", loads="raise ImportError('DLL load failed')\n")
            shutil.rmtree(self.site / "sherpa_onnx_core-2.0.1.dist-info")
        for dev, state, how in (("cpu", lambda: damaged("cpu"), "--force-reinstall --no-deps"),
                                ("cpu", lambda: self.sherpa("cpu", recorded=False), "--ignore-installed --no-deps"),
                                ("gpu", lambda: damaged("cuda"), "--force-reinstall --no-deps"),
                                ("gpu", lambda: self.sherpa("cpu"), "")):
            for bat in ("Enable Voice.bat", "tools/v41/serve/first-start.bat"):
                with self.subTest(dev, how=how, bat=bat):
                    (self.root / "voice-choice.txt").write_text(dev + "\n")
                    state()
                    self.log.unlink(missing_ok=True)
                    self.rc = self.run_bat("Yx", bat=bat)
                    self.want(0, *(["Voice is set up"] if "Voice" in bat else ["missing: voice"]))
                    self.assertIn(how, next(x for x in self.pip() if "requirements-voice" in x))
                    self.log.unlink()
                    self.rc = self.run_bat("")                # and the next start has nothing to ask
                    self.want(0, ask=False)
                    self.assertEqual(self.did, [])
        with unittest.mock.patch.object(ds41_local, "package_site", return_value=str(self.site)):
            no_core()                                         # (its second wheel was taken out for the CUDA build)
            self.assertEqual(ds41_local.voice_state("cpu"), ("missing", ""))
        # whole, and it does not load: said, never "set up", and no question at every start
        (self.root / "voice-choice.txt").write_text("cpu\n")
        self.sherpa("cpu", loads="raise OSError('[WinError 1455] The paging file is too small')\n")
        self.log.unlink(missing_ok=True)
        self.rc = self.run_bat("x", bat="Enable Voice.bat")
        self.want(0, "sherpa-onnx is installed and its files are whole", "1455", "Voice is not set up yet")
        self.rc = self.run_bat("")
        self.want(0, "1455", ask=False)
        self.assertEqual(self.did, [])

    def test_the_setup_by_hand_asks(self):
        self.parts("tokenizer")
        self.rc = self.run_bat("Nx", bat="setup-ds41-models.bat", DS41_CHECKPOINT="1017")
        self.want(1, "main model (366 GB download)", "drafter (while it is built)", "Nothing was downloaded")
        self.assertEqual(self.did, [])
        self.rc = self.run_bat("", bat="setup-ds41-models.bat")
        self.want(1, "Nothing was downloaded")
        self.assertEqual(self.did, [])
        self.model(); self.parts("tokenizer", "drafter")
        self.rc = self.run_bat("Yx", bat="setup-ds41-models.bat")
        self.want(0, "Setup finished")
        self.assertTrue([x for x in self.did if x.startswith("hf_get") and "Vision" in x], self.did)
        self.rc = self.run_bat("Yx", bat="setup-ds41-models.bat", T_NET="0")
        self.want(1, "The setup stopped (the reason is above)")

    def test_choose_model_opens(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        self.rc = self.run_bat("\nx", bat="SETUP.bat")
        self.want(0, "UD-IQ1_M", "Enter = keep the current one")
        self.assertEqual(self.did, [])

    # -- the folders
    def test_a_finished_environment_whose_python_is_gone(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        cfg = self.root / ".venv/pyvenv.cfg"
        old = cfg.read_text(encoding="utf-8")
        gone = re.sub(r"(?m)^home = .*$", lambda m: "home = C:\\NoPython", old)
        gone = re.sub(r"(?m)^(base-)?(executable) = .*$", lambda m: "executable = C:\\NoPython\\python.exe", gone)
        # no Python to make it again with: PATH holds only Windows and the stand-ins
        win = os.environ["SystemRoot"]
        try:
            cfg.write_text(gone, encoding="utf-8")
            self.rc = self.run_bat("N", PATH=os.pathsep.join((str(self.bin), win + "\\System32")))
        finally:
            cfg.write_text(old, encoding="utf-8")
        self.want(1, "does not start any more", "It is made again", "Python 3.10 up to 3.14 is needed")
        self.assertNotIn("build the engine", self.out)

    def test_a_model_folder_with_a_slash_at_its_end(self):
        self.model(); self.parts("tokenizer", "drafter", "vision")
        m = str(self.models)
        for folder in (m + "\\", m.replace("\\", "/") + "/", m + "\\\\"):
            with self.subTest(folder):
                self.rc = self.run_bat("", DS41_MODELS=folder)
                self.want(0, ask=False)
                self.enable("x", DS41_MODELS=folder)
                self.want(0, f'Model folder: "', "Pictures are set up")
                self.assertRegex(self.out, r'models"\s')


class SpecialCharacters(FirstStart):
    """the same in a folder with ! (delayed expansion would eat it), % and ^ ("call" with a full path did) and ' in its name"""
    FOLDER = "Delta! 100% ^it's %TEMP% (2) !x!"


class Parts(unittest.TestCase):
    def test_shards(self):
        with tempfile.TemporaryDirectory() as d:
            for s in SHARDS[:2]:
                Path(d, s).write_bytes(b"")
            self.assertEqual(ckpt.shards_missing(os.path.join(d, SHARDS[0])), [SHARDS[2]])
            Path(d, SHARDS[2]).write_bytes(b"")
            self.assertEqual(ckpt.shards_missing(os.path.join(d, SHARDS[0])), [])
            self.assertEqual(ckpt.shards_missing(os.path.join(d, "one.gguf")), [])

    def test_an_interrupted_pytorch_counts_as_missing(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d, "torch")
            t.mkdir()
            (t / "__init__.py").write_text("")
            (t / "version.py").write_text("cuda: Optional[str] = None\n")
            spec = type("Spec", (), {"submodule_search_locations": [str(t)]})()
            with unittest.mock.patch.object(ds41_local.importlib.util, "find_spec", lambda name: spec):
                self.assertIsNone(ds41_local.torch_build())
                Path(d, "torch-2.14.1+cpu.dist-info").mkdir()
                Path(d, "torch-2.14.1+cpu.dist-info", "RECORD").write_text("")
                self.assertEqual(ds41_local.torch_build(), "cpu")

    @unittest.skipUnless(os.name == "nt", "Windows drives")
    def test_a_bare_drive_gets_a_folder(self):
        c = os.environ.get("SystemDrive", "C:")
        drives = [{"letter": c[0], "free": 9e12, "rank": 3, "total": 9e12, "bus": "NVMe", "media": "SSD", "kind": "fixed"}]
        with unittest.mock.patch.object(drive_check, "recommend", lambda *a, **k: drives[0]):
            got = drive_check.choose(c + "\\x", drives, answer=lambda q: c + "\\", out=lambda *a: None)
        self.assertEqual(got, f"{c}\\{drive_check.NEW_FOLDER}")


if __name__ == "__main__":
    unittest.main()
