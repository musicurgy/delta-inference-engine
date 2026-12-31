"""The short helper programs the server and the launcher ask (nvidia-smi, PowerShell, git, netsh) get no stdin (the idea is
Niko1221/Strata 43e4f52f6): they inherited the server's own, and a child handed a pipe or a console another program is
reading can wait on it until its timeout.  Nothing is started here: subprocess.run is replaced."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "v41" / "serve"))

import drive_check  # noqa: E402
import get_engine  # noqa: E402
import hf_get  # noqa: E402
import setup_panel  # noqa: E402
import windows_tips  # noqa: E402
from serve import embeddings, server  # noqa: E402


class ProbeStdin(unittest.TestCase):
    def probe(self, call):
        seen = []

        def run(cmd, **kw):
            seen.append((cmd[0], kw.get("stdin")))
            raise OSError("not started in a test")
        with mock.patch.object(subprocess, "run", run):
            call()
        self.assertEqual(len(seen), 1, seen)
        self.assertEqual(seen[0][1], subprocess.DEVNULL, seen)

    def test_nvidia_smi(self):
        self.probe(embeddings.nvidia_gpus)
        self.probe(setup_panel.list_gpus)

    def test_gpu_speed(self):
        self.probe(lambda: server.gpu_speed_scores([0]))

    def test_windows_tips(self):
        self.probe(lambda: windows_tips.run(["powercfg", "/getactivescheme"]))

    def test_git_remote(self):
        with mock.patch.object(get_engine, "URL_FILE", str(ROOT / "no-such-file")), \
                mock.patch.dict(os.environ, {"DS41_RELEASE_URL": ""}):
            self.probe(get_engine.release_base)

    @unittest.skipUnless(os.name == "nt", "Windows only")
    def test_windows_probes(self):
        self.probe(drive_check.disk_types)
        self.probe(lambda: setup_panel.firewall_rule(8000))
        with mock.patch.dict(os.environ, {"DS41_NO_TOAST": ""}):
            self.probe(lambda: hf_get.notify("t", "x"))


if __name__ == "__main__":
    unittest.main()
