"""test_make_release.py - what goes into a release zip (tools/v41/make_release.py): the fixed list and nothing else, a
missing file stops the run, the notices.  Made-up folders with tiny files in a temp folder: nothing is built or run.

    python tools/v41/test_make_release.py
"""
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("make_release", os.path.join(HERE, "make_release.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

LIST = [*M.PROGRAMS, "cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll", "cpu-level.txt"]
OTHERS = ["test_ds41_hold.exe", "iq_avx2_parity.exe", "native_expert_bench.exe", "other.dll", "CMakeCache.txt",
          "cudart64_13.dll.bak"]
PACKED = {"drafter-imatrix.bin", "LICENSE.txt", "THIRD-PARTY-NOTICES.txt"}


class Release(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root, self.out = os.path.join(t.name, "root"), os.path.join(t.name, "dist")
        self.notices = M.notices()                      # the real texts, read from this repository
        serve = os.path.join(self.root, "tools", "v41", "serve")
        os.makedirs(serve)
        self.put(serve, "drafter-imatrix.bin")

    def put(self, folder, *names):
        os.makedirs(folder, exist_ok=True)
        for n in names:
            with open(os.path.join(folder, n), "wb") as f:
                f.write(n.encode())

    def build(self, name, files):
        self.put(os.path.join(self.root, name), *files)

    def run_it(self):
        said = io.StringIO()
        with mock.patch.object(M, "ROOT", self.root), mock.patch.object(M, "notices", lambda: self.notices), \
                mock.patch.object(sys, "argv", ["make_release.py", self.out]), \
                contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            code = M.main()
        return code, said.getvalue(), sorted(os.listdir(self.out)) if os.path.isdir(self.out) else []

    def test_only_the_list_goes_in(self):
        self.build("build-ds41-portable", LIST + OTHERS)
        code, said, zips = self.run_it()
        self.assertEqual((code, zips), (0, ["build-ds41-portable.zip"]), said)
        self.assertIn("skip build-ds41-compat: not built", said)
        with zipfile.ZipFile(os.path.join(self.out, zips[0])) as z:
            self.assertEqual({n.partition("/")[2] for n in z.namelist()}, set(LIST) | PACKED)
            self.assertEqual({n.partition("/")[0] for n in z.namelist()}, {"build-ds41-portable"})

    def test_each_missing_file_stops_the_run(self):
        for gone in LIST:
            with self.subTest(gone):
                self.build("build-ds41-portable", LIST)            # a complete one beside it is not packed either
                self.build("build-ds41-compat", LIST)
                os.remove(os.path.join(self.root, "build-ds41-compat", gone))
                code, said, zips = self.run_it()
                self.assertEqual((code, zips), (1, []), said)
                self.assertIn("STOP build-ds41-compat: " + gone.split("_13")[0], said)
                self.assertIn("is missing", said)
                self.assertNotIn("STOP build-ds41-portable", said)

    def test_two_versions_of_a_dll_stop_the_run(self):
        self.build("build-ds41-portable", LIST + ["cublas64_12.dll"])
        code, said, zips = self.run_it()
        self.assertEqual((code, zips), (1, []))
        self.assertIn("more than one cublas64_<version>.dll: cublas64_12.dll, cublas64_13.dll", said)

    def test_the_notices_name_everyone(self):
        lic, third = self.notices
        self.assertIn("musicurgy", lic)
        for who in ("The ggml authors", "2024 Mozilla Foundation", "Jeffrey Quesnelle and", "llama-tq", "2026 Jes\u00fas Gulfo",
                    "2026 Peasant Smith and the Project Maya contributors", "Niko1221 and the Strata contributors",
                    "2025 Turboderp", "2026 The ds4.c authors", "2023 DeepSeek", "NVIDIA CUDA runtime libraries"):
            self.assertIn(who, third)
        # one whole license text each: ggml, Basalt, Project Maya, exllamav3, ds4
        self.assertEqual(third.count("Permission is hereby granted, free of charge"), 5)
        self.assertEqual(third.count('THE SOFTWARE IS PROVIDED "AS IS"'), 5)
        self.assertNotIn("\n", third.replace("\r\n", ""))

    def test_every_license_a_source_names_is_here(self):
        """a source that points to third_party/<name>/LICENSE: the file is there"""
        import re
        top, named = os.path.join(HERE, "..", ".."), set()
        for part in ("include", "src", os.path.join("tools", "v41", "engine")):
            for folder, _, files in os.walk(os.path.join(top, part)):
                for f in files:
                    if f.endswith((".cpp", ".hpp", ".cu", ".cuh", ".h")):
                        with open(os.path.join(folder, f), encoding="utf-8", errors="replace") as s:
                            named |= set(re.findall(r"third_party/([\w.-]+)/LICENSE", s.read()))
        self.assertIn("project-maya", named)
        for name in named - {"llama.cpp"}:              # (fetched by the build, not in the repository)
            self.assertTrue(os.path.isfile(os.path.join(top, "third_party", name, "LICENSE")), name)

    def test_nothing_built(self):
        self.assertEqual(self.run_it()[0], 1)

    def test_the_list_is_what_the_build_makes(self):
        with open(os.path.join(HERE, "..", "..", "build-ds41.bat"), encoding="utf-8") as f:
            bat = f.read()
        self.assertIn("--target " + " ".join(p[:-4] for p in M.PROGRAMS) + " ", bat)
        for kind in M.DLL_KINDS:
            self.assertIn(kind + "*.dll", bat)


if __name__ == "__main__":
    unittest.main()
