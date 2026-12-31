#!/usr/bin/env python3
"""The debug report's zip (tools/v41/serve/debug_report.ps1, the "after" phase) holds no keys or tokens: a report folder
with made-up secrets goes in, the zip is searched.  Windows only.  Run: python -m unittest tools.test_debug_report"""
import json
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "v41" / "serve" / "debug_report.ps1"
CONFIG = {
    "api_key": ["FAKE-phone-1", "FAKE-phone-2"],
    "tokenizer": "models/tokenizer",
    "model_key": "ds41-1214",
    "reasoning_budget_tokens": 32768,
    "web_tools": {"search": "brave", "brave_api_key": "FAKE-brave", "searxng_url": "https://me:FAKE-login@search.example/"},
    "env": {"STRATA_ROUTE_PER_TOKEN": "1", "STRATA_KEEP": "keep_1214.txt", "STRATA_SERVE_MODELS_KEY": "1",
            "STRATA_API_KEY": "FAKE-strata"},
    "mcp": {
        "github": {"command": "npx", "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "FAKE-gh", "BRAVE_API_KEY": "FAKE-BRAVE",
                                             "CLIENT_SECRET": "FAKE-with-\"quote", "DB_PASSWORD": "FAKE-pw",
                                             "NOTION_KEY": "FAKE-notion", "AWS_ACCESS_KEY_ID": "FAKE-aws"}},
        "web": {"url": "https://mcp.example/sse?token=FAKE-url&room=7", "url2": "https://mcp.example/?apiKey=FAKE-url2",
                "headers": {"Authorization": "Bearer FAKE-bearer", "X-Api-Key": "FAKE-x"}},
    },
}


@unittest.skipUnless(os.name == "nt", "Windows PowerShell")
class DebugReportTest(unittest.TestCase):
    def test_no_secret_in_the_zip(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t, "report")
            d.mkdir()
            (d / "started.txt").write_text("2026-01-01T00:00:00")
            (d / "pretty.json").write_text(json.dumps(CONFIG, indent=2))
            (d / "compact.json").write_text(json.dumps(CONFIG, separators=(",", ":")))
            (d / "engine.log.txt").write_text("GET /sse?a=1&access_token=FAKE-log HTTP\nauthorization: bearer FAKE-log-bearer\n")
            r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT), "-Dir", str(d),
                                "-Phase", "after"], env={**os.environ, "DS41_DEBUG_QUIET": "1"}, capture_output=True,
                               text=True, errors="replace", timeout=180)
            self.assertTrue(Path(f"{d}.zip").exists(), r.stdout + r.stderr)
            with zipfile.ZipFile(f"{d}.zip") as z:
                text = {n: z.read(n).decode("utf-8-sig") for n in z.namelist()}
        for name in ("pretty.json", "compact.json", "engine.log.txt"):
            self.assertNotIn("FAKE", text[name], name)
        for name in ("pretty.json", "compact.json"):
            c = json.loads(text[name])                       # still JSON, the settings a reader needs still there
            self.assertEqual(c["reasoning_budget_tokens"], 32768)
            self.assertEqual(c["tokenizer"], "models/tokenizer")
            self.assertEqual(c["env"]["STRATA_ROUTE_PER_TOKEN"], "1")
            self.assertEqual(c["model_key"], "ds41-1214")
            self.assertEqual(c["env"]["STRATA_SERVE_MODELS_KEY"], "1")
            self.assertEqual(c["env"]["STRATA_KEEP"], "keep_1214.txt")
            self.assertEqual(c["mcp"]["github"]["command"], "npx")
            self.assertTrue(c["mcp"]["web"]["url"].endswith("&room=7"))


if __name__ == "__main__":
    unittest.main()
