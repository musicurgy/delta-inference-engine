#!/usr/bin/env python3
"""update_check.py - which version this copy is (the VERSION file in the repository folder), and the Setup tab's "Check
for updates" button.  Standard library only.

GitHub is asked only when the button is pressed: one request for the latest release of the project release-url.txt names
(get_engine.release_base).  It carries nothing about this PC; GitHub sees its internet address, as for any page.
Nothing is downloaded or changed here: UPDATE.bat does that.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import get_engine  # noqa: E402  (same folder)

VERSION_FILE = os.path.join(get_engine.ROOT, "VERSION")
MAX_ANSWER = 4 << 20            # a release's JSON is some 10-50 KB (its notes and its files)
TIMEOUT_S = 10
_TAG = re.compile(r"v?(\d{1,6}(?:\.\d{1,6}){0,4})(?:[-.]?([A-Za-z][\w.-]{0,30}))?")


def version() -> str:
    """This copy's version ("0.96"), "" when the file is missing or holds something else."""
    try:
        with open(VERSION_FILE, encoding="utf-8-sig") as f:
            v = f.read(200).strip()
    except (OSError, ValueError):
        return ""
    return v if _TAG.fullmatch(v) else ""


def key(v: str):
    """A version as something to compare: 0.96 = 0.96.0 < 0.96.1; a pre-release (0.96-rc1) comes before its release."""
    m = _TAG.fullmatch(v)
    if m is None:
        return None
    n = [int(x) for x in m.group(1).split(".")]
    return tuple(n + [0] * (5 - len(n))), m.group(2) is None, (m.group(2) or "").lower()


def project(base) -> str | None:
    """"owner/repo" of the release address, None when it is not a GitHub project's."""
    m = re.match(r"https://github\.com/([\w.-]+)/([\w.-]+)/releases(?:/|$)", base or "")
    return f"{m.group(1)}/{m.group(2)}" if m else None


def check(opener=urllib.request.urlopen) -> dict:
    """Ask GitHub now -> {"status": "newer" | "current" | "ahead" | "failed", "version", "latest", "url" (the release's
    page, or the list of releases), "message"}.  Never raises: a check that fails is a sentence, not an error."""
    here = version()
    repo = project(get_engine.release_base())
    if repo is None:
        return {"status": "failed", "version": here, "latest": "", "url": "",
                "message": "This copy does not say which GitHub project it comes from, so it cannot be checked."}
    page = f"https://github.com/{repo}/releases"

    def failed(why):
        return {"status": "failed", "version": here, "latest": "", "url": page, "message": why}
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/latest", headers={
        "Accept": "application/vnd.github+json", "User-Agent": "delta-inference-engine"})
    try:
        with opener(req, timeout=TIMEOUT_S) as r:
            body = r.read(MAX_ANSWER)
    except urllib.error.HTTPError as e:
        if e.code in (403, 429):
            return failed("GitHub takes no more questions from your address for now. Try again in an hour, or look at "
                          "the release page.")
        return failed("GitHub shows no release of this project." if e.code == 404 else
                      f"GitHub could not answer (HTTP {e.code}). Try again later, or look at the release page.")
    except Exception:  # noqa: BLE001 - no network, a time-out, a proxy's page, a broken connection
        return failed("GitHub could not be reached. Is this PC online?")
    try:
        tag = json.loads(body.decode("utf-8"))["tag_name"].strip()
        latest = key(tag)
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError):
        latest = None
    if latest is None:
        return failed("GitHub's answer could not be read. Look at the release page.")
    out = {"version": here, "latest": tag, "url": f"{page}/tag/{urllib.parse.quote(tag, safe='')}"}
    mine = key(here)
    if mine is None:
        return {**out, "status": "newer", "message": f"The latest release is {tag}. This copy does not say which version "
                                                     "it is (its VERSION file is missing)."}
    if latest > mine:
        return {**out, "status": "newer", "message": f"Version {tag} is out; you have {here}. To update, close DeepSeek "
                                                     "and double-click UPDATE.bat: it updates this copy or says how."}
    if latest == mine:
        return {**out, "status": "current", "message": f"You have the latest release ({here})."}
    return {**out, "status": "ahead", "message": f"Your version ({here}) is newer than the latest release ({tag})."}
