"""serve/quietlog.py - what the console and the log may say about a request that failed.

The debug zip promises "no prompts or answers", and the text of a Python error often quotes them: a file name, a path, a
tool's name, a value of the request.  So the client gets the whole text, and the log gets the kind of error and the
place in our code that raised it, which names the message without its values.
"""
from __future__ import annotations

import os
import sys
import threading


def _frames(tb) -> list[str]:
    out = []
    while tb is not None:
        code = tb.tb_frame.f_code
        out.append(f"{os.path.basename(code.co_filename)}:{tb.tb_lineno} in {code.co_name}")
        tb = tb.tb_next
    return out


def where(e: BaseException) -> str:
    """`ValueError at frontend.py:1164 in calls`, with the kind of error behind it when there is one."""
    frames = _frames(e.__traceback__)
    behind = e.__cause__ or e.__context__
    return (type(e).__name__ + (f" at {frames[-1]}" if frames else "")
            + (f", after {type(behind).__name__}" if behind is not None else ""))


def trace(e: BaseException) -> str:
    """The way to the error, one line a step: files, lines and functions, no text of the error."""
    return "\n".join(f"  {f}" for f in _frames(e.__traceback__)) + f"\n  {type(e).__name__}"


def _thread_error(args) -> None:
    if args.exc_type is SystemExit:
        return
    e = args.exc_value
    print(f"[strata] an error ended the thread {args.thread.name if args.thread else '?'}:\n"
          + (trace(e) if e is not None else f"  {args.exc_type.__name__}"), file=sys.stderr, flush=True)


def install() -> None:
    """The server's threads too: Python's own report of an error nobody caught ends with the error's text."""
    threading.excepthook = _thread_error
