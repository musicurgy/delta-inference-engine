"""serve/limits.py - when to stop work nobody waits for (1.0).

A request's thread says how to find out that its client has left (set_client); work that can take long asks for a
`stopper` and ends when it says True: the documents' reader process (serve/documents.py), web fetches and pictures.
RequestReader limits how long a client may take to send its request.
Self-contained (no serve.server import).
"""
from __future__ import annotations

import io
import select
import socket
import threading
import time

_here = threading.local()


def set_client(gone) -> None:
    """`gone()` is True once the client of the request this thread answers has left; None: nobody to ask."""
    _here.gone = gone


def stopper(cancel=None):
    """-> a function, for any thread, that is True when `cancel` (an Event, or None) is set or the client of the
    request this thread answers has left."""
    gone = getattr(_here, "gone", None)
    return lambda: bool((cancel is not None and cancel.is_set()) or (gone is not None and gone()))


def hung_up(sock) -> bool:
    """The other side of a connection whose request was read whole has closed it (readable, with nothing to read)."""
    try:
        readable, _, _ = select.select([sock], [], [], 0)
        return bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
    except (ConnectionError, TimeoutError):
        return True
    except (OSError, ValueError):                            # closed here: the request has ended
        return True


SLOWEST_BYTES_S = 4096                                       # a body that arrives slower than this over its whole length is cut


class RequestReader(io.RawIOBase):
    """What the server reads a request from: the connection, with a limit on how long the client may take.  The headers have
    `header_s` in all.  The body (from `body()` on) may stop for `body_s` at most and has `body_s` plus its size at
    SLOWEST_BYTES_S in all, so an upload of any size that keeps coming is never cut.  Beyond them: TimeoutError.  0 = no
    limit.  Only reading is limited: an answer may take as long as it needs."""

    def __init__(self, sock, header_s: float, body_s: float):
        self.sock, self.header_s, self.body_s = sock, header_s, body_s
        self.start, self.got, self.in_body = time.monotonic(), 0, False

    def body(self) -> None:
        self.start, self.got, self.in_body = time.monotonic(), 0, True

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        limit = self.body_s if self.in_body else self.header_s
        if limit <= 0:
            return self._recv(buffer)
        left = self.start + limit + (self.got / SLOWEST_BYTES_S if self.in_body else 0) - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request did not arrive in time")
        before = self.sock.gettimeout()                      # a shorter one of the caller's stays (Handler._drain_body)
        self.sock.settimeout(min(left, limit, before if before is not None else limit))
        try:
            return self._recv(buffer)
        finally:
            self.sock.settimeout(before)

    def _recv(self, buffer) -> int:
        n = self.sock.recv_into(buffer)
        self.got += n
        return n
