"""serve/netguard.py - urllib handlers that check the address a connection really reached (0.94, DNS rebinding).

server.public_url checks every address a URL's host name resolves to before a picture or a web page is fetched.  But
http.client resolves the name again when it connects, and a name with a zero TTL can answer a public address to the
check and 127.0.0.1 (or the router, or 169.254.169.254) to the connection.  The handlers here give every connection a
`_create_connection` that passes the connected socket's peer address to `check(ip)` (a ValueError refuses it) and closes
the socket before a byte is sent - neither the TLS hello nor the request.  Each redirect hop opens its connection through
the same handler, so redirects are checked the same way.  Through a proxy the proxy resolves the name and the peer is the
proxy, so a proxied request is not checked here (as before).

Self-contained (no serve.server import): server.py and websearch.py both build their openers with `handlers(check)`.
"""
from __future__ import annotations

import http.client
import socket
import threading
import time
import urllib.error
import urllib.request

_here = threading.local()                   # .deadline: the Deadline this thread's connections belong to


class Deadline:
    """1.0: `with Deadline(seconds, stop):` ends every connection these handlers open inside it when the time is up or
    `stop()` (a function, asked four times a second) is True: a TimeoutError.  A socket's own timeout is for one read, so a
    server that sends a byte now and then could hold a request for hours."""

    def __init__(self, total_s: float, stop=None):
        self.total_s, self.stop = total_s, stop
        self.why, self.socks, self.lock, self.done = "", [], threading.Lock(), threading.Event()

    def __enter__(self):
        self.end = time.monotonic() + self.total_s
        self.before, _here.deadline = getattr(_here, "deadline", None), self
        threading.Thread(target=self._watch, daemon=True, name="strata-fetch-deadline").start()
        return self

    def _watch(self):
        while not self.done.wait(max(0.0, min(0.25, self.end - time.monotonic()))):
            late = time.monotonic() >= self.end
            if late or (self.stop is not None and self.stop()):
                with self.lock:
                    self.why = f"took longer than {self.total_s:g} s" if late else "stopped: the request was cancelled"
                    for sock in self.socks:
                        try:
                            sock.shutdown(socket.SHUT_RDWR)     # the reading thread's recv returns
                        except OSError:
                            pass
                return

    def add(self, sock):
        with self.lock:
            if self.why:
                raise TimeoutError(self.why)
            self.socks.append(sock.dup())       # its own handle: TLS takes the first one over

    def __exit__(self, kind, error, trace):
        self.done.set()
        _here.deadline = self.before
        with self.lock:
            for sock in self.socks:
                sock.close()
        if self.why and (error is None or isinstance(error, (OSError, http.client.HTTPException))):
            raise TimeoutError(self.why) from None      # also when the cut looked like the end of the body


def _checked(cls, check):
    """A connection class factory for urllib's do_open: `cls`, whose socket is refused unless check(peer ip) passes (None:
    no check), and is ended by this thread's Deadline."""
    def make(host, **kw):
        conn = cls(host, **kw)
        create = conn._create_connection

        def connect(address, *a, **k):
            sock = create(address, *a, **k)
            try:
                if check is not None:
                    check(sock.getpeername()[0])
                if (deadline := getattr(_here, "deadline", None)) is not None:
                    deadline.add(sock)
            except BaseException:
                sock.close()
                raise
            return sock
        conn._create_connection = connect
        return conn
    return make


def _proxied(req) -> bool:
    return bool(getattr(req, "_tunnel_host", None)) or req.has_proxy()


class PeerCheckedHTTP(urllib.request.HTTPHandler):
    def __init__(self, check):
        super().__init__()
        self._check = check

    def http_open(self, req):
        return self.do_open(_checked(http.client.HTTPConnection, None if _proxied(req) else self._check), req)


class PeerCheckedHTTPS(urllib.request.HTTPSHandler):
    def __init__(self, check):
        super().__init__()
        self._check = check

    def https_open(self, req):
        return self.do_open(_checked(http.client.HTTPSConnection, None if _proxied(req) else self._check), req,
                            context=self._context)


def whole_answer(req, total_s: float) -> tuple:
    """-> (status, body, headers) of one request to a helper server, an HTTP error's too, in at most total_s: a
    TimeoutError after that, however slowly the answer trickles in.  Other failures: OSError or HTTPException."""
    with Deadline(total_s):
        try:
            with urllib.request.build_opener(*handlers(None)).open(req, timeout=total_s) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read(), e.headers


def handlers(check) -> list:
    """The http and https handlers for urllib.request.build_opener; `check(ip)` raises ValueError to refuse a peer (None:
    every peer is fine)."""
    return [PeerCheckedHTTP(check), PeerCheckedHTTPS(check)]
