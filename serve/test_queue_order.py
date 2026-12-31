"""Requests that wait for the engine's turn are served in the order they came, also across the keep-alive beats
(QUEUE_BEAT_S), and one that is cancelled gives its place up at once.

    python -m unittest serve.test_queue_order -v
"""
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.helpers as H
import serve.server as server
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service

ROOT = Path(__file__).resolve().parents[1]


class Order(unittest.TestCase):
    """MainFirst and a lock, as Service._run waits for its turn."""

    def line(self, n, beat, hold=0.05, cancel=(), slow=()):
        """n requests come one after another while the turn is taken; returns the order they were served in."""
        fifo, o, served = threading.Lock(), H.MainFirst(), []
        fifo.acquire()
        cancels = [threading.Event() for _ in range(n)]

        def wait(i, place):
            got = False
            while not got and not cancels[i].is_set():
                got = o.acquire(place, fifo, beat)
                if not got and i in slow:
                    time.sleep(30 * beat)          # its keep-alive hangs in a client that does not read
            if got:
                o.took(place)
                served.append(i)
                time.sleep(hold)
                fifo.release()
            o.leave(place)
        threads = []
        for i in range(n):
            threads.append(threading.Thread(target=wait, args=(i, o.enter(cancels[i], False)), daemon=True))
            threads[-1].start()
            time.sleep(beat / 3)
        for i in cancel:
            cancels[i].set()
        time.sleep(3 * beat)
        fifo.release()
        for t in threads:
            t.join(20)
        self.assertEqual((o.main_waiting, o.line), (0, []))
        return served

    def test_served_in_the_order_they_came(self):
        for _ in range(3):
            self.assertEqual(self.line(10, 0.02), list(range(10)))

    def test_a_cancelled_one_gives_its_place_up(self):
        t0 = time.monotonic()
        self.assertEqual(self.line(9, 0.3, cancel=(0, 3, 4, 8)), [1, 2, 5, 6, 7])
        self.assertLess(time.monotonic() - t0, 5)

    def test_one_that_cannot_send_its_keep_alive_does_not_hold_the_others_up(self):
        with mock.patch.object(H, "AWAY_S", 0.1):
            self.assertEqual(self.line(4, 0.05, slow=(0,)), [1, 2, 3, 0])

    def test_a_cancelled_first_waiter_leaves_a_free_turn_at_once(self):
        fifo, o = threading.Lock(), H.MainFirst()
        c = threading.Event()
        c.set()
        first, second = o.enter(c, False), o.enter(threading.Event(), False)
        t0 = time.monotonic()
        self.assertTrue(o.acquire(second, fifo, 5.0))
        self.assertLess(time.monotonic() - t0, 0.5)
        fifo.release()
        self.assertFalse(o.acquire(first, fifo, 5.0))    # the free turn is not taken only to be given back
        self.assertFalse(fifo.locked())


class ServiceOrder(unittest.TestCase):
    def test_nine_requests_through_the_service(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        served, cancels = [], [threading.Event() for _ in range(9)]
        generate = svc.engine.generate

        def seen(ids, *a, **k):
            served.append(tok.decode(ids))
            time.sleep(0.05)
            return generate(ids, *a, **k)
        svc.engine.generate = seen
        ends = {}

        def ask(i):
            for kind, x in svc.run(tok.encode(str(i)), False, None, 8, {}, cancels[i]):
                if kind == "done":
                    ends[i] = x["finish"]
        with mock.patch.object(server, "QUEUE_BEAT_S", 0.02):
            svc.fifo.acquire()
            threads = []
            for i in range(9):
                threads.append(threading.Thread(target=ask, args=(i,), daemon=True))
                threads[-1].start()
                time.sleep(0.03)
            for i in (2, 5):
                cancels[i].set()
            time.sleep(0.1)
            svc.fifo.release()
            for t in threads:
                t.join(20)
        self.assertEqual(served, ["0", "1", "3", "4", "6", "7", "8"])
        self.assertEqual([ends[i] for i in range(9)], ["cancel" if i in (2, 5) else "stop" for i in range(9)])
        self.assertEqual(svc.status["queued"], 0)


if __name__ == "__main__":
    unittest.main()
