"""STRATA_READ_TOGETHER: a request that gets the engine's turn brings the waiting prompts along (GEN key with=), through the real
StrataEngine and fixtures/fake_hold_engine.py.

    python -m unittest serve.test_read_together -v
"""
import threading
import time
import unittest
from unittest import mock

import serve.server as server
from serve import test_turn_hold
from serve.helpers import MainFirst
from serve.test_turn_hold import LONG


class Together(test_turn_hold.Base):
    def ids(self, name):
        return self.engine.tok.encode(name)

    def withs(self):
        return [r["with"] for r in self.said("with")]

    def four(self, **sampling):
        names = ("ALPHA", "BRAVO", "CHARLIE", "DELTA")
        self.assertEqual(self.two(*names, **sampling), [LONG[n] for n in names])
        self.clean()
        return names

    def test_two_at_once(self):
        self.begin(0, together=2)
        names = self.four(strata_sys_end=1)
        self.assertEqual(self.withs(), [[self.ids("BRAVO")], [self.ids("DELTA")]])      # each prompt once, in line order
        gens = self.said("gen")
        self.assertEqual([g["ids"] for g in gens], [self.ids(n) for n in names])        # and each still has its own request

    def test_four_at_once(self):
        self.begin(0, together=4)
        self.four(strata_sys_end=1)
        self.assertEqual(self.withs(), [[self.ids(n) for n in ("BRAVO", "CHARLIE", "DELTA")]])

    def test_an_engine_without_it_never_sees_the_key(self):
        self.begin(0)
        with mock.patch.object(MainFirst, "read_with", side_effect=AssertionError):
            self.four(strata_sys_end=1)
        self.assertEqual(self.withs(), [])

    def test_what_stays_alone(self):
        self.begin(0, together=4)
        self.four()                                                       # no kept start
        self.four(strata_sys_end=1, strata_score=[1, 2])                  # scores
        self.four(strata_sys_end=1, strata_tune={"read_together": False})  # the request says so
        self.assertEqual(self.withs(), [])

    def test_other_steering_strengths_stay_apart(self):
        self.begin(0, together=4)
        out = self.at_once(*(lambda n=n, f=f: self.run_it(n, strata_sys_end=1, strata_tune={"focus": f})
                             for n, f in (("ALPHA", 0.0), ("BRAVO", 1.0), ("CHARLIE", 0.0), ("DELTA", 1.0))))
        for t, _ in out:
            t.join(60)
        self.assertEqual(self.withs(), [[self.ids("CHARLIE")], [self.ids("DELTA")]])

    def test_other_api_keys_stay_apart(self):
        self.begin(0, together=4)
        run = self.svc.run

        def of(owner):
            def go(*a, **kw):
                self.svc.requester.owner = owner
                yield from run(*a, **kw)
            return go

        def start(n, owner):
            self.svc.run = of(owner)
            out = self.run_it(n, strata_sys_end=1)
            self.until(lambda: any(e["read"] and e["read"][0] == self.ids(n) for e in self.svc.main_first.line))
            return out
        out = self.at_once(*(lambda n=n, o=o: start(n, o) for n, o in (("ALPHA", "k1"), ("BRAVO", "k2"), ("CHARLIE", "k1"))))
        for t, _ in out:
            t.join(60)
        self.assertEqual(self.withs(), [[self.ids("CHARLIE")]])

    def test_a_request_alone_does_not_wait(self):
        self.assertEqual(server.TOGETHER_WAIT_S, 0.0)

    def test_a_client_that_left_is_not_read(self):
        self.begin(0, together=4)
        gone = threading.Event()

        def starts():
            yield lambda: self.run_it("ALPHA", strata_sys_end=1)
            yield lambda: self.run_it("BRAVO", cancel=gone, strata_sys_end=1)
            yield lambda: (gone.set(), self.run_it("CHARLIE", strata_sys_end=1))[1]
        self.svc.fifo.acquire()
        try:
            out = [s() for s in starts()]
            self.until(lambda: any(e["read"] and e["read"][0] == self.ids("CHARLIE") for e in self.svc.main_first.line))
        finally:
            self.svc.fifo.release()
        for t, _ in out:
            t.join(60)
        self.assertNotIn(self.ids("BRAVO"), [x for w in self.withs() for x in w])

    def test_a_moment_later_is_in_time(self):
        """Two requests sent at the same time: the first one has the turn before the second one is there."""
        self.begin(0, together=2)
        with mock.patch.object(server, "TOGETHER_WAIT_S", 5.0):
            a, out_a = self.run_it("ALPHA", strata_sys_end=1)
            self.until(self.svc.fifo.locked)
            time.sleep(0.05)
            b, out_b = self.run_it("BRAVO", strata_sys_end=1)
            a.join(60), b.join(60)
        self.assertEqual((self.text(out_a), self.text(out_b)), (LONG["ALPHA"], LONG["BRAVO"]))
        self.assertEqual(self.withs(), [[self.ids("BRAVO")]])

    def test_with_turn_taking(self):
        self.begin(1e-9, together=4)
        self.every_third_token()
        self.four(strata_sys_end=1)
        self.assertEqual(self.withs(), [[self.ids(n) for n in ("BRAVO", "CHARLIE", "DELTA")]])


if __name__ == "__main__":
    unittest.main()
