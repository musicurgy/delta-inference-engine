"""Turn-taking with an engine that can hold an answer (GEN key hold=<id>, "STOP hold", HELD, DROP): it goes on exactly where
it was.  Through the real StrataEngine and a program that speaks the engine's protocol (fixtures/fake_hold_engine.py).

    python -m unittest serve.test_turn_hold -v
"""
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import serve.server as server
from serve import test_turns
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, Service, StrataEngine, serve
from serve.test_turns import SCRIPTS, jobs, plain

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "serve/fixtures/fake_hold_engine.py"
LONG = {n: n.lower() + " writes. " * 40 for n in "ALPHA BRAVO CHARLIE DELTA ECHO FOXTROT GOLF HOTEL".split()}


class Base(test_turns.Base):
    def begin(self, turn_s, scripts=None, cost=0.0, **options):
        for k, v in (("TURN_COST", cost), ("TURN_MIN_LEFT", 1), ("TURN_KEPT_FROM", 0),
                     ("popen", lambda what, args, **kw: subprocess.Popen([sys.executable, *args], **kw))):
            p = mock.patch.object(server, k, v)
            p.start()
            self.addCleanup(p.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        (self.dir / "script").write_text(json.dumps(scripts or LONG), encoding="utf-8")
        self.log, self.die = self.dir / "log", self.dir / "die"
        args = ["--script", str(self.dir / "script"), "--log", str(self.log), "--die", str(self.die)]
        for k, v in options.items():
            args += ["--" + k, str(v)]
        tok = ByteTokenizer()
        self.engine = StrataEngine(str(FAKE), args)     # (popen above: python FAKE --serve ...)
        self.addCleanup(self.engine.close)
        self.engine.tok = tok
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.turn_s = turn_s
        httpd = serve(self.svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def said(self, key):
        """The fake's notes that have `key`."""
        rows = [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []
        return [r for r in rows if key in r]

    def clean(self):
        self.assertEqual(self.said("violation"), [])
        self.assertEqual([r for r in self.said("gen") if r["max"] < 1], [])         # 0 is "no limit" for the engine
        self.assertEqual((self.svc.paused, self.svc.status["queued"], self.svc.main_first.line), ({}, 0, []))
        self.assertFalse(self.svc.fifo.locked())

    run_it, until, text, done = (test_turns.Turns.__dict__[k] for k in ("run_it", "until", "text", "done"))

    def every_third_token(self):
        """A pause can come there (test_turns has one after every single token)."""
        over = self.svc._turn_over
        self.svc._turn_over = lambda s, prompt, wrote, *a: wrote >= 3 and over(s, prompt, wrote, *a)

    def at_once(self, *starts):
        """Start requests (functions) that all wait before the first one runs, in this order.  On a busy PC a new thread
        can come seconds late: the first answer was over by then, and nothing was left to pause."""
        self.svc.fifo.acquire()
        try:
            out = []
            for i, start in enumerate(starts):
                out.append(start())
                self.until(lambda: len(self.svc.main_first.line) > i and self.svc.main_first.line[i]["away"] is None)
        finally:
            self.svc.fifo.release()
        return out

    def two(self, *names, **sampling):
        out = self.at_once(*(lambda n=n: self.run_it(n, **sampling) for n in names))
        for t, _ in out:
            t.join(120)
            self.assertFalse(t.is_alive())
        return [self.text(o) for _, o in out]


class SameAnswers(Base):
    def compare(self, stream, **options):
        self.begin(0, SCRIPTS, **options)
        self.every_third_token()
        for group in jobs(stream):
            self.svc.turn_s = 0
            alone = [plain(self.post(*j)) for j in group]
            self.svc.turn_s = 1e-9
            got = self.together(group)
            for job, a, g in zip(group, alone, got):
                self.assertTrue(a)
                self.assertEqual(self.uncached(plain(g)), self.uncached(a), (job[0], job[1]))
        self.assertGreater(len(self.said("gen")), 60)
        self.clean()

    def uncached(self, x):
        """Without the keep-alives, and the counts of reused prompt tokens: the second time, the engine has the prompt."""
        text = json.dumps([d for d in x if d != {"type": "ping"} and not (       # (Ollama's keep-alive: an empty piece)
            d.get("done") is False and d.get("message") == {"role": "assistant", "content": ""})])
        for k in ("cached_tokens", "cache_read_input_tokens", "input_tokens", "prompt_eval_cached_count"):
            text = re.sub(f'"{k}": [0-9]+', "", text)
        return text

    def test_a_count_of_reused_tokens_is_no_difference(self):
        """The same request twice: how much of the prompt the engine still has is not part of the answer, on any API."""
        self.begin(0, SCRIPTS)
        for i, (path, body) in enumerate({j[0]: j for group in jobs(True) for j in group}.items()):
            body = json.loads(json.dumps(body[1]).replace("CHARLIE", f"{i} CHARLIE").replace("ALPHA", f"{i} ALPHA")
                              .replace("BRAVO", f"{i} BRAVO").replace("DELTA", f"{i} DELTA"))       # (new to the engine)
            first, second = plain(self.post(path, body)), plain(self.post(path, body))
            self.assertNotEqual(first, second, path)
            self.assertEqual(self.uncached(first), self.uncached(second), path)

    def test_every_api(self):
        self.compare(False)
        self.assertTrue(all(r["held"] for r in self.said("gen") if r["again"]))

    def test_streamed_with_refused_and_dropped_holds(self):
        self.compare(True, refuse=3, slots=2)
        self.assertTrue(self.said("refused"))
        self.assertTrue(any(r["held"] for r in self.said("gen")))


class Holding(Base):
    def test_nothing_is_lost_or_doubled(self):
        self.begin(0.03, delay=0.004, burst=5)
        self.assertTrue(self.engine.holds)
        self.assertEqual(self.two("ALPHA", "BRAVO", "CHARLIE"), [LONG[n] for n in ("ALPHA", "BRAVO", "CHARLIE")])
        went_on = [r for r in self.said("gen") if r["held"]]
        self.assertGreater(len(went_on), 5)
        self.assertGreater(sum(r["again"] for r in went_on), 0)     # tokens the server had not read came again
        self.assertEqual(self.svc.totals["pauses_held"], self.svc.totals["pauses"])
        for h in self.svc.history:                                  # and are not counted twice
            self.assertLessEqual(h["engine_generated"], h["output_tokens"] + 5)
        ids = {r["hold"] for r in self.said("gen")}
        self.assertEqual(len(ids), 3)
        self.assertTrue(all(i > 2 ** 40 for i in ids))
        self.clean()

    def test_an_answer_that_had_ended(self):
        """No delay: the fake has written everything before the first STOP hold arrives."""
        self.begin(1e-9)
        self.every_third_token()
        self.assertEqual(self.two("ALPHA", "BRAVO"), [LONG["ALPHA"], LONG["BRAVO"]])
        self.assertGreater(sum(1 for r in self.said("gen") if r["held"]), 5)
        self.clean()

    def test_paused_with_every_token_here(self):
        """The limit is reached, or the context full, as the pause comes: finished here, nothing asked again (0 tokens left
        would mean no limit), and the empty hold is dropped before the next request."""
        for full, limit in ((0, 100), (100, 3000)):
            self.begin(1e-9, full=full)
            with mock.patch.object(server, "TURN_MIN_LEFT", 0):
                out = [[], []]
                ts = [threading.Thread(target=lambda o=o, n=n: o.extend(self.svc.run(
                    self.engine.tok.encode(n), False, None, limit, {}, threading.Event())), daemon=True)
                    for o, n in zip(out, ("ALPHA", "BRAVO"))]
                self.svc.fifo.acquire()
                for t in ts:
                    t.start()
                self.until(lambda: self.svc.status["queued"] == 2)
                time.sleep(0.1)
                self.svc.fifo.release()
                for t in ts:
                    t.join(120)
            for o, n in zip(out, ("ALPHA", "BRAVO")):
                self.assertEqual(self.text(o), LONG[n][:100])
                self.assertEqual((self.done(o)["finish"], self.done(o)["completion_tokens"]), ("length", 100))
            self.until(lambda: self.said("drop"))                   # at once, not with the next request
            self.assertTrue(all(r["had"] for r in self.said("drop")))
            self.clean()

    def test_the_draws_go_on(self):
        """A request's own seed: paused, and the same numbers as without a pause."""
        self.begin(0, delay=0.002)
        ask = {"temperature": 0.7, "seed": 7}

        def run(turn):
            self.svc.turn_s, out = turn, []
            t = threading.Thread(target=lambda: out.extend(self.svc.run(
                self.engine.tok.encode("DRAWS:"), False, None, 400, ask, threading.Event())), daemon=True)
            _, other = self.at_once(t.start, lambda: self.run_it("BRAVO"))
            t.join(120)
            other[0].join(120)
            return self.text(out)
        alone = run(0)
        self.assertEqual(alone, "".join(chr(48 + r.randrange(10)) for r in [random.Random(7)] for _ in range(400)))
        n = len(self.said("gen"))
        self.assertEqual(run(0.03), alone)
        self.assertGreater(len(self.said("gen")) - n, 6)
        self.clean()

    def test_a_refused_hold_ends_the_pauses_of_a_seeded_answer(self):
        self.begin(0.03, delay=0.002, refuse=1)
        self.two("ALPHA", "BRAVO", temperature=0.7, seed=7)
        by_id = [r["hold"] for r in self.said("gen")]
        self.assertTrue(all(by_id.count(i) <= 2 for i in by_id), by_id)
        self.clean()

    def test_a_prompt_the_engine_did_not_keep_before(self):
        """Under 2,048 tokens nothing was kept, so turns got longer: a held answer needs no such estimate."""
        self.begin(2.0, cost=10.0)
        e = self.svc.main_first.enter(threading.Event(), False)
        e["away"] = None
        with mock.patch.object(server, "TURN_KEPT_FROM", 2048):
            self.assertFalse(self.svc._turn_over(2.1, 1500, 80, 1000, None))
            self.assertTrue(self.svc._turn_over(2.1, 1500, 80, 1000, None, True))
            self.assertFalse(self.svc._turn_over(2.1, 1500, 80, 1000, 1.0, True))      # the measured cost still counts
        self.svc.main_first.leave(e)

    def test_an_engine_without_it_never_sees_it(self):
        for hold in (0, -1):                                        # INFO hold=0; no such field at all
            self.begin(0.03, delay=0.01, hold=hold)
            self.assertFalse(self.engine.holds)
            gone = threading.Event()
            a, b = self.at_once(lambda: self.run_it("ALPHA", gone), lambda: self.run_it("BRAVO"))
            self.until(lambda: self.svc.paused)
            gone.set()
            for t, _ in (a, b):
                t.join(120)
            seeded = self.two("CHARLIE", "DELTA", temperature=0.7, seed=3)
            self.assertEqual(seeded, [LONG["CHARLIE"], LONG["DELTA"]])
            self.assertEqual(sum(1 for r in self.said("gen") if r["seed"] == 3), 2)     # a seed: not paused, as before
            self.clean()

    def test_switched_off(self):
        with mock.patch.dict(os.environ, {"STRATA_TURN_HOLD": "0"}):
            self.begin(0.03, delay=0.002)
        self.assertEqual(self.two("ALPHA", "BRAVO"), [LONG["ALPHA"], LONG["BRAVO"]])
        self.assertEqual({r["hold"] for r in self.said("gen")}, {0})
        self.assertGreater(len(self.said("gen")), 3)

    def test_a_client_cannot_name_a_hold(self):
        self.begin(0)
        for extra in ({"hold": 5, "strata_hold": 5}, {"strata_tune": {"hold": 5}}):
            self.post("/v1/chat/completions", test_turns.ask("ALPHA", **extra))
        self.assertTrue(all(r["hold"] in (0,) or r["hold"] > 2 ** 40 for r in self.said("gen")))

    def test_left_or_cancelled_while_paused(self):
        self.begin(0.03, {**LONG, "BRAVO": "bravo"}, delay=0.1)
        for how in ("cancel", "close"):
            gone = threading.Event()
            with mock.patch.object(server, "QUEUE_BEAT_S", 0.02):
                run = self.svc.run(self.engine.tok.encode("ALPHA"), False, None, 3000, {}, gone)
                next(run)
                b = self.run_it("BRAVO")
                self.until(lambda: self.svc.main_first.waits())
                next(x for x in run if x[0] == "ping")
                self.svc.turn_s = 100
                if how == "cancel":
                    gone.set()
                    self.assertEqual(self.done(list(run))["finish"], "cancel")
                else:
                    run.close()
            b[0].join(120)
            self.assertEqual(self.text(b[1]), "bravo")
            self.svc.turn_s = 0.03
        self.until(lambda: len(self.said("drop")) == 2)              # sent at the end of BRAVO's answer
        self.assertTrue(all(r["had"] for r in self.said("drop")))
        self.clean()

    def test_no_drop_when_nothing_is_held(self):
        self.begin(0.03, delay=0.002)
        self.two("ALPHA", "BRAVO")
        self.post("/v1/chat/completions", test_turns.ask("CHARLIE"))
        self.assertEqual(self.said("drop"), [])

    def test_the_engine_restarts_in_between(self):
        """It dies in another request's turn: the paused answer goes on in the new process, read again."""
        self.begin(100, delay=0.02)                                  # (no pause yet)
        b = []

        def other():
            try:
                b.extend(self.svc.run(self.engine.tok.encode("BRAVO"), False, None, 3000, {}, threading.Event()))
            except server.EngineDied as e:
                b.append(e)
        t = threading.Thread(target=other, daemon=True)
        a, _ = self.at_once(lambda: self.run_it("ALPHA"), t.start)
        self.until(lambda: self.svc.status.get("generated", 0) > 5)
        self.die.write_text("x")                                     # the next GEN ends the process
        self.svc.turn_s = 0.05
        t.join(120)
        a[0].join(120)
        self.assertIsInstance(b[-1], server.EngineDied)
        self.assertEqual(self.text(a[1]), LONG["ALPHA"])
        self.assertFalse(self.said("gen")[-1]["held"])
        self.clean()

    def test_the_new_engine_cannot_hold(self):
        """A restart keeps the old INFO fields it does not get again; this one must not survive it."""
        self.begin(0.05, delay=0.002)
        spawn = list(self.engine.spawn)
        spawn[1] = [*spawn[1], "--hold", "-1"]
        self.engine.spawn = tuple(spawn)
        self.assertTrue(self.engine.holds)
        self.engine.drop(server.Hold())
        self.engine.restart()
        self.assertFalse(self.engine.holds)
        self.assertEqual(self.two("ALPHA", "BRAVO"), [LONG["ALPHA"], LONG["BRAVO"]])
        self.clean()

    def test_an_error_for_the_resumed_answer_drops_it(self):
        self.begin(0.03, delay=0.02)
        a, b = self.at_once(lambda: self.run_it("ALPHA"), lambda: self.run_it("BRAVO"))
        self.until(lambda: self.svc.paused)
        with mock.patch.object(self.svc, "ensure_loaded", side_effect=server.EngineDied("gone")):
            self.svc.turn_s = 100
            a[0].join(120)
        b[0].join(120)
        self.svc.turn_s = 0.03
        self.post("/v1/chat/completions", test_turns.ask("CHARLIE"))
        self.until(lambda: self.said("drop"))
        self.clean()

    def test_the_chats_next_message(self):
        """What the server sends for it does not depend on the pauses, and starts with what the engine has kept."""
        prompts = {}
        for turn in (0, 1e-9):
            self.begin(turn, SCRIPTS, delay=0.0005)
            first = {"messages": [{"role": "user", "content": "ALPHA: hello"}], "max_tokens": 3000}
            got = self.together([("/v1/chat/completions", first), ("/v1/chat/completions", test_turns.ask("CHARLIE"))])
            m = json.loads(got[0])["choices"][0]["message"]
            again = {"messages": [*first["messages"], m, {"role": "user", "content": "ALPHA: and now?"}], "max_tokens": 3000}
            self.post("/v1/chat/completions", again)
            gens = self.said("gen")
            prompts[turn] = gens[-1]["ids"]
            start = next(r["ids"] for r in gens if b"ALPHA" in bytes(x for x in r["ids"] if x < 256))
            same = os.path.commonprefix([start, gens[-1]["ids"]])
            self.assertGreater(len(same), len(start) - 12)           # (all but the opening of the thinking)
        self.assertEqual(prompts[0], prompts[1e-9])

    def test_stress(self):
        """8 clients that cancel, leave, and take turns, over an engine that refuses, drops and dies."""
        self.begin(0.004, delay=0.0004, refuse=7, slots=5, burst=4)
        bad, ends = [], []

        def user(i, name):
            r = random.Random(i)
            for k in range(12):
                if i == 0 and k in (3, 6, 9):
                    self.die.write_text("x")
                mode, c, out = r.choice(("run", "run", "cancel", "close")), threading.Event(), []
                if mode == "cancel":
                    threading.Timer(r.random() * 0.4, c.set).start()
                sampling = r.choice(({}, {"temperature": 0.5}, {"temperature": 0.5, "seed": 9}))
                run, leave = self.svc.run(self.engine.tok.encode(f"{i} {name}"), False, None, 3000, sampling, c), r.randint(1, 60)
                try:
                    for j, x in enumerate(run):
                        out.append(x)
                        if mode == "close" and j == leave:
                            run.close()
                            break
                except server.EngineDied:
                    ends.append("died")
                    continue
                text = self.text(out)
                if not LONG[name].startswith(text) or mode == "run" and text != LONG[name]:
                    bad.append((name, mode, sampling, text[-80:]))
                ends.append(mode)
        with mock.patch.object(server, "QUEUE_BEAT_S", 0.03), mock.patch.object(self.svc, "_note_death", lambda: None):
            threads = [threading.Thread(target=user, args=(i, n), daemon=True) for i, n in enumerate(LONG)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(600)
                self.assertFalse(t.is_alive())
        self.assertEqual(bad, [])
        self.assertEqual(len(ends), 96)
        self.assertIn("died", ends)
        rows = self.said("gen")
        self.assertTrue(any(r["held"] for r in rows) and any(r["again"] for r in rows))
        self.assertTrue(self.said("drop") and self.said("refused"))
        self.clean()


if __name__ == "__main__":
    unittest.main()
