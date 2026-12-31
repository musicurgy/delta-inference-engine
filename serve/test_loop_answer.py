"""1.0: a loop inside the thinking closes it and the model answers ("reasoning_loop_recovery": "answer"): CPU only.

    python -m unittest serve.test_loop_answer -v
"""
import json
import random
import threading
import unittest
from unittest import mock

import serve.server as server
from serve import test_turns
from serve.server import repeating_tail
from serve.test_turns import ANTHROPIC_TOOL, CALL, RESPONSES_TOOL, TOOLS, ask, plain

INTRO = "Let me see \u2014 the na\u00efve way first.\n"
PASSAGE = "Wait, the sum must be 12, so I check the third case \u00e9 again. "
LOOP = PASSAGE * 60                     # ~3,900 tokens of the byte tokenizer
SCRIPTS = {"ALPHA": INTRO + LOOP + "</think>\n\nAlpha: it is 12.",
           "BRAVO": INTRO + LOOP + "</think>\n\nI look at the file." + CALL,
           "CHARLIE": INTRO + "</think>\n\n" + LOOP,
           "DELTA": INTRO + "x" + "!" * 3000 + "</think>\n\nDelta is done.",
           "ECHO": INTRO + "".join(f"Case {i}: f({i}) = {i * i + 1}, which is odd so I go on.\n" for i in range(90)) +
           "</think>\n\nEcho is done."}
CHAT = "/v1/chat/completions"
THINKS = {"type": "enabled", "budget_tokens": 9000}


class Tail(unittest.TestCase):
    def test_what_counts(self):
        rng = random.Random(5)
        novel = [rng.randrange(50000) for _ in range(3000)]
        self.assertEqual(repeating_tail(novel, 512, 4), 0)
        self.assertEqual(repeating_tail([], 512, 4), 0)
        for p in (1, 7, 128, 500, 2000):
            block = novel[:p]
            need = max(512, 4 * p)
            many = novel[1000:1100] + block * (need // p + 1)
            self.assertEqual(repeating_tail(many, 512, 4), p)
            self.assertEqual(repeating_tail(many + block[:p // 3], 512, 4), p)          # a part of one more copy
            self.assertEqual(repeating_tail((block * (need // p + 1))[:need - 1], 512, 4), 0, p)    # one token too few
            self.assertEqual(repeating_tail(many + [-1], 512, 4), 0)                    # it left the loop

    def test_the_same_as_the_plain_definition(self):
        rng = random.Random(6)
        for _ in range(300):
            ids = [rng.randrange(2) for _ in range(rng.randrange(1, 30))] + [rng.randrange(3) for _ in range(3)] * rng.randrange(8)
            want = next((p for n in range(8, len(ids) + 1) for p in range(1, n // 3 + 1)
                         if ids[-n:][p:] == ids[-n:][:-p]), 0)
            self.assertEqual(repeating_tail(ids, 8, 3), want, ids)


class Base(test_turns.Base):
    def begin(self, mode="answer", turn_s=0):
        self.start(turn_s, scripts=SCRIPTS)
        self.svc.reasoning_loop_recovery = mode

    def chat(self, name, **more):
        d = json.loads(self.post(CHAT, ask(name, **{"max_tokens": 9000, **more})))
        return d["choices"][0], d

    def closed(self):
        return self.svc.history[-1]["reasoning_recoveries"]


class Answers(Base):
    def test_a_loop_is_closed_and_answered(self):
        self.begin()
        c, d = self.chat("ALPHA")
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("Alpha: it is 12.", "stop"))
        self.assertIn("time to give my answer", c["message"]["reasoning_content"])
        self.assertLess(d["usage"]["completion_tokens"], 1500)
        self.assertEqual((len(self.engine.legs), self.closed()), (2, 1))
        self.assertEqual(self.svc.history[-1]["reasoning_repeat_coverage"], 1.0)

    def test_off(self):
        self.begin(False)
        c, _ = self.chat("ALPHA")
        self.assertEqual(c["message"]["reasoning_content"].count(PASSAGE.strip()), 60)
        self.assertEqual((len(self.engine.legs), self.closed()), (1, 0))

    def test_one_token_over_and_over(self):
        self.begin()
        c, d = self.chat("DELTA")
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("Delta is done.", "stop"))
        self.assertLess(d["usage"]["completion_tokens"], 600)
        self.begin(False)                               # as before: the reply ends there without an answer
        c, _ = self.chat("DELTA")
        self.assertEqual((c["message"]["content"] or "", c["finish_reason"]), ("", "length"))

    def test_loop_stop_repeats_in_the_thinking(self):
        self.begin()
        self.svc.loop_stop_repeats = 4
        c, d = self.chat("ALPHA")
        self.assertEqual((c["message"]["content"], c["finish_reason"]), ("Alpha: it is 12.", "stop"))
        self.assertLess(d["usage"]["completion_tokens"], 500)

    def test_enumeration_is_left_alone(self):
        self.begin()
        self.assertEqual(self.chat("ECHO")[0]["message"]["content"], "Echo is done.")
        self.assertEqual((len(self.engine.legs), self.closed()), (1, 0))

    def test_a_loop_in_the_answer_stays_as_it_is(self):
        self.begin()
        c, _ = self.chat("CHARLIE")
        self.assertEqual(c["message"]["content"].strip(), LOOP.strip())
        self.assertEqual((len(self.engine.legs), self.closed()), (1, 0))

    def test_no_room_for_an_answer(self):
        self.begin()
        c, d = self.chat("ALPHA", max_tokens=1025, reasoning_budget_tokens=0)
        self.assertEqual((c["message"]["content"] or "", c["finish_reason"]), ("", "length"))
        self.assertLessEqual(d["usage"]["completion_tokens"], 1025)

    def test_it_closes_once(self):
        self.begin()
        real, calls = self.engine.generate, []

        def again(ids, max_new, sampling, cancel, **kw):         # the model goes on looping after the wrap-up
            calls.append(max_new)
            if len(calls) == 1:
                yield from real(ids, max_new, sampling, cancel, **kw)
            else:
                yield from (self.engine.tok.encode(LOOP) * 9)[:max_new]
        with mock.patch.object(self.engine, "generate", again):
            c, d = self.chat("ALPHA", max_tokens=6000)
        self.assertEqual((len(calls), c["finish_reason"], d["usage"]["completion_tokens"]), (2, "length", 6000))


class ThinkingOff(Base):
    def test_nothing_happens(self):
        self.begin()
        for path, body in ((CHAT, ask("CHARLIE", chat_template_kwargs={"enable_thinking": False})),):
            with mock.patch.object(server, "repeating_tail", side_effect=AssertionError("looked")):
                ids = self.engine.tok.encode("CHARLIE")
                out = list(self.svc.run(ids, False, None, 9000, {}, threading.Event()))
                self.assertEqual(out[-1][1]["finish"], "stop")
                self.post(path, body)
        self.assertEqual(self.closed(), 0)


class OwnBudget(Base):
    def test_a_budget_before_the_loop_is_seen(self):
        self.begin()
        c, _ = self.chat("ALPHA", reasoning_budget_tokens=300)
        self.assertEqual(c["message"]["content"], "Alpha: it is 12.")
        self.assertEqual((len(self.engine.legs), self.closed()), (2, 0))      # the budget's close, not counted as a loop

    def test_a_larger_budget_or_none(self):
        for budget in (3000, 0):
            self.begin()
            c, d = self.chat("ALPHA", reasoning_budget_tokens=budget)
            self.assertEqual(c["message"]["content"], "Alpha: it is 12.")
            self.assertEqual(c["message"]["reasoning_content"].count("time to give my answer"), 1)
            self.assertLess(d["usage"]["completion_tokens"], 1500)
            self.assertEqual((len(self.engine.legs), self.closed()), (2, 1))

    def test_a_budget_at_the_very_same_token(self):
        self.begin()
        for budget in range(1020, 1050, 3):
            c, _ = self.chat("ALPHA", reasoning_budget_tokens=budget)
            self.assertEqual(c["message"]["content"], "Alpha: it is 12.")
            self.assertEqual(c["message"]["reasoning_content"].count("time to give my answer"), 1)


class ToolCalls(Base):
    def test_a_call_after_the_close(self):
        self.begin()
        c, _ = self.chat("BRAVO", tools=TOOLS)
        self.assertEqual((c["finish_reason"], c["message"]["content"]), ("tool_calls", "I look at the file."))
        self.assertIn("\U0001f600.txt", json.loads(c["message"]["tool_calls"][0]["function"]["arguments"])["path"])
        self.assertEqual(self.closed(), 1)

    def test_a_forced_call_opens_right_after_it(self):
        self.begin()
        seen, real = [], self.engine.generate

        def note(ids, *a, **kw):
            seen.append(self.engine.tok.decode(ids))
            if len(seen) == 1:
                yield from real(ids, *a, **kw)
            else:
                yield from self.engine.tok.encode("\n<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>" + server.IM_END,
                                                  parse_special=True)
        with mock.patch.object(self.engine, "generate", note):
            c, _ = self.chat("BRAVO", tools=TOOLS, tool_choice={"type": "function", "function": {"name": "read_file"}})
        self.assertRegex(seen[1], r"time to give my answer\.\n</think>\n\n<tool_call>\n<function=read_file>$")
        self.assertEqual(json.loads(c["message"]["tool_calls"][0]["function"]["arguments"]), {"path": "a.txt"})


def requests(stream):
    more = {"stream": stream}
    return [(CHAT, ask("ALPHA", **{**more, "max_tokens": 9000})), (CHAT, ask("BRAVO", tools=TOOLS, **{**more, "max_tokens": 9000})),
            ("/v1/messages", ask("ALPHA", thinking=THINKS, **{**more, "max_tokens": 12000})),
            ("/v1/messages", ask("BRAVO", thinking=THINKS, tools=ANTHROPIC_TOOL, **{**more, "max_tokens": 12000})),
            ("/v1/responses", {"input": "ALPHA: go", "max_output_tokens": 9000, **more}),
            ("/v1/responses", {"input": "BRAVO: go", "tools": RESPONSES_TOOL, "max_output_tokens": 9000, **more})]


def answer(path, docs, stream):
    """The reply's text, put together from the pieces when it was streamed."""
    if path == CHAT:
        key = "delta" if stream else "message"
        return "".join(c[key].get("content") or "" for d in docs for c in d.get("choices", []))
    if path == "/v1/messages":
        if stream:
            return "".join(d["delta"]["text"] for d in docs if d.get("delta", {}).get("type") == "text_delta")
        return "".join(b["text"] for b in docs[0]["content"] if b["type"] == "text")
    if stream:
        return "".join(d["delta"] for d in docs if d["type"] == "response.output_text.delta")
    return "".join(c["text"] for o in docs[0]["output"] if o["type"] == "message" for c in o["content"])


class EveryApi(Base):
    def test_streamed_and_not(self):
        for stream in (False, True):
            self.begin()
            for path, body in requests(stream):
                self.engine.legs.clear()
                docs = plain(self.post(path, body))
                with self.subTest(path=path, stream=stream):
                    self.assertEqual((len(self.engine.legs), self.closed()), (2, 1))
                    text = answer(path, docs, stream)
                    self.assertEqual(text, "I look at the file." if "tools" in body else "Alpha: it is 12.")
                    self.assertEqual("read_file" in json.dumps(docs), "tools" in body)
                    whole = json.dumps(docs)
                    self.assertNotIn("</think>", whole)
                    for cut in ('"finish_reason": "length"', '"stop_reason": "max_tokens"', '"status": "incomplete"'):
                        self.assertNotIn(cut, whole)


class Paused(Base):
    """Turn-taking pauses a reply after any token: before, in and after the loop, and it ends as it does alone."""

    def test_the_same_answers_in_turns(self):
        for stream in (False, True):
            self.begin()
            todo = requests(stream)[::2]
            alone = [plain(self.post(*j)) for j in todo]
            self.engine.legs.clear()
            self.svc.turn_s = 1e-9
            over = self.svc._turn_over
            self.svc._turn_over = lambda s, prompt, wrote, *a: wrote >= 37 and over(s, prompt, wrote, *a)
            got = self.together(todo)
            for job, a, g in zip(todo, alone, got):
                self.assertEqual(plain(g), a, job)
            self.assertGreater(len(self.legs("ALPHA")), 60, "the answers did not take turns")
            self.assertEqual([h["reasoning_recoveries"] for h in list(self.svc.history)[-3:]], [1, 1, 1])


class Setting(unittest.TestCase):
    def test_the_values(self):
        with mock.patch("builtins.print") as say:
            self.assertEqual([server.loop_recovery("answer"), server.loop_recovery("answer", works=False)], ["answer"] * 2)
            say.assert_not_called()
        with self.assertRaises(SystemExit):
            server.loop_recovery("close")


if __name__ == "__main__":
    unittest.main()
