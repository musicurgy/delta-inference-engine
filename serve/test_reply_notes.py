"""1.0: what a reply says about itself: a thinking budget that was cut (strata_thinking_budget) and a list in the answer that
starts over (strata_answer_loop, "answer_loop_stop", off by default).  CPU only, mock engine.

    python -m unittest serve.test_reply_notes -v
"""
import json
import random
import unittest
import urllib.error
from unittest import mock

import serve.server as server
from serve import test_turns
from serve.answer_loop import AnswerLoop
from serve.test_turns import THINK, ask

PATHS = [f"src/modules/area{i % 5}/handlers/file_{i}.php" for i in range(12)]
NUMBERED = "".join(f"{n + 1}. {PATHS[n % 12]}\n" for n in range(120))
SCRIPTS = {"ALPHA": THINK + "</think>\n\nThe ranking:\n\n" + NUMBERED,
           "CHARLIE": THINK + "</think>\n\n" + "".join(
               f"NOTE | src/net/socket.c:{1500 - n} | the return value is not checked here | CLOSED\n"
               for n in range(100)),
           "BRAVO": THINK * 30 + "</think>\n\nBravo is done."}
CHAT, MESSAGES, RESPONSES, OLLAMA = "/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/chat"
ASKED, ROOM = 1200, 1000            # applied: 500


def looked(text, step=5):
    g = AnswerLoop()
    for i in range(0, len(text), step):
        hit = g.feed(text[i:i + step])
        if hit:
            return hit
    return None


class Lists(unittest.TestCase):
    def test_a_list_that_starts_over(self):
        self.assertEqual(looked("The ranking:\n\n" + NUMBERED), (12, 4))
        for form in ("{}\n", "- `{}`\n", "- **{}**\n\n", "* {}: it handles uploads, so look here first\r\n"):
            for step in (1, 7, 5000):
                hit = looked("".join(form.format(PATHS[n % 12]) for n in range(300)), step)
                self.assertEqual((hit[0], hit[1] >= 4), (12, True), form)
        self.assertEqual(looked("".join(f"- {PATHS[0]}\n" for _ in range(200)))[0], 1)
        many = [f"src/some/longer/path/file_{i}.c" for i in range(100)]      # a block of 100 entries, far over 256 tokens
        self.assertEqual(looked("".join(f"{n + 1}) {many[n % 100]}\n" for n in range(500))), (100, 4))

    def test_not_before_the_fourth_copy(self):
        self.assertIsNone(looked("".join(f"{n + 1}. {PATHS[n % 12]}\n" for n in range(47))))
        self.assertIsNone(looked("".join(f"- {PATHS[n % 12]}\n" for n in range(36)) + "Done.\n" + "".join(f"- {p}\n" for p in PATHS)))

    def test_repetition_with_a_reason(self):
        rng = random.Random(3)
        fine = {
            "verdicts": "".join(f"N{n} {'TFU'[n % 3]} N {21 + n}\n" for n in range(900)),
            "the same verdict": "".join(f"N{n} T N 21\n" for n in range(900)),
            "verdicts without an id": "T N 21\n" * 900,
            "numbered verdicts": "".join(f"{n}. T N 21\n" for n in range(900)),
            "the same finding": "".join(f"{n}. No problem found in this file.\n" for n in range(900)),
            "two findings in turn": "".join(f"{n}. {('No problem found in this file.', 'This one needs a second look.')[n % 2]}\n" for n in range(900)),
            "a table": "| file | result |\n|---|---|\n" + "| src/app/controller.php | no problem found |\n" * 200,
            "a fence": "```\n" + "call_the_same_function_again()\n" * 200 + "```\n",
            "a list in a fence": "~~~text\n" + NUMBERED + "~~~\n",
            "code without a fence": "    total = total + step_size\n" * 200 + "do_the_same_thing_again(x);\n" * 200,
            "JSON": "[\n" + '  {"file": "src/app/controller.php", "ok": true},\n' * 200 + "]\n",
            "JSON lines": '{"file": "src/app/controller.php", "ok": true}\n' * 200,
            "JSON over lines": '{\n  "rows": [\n' + '    {\n      "file": "src/app/controller.php",\n      "ok": true\n    },\n' * 200,
            "CSV": "src/app/controller.php,0,0,0,true\n" * 200,
            "tabs": "src/app/controller.php\t0\ttrue\n" * 200,
            "XML": "<file name='src/app/controller.php' ok='yes'/>\n" * 200,
            "a refrain": "".join("This is the refrain, sung again and again.\n" * 2 + f"And this is verse number {n}, a new one.\n" for n in range(100)),
            "a list in a new order": "".join(f"- {rng.choice(PATHS)}\n" for _ in range(900)),
            "the same steps for other files": "".join(f"### File {n}\nOpen the file and read it once.\nCheck every input it takes.\n" for n in range(200))}
        for name, text in fine.items():
            with self.subTest(name):
                self.assertIsNone(looked(text))

    COUNTS_DOWN = ("NOTE | src/net/socket.c:{} | the return value of the call is not checked here"
                   " | comment | CLOSED\n")

    def test_one_line_whose_line_number_counts_on(self):
        for step in (1, 7, 5000):
            hit = looked("".join(self.COUNTS_DOWN.format(1500 - n) for n in range(500)), step)
            self.assertEqual((hit[0], hit[1]), (1, 32))
        for form in ("{0}. " + self.COUNTS_DOWN.replace("{}", "{1}"),                   # its own number in front counts too
                     "- `src/net/socket.c:{1}`: the return value is not checked here\n",
                     "- the return value is not checked in socket.c:{1}, so an error is lost\n\n",
                     "Finding {0} | src\\net\\socket.cpp({1}) | the return value is not checked\n",
                     "* src/net/socket.c#L{1} the return value is not checked here\n",
                     "src/net/socket.c:{1}-{2} the return value is not checked here\n"):
            for way in (1, -1, 2):
                text = "".join(form.format(n + 1, 2000 + way * n, 2003 + way * n) for n in range(200))
                self.assertEqual(looked(text), (1, 32), form)

    def test_31_lines_or_an_uneven_step_go_on(self):
        self.assertIsNone(looked("".join(self.COUNTS_DOWN.format(1500 - n) for n in range(31)) + "Done with this file.\n"))
        rng, at, uneven, pairs = random.Random(5), 100, [], []
        for n in range(900):
            at += rng.randint(1, 9)
            uneven.append(at)
            pairs.append(100 + 10 * (n // 2) + n % 2)
        for lines in (uneven, pairs):
            self.assertIsNone(looked("".join(self.COUNTS_DOWN.format(x) for x in lines)))
        run = "".join(self.COUNTS_DOWN.format(1500 - n) for n in range(20))
        self.assertIsNone(looked(run + "| a | b |\n" + run))
        self.assertIsNone(looked(run + run.replace("CLOSED", "OPENED")))

    def test_only_the_number_in_front_may_differ(self):
        """The same three findings at other places in the files are findings, not copies."""
        texts = ("the return value is not checked here", "the buffer is freed twice on this path", "the length is taken from the client")
        rng = random.Random(4)
        for form in ("src/net/socket.c:{}: {}\n", "- src/net/socket.c ({}) {}\n"):
            self.assertIsNone(looked("".join(form.format(rng.randint(1, 5000), texts[n % 3]) for n in range(300))))

    def test_lists_that_count_for_a_reason(self):
        rng = random.Random(9)
        fine = {
            "tests": "".join(f"Test {n} passed for module UserController with all checks\n" for n in range(1, 900)),
            "a countdown": "".join(f"{n} bottles of beer on the wall, {n} bottles of beer. Take one down, {n - 1} are left.\n" for n in range(900, 0, -1)),
            "addresses": "".join(f"The printer in room {100 + n} has the address 10.0.0.{n}\n" for n in range(1, 255)),
            "ports": "".join(f"The test server listens on api.example.com:{8000 + n} for this client\n" for n in range(300)),
            "addresses with ports": "".join(f"The test server listens on https://example.com/x.php:{8000 + n} for this client\n" for n in range(300)),
            "pages": "".join(f"https://example.com/archive/page/{n} has the older articles of the magazine\n" for n in range(300)),
            "files": "".join(f"The chapter is in the file book/chapter{n}.md and was read twice\n" for n in range(300)),
            "years": "".join(f"In {n} the museum was open to visitors for the whole year\n" for n in range(1700, 2000)),
            "a changelog": "".join(f"- Version 2.{n}.0: small fixes and better translations for the settings page\n" for n in range(300, 0, -1)),
            "a log": "".join(f"2026-12-27 10:{n // 60 % 60:02}:{n % 60:02} INFO worker.py:88 the job was finished without an error\n" for n in range(900)),
            "retries": "".join(f"ERROR src/app/worker.py:88 the server did not answer, attempt {n} of 500\n" for n in range(1, 500)),
            "a table": "".join(f"| src/app/worker.py:{n} | the return value is not checked here | open |\n" for n in range(300)),
            "generated JSON": "".join(f'{{"file": "src/app/worker.py:{n}", "text": "the return value is not checked"}},\n' for n in range(300)),
            "generated CSV": "".join(f"src/app/worker.py:{n},the return value is not checked,open\n" for n in range(300)),
            "SQL": "".join(f"INSERT INTO places VALUES ('src/app/worker.py:{n}', 'the return value is not checked');\n" for n in range(300)),
            "compiler output in a fence": "```\n" + "".join(f"src/gen/table.c:{n}: warning: conversion loses precision\n" for n in range(300)) + "```\n",
            "short lines": "".join(f"src/a.php:{n} T\n" for n in range(900)),
            "real findings": "".join(f"src/app/view.php:{n}: the value is printed without escaping it first\n" for n in sorted(rng.sample(range(2000), 300)))}
        for name, text in fine.items():
            with self.subTest(name):
                self.assertIsNone(looked(text))
        looked(("a line with many letters and one number " + "7" * 9000 + "\n") * 40)      # (int() refuses so many digits)

    def test_a_table_between_two_lists_ends_the_count(self):
        three = "".join(f"- {PATHS[n % 12]}\n" for n in range(36))
        self.assertIsNone(looked(three + "| a | b |\n" + three))


class Base(test_turns.Base):
    def setUp(self):
        self.start(0, scripts=SCRIPTS)

    def last(self, path, body, key):
        """(the whole reply's note, the stream's): the last chunk, message_delta or response.completed that has it."""
        whole = json.loads(self.post(path, {**body, "stream": False}))
        raw = self.post(path, {**body, "stream": True})
        found = []
        for line in raw.splitlines():
            line = line[5:].strip() if line.startswith("data:") else line
            if line.startswith("{"):
                x = json.loads(line)
                x = x.get("response") if isinstance(x.get("response"), dict) else x
                if x.get(key):
                    found.append(x[key])
        self.assertLessEqual(len(found), 1)
        return whole.get(key), (found or [None])[0]


def body(path, name, room, **more):
    text = f"{name}: say something"
    if path == RESPONSES:
        return {"input": text, "max_output_tokens": room, **more}
    if path == OLLAMA:
        return {"messages": [{"role": "user", "content": text}], "options": {"num_predict": room}, **more}
    return {"messages": [{"role": "user", "content": text}], "max_tokens": room, **more,
            **({"thinking": {"type": "enabled", "budget_tokens": 9000}} if path == MESSAGES else {})}


class Budget(Base):
    KEY = "strata_thinking_budget"

    def test_a_cut_budget_is_reported(self):
        for path in (CHAT, MESSAGES, RESPONSES):
            with self.subTest(path):
                for note in self.last(path, body(path, "BRAVO", ROOM, reasoning_budget_tokens=ASKED), self.KEY):
                    self.assertEqual((note["asked"], note["applied"]), (ASKED, 500))
                    self.assertIn("1712", note["reason"])

    def test_other_names_and_usage_apart(self):
        for more in ({"thinking_token_budget": ASKED}, {"thinking_budget": ASKED}, {"reasoning_budget": ASKED},
                     {"reasoning_budget_tokens": ASKED, "stream_options": {"include_usage": True}}):
            with self.subTest(more):
                whole, streamed = self.last(CHAT, body(CHAT, "BRAVO", ROOM, **more), self.KEY)
                self.assertEqual((whole["applied"], streamed["applied"]), (500, 500))

    def test_nothing_to_say(self):
        quiet = [{}, {"reasoning_budget_tokens": 400}, {"reasoning_budget_tokens": 500}, {"reasoning_budget_tokens": 0}, {"reasoning_budget": -1},
                 {"reasoning_budget_tokens": ASKED, "reasoning_effort": "none"}]
        for svc_budget in (0, 32768):                   # the config's own budget is not the client's
            self.svc.reasoning_budget_tokens = svc_budget
            for more in quiet:
                with self.subTest(more, config=svc_budget):
                    self.assertEqual(self.last(CHAT, body(CHAT, "BRAVO", ROOM, **more), self.KEY), (None, None))

    def test_the_room_it_names_is_enough(self):
        for asked in (1, 100, 511, 512, 513, 1000, 1535, 1536, 1537, 6001, 8192, 32768):
            need = int(server.budget_note({"reasoning_budget_tokens": asked}, asked, 0, 1)["reason"].rsplit(" ", 1)[1])
            reserve = min(max(server.ANSWER_RESERVE_MIN, need // 4), need // 2)
            self.assertLessEqual(asked, need - reserve, asked)


class Loop(Base):
    KEY = "strata_answer_loop"

    def test_off_nothing_changes(self):
        d = json.loads(self.post(CHAT, ask("ALPHA", max_tokens=9000)))
        self.assertTrue(d["choices"][0]["message"]["content"].endswith(NUMBERED.strip()) or
                        d["choices"][0]["message"]["content"].endswith(NUMBERED))
        self.assertEqual((d["choices"][0]["finish_reason"], self.KEY in d), ("stop", False))
        with mock.patch.object(server, "AnswerLoop", side_effect=AssertionError("looked at")):
            self.post(CHAT, ask("ALPHA", max_tokens=9000))

    def test_on_in_the_request(self):
        for path in (CHAT, MESSAGES, RESPONSES):
            with self.subTest(path):
                for note in self.last(path, body(path, "ALPHA", 9000, answer_loop_stop=True), self.KEY):
                    self.assertEqual(note, {"lines": 12, "copies": 4})
        d = json.loads(self.post(CHAT, ask("ALPHA", max_tokens=9000, answer_loop_stop=True)))
        c = d["choices"][0]
        self.assertEqual(c["finish_reason"], "length")
        self.assertIn("48. " + PATHS[11], c["message"]["content"])
        self.assertNotIn("50. ", c["message"]["content"])
        self.assertIn("Let me think", c["message"]["reasoning_content"])

    def test_a_line_number_that_counts_down(self):
        for on, end, last in ((True, "length", 1469), (False, "stop", 1401)):
            d = json.loads(self.post(CHAT, ask("CHARLIE", max_tokens=20000, answer_loop_stop=on)))
            self.assertEqual(d["choices"][0]["finish_reason"], end)
            self.assertEqual(d.get(self.KEY), {"lines": 1, "copies": 32} if on else None)
            self.assertIn(f"socket.c:{last} ", d["choices"][0]["message"]["content"])
            self.assertEqual(f"socket.c:{1461} " in d["choices"][0]["message"]["content"], not on)

    def test_the_config_and_a_request_that_says_no(self):
        self.svc.answer_loop_stop = True
        for path in (CHAT, OLLAMA):
            self.assertEqual([bool(x) for x in self.last(path, body(path, "ALPHA", 9000), self.KEY)], [True, True], path)
        self.assertEqual(self.last(CHAT, body(CHAT, "ALPHA", 9000, answer_loop_stop=False), self.KEY), (None, None))
        self.assertEqual(self.last(CHAT, body(CHAT, "BRAVO", 9000), self.KEY), (None, None))

    def test_a_bad_value_is_a_400(self):
        for path in (CHAT, MESSAGES, RESPONSES):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.post(path, body(path, "ALPHA", 9000, answer_loop_stop="yes"))
            with e.exception as err:
                self.assertEqual(err.code, 400, path)


if __name__ == "__main__":
    unittest.main()
