"""A list in the answer that starts over again and again ("answer_loop_stop", off by default).

A list can turn into a loop: the same entries come again, in the same order, until max_tokens.  Seen from the reply this is a
block of lines written LOOP_COPIES times in a row, and nothing after it.  The number in front of an entry ("41. ") may go on
counting.  What repeats for a good reason is left alone, because a wrong stop costs the rest of an answer:
  - tables, code (fenced or indented), JSON, XML, CSV and lines that end like code never count, and end the block before them;
  - short lines (verdicts, one-word entries) do not count: the lines of a block are LOOP_LINE characters or more on average;
  - a numbered block has three or more different entries ("7. No problem found in this file." may come a hundred times).
The other loop is one line again and again with a line number that counts on: "src/a.c:1500 | not checked | CLOSED", then 1499,
1498, ...  STEP_LINES such lines in a row end the answer when nothing but numbers differs, each number moves by the same step
every time (or stays), and one that moves is a place in a file (path:123, path#L123, path(123)).  Other numbers that count
("Test 14 passed for ...", addresses, ports, years) never end it: a list that somebody asked for looks the same.  Neither do
line numbers in uneven steps: those are what real findings in one file look like.
Text without line ends is not judged ("loop_stop_repeats" looks at the tokens instead)."""
from __future__ import annotations

import re

LOOP_COPIES = 4          # so many copies in a row, the last one complete
LOOP_CHARS = 1500        # ... of so many characters together
LOOP_LINE = 20           # ... in lines of so many on average
STEP_LINES = 32          # one line whose line number counts on: so many in a row (real findings on 10-20 lines in a row do happen)
STEP_LETTERS = 30        # ... with so many letters
STEP_CHARS = 2000        # ... and not longer than this
LOOP_LINES = 1024        # the lines kept (a block has at most a quarter of them)
_NUMBER = re.compile(r"\A(?:[-*+]\s+)?(?:\*\*)?\d{1,6}[.):](?:\*\*)?\s+")
_CODE = re.compile(r"\t| {4}|[|{}\[\]\"<]")                    # how a line of a table, code, JSON or XML starts

_DIGITS = re.compile(r"\d+")
_PLACE = re.compile(r"\.(\w{1,10})(?::|#L|\()$")
_SOURCES = frozenset("c h cc cpp cxx hpp cs cu go java js jsx ts tsx kt php py rb rs swift sql sh bat ps1 lua vue html css xml yml "
                     "yaml json toml ini md txt".split())      # a file named without its folder


def _is_place(before: str) -> bool:
    """whether the number after `before` is a line number in a file (not a port: "://", or a name that is no source file)"""
    word = before.split()[-1] if before and not before[-1].isspace() else ""
    m = _PLACE.search(word)
    return bool(m) and "://" not in word and ("/" in word or "\\" in word or m[1].lower() in _SOURCES)


def _data(line: str) -> bool:
    return bool(_CODE.match(line)) or line.endswith((";", "{", "}", ",", "|", "]")) or "\t" in line or \
        ("," in line and ", " not in line) or line.count(";") > 1


class AnswerLoop:
    """feed(text) with the answer as it is written: (lines of the block, copies) once it loops, else None."""

    def __init__(self):
        self.part, self.fence, self.lines, self.numbered = "", "", [], []
        self.shape, self.numbers, self.steps, self.run = "", [], None, 0

    def feed(self, text: str):
        if "\n" not in text:
            self.part += text
            return None
        *whole, self.part = (self.part + text).split("\n")
        for line in whole:
            hit = self._line(line.rstrip())
            if hit:
                return hit
        return None

    def _line(self, line: str):
        mark = line.lstrip()[:3]
        if mark in ("```", "~~~") and self.fence in ("", mark):
            self.fence = "" if self.fence else mark
            self._forget()
            return None
        if self.fence or not line:
            return None
        if _data(line):
            self._forget()
            return None
        entry = _NUMBER.sub("", line.strip(), count=1)
        self.numbered.append(entry != line.strip())
        self.lines.append(entry)
        if len(self.lines) > LOOP_LINES:
            del self.lines[:LOOP_LINES // 4], self.numbered[:LOOP_LINES // 4]
        return self._look() or self._counts_on(entry)

    def _forget(self):
        self.lines, self.numbered = [], []
        self.shape, self.numbers, self.steps, self.run = "", [], None, 0

    def _counts_on(self, line: str):
        if len(line) > STEP_CHARS:
            self.shape, self.run = "", 0
            return None
        shape, numbers = _DIGITS.sub("#", line), [int(x) for x in _DIGITS.findall(line)]
        if self.run and shape == self.shape:
            steps = [b - a for a, b in zip(self.numbers, numbers)]
            self.run = self.run + 1 if steps == self.steps else 2
            self.steps = steps
        else:
            self.shape, self.steps, self.run = shape, None, 1
        self.numbers = numbers
        if self.run < STEP_LINES or not any(self.steps) or sum(map(str.isalpha, line)) < STEP_LETTERS:
            return None
        if any(step and _is_place(line[:m.start()]) for step, m in zip(self.steps, _DIGITS.finditer(line))):
            return 1, self.run
        return None

    def _look(self):
        rows = self.lines
        for k in range(1, len(rows) // LOOP_COPIES + 1):
            if rows[-1] != rows[-1 - k]:
                continue
            same = 0                                # how far back every line is the one k lines before it
            while same + k < len(rows) and rows[-1 - same] == rows[-1 - same - k]:
                same += 1
            n = same + k                            # the lines of the looping end
            if n < LOOP_COPIES * k:
                continue
            block = rows[-k:]
            chars = sum(map(len, block))
            if any(self.numbered[-n:]) and len(set(block)) < 3:
                return None                         # (a longer period holds the same few entries)
            if chars < LOOP_LINE * k or chars * (n // k) < LOOP_CHARS:
                return None
            return k, n // k
        return None
