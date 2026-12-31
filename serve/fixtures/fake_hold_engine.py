"""A stand-in for ds41_generate's serve loop, close to its pause and resume (GEN key hold=<id>, "STOP hold", DROP, HELD) and
to its conversation cache, for test_turn_hold.py.  Not a model: it writes prepared texts, chosen by the word in the prompt,
or numbers drawn from its random generator for a prompt that ends with "DRAWS:".

    python fake_hold_engine.py --serve --script FILE [--hold 0] [--delay S] [--burst N] [--refuse K] [--slots N]
                               [--full N] [--log FILE] [--die FILE] [--together N]
"""
import json
import os
import queue
import random
import sys
import threading
import time

A = sys.argv[1:]


def opt(name, default):
    return type(default)(A[A.index(name) + 1]) if name in A else default


TEXTS = {k: list(v.encode()) for k, v in json.load(open(opt("--script", ""), encoding="utf-8")).items()}
HOLD, DELAY, BURST = opt("--hold", 1), opt("--delay", 0.0), opt("--burst", 3)
REFUSE, SLOTS, LOG, DIE = opt("--refuse", 0), opt("--slots", 16), opt("--log", ""), opt("--die", "")
FULL = opt("--full", 0)                          # the context is full after this many tokens of an answer
END, CLOSE = 257, list(b"</think>\n\n")
lines: queue.Queue = queue.Queue()
stopped = []                                     # the STOP lines nobody has taken yet, in the queue's order


def say(text):
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def note(**what):
    if LOG:
        with open(LOG, "a") as f:
            f.write(json.dumps(what) + "\n")


def reader():
    for line in sys.stdin:
        with lines.mutex:
            lines.queue.append(line.strip())
            lines.not_empty.notify()
    os._exit(0)


def stop_pending():
    """The first STOP in the queue, wherever it stands, as the engine looks for it."""
    with lines.mutex:
        for i, x in enumerate(lines.queue):
            if x in ("STOP", "STOP hold"):
                del lines.queue[i]
                return x
    return None


def rest_of(ids):
    """The prepared text after what the prompt already holds of it."""
    s = bytes(x if x < 256 else 1 for x in ids)
    name = max(TEXTS, key=lambda k: s.rfind(k.encode()))
    text = TEXTS[name] + [END]
    after = ids[s.rfind(name.encode()):]
    done = next(n for n in range(min(len(text), len(after)), -1, -1) if after[len(after) - n:] == text[:n])
    if not done and CLOSE[0] in text:            # the thinking was closed early: the answer
        end = bytes(CLOSE)
        at, start = bytes(x if x < 256 else 1 for x in after).rfind(end), bytes(text[:-1]).find(end)
        if at >= 0 and start >= 0:
            answer = text[start + len(end):]
            return name, answer[len(after) - at - len(end):]
    return name, text[done:]


holds, prompts, hold_done, stops = {}, [], None, 0        # holds: id -> a dict, the oldest first


def trim():
    while len(holds) > SLOTS:
        holds.pop(next(iter(holds)))


threading.Thread(target=reader, daemon=True).start()
say("INFO ctx=65536 experts_vram=1" + (f" hold={HOLD}" if HOLD >= 0 else "") + (f" together={opt('--together', 0)}" if opt("--together", 0) else ""))
say("READY 65536 stop")
while True:
    line = lines.get()
    if line == "QUIT":
        break
    if line == "STOP" or not line:
        continue
    if HOLD != 1 and ("hold" in line or line.startswith("DROP")):
        note(violation=line[:60])
        say("ERR unsupported command")
        continue
    if line == "STOP hold":                       # after the answer's end
        if hold_done:
            holds[hold_done["id"]] = hold_done
            hold_done = None
            trim()
        continue
    if line.startswith("DROP "):
        note(drop=int(line[5:]), had=int(line[5:]) in holds)
        holds.pop(int(line[5:]), None)
        continue
    if not line.startswith("GEN "):
        say("ERR unsupported command")
        continue
    if DIE and os.path.exists(DIE):               # the test asks for a crash
        while os.path.exists(DIE):                # (Windows refuses while the test still writes it)
            try:
                os.unlink(DIE)
            except PermissionError:
                time.sleep(0.005)
        os._exit(3)
    hold_done, words = None, line.split()
    most, ids = int(words[1]), [int(x) for x in words[-1].split(",")]
    keys = dict(w.split("=", 1) for w in words[2:-1])
    extra = [[int(x) for x in p.split(",")] for p in keys.pop("with", "").split(";") if p]    # STRATA_READ_TOGETHER
    if extra:
        note(**({"with": extra, "ids": ids} if len(extra) < opt("--together", 0) else {"violation": "with="}))
        prompts = [*prompts, *extra][-SLOTS:]
    hid, seed = int(keys.pop("hold", 0)), int(keys.pop("seed", 0))
    h = holds.pop(hid, None) if hid else None
    why = None
    if h:
        n = len(h["full"]) - len(ids)
        if len(ids) < h["prompt"] or n < 0 or h["full"][:len(ids)] != ids:
            why = "other tokens"
        elif n > most if h["finish"] else n >= most:
            why = "its token limit is already reached"
        elif h["keys"] != keys:
            why = "other sampling settings"
    again = h["full"][len(ids):] if h and not why else []
    note(gen=len(ids), hold=hid, seed=seed, held=bool(h) and not why, why=why, again=len(again), ids=ids, max=most)
    if h and not why and h["finish"]:
        say(f"RESUME {len(ids)}")
        for t in again:
            say(f"T {t}")
        say(f"DONE {len(again)} {len(ids)} 0.0 0.0 {h['finish']} 0 0 {len(ids)} 0 0 0 0 0 0")
        hold_done = h
        continue
    if h and not why:                             # exactly where it was
        rng, name, text, reused, at = h["rng"], h["name"], h["text"], len(ids), h["prompt_end"]
    else:                                         # an ordinary request
        rng, at = random.Random(seed or 1), ids
        name, text = ("DRAWS", None) if b"DRAWS:" in bytes(x if x < 256 else 1 for x in ids) else rest_of(ids)
        reused = max((len(p) for p in prompts if ids[:len(p)] == p), default=0)
    if at not in prompts:
        prompts = [*prompts, at][-SLOTS:]
    if reused:
        say(f"RESUME {reused}")
    sent, finish, held = [], "length", None
    for t in again:
        say(f"T {t}")
        sent.append(t)
    while (len(sent) < most or most <= 0) and not (FULL and len(ids) + len(sent) >= len(at) + FULL):
        if len(sent) % BURST == 0:                # a pass: several tokens, then a look at the queue
            what = stop_pending()
            if what:
                finish = "cancel"
                held = what == "STOP hold" and hid
                break
            if DELAY:
                time.sleep(DELAY)
        if text is None:
            t = 48 + rng.randrange(10)
        else:
            t, text = text[0], text[1:]
        say(f"T {t}")
        sent.append(t)
        if t == END:
            finish = "stop"
            break
    state = dict(id=hid, full=ids + sent, prompt=len(ids), finish=None if finish == "cancel" else finish, keys=keys, rng=rng,
                 name=name, text=text, prompt_end=at)
    if held:
        stops += 1
        if not REFUSE or stops % REFUSE:
            holds[hid] = state
            trim()
            if hid in holds:
                say(f"HELD {hid} {len(ids) + len(sent)}")
        else:
            note(refused=hid)
    elif hid and finish != "cancel":
        hold_done = state
    say(f"DONE {len(sent)} {len(ids)} {0.0 if reused == len(ids) else 5.0} {float(len(sent))} {finish} 0 0 {reused} 0 0 0 0 0 {len(ids) - reused}")
