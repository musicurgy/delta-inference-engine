#!/usr/bin/env python3
"""Tests for serve_ds41.py (CPU, seconds).  Run under Strata's venv:
  /home/mal/AI/Strata/.venv/bin/python tools/v41/serve/test_serve_ds41.py [TOKENIZER_DIR]
TOKENIZER_DIR (export_tokenizer.py's output) enables the tokenizer and the HTTP tests (server --engine mock)."""
import contextlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import time
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import serve_ds41 as D  # noqa: E402  (patches the server's modules)

E, F = D.E, D.F
FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  " + str(detail)[:300]))
    if not ok:
        FAILS.append(name)


TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "integer"}},
                         "required": ["path"]}}}]
FLAT = [t["function"] for t in TOOLS]   # as the server hands them to the parser (a wrapped tool has no "name": f096)


def t_template():
    T = D.Ds41Template()
    chats = [
        [{"role": "user", "content": "hi"}],
        [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"},
         {"role": "assistant", "content": "hello", "reasoning_content": "greet"}, {"role": "user", "content": "again"}],
        [{"role": "user", "content": "read a.txt"},
         {"role": "assistant", "content": "", "reasoning_content": "use the tool",
          "tool_calls": [{"id": "c1", "type": "function",
                          "function": {"name": "read_file", "arguments": json.dumps({"path": "a.txt", "lines": 3})}}]},
         {"role": "tool", "tool_call_id": "c1", "content": "AAA"}],
    ]
    for i, msgs in enumerate(chats):
        tools = TOOLS if i == 2 else None
        for mode, kw in (("thinking", {}), ("chat", {"enable_thinking": False})):
            ref_msgs = [dict(m) for m in msgs]
            if tools:
                ref_msgs.insert(0, {"role": "system", "content": "", "tools": tools})
            ref = E.encode_messages(ref_msgs, thinking_mode=mode)
            got = T.render(msgs, tools=tools, **kw)
            if tools:   # the server's flat tool format must render the same
                flat = T.render(msgs, tools=[t["function"] for t in tools], **kw)
                check(f"template chat{i} {mode} flat tools == OpenAI tools", flat == got)
            check(f"template chat{i} {mode} == encode_messages", got == ref, (got[-200:], ref[-200:]))
            hist = T.render(msgs, tools=tools, add_generation_prompt=False, **kw)
            check(f"template chat{i} {mode} no-gen is a prefix", got.startswith(hist) and len(hist) < len(got))
    # content parts, effort
    got = T.render([{"role": "user", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}])
    # 11-15 sweep: text parts are joined with a blank line, as DeepSeek's encoder joins a list's text items
    check("template content parts joined", got == E.encode_messages([{"role": "user", "content": "x\n\ny"}], "thinking"))
    for eff, n in (("max", 100), (30, 30), ("low", 50), ("high", 75), ("xhigh", 75)):
        got = T.render([{"role": "user", "content": "q"}], reasoning_effort=eff)
        check(f"effort {eff!r} -> {n}", f"Reasoning Effort: {n} " in got, got[:120])
    got = T.render([{"role": "user", "content": "q"}])
    check("effort default -> 75", "Reasoning Effort: 75 " in got)


def t_prompt_disk():
    """STRATA_PROMPT_DISK: the requests carry sys_end= exactly when the engine keeps the blocks (ds41_generate.cpp's sh_on)."""
    f = D.prompt_disk_needs_sys_end
    with tempfile.TemporaryDirectory() as d:   # the launcher's defaults arrive in the config's "env"
        p = os.path.join(d, "c.json")
        with open(p, "w", encoding="utf-8") as h:
            json.dump({"env": {"STRATA_COMMON_START": 3}}, h)
        check("the config's env is read as the engine sees it",
              [D.engine_env(a, {"STRATA_COMMON_START": "1", "X": "y"}) for a in (["--config", p], ["--config"], [])] ==
              [{"STRATA_COMMON_START": v, "X": "y"} for v in ("3", "1", "1")])
    pd, sp = "STRATA_PROMPT_DISK", "STRATA_SHARED_PREFIX"
    for env, want in (({}, False), ({pd: ""}, False), ({pd: ' "" '}, False), ({sp: "1"}, False), ({pd: "D:/p"}, True),
                      ({pd: "D:/p", sp: ""}, True), ({pd: "D:/p", sp: "1"}, True), ({pd: "D:/p", sp: "0"}, False)):
        check(f"prompt disk {env}", f(["x"], env) is want)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.json"
        for cfg, env, want in (({"env": {pd: "D:/p"}}, {}, True), ({"env": {pd: ""}}, {pd: "D:/p"}, False), ({}, {pd: "D:/p"}, True),
                               ({"env": {sp: "0"}}, {pd: "D:/p", sp: "1"}, False), ({"env": None}, {}, False), ([], {}, False)):
            p.write_text(json.dumps(cfg), encoding="utf-8")
            check(f"prompt disk config {cfg} {env}", f(["x", "--config", str(p)], env) is want)
        check("prompt disk: no config file", f(["x", "--config", str(p) + "x"], {pd: "D:/p"}) is True)
        check("prompt disk: --config without a value", f(["x", "--config"], {}) is False)
    check("off by default", os.environ.get(pd) or os.environ.get(sp) or D.S.SHARED_PREFIX is False)


def t_prefill():
    """A conversation ending with an assistant message is continued (Anthropic prefill, DeepSeek's trailing assistant):
    the prompt ends with that text, not with <｜end▁of▁sentence｜>; earlier assistant turns keep their end token."""
    T = D.Ds41Template()
    eos = E.eos_token
    for kw in ({}, {"enable_thinking": False}):
        p = T.render([{"role": "user", "content": "Write a haiku."}, {"role": "assistant", "content": "Autumn wind"}], **kw)
        check(f"prefill continues the last assistant message {kw}", p.endswith("Autumn wind") and not p.endswith(eos),
              repr(p[-40:]))
        p = T.render([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                      {"role": "user", "content": "c"}], **kw)
        check(f"earlier assistant turns still end with the end token {kw}", ("b" + eos) in p, repr(p[-60:]))
    check("effort 'ultra' is DeepSeek's top level", D.effort_kwargs("ultra") == {"reasoning_effort": 100})


def t_system_only():
    """vLLM #77450: a request whose only turn is a system (or developer) message ends with the assistant marker, as after
    a user's; so does a leading system message that an assistant message follows.  A finished history has no marker."""
    T, A = D.Ds41Template(), E.ASSISTANT_SP_TOKEN
    hi, sys_ = {"role": "user", "content": "hi"}, {"role": "system", "content": "You are X. Say hi."}
    for kw, tag in (({}, E.thinking_start_token), ({"enable_thinking": False}, E.thinking_end_token)):
        for role in ("system", "developer"):
            for tools in (None, TOOLS):
                msgs, flat, more = F.openai_to_messages({"messages": [{**sys_, "role": role}], "tools": tools or []})
                p = T.render(msgs, tools=flat, **{**more, **kw})
                hist = T.render(msgs, tools=flat, add_generation_prompt=False, **{**more, **kw})
                name = f"{role} only{', tools' if tools else ''} {kw}"
                check(f"{name}: the assistant's turn starts", p == hist + A + tag and p.count(A) == 1 and
                      "You are X. Say hi." in hist, p[-80:])
                check(f"{name}: the marker is a token", p.special_spans[-2:] == (
                    (len(hist), len(hist + A)), (len(hist + A), len(p))), p.special_spans[-3:])
        # the assistant's text (its thinking included) stands after the marker, as after a user turn
        user = T.render([hi, {"role": "assistant", "content": "Hello.", "reasoning_content": "hmm"}], **kw)
        turn = user[user.index("hi" + A) + 2:]
        for gen in (True, False):
            p = T.render([sys_, {"role": "assistant", "content": "Hello.", "reasoning_content": "hmm"}],
                         add_generation_prompt=gen, **kw)
            check(f"system, then assistant {kw} gen={gen}", p.endswith("Say hi." + (turn if gen else turn + E.eos_token)), p[-90:])
        p = T.render([sys_, {"role": "assistant", "content": "Hello."}, hi], **kw)
        check(f"system, assistant, user {kw}", p.endswith(
            "Say hi." + A + E.thinking_end_token + "Hello." + E.eos_token + E.USER_SP_TOKEN + "hi" + A + tag), p[-120:])
        spans = [p[a:b] for a, b in p.special_spans]
        check(f"system, assistant, user {kw}: every tag is a token", spans == [
            E.bos_token, E.SYSTEM_SP_TOKEN, A, E.thinking_end_token, E.eos_token, E.USER_SP_TOKEN, A, tag], spans)
    check("no message at all: as before", T.render([], tools=None) == E.bos_token and
          not T.render([], tools=TOOLS).endswith(D.GEN_SUFFIXES))


def t_empty_turns():
    """A stopped or failed answer (an assistant turn without text or calls, not the last message) is not in the prompt,
    unless the prompt shows its thinking (with tools: every turn's; else those after the last user message)."""
    T = D.Ds41Template()
    hi, again = {"role": "user", "content": "hi"}, {"role": "user", "content": "again"}
    call = [{"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {
            "name": "read_file", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c", "content": "AAA"}]
    for kw in ({}, {"enable_thinking": False}):
        for empty in ({"content": ""}, {"content": None}, {"content": " \n"}, {"content": []},
                      {"content": "", "reasoning_content": "hmm"}, {"content": "", "tool_calls": []}):
            stopped = {"role": "assistant", **empty}
            for tools, head in ((None, [hi]), (TOOLS, [hi, *call])):
                got, want = (T.render(m, tools=tools, **kw) for m in ([*head, stopped, again], [*head, again]))
                if tools and not kw and empty.get("reasoning_content"):
                    check("a turn with thinking only stays (agent)", E.thinking_start_token + "hmm" + E.thinking_end_token +
                          E.eos_token + E.USER_SP_TOKEN + "again" in got, got[-90:])
                    continue
                check(f"stopped answer {empty} {kw} is left out ({'agent' if tools else 'chat'})", got == want, got[-90:])
        p = T.render([hi, *call, again], tools=TOOLS, **kw)
        check(f"a turn with only a call stays {kw}", D.INVOKE_OPEN + ' name="read_file">' in p.split("hi", 1)[1], p[-200:])
        p = T.render([hi, {"role": "assistant", "content": "partial"}, again], **kw)
        check(f"a stopped answer with text stays {kw}", "partial" + E.eos_token in p, p[-90:])
        p = T.render([hi, {"role": "assistant", "content": ""}], **kw)
        check(f"an empty last message stays {kw}", p.endswith(E.thinking_end_token), p[-40:])
        thought = {"role": "assistant", "content": "", "reasoning_content": "hmm"}
        for tools in (None, TOOLS):          # a client that sends the thinking and the call as two messages
            p = T.render([hi, thought, *call], tools=tools, **kw)
            check(f"thinking sent apart from its call {kw} {'agent' if tools else 'chat'}", ("hmm" in p) == (not kw), p[-200:])
    os.environ["STRATA_KEEP_EMPTY_TURNS"] = "1"
    try:
        p = T.render([hi, {"role": "assistant", "content": ""}, again])
        check("STRATA_KEEP_EMPTY_TURNS=1 keeps it", E.eos_token in p, p[-90:])
    finally:
        del os.environ["STRATA_KEEP_EMPTY_TURNS"]


def t_caps():
    """/props' chat_template_caps, each against what the prompt really holds."""
    T = D.Ds41Template()
    user = {"role": "user", "content": "go"}
    calls = [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f"p{i}"})}}
             for i in range(2)]
    results = [{"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i}"} for i in range(2)]
    plain, tooled = T.render([user]), T.render([user], tools=TOOLS)
    agent = T.render([user, {"role": "assistant", "content": "", "tool_calls": calls}, *results], tools=TOOLS)
    agent = agent[len(tooled.split("go", 1)[0]):]
    thought = T.render([user, {"role": "assistant", "content": "ok", "reasoning_content": "because"}, user])
    invoke = D.INVOKE_OPEN + ' name="read_file">'
    want = {"supports_tools": "Read a file" in tooled and "Read a file" not in plain,
            "supports_tool_calls": invoke in agent and "result 0" in agent,
            "supports_system_role": "be brief" in T.render([{"role": "system", "content": "be brief"}, user]),
            "supports_parallel_tool_calls": agent.count(invoke) == 2 and "result 1" in agent,
            "supports_preserve_reasoning": "because" in thought}
    check("chat_template_caps says what the prompt does", T.caps == want, (T.caps, want))
    check("chat_template_caps: tools are supported", T.caps["supports_tools"] and T.caps["supports_parallel_tool_calls"])


def t_effort_kwargs():
    for v, want in (("high", {"reasoning_effort": 75}), ("max", {"reasoning_effort": 100}), ("25", {"reasoning_effort": 25}),
                    ("none", {"enable_thinking": False}), ("0", {"enable_thinking": False}), (False, {"enable_thinking": False}),
                    ("medium", {"reasoning_effort": 62}), (None, {})):
        check(f"effort_kwargs({v!r})", D.effort_kwargs(v) == want, D.effort_kwargs(v))
    try:
        D.effort_kwargs("turbo"); check("effort_kwargs rejects unknown", False)
    except ValueError:
        check("effort_kwargs rejects unknown", True)


def dsml(calls):
    inv = []
    for name, args in calls:
        ps = []
        for k, v in args.items():
            s = isinstance(v, str)
            ps.append(f'<{E.dsml_token}{E.tool_parameter_tag_name} name="{k}" string="{"true" if s else "false"}">'
                      f'{v if s else json.dumps(v)}</{E.dsml_token}{E.tool_parameter_tag_name}>')
        inv.append(f'<{E.dsml_token}{E.tool_call_tag_name} name="{name}">\n' + "\n".join(ps) +
                   f'\n</{E.dsml_token}{E.tool_call_tag_name}>')
    return f"\n\n{D.CALLS_OPEN}\n" + "\n".join(inv) + f"\n{D.CALLS_CLOSE}"


def run_parser(text, thinking, split, **kw):
    p = F.OutputParser(thinking=thinking, tools=FLAT, **kw)
    ev = []
    for i in range(0, len(text), split):
        ev += p.feed(text[i:i + split])
    ev += p.finish()
    content = "".join(e.text for e in ev if e.kind == "content")
    reasoning = "".join(e.text for e in ev if e.kind == "reasoning")
    calls = [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"]
    return reasoning, content, calls


def t_parser():
    calls = [("read_file", {"path": "a b.txt", "lines": 3}),
             ("read_file", {"path": "x</y>", "lines": [1, 2], "opts": {"k": True}})]
    body = "I'll look." + dsml(calls)
    for thinking in (True, False):
        text = ("checking files" + E.thinking_end_token if thinking else "") + body
        ref = E.parse_message_from_completion_text(text + E.eos_token, "thinking" if thinking else "chat")
        ref_calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in ref["tool_calls"]]
        bad = []
        for split in range(1, 40):
            r, c, k = run_parser(text, thinking, split)
            if k != ref_calls or c.strip() != ref["content"].strip() or (thinking and r != ref["reasoning_content"]):
                bad.append((split, r, c, k))
        check(f"DSML parse == DeepSeek's parser at every split 1..39 (thinking={thinking})", not bad, bad[:1] or ref)
    # plain answer, and text that only looks like a wrapper start
    r, c, k = run_parser("plain answer <｜DSML not a tag", False, 3)
    check("non-DSML text passes through", c == "plain answer <｜DSML not a tag" and not k, (c, k))
    # upstream #106: a turn cut (max_tokens, cancel) anywhere inside the DSML sends no DSML as content
    raw = "Checking." + dsml([("read_file", {"path": "a b.txt", "lines": 3})])
    for thinking in (False, True):
        text = ("plan" + E.thinking_end_token if thinking else "") + raw
        bad, done = [], text.index(D.INVOKE_CLOSE) + len(D.INVOKE_CLOSE)   # the call is whole from here
        for cut in range(text.index("<" + E.dsml_token), len(text) + 1):
            for step in (1, 7, 4096):
                for reason in ("length", "cancel"):
                    p = F.OutputParser(thinking=thinking, tools=FLAT)
                    ev = []
                    for i in range(0, cut, step):
                        ev += p.feed(text[i:min(i + step, cut)])
                    ev += p.finish(reason)
                    c = "".join(e.text for e in ev if e.kind == "content")
                    calls = [e.call.name for e in ev if e.kind == "tool_call"]
                    if c.strip() != "Checking." or calls != (["read_file"] if cut >= done else []):
                        bad.append((cut - len(text), step, reason, c[-40:], calls))
        check(f"a cut inside DSML sends no DSML text, every cut / step 1, 7, 4096 (thinking={thinking})", not bad, bad[:2])
    # upstream #110: the ways a low-bit quant spells the tags - whole they are one call, cut anywhere no markup in the content
    def spelled(o, c):
        return (f'{o} calls>\n{o} invoke name="read_file">\n{o} parameter name="path" string="true">a.txt{c} parameter>\n'
                f'{o} parameter name="lines" string="false">3{c} parameter>\n{c} invoke>\n{c} calls>')
    forms = [("the token", "<" + E.dsml_token, "</" + E.dsml_token), ("bare", "<", "</"), ("backslash", "<\\", "</\\"),
             ("U+FF3C", "<＼", "</＼"), ("misspelled", "<＼DSML＼", "</＼DSML＼"),
             ("mixed", "<", "</" + E.dsml_token)]
    want = [("read_file", {"path": "a.txt", "lines": 3})]
    for name, o, cl in forms:
        for thinking in (True, False):
            head = ("hm" + E.thinking_end_token if thinking else "") + "Reading.\n"
            whole, bad = head + spelled(o, cl), []
            for step in (1, 7, 4096):
                r, c, k = run_parser(whole, thinking, step)
                if k != want or c.strip() != "Reading.":
                    bad.append((step, c, k))
            check(f"{name}: one call and the text before it (thinking={thinking})", not bad, bad[:1])
            bad = []
            for cut in range(len(head), len(whole) + 1):
                for step in (1, 7, 4096):
                    p, ev = F.OutputParser(thinking=thinking, tools=FLAT), []
                    for i in range(0, cut, step):
                        ev += p.feed(whole[:cut][i:i + step])
                    ev += p.finish("length")
                    c = "".join(e.text for e in ev if e.kind == "content")
                    if c.strip() != "Reading.":
                        bad.append((cut, step, c))
            check(f"{name}: cut anywhere, no markup in the content (thinking={thinking})", not bad, bad[:2])
    # an agent trace (UD-IQ2_XXS, greedy, bias 0.28): a stray word in the marker's place inside a calls block
    o, cl = "<" + E.dsml_token, "</" + E.dsml_token
    stray = (f'Checking.\n\n{o} calls>\n<name invoke name="read_file">\n{o} parameter name="path" string="true">a.txt{cl} parameter>\n'
             f'{o} parameter name="lines" string="false">3{cl} parameter>\n{cl} invoke>\n{cl} calls>')
    bad = []
    for cut in range(len("Checking."), len(stray) + 1):
        for step in (1, 7, 4096):
            p, ev = F.OutputParser(thinking=False, tools=FLAT), []
            for i in range(0, cut, step):
                ev += p.feed(stray[:cut][i:i + step])
            ev += p.finish("stop" if cut == len(stray) else "length")
            c = "".join(e.text for e in ev if e.kind == "content")
            k = [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"]
            if c.strip() != "Checking." or (cut == len(stray) and k != want):
                bad.append((cut, step, c[-40:], k))
    check("a stray word for the marker inside a calls block: one call, cut anywhere no markup in the content", not bad, bad[:2])
    r, c, k = run_parser(f'{o} calls>\n{o} invoke name="read_file">\n{o} parameter name="path" string="true">'
                         f'a <name invoke name="x"> b{cl} parameter>\n{cl} invoke>\n{cl} calls>', False, 3)
    check("a stray-word tag inside a value is text", k == [("read_file", {"path": 'a <name invoke name="x"> b'})], (c, k))
    for text in ('See <name invoke name="read_file"> here.', '<name invoke name="read_file">\n', "<b>bold</b> and <i>x</i>",
                 "a <div class=\"x\"> b"):
        r, c, k = run_parser(text, False, 3)
        check(f"prose stays text (stray word): {text[:24]!r}", c == text and not k, (c, k))
    for text in ('Never run < invoke name="rm"> here.', 'Use `< invoke name="read_file">` for that.',
                 '```\n< invoke name="read_file">\n```\n', "if a < b and c > d: pass", "x <invoke> y", "1 < 2 < 3", "a <\\ b"):
        r, c, k = run_parser(text, False, 3)
        check(f"prose stays text: {text[:24]!r}", c == text and not k, (c, k))
    r, c, k = run_parser('Reading:\n< invoke name="bash">\n< parameter name="command" string="true">ls</ parameter>\n</ invoke>', False, 5)
    check("an undeclared tool's call at the start of a line is a call", k == [("bash", {"command": "ls"})], (c, k))
    flat = [t["function"] for t in TOOLS]              # as the server hands them to the parser
    def run_flat(text):
        p, ev = F.OutputParser(thinking=False, tools=flat), []
        for i in range(0, len(text), 5):
            ev += p.feed(text[i:i + 5])
        ev += p.finish()
        return "".join(e.text for e in ev if e.kind == "content"), [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"]
    c, k = run_flat('< invoke name="read_file">\n< parameter name="lines">3</ parameter>\n< parameter name="path">a</ parameter>\n</ invoke>')
    check("no string= attribute: by the declared type", k == [("read_file", {"lines": 3, "path": "a"})], (c, k))
    c, k = run_flat('Now: < invoke name="read_file">\n< parameter name="path">a</ parameter>\n</ invoke>')
    check("a declared tool's bare call in mid-line is a call", k == [("read_file", {"path": "a"})] and c.strip() == "Now:", (c, k))
    r, c, k = run_parser(dsml([("read_file", {"path": "a < b </ c", "lines": 3})]), False, 4)
    check("tags inside a value are not tags", k == [("read_file", {"path": "a < b </ c", "lines": 3})], (c, k))
    r, c, k = run_parser("ok <" + E.dsml_token + " inv", False, 4096)
    check("a natural stop inside a tag keeps it as text", c == "ok <" + E.dsml_token + " inv", c)
    esc = "a&lt;" + D.P_CLOSE[1:] + "b"
    check("DwarfStar escape undone", D.unescape(esc) == "a" + D.P_CLOSE + "b", D.unescape(esc))


def t_param_schema():
    """upstream b48bf015: parameters decode by their schema, unions and nullable strings too; DSML's string= still counts"""
    null_str = {"anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]}
    spec = {"name": "note", "parameters": {"type": "object", "properties": {
        "path": null_str, "one": {"oneOf": [{"type": "string"}, {"type": "null"}]}, "listed": {"type": ["string", "null"]},
        "plain": {"type": "string"}, "mixed": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]}, "n": {"type": "integer"}, "free": {}}}}
    union = {"name": "auto", "parameters": {"type": "object", "properties": {}, "oneOf": [{"$ref": "#/$defs/v"}, {"$ref": "#/$defs/w"}],
             "$defs": {"id": {"type": "string"}, "v": {"type": "object", "properties": {"id": {"$ref": "#/$defs/id"}}},
                       "w": {"oneOf": [{"type": "object", "properties": {"name": {"type": "string"}, "every": {"type": "integer"}}}]}}}}

    def arg(sp, name, value, s="false"):
        body = f' name="{sp["name"]}">{D.P_OPEN} name="{name}" string="{s}">{value}{D.P_CLOSE}'
        return D.ds41_parse_tool_call(body, sp).arguments[name]
    for n in ("path", "one", "listed", "plain"):
        check(f"schema: {n} stays text", arg(spec, n, "123") == "123" and arg(spec, n, "x/y") == "x/y", n)
    for n in ("path", "one", "listed"):
        check(f"schema: {n} null is None", arg(spec, n, "null") is None, n)
    check("schema: null stays text on a plain string", arg(spec, "plain", "null") == "null")
    check("schema: a number where the type says so", arg(spec, "count", "7") == 7 and arg(spec, "n", "5") == 5 and arg(spec, "count", "null") is None)
    check("schema: no type decodes JSON", arg(spec, "free", "[1, 2]") == [1, 2])
    check("schema: string=true wins", arg(spec, "n", "5", "true") == "5")
    # text as one of several types: with string="false" the value is decoded when the schema allows its type (0.95.1 did),
    # else it is the text; plain text and text-or-null stay text
    text, arr, obj = {"type": "string"}, {"type": "array", "items": {"type": "string"}}, {"type": "object"}
    either = {"name": "either", "parameters": {"type": "object", "$defs": {"arr": arr, "deep": {"anyOf": [text, {"$ref": "#/$defs/arr"}]}},
              "properties": {"arr": {"anyOf": [text, arr]}, "one": {"oneOf": [text, obj]}, "list": {"type": ["string", "integer"]},
                             "num": {"type": ["string", "number"]}, "ref": {"anyOf": [text, {"$ref": "#/$defs/arr"}]},
                             "deep": {"$ref": "#/$defs/deep"}, "null": {"type": ["string", "array", "null"]}, "words": {"enum": ["1", "2"]},
                             "values": {"enum": ["auto", 1, None]}, "const": {"const": "1"}, "nums": {"enum": [1, 2]}, "all": {"allOf": [text]}}}}
    for n, value, want in (
            ("arr", '["a","b"]', ["a", "b"]), ("arr", "a", "a"), ("arr", "12", "12"), ("arr", "null", "null"), ("arr", '{"a": 1}', '{"a": 1}'),
            ("arr", '["a', '["a'), ("arr", "[1e999]", "[1e999]"), ("one", '{"a": 1}', {"a": 1}), ("one", "[1]", "[1]"),
            ("list", "12", 12), ("list", "1.5", "1.5"), ("list", "true", "true"), ("list", "012", "012"), ("num", "12", 12), ("num", "1.5", 1.5),
            ("ref", '["a"]', ["a"]), ("deep", '["a"]', ["a"]), ("deep", "x", "x"), ("null", "null", None), ("null", '["a"]', ["a"]),
            ("null", "7", "7"), ("words", "1", "1"), ("values", "1", 1), ("values", "auto", "auto"), ("values", "null", None),
            ("const", "1", "1"), ("nums", "1", 1), ("all", "12", "12"), ("all", '["a"]', '["a"]')):
        got = arg(either, n, value)
        check(f"schema: {n} string=false {value}", type(got) is type(want) and got == want, repr(got))
        check(f"schema: {n} string=true {value}", arg(either, n, value, "true") == value)
    # 0.95 (Abyss 66e4aa6): a boolean parameter written in Python's spelling is a bool; only where the schema says boolean
    bools = {"name": "opt", "parameters": {"type": "object", "properties": {
        "flag": {"type": "boolean"}, "maybe": {"anyOf": [{"type": "boolean"}, {"type": "null"}]}, "s": {"type": "string"},
        "either": {"type": ["boolean", "string"]}, "free": {}}}}
    got = [arg(bools, "flag", v) for v in ("True", "False", " TRUE\n", "true", "false", '"True"')]
    check("schema: a boolean written True / False is a bool", got == [True, False, True, True, False, True], got)
    got = (arg(bools, "maybe", "False"), arg(bools, "maybe", "null"), arg(bools, "flag", "yes"), arg(bools, "s", "True"),
           arg(bools, "either", "True"), arg(bools, "free", "True"), arg(spec, "n", "True"),
           D.ds41_parse_tool_call(f' name="x">{D.P_OPEN} name="a" string="false">True{D.P_CLOSE}').arguments["a"])
    check("schema: True stays text where the schema does not say boolean", got == (False, None, "yes", "True", "True", "True", "True", "True"), got)
    check("schema: without a schema, JSON", D.ds41_parse_tool_call(f' name="x">{D.P_OPEN} name="a" string="false">3{D.P_CLOSE}').arguments == {"a": 3})
    # llama.cpp c90aa996b: a raw newline / tab inside a JSON value's string (the model wrote the character) is JSON
    got = arg(spec, "free", '[{"old": "x = 1\n", "new": "x = 2\tdone"}]')
    check("schema: raw control characters in a JSON value's string", got == [{"old": "x = 1\n", "new": "x = 2\tdone"}], got)
    got = D.ds41_parse_tool_call(f' name="x">{D.P_OPEN} name="a" string="false">{{"k": "a\nb"}}{D.P_CLOSE}').arguments
    check("schema: raw control characters, without a schema", got == {"a": {"k": "a\nb"}}, got)
    check("schema: a union's variants type their parameters", arg(union, "id", "42") == "42" and arg(union, "every", "8") == 8 and arg(union, "name", "123") == "123")

    class P:
        schemas = {"note": spec}
    for n, want in (("plain", "true"), ("mixed", "true"), ("free", "true"), ("missing", "true"), ("n", "false"), ("count", "false"), ("path", "false")):
        check(f"schema: a tag without string= on {n}", D._param_is_string(P, "note", n) == want, n)
    # a tag with no string=: the whole way through the parser
    for value, want in (("7", 7), ("null", None)):
        text = f'{D.CALLS_OPEN}\n< invoke name="note">\n< parameter name="count">{value}</ parameter>\n</ invoke>\n{D.CALLS_CLOSE}'
        p = F.OutputParser(thinking=False, tools=[spec])
        ev = p.feed(text) + p.finish()
        got = [e.call.arguments for e in ev if e.kind == "tool_call"]
        check(f"schema: bare tag decodes {value}", got == [{"count": want}], got)


def t_undeclared_call():
    """upstream 31c02061: a call opened with the DSML token comes back as a call even for a tool the request did not declare"""
    r, c, k = run_parser(dsml([("bash", {"command": "ls"})]), False, 7)
    check("a DSML call to an undeclared tool is a call, no markup in the content", [x[0] for x in k] == ["bash"] and "DSML" not in c and "invoke" not in c, (c, k))


QA_TOOLS = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
    "content": {"type": "string"}, "n": {"type": "integer"}}}}}]
QA_FLAT = [t["function"] for t in QA_TOOLS]


def qa_call(value, n=3):
    """The DSML DeepSeek's own encoder writes for write(content=value, n=n), after "Writing." (chat mode)."""
    msgs = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "Writing.", "tool_calls": [
        {"type": "function", "function": {"name": "write", "arguments": json.dumps({"content": value, "n": n})}}]}]
    enc = E.encode_messages(msgs, thinking_mode="chat")
    body = enc[enc.index("Writing."):]
    return body[:body.rindex(D.CALLS_CLOSE) + len(D.CALLS_CLOSE)]


def qa_run(text, thinking, step, cut=None, reason=None):
    p, ev = F.OutputParser(thinking=thinking, tools=QA_FLAT), []
    text = text if cut is None else text[:cut]
    for i in range(0, len(text), step):
        ev += p.feed(text[i:i + step])
    ev += p.finish(reason) if reason else p.finish()
    return ("".join(e.text for e in ev if e.kind == "content"), "".join(e.text for e in ev if e.kind == "reasoning"),
            [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"])


def t_dropped_tag_log():
    """One log line per reply that lost a leftover closing tag; none for a whole call, a kept tag or the thinking."""
    ic, pc, cl = D.INVOKE_CLOSE, D.P_CLOSE, D.CALLS_CLOSE
    call = "Look." + dsml([("read_file", {"path": "a.txt", "lines": 3})] * 2)
    for name, text, thinking, lines in (
            ("two tags in prose", f"You write {ic} and then {cl}. Fine.", False, 1), ("a parameter close", f"Done.\n{pc}", False, 1),
            ("a calls close alone", f"Done.\n{cl}", False, 1), ("an invoke close twice", call.replace(ic, ic + "\n" + ic), False, 1),
            ("whole calls", call, False, 0), ("in backticks", f"The tag `{ic}` ends a call.", False, 0),
            ("in a code block", f"```\n{ic}\n{cl}\n```\n", False, 0), ("no tag", "Done.", False, 0),
            ("in the thinking", f"It ends with {ic} and {cl}." + E.thinking_end_token + "Yes.", True, 0)):
        got = []
        for step in (1, 5, 4096):
            with contextlib.redirect_stdout(io.StringIO()) as log:
                run_parser(text, thinking, step)
            got.append(sum("a leftover closing tag was dropped" in s and s.isascii() for s in log.getvalue().splitlines()))
        check(f"dropped closing tag, {name}: {lines} log line", got == [lines] * 3, got)


def quoted_calls():
    """Thinking that writes about a call and does not finish it -> [(what, the thinking)]."""
    inv, par, ic, pc = f'{D.INVOKE_OPEN} name="read_file">', f'{D.P_OPEN} name="path" string="true">', D.INVOKE_CLOSE, D.P_CLOSE
    return [("an open parameter", f"I would write {inv} {par}a.txt and stop."),
            ("an open parameter, on its own lines", f"I would write\n{inv}\n{par}a.txt\nand stop."),
            ("a closed parameter and text", f"I would write {inv} {par}a.txt{pc} and"),
            ("a closed parameter alone", f"I would write {inv} {par}a.txt{pc}"),
            ("an invoke close without a parameter close", f"I would write {inv} {par}a.txt{ic} and stop."),
            ("a call quoted in the value", f"I would write {inv} {par}x {inv} {par}a.txt{pc} and stop."),
            ("an open call", f"I would write {inv} and stop."),
            ("a tag that is cut off", f"I would write {inv} {par}a.txt</" + E.dsml_token + " par")]


def t_quoted_call_in_thinking():
    """A call the thinking writes about and leaves open ends with the thinking: the answer's own call is a call, and a
    plain answer goes out while it is written.  The end of the thinking is its text here, and the token as the server
    counts it (end_tokens; there the tag written as text is thinking)."""
    T, call = E.thinking_end_token, dsml([("read_file", {"path": "a.txt", "lines": 3})])
    want = [("read_file", {"path": "a.txt", "lines": 3})]

    def run(thought, answer, token, step):
        p, evs = F.OutputParser(thinking=True, tools=FLAT, stream_tools=True), []
        cut = lambda s: [s[i:i + step] for i in range(0, len(s), step)]     # noqa: E731
        if token:
            p.end_tokens = 0
            for d in cut(thought):
                evs += p.feed(d)
            p.end_tokens += 1
            evs += p.feed(T)
            pieces = cut(answer)
        else:
            pieces = cut(thought + T + answer)
        for d in pieces:
            evs += p.feed(d)
        live = "".join(e.text for e in evs if e.kind == "content")
        evs += p.finish()
        text = lambda kind: "".join(e.text for e in evs if e.kind == kind)  # noqa: E731
        thinking = text("reasoning")
        if D.P_CLOSE not in thought:                    # the recovery wrote the one the model left out
            thinking = thinking.replace(D.P_CLOSE, "")
        return thinking, text("content"), [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"], live

    plain = "The file is short. " * 20 + "Done."
    more = [("the end tag as text in a value", quoted_calls()[0][1].replace("a.txt", "a" + T + "b")),
            ("the end tag as text before the call", "The tag " + T + " ends it. " + quoted_calls()[4][1])]
    for token in (False, True):
        for name, thought in quoted_calls() + (more if token else []):
            bad = []
            for step in (1, 2, 3, 7, 50, 4096):
                r, c, k, _ = run(thought, "Look." + call, token, step)
                if (r, c.strip(), k) != (thought, "Look.", want):
                    bad.append((step, r[-60:], c, k))
                r, c, k, live = run(thought, plain, token, step)
                if (r, c, k, live) != (thought, plain, [], plain):
                    bad.append((step, "plain", r[-60:], c[-40:], k, len(live)))
            check(f"{name}, quoted in the thinking: the answer is read afresh ({'token' if token else 'text'})", not bad, bad[:2])
    # without a token a quoted </think> does not end the thinking, wherever the text is split
    thought = f"The tag `{T}` ends it. " + quoted_calls()[0][1]
    bad = [(s, x) for s in (1, 2, 7, 4096) for x in [run(thought, "Look." + call, False, s)[:3]] if x != (thought, "Look.", want)]
    check("a quoted </think> before the quoted call is thinking (text)", not bad, bad[:1])
    # the answer's own value may hold the tag
    value = [("read_file", {"path": "a" + T + "b"})]
    for token in (False, True):
        bad = [(s, x) for s in (1, 7, 4096) for x in [run(quoted_calls()[0][1], dsml(value), token, s)] if x[2] != value]
        check(f"</think> inside the answer's own value stays ({'token' if token else 'text'})", not bad, bad[:1])


def t_quoted_call_routes(tok):
    """The same on every API route, whole and streamed, with the thinking ended by the model and by a budget."""
    T, want = E.thinking_end_token, ("read_file", {"path": "a.txt", "lines": 3})
    call, plain, schema = dsml([want]), "The file is short. " * 20 + "Done.", FLAT[0]["parameters"]
    routes = {"chat": ("/v1/chat/completions", TOOLS), "ollama": ("/api/chat", TOOLS),
              "messages": ("/v1/messages", [{"name": "read_file", "description": "Read a file", "input_schema": schema}]),
              "responses": ("/v1/responses", [{"type": "function", "name": "read_file", "parameters": schema}])}
    user = [{"role": "user", "content": "read a.txt"}]

    def reply(api, r):                                  # -> (answer, calls)
        if api in ("chat", "ollama"):
            m = r["choices"][0]["message"] if api == "chat" else r["message"]
            args = lambda a: json.loads(a) if isinstance(a, str) else a     # noqa: E731
            return m.get("content") or "", [(c["function"]["name"], args(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
        if api == "messages":
            return ("".join(b["text"] for b in r["content"] if b["type"] == "text"),
                    [(b["name"], b["input"]) for b in r["content"] if b["type"] == "tool_use"])
        return ("".join(c["text"] for o in r["output"] if o["type"] == "message" for c in o["content"]),
                [(o["name"], json.loads(o["arguments"])) for o in r["output"] if o["type"] == "function_call"])

    def streamed(api, port, path, body):                # -> (the answer's text pieces, the raw stream)
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps({**body, "stream": True}).encode(),
                                     {"Content-Type": "application/json"})
        raw, parts = urllib.request.urlopen(req, timeout=60).read().decode("utf-8"), []
        for line in raw.splitlines():
            line = line[6:] if line.startswith("data: ") else line
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            if api == "chat":
                parts += [c["delta"].get("content") for c in d.get("choices") or []]
            elif api == "ollama":
                parts.append((d.get("message") or {}).get("content"))
            elif api == "messages":
                parts.append((d.get("delta") or {}).get("text"))
            elif d.get("type") == "response.output_text.delta":
                parts.append(d["delta"])
        return [p for p in parts if p], raw

    cut_by_budget = ("an open parameter", "an invoke close without a parameter close")
    for name, thought in quoted_calls():
        for end in ("model", "budget"):
            for api, (path, tools) in routes.items():
                long = thought + " and so on" * 60       # (the budget ends it inside the quoted call)
                scripts = (lambda a: thought + T + a) if end == "model" else (lambda a: [long, a])
                body = {"messages" if api != "responses" else "input": user, "tools": tools, "stream": False,
                        **({} if api == "ollama" else {"max_output_tokens" if api == "responses" else "max_tokens": 3000}),
                        **({"reasoning_budget_tokens": len(tok.encode(thought, parse_special=True)) + 4} if end == "budget" else {})}
                if end == "budget" and (api == "ollama" or name not in cut_by_budget):
                    continue                             # (Ollama's API has no such field)
                with Served(tok, scripts(call)) as s:
                    status, r = s.post(path, body)
                    got = reply(api, r) if status == 200 else r
                with Served(tok, scripts(plain)) as s:
                    parts, raw = streamed(api, s.port, path, body)
                check(f"{name} in the thinking, ended by the {end} ({api}): the call, and a streamed answer",
                      got == ("", [want]) and "".join(parts) == plain and len(parts) > 5, (got, len(parts), raw[-200:]))


def t_param_close_in_value():
    """0.95 (spark-ds41f 74e45310, lucebox 39b9cfb9): a parameter close inside a string value - written with the real
    DSML token - ends the value only when the call's structure follows it; a whole call the value quotes is its text."""
    o, cl, io, ic, po, pc = D.CALLS_OPEN, D.CALLS_CLOSE, D.INVOKE_OPEN, D.INVOKE_CLOSE, D.P_OPEN, D.P_CLOSE
    quoted = f'{o}\n{io} name="bash">\n{po} name="command" string="true">ls{pc}\n{ic}\n{cl}'
    for name, value in (("then text", f"A param ends with {pc} then more."), ("at the end", f"the tag is {pc}"),
                        ("then a newline", f"x {pc}\ny"), ("a whole quoted call", f"test:\n{quoted}\ndone"),
                        ("a quoted call at the end", quoted), ("with a calls close", f"1 {pc}\n3 {cl}\nend")):
        bad = []
        for thinking in (False, True):
            text = ("plan" + E.thinking_end_token if thinking else "") + qa_call(value)
            for step in (1, 2, 3, 5, 7, 11, 4096):
                c, r, k = qa_run(text, thinking, step)
                if k != [("write", {"content": value, "n": 3})] or c.strip() != "Writing.":
                    bad.append((thinking, step, c[-60:], k))
        check(f"a parameter close inside a value: {name}", not bad, bad[:1])
    # two calls, the first value holding a closer: both whole
    text = "Writing." + dsml([("write", {"content": f"see {pc} here", "n": 1}), ("write", {"content": "second", "n": 2})])
    for step in (1, 3, 4096):
        c, r, k = qa_run(text, False, step)
        check(f"a parameter close inside a value, then a second call (step {step})",
              k == [("write", {"content": f"see {pc} here", "n": 1}), ("write", {"content": "second", "n": 2})], k)
    # unchanged: a close followed by the next parameter, the call's end, the calls' end, or the end of the text
    for text, want in ((f'{o}\n{io} name="write">\n{po} name="content" string="true">a{pc}\n{po} name="n" string="false">3{pc}\n{ic}\n{cl}',
                        {"content": "a", "n": 3}),
                       (f'{o}\n{io} name="write">\n{po} name="content" string="true">a{pc}{ic}{cl}', {"content": "a"}),
                       (f'{o}\n{io} name="write">\n{po} name="content" string="true">a{pc}\n{cl}', {"content": "a"}),
                       (f'{o}\n{io} name="write">\n{po} name="content" string="true">a{pc}  \n', None)):
        for step in (1, 4, 4096):     # (None: a call that stops with neither its own nor the block's close is no call)
            c, r, k = qa_run("W." + text, False, step)
            check(f"a parameter close the structure follows still ends the value ({len(text)}, step {step})",
                  k == ([("write", want)] if want else []) and D.LITERAL_LT not in c, (c, k))


def t_orphan_close():
    """An invoke / parameter closing tag with no call open is dropped from the answer, but kept in the thinking, in code
    and in backticks."""
    call = dsml([("read_file", {"path": "a.txt", "lines": 3})])
    want = [("read_file", {"path": "a.txt", "lines": 3})]
    ic, pc, cl = D.INVOKE_CLOSE, D.P_CLOSE, D.CALLS_CLOSE
    drop = [("a stray invoke close", f"Done.\n{ic}", "Done.", []), ("a stray parameter close", f"Done.\n{pc}\n", "Done.", []),
            ("in the middle of a line", f"All {ic}done.", "All done.", []),
            ("both and a calls close", f"Done.{pc}\n{ic}\n{cl}", "Done.", []),
            ("a bare spelling on its own line", "Done.\n</ invoke>", "Done.", []),
            ("a backslash spelling", "Done. </＼DSML＼ invoke>", "Done.", []),
            ("after a closed code fence", f"```\nx\n```\n{ic}", "```\nx\n```", []),
            ("an invoke close twice", "Look." + call.replace(ic, ic + "\n" + ic), "Look.", want),
            ("a parameter close after the call", "Look." + call.replace(ic, ic + "\n" + pc), "Look.", want),
            ("a bare spelling between calls", "Look." + call.replace(ic, ic + "\n</ invoke>"), "Look.", want),
            ("an invoke close after the block", "Look." + call + "\n" + ic, "Look.", want)]
    keep = [f"The tag `{ic}` ends a call.", f"The tag `` {ic} `` ends a call.", f"```\n{ic}\n{pc}\n```\nThat is it.", f"Like this:\n\n    {ic}\n",
            "Write </ invoke> to end it."]
    for thinking in (False, True):
        head = "plan" + E.thinking_end_token if thinking else ""
        for name, text, content, calls in drop:
            bad = []
            for step in (1, 2, 3, 7, 4096):
                r, c, k = run_parser(head + text, thinking, step)
                if c.strip() != content or k != calls or (thinking and r != "plan"):
                    bad.append((step, c, k))
            check(f"orphan close dropped: {name} (thinking={thinking})", not bad, bad[:1])
        for text in keep:
            bad = []
            for step in (1, 2, 3, 7, 4096):
                r, c, k = run_parser(head + text, thinking, step)
                if c != text or k:
                    bad.append((step, c, k))
            check(f"closing tag kept in code / prose: {text[:18]!r} (thinking={thinking})", not bad, bad[:1])
    for step in (1, 5, 4096):
        r, c, k = run_parser(f"It ends with {ic} here." + E.thinking_end_token + "Yes.", True, step)
        check(f"a closing tag in the thinking stays (step {step})", r == f"It ends with {ic} here." and c == "Yes.", (r, c))
        text = "Look." + call.replace(ic, ic + "\nIt ends with `" + ic + "`.")
        r, c, k = run_parser(text, False, step)
        check(f"a closing tag in backticks between calls stays (step {step})", k == want and "`" + ic + "`" in c, (c, k))


def t_missing_invoke_close():
    """The calls block closes before the last call did: the call is recovered.  With neither close it stays as it was."""
    call = dsml([("read_file", {"path": "a.txt", "lines": 3})])
    want = [("read_file", {"path": "a.txt", "lines": 3})]
    first = dsml([("read_file", {"path": "b.txt"}), ("read_file", {"path": "a.txt", "lines": 3})])
    at = first.rindex(D.INVOKE_CLOSE)
    cases = [("one call", call.replace(D.INVOKE_CLOSE + "\n", ""), want),
             ("directly after the value", call.replace("\n" + D.INVOKE_CLOSE + "\n", ""), want),
             ("the second of two", first[:at] + first[at + len(D.INVOKE_CLOSE):], [("read_file", {"path": "b.txt"})] + want)]
    for thinking in (False, True):
        head = "plan" + E.thinking_end_token if thinking else ""
        for name, text, calls in cases:
            bad = []
            for step in (1, 2, 3, 7, 4096):
                r, c, k = run_parser(head + "Look." + text, thinking, step)
                if k != calls or c.strip() != "Look.":
                    bad.append((step, c, k))
            check(f"a missing invoke close, recovered: {name} (thinking={thinking})", not bad, bad[:1])
        open_call = "Look." + call[:call.index(D.INVOKE_CLOSE)]
        for step in (1, 3, 4096):
            r, c, k = run_parser(head + open_call, thinking, step)
            check(f"a call with neither close stays as it is (thinking={thinking}, step {step})", not k and D.INVOKE_OPEN in c, (c, k))
    two = [("read_file", {"path": "b.txt"})] + want
    prose = f"A call opens with `{D.INVOKE_OPEN} name=\"read_file\">` and the block ends with `{D.CALLS_CLOSE}`."
    for step in (1, 2, 3, 7, 4096):
        for name, text in (("the first of two", first.replace(D.INVOKE_CLOSE + "\n", "", 1)),
                           ("both of two", first.replace(D.INVOKE_CLOSE + "\n", ""))):
            r, c, k = run_parser("Look." + text, False, step)
            check(f"a missing invoke close, two calls: {name} (step {step})", k == two and c.strip() == "Look.", (c, k))
        r, c, k = run_parser(prose, False, step)
        check(f"no closing tag is added to prose about the format (step {step})", not k and D.INVOKE_CLOSE not in c, (c, k))
        r, c, k = run_parser(f"I write {D.INVOKE_OPEN} name=\"read_file\"> now" + E.thinking_end_token + "Look." + first, True, step)
        check(f"a call the thinking names does not reach into the answer (step {step})", k == two and c.strip() == "Look.", (c, k))
        r, c, k = run_parser("Look.\n" + call[call.index(D.INVOKE_OPEN):call.index(D.CALLS_CLOSE)] + "Write </ invoke> to end it.", False, step)
        check(f"a bare spelling in prose after a call stays (step {step})", k == want and "</ invoke>" in c, (c, k))


def t_dsml_leak():
    """R-5: DSML left in an answer is counted (once per answer) and logged; the events themselves never change."""
    def leaks(text, thinking=False, step=1, reason=None):
        before = D.DSML_LEAKS["answers"]
        p, ev = F.OutputParser(thinking=thinking, tools=FLAT), []
        for i in range(0, len(text), step):
            ev += p.feed(text[i:i + step])
        ev += p.finish(reason) if reason else p.finish()
        return D.DSML_LEAKS["answers"] - before, "".join(e.text for e in ev if e.kind == "content")

    call = "Reading." + dsml([("read_file", {"path": "a b.txt", "lines": 3})])
    for step in (1, 5, 4096):
        n, c = leaks(call, step=step)
        check(f"a parsed call is no leak (step {step})", n == 0 and "DSML" not in c, (n, c))
        n, c = leaks("plan " + E.dsml_token + " calls" + E.thinking_end_token + call, thinking=True, step=step)
        check(f"DSML in the thinking is no leak (step {step})", n == 0, n)
        n, c = leaks("The " + E.dsml_token + " token, and " + E.dsml_token + " again.", step=step)
        check(f"the DSML token as answer text: counted once (step {step})", n == 1 and E.dsml_token in c, (n, c))
        n, c = leaks('In XML: <invoke name="x"> is a tag.', step=step)
        check(f"a marker-less invoke tag in prose: counted, text unchanged (step {step})",
              n == 1 and c == 'In XML: <invoke name="x"> is a tag.', (n, c))
    n, c = leaks("Done. <" + E.dsml_token + " inv", reason="stop")
    check("a natural stop inside a tag keeps the text and counts it", n == 1 and c.endswith(E.dsml_token + " inv"), (n, c))
    n, c = leaks("plain answer <｜DSML not a tag")
    check("text that only starts like a tag is no leak", n == 0, n)


def t_tool_qa():
    """ds4's tool-call QA list (antirez 46e46e7, aa8fef4, d077fa6, fc6414c; MIT): split delimiters at every byte, literal
    tool / thinking markers inside an argument, escapes, and a truncated call that stays truncated."""
    literals = {"thinking tags": E.thinking_start_token + " x " + E.thinking_end_token, "calls close": D.CALLS_CLOSE,
                "calls open": D.CALLS_OPEN, "invoke close": D.INVOKE_CLOSE, "bare invoke close": "</ invoke>",
                "invoke open": f'{D.INVOKE_OPEN} name="bash">', "parameter open": f'{D.P_OPEN} name="n" string="false">',
                "end of sentence": E.eos_token, "HTML entities": "&lt;div&gt; &amp; &quot;", "lone <": "a < b <"}
    # (not covered: an invoke close followed by a calls close or another call's opening inside one value - that is
    # also what a quant that left out the value's closing tag writes, and upstream #110's recovery wins there)
    for name, lit in literals.items():
        value = f"before {lit} after\n"
        body, want = qa_call(value), [("write", {"content": value, "n": 3})]
        ref = E.parse_message_from_completion_text(body + E.eos_token, "chat")
        ref_ok = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in ref["tool_calls"]] == want
        for thinking in (False, True):
            text, bad = ("plan" + E.thinking_end_token if thinking else "") + body, []
            for step in range(1, 24):
                c, r, k = qa_run(text, thinking, step)
                if k != want or c.strip() != "Writing." or (thinking and r != "plan"):
                    bad.append((step, c[-60:], k))
            check(f"QA: literal {name} inside an argument, every split 1..23 (thinking={thinking})", ref_ok and not bad,
                  bad[:1] or "DeepSeek's parser differs")
    # a cut anywhere inside such a call: no call, no markup, no placeholder in the content; a natural stop keeps the text
    value = f"x {D.INVOKE_CLOSE} {D.CALLS_OPEN} y"
    body, bad = qa_call(value), []
    done = body.rindex(D.INVOKE_CLOSE) + len(D.INVOKE_CLOSE)        # the call is whole from here
    for cut in range(body.index(D.CALLS_OPEN), len(body)):
        for step in (1, 5, 4096):
            c, r, k = qa_run(body, False, step, cut, "length")
            if c.strip() != "Writing." or k != ([("write", {"content": value, "n": 3})] if cut >= done else []):
                bad.append(("length", cut, step, c[-40:], k))
            c, r, k = qa_run(body, False, step, cut, "stop")   # (a natural stop may still recover a call)
            if D.LITERAL_LT in c or any(D.LITERAL_LT in json.dumps(a) for _, a in k):
                bad.append(("stop", cut, step, c[-40:], k))
    check("QA: a cut inside a call with literal tags in its value: no call, no DSML, no placeholder", not bad, bad[:2])
    # upstream #110's recovery stays: a value's closing tag left out, the call ends at its invoke close
    o, cl = D.CALLS_OPEN, D.CALLS_CLOSE
    rf = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}}}}}]
    for text, want in ((f'R.\n\n{o}\n{D.INVOKE_OPEN} name="read_file">\n{D.P_OPEN} name="path" string="true">a.txt{D.INVOKE_CLOSE}\n{cl}',
                        [{"path": "a.txt"}]),
                       (f'R.\n\n{o}\n{D.INVOKE_OPEN} name="read_file">\n{D.P_OPEN} name="path" string="true">a.txt{D.INVOKE_CLOSE}\n'
                        f'{D.INVOKE_OPEN} name="read_file">\n{D.P_OPEN} name="path" string="true">b.txt{D.P_CLOSE}\n{D.INVOKE_CLOSE}\n{cl}',
                        [{"path": "a.txt"}, {"path": "b.txt"}]),
                       (f'R.\n\n{o}\n{D.INVOKE_OPEN} name="read_file">\n{D.P_OPEN} name="path" string="true">a.txt{D.INVOKE_CLOSE}\n'
                        f'<name invoke name="read_file">\n{D.P_OPEN} name="path" string="true">b.txt{D.P_CLOSE}\n{D.INVOKE_CLOSE}\n{cl}',
                        [{"path": "a.txt"}, {"path": "b.txt"}]),         # the next call opened with a stray word
                       (f'R.\n\n{o}\n{D.INVOKE_OPEN} name="read_file">\n{D.P_OPEN} name="path" string="true">a.txt{D.INVOKE_CLOSE}',
                        [{"path": "a.txt"}])):
        bad = []
        for step in (1, 3, 7, 4096):
            p, ev = F.OutputParser(thinking=False, tools=[t["function"] for t in rf]), []
            for i in range(0, len(text), step):
                ev += p.feed(text[i:i + step])
            ev += p.finish()
            k = [e.call.arguments for e in ev if e.kind == "tool_call"]
            if k != want:
                bad.append((step, k))
        check(f"QA: a value's closing tag left out, the call still ends ({len(want)} call(s))", not bad, bad[:1])
    # escapes: DwarfStar's escaped closing spelling is undone one level; everything else stays as written
    for value, want in (("&lt;" + D.P_CLOSE[1:], D.P_CLOSE), ("&amp;lt;" + D.P_CLOSE[1:], "&lt;" + D.P_CLOSE[1:]),
                        ("&lt;" + D.INVOKE_CLOSE[1:], "&lt;" + D.INVOKE_CLOSE[1:]), ("a \\n b \\\" c", "a \\n b \\\" c")):
        c, r, k = qa_run(qa_call(value), False, 3)
        check(f"QA: escape {value[:12]!r}", k == [("write", {"content": want, "n": 3})], k)
    # a call cut by max_tokens through the server: finish_reason stays "length", no tool_calls, whole or streamed
    import serve.server as S
    tok = S.ByteTokenizer()
    tok.SPECIALS = tok.SPECIALS + [E.eos_token]       # V4.1's end of turn: one id, as the server asserts
    body = qa_call("x " + D.INVOKE_CLOSE + " y")
    cut = len(body[:body.index(" y")].encode())
    for stream in (False, True):
        svc = S.Service(S.MockEngine(tok, body, max_context=1 << 20), tok, D.Ds41Template())
        httpd = S.serve(svc, port=0)
        try:
            req = {"model": "x", "max_tokens": cut, "stream": stream, "tools": QA_TOOLS,
                   "messages": [{"role": "user", "content": "write it"}], "reasoning_effort": "none"}
            r = urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions", json.dumps(req).encode(),
                {"Content-Type": "application/json"}), timeout=30).read().decode()
            if stream:
                chunks = [json.loads(x[6:]) for x in r.split("\n") if x.startswith("data: {")]
                finish = [ch["choices"][0].get("finish_reason") for ch in chunks if ch.get("choices")]
                finish = [f for f in finish if f]
                calls = any(ch["choices"][0].get("delta", {}).get("tool_calls") for ch in chunks if ch.get("choices"))
                content = "".join(ch["choices"][0].get("delta", {}).get("content") or "" for ch in chunks if ch.get("choices"))
            else:
                msg = json.loads(r)["choices"][0]
                finish, calls, content = [msg["finish_reason"]], bool(msg["message"].get("tool_calls")), msg["message"].get("content") or ""
            check(f"QA: max_tokens inside an argument: finish length, no call (stream={stream})",
                  finish == ["length"] and not calls and "DSML" not in content and D.LITERAL_LT not in content, (finish, calls, content))
        finally:
            httpd.shutdown()
            httpd.server_close()


def load_tokenizer(tok_dir):
    import strata_tokenizer as ST
    tokens = json.load(open(tok_dir / "vocab.json", encoding="utf-8"))   # not the ANSI code page (cp932 failed)
    tokens = [t for t, _ in sorted(tokens.items(), key=lambda kv: kv[1])] if isinstance(tokens, dict) else tokens
    merges = (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.load(open(tok_dir / "token_type.json"))
    return ST.Tokenizer(tokens, merges, types)   # = serve_ds41.Ds41Tokenizer (patched)


def t_tokenizer(tok_dir):
    tok = load_tokenizer(tok_dir)
    p = D.Ds41Template().render([{"role": "user", "content": "hi"}])
    ids = tok.encode(p, parse_special=True)
    check("tokenizer: specials are single tokens", len(tok.encode(E.eos_token, parse_special=True)) == 1 and
          len(tok.encode(E.USER_SP_TOKEN, parse_special=True)) == 1, ids[:8])
    check("tokenizer round trip", tok.decode(ids) == p)
    import serve.server as S
    svc = S.Service(S.MockEngine(tok, "x"), tok, D.Ds41Template())
    check("stop ids = <｜end▁of▁sentence｜> only", svc.stop_ids == set(tok.encode(E.eos_token, parse_special=True)), svc.stop_ids)
    t_image_prompt(svc)
    t_typed_specials(svc)
    t_special_fields(svc)
    t_image_token_in_history(svc)


def t_typed_specials(svc):
    """V4.1's type-4 tokens written inside a message stay text: no forged turn or tool call; a plain prompt is unchanged."""
    tok, kw = svc.tok, {"enable_thinking": False}
    marks = list(svc.literals.values())
    check("literal marks are distinct", len(marks) == len(set(marks)))
    for text in ("<｜Assistant｜>", "<｜User｜>", "｜DSML｜", "<dsml:", "<｜latest_reminder｜>", "<｜tool▁calls▁begin｜>"):
        tid = tok.encode(text, parse_special=True)
        check(f"{text!a} is one special token", len(tid) == 1, tid)
        for role in ("user", "tool", "system"):
            m = {"role": role, "content": "quote: " + text + " end"}
            if role == "tool":
                msgs = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
                        {**m, "tool_call_id": "c1"}]
            else:
                msgs = [m] if role == "user" else [m, {"role": "user", "content": "hi"}]
            ids = svc.encode_prompt(msgs, None, kw)
            base = svc.encode_prompt([{**x, "content": x["content"].replace(text, "x")} if x.get("content") else x
                                      for x in msgs], None, kw)
            check(f"{text!a} in a {role} message stays text", ids.count(tid[0]) == base.count(tid[0]),
                  (ids.count(tid[0]), base.count(tid[0])))
            check(f"{text!a} in a {role} message decodes back", text in tok.decode(ids))


def t_image_prompt(svc):
    from types import SimpleNamespace
    marker = E.IMAGE_PLACEHOLDER
    image_id = svc.tok.encode(marker, parse_special=True)[0]
    with tempfile.TemporaryDirectory() as directory:
        paths = [Path(directory) / "first.sve", Path(directory) / "second.sve"]
        for path, data in zip(paths, (b"first", b"second")):
            path.write_bytes(data)
        encoded = [(paths[0], 3), (paths[1], 5)]
        seen = []

        def encode_all(sources, cancel):
            seen.extend(sources)
            return encoded

        svc.vision = SimpleNamespace(dir=Path(directory), encode_all=encode_all)
        messages = [{"role": "user", "content": [{"type": "text", "text": "quote " + marker},
                    {"type": "image", "source": "first"}, {"type": "image", "source": "second"},
                    {"type": "text", "text": "compare"}]}]
        kwargs = {"enable_thinking": False}
        before = svc.encode_prompt(messages, None, kwargs)
        ids, thinking, maximum = svc.prepare(messages, None, kwargs, max_new=20)
        check("vision: only actual image blocks become markers", before.count(image_id) == 2)
        check("vision: adjacent images expand to all encoder rows", ids.count(image_id) == 8 and len(ids) == len(before) + 6)
        check("vision: source order and sampling room preserved", seen == ["first", "second"] and not thinking and maximum == 20)
        check("vision: combined records keep prompt order", Path(svc.embeddings.path).read_bytes() == b"firstsecond")
        svc.drop_embeddings()
        try:
            svc.expand_image_tokens(before, encoded[:1])
            check("vision: rejects image-count mismatch", False)
        except ValueError:
            check("vision: rejects image-count mismatch", True)
        svc.vision = None


GROUNDING = ("<｜ref｜>", "<｜/ref｜>", "<｜box｜>", "<｜/box｜>", "<｜point｜>", "<｜/point｜>", "<｜polygon｜>", "<｜/polygon｜>")


def t_special_fields(svc):
    """1.0 (1214's encoding.py, Straydog 8126db4): an added token's text is text in EVERY field written into the prompt
    - call argument names and values, tool names, the tools' JSON (property names too) - and the eight grounding
    markers stay markers in an assistant turn (content, reasoning, call arguments) and are text anywhere else."""
    tok = svc.tok
    check("the eight grounding markers are the encoder's", set(GROUNDING) == set(E._GROUNDING_TOKENS))

    def call(name, args, ascii_json=False):   # ascii_json None: the arguments as an object (the HTTP routes parse them)
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": name, "arguments": args if ascii_json is None else json.dumps(args, ensure_ascii=ascii_json)}}]}

    def conv(s, where, ascii_json=False):
        """`s` written in one field: (messages, tools)."""
        tools = [{"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}]
        head = [{"role": "user", "content": "go"}]
        result = {"role": "tool", "tool_call_id": "c1", "content": "r"}
        if where == "argument value":
            return head + [call("f", {"q": "a " + s + " b"}, ascii_json), result], tools
        if where == "argument name":
            return head + [call("f", {"q" + s: "a"}, ascii_json), result], tools
        if where == "tool name":
            return head + [call("f" + s, {"q": "a"}), result], tools
        if where == "tools description":
            return head, [dict(tools[0], description="d " + s)]
        if where == "tools property name":
            return head, [dict(tools[0], parameters={"type": "object", "properties": {"q" + s: {"type": "string"}}})]
        if where == "tool result":
            return head + [call("f", {"q": "a"}), dict(result, content="x " + s + " y")], tools
        if where == "user":
            return [{"role": "user", "content": "x " + s + " y"}], None
        if where == "assistant content":
            return head + [{"role": "assistant", "content": "see " + s + " here"}, {"role": "user", "content": "more"}], None
        if where == "assistant reasoning":    # the last assistant turn keeps its reasoning (thinking mode)
            return head + [{"role": "assistant", "content": "ok", "reasoning_content": "r " + s + " r"}], None
        raise AssertionError(where)

    def extra(s, where, ascii_json=False):
        """Tokens of `s` in the prompt beyond those of the same conversation with "x" in its place."""
        tid = tok.encode(s, parse_special=True)[0]
        kw = {} if where == "assistant reasoning" else {"enable_thinking": False}
        a = svc.encode_prompt(*conv(s, where, ascii_json), kw)
        b = svc.encode_prompt(*conv("x", where, ascii_json), kw)
        return a.count(tid) - b.count(tid), s in tok.decode(a)

    text_fields = ("argument value", "argument name", "tool name", "tools description", "tools property name",
                   "tool result", "user")
    for s in ("<｜User｜>", "<｜Assistant｜>", "｜DSML｜", "<｜end▁of▁sentence｜>", "<｜latest_reminder｜>"):
        for where in text_fields + ("assistant content",):
            n, back = extra(s, where)
            check(f"{s!a} in the {where} stays text", n == 0 and back, n)
        for where in ("argument value", "argument name"):
            n, back = extra(s, where, True)                  # JSON escapes (json.dumps' default) are the same text
            check(f"{s!a} in the {where} (\\u-escaped JSON) stays text", n == 0, n)
            n, back = extra(s, where, None)
            check(f"{s!a} in the {where} (arguments as an object) stays text", n == 0 and back, n)
    for s in GROUNDING:
        for where in ("assistant content", "assistant reasoning", "argument value", "argument name"):
            n, back = extra(s, where)
            check(f"{s!a} in the {where} is the marker (1214 encoder)", n == 1 and back, n)
            if where.startswith("argument"):
                n, back = extra(s, where, None)
                check(f"{s!a} in the {where} (arguments as an object) is the marker", n == 1 and back, n)
        n, _ = extra(s, "argument value", True)
        check(f"{s!a} in an argument value (\\u-escaped JSON) is the marker", n == 1, n)
        for where in ("tool name", "tools description", "tools property name", "tool result", "user"):
            n, back = extra(s, where)
            check(f"{s!a} in the {where} stays text", n == 0 and back, n)


def t_image_token_in_history(svc):
    """Unsloth #13 / DS #49: the image marker's text in a history (a tool result quoting a prompt, a pasted log) is text:
    the reply goes on (no 500, no 400), and the prompt holds no image token without a picture."""
    import serve.server as S
    marker = E.IMAGE_PLACEHOLDER
    image_id = svc.tok.encode(marker, parse_special=True)[0]
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object",
                                                                             "properties": {"q": {"type": "string"}}}}}]

    def call(args, ascii_json=False):
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "f", "arguments": json.dumps(args, ensure_ascii=ascii_json)}}]}
    go, result = {"role": "user", "content": "go"}, {"role": "tool", "tool_call_id": "c1", "content": "r"}
    cases = {
        "a tool result": [go, call({"q": "a"}), dict(result, content="x " + marker + " y"), {"role": "user", "content": "and?"}],
        "the user's text": [{"role": "user", "content": "x " + marker + " y"}],
        "a user text part": [{"role": "user", "content": [{"type": "text", "text": "x " + marker}]}],
        "the system text": [{"role": "system", "content": "s " + marker}, {"role": "user", "content": "hi"}],
        "an assistant answer": [go, {"role": "assistant", "content": "x " + marker}, {"role": "user", "content": "more"}],
        "an assistant's reasoning": [go, {"role": "assistant", "content": "ok", "reasoning_content": "x " + marker},
                                     {"role": "user", "content": "more"}],
        "a call's argument": [go, call({"q": marker}), result],
        "a call's argument (\\u-escaped JSON)": [go, call({"q": marker}, True), result],
        "a call's argument name": [go, call({"q" + marker: "a"}), result],
    }
    svc2 = S.Service(S.MockEngine(svc.tok, "fine"), svc.tok, D.Ds41Template())
    httpd = S.serve(svc2, port=0)
    port = httpd.server_address[1]
    try:
        for what, msgs in cases.items():
            for effort in ("none", "high"):
                try:
                    r = post(port, "/v1/chat/completions", {"model": "x", "messages": msgs, "tools": tools,
                                                            "max_tokens": 8, "reasoning_effort": effort})
                    m = r["choices"][0]["message"]   # the mock's "fine" is the answer, or the thinking with effort on
                    status, text = 200, m.get("content") if effort == "none" else m.get("reasoning_content")
                except urllib.error.HTTPError as e:
                    status, text = e.code, e.read().decode()[:200]
                check(f"image marker in {what} (effort {effort}): a reply, as text",
                      status == 200 and text == "fine" and svc2.engine.last_prompt.count(image_id) == 0,
                      (status, text, svc2.engine.last_prompt.count(image_id)))
        try:
            r = post(port, "/v1/messages", {"model": "x", "max_tokens": 8, "tools": [{"name": "f", "input_schema": {"type": "object"}}],
                                            "messages": [go, {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "f", "input": {"q": "a"}}]},
                                                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "x " + marker}]}]})
            status = 200
        except urllib.error.HTTPError as e:
            status = e.code
        check("image marker in an Anthropic tool_result: a reply", status == 200 and svc2.engine.last_prompt.count(image_id) == 0, status)
    finally:
        httpd.shutdown()
        httpd.server_close()


def t_empty_invoke():
    """Basalt #3242: a call with no parameters closes as `">\\n\\n</｜DSML｜ invoke>` (DeepSeek's encoder writes it so):
    one call with empty arguments, as DeepSeek's parser reads it, at any split, with or without thinking."""
    tools = [{"name": "get_time", "description": "now", "parameters": {"type": "object", "properties": {}}}]
    rendered = E.encode_messages([{"role": "user", "content": "time?"}, {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "get_time", "arguments": "{}"}}]}], thinking_mode="chat")
    check("DeepSeek's encoder writes a call without arguments as name=...>\\n\\n</invoke>",
          f'{D.INVOKE_OPEN} name="get_time">\n\n{D.INVOKE_CLOSE}' in rendered)
    for gap in ("\n\n", "\n"):
        body = f'\n\n{D.CALLS_OPEN}\n{D.INVOKE_OPEN} name="get_time">{gap}{D.INVOKE_CLOSE}\n{D.CALLS_CLOSE}'
        for thinking in (True, False):
            text = ("plan" + E.thinking_end_token if thinking else "") + "Checking." + body
            ref = E.parse_message_from_completion_text(text + E.eos_token, "thinking" if thinking else "chat")
            ref_calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in ref["tool_calls"]]
            bad = []
            for step in range(1, len(text) + 1, 3):
                p, ev = F.OutputParser(thinking=thinking, tools=tools), []
                for i in range(0, len(text), step):
                    ev += p.feed(text[i:i + step])
                ev += p.finish()
                calls = [(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"]
                content = "".join(e.text for e in ev if e.kind == "content")
                if calls != [("get_time", {})] or calls != ref_calls or content.strip() != "Checking.":
                    bad.append((step, calls, content))
            check(f"a call without parameters ({gap!r} before its end) = one call, empty arguments (thinking={thinking})",
                  not bad, bad[:1] or ref_calls)


def parsed(text, step, tools=FLAT, thinking=False, reason="stop", token=False):
    """`text` through the parser, `step` characters at a time -> (thinking, answer, [(call name, arguments)])."""
    p, evs = F.OutputParser(thinking=thinking, tools=tools), []
    if token:                                # as the server feeds it: only the end-of-thinking token ends the thinking
        p.end_tokens = 0
    for i in range(0, len(text), step):
        evs += p.feed(text[i:i + step])
    evs += p.finish(reason)
    return (*("".join(e.text for e in evs if e.kind == k) for k in ("reasoning", "content")),
            [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])


def every_split(name, text, want, **kw):
    """The same result whole, at every step and with one cut at every position."""
    bad = [(s, got) for s in (*range(1, 24), 4096) for got in [parsed(text, s, **kw)] if got != want]
    for cut in range(1, len(text)):
        p = F.OutputParser(thinking=kw.get("thinking", False), tools=kw.get("tools", FLAT))
        evs = p.feed(text[:cut]) + p.feed(text[cut:]) + p.finish(kw.get("reason", "stop"))
        got = (*("".join(e.text for e in evs if e.kind == k) for k in ("reasoning", "content")),
               [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])
        if got != want:
            bad.append((f"cut {cut}", got))
    check(name, not bad, (len(bad), bad[:1]))


SUBMIT = {"name": "submit", "description": "finish", "parameters": {"type": "object", "properties": {}}}


def t_self_closing_invoke():
    """vLLM #77892 / SGLang #23915: `<｜DSML｜ invoke name="submit"/>` is a whole call without arguments, and the call after
    it is read as if the first had been closed the usual way; quoted in code, in prose or in a value it is text."""
    tools, inv = [*FLAT, SUBMIT], lambda end: f'{D.INVOKE_OPEN} name="submit"{end}'
    block = lambda body: f"\n\n{D.CALLS_OPEN}\n{body}\n{D.CALLS_CLOSE}"      # noqa: E731
    read = dsml([("read_file", {"path": "a.txt", "lines": 3})]).split(D.CALLS_OPEN + "\n")[1].split("\n" + D.CALLS_CLOSE)[0]
    submit, reads = ("submit", {}), ("read_file", {"path": "a.txt", "lines": 3})
    every_split("self-closing call and a whole one, without the calls block", f"Now.\n{inv('/>')}\n\n{read}", ("", "Now.", [submit, reads]),
                tools=tools)
    every_split("two self-closing calls without the calls block", f"Now.\n{inv('/>')}\n{inv('/>')}\n", ("", "Now.", [submit, submit]), tools=tools)
    shown = f"\n{inv('/>')}\nis how it ends."
    got = parsed(read + shown, 5, tools=tools)
    check("self-closing call that is shown after a call: text", got[2] == [reads] and got[1].strip() == shown.strip(), got)
    got = parsed(block(read) + "\nSee " + inv("/>"), 5, tools=tools)
    check("self-closing call at the end of a sentence after a calls block: text", got[2] == [reads] and got[1] == "See " + inv("/>"), got)
    for end in ("/>", " />", " / >"):
        every_split(f"self-closing call {end!r} alone", "Done." + block(inv(end)), ("", "Done.", [submit]), tools=tools)
    every_split("self-closing call before another", block(inv("/>") + "\n" + read), ("", "", [submit, reads]), tools=tools)
    every_split("self-closing call after another", block(read + "\n" + inv("/>")), ("", "", [reads, submit]), tools=tools)
    every_split("two self-closing calls on one line", block(inv("/>") + inv("/>")), ("", "", [submit, submit]), tools=tools)
    every_split("self-closing call without the calls block", "Done.\n" + inv("/>"), ("", "Done.", [submit]), tools=tools)
    every_split("self-closing call after a call that was not closed",
                block(read.replace("\n" + D.INVOKE_CLOSE, "") + "\n" + inv("/>")), ("", "", [reads, submit]), tools=tools)
    every_split("self-closing call without the token", block('< invoke name="submit"/>'), ("", "", [submit]), tools=tools)
    for name, text in (("a code fence", f"So:\n```\n{inv('/>')}\n```\nThat is it."),
                       ("inline code", f"Write `{inv('/>')}` to finish."),
                       ("prose", f"Write {inv('/>')} to finish."),
                       ("prose, on its own line", f"To finish, the agent writes\n{inv('/>')}\non its own line."),
                       ("prose, two on their own lines", f"Either\n{inv('/>')}\n{inv('/>')}\nends it."),
                       ("prose, before another tag", f"It is\n{inv('/>')}\n<br> and so on."),
                       ("a Markdown list", f"1. End with:\n   {inv('/>')}\n2. Done."),
                       ("an indented code block", f"So:\n\n    {inv('/>')}\n\nThat is it.")):
        every_split(f"self-closing call in {name} is text", text, ("", text, []), tools=tools)
        got = parsed(text + block(read), 5, tools=tools)
        check(f"... and the call after it is whole ({name})", got[1:] == (text, [reads]), got)
    for value in (f"x {inv('/>')} y", inv("/>"), f"{inv('/>')}\n{read}\n"):
        want = [("read_file", {"path": value})]
        every_split("self-closing call in a value is the value's text", dsml(want), ("", "", want), tools=tools)
    text = block(f'<{E.dsml_token} invoke/>')
    check("an invoke tag without a name is no call", parsed(text, 7, tools=tools)[2] == [], parsed(text, 7, tools=tools))


def t_calls_tags_in_thinking():
    """The calls block's own tags in the thinking are its text and stay as written (clients send the thinking back, and the
    model copies from it); only the markup of a call that runs is dropped.  In an argument's value they are the value."""
    o, cl, end = D.CALLS_OPEN, D.CALLS_CLOSE, E.thinking_end_token
    tools, submit = [*FLAT, SUBMIT], ("submit", {})
    quoted = f'{o}\n{D.INVOKE_OPEN} name="submit">\n{D.INVOKE_CLOSE}\n{cl}'
    real = f'\n\n{o}\n{D.INVOKE_OPEN} name="submit"/>\n{cl}'
    for name, plan in (("both, in a fence", f"Copy:\n```\n{quoted}\n```\nexactly."), ("inline", f"It opens with `{o}` and ends with {cl}."),
                       ("a list", f"Lines:\n- blank\n- {o}\n- {cl}\nDone."), ("a call that is discussed", f"plan\n{quoted}\nis text."),
                       ("the opening tag alone", f"First\n{o}\n\nthen the rest."), ("at the start", f"{o} is a tag."),
                       ("two opening tags", f"{o}{o} twice")):
        every_split(f"calls tags in the thinking stay ({name})", plan + end + "ok", (plan, "ok", []), tools=tools, thinking=True)
        every_split(f"... and the answer's call runs ({name})", plan + end + real, (plan, "", [submit]), tools=tools, thinking=True)
    for tag in (o, cl):
        every_split("a calls tag that ends the thinking stays", "plan " + tag + end + "ok", ("plan " + tag, "ok", []), tools=tools, thinking=True)
        got = parsed("plan " + tag, 3, tools=tools, thinking=True)
        check("a calls tag at the end of a cut turn stays", got == ("plan " + tag, "", []), got)
    value = f"a\n\n{quoted}\n\n{end} b\n{cl}"
    want = [("read_file", {"path": value})]
    every_split("calls tags in a value are the value's text", "plan" + end + dsml(want), ("plan", "", want), tools=tools, thinking=True)
    got = parsed("plan" + real, 4, tools=tools, thinking=True)
    check("the markup of a call that runs from the thinking is dropped", got[2] == [submit] and "DSML" not in got[0], got)


def t_call_in_thinking():
    """#804 / #1058 in DSML (vLLM #68114): a complete call of a declared tool written inside the thinking is run when it
    starts a line outside code and nothing follows it before the thinking or the turn ends.  Else it stays thinking."""
    tools, end = [*FLAT, SUBMIT], E.thinking_end_token
    want = ("read_file", {"path": "a.txt", "lines": 3})
    call = dsml([want]).lstrip("\n")
    bare = call[len(D.CALLS_OPEN) + 1:-len(D.CALLS_CLOSE) - 1]
    short = f'{D.CALLS_OPEN}\n{D.INVOKE_OPEN} name="submit"/>\n{D.CALLS_CLOSE}'
    two = dsml([want, ("submit", {})]).lstrip("\n")

    def runs(name, text, calls, answer=""):
        for token in (False, True):                  # the end of the thinking as text, and as the token the server counts
            bad = []
            for step in (1, 2, 3, 7, 50, 4096):
                if not token:
                    r, c, k = parsed(text, step, tools=tools, thinking=True)
                else:
                    p, evs, (thought, tag, rest) = F.OutputParser(thinking=True, tools=tools), [], text.partition(end)
                    p.end_tokens = 0
                    for i in range(0, len(thought), step):
                        evs += p.feed(thought[i:i + step])
                    if tag:
                        p.end_tokens += 1
                        evs += p.feed(tag)
                    for i in range(0, len(rest), step):
                        evs += p.feed(rest[i:i + step])
                    evs += p.finish("stop")
                    r, c = ("".join(e.text for e in evs if e.kind == k) for k in ("reasoning", "content"))
                    k = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
                if (k, c) != (calls, answer) or not r.startswith("plan") or (
                        "invoke" in r) != (text.count("invoke") > 2 * len(calls)) and "submit" not in text:
                    bad.append((step, r, c, k))
            check(f"{name} ({'token' if token else 'text'})", not bad, bad[:1])

    for what, body, calls in (("a call", call, [want]), ("a call without the calls block", bare, [want]),
                              ("a self-closing call", short, [("submit", {})]), ("two calls", two, [want, ("submit", {})])):
        for how, tail in (("the end of the turn", ""), ("a line break", "\n"), ("</think>", "\n" + end)):
            runs(f"{what} in the thinking, then {how}: run", "plan\n\n" + body + tail, calls)
    # the thinking only discussed it when an answer follows: never run, and the answer's own call is the only one
    for what, body in (("a call", call), ("a call without the calls block", bare), ("a self-closing call", short), ("two calls", two)):
        runs(f"{what} in the thinking, then an answer: thinking", "plan\n" + body + "\n" + end + "ok", [], "ok")
        runs(f"{what} in the thinking, then the answer's own call", "plan\n" + body + "\n" + end + "\n\n" + short, [("submit", {})])
        runs(f"{what} in the thinking, then a leftover closing tag", "plan\n" + body + "\n" + end + D.INVOKE_CLOSE, [])
        runs(f"{what} in the thinking, introduced as an example: thinking", "plan. The format is:\n" + body + "\n" + end, [])
    p = F.OutputParser(thinking=True, tools=tools)
    p.feed("plan\n" + call + "\n" + end + "\n\n")
    kinds = [(e.kind, e.text[-3:]) for e in p.feed("So")]
    check("the answer's first text does not wait for the held call", kinds[0][0] == "reasoning" and kinds[-1] == ("content", "So"), kinds)
    other = call.replace("read_file", "delete_all")
    broken = call.replace(D.INVOKE_CLOSE + "\n", "")
    for name, text in (("mid-sentence", "plan: " + call), ("block opened mid-sentence", "plan: " + call.replace("\n", "\n\n", 1)),
                       ("mid-sentence without the block", "plan: " + bare), ("undeclared", "plan\n" + other),
                       ("in a fence", f"plan\n```\n{call}\n```"), ("in an open fence", f"plan\n```\n{call}"),
                       ("in inline code", f"plan `{call}`"), ("in inline code over lines", f"plan `\n{call}\n`"),
                       ("in an indented block", "plan\n\n    " + call.replace("\n", "\n    ")),
                       ("followed by text", f"plan\n{call}\nbut first a look."), ("a quote", "plan\n> " + call),
                       ("its end left out", "plan\n" + broken), ("its value's end left out", "plan\n" + call.replace(D.P_CLOSE, "")),
                       ("cut", "plan\n" + call[:-len(D.CALLS_CLOSE) - 5]), ("self-closing mid-sentence", "plan: " + short),
                       ("self-closing, followed by text", f"plan\n{short}\nis how it ends.")):
        runs(f"a call in the thinking, {name}: thinking", text, [])
        runs(f"a call in the thinking, {name}, then an answer: thinking", text + "\n" + end + "ok", [], "ok")
    for reason in ("length", "cancel", "error"):
        got = parsed("plan\n" + call, 7, tools=tools, thinking=True, reason=reason)
        check(f"a call in the thinking of a turn cut by {reason}: thinking", got[2] == [] and "a.txt" in got[0], got)
    got = parsed("plan\n" + call, 7, tools=[], thinking=True)
    check("a call in the thinking without tools: thinking", got[2] == [], got)
    got = parsed("plan\n" + broken, 7, tools=tools, thinking=True)
    check("a call left as thinking has no character of ours in it", not re.search("[\ue000-\uf8ff]", got[0]), got[0])


def t_wrapped_arguments():
    """SGLang #38924 / vLLM #71135: all arguments inside one parameter "arguments" or "input" that the tool does not
    declare are the tool's arguments.  SGLang #59012: a number JSON cannot hold (1e999, NaN) stays the text it is."""
    schema = lambda **p: {"type": "object", "properties": {k: {"type": v} for k, v in p.items()}}      # noqa: E731
    tools = [*FLAT, SUBMIT, {"name": "wrap", "parameters": schema(arguments="object")}, {"name": "free", "parameters": {"type": "object"}},
             {"name": "text", "parameters": schema(input="string")}, {"name": "bare"},
             {"name": "calc", "parameters": {"type": "object", "properties": {"x": {"type": "number"}, "any": {}, "s": {"type": "string"}}}}]

    def args(tool, *params):
        body = "\n".join(f'{D.P_OPEN} name="{k}" string="{s}">{v}{D.P_CLOSE}' for k, v, s in params)
        text = f'{D.CALLS_OPEN}\n{D.INVOKE_OPEN} name="{tool}">\n{body}\n{D.INVOKE_CLOSE}\n{D.CALLS_CLOSE}'
        got = parsed(text, 7, tools=tools)[2]
        return got[0][1] if len(got) == 1 and got[0][0] == tool else got
    whole = '{"path": "a.txt", "lines": 3}'
    for name in ("arguments", "input"):
        for s in ("true", "false"):
            got = args("read_file", (name, whole, s))
            check(f"wrapped in {name}, string={s}: unwrapped", got == {"path": "a.txt", "lines": 3}, got)
        got = args("submit", (name, "{}", "false"))
        check(f"an empty {name} for a tool without parameters: no arguments", got == {}, got)
    for what, tool, params, want in (
            ("a declared parameter", "wrap", [("arguments", '{"arguments": {}}', "false")], {"arguments": {"arguments": {}}}),
            ("a declared text parameter", "text", [("input", '{"input": "x"}', "true")], {"input": '{"input": "x"}'}),
            ("an undeclared key inside", "read_file", [("arguments", '{"path": "a", "x": 1}', "false")], {"arguments": {"path": "a", "x": 1}}),
            ("a list", "read_file", [("arguments", '["path"]', "false")], {"arguments": ["path"]}),
            ("text", "read_file", [("input", "path", "true")], {"input": "path"}),
            ("text that is cut JSON", "read_file", [("input", '{"path": "a', "true")], {"input": '{"path": "a'}),
            ("another parameter beside it", "read_file", [("path", "b", "true"), ("input", '{"path": "a"}', "true")],
             {"path": "b", "input": '{"path": "a"}'}),
            ("another undeclared name", "read_file", [("params", '{"path": "a"}', "false")], {"params": {"path": "a"}}),
            ("a tool that lists no parameters", "free", [("input", "{}", "false")], {"input": {}}),
            ("a tool without a schema", "bare", [("input", '{"a": 1}', "false")], {"input": {"a": 1}}),
            ("an undeclared tool", "nope", [("input", '{"path": "a"}', "false")], {"input": {"path": "a"}})):
        got = args(tool, *params)
        check(f"not unwrapped: {what}", got == want, got)
    for value in ("1e999", "-1e999", "NaN", "Infinity", "-Infinity", "[1, 1e999]", '{"a": NaN}'):
        got = args("calc", ("x", value, "false"), ("any", value, "false"))
        check(f"a number JSON cannot hold stays text: {value}", got == {"x": value, "any": value}, got)
    got = args("read_file", ("arguments", '{"path": "a", "lines": 1e999}', "false"))
    check("... also inside wrapped arguments", got == {"arguments": '{"path": "a", "lines": 1e999}'}, got)
    got = args("calc", ("x", "1e30", "false"), ("any", "-0.5", "false"), ("s", "12", "false"))
    check("other numbers are numbers, and a declared text stays text", got == {"x": 1e30, "any": -0.5, "s": "12"}, got)


def t_unfinished_later_call():
    """A reply that stops inside a later call: the calls before it are sent, the unfinished one's markup is not shown but
    logged.  A reply whose only call is unfinished keeps its text, and so does text that only looks like a tag."""
    tools, read = [*FLAT, SUBMIT], ("read_file", {"path": "a.txt", "lines": 3})
    two = "Look." + dsml([read, ("read_file", {"path": "b < c.txt", "lines": 4})])
    first = two.index(D.INVOKE_CLOSE) + len(D.INVOKE_CLOSE)
    last = two.rindex(D.INVOKE_CLOSE) + len(D.INVOKE_CLOSE)
    quiet, log = contextlib.redirect_stdout, io.StringIO()
    bad = []
    with quiet(log):
        for cut in range(first, last):
            for step in (1, 7, 4096):
                got = parsed(two[:cut], step, tools=tools)
                if (got[1].rstrip("\n"), got[2]) != ("Look.", [read]):
                    bad.append((two[:cut][-40:], step, got))
    check("a reply that stops anywhere inside its second call shows no markup", not bad, (len(bad), bad[:2]))
    lines = [x for x in log.getvalue().splitlines() if "unfinished tool call" in x]
    check("... and says so in the log, without the tool's name", any('its tool named' in x and 'read_file' not in x for x in lines) and log.getvalue().isascii()
          and "DSML-looking text" not in log.getvalue(), lines[:1] or log.getvalue()[:200])
    log = io.StringIO()
    with quiet(log):
        got = parsed(two[:-9], 7, tools=tools)
    check("a second call that is whole is sent, whatever ends the block", len(got[2]) == 2 and got[1] == "Look." and
          "unfinished tool call" not in log.getvalue(), (got, log.getvalue()))
    log = io.StringIO()
    with quiet(log):
        got = parsed("Look." + short_block() + two[5:last - 20], 7, tools=tools)
    check("the calls before it are all sent", got[1:] == ("Look.", [("submit", {}), read]), got)
    one = "Look." + dsml([read])
    for cut in (one.index(D.CALLS_CLOSE) - 5, one.index("a.txt") + 2, one.index("read_file") + 3):
        got = parsed(one[:cut], 7, tools=tools)
        want = one[:cut].replace("\n\n" + D.CALLS_OPEN + "\n", "")
        check(f"an only call that is unfinished stays text (cut {cut})", got[2] == [] and got[1].startswith("Look.<") and
              got[1] == want, (got[1], want))
    whole = "Look." + dsml([read])
    for tail in ("\nSo x <", "\nIf a < b then", f"\nThe tag {D.INVOKE_OPEN} name=\"x\"> opens a call, and so on.",
                 f"\nA `{D.INVOKE_OPEN} name=", "\n< invoke name"):
        got = parsed(whole + tail, 7, tools=tools)
        check(f"text after a whole call stays: {tail[1:30]!r}", got[1].endswith(tail.strip("\n")) and got[2] == [read], got)


def short_block():
    return f'\n\n{D.CALLS_OPEN}\n{D.INVOKE_OPEN} name="submit"/>\n{D.CALLS_CLOSE}'


def api_reply(api, s, tools, stream, messages=None, **kw):
    """One request on `api` of a Served -> (thinking, answer, calls, how it ended), whole or put together from the stream."""
    fns = [t.get("function", t) for t in tools]
    path, body = {
        "chat": ("/v1/chat/completions", {"tools": [{"type": "function", "function": f} for f in fns], "max_tokens": 900}),
        "ollama": ("/api/chat", {"model": "x", "tools": [{"type": "function", "function": f} for f in fns]}),
        "messages": ("/v1/messages", {"max_tokens": 900, "tools": [
            {"name": f["name"], "description": f.get("description", ""), "input_schema": f["parameters"]} for f in fns]}),
        "responses": ("/v1/responses", {"tools": [{"type": "function", **f} for f in fns], "max_output_tokens": 900})}[api]
    body = {**body, "input" if api == "responses" else "messages": messages or [{"role": "user", "content": "go"}],
            "stream": stream, **kw}
    if not stream:
        status, r = s.post(path, body)
        if status != 200:
            return status, r
        if api in ("chat", "ollama"):
            m = r["choices"][0]["message"] if api == "chat" else r["message"]
            read = lambda a: strict_json(a) if api == "chat" else a             # noqa: E731
            return (m.get("reasoning_content") or m.get("thinking") or "", m.get("content") or "",
                    [(c["function"]["name"], read(c["function"]["arguments"])) for c in m.get("tool_calls") or []],
                    r["choices"][0]["finish_reason"] if api == "chat" else r["done_reason"])
        if api == "messages":
            text = lambda kind: "".join(b.get(kind, "") for b in r["content"] if b["type"] == kind)    # noqa: E731
            return text("thinking"), text("text"), [(b["name"], b["input"]) for b in r["content"] if b["type"] == "tool_use"], r["stop_reason"]
        text = lambda kind: "".join(c["text"] for o in r["output"] if o["type"] == kind for c in o.get("content") or [])  # noqa: E731
        return text("reasoning"), text("message"), [(o["name"], strict_json(o["arguments"])) for o in r["output"]
                                                    if o["type"] == "function_call"], r["status"]
    req = urllib.request.Request(f"http://127.0.0.1:{s.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
    thought, answer, calls, ended = "", "", {}, None
    for line in raw.splitlines():
        line = line[6:] if line.startswith("data: ") else line
        if not line.startswith("{"):
            continue
        d = strict_json(line)
        if api == "chat":
            for c in d.get("choices") or []:
                thought += c["delta"].get("reasoning_content") or ""
                answer += c["delta"].get("content") or ""
                for t in c["delta"].get("tool_calls") or []:
                    one = calls.setdefault(t["index"], ["", ""])
                    one[0] += t["function"].get("name") or ""
                    one[1] += t["function"].get("arguments") or ""
                ended = c["finish_reason"] or ended
        elif api == "ollama":
            m = d.get("message") or {}
            thought, answer = thought + (m.get("thinking") or ""), answer + (m.get("content") or "")
            for c in m.get("tool_calls") or []:
                calls[len(calls)] = [c["function"]["name"], json.dumps(c["function"]["arguments"])]
            ended = d.get("done_reason") or ended
        elif api == "messages":
            delta = d.get("delta") or {}
            thought, answer = thought + (delta.get("thinking") or ""), answer + (delta.get("text") or "")
            if (d.get("content_block") or {}).get("type") == "tool_use":
                calls[d["index"]] = [d["content_block"]["name"], ""]
            if "partial_json" in delta:
                calls[d["index"]][1] += delta["partial_json"]
            ended = delta.get("stop_reason") or ended
        else:
            kind = d.get("type")
            if kind == "response.output_text.delta":
                answer += d["delta"]
            elif kind == "response.reasoning_text.delta":
                thought += d["delta"]
            elif kind == "response.output_item.done" and d["item"]["type"] == "function_call":
                calls[len(calls)] = [d["item"]["name"], d["item"]["arguments"]]
            elif kind == "response.completed":
                ended = d["response"]["status"]
    return thought, answer, [(n, strict_json(a or "{}")) for n, a in calls.values()], ended


def strict_json(text):
    def bad(word):
        raise AssertionError(f"not JSON: {word} in {text[:200]}")
    return json.loads(text, parse_constant=bad)


def t_call_routes(tok):
    """The call forms above on every API, whole and streamed, from the scripted model to the client."""
    tools, end = [*FLAT, SUBMIT], E.thinking_end_token
    read, submit = ("read_file", {"path": "a.txt", "lines": 3}), ("submit", {})
    short = f'{D.INVOKE_OPEN} name="submit"/>'
    both = dsml([read]).replace(D.CALLS_OPEN + "\n", D.CALLS_OPEN + "\n" + short + "\n")
    ended = {"chat": "tool_calls", "ollama": "stop", "messages": "tool_use", "responses": "completed"}
    plain = {"chat": "stop", "ollama": "stop", "messages": "end_turn", "responses": "completed"}
    cases = [("a self-closing call before another", "plan" + end + "Look." + both, "plan", "Look.", [submit, read]),
             ("a call at the end of the thinking", "plan" + dsml([read]), "plan", "", [read]),
             ("a call before </think>", "plan" + dsml([read]) + "\n" + end, "plan", "", [read]),
             ("a call the thinking discusses, then an answer", "plan" + dsml([read]) + "\n" + end + "Not run.",
              "plan" + dsml([read]), "Not run.", []),
             ("a call the thinking discusses, then another", "plan" + dsml([read]) + "\n" + end + dsml([submit]),
              "plan" + dsml([read]), "", [submit]),
             ("wrapped arguments", "plan" + end + dsml([("read_file", {"arguments": read[1]})]), "plan", "", [read]),
             ("a number JSON cannot hold", "plan" + end + dsml([read]).replace(">3<", ">1e999<"), "plan", "",
              [("read_file", {"path": "a.txt", "lines": "1e999"})]),
             ("a reply that stops inside its second call", "plan" + end + "Look." + dsml([read, read])[:-60], "plan", "Look.", [read])]
    for name, script, thought, answer, calls in cases:
        with Served(tok, script) as s:
            for api in ended:
                for stream in (False, True):
                    got = api_reply(api, s, tools, stream)
                    check(f"{name} ({api}{', streamed' if stream else ''})", len(got) == 4 and
                          (got[0].strip(), got[1].strip(), *got[2:]) == (thought, answer, calls, (ended if calls else plain)[api]), got)


def t_one_call_from_the_thinking(tok):
    """parallel_tool_calls false: of two calls that end the thinking only the first is sent, as for two in the answer."""
    calls = [("read_file", {"path": f, "lines": 3}) for f in ("a.txt", "b.txt")]
    for what, end in (("", ""), (", then </think>", "\n" + E.thinking_end_token)):
        with Served(tok, "plan" + dsml(calls) + end) as s:
            for stream in (False, True):
                got = [api_reply("chat", s, FLAT, stream, parallel_tool_calls=one)[2] for one in (False, True)]
                check(f"parallel_tool_calls false and two calls in the thinking{what}{' (streamed)' if stream else ''}",
                      got == [calls[:1], calls], got)


def t_unmark_call_without_arguments():
    """1.0 review: putting the grounding markers back in a history call's arguments leaves a call that had no
    `arguments` key without one (it used to gain "arguments": None - a parameter the template rendered)."""
    tags = {**D.F.LITERAL_TAGS, **{g: chr(0x10FF00 + k) for k, g in enumerate(D.GROUNDING)}}
    ref = D.GROUNDING[0]
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "see " + ref + "x", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_time"}},
                {"id": "c2", "type": "function", "function": {"name": "f", "arguments": json.dumps({"q": ref})}}]}]
    out, _, changed = D._mark_literals_ds41(msgs, None, tags)
    calls = out[1]["tool_calls"]
    args = calls[1]["function"].get("arguments")
    args = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)   # marking may parse them
    check("history call without arguments: no arguments key added by the unmark step",
          changed and "arguments" not in calls[0]["function"], calls[0])
    check("history call with arguments: the grounding marker is put back",
          ref in args and out[1]["content"] == "see " + ref + "x", calls[1])


def t_think_end_in_answer():
    """1.0 (Straydog b6a912f / 44dfcf5): the end-of-thinking token again after the answer has started ends the reply
    there (it used to reach the client as text and the model wrote its answer again) - not inside a call's value, in code,
    quoted, or before any answer.  Opt-in: STRATA_THINK_END_STOP unset or 0 keeps the old text (the default), 1 turns
    the guard on."""
    import serve.server as S
    T = E.thinking_end_token
    tok = S.ByteTokenizer()
    tok.SPECIALS = tok.SPECIALS + [E.eos_token, T]
    tok.ALWAYS = (T,)                                   # DeepSeek's </think>: one user-defined token, matched as text too
    tools = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
        "content": {"type": "string"}}}}}]
    cases = [   # (what, thinking, script, content wanted, calls wanted, ends here)
        ("after the answer", True, "plan" + T + "\n\nThe answer is 4." + T + "\n\nThe answer is 4. Again.",
         "The answer is 4.", 0, True),
        ("with thinking off", False, "Hello." + T + "Hello again.", "Hello.", 0, True),
        ("after a call", True, "plan" + T + dsml([("write", {"content": "a"})]) + T + "more", "", 1, True),
        ("inside a call's value", True, "plan" + T + dsml([("write", {"content": "a" + T + "b"})]), "", 1, False),
        ("in a code block", True, "plan" + T + "Tag:\n```\n" + T + "\n```\nDone.", "Tag:\n```\n" + T + "\n```\nDone.", 0, False),
        ("first line in a ~~~ block", True, "plan" + T + "Tag:\n~~~\n" + T + "\n~~~\nDone.",
         "Tag:\n~~~\n" + T + "\n~~~\nDone.", 0, False),
        ("first line in a ```` block", True, "plan" + T + "Tag:\n````\n" + T + "\n````\nDone.",
         "Tag:\n````\n" + T + "\n````\nDone.", 0, False),
        ("right after a closing ~~~", True, "plan" + T + "Code:\n~~~\nx\n~~~\n" + T + "\nCode again.",
         "Code:\n~~~\nx\n~~~", 0, True),
        ("right after a closing ````", True, "plan" + T + "Code:\n````\nx\n````\n" + T + "\nCode again.",
         "Code:\n````\nx\n````", 0, True),
        ("quoted", True, "plan" + T + "The tag `" + T + "` ends it.", "The tag `" + T + "` ends it.", 0, False),
        ("before any answer (thinking off)", False, T + "Hi.", None, 0, False),
    ]
    def ask(svc, thinking=True):
        httpd = S.serve(svc, port=0)
        try:
            r = post(httpd.server_address[1], "/v1/chat/completions", {
                "model": "x", "max_tokens": 4096, "tools": tools, "messages": [{"role": "user", "content": "q"}],
                "reasoning_effort": "high" if thinking else "none"})
            return r["choices"][0]["message"]
        finally:
            httpd.shutdown()
            httpd.server_close()

    saved = os.environ.pop("STRATA_THINK_END_STOP", None)
    try:
        # the default (unset): off - an answer that names the tag unquoted comes through whole
        sentence = "The model emits " + T + " at the end."
        svc = S.Service(S.MockEngine(tok, "plan" + T + sentence, max_context=1 << 20), tok, D.Ds41Template())
        check("V4.1: the end of thinking is one token (token mode), the guard off by default",
              svc.think_end_id is not None and getattr(svc, "think_end_stops_answer", None) is False,
              (svc.think_end_id, getattr(svc, "think_end_stops_answer", None)))
        content = ask(svc).get("content") or ""
        check("guard off by default: an answer that writes </think> unquoted comes through whole",
              content.strip() == sentence, content)
        for val, want_on in (("0", False), ("1", True)):
            os.environ["STRATA_THINK_END_STOP"] = val
            svc = S.Service(S.MockEngine(tok, "x", max_context=1 << 20), tok, D.Ds41Template())
            check(f"STRATA_THINK_END_STOP={val}: guard {'on' if want_on else 'off'}",
                  getattr(svc, "think_end_stops_answer", None) is want_on, getattr(svc, "think_end_stops_answer", None))
        os.environ["STRATA_THINK_END_STOP"] = "1"
        svc = S.Service(S.MockEngine(tok, "plan" + T + sentence, max_context=1 << 20), tok, D.Ds41Template())
        content = ask(svc).get("content") or ""
        check("guard on (opt-in): the unquoted tag ends the reply (the cost the default avoids)",
              content.strip() == "The model emits", content)
    finally:
        os.environ.pop("STRATA_THINK_END_STOP", None)
        if saved is not None:
            os.environ["STRATA_THINK_END_STOP"] = saved
    for what, thinking, script, want, ncalls, ends in cases:
        for on in (True, False):
            svc = S.Service(S.MockEngine(tok, script, max_context=1 << 20), tok, D.Ds41Template())
            svc.think_end_stops_answer = on
            httpd = S.serve(svc, port=0)
            try:
                r = post(httpd.server_address[1], "/v1/chat/completions", {
                    "model": "x", "max_tokens": 4096, "tools": tools, "messages": [{"role": "user", "content": "q"}],
                    "reasoning_effort": "high" if thinking else "none"})
                msg = r["choices"][0]["message"]
                content, calls = msg.get("content") or "", msg.get("tool_calls") or []
                if on and ends:
                    ok = content.strip() == want and len(calls) == ncalls and "again" not in content.lower() \
                        and "more" not in content
                elif on and what == "inside a call's value":
                    ok = len(calls) == 1 and json.loads(calls[0]["function"]["arguments"])["content"] == "a" + T + "b"
                elif on and want is None:
                    ok = content.strip() != ""
                elif on:
                    ok = content.strip() == want and len(calls) == ncalls
                else:                                   # off: the old behaviour, the tag is text and the reply goes on
                    ok = not ends or T in content
                check(f"second </think> {what}: {'ends the reply' if on and ends else 'goes on'} (guard {'on' if on else 'off'})",
                      ok, (content, calls))
            finally:
                httpd.shutdown()
                httpd.server_close()


def t_port_taken():
    for bind in ("0.0.0.0", "127.0.0.1"):
        with socket.socket() as s:
            s.bind((bind, 0))
            s.listen()
            port = s.getsockname()[1]
            for host in ([], ["--host", "0.0.0.0"]):
                got = D._port_taken(["x", "--port", str(port)] + host)
                check(f"port taken: a listener on {bind}, start with {host or 'no --host'}", got == port, got)
    got = D._port_taken(["x", "--port", str(free_port())])
    check("port taken: no listener", got is None, got)


def t_parallel_setting():
    """1.0: "parallel" is the other engine's option (--batch N, which ds41_generate refuses): the model starts without
    it, and one line says so."""
    for n in (4, "4", True):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            args = D.S.engine_args({"args": ["-m", "x.gguf"], "parallel": n})
        said = [x for x in out.getvalue().splitlines() if "parallel" in x]
        check(f"parallel {n!r} is ignored with one message", args == ["-m", "x.gguf"] and len(said) == 1 and "ignored" in said[0],
              (args, said))
    for cfg in ({}, {"parallel": 1}, {"parallel": None}):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            args = D.S.engine_args({"args": ["-m", "x.gguf"], **cfg})
        check(f"no message about parallel for {cfg}", args == ["-m", "x.gguf"] and "parallel" not in out.getvalue(), out.getvalue())


def t_death_note():
    from types import SimpleNamespace

    def note(log, rc, before="", **kw):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "e.log")
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(before + log)
            e = SimpleNamespace(log_path=path, log_start=len(before), proc=SimpleNamespace(poll=lambda: rc), **kw)
            n = D.S.StrataEngine.death_note(e)
        bad = [w for w in ("dmesg", "Q2_0", "Niko1221", "None") if w in n]
        check("death note: no upstream or Linux text", not bad, (bad, n))
        return n
    fault = "ds4_moe: c_stage: unspecified launch failure\n"
    n = note("ds41_generate: ready\n" + fault + "other text\n", 3)
    check("death note: GPU fault", "driver reset" in n and fault.strip() in n and "code 3" in n, n)
    n = note("ds41_generate: cannot open x.gguf\nother text\n", 2, before=fault)
    check("death note: last engine line, not an earlier start's fault",
          "cannot open x.gguf" in n and "code 2" in n and "driver" not in n and "RAM" not in n, n)
    n = note("other text\n", 3221225477)
    check("death note: no engine line", "code 3221225477" in n and "See the log" in n and "RAM" not in n, n)
    n = note("ds41_generate: x\n", 1, last_err="graph compute failed")
    check("death note: the engine's own error first", 0 < n.find("graph compute failed") < n.find("ds41_generate: x"), n)
    n = note("strata serve: no progress for 60 s during a request (issue #29)\n", 134)
    check("death note: hang", "a hang it caught" in n and "#29" not in n, n)
    n = note("", None, silent_note="Add it to github.com/Niko1221/Strata/issues/481.")
    check("death note: the server ended it", n == f"Add it to {D.ISSUES}.", n)
    check("death note: no process, no log", "exited." in D.S.StrataEngine.death_note(SimpleNamespace(log_path=None, proc=None)))


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def post(port, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=60).read())


class Served:
    """The server on a mock engine inside this process (a free port): the requests' prompts can be read back."""

    def __init__(self, tok, script):
        self.svc = D.S.Service(D.S.MockEngine(tok, script), tok, D.Ds41Template())
        self.httpd = D.S.Server(("127.0.0.1", 0), D.S.make_handler(self.svc))
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path, body):
        """-> (HTTP status, the JSON answer); status 0: the connection was dropped without an answer."""
        try:
            return 200, post(self.port, path, body)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
        except OSError as e:
            return 0, repr(e)

    def ask(self, api, messages, **kw):
        """One conversation on "chat", "messages" or "responses" -> (status, thinking, answer, answer JSON)."""
        path, field = {"chat": ("/v1/chat/completions", "messages"), "messages": ("/v1/messages", "messages"),
                       "responses": ("/v1/responses", "input")}[api]
        if api == "messages":
            kw.setdefault("max_tokens", 500)
        status, r = self.post(path, {field: messages, **kw})
        if status != 200:
            return status, None, None, r
        if api == "chat":
            m = r["choices"][0]["message"]
            return status, m.get("reasoning_content") or "", m.get("content") or "", r
        if api == "messages":
            return (status, *("".join(b.get(k, "") for b in r["content"]) for k in ("thinking", "text")), r)
        return (status, *("".join(c["text"] for o in r["output"] if o["type"] == kind for c in o.get("content") or [])
                          for kind in ("reasoning", "message")), r)

    def prompt(self):
        return self.svc.tok.decode(self.svc.engine.last_prompt)


APIS = ("chat", "messages", "responses")


def t_thinking_only(tok):
    """An answer of thinking only (the model stopped there): the next prompt goes on from it, the same on every API."""
    fn, go_on = {"name": "submit", "description": "", "parameters": {"type": "object", "properties": {}}}, {"role": "user", "content": "Go on."}
    tools = {"chat": [{"type": "function", "function": fn}], "responses": [{"type": "function", **fn}],
             "messages": [{"name": "submit", "description": "", "input_schema": fn["parameters"]}]}
    for end in ("", E.thinking_end_token):
        prompts = {}
        for api in APIS:
            with Served(tok, "I think." + end) as s:
                first = [{"role": "user", "content": "Hello?"}]
                *_, r = s.ask(api, first, tools=tools[api])
                held = s.svc.engine.last_prompt + tok.encode("I think." + E.thinking_end_token + E.eos_token, parse_special=True)
                kept = [r["choices"][0]["message"]] if api == "chat" else r["output"] if api == "responses" else [
                    {"role": "assistant", "content": r["content"]}]
                s.ask(api, [*first, *kept, go_on], tools=tools[api])
                prompts[api] = s.prompt()
                check(f"an answer of thinking only stays in the conversation, token by token ({api}, {end or 'no end tag'})",
                      s.svc.engine.last_prompt[:len(held)] == held, prompts[api][-200:])
        check(f"... with the same prompt on every API ({end or 'no end tag'})", len(set(prompts.values())) == 1)


def t_turns(tok):
    """1.0: answers that take turns (here after every token) come out as they do alone: DeepSeek's tool calls, thinking
    and an emoji of several tokens, on every API, streamed and not."""
    from unittest import mock
    emoji = "\U0001f468‍\U0001f469‍\U0001f467 naïve"
    think = f"Plan {emoji}, step one, step two, step three." + E.thinking_end_token
    calls = dsml([("read_file", {"path": "C:/dät\U0001f600a.txt", "lines": [1, 2]})])
    texts = {"ALPHA": think + f"Alpha {emoji} says it all and STO not STOP this.", "BRAVO": think + "I look." + calls,
             "CHARLIE": think + "Charlie goes on and on. " * 5}

    class GoesOn(D.S.MockEngine):
        """Goes on from what the prompt already holds of the answer; the answer is the one its question names."""
        legs = 0

        def generate(self, ids, max_new, sampling, cancel, embeddings=None):
            prompt = tok.decode(ids)
            name = max(texts, key=prompt.rfind)
            all_ids = tok.encode(texts[name], parse_special=True) + tok.encode(E.eos_token, parse_special=True)
            done = next(n for n in range(len(all_ids), -1, -1) if ids[len(ids) - n:] == all_ids[:n])
            type(self).legs += 1
            yield from all_ids[done:][:max_new]

    fn = {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"},
                                                                              "lines": {"type": "array"}}}}
    oai, ant = [{"type": "function", "function": fn}], [{"name": fn["name"], "input_schema": fn["parameters"]}]

    def body(name, field="messages", **kw):
        return {"model": "x", field: [{"role": "user", "content": name + " please"}], **kw}
    think_on = {"type": "enabled", "budget_tokens": 1024}
    jobs = [("/v1/chat/completions", body("BRAVO", tools=oai)), ("/v1/chat/completions", body("ALPHA", stop=["STOP"])),
            ("/v1/messages", body("BRAVO", tools=ant, max_tokens=500, thinking=think_on)),
            ("/v1/responses", body("BRAVO", "input", tools=[{"type": "function", **fn}])),
            ("/api/chat", body("BRAVO", tools=oai)), ("/api/chat", body("CHARLIE", options={"num_predict": 40}))]
    drop = re.compile(r'"(?:id|created|created_at|completed_at|item_id|response_id|call_id|timings|signature|[a-z_]+_duration)"'
                      r': ?(?:"[^"]*"|[0-9.]+|null|\{[^{}]*\})')

    def ask(s, path, b, out, i):
        r = urllib.request.Request(f"http://127.0.0.1:{s.port}{path}", json.dumps(b).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=60) as f:
            out[i] = drop.sub("", f.read().decode())
    with Served(tok, "") as s, mock.patch.multiple(D.S, TURN_COST=0.0, TURN_MIN_LEFT=1, TURN_KEPT_FROM=0), \
            contextlib.redirect_stdout(io.StringIO()):
        s.svc.engine = GoesOn(tok, "")
        for stream in (False, True):
            for group in (jobs[:4], jobs[2:]):
                alone, got = [None] * 4, [None] * 4
                s.svc.turn_s = 0
                for i, (path, b) in enumerate(group):
                    ask(s, path, {**b, "stream": stream}, alone, i)
                GoesOn.legs, s.svc.turn_s = 0, 1e-9
                s.svc.fifo.acquire()
                ts = [threading.Thread(target=ask, args=(s, path, {**b, "stream": stream}, got, i), daemon=True)
                      for i, (path, b) in enumerate(group)]
                for i, t in enumerate(ts):
                    t.start()
                    end = time.monotonic() + 20
                    while s.svc.status["queued"] <= i and time.monotonic() < end:
                        time.sleep(0.005)
                s.svc.fifo.release()
                for t in ts:
                    t.join(60)
                same = [a is not None and a == g for a, g in zip(alone, got)]
                with contextlib.redirect_stdout(sys.__stdout__):
                    check(f"turns: 4 clients at once get what they get alone (stream {stream}, {[p for p, _ in group]})",
                          all(same) and GoesOn.legs > 60, (same, GoesOn.legs, alone, got))
                    check("turns: the call is there", alone[0].count("read_file") >= 1 and "\\ud83d\\ude00a.txt" in alone[0]
                          or "\U0001f600a.txt" in alone[0], alone[0][-600:])
    check("turns are on for this engine", D.S.TURN_SECONDS == 2.0 and D.S.Service(
        D.S.MockEngine(tok, ""), tok, D.Ds41Template()).turn_s == 2.0)


def t_common_start(tok):
    """STRATA_COMMON_START: requests that open with the same long text in the user's message get their restore point at its
    end (sys_end=) from the second one on (=3: the third); "strata_prefix" names it at once.  Off: the system + tools block's
    end, as before."""
    from unittest import mock

    def doc(k):
        return "".join(f"{i} int v{k}_{i} = {i * 7 + k};\n" for i in range(400))

    def ask(k):
        return "".join(f"N{i} | line {i * k} | note {k} of {i * 31 % 17}\n" for i in range(140))

    def n_of(text):
        return len(tok.encode(text))
    A, B = doc(1), doc(2)
    check("common start: the test's texts are long enough", n_of(ask(3)) > 1536 and n_of(A) > 3000)

    @contextlib.contextmanager
    def served(at=3, shared=True):
        with mock.patch.object(D, "COMMON_START", at), mock.patch.object(D.S, "SHARED_PREFIX", shared), Served(tok, "ok") as s:
            got = []
            gen = s.svc.engine.generate

            def generate(ids, max_new, sampling, cancel, embeddings=None):
                got.append(next((int(k[8:]) for k in D.S.StrataEngine.sampling_keys(sampling).split() if k.startswith("sys_end=")), 0))
                return gen(ids, max_new, sampling, cancel, embeddings)
            s.svc.engine.generate = generate

            def send(*messages, api="chat", **kw):
                with contextlib.redirect_stdout(io.StringIO()):
                    status, *_, r = s.ask(api, list(messages), **kw)
                return (got[-1] if status == 200 else -1), s.svc.engine.last_prompt
            yield send

    def U(t):
        return {"role": "user", "content": t}

    def A_(t):
        return {"role": "assistant", "content": t}
    S_ = {"role": "system", "content": "Judge each note."}
    for api in APIS:
        with served() as send:
            _, ids1 = send(U(A + ask(3)), api=api)
            (n2, ids2), rest = send(U(A + ask(4)), api=api), [send(U(A + ask(k)), api=api)[0] for k in (5, 6, 7)]
            common = next(i for i, (x, y) in enumerate(zip(ids1, ids2)) if x != y)
            check(f"common start: =3: nothing before the third request with the same file ({api})", n2 < 100, n2)
            check(f"... the third and later ones name its end, all the same place ({api})", set(rest) == {common} and common > 3000, (common, rest))
            other = [send(U(B + ask(k)), api=api)[0] for k in (8, 9, 10)]
            check(f"... another file starts over ({api})", max(other[:2]) < 100 and other[2] > 3000, other)
            check(f"... and the first is still known ({api})", send(U(A + ask(9)), api=api)[0] == common)
    with served(2) as send:
        sys_end = send(S_, U(A + ask(3)))[0]
        n = send(S_, U(A + ask(4)))[0]
        check("common start =2: at the second request, past the system block", 0 < sys_end < 100 and n > 3000, (sys_end, n))
        check("common start: the same prompt again names the same place", send(S_, U(A + ask(4)))[0] == n)
        check("common start: another system prompt, nothing in common", send({**S_, "content": "Other."}, U(A + ask(3)))[0] < 100)
        got = [send(S_, U(B + q))[0] for q in ("Why?", "How?", "Who?")]
        check("common start: what the engine's snapshot resumes", [D._from_snapshot(*x) for x in (
            (5000, 4990, 5400), (5000, 4100, 5400), (5000, 4090, 5400), (5000, 4600, 4600), (5000, 4000, 9000))]
            == [True, True, False, True, False], [D._from_snapshot(5000, 4100, 5400)])
        check("common start: a short different end is the snapshot's work", got == [sys_end] * 3, got)
        # an agent's turns: each goes on from the last one, or drops what an answer held - no point of their own
        talk = [S_, U(doc(3) + ask(5))]
        send(*talk)
        for k in (6, 7):
            talk += [A_(ask(k)), U("Go on. " + ask(k + 5))]
            n = send(*talk)[0]
            check("common start: a conversation that goes on keeps the block's end", n == sys_end, n)
        n = send(*talk[:2], A_("Short."), *talk[3:])[0]
        check("common start: ... with an earlier answer changed too", n == sys_end, n)
    for at, shared, want in ((0, True, "the block's end"), (2, False, "none")):
        with served(at, shared) as send:
            send(S_, U(A + ask(3)))
            n = send(S_, U(A + ask(4)))[0]
            check(f"common start {at}, restore points {shared}: {want}", (0 < n < 100) if shared else n == 0, n)
    with served(0) as send:      # named by the client: at once, with the switch off too
        n = send(S_, U(A + ask(3)), strata_prefix={"message": 1, "chars": len(A)})[0]
        check("strata_prefix: the restore point is where the client says", abs(n - n_of(A)) < 100, (n, n_of(A)))
        n = send(S_, U(A), U(ask(3)), strata_prefix={"messages": 2})[0]
        check("strata_prefix messages", abs(n - n_of(A)) < 100, (n, n_of(A)))
        check("strata_prefix inside the system block changes nothing", send(S_, U(A), strata_prefix={"tokens": 2})[0] == sys_end)
    rows = [D.array("i", x) for x in ([], [1], [1, 2, 3], [1, 2, 4, 5], [1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 2])]
    check("common start: the length two prompts share", all(
        D._same_start(x, y) == next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y))) for x in rows for y in rows))
    check("common start: the switch", [D._common_start_at(v) for v in (None, "", "0", "off", "1", "2", "3", "9")] == [0, 0, 0, 0, 2, 2, 3, 2])


def t_route_bias(tok):
    """"route_bias" as a plain field of the request, on every API: what the engine is sent, and what the reply says."""
    class Clocked(D.S.MockEngine):
        def generate(self, ids, max_new, sampling, cancel, embeddings=None):
            self.sent = " ".join(k for k in D.S.StrataEngine.sampling_keys(sampling).split() if k.startswith("route_"))
            n = 0
            try:
                for t in super().generate(ids, max_new, sampling, cancel, embeddings):
                    n += 1
                    yield t
            finally:
                self.last = {"generated": n, "prompt_tokens": len(ids), "prompt_ms": 40.0, "decode_ms": 20.0 * n, "finish": "stop"}

    msgs = [{"role": "user", "content": "hi"}]
    apis = {"chat": ("/v1/chat/completions", {"messages": msgs}), "completions": ("/v1/completions", {"prompt": "hi"}),
            "messages": ("/v1/messages", {"messages": msgs, "max_tokens": 50}), "responses": ("/v1/responses", {"input": "hi"}),
            "ollama chat": ("/api/chat", {"messages": msgs}), "ollama generate": ("/api/generate", {"prompt": "hi"})}
    exact = "route_bias=0.0 route_bias_file=0.0"
    cases = [("missing", {}, None, "x", ""), ("null", {"route_bias": None}, None, "x", ""),
             ("0.05", {"route_bias": 0.05}, None, "x", "route_bias=0.05"), ("1", {"route_bias": 1}, None, "x", "route_bias=1.0"),
             ("0 = exact", {"route_bias": 0}, None, "x", exact),
             ("over the name's -exact", {"route_bias": 0.2}, None, "x-exact", "route_bias=0.2"),
             ("over the name's -fast", {"route_bias": 0}, None, "x-fast", exact),
             ("the name alone", {}, None, "x-exact", exact),
             ("under strata_tune", {"route_bias": 0.2}, {"route_bias": 0.3}, "x-exact", "route_bias=0.3"),
             ("0 under strata_tune", {"route_bias": 0}, {"route_bias": 0.3}, "x", "route_bias=0.3"),
             ("0 with strata_tune's file part", {"route_bias": 0}, {"route_bias_file": 0.1}, "x", "route_bias=0.0 route_bias_file=0.1")]
    with Served(tok, "Plan." + E.thinking_end_token + "Hello.") as s, contextlib.redirect_stdout(io.StringIO()):
        s.svc.engine = Clocked(tok, "Plan." + E.thinking_end_token + "Hello.")

        def ask(api, field, tune=None, model="x"):
            path, body = apis[api]
            s.svc.engine.sent = "(not run)"
            body = {"model": model, "stream": False, **body, **({"strata_tune": tune} if tune else {})}
            body = {**body, "options": field} if api.startswith("ollama") else {**body, **field}
            return *s.post(path, body), s.svc.engine.sent
        for api in apis:
            for name, field, tune, model, want in cases:
                if api.startswith("ollama") and tune:      # (Ollama's options have no strata_tune)
                    continue
                status, r, sent = ask(api, field, tune, model)
                with contextlib.redirect_stdout(sys.__stdout__):
                    check(f"route_bias {name} ({api})", (status, sent) == (200, want), (status, sent, r))
            for bad in (-0.1, 1.01, 5, "0.1", True, [0.1], float("nan")):
                status, r, sent = ask(api, {"route_bias": bad})
                with contextlib.redirect_stdout(sys.__stdout__):
                    check(f"route_bias {bad!r} -> 400 ({api})", status == 400 and sent == "(not run)" and "route_bias" in json.dumps(r),
                          (status, sent, r))
            _, _, sent = ask(api, {})
            with contextlib.redirect_stdout(sys.__stdout__):
                check(f"route_bias holds for its request only ({api})", sent == "", sent)
        for api in ("chat", "completions"):
            got = [ask(api, f, t, m)[1]["timings"].get("route_bias") for f, t, m in (
                ({"route_bias": 0.05}, None, "x"), ({}, None, "x-exact"), ({"route_bias": 0.2}, {"route_bias": 0.3}, "x"), ({}, None, "x"))]
            with contextlib.redirect_stdout(sys.__stdout__):
                check(f"timings say the route bias ({api})", got == [0.05, 0.0, 0.3, D._ROUTING[0]], got)
        got = D._reply_bias({}, 0.28, 0.1), D._reply_bias({"route_bias": 0.2}, 0.28, 0.1), D._reply_bias({"route_bias_file": 0.1}, 0.28, 0.1), D._reply_bias({}, 0.1, 0.1)
    check("timings: an answer bias of its own is told, unless the request chose one",
          got == ({"route_bias": 0.28, "route_bias_answer": 0.1}, {"route_bias": 0.2},
                  {"route_bias": 0.28, "route_bias_answer": 0.1}, {"route_bias": 0.1}), got)


def t_focus(tok):
    """"strata_tune": {"focus": x, "focus2": y}, the steering files' strengths: what the engine is sent, streamed or not; 400 outside 0 to 2."""
    class Sent(D.S.MockEngine):
        def generate(self, ids, max_new, sampling, cancel, embeddings=None):
            self.sent = " ".join(k for k in D.S.StrataEngine.sampling_keys(sampling).split() if k.startswith("focus"))
            return super().generate(ids, max_new, sampling, cancel, embeddings)

    msgs = [{"role": "user", "content": "hi"}]
    apis = {"chat": ("/v1/chat/completions", {"messages": msgs}), "completions": ("/v1/completions", {"prompt": "hi"}),
            "messages": ("/v1/messages", {"messages": msgs, "max_tokens": 50}), "responses": ("/v1/responses", {"input": "hi"})}
    out = []
    with Served(tok, "Plan." + E.thinking_end_token + "Hello.") as s, contextlib.redirect_stdout(io.StringIO()):
        s.svc.engine = Sent(tok, "Plan." + E.thinking_end_token + "Hello.")
        for api, (path, body) in apis.items():
            for tune, want in ((None, ""), ({"focus": 0}, "focus=0.0"), ({"focus": 2}, "focus=2.0"), ({"focus": None}, ""),
                               ({"focus": 0.3, "focus2": 0.5}, "focus=0.3 focus2=0.5"), ({"route_bias": 0.2}, "")):
                s.svc.engine.sent = "(not run)"
                status, r = s.post(path, {"model": "x", "stream": False, **body, **({"strata_tune": tune} if tune else {})})
                out.append((f"focus {tune} ({api})", (status, s.svc.engine.sent) == (200, want), (status, s.svc.engine.sent, r)))
            for k in ("focus", "focus2"):
                for bad in (-0.1, 2.01, "1", True, [1], float("nan"), 10 ** 400):
                    for stream in (False, True):
                        s.svc.engine.sent = "(not run)"
                        status, r = s.post(path, {"model": "x", **body, "stream": stream, "strata_tune": {k: bad}})
                        out.append((f"{k} {str(bad)[:9]} -> 400 ({api}, stream {stream})", status == 400 and s.svc.engine.sent == "(not run)" and
                                    f"strata_tune.{k}" in json.dumps(r), (status, s.svc.engine.sent, r)))
    for name, ok, got in out:
        check(name, ok, got)


def t_close_retry(tok):
    """"reasoning_close_retry" (opt-in) with DeepSeek's format: a reply that ends inside its thinking is closed with
    </think> and goes on; off, the client gets the thinking and no answer, as before."""
    question = [{"role": "user", "content": "Say hello"}]
    end = tok.encode(E.thinking_end_token, parse_special=True)
    for on in (False, True):
        for api in APIS:
            with Served(tok, ["I will greet.", "Hello there."]) as s:
                s.svc.reasoning_close_retry = on
                prompts, generate = [], s.svc.engine.generate

                def seen(ids, *a, **k):
                    prompts.append(list(ids))
                    return generate(ids, *a, **k)
                s.svc.engine.generate = seen
                kw = {"thinking": {"type": "enabled", "budget_tokens": 400}} if api == "messages" else {}
                status, thought, text, r = s.ask(api, question, **kw)
                name = f"close retry {'on' if on else 'off'}, {api}"
                check(f"{name}: the answer", (status, thought.strip(), text.strip()) ==
                      (200, "I will greet.", "Hello there." if on else ""), (status, thought, text, r))
                if on:
                    check(f"{name}: goes on from the same prompt", len(prompts) == 2 and prompts[1] ==
                          prompts[0] + tok.encode("I will greet.") + end, [tok.decode(p[-20:]) for p in prompts])
                else:
                    check(f"{name}: one pass", len(prompts) == 1, len(prompts))
    with Served(tok, ["I will greet.", "Still no answer."]) as s:
        s.svc.reasoning_close_retry = True
        s.ask("chat", question)
        check("close retry: once per request", s.svc.engine.turns == 2, s.svc.engine.turns)


def t_prefill_reply(tok):
    """The reply to a conversation that ends with an assistant message goes on with that message: it is answer text (not
    thinking), stop strings end it, the thinking budget leaves it alone and JSON begun in the message is whole JSON."""
    story = [{"role": "user", "content": "Write a story"}, {"role": "assistant", "content": "Once upon a time"}]
    stop = {"chat": "stop", "messages": "stop_sequences", "responses": "stop"}
    limit = {"chat": "max_tokens", "messages": "max_tokens", "responses": "max_output_tokens"}
    think = E.thinking_start_token + E.thinking_end_token
    with Served(tok, " there was a fox. It ate its dinner and slept. " * 6) as s:
        for api in APIS:
            status, thought, text, r = s.ask(api, story, **{stop[api]: ["dinner"]})
            check(f"prefill ({api}): the reply is the answer, up to the stop string",
                  (status, thought, text.strip()) == (200, "", "there was a fox. It ate its"), r)
            check(f"prefill ({api}): the prompt ends with the message", s.prompt().endswith(think + "Once upon a time"))
            status, thought, text, r = s.ask(api, story, **{limit[api]: 40, "reasoning_budget_tokens": 20})
            check(f"prefill ({api}): no thinking wrap-up inside the answer",
                  status == 200 and not thought and "fox" in text and "thought about this" not in text + s.prompt(), r)
            status, thought, text, r = s.ask(api, story[:1])
            check(f"no prefill ({api}): the reply starts as thinking", status == 200 and "fox" in thought and not text, r)
        for think in (True, False):
            status, r = s.post("/api/chat", {"messages": story, "stream": False, "think": think, "options": {"stop": ["dinner"]}})
            check(f"prefill (Ollama, think {think}): the reply is the answer, up to the stop string", status == 200 and
                  "thinking" not in r["message"] and r["message"]["content"].strip() == "there was a fox. It ate its", r)
    with Served(tok, "plan more" + E.thinking_end_token + "The end.") as s:
        for name, msgs in (("a prefill of thinking only", story[:1] + [
                                {"role": "assistant", "content": "", "reasoning_content": "Let me"}]),
                           ("a tag quoted by the user", [
                                {"role": "user", "content": "what is " + E.thinking_end_token + " for?"}])):
            status, thought, text, r = s.ask("chat", msgs)
            check(f"{name}: the reply goes on thinking", (status, thought, text) == (200, "plan more", "The end."), r)
        choice = {"type": "function", "function": {"name": "read_file"}}
        ids, thinking, _ = s.svc.prepare(story, FLAT, {}, 50, force=D.ds41_forced_call(choice, FLAT))
        check("prefill + a forced call: the call opens after the message", not thinking and tok.decode(ids).endswith(
            "Once upon a time\n\n" + D.CALLS_OPEN + "\n" + D.INVOKE_OPEN + ' name="read_file">\n'), tok.decode(ids)[-90:])
        check("prefill + a forced call: the reply's thinking context is kept", s.svc.reasoning_memory.context_of(ids))
    fmt = {"chat": {"response_format": {"type": "json_object"}},
           "messages": {"output_config": {"format": {"type": "json_object"}}},
           "responses": {"text": {"format": {"type": "json_object"}}}}
    for start, script, want in (("{", '"a": 1}', '"a": 1}'), ('```json\n{"a": {', '"b": 2}}\n```', '"b": 2}}'),
                                ("{", '{"a": 1}', '{"a":1}'), ('{"a": 1}\n', "", ""), ('{"a": x}', "", None),
                                ("Here it is:", ' {"a": 1}', '{"a":1}'),
                                ("{", "no object", None)):
        with Served(tok, script) as s:
            for api in APIS:
                status, thought, text, r = s.ask(api, [{"role": "user", "content": "JSON please"},
                                                       {"role": "assistant", "content": start}], **fmt[api])
                check(f"JSON prefill {start!r} + {script!r} ({api})",
                      (status, text) == (200, want) if want is not None else status == 502, (status, r))


def t_budget_wrap(tok):
    """A thinking budget is closed in DeepSeek's own format: the answer right after </think>, a forced call after its
    blank line.  The next prompt, from the reply as a client sends it back, goes on from the tokens the engine holds."""
    T, B = E.thinking_end_token, 20
    wrap = "\n\nI have thought about this long enough; time to give my answer." + T
    check("the wrap-up and the close end right at the tag", (D.S.REASONING_WRAP_UP, D.S.REASONING_CLOSE) == (wrap, T),
          (D.S.REASONING_WRAP_UP, D.S.REASONING_CLOSE))
    schema = FLAT[0]["parameters"]
    tools = {"chat": TOOLS, "messages": [{"name": "read_file", "description": "Read a file", "input_schema": schema}]}
    forced = {"chat": {"type": "function", "function": {"name": "read_file"}}, "messages": {"type": "tool", "name": "read_file"}}
    route = {"chat": "/v1/chat/completions", "messages": "/v1/messages"}
    user = {"role": "user", "content": "read a.txt"}
    # the thinking is far longer than the budget; the cut after token B falls between two words
    thought = "The user wants the file so I will open it and look at what it holds before I say anything at all about it " * 4
    whole = dsml([("read_file", {"path": "a.txt", "lines": 3})])
    opening = "\n\n" + D.CALLS_OPEN + "\n" + D.INVOKE_OPEN + ' name="read_file">\n'
    assert whole.startswith(opening)
    for what, script, extra in (("answer", "The answer is 42.", False), ("call", whole, False),
                                ("forced call", whole[len(opening):], True)):
        for api in ("chat", "messages"):
            with Served(tok, [thought, script]) as s:
                body = {"max_tokens": 3000, "reasoning_budget_tokens": B, "tools": tools[api]}
                status, r = s.post(route[api], {"messages": [user], **body, **({"tool_choice": forced[api]} if extra else {})})
                cached = s.svc.engine.last_prompt + tok.encode(script, parse_special=True)
                name = f"budget wrap {what} ({api})"
                if status != 200:
                    check(name, False, r)
                    continue
                check(name + ": the prompt of the second pass", tok.decode(cached).endswith(
                    tok.decode(tok.encode(thought, parse_special=True)[:B]) + wrap + (opening if extra else "") + script),
                    tok.decode(cached)[-300:])
                if api == "chat":
                    m = r["choices"][0]["message"]
                    calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls") or []]
                    text, reply = m.get("content") or "", m
                    result = {"role": "tool", "tool_call_id": (m.get("tool_calls") or [{}])[0].get("id"), "content": "AAA"}
                else:
                    calls = [(b["name"], b["input"]) for b in r["content"] if b["type"] == "tool_use"]
                    text = "".join(b["text"] for b in r["content"] if b["type"] == "text")
                    reply = {"role": "assistant", "content": r["content"]}
                    result = {"role": "user", "content": [{"type": "tool_result", "content": "AAA", "tool_use_id": next(
                        (b["id"] for b in r["content"] if b["type"] == "tool_use"), None)}]}
                want = ("The answer is 42.", []) if what == "answer" else ("", [("read_file", {"path": "a.txt", "lines": 3})])
                check(name + ": what the client gets", (text, calls) == want, (text, calls))
                after = {"role": "user", "content": "and now?"} if what == "answer" else result
                status, r = s.post(route[api], {"messages": [user, reply, after], **body, "reasoning_budget_tokens": 0})
                got = s.svc.engine.last_prompt
                same = next((i for i, (a, b) in enumerate(zip(cached, got)) if a != b), min(len(cached), len(got)))
                check(name + ": 0 diverging tokens in the next prompt", status == 200 and same == len(cached),
                      (len(cached) - same, tok.decode(cached[same:same + 8]), tok.decode(got[same:same + 8])))


def t_budget_cut(tok):
    """The budget is reached right after a full stop, a comma, a line break ...: the wrap-up waits for a token after which
    its blank line stays a token of its own, so the next prompt still goes on from the cached tokens."""
    thought = ("Let me see. First, open a.txt: it has 3 lines.\n\nWait, what if it is empty? Then (as before) x = 1, "
               "y = 2; so x + y = 3.\n- one\n- two\n\nSo I read it. ") * 6
    ids, user = tok.encode(thought, parse_special=True), {"role": "user", "content": "read a.txt"}
    moved, bad = 0, []
    for budget in range(10, 70):
        with Served(tok, [thought, "The answer is 42."]) as s:
            body = {"max_tokens": 3000, "tools": TOOLS}
            _, r = s.post("/v1/chat/completions", {"messages": [user], **body, "reasoning_budget_tokens": budget})
            cached = s.svc.engine.last_prompt + tok.encode("The answer is 42.", parse_special=True)
            m = r["choices"][0]["message"]
            kept = m["reasoning_content"].split("\n\nI have thought about this")[0]
            late = next(k for k in range(len(ids)) if tok.decode(ids[:budget + k]) == kept)
            moved += late > 0
            s.post("/v1/chat/completions", {"messages": [user, m, {"role": "user", "content": "and now?"}], **body})
            if s.svc.engine.last_prompt[:len(cached)] != cached or late > D.S.WRAP_WAIT:
                bad.append((budget, late, kept[-12:]))
    check("budget wrap: 0 diverging tokens wherever the budget cuts", not bad and moved > 5, (moved, bad))


def t_stopped_answer(tok):
    """An answer stopped while thinking, as each API's clients send it back, is not in the next prompt."""
    hi, again = {"role": "user", "content": "hi"}, {"role": "user", "content": "again"}
    stopped = {"chat": {"role": "assistant", "content": "", "reasoning_content": "hmm"},
               "messages": {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "signature": ""}]},
               "responses": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": ""}]}}
    with Served(tok, "ok" + E.thinking_end_token + "fine") as s:
        for api in APIS:
            status, _, _, r = s.ask(api, [hi, stopped[api], again])
            got = s.prompt()
            s.ask(api, [hi, again])
            check(f"stopped answer ({api}) is left out", status == 200 and got == s.prompt() and "hi\n\nagain" in got, got[-120:])


def t_half_character(tok):
    """Half an emoji (a lone surrogate) anywhere in a request is U+FFFD in the prompt; whole ones stay."""
    half, whole = "cut \ud83d", "cut \N{GRINNING FACE}"
    tool = {"type": "object", "properties": {}}
    with Served(tok, "ok" + E.thinking_end_token + "fine") as s:
        def bodies(x):
            call = {"name": "f", "arguments": json.dumps({"q": x, x: 1})}
            user = {"role": "user", "content": "go"}
            yield "chat user", "/v1/chat/completions", {"messages": [{"role": "user", "content": x + " end"}]}
            yield "chat parts", "/v1/chat/completions", {"messages": [
                {"role": "user", "content": [{"type": "text", "text": x}, {"type": "text", "text": "b"}]}]}
            yield "chat system", "/v1/chat/completions", {"messages": [{"role": "system", "content": x}, user]}
            yield "chat tool result, call and tool", "/v1/chat/completions", {
                "tools": [{"type": "function", "function": {"name": "f", "description": x, "parameters": tool}}],
                "messages": [user, {"role": "assistant", "content": x, "reasoning_content": x, "tool_calls": [
                    {"id": "c", "type": "function", "function": call}]},
                    {"role": "tool", "tool_call_id": "c", "content": x}]}
            yield "messages system, call and tool result", "/v1/messages", {"max_tokens": 50, "system": x, "messages": [
                user, {"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "f", "input": {"q": x}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": x}]}]}
            yield "responses input", "/v1/responses", {"input": x}
            yield "responses instructions, call and output", "/v1/responses", {"instructions": x, "input": [
                user, {"type": "function_call", "call_id": "c", **call},
                {"type": "function_call_output", "call_id": "c", "output": x}]}
        for (name, path, body), (_, _, ok) in zip(bodies(half), bodies(whole)):
            status, r = s.post(path, body)
            got = s.prompt() if status == 200 else ""
            status2, _ = s.post(path, ok)
            check(f"half an emoji in the request ({name})", status == status2 == 200 and "cut \ufffd" in got and
                  got == s.prompt().replace("\N{GRINNING FACE}", "\ufffd"), (status, r))
        for path, body in (("/v1/messages/count_tokens", {"messages": [{"role": "user", "content": half}]}),
                           ("/v1/responses/input_tokens", {"input": half}), ("/tokenize", {"content": half}),
                           ("/apply-template", {"messages": [{"role": "user", "content": half}]})):
            status, r = s.post(path, body)
            check(f"half an emoji in the request ({path})", status == 200, (status, r))
        call = {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {
                "name": "f", "arguments": json.dumps({"q": half})}}]}
        talk = [{"role": "user", "content": "go"}, call, {"role": "tool", "tool_call_id": "c", "content": "r"},
                {"role": "user", "content": "and?"}]
        status, r = s.post("/v1/chat/completions", {"messages": talk, "strata_prefix": {"messages": 3}})
        check("half an emoji in a call inside a strata_prefix", status == 200 and "cut \ufffd" in s.prompt(), (status, r))
        for path, body in (("/v1/completions", {"prompt": half}), ("/api/generate", {"prompt": half, "stream": False}),
                           ("/api/generate", {"prompt": half, "raw": True, "stream": False}),
                           ("/api/chat", {"stream": False, "messages": [talk[0], {"role": "assistant", "content": "",
                                          "tool_calls": [{"function": {"name": "f", "arguments": {"q": half}}}]}, talk[2]]})):
            status, r = s.post(path, body)
            check(f"half an emoji in the request ({path}, {list(body)})", status == 200 and "cut \ufffd" in s.prompt(), (status, r))
    f = D.S.request_json
    check("whole characters stay", f(b'{"a": ["\\ud83d\\ude00 \\u00e9", 1, null]}') == {"a": ["\N{GRINNING FACE} \xe9", 1, None]})
    check("each half alone, the text around it stays", f(b'{"\\ude00k": "a\\uD83Db\\ude00"}') == {"\ufffdk": "a\ufffdb\ufffd"})
    check("raw surrogate bytes", f(b'["\xed\xa0\xbdx", "\xed\xa0\xbd\xed\xb8\x80"]') == ["\ufffdx", "\N{GRINNING FACE}"])


def t_refused_by_encoder(tok):
    """What DeepSeek's encoder refuses with an assert (a tool name with two "::") is a 400 that says so on every route,
    not a dropped connection; one "::" (a namespace) works."""
    user = [{"role": "user", "content": "hi"}]
    with Served(tok, "ok" + E.thinking_end_token + "fine") as s:
        for name, want in (("a::b::c", 400), ("a::b", 200)):
            fn = {"name": name, "description": "d", "parameters": {"type": "object", "properties": {}}}
            used = [*user, {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function", "function": {
                    "name": name, "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c", "content": "r"}]
            flat = {"name": name, "input_schema": fn["parameters"]}
            for path, body in (("/v1/chat/completions", {"messages": user, "tools": [{"type": "function", "function": fn}]}),
                               ("/v1/chat/completions", {"messages": used}),
                               ("/v1/chat/completions", {"messages": user, "stream": True,
                                                         "tools": [{"type": "function", "function": fn}]}),
                               ("/apply-template", {"messages": user, "tools": [{"type": "function", "function": fn}]}),
                               ("/v1/messages", {"messages": user, "max_tokens": 50, "tools": [flat]}),
                               ("/v1/messages/count_tokens", {"messages": user, "tools": [flat]}),
                               ("/v1/responses", {"input": "hi", "tools": [{"type": "function", **fn}]}),
                               ("/v1/responses/input_tokens", {"input": "hi", "tools": [{"type": "function", **fn}]})):
                if body.get("stream") and want == 200:
                    continue
                status, r = s.post(path, body)
                check(f"tool name {name!r} on {path} -> {want}", status == want and (
                    want == 200 or "must not contain '::'" in json.dumps(r)), (status, r))


def t_count_pictures(tok):
    """count_tokens and input_tokens count a picture as the tokens the request will read, without the encoder."""
    import base64
    import io
    import random
    from types import SimpleNamespace
    from PIL import Image
    try:
        sys.path.insert(0, str(D.V41 / "vision" / "deepseek"))
        import image_processor as ref        # needs PyTorch, which pictures need too
    except ImportError as e:
        print(f"  (not compared with DeepSeek's image_processor.py: {e})")
    else:
        rnd, bad = random.Random(7), []
        sizes = [(1, 1), (800, 800), (1024, 701), (544, 544), (4000, 3), (3, 4000), (40000, 20), (20, 40000), (14, 43)] + \
            [(int(2 ** rnd.uniform(0, 13)), int(2 ** rnd.uniform(0, 13))) for _ in range(4000)]
        for most in (1024, 256, 100):
            args = SimpleNamespace(vision_patch_size=14, vision_downsample_ratio=3, vision_min_pixels=295936,
                                   vision_max_wh_ratio=None, vision_max_n_token=most)
            for w, h in sizes:
                try:
                    want = ref.num_image_tokens(*ref.plan_image_grid(w, h, args)[:2])
                except (AssertionError, ZeroDivisionError):
                    continue
                if D.image_tokens(w, h, most) != want:
                    bad.append((w, h, most, D.image_tokens(w, h, most), want))
        check("picture sizes == DeepSeek's image_processor.py", not bad, bad[:5])

    def data(w, h, fmt="PNG", turn=None):
        f, im = io.BytesIO(), Image.new("RGB", (w, h), (9, 99, 200))
        exif = Image.Exif()
        if turn:
            exif[0x0112] = turn
        im.save(f, fmt, **({"exif": exif} if turn else {}))
        return base64.b64encode(f.getvalue()).decode()

    def vision():
        v = D.Ds41Vision.__new__(D.Ds41Vision)
        v.DETAIL_TOKENS, v.most_tokens = {"low": D.DETAIL_LOW_TOKENS}, D.IMAGE_TOKENS
        v.start_failed, v.lazy_vision, v.elastic, v.proc, v.stopped = None, True, False, None, True
        return v

    def anthropic(*sources):
        return {"messages": [{"role": "user", "content": [*({"type": "image", "source": x} for x in sources),
                                                          {"type": "text", "text": "?"}]}]}

    def responses(url, **kw):
        return {"input": [{"role": "user", "content": [{"type": "input_image", "image_url": url, **kw},
                                                       {"type": "input_text", "text": "?"}]}]}

    def b64(d, kind="png"):
        return {"type": "base64", "media_type": "image/" + kind, "data": d}
    with Served(tok, "ok") as s:
        count = lambda body, path="/v1/messages/count_tokens": s.post(path, body)[1].get("input_tokens")  # noqa: E731
        square, wide = data(800, 800), data(1024, 701)
        off = count(anthropic(b64(square)))
        s.svc.count_cache.clear()
        s.svc.vision = vision()
        base = off - 1
        n = D.image_tokens
        check("a square picture's tokens", n(800, 800) == 422 and n(544, 544) == 184, (n(800, 800), n(544, 544)))
        check("count_tokens: a picture", count(anthropic(b64(square))) == base + n(800, 800), off)
        got = count(anthropic(b64(square), b64(wide)))
        check("count_tokens: two pictures (and the blank line between them)",
              0 <= got - base - n(800, 800) - n(1024, 701) <= 2, got)
        check("count_tokens: a photo stored turned", count(anthropic(b64(data(1024, 701, "JPEG", 6), "jpeg"))) ==
              base + n(701, 1024), n(701, 1024))
        check("count_tokens: a URL is not fetched and counts as the largest",
              count(anthropic({"type": "url", "url": "http://127.0.0.1:9/x.png"})) == base + 1024)
        check("count_tokens: an unreadable picture counts as the largest", count(anthropic(b64("AAAA"))) == base + 1024)
        url, path = "data:image/png;base64," + wide, "/v1/responses/input_tokens"
        a, b = count(responses(url), path), count(responses(url, detail="low"), path)
        check("input_tokens: a picture, and detail low", a - b == n(1024, 701) - n(1024, 701, 256) and a > n(1024, 701), (a, b))
        text = {"messages": [{"role": "user", "content": "?"}]}
        with_vision = count(text)
        s.svc.count_cache.clear()
        s.svc.vision = None
        check("count_tokens: text is counted as before", with_vision == count(text) == len(
            s.svc.encode_prompt(text["messages"], None, {})), with_vision)


def t_tool_choice_none(tok):
    """ "tool_choice_none": "keep": with V4.1's own encoder the prompt of a "none" turn is the "auto" one's up to the end
    of the history - the earlier thinking included, which it writes only when there are tools - and DSML is text."""
    think = "PAST THINKING"
    turns = {"chat": [{"role": "user", "content": "read a.txt"}, {"role": "assistant", "content": "Done.",
                                                                 "reasoning_content": think}],
             "messages": [{"role": "user", "content": "read a.txt"}, {"role": "assistant", "content": [
                 {"type": "thinking", "thinking": think, "signature": "x"}, {"type": "text", "text": "Done."}]}]}
    turns["responses"] = [{"role": "user", "content": "read a.txt"},
                          {"type": "reasoning", "summary": [], "content": [{"type": "reasoning_text", "text": think}]},
                          {"role": "assistant", "content": "Done."}]
    fn = TOOLS[0]["function"]
    tools = {"chat": TOOLS, "responses": [{"type": "function", **fn}],
             "messages": [{"name": fn["name"], "description": fn["description"], "input_schema": fn["parameters"]}]}
    choice = {"chat": "none", "responses": "none", "messages": {"type": "none"}}
    script = "hm" + E.thinking_end_token + "Here:" + dsml([("read_file", {"path": "a.txt"})])
    with Served(tok, script) as s:
        s.svc.tool_choice_none = "keep"
        for api in APIS:
            ask = turns[api] + [{"role": "user", "content": "Sum it up."}]
            s.ask(api, ask, tools=tools[api])
            auto = s.prompt()
            status, _, answer, r = s.ask(api, ask, tools=tools[api], tool_choice=choice[api])
            none = s.prompt()
            end = auto.index("Sum it up.") + len("Sum it up.")
            check(f"tool_choice none keeps the prompt ({api})", status == 200 and think in auto[:end] and
                  none[:end] == auto[:end] and "Do not call a tool" in none[end:], (auto[-300:], none[-300:]))
            raw = json.dumps(r)
            check(f"tool_choice none: a call is text ({api})", status == 200 and "read_file" in (answer or "") and
                  not any(k in raw for k in ('"tool_calls":', '"tool_use"', '"function_call"')), raw)


def t_update_check(tok):
    """The Setup tab's "Check for updates": POST /setup from the own page asks once; another page's click asks nobody."""
    asked, real = [], D._setup.update_check.check
    D._setup.update_check.check = lambda: asked.append(1) or {"status": "current", "message": "You have the latest release."}
    try:
        with Served(tok, "x") as s:
            base = f"http://127.0.0.1:{s.port}"

            def ask(origin, ctype="application/json"):
                req = urllib.request.Request(base + "/setup", data=b'{"check_update": true}',
                                             headers={"Content-Type": ctype, "Origin": origin})
                try:
                    with urllib.request.urlopen(req, timeout=10) as r:
                        return r.status, json.loads(r.read())
                except urllib.error.HTTPError as e:
                    return e.code, None
            check("update check: another page is refused", ask("https://example.org")[0] == 403 and
                  ask(base, "text/plain")[0] == 415 and not asked, asked)
            status, r = ask(base)
            check("update check: the own page's click asks once", status == 200 and r["status"] == "current" and
                  asked == [1], r)
    finally:
        D._setup.update_check.check = real


def t_penalties(tok):
    """1.0: the first request that sets a penalty is told in the window, once, what it does: nothing unless they are
    turned on, the engine names them in its INFO line and STRATA_PENALTIES is not 0 (/props lists none then)."""
    from unittest import mock
    with Served(tok, "hm" + E.thinking_end_token + "ok") as s:
        s.svc.sampling_defaults = {"temperature": 1.0, "presence_penalty": 0.5}
        with contextlib.redirect_stdout(io.StringIO()) as said:
            for extra in ({"presence_penalty": 0, "frequency_penalty": 0, "repeat_penalty": 1.0}, {"frequency_penalty": 0.5},
                          {"repeat_penalty": 1.1}):
                s.ask("chat", [{"role": "user", "content": "x"}], **{"presence_penalty": 0, **extra})
        lines = [x for x in said.getvalue().splitlines() if "no effect" in x]
        check("a penalty is said to have no effect, once", len(lines) == 1 and "frequency_penalty=0.5" in lines[0], lines)
        with urllib.request.urlopen(f"http://127.0.0.1:{s.port}/props", timeout=30) as r:
            params = json.loads(r.read())["default_generation_settings"]["params"]
        check("/props lists no penalty", params.get("temperature") == 1.0 and "presence_penalty" not in params, params)
        s.svc.engine.info = {"penalties": 1}
        for on, off in ((False, True), (True, False), (True, True)):
            s.svc._penalties_said = False
            D.S.penalty_api.ENABLED = on
            with contextlib.redirect_stdout(io.StringIO()) as said, \
                    mock.patch.dict(os.environ, {"STRATA_PENALTIES": "0"} if on and off else {}):
                for _ in range(2):
                    s.ask("chat", [{"role": "user", "content": "x"}])
                with urllib.request.urlopen(f"http://127.0.0.1:{s.port}/props", timeout=30) as r:
                    props = json.loads(r.read())
                    params = props["default_generation_settings"]["params"]
            D.S.penalty_api.ENABLED = False
            check("/props says whether they are on", props.get("sampling_penalties") is not off, props.get("sampling_penalties"))
            lines = [x for x in said.getvalue().splitlines() if "said once" in x]
            check(f"an engine that has penalties, {'off' if off else 'on'}: said once, and /props",
                  len(lines) == 1 and ("STRATA_SAMPLING_PENALTIES=1" in lines[0]) != on and ("no effect" in lines[0]) == off and ("presence_penalty" in params) != off, (lines, params))
    check("\"recover\" stays off", D.S.Service.LOOP_RECOVERY is False)


def t_requests(tok_dir):
    """The APIs with the real tokenizer and the mock engine."""
    tok = load_tokenizer(tok_dir)
    t_turns(tok)
    t_thinking_only(tok)
    t_common_start(tok)
    t_route_bias(tok)
    t_focus(tok)
    t_close_retry(tok)
    t_prefill_reply(tok)
    t_half_character(tok)
    t_stopped_answer(tok)
    t_budget_wrap(tok)
    t_budget_cut(tok)
    t_quoted_call_routes(tok)
    t_call_routes(tok)
    t_one_call_from_the_thinking(tok)
    t_refused_by_encoder(tok)
    t_count_pictures(tok)
    t_tool_choice_none(tok)
    t_update_check(tok)
    t_penalties(tok)


def t_http(tok_dir):
    port = free_port()
    script = "need the file" + E.thinking_end_token + dsml([("read_file", {"path": "a.txt", "lines": 3})])
    py = sys.executable
    proc = subprocess.Popen([py, str(HERE / "serve_ds41.py"), "--engine", "mock", "--port", str(port),
                             "--tokenizer", str(tok_dir), "--script", script, "--script", script, "--script", "done" + E.thinking_end_token + "The file says AAA."],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    up, t0 = False, time.monotonic()
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1); up = True; break
            except Exception:
                if proc.poll() is not None:
                    break
                time.sleep(0.5)
        if not up:   # the finally below prints what the server said
            raise RuntimeError(f"the test server did not answer on port {port} after {time.monotonic() - t0:.0f} s "
                               f"(exit code {proc.poll()}; None = still starting)")
        msgs = [{"role": "user", "content": "read a.txt"}]
        r = post(port, "/v1/chat/completions", {"model": "x", "messages": msgs, "tools": TOOLS})
        ch = r["choices"][0]
        tc = (ch["message"].get("tool_calls") or [{}])[0].get("function", {})
        check("HTTP OpenAI tool call", ch.get("finish_reason") == "tool_calls" and tc.get("name") == "read_file" and
              json.loads(tc.get("arguments", "{}")) == {"path": "a.txt", "lines": 3}, r)
        r = post(port, "/v1/messages", {"model": "x", "max_tokens": 200, "messages": msgs,
                                         "tools": [{"name": "read_file", "description": "Read a file",
                                                    "input_schema": TOOLS[0]["function"]["parameters"]}]})
        tu = [b for b in r.get("content", []) if b.get("type") == "tool_use"]
        check("HTTP Anthropic tool_use", tu and tu[0]["name"] == "read_file" and tu[0]["input"] == {"path": "a.txt", "lines": 3}, r)
        r = post(port, "/v1/chat/completions", {"model": "x", "messages": msgs})
        check("HTTP plain answer after the scripted call", "AAA" in (r["choices"][0]["message"].get("content") or ""), r)
        try:                      # 0.95: a role V4.1's template does not know is the request's fault - a 400, not a reset
            post(port, "/v1/chat/completions", {"model": "x", "messages": [{"role": "function", "content": "x"}]})
            status = 200
        except urllib.error.HTTPError as e:
            status = e.code
        except Exception as e:    # noqa: BLE001 - a dropped connection
            status = repr(e)
        check("HTTP unknown role -> 400", status == 400, status)
        for fn in ({"arguments": "{}"}, {"name": None, "arguments": "{}"}):   # 0.95 (SGLang #49475): no name, a 400
            try:
                post(port, "/v1/chat/completions", {"model": "x", "messages": [
                    {"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": fn}]}, {"role": "tool", "tool_call_id": "c1", "content": "r"}]})
                status = 200
            except urllib.error.HTTPError as e:
                status = e.code
            except Exception as e:    # noqa: BLE001 - a dropped connection
                status = repr(e)
            check(f"HTTP assistant tool call without a name -> 400 ({fn})", status == 400, status)
    finally:
        proc.terminate()
        try:
            out = proc.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            proc.kill(); out = proc.communicate()[0]
        if FAILS or not up:
            print("---- server output (tail) ----\n" + out[-3000:])


if __name__ == "__main__":
    # the checks print DeepSeek's markers (U+FF5C ...): a cp1252 console would stop at the first one and skip the rest
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    t_template()
    t_prompt_disk()
    t_prefill()
    t_system_only()
    t_empty_turns()
    t_caps()
    t_effort_kwargs()
    t_parser()
    t_param_schema()
    t_undeclared_call()
    t_tool_qa()
    t_orphan_close()
    t_missing_invoke_close()
    t_dropped_tag_log()
    t_quoted_call_in_thinking()
    t_param_close_in_value()
    t_dsml_leak()
    t_empty_invoke()
    t_self_closing_invoke()
    t_calls_tags_in_thinking()
    t_call_in_thinking()
    t_wrapped_arguments()
    t_unfinished_later_call()
    t_unmark_call_without_arguments()
    t_think_end_in_answer()
    t_port_taken()
    t_parallel_setting()
    t_death_note()
    if len(sys.argv) > 1:
        t_tokenizer(Path(sys.argv[1]))
        t_requests(Path(sys.argv[1]))
        t_http(Path(sys.argv[1]))
    print(f"{'FAILED ' + str(len(FAILS)) if FAILS else 'all passed'}")
    sys.exit(1 if FAILS else 0)
