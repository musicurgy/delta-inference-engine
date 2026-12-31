#!/usr/bin/env python3
"""R-5 tests (CPU, seconds): DeepSeek's official chat_template.jinja (1017, vendored in tools/v41/reference/) against
dsv41_encoding.py and the server's request path, on every case in reference/conformance_cases.json and on DeepSeek's
own golden encodings.  Fails on any difference that a case does not name as deliberate, and on a named one that is
gone.  Also checks that the harness itself sees a changed template, and the day-0 diff on a local copy of 1017's files.

  python tools/v41/serve/test_template_conformance.py      (Xolotl's .venv: jinja2; tokenizers for token ids)
"""
import io
import re
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import template_conformance as T  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  " + str(detail)[:2000]))
    if not ok:
        FAILS.append(name)


REF_TEMPLATE = (T.REFERENCE / "chat_template.jinja").read_bytes().decode("utf-8")


def quiet(fn, *a, **k):
    buf = io.StringIO()
    with redirect_stdout(buf):
        r = fn(*a, **k)
    return r, buf.getvalue()


def t_reference():
    tokens = T.Tokens()
    print(f"  tokenizer: {tokens.path or 'none found (characters only)'}")
    log = []
    fails, n = quiet(T.run, REF_TEMPLATE, tokens, golden_dir=T.REFERENCE / "encoding_tests", log=log.append)[0]
    check(f"1017 template == encoder == server on every case ({n} checks)", not fails, "\n".join(log))
    check("the cases cover every rendering", n >= 90, n)


def t_template_sha():
    check("vendored template is DeepSeek's 1214 commit 8108c1f (sha256 of its LF text)",
          T.sha256(T.lf(REF_TEMPLATE)) == "fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910")


def t_sees_changes():
    """The harness must fail on the kinds of change a new checkpoint can bring."""
    mutations = {
        "V4-style DSML tag names (what vLLM missed for ~12 days)": ('{%- set DSML = "｜DSML｜" -%}', '{%- set DSML = "｜DSML｜tool_" -%}'),
        "a different effort sentence": ('" (range 1-100, the higher', '" (range 1-100; the higher'),
        "tool results joined differently": ('"<tool_result>" ~ tc ~ "</tool_result>"', '"<tool_result>\\n" ~ tc ~ "\\n</tool_result>"'),
        "default effort high -> 80": ('"high": 75, "xhigh"', '"high": 80, "xhigh"'),
    }
    for what, (old, new) in mutations.items():
        assert old in REF_TEMPLATE, what
        fails, n = quiet(T.run, REF_TEMPLATE.replace(old, new), T.Tokens(), golden_dir=T.REFERENCE / "encoding_tests",
                         log=lambda s: None)[0]
        check(f"a changed template is caught: {what} ({len(fails)} of {n} checks differ)", len(fails) > 0)


def t_markers():
    sys.path.insert(0, str(HERE.parent))
    import dsv41_encoding as E
    m, ours = T.markers(REF_TEMPLATE), T.our_markers(E)
    check("template's DSML tags are the encoder's", set(m["dsml"]) == set(ours["dsml"]), (m["dsml"], ours["dsml"]))
    check("template's special tokens are known to the encoder", set(m["special"]) <= set(ours["special"]),
          sorted(set(m["special"]) - set(ours["special"])))


def t_special_spans():
    """1.0 (1214's encoding.py tokenize_prompt, DS discussion #36, Straydog 8126db4): which added-token texts in a
    request become tokens.  The encoder's answer is its prompt's special_spans: the template's own tags, plus the eight
    grounding markers in an assistant turn (content, reasoning, call argument names and values); every other copy -
    in user text, tool results, call arguments, tool names, the tools' JSON - is text.  The server's answer: the same
    text outside the plain spans its literal marks leave (S.mark_think_literals -> render -> unmark).  No tokenizer
    needed: the marks are built as _svc_init_ds41 builds them, one per added token."""
    import json
    sys.path.insert(0, str(HERE))
    import serve_ds41 as D
    E, F, S = D.E, D.F, D.S
    U, A, DSML, EOS = E.USER_SP_TOKEN, E.ASSISTANT_SP_TOKEN, E.dsml_token, E.eos_token
    probes = [U, A, DSML, EOS, E.thinking_end_token] + list(E._GROUNDING_TOKENS)
    tags = dict(F.literal_tags([]))
    base = max(map(ord, tags.values())) + 1
    for k, t in enumerate(p for p in probes if p not in tags):
        tags[t] = chr(base + k)
    tags = dict(sorted(tags.items(), key=lambda t: -len(t[0])))
    REF, REF_END, BOX = "<｜ref｜>", "<｜/ref｜>", "<｜box｜>"
    hot = f"{U}{A}{DSML}{REF}x{REF_END}{BOX}"           # a turn marker, the DSML token and grounding markers together

    def call(name, args):
        return {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]}
    tool = {"type": "function", "function": {"name": "f", "description": "find " + hot, "parameters": {
        "type": "object", "properties": {"q": {"type": "string", "description": hot}, "k" + hot: {"type": "integer"}}}}}
    go, result = {"role": "user", "content": "go " + hot}, {"role": "tool", "tool_call_id": "c1", "content": "r " + hot}
    cases = {
        "call arguments (names and values), tool result, tools JSON":
            {"messages": [go, call("f", {"q": "a " + hot, "k" + hot: 1}), result], "tools": [tool]},
        "tool name": {"messages": [go, call("f" + hot, {"q": "a"}), result], "tools": [tool]},
        "assistant content, then a user turn": {"messages": [go, {"role": "assistant", "content": "see " + hot},
                                                             {"role": "user", "content": "more " + hot}]},
        "assistant prefill with reasoning (thinking)": {"messages": [go, {"role": "assistant", "content": "c " + hot,
                                                                          "reasoning_content": "r " + hot}],
                                                        "reasoning_effort": "high"},
        "system and user text": {"messages": [{"role": "system", "content": "s " + hot}, go]},
    }
    for name, req in cases.items():
        req = {"model": "x", "reasoning_effort": "none", **req}
        messages, tools, kwargs = F.openai_to_messages(req)
        ref = D.Ds41Template().render(messages, tools=tools, **kwargs)
        marked, marked_tools, changed = S.mark_think_literals(messages, tools, tags)
        text = D.Ds41Template().render(marked, tools=marked_tools, **kwargs)
        prompt, plain = F.unmark_think_literals(text, tags) if changed else (text, [])
        if not isinstance(ref, E._Prompt) or str(ref) != prompt:
            check(f"special spans, {name}: the server renders the encoder's text", False, (type(ref), prompt[-300:]))
            continue
        want, got, i = set(), set(), 0
        spans, plain = set(ref.special_spans), set(plain)
        while i < len(prompt):                          # longest first, as the tokenizer matches
            t = next((p for p in sorted(probes, key=len, reverse=True) if prompt.startswith(p, i)), None)
            if t is None:
                i += 1
                continue
            (want if (i, i + len(t)) in spans else set()).add((i, t))
            (got if (i, i + len(t)) not in plain else set()).add((i, t))
            i += len(t)
        diff = sorted(want ^ got)
        check(f"special spans, {name}: the server's tokens are the 1214 encoder's ({len(want)} tokens)",
              not diff, [(i, t, "encoder: token" if (i, t) in want else "encoder: text",
                          repr(prompt[max(0, i - 40):i + len(t) + 10])) for i, t in diff[:4]])


def _day0_folder(root: Path, template: str) -> Path:
    d = root / "repo"
    (d / "encoding" / "tests").mkdir(parents=True)
    (d / "chat_template.jinja").write_text(template, encoding="utf-8", newline="")
    for n in ("config.json", "tokenizer_config.json"):
        shutil.copy(T.REFERENCE / n, d / n)
    enc = T.OUR_ENCODING.read_bytes().decode("utf-8")   # as upstream ships it: our deliberate edits spelled back
    for ours, theirs in T.OUR_ENCODING_EDITS:
        enc = enc.replace(ours, theirs)
    (d / "encoding" / "encoding.py").write_bytes(enc.encode("utf-8"))
    for f in (T.REFERENCE / "encoding_tests").iterdir():
        shutil.copy(f, d / "encoding" / "tests" / f.name)
    return d


def t_day0_local():
    with tempfile.TemporaryDirectory() as tmp:
        rc, out = quiet(T.day0, _day0_folder(Path(tmp) / "same", REF_TEMPLATE), None, print)
        check("day 0 on the vendored checkpoint's own files: PASS (exit 0)", rc == 0 and "PASS" in out, out[-1500:])
        changed = REF_TEMPLATE.replace('{%- set DSML = "｜DSML｜" -%}', '{%- set DSML = "｜DSML｜tool_" -%}')
        changed = changed.replace("<｜DSML｜ calls>", "<｜DSML｜tool_calls>")
        rc, out = quiet(T.day0, _day0_folder(Path(tmp) / "new", changed), None, print)
        check("day 0 on a DSML rename: exit 1, template CHANGED, markers flagged",
              rc == 1 and re.search(r"chat_template\.jinja +CHANGED", out) and "dsml: CHANGED" in out
              and "unknown markers" in out, out[-2500:])


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    t_template_sha()
    t_markers()
    t_reference()
    t_sees_changes()
    t_special_spans()
    t_day0_local()
    print(f"{'FAILED ' + str(len(FAILS)) if FAILS else 'all passed'}")
    sys.exit(1 if FAILS else 0)
