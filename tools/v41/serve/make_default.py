"""Turn measured opt-in switches into launcher defaults: the row in ds41_local.py's MEASURED, the docs and the test's list.

    python tools/v41/serve/make_default.py "SPLIT_LIVE:all KEEP_COUNT:192,128 CHUNK_BOUNCE_MIB=256:128"
    python tools/v41/serve/make_default.py            (the table of switches)

NAME[=VALUE]:CLASSES[+2gpu], in any order.  CLASSES: 64, 96, 128, 192 (GB of RAM) or all.  Without +2gpu a switch stays off when a second
card holds experts.  --dry changes nothing, --root DIR works on another copy.  Only the Windows launcher is changed:
ds41-engine.sh and the strata-ds41*-win.json configs run other files, on which none of this was measured."""
import argparse
import ast
import os
import re
import sys

EXACT, PLACE, BITS = "same text", "placement: the text can change", "rounding: the text can change"
LOSSY = "CHANGES ANSWERS (only 1214, not with Quality or Most exact)"   # ds41_local.CHANGES_ANSWERS
# name: (value, smallest card MiB, does the text change, needs / not together with)
SWITCHES = {
    "SPLIT_LIVE": ("1", 0, BITS, "off with a STRATA_TIER_BATCH_PCIE of the user's; needs the guessed copies (STRATA_D3_PF)"),
    "FEWROW_IL": ("1", 0, BITS, "NVIDIA"),
    "SUM_ONE": ("1", 0, EXACT, "NVIDIA; does nothing with STRATA_DEFER_MULTI"),
    "CPU_SHARE_FIRST": ("1", 0, EXACT, "sets STRATA_POOL_DEP=1 too; needs SPLIT_LIVE on the same PCs; measured with 192, 128 and 64 GB"),
    "TAP_ASYNC": ("1", 0, EXACT, "the drafter"),
    "JOIN_COPIES": ("1", 0, EXACT, "NVIDIA; the copies of STRATA_BIAS_REFRESH and the attention-sink watch"),
    "KV_GATHER": ("1", 0, EXACT, "the patched ggml (else ignored)"),
    "INDEXER_CAND": ("1", 0, EXACT, "NVIDIA, --kv-fp4, STRATA_INDEXER_V2; STRATA_PASS_CAP_MIN at most 16384"),
    "PF_AHEAD": ("0.8", 20000, PLACE, "STRATA_D3_PF_NOISYOR + _ASYNC (the launcher's); not with STRATA_D3_PF_EARLY; 60 MB of the card"),
    "PF_EARLY": ("1", 20000, PLACE, "needs SPLIT_LIVE on the same PCs; STRATA_D3_PF_NOISYOR + _ASYNC (the launcher's); replaces PF_AHEAD; 60 MB of the card"),
    "DSPARK_PEN": ("1", 0, "same distribution, only requests with penalties", "the drafter; the config's sampling_penalties (off as shipped)"),
    "ARENA_EXCLUSIVE": ("1", 0, PLACE, "experts on the drive (else does nothing)"),
    "D3_SPEC_YIELD": ("1", 0, PLACE, "experts on the drive; STRATA_D3_SPEC"),
    "D3_SPEC_LEARN": ("0.12", 0, PLACE, "experts on the drive; STRATA_D3_SPEC, STRATA_D3_PF_NOISYOR"),
    "FG_PART_DMA": ("1", 0, EXACT, "experts on the drive"),
    "ENGRAM_READAHEAD": ("1", 0, EXACT, "on already where experts are on the drive"),
    "KEEP_COUNT": ("1", 20000, PLACE, "STRATA_SERVE_KEEP_CACHE (the launcher's)"),
    "CHUNK_CPU_SHARE": ("1", 20000, BITS, "STRATA_CHUNK_CPU (the launcher's, off under 170 GB); tested with 192 GB only"),
    "CHUNK_BOUNCE_MIB": ("256", 0, EXACT, "experts on the drive; over the launcher's 1024"),
    "SHEXP_EARLY": ("1", 0, EXACT, "NVIDIA; STRATA_D3_PF_ASYNC (the launcher's)"),
    "XQ_EARLY": ("1", 0, EXACT, "NVIDIA; needs SHEXP_EARLY on the same PCs"),
    "GU2": ("2", 0, EXACT, "NVIDIA; experts in IQ1_S, IQ2_XXS or IQ2_S"),
    "CPU_SHARE_MID": ("1", 0, EXACT, "NVIDIA; STRATA_D3_DMA_EARLY (the launcher's); CPU_SHARE_FIRST starts earlier still: one of the two"),
    "SPLIT_CLOCK": ("1", 0, PLACE, "needs CPU_SHARE_FIRST (so SPLIT_LIVE and POOL_DEP) on the same PCs"),
    "HC_ONE": ("1", 0, BITS, "NVIDIA"),
    "LRU_FREQ": ("0.9", 20000, PLACE, "NVIDIA; 0.5 to below 1; smaller cards: not measured (0 in place of 20000 = every card)"),
    "KV_START": ("131072", 20000, PLACE, "the prompt batch, no --slots"),
    "CACHE_PARK": ("1", 20000, PLACE, "prompts over STRATA_SERVE_KEEP_MAX"),
    "STAGE_AHEAD": ("1", 20000, EXACT, "only layers with every expert in pinned RAM; 1.5 GB of the card while a long prompt is read"),
    "CHUNK_XROWS": ("1", 0, EXACT, "STRATA_CHUNK_CPU (off under 110 GB); batches of 4,096 tokens or more; covers FN_HOST_LAYER there"),
    "FN_HOST_LAYER": ("1", 0, EXACT, "STRATA_CHUNK_CPU (off under 110 GB); prompts whose last batch is cut"),
    "SHARED_PREFIX_FINE": ("1", 0, BITS, "STRATA_SHARED_PREFIX, STRATA_ENC_BOUND, STRATA_ENC_CUT_STEP (the launcher's)"),
    "SHARED_PREFIX_TOP": ("1", 0, BITS, "needs SHARED_PREFIX_FINE on the same PCs"),
    "COMMON_START": ("1", 0, BITS, "STRATA_SHARED_PREFIX (the launcher's)"),
    "SKIP_SOUND": ("1", 0, "the skips leave out other experts: the text changes", "acts on the skips only; 2 needs STRATA_D3_PF_NOISYOR"),
    "LATE": ("0.2/0.13/2", 0, LOSSY, "works best with SPLIT_LIVE; not with STRATA_X3B, STRATA_DEFER"),
    "ACCEPT_LENIENT": ("0.5", 0, LOSSY, "the drafter; replies with a temperature"),
    "EXPERTS_SKIP_DRIVE": ("0.13", 0, LOSSY, "experts on the drive"),
    "LOOP_RECOVERY": ("answer", 0, "only replies that loop", "the config's reasoning_loop_recovery wins"),
}
# measured only as a pair / on top of another: {name: the switch it sets too}, {name: the switch that must be on there}
WITH = {"CPU_SHARE_FIRST": "POOL_DEP"}
OVER = {"CPU_SHARE_FIRST": "SPLIT_LIVE", "PF_EARLY": "SPLIT_LIVE", "SPLIT_CLOCK": "CPU_SHARE_FIRST", "XQ_EARLY": "SHEXP_EARLY",
        "SHARED_PREFIX_TOP": "SHARED_PREFIX_FINE"}
# the two switches of the setting "Many questions about the same text" (ds41_local.REPEAT_TEXT): their rows are what its Automatic turns on
REPEAT_TEXT = ("SHARED_PREFIX_FINE", "SHARED_PREFIX_TOP")
NOT_BOTH = (("CPU_SHARE_FIRST", "CPU_SHARE_MID"), ("PF_EARLY", "PF_AHEAD"))   # on one PC the first makes the second do nothing
ONE_CARD = ("KV_START", "LATE")                                   # the engine turns them off beside a second card
DRIVE = ("D3_SPEC_YIELD", "FG_PART_DMA", "EXPERTS_SKIP_DRIVE")    # experts on the drive: not with 192 GB (there only 1214's UD-IQ3_XXS has some: ckpt.THREE_BIT's "drive")
NOT_WORTH_IT = {"ENGRAM_EARLY": "no gain shown over ENGRAM_READAHEAD (first word 0.13 +- 0.13 s sooner on 10,000 to 20,000 unseen tokens)"}
SHORT = {"SPEC_YIELD": "D3_SPEC_YIELD", "SPEC_LEARN": "D3_SPEC_LEARN", "CHUNK_BOUNCE": "CHUNK_BOUNCE_MIB"}
CLASSES = ("64", "96", "128", "192")
LOCAL, TEST = "tools/v41/serve/ds41_local.py", "serve/test_launcher_knobs.py"
DETAILS, CHANGES = "docs/DETAILS.md", "docs/delta/CHANGES.md"


def parse(text):
    """[(name, value, classes, second card)]; SystemExit says what is wrong"""
    out, seen, pair = [], set(), {}
    for item in text.split():
        m = re.fullmatch(r"(?:STRATA_)?([A-Z0-9_]+)(?:=([\w./]+))?:([\w,]+)(\+2gpu)?", item)
        if not m:
            sys.exit(f"make_default: {item!r} is not NAME[=VALUE]:CLASSES[+2gpu]")
        name = SHORT.get(m.group(1), m.group(1))
        if name in NOT_WORTH_IT:
            sys.exit(f"make_default: {name} was measured, not worth it: {NOT_WORTH_IT[name]}")
        if name in WITH.values():   # right only beside the switch that sets it anyway, for the same PCs
            pair[name] = (m.group(2) or "1", m.group(3), m.group(4))
            continue
        if name not in SWITCHES:
            sys.exit(f"make_default: no switch {name}; known: {', '.join(SWITCHES)}")
        if name in seen:
            sys.exit(f"make_default: {name} is in the list twice")
        seen.add(name)
        value = m.group(2) or SWITCHES[name][0]
        if value.lower() in ("0", "off", "false", "no"):
            sys.exit(f"make_default: {name}={value} is off already")
        if name == "LOOP_RECOVERY" and value not in ("answer", "stop"):
            sys.exit(f"make_default: LOOP_RECOVERY is answer or stop, not {value}")
        if name != "LOOP_RECOVERY" and not re.fullmatch(r"\d+(\.\d+)?" + (r"(/\d+(\.\d+)?){0,2}" if name == "LATE" else ""), value):
            sys.exit(f"make_default: {name}={value} is not a number")
        asked = m.group(3).split(",")
        if "all" not in asked and set(asked) - set(CLASSES):
            sys.exit(f"make_default: {item!r}: the classes are {', '.join(CLASSES)} or all")
        classes = ("all",) if "all" in asked or set(asked) == set(CLASSES) else tuple(c for c in CLASSES if c in asked)
        if name in DRIVE and {"all", "192"} & set(classes):
            sys.exit(f"make_default: {name} was measured only with experts on the drive: 64, 96, 128, not {m.group(3)} (192: ckpt.THREE_BIT's \"drive\")")
        if name in ONE_CARD and m.group(4):
            sys.exit(f"make_default: {name} needs one card: without +2gpu")
        out.append((name, value, classes, bool(m.group(4)) or name == "LOOP_RECOVERY"))
    for name, how in pair.items():
        k = next(k for k, v in WITH.items() if v == name)
        o = next((o for o in out if o[0] == k), None)
        if not o or how[0] != "1" or bool(how[2]) != o[3] or \
                (("all",) if how[1] == "all" else tuple(c for c in CLASSES if c in how[1].split(","))) != o[2]:
            sys.exit(f"make_default: {name} comes with {k}, not alone (leave it out, or name it for the same PCs)")
    rt = {o[0]: o for o in out if o[0] in REPEAT_TEXT}
    if any(v != "1" or second or {"all", "64"} & set(c) for _, v, c, second in rt.values()):
        sys.exit("make_default: SHARED_PREFIX_FINE and _TOP are one setting of the user's (DS41_REPEAT_TEXT); by itself it goes on only with 96, 128 "
                 "or 192 GB and one card: with 64 GB it takes experts out of RAM")
    if len(rt) == 1 or len({c for _, _, c, _ in rt.values()}) > 1:
        sys.exit("make_default: SHARED_PREFIX_FINE and _TOP are one setting (DS41_REPEAT_TEXT): name both, for the same PCs")
    order = lambda n: 1 + order(OVER[n]) if n in OVER else 0   # what a switch stands on goes first
    return sorted(out, key=lambda o: order(o[0]))


def where(classes):
    if classes == ("all",):
        return "all PCs"
    return (" and ".join([", ".join(classes[:-1]), classes[-1]]) if len(classes) > 1 else classes[0]) + " GB PCs"


def once(text, old, new, what):
    if text.count(old) != 1:
        sys.exit(f"make_default: {what}: {old[:70]!r} is there {text.count(old)} times, not once - nothing was written")
    return text.replace(old, new)


def cut(tup, var):
    """the test's list of opt-in switches without `var`"""
    lines = [re.sub(rf'"{var}",? ?', "", ln) if var in ln else ln for ln in tup.splitlines(keepends=True)]
    return "".join(re.sub(r" +(?=\r?\n)", "", ln) for ln in lines if ln.strip())


def details(t, name, value, on):
    """docs/DETAILS.md: the switch's state in its own row or paragraph"""
    var = f"`STRATA_{name}`"
    off = f"`STRATA_{name}=0` turns it off" if name not in REPEAT_TEXT else "the Setup page or `DS41_REPEAT_TEXT=off` turns it off"
    if name == REPEAT_TEXT[0]:
        t = once(t, "`auto` (the default): off on every PC so far.", f"`auto` (the default): on with {on.replace(' PCs', ' of RAM')}, else off.", name)
    if name == "LOOP_RECOVERY":
        t = once(t, "then an answer (opt-in, 1.0).** `\"reasoning_loop_recovery\": \"answer\"`",
                 f"then an answer (on by default, 1.0: {on}; `STRATA_LOOP_RECOVERY=0` turns it off).** "
                 f"`\"reasoning_loop_recovery\": \"answer\"`", name)
        return once(t, "`\"reasoning_loop_recovery\"` in `strata-<model>.json` is `false` (the default),",
                    f"`\"reasoning_loop_recovery\"` in `strata-<model>.json` is `false` (the default; the Windows launcher: `\"{value}\"`),", name)
    if name == "DSPARK_PEN":
        t = once(t, "- `STRATA_DSPARK_PEN=1` (off by default, not measured yet)", f"- `STRATA_DSPARK_PEN=1` (on by default: {on}; {off})", name)
    if name == "KV_GATHER":
        return once(t, "in one op each (off by default;", f"in one op each (on by default: {on}; 0 turns it off;", name)
    if name == "CHUNK_BOUNCE_MIB":
        return once(t, "at most N MiB each (default 1024),", f"at most N MiB each (default 1024; {value}: {on}),", name)
    if name == "ENGRAM_READAHEAD":
        return once(t, f"| {var} | **on** on the file-tier profile (64-128 GB) |", f"| {var} | **on** on the file-tier profile (64-128 GB) and: {on} |", name)
    if name == "CPU_SHARE_FIRST":   # and STRATA_POOL_DEP's row
        t = once(t, "`STRATA_CPU_SHARE_FIRST=1` (off, not measured yet since its fix):",
                 f"`STRATA_CPU_SHARE_FIRST=1` (on by default, with `STRATA_POOL_DEP=1`: {on}; {off}):", name)
        t = once(t, "| `STRATA_POOL_DEP` | off | exact, no gain measured in the engine |",
                 f"| `STRATA_POOL_DEP` | **on**, `1`: {on} (`STRATA_POOL_DEP=0` turns it off) | exact |", name)
        return once(t, "nothing with one; earlier engine runs: +0.25%. The same bits",
                    "nothing with one. In the engine it is measured together with `STRATA_CPU_SHARE_FIRST`. The same bits", name)
    row = re.compile(rf"^\| {var} \| off \|([^|]*)\|(.*)$", re.M)
    if row.search(t):
        def on_row(m):
            how = re.sub(r"[,;] (?:new, )?not (?:compiled or )?measured (?:in the engine )?yet", "", m.group(1))
            rest = re.sub(r"^ Not measured yet(?:\. |; (\w))", lambda x: " " + (x.group(1) or "").upper(), m.group(2))
            return f"| {var} | **on**, `{value}`: {on} ({off}) |{how}|{rest}"
        return row.sub(on_row, t, count=1)
    head = re.compile(rf"^(- )?`STRATA_{name}=[\d./]+`( or `\d`)? \((?:off, |default 0; )not (?:compiled or )?measured yet", re.M)
    if len(head.findall(t)) != 1:
        sys.exit(f"make_default: docs/DETAILS.md has no 'off' line for STRATA_{name} - nothing was written")
    return head.sub(lambda m: f"{m.group(1) or ''}`STRATA_{name}={'1' if m.group(2) else value}`{m.group(2) or ''} "
                              f"(on by default{', `' + value + '`' if m.group(2) else ''}: {on}; {off}", t)


def changes(t, name, value, on, eol):
    """docs/delta/CHANGES.md: the switch's line says on; one that has none gets one after the list of the others"""
    var, off = f"`STRATA_{name}={value}`", f"`STRATA_{name}=0` turns it off"
    for tail in (", not measured yet:**", ":**"):
        t, n = re.subn(rf"^- \*\*Off by default{re.escape(tail)} `STRATA_{name}=[\d.]+`", lambda m: f"- **On by default ({on}; {off}):** {var}", t, flags=re.M)
        if n:
            return t
    if name in REPEAT_TEXT:   # one entry for the setting
        return t if name == REPEAT_TEXT[1] else once(t, "**Automatic**, the default, is off on every PC so far.",
                                                     f"**Automatic**, the default, is on with {on.replace(' PCs', ' of RAM')}, else off.", name)
    if name == "KEEP_COUNT":
        return once(t, f"** (opt-in switch, not measured yet): `STRATA_{name}=1`.", f"** (on by default: {on}): {off}.", name)
    if name == "CPU_SHARE_FIRST":
        t = once(t, "- **Fixed, off by default:** `STRATA_CPU_SHARE_FIRST=1`",
                 f"- **Fixed, and on by default with `STRATA_POOL_DEP=1` ({on}; {off}):** `STRATA_CPU_SHARE_FIRST=1`", name)
        return once(t, f"could be worse. It is not{eol}  measured again yet.", "could be worse.", name)
    if name == "DSPARK_PEN":
        return once(t, "for fewer rejected drafts (off; not measured yet).", f"for fewer rejected drafts (on by default: {on}; `=0` turns it off).", name)
    if name == "LOOP_RECOVERY":
        return once(t, "  - Off by default: `\"reasoning_loop_recovery\": \"answer\"` ends", f"  - On by default ({on}; `STRATA_LOOP_RECOVERY=0` turns it off): "
                       f"`\"reasoning_loop_recovery\": \"{value}\"` ends", name)
    if name == "GU2":
        return once(t, f"(after Basalt; off; not{eol}    measured in the engine yet;", f"(after Basalt; on by default, `{value}`:{eol}    {on}; `=0` turns it off;", name)
    if name == "COMMON_START":
        return once(t, "finds the place by itself (off; not measured yet).", f"finds the place by itself (on by default: {on}; `=0` turns it off).", name)
    if name == "CACHE_PARK":   # two switches in one entry
        t = once(t, "two more opt-in switches** (not measured yet): `STRATA_CACHE_PARK=1` leaves",
                 f"two more switches:** {var} (on by default: {on}; `=0` turns it off) leaves", name)
        return once(t, "`STRATA_ARENA_PROMPT_FIRST=21` puts", "`STRATA_ARENA_PROMPT_FIRST=21` (off, not measured yet) puts", name)
    # an entry of its own: "- **What it is** (opt-in switch, not measured yet; ..): .. `STRATA_NAME=..`"
    own = re.compile(rf"^(- \*\*[^\n]*\*\* \()opt-in switch(?: for [^,()]*)?, not measured yet((?:(?!\n- )[^`])*)`STRATA_{name}=[\d./]+`( or `\d`)?", re.M)
    t, n = own.subn(lambda m: f"{m.group(1)}on by default: {on}; {off}{m.group(2)}{var}", t)
    if n:
        return t
    at = "- **Speed experiments, all off:**"
    return once(t, at, f"- **On by default ({on}):** {var}; {off} ([what it does](../DETAILS.md)).{eol}{at}", name)


def edit(files, items):
    """{path: new text} of `files` ({path: text}) with `items` (parse) on by default"""
    f = dict(files)
    eol = "\r\n" if "\r\n" in f[LOCAL] else "\n"
    table = lambda: ast.literal_eval("(" + f[LOCAL].split("MEASURED = (")[1].split(eol + ")")[0] + ")")   # noqa: E731
    same_pc = lambda a, b: "all" in (*a, *b) or set(a) & set(b)   # noqa: E731
    for name, value, classes, second in items:
        big = SWITCHES[name][1]
        card = " with a card" if second and big else "" if second else " with one card"
        var, on = f"STRATA_{name}", where(classes) + card + (f" of {big // 1000} GB or more" if big else "")
        if f'("{var}", ' in f[LOCAL].split("MEASURED = (")[1].split(eol + ")")[0]:
            sys.exit(f"make_default: {name} is on already (its row is in {LOCAL}): nothing was written")
        if name in OVER:
            need = "STRATA_" + OVER[name]
            has = next((r for r in table() if r[0] == need), None)
            if not has or not (has[2] == ("all",) or set(classes) <= set(has[2])) or second and not has[4]:
                sys.exit(f"make_default: {name} was measured on top of {OVER[name]}: put {OVER[name]} for the same PCs in the list - nothing was written")
        for a in NOT_BOTH:
            r = next((r for r in table() if name in a and r[0][7:] in a and r[0] != var and same_pc(r[2], classes)), None)
            if r:
                sys.exit(f"make_default: {a[0]} and {a[1]}: with both on the same PC the second does nothing - nothing was written")
        row = "".join(f'    ("STRATA_{n}", "{value}", ({", ".join(chr(34) + c + chr(34) for c in classes)},), {SWITCHES[name][1]}, {second}),{eol}'
                      for n in (name, WITH.get(name)) if n)
        f[LOCAL] = once(f[LOCAL], f"{eol}){eol}RAM_CLASSES", f"{eol}{row}){eol}RAM_CLASSES", LOCAL)
        f[DETAILS] = details(f[DETAILS], name, value, on)
        f[CHANGES] = changes(f[CHANGES], name, value, on, eol)
        a, b = f[TEST].split("        off = (", 1)
        tup, rest = b.split("        sh = script()", 1)
        f[TEST] = a + "        off = (" + cut(cut(tup, var), "STRATA_" + WITH.get(name, name)) + "        sh = script()" + rest
    return f


def table():
    for n, (v, mib, text, needs) in SWITCHES.items():
        print(f"{n + '=' + v:30} {text:48} {'card >= 20 GB; ' if mib else ''}{'64-128 GB; ' if n in DRIVE else ''}{'one card; ' if n in ONE_CARD else ''}{needs}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("list", nargs="*")
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    items = parse(" ".join(a.list))
    if not items:
        return table()
    old = {}
    for p in (LOCAL, TEST, DETAILS, CHANGES):
        with open(os.path.join(a.root, p), encoding="utf-8", newline="") as h:
            old[p] = h.read()
    new = edit(old, items)
    for p in new:
        if new[p] != old[p]:
            print(("would change " if a.dry else "changed ") + p)
            if not a.dry:
                with open(os.path.join(a.root, p), "w", encoding="utf-8", newline="") as h:
                    h.write(new[p])
    for name, value, classes, second in items:
        print(f"  STRATA_{name}={value}: {where(classes)}{'' if second else ', one card'}; {SWITCHES[name][2]}")
    print("Left to do by hand: the measured numbers in docs/delta/CHANGES.md and docs/DETAILS.md; run serve.test_launcher_knobs, "
          "test_ds41_local.py and test_make_default.py.")


if __name__ == "__main__":
    main()
