# Using the API from a program

For your own scripts and batch jobs. Ready-made apps: [Apps](APPS.md). Every field and API: [DETAILS](../DETAILS.md).

The address is `http://127.0.0.1:8080/v1`. Any API key works until you set one, and any model name.
The numbers below are from our own tests on an RTX 3090 with 192 GB of RAM and the 1214 model.

## Many questions about the same text

Reading a long text costs far more than asking about it. The server keeps what it has read, so read it once:

1. **Put the fixed instructions and the text first, in the `system` message.** The server keeps a restore point near the end
   of that message if it is at least 1,024 tokens long. A long text in the `user` message does not get one by default.
2. **Keep that part byte-identical.** No date, counter or question in it. One changed character means everything behind it is
   read again. Tool definitions are part of it too.
3. **Put the question last, in the `user` message.**
4. **Use the same `reasoning_effort` for all questions about one text.** The level is written at the very start of the
   prompt, in front of your text, so another level reads the whole text again. `none` counts as a level of its own.
5. **Send all requests for one file in a row.** The server keeps the 4 most recently used of these starts, so jumping between
   many files reads them again.
6. **Ask many questions in one request**, with a number each. Try on your own task how many still get good answers.
7. **Ask for short lines as answers**, one per question (`12 T`, `13 F`), and say exactly how many. Writing is the slow part.
8. **Use streaming** (`"stream": true`). You see the answer grow, a waiting request gets a keep-alive every 10 seconds, and
   closing the connection stops the work. Without streaming nothing arrives until the answer is finished.
9. **Treat `finish_reason` `"length"` as unanswered**, also when some text came. Ask again with more room. If the answer
   repeats itself, more room does not help: ask for fewer entries or numbers instead of long names.

Without the setting below, the last 128 to 639 tokens of the kept part are read again, so a text just over 1,024 tokens gains little. Requests
with pictures are always read in full.

The setting **Many questions about the same text** (chat page, Setup tab; or `DS41_REPEAT_TEXT=on` in `ds41-paths.bat`) shortens the
wait for the first word of a short question about a known text. **Automatic**, the default, says on the page whether it is on for your
PC. With 64 GB of RAM it is off until you turn it on: it keeps slightly fewer experts in RAM then, so writing is up to about 3% slower.
Normal chats don't get faster. With 192 GB of RAM, the setting on:

| Question about a known file | First word |
| --- | --- |
| one note to check | 1.44 s |
| a very short question | 0.98 s |

### Asking the hard cases again with more thinking

A good plan is to ask everything with `none` or `medium` first and only the doubtful cases again with a higher level. The
second round cannot use what the first one read: it costs **one full read per file**. After that read the file is kept for
the new level too. So:

- **Collect the hard cases of a file and ask them together**, or one after the other. Do not switch the level for each question.
- Each level of each file takes one of the 4 places. Finish a file, both rounds, before the next one, or do the second round
  after all files; both cost the same reads.
- If a file has only one or two hard cases and is long, reading it again can take longer than the answer.

### Example in Python

Only the standard library. It asks three questions about one file and reports a cut answer as unanswered.

```python
import json
import os
import urllib.error
import urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"
KEY = os.environ.get("DELTA_API_KEY", "none")     # only needed if you set a key

THINKING = 8192                                   # the most tokens it may think
ANSWER = 1000                                     # room for the answer
MAX_TOKENS = -(-4 * THINKING // 3) + ANSWER       # 4/3 of the thinking, plus the answer

RULES = "You check statements about the file below. Answer one line per statement: its number, then T or F.\n\n"


def ask(text, question):
    body = {
        "model": "deepseek-v4.1-flash-1214",
        "messages": [
            {"role": "system", "content": RULES + text},      # always the same bytes for one file
            {"role": "user", "content": question},            # only this changes
        ],
        "reasoning_effort": "medium",
        "reasoning_budget_tokens": THINKING,
        "max_tokens": MAX_TOKENS,
        "stream": True,
    }
    request = urllib.request.Request(URL, json.dumps(body).encode("utf-8"), {
        "Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    answer, finish, usage = [], None, {}
    with urllib.request.urlopen(request, timeout=600) as reply:
        for line in reply:
            if not line.startswith(b"data: "):
                continue                                      # empty lines and keep-alives
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"]["message"])
            usage = chunk.get("usage") or usage
            for choice in chunk["choices"]:
                answer.append(choice["delta"].get("content") or "")     # the thinking is in "reasoning_content"
                finish = choice.get("finish_reason") or finish
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    print(f"[{finish}: {cached} of {usage.get('prompt_tokens')} prompt tokens from the cache]")
    return "".join(answer) if finish == "stop" else None      # None = unanswered, ask again


with open("example.c", encoding="utf-8") as f:
    source = f.read()

questions = [
    "1. The file is opened before it is read.\n2. Every buffer is freed.\n\nExactly 2 lines.",
    "3. The loop can run past the end of the array.\n4. Errors are returned to the caller.\n\nExactly 2 lines.",
    "5. The function can be called from two threads.\n\nExactly 1 line.",
]
for q in questions:
    try:
        print(ask(source, q) or "unanswered: ask again with more room")
    except urllib.error.HTTPError as e:                       # 400: the request is wrong; 429 and 503: try later
        print(e.code, e.read().decode("utf-8", "replace"))
```

### Example with curl

For a Linux, macOS or Git Bash window. `-N` shows the answer as it is written.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-v4.1-flash-1214",
    "messages": [
      {"role": "system", "content": "Answer from the text below, one line per question.\n\nThe shop opens at 9 and closes at 17. It is closed on Sundays."},
      {"role": "user", "content": "1. When does it open?\n2. Is it open on Sundays?\n\nExactly 2 lines."}
    ],
    "reasoning_effort": "none",
    "max_tokens": 200,
    "stream": true
  }'
```

This text is too short to be kept. Put your own long text in its place to see `cached_tokens` rise with the second question.

## How much room to give: `max_tokens`

`max_tokens` covers the thinking **and** the answer. When it runs out the answer is cut, or there is none. Cut
answers cost time and bring nothing.

- **The rule: at least 4/3 of the thinking cap, plus the answer.** The cap is your `reasoning_budget_tokens`, or 32,768 if you
  send none. Below a cap of 1,536: the cap plus 512, plus the answer.

  | Thinking cap | Answer up to | `max_tokens` |
  | --- | --- | --- |
  | none (`reasoning_effort` `"none"`) | 500 | 500 |
  | 4,096 | 1,000 | 6,500 |
  | 8,192 | 1,000 | 12,000 |
  | 32,768 (built in) | 4,000 | 48,000 |

- **Why 4/3:** the server keeps a quarter of `max_tokens` for the answer (at least 512 tokens, at most half). A cap that does
  not fit beside that is lowered. If you sent the cap yourself, the reply then has `strata_thinking_budget` with the cap you
  asked for and the one that was used.
- **Large values cost nothing** while the answer stays short. They only have to fit the context (below).
- **Without `max_tokens`** a reply ends after 61,440 tokens at the latest, or where the context ends.
- **`"length"` has other causes too:** the server also ends a reply that repeats one token 256 times.

## How much it thinks

| Field | Values | What it does |
| --- | --- | --- |
| `reasoning_effort` | `none`, `low`, `medium`, `high` | How thoroughly to think. Without it: `high`. A request, not a limit |
| `reasoning_budget_tokens` | a whole number; `0` = no cap | The most tokens it may think. Then the thinking is closed and it answers. Without it: 32,768 |

Also accepted, not measured: `minimal` (the same as `low`), `max`, and a number from 1 to 100 (`low` is 50, `medium` 62, `high` 75, `max` 100).

`none` answers at once. The other levels save less than their names suggest. We took questions that `high` had answered right
and asked them again:

| Level | Tokens written, against `high` | Still right |
| --- | --- | --- |
| `medium` | 9.5% fewer | 65 of 65 |
| `low` | 11% fewer | 64 of 66 |

This is one test on maths and logic questions, so the small difference between the two can be chance, and other tasks can
behave differently. **Start with `medium`.** For a firm limit use `reasoning_budget_tokens`; a cap that is too small cuts off
thinking the answer needed. For simple look-ups try `none` and check a sample by hand.

The thinking comes in `reasoning_content`, apart from the answer in `content`. `completion_tokens` counts both.

## Accuracy against speed: `route_bias` and `-exact`

To be faster, the model leans towards the parts that are already on the graphics card. For one request you can change that:

- **`"route_bias"`: a number from 0 to 1.** `0` is exact and slowest, `0.05` is closer to exact than the normal `0.10` of
  1214, `0.2` is faster and less accurate. Anything else is refused with a 400.
- **A model name that ends in `-exact`**, such as `deepseek-v4.1-flash-1214-exact`, does the same as `"route_bias": 0`. Handy
  for apps that cannot send extra fields. If a request has both, `route_bias` counts.

Both hold for this request only, thinking and answer. The reply says what was used in `timings.route_bias`. "Exact" means
that no shortcut is taken when choosing experts; the model file itself is still a compressed one.

## Is the cache working: `cached_tokens`

`usage.prompt_tokens_details.cached_tokens` says how many of the `prompt_tokens` did not have to be read. When streaming,
`usage` comes with the last chunk. The Anthropic API has it as `cache_read_input_tokens`, and there `input_tokens` counts
only the rest.

The first question about a text has few or none. If the second has none either, check in this order: is the start really
byte-identical, is `reasoning_effort` the same, is the `system` message over 1,024 tokens, were more than 4 other texts asked
about in between?

## The context limit

The prompt plus `max_tokens` must fit the context. Up to 1,048,576 tokens are possible; `GET /v1/models` shows yours as
`context_length`. A request that does not fit is refused with status **400** before anything is read. It is never cut silently:

```json
{"error": {"type": "invalid_request_error", "code": "context_length_exceeded", "message": "request exceeds the context window: prompt (1040000 tokens) + max tokens (48000) exceeds the context (1048576); requests are never truncated. Send a smaller max_tokens (at most 8568 here), ..."}}
```

Check for the `code`. Then send the `max_tokens` the message names, or a shorter text. `"fit_max_tokens": true` in the server's config shortens `max_tokens` by
itself; the answer can then be cut sooner.

## Several requests at once

You can send several; none is refused for being second (unless `queue_limit` is set in the config: then **429** with
`Retry-After`). But they do not run side by side:

- **The model reads one prompt and writes one answer at a time.** The other requests wait in the order they came.
- **Long answers take turns.** When others wait, a running answer pauses after at least 2 seconds of writing, and requests
  that have no word yet go first. That is fair to several people, but it does not make a batch faster.
- **So a batch job gains almost nothing by sending many at once.** Send one after the other. Put more questions in each request instead.
- **Give waiting requests a long time-out**, or use streaming and its keep-alives.

> **Gap, not measured yet: reading several waiting questions together.** There is a prototype that reads the new parts of
> waiting requests with the same start in one go. It is off by default, and we have no numbers. Do not plan with it.
> This section will say when it helps.

More on turns: [Several users at once](../DETAILS.md#several-users-at-once).
