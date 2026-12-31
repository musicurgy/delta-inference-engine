# What's new in 1.0, in full

[Back to the README](../../README.md)

The 1214 numbers and the times in the tables here were measured on the finished build.  The 1017 writing speeds are from earlier builds (192 GB: 0.95).
The single gains further down compare one change with and without
it, on builds made on the way there; they do not add up.  All on one RTX 3090 with 192 GB of RAM, at the default sampling
(temperature 1, top-p 0.95), unless a line says otherwise.  Where a line gives no number, none is given on purpose:
either nothing was measured, or it was measured with text the PC had read before, which is faster than new text.

**Writing speed** (six chats of up to 1,500 tokens with thinking on):

| RAM | Model file | 1214 | 1017 |
|---|---|---|---|
| 192 GB | UD-IQ2_XXS | 49.8 tok/s | about 43 |
| 128 GB | UD-IQ2_XXS | 44.3 tok/s | about 42 |
| 96 GB | UD-IQ2_XXS | 36.1 tok/s | - |
| 64 GB | UD-IQ2_XXS | 29.0 tok/s | - |

The 128, 96 and 64 GB rows are the 192 GB PC with the extra RAM held back and only as much memory locked for the graphics
card as a PC of that size can lock, not real PCs of that size.

**Time to the first word** (192 GB, text the PC had never seen):

| New text of about | 0.95.1 with 1017 | 1.0 with 1214 | 1.0 with 1017 |
|---|---|---|---|
| 1,000 tokens | 5.0 s | 3.0 s | 3.0 s |
| 4,000 tokens | 7.6 s | 5.3 s | 5.3 s |
| 12,000 tokens | 18.6 s | 10.1 s | 9.8 s |
| 19,000 tokens | 21.6 s | 14.8 s | 15.0 s |
| 30,000 tokens | 27.2 s | 21.2 s | 19.8 s |
| 55,000 tokens | 46.4 s | 35.3 s | 35.8 s |

**The 99 questions** (maths, knowledge, reasoning, coding; UD-IQ2_XXS): 1214 as shipped scored 59
(one run).  1017 as shipped in 0.95 scored 55, 53, 56 and 61 (average 56).  Two runs with the same settings have
differed by up to 8 points, so this does not show that one is better.  The full, unquantized models scored 63 (1214, DeepSeek's
API) and 55 (1017, hosted by Parasail), one run each.  1214 as UD-IQ1_M with a 96 GB PC's settings scored 55 in one run.

**What the new defaults were measured with:** the speed-ups that 1.0 turns on by default were measured with 1214 and one
graphics card (RTX 3090) only. 1017 gets those that are not marked as 1214's too; its speed and answers with them have not been
measured. The Setup card's Multi-GPU switch turns nearly all of them off.

- **DeepSeek V4.1 Flash 1214 is the new default.** DeepSeek's checkpoint of 14 December 2026 runs with its own drafter, its own
  expert ranking and drafter expert counts, built from 1214's weights and routing.
- **With 96 or 64 GB of RAM the 2-bit file (UD-IQ2_XXS) is now the recommended one.** It is closer to the full model than the
  1-bit UD-IQ1_M, which writes faster and stays in Choose Model ([both measured](MODELS.md#2-bit-or-1-bit-with-96-or-64-gb-of-ram)).
  If you have UD-IQ1_M it stays in use: nothing is downloaded, and one line at the start says so. 1017 keeps its picks.
- **32 GB cards are no longer held back.** The launcher gave the settings measured on 24 GB (wider prompt batches, the pinned RAM that
  follows the chat, smaller copy pieces) only to 24 GB cards. Bigger cards now get them too (not measured on one yet).
- **12 GB cards now use the drafter**: about 20% faster writing, measured on a real RTX 3060 (PCIe x4) with the settings of a PC with
  128 GB of RAM (11.6 -> 13.8 tok/s) and of one with 64 GB (9.9 -> 11.8, at route bias 0.15). It was left out because such a card once
  ran out of memory; the cause was the locked RAM, not the drafter. If you have such a card, the next start offers to set the drafter up:
  a 7.9 GB download and about 5 minutes of work (20 on a 4-core processor); it needs about 21 GB free while it runs and keeps 4.2 GB.
  N, no answer within a minute or a failed download starts the model without it.
- **16 GB cards with 64 or 96 GB of RAM** no longer ask Windows for more locked RAM than it gives (found by reading the code, not on
  such a PC).
- **12 and 16 GB cards: wider prompt batches** (measured on an RTX 3060 with a 128 GB PC's settings: 8,000 tokens: 33 s instead of 97 s, 1,000 tokens: 15 s instead of 18 s): `DS41_SMALL_CARD_PROMPTS=0` turns them off. Setup and Choose Model
  now say what their speeds, measured on a 24 GB card, mean for a smaller one, and under 10 GB the first start asks before it downloads a model.
- **Cards under 22 GB keep the right drafter experts for 1214.** They load a shorter list of the drafter's experts, and
  1214's list had been counted wrongly (only the first of the five drafts). Counted over all five, that shorter list
  writes about 7% faster (38.2 -> 40.8 tok/s; 12 short jobs at temperature 0 and 1, run on the RTX 3090 with the small card's list). Cards
  with 22 GB or more keep a longer list and gain nothing measurable. `STRATA_DSPARK_COUNT` now counts every draft.
  1017's list is counted again the same way; its speed with the new list has not been measured.
- **On by default (all PCs with one card; `STRATA_SPLIT_LIVE=0` turns it off):** `STRATA_SPLIT_LIVE=1` splits each layer's missing experts between copies to the card and the
  processor so that both should finish together, instead of always half and half. Writing was 5.8% faster (RTX 3090,
  192 GB with every expert in RAM; 12 short and agent-like prompts at temperature 0 and 1, two runs each way: 45.1
  against 42.6 tok/s). Its effect on the answers' quality has not been measured.
- **On by default (all PCs with one card; `STRATA_SUM_ONE=0` turns it off):** `STRATA_SUM_ONE=1` adds up a layer's experts in one step instead of several.
- **On by default (all PCs with one card; `STRATA_SHEXP_EARLY=0` turns it off):** `STRATA_SHEXP_EARLY=1` starts each layer's shared expert while the PC still waits
  for the layer's routing.
- **Off by default, not measured yet:** `STRATA_XQ_EARLY=1` (with `STRATA_SHEXP_EARLY=1`) prepares the experts' input on
  the card while the PC waits for the layer's routing.
- **On by default (192 GB PCs with one card of 20 GB or more; `STRATA_STAGE_AHEAD=0` turns it off):** `STRATA_STAGE_AHEAD=1` copies part of the next layer's experts to the card while a
  long prompt's attention runs.
- **Off by default, not measured yet:** `STRATA_CHUNK_XROWS=1`: while a long prompt is read, only the rows the processor needs
  are copied to RAM, instead of all of them after every 512 tokens.
- **Off by default, not measured yet:** `STRATA_CPU_SHARE_MID=1` starts the processor's experts before the card steps
  that wait for copies.
- **On by default (all PCs with one card; `STRATA_TAP_ASYNC=0` turns it off):** `STRATA_TAP_ASYNC=1` no longer stops the card three times a pass to read the
  drafter's input.
- **Off by default, not measured yet:** `STRATA_JOIN_COPIES=1` joins the many tiny copies between two passes into two.
- **Off by default, a prototype, not measured yet:** `STRATA_READ_TOGETHER=2` (up to 4) reads the new parts of questions that
  wait at the same time in one go when each one's start (the same file, for example) is already kept.
- **Off by default, not measured yet:** `STRATA_INDEXER_CAND=1` saves work in long chats (above 16K tokens): layers that
  choose among another layer's candidates score only those. The same text.
- **Off by default, not measured yet:** `STRATA_PF_AHEAD=0.8` copies the next layer's likeliest expert to the card while
  the current layer still runs.
- **Off by default, not measured yet:** `STRATA_PF_EARLY=1` copies one likely expert of the next layer while a layer waits for
  its own missing ones.
- **Off by default, not measured yet:** `STRATA_FEWROW_IL=1` reads DeepSeek's dense matrices with a kernel made for 2 to 4
  tokens a pass (NVIDIA).
- **Fixed, and on by default with `STRATA_POOL_DEP=1` (all PCs with one card; `STRATA_CPU_SHARE_FIRST=0` turns it off):** `STRATA_CPU_SHARE_FIRST=1` gave the processor the previous layer's input when
  `STRATA_D3_DMA_EARLY` was on (the launcher's setting), so answers came out different and could be worse.
- **The first start no longer ends without a word.** With a model already in the folder, N to "Download and prepare them
  now" starts that model without the missing parts (it closed the window when the model had just been picked from the
  list); a download of the small parts that fails (no internet, a full drive) does not hold the model back either. Where it
  cannot start, it says why. A model of which only some files are there is named as such and its download goes on; a
  first setup that was interrupted continues instead of "starting with the packages already installed".
- **Pictures that are on but not set up say what is missing** (often PyTorch, after an update into a new folder), in the
  chat page and in the API's answer, and `Enable Pictures.bat` installs it. It downloads only
  what pictures need, says the sizes and asks first, and keeps a choice made before (`gpu:1`, `main`). A PyTorch whose
  files are damaged or whose installation was interrupted is installed again; one that is whole but does not load (little
  free memory, for example) is named and left alone.
- **`Enable Voice.bat` follows the same rules:** it names the sizes, asks, downloads only what voice needs (it fetched the
  drafter too) and keeps a choice made before. "Set up" is said only when the speech runtime loads; a damaged one is
  installed again. `setup-ds41-models.bat` started by hand now asks before it downloads.
- **A start with nobody at the window goes on.** With the model there and only small parts missing, the question whether to
  download them answers itself with N after 60 seconds (`DS41_ASK_SECONDS`); an autostart entry waited for ever. Without
  a model it still waits.
- **The setup's free-space check** no longer counts a model download that was cut off as done: it starts again, so the
  whole file has to fit (the ds4 Q2 GGUF of 1017; 1214 does not have that file).
- **A folder name with `%`, `^`, `'` or `!` works** for the start and the setup.
- **A Python that was removed is noticed.** A finished `.venv` whose Python is gone is made again at the next start (it
  led to the question whether to build the engine). A model folder written with a slash or backslash at its end works.
- **Text about tool calls stays whole in the thinking.** When the model quoted DeepSeek's own tool-call tags while
  thinking, two of them were left out of the text the client got; a client that sends the thinking back then showed the
  model a damaged copy.
- **How 1214 picks its experts.** The engine nudges the model toward experts that are already on the GPU, which is
  where part of its speed comes from. 1214 loses more from a strong nudge than 1017 does, so it gets a gentle one: route bias
  0.10, while it thinks and in the answer (1017: 0.28; 1214's UD-IQ3_XXS: the bias is 0.15 with 192 and 64 GB of RAM, 0.20 with 128 and 96 GB of RAM; nothing is skipped with 96 and 64 GB of RAM). It also skips light experts that are not on the GPU and carry
  under a tenth of a token's weight (from 110 GB of RAM up): 2-3% of the expert calls in our runs. So the default does not compute every expert the model asks
  for, and its answers are not exactly those of the full model; Most exact does and skips nothing. On PCs that keep part of the experts on the drive, the model is also steered away from
  those while it thinks, and with 128 GB of RAM or less (UD-IQ2_XXS; with 96 and 64 GB UD-IQ1_M too) in the answer as well. New with 128 GB: UD-IQ2_XXS
  avoids them in answers too, writing 34.0 -> 39.2 tok/s in a short test (+15%), agreement with DeepSeek's own answers 92.8 -> 92.7% (general) and 94.7 -> 94.7% (code and maths); `STRATA_ANSWER_ROUTE_BIAS=0.10` with
  `STRATA_ANSWER_ROUTE_BIAS_FILE=0` = as before.
  The Setup card therefore shows one setting for 1214, Standard, beside Most exact; Fast and Quality stay for 1017.
  A Quality you chose earlier keeps its meaning on 1214: nothing is skipped, and the card shows it with the way back.
  `DS41_ROUTE_BIAS` (or Most exact) overrides all of this. Do not set `DS41_ROUTE_BIAS=0.28` for
  1214; remove that line if you still have it from 0.95.
  Unsloth's 1214 quants are as faithful to their model as the 1017 ones were (teacher-forced agreement with each
  model's own answers: UD-IQ2_XXS 93.4 / 95.1% for 1214 vs 92.8 / 95.4% for 1017, general / code + maths; UD-IQ1_M
  91.1 / 93.8% vs 91.5 / 93.6%).
- **The locked RAM follows the conversation.** Windows lets a program lock only about half of the RAM for the graphics card,
  and experts outside that part always ran on the processor. The locked part now follows the experts a conversation keeps
  using. Measured one after the other, without and with it (1214, with the memory limits of a PC of that size):

  | RAM | Without | With | Runs each way |
  |---|---|---|---|
  | 128 GB, UD-IQ2_XXS | 33.6 tok/s | 38.4 | two |
  | 96 GB, UD-IQ1_M | 32.0 tok/s | 38.4 | two |
  | 64 GB, UD-IQ1_M | 28.6 tok/s | 33.1 | one |
  | 192 GB, UD-IQ2_XXS | 40.9 tok/s | 41.9 | two |
  | 128 GB, 1017 UD-IQ2_XXS | 38.8 tok/s | 41.7 | one |

  These are from an earlier build (at 128 and 192 GB with a stronger nudge while thinking), so read them as gains, not as
  today's speed. At 192 GB the gain is close to the difference between two identical runs. Agreement with DeepSeek's API stayed the
  same (192 GB, thinking off: general text 93.0% with it and 92.7% without, code + maths 94.9% and 94.7%; two runs each way), and 30
  minutes of mixed use at 64 and at 96 GB gave no error. On by default for these files on a 24 GB card (at 128 GB from 20 GB);
  `STRATA_PIN_LIVE=0` turns it off. 128 GB PCs also keep 4 GB more RAM free for Windows and other programs.
- **Fixed: stopping a long prompt could crash the engine on the next message.** If you pressed Stop while a long prompt
  was still being read and then sent something shorter, the engine could end and needed about 45 seconds to come back.
  PCs that read some experts from the SSD (128 GB of RAM and less) were affected most. 0.95.1 has this bug too.
- **Fixed: tool calls without arguments in the short form.** A call written as one self-closing tag (an agent's "submit" or
  "finish") was lost and damaged the call after it. It is now read as a complete call; one that is only shown in the middle
  of an answer stays text.
- **Fixed: tool calls written inside the thinking.** A complete call of one of the request's tools that ends the thinking is
  now run when the reply ends there; before, the agent got an empty turn. With any answer after the thinking, or when the
  thinking says right before the call that it is an example or must not be run, it stays part of the thinking.
- **Fixed: tool arguments that clients refused.** Arguments the model wrapped in an extra "arguments" or "input" are unwrapped
  when the tool has no such parameter, a number too large for JSON is passed on as text, and a value for a parameter the
  tool declares as text stays text (it could arrive as a number). For a parameter that may be text or something else (a
  list, a number, an object), a value the model marks as JSON arrives as that type when the tool allows it, else as text.
- **Fixed: raw markup after a tool call.** When a reply stops inside its second (or later) call, the unfinished call is no
  longer shown as text; the calls before it are sent as before and the server window says what was left out.
- **A forced tool that does not exist is an error.** `tool_choice` with a function name that is not in the request's tools now
  returns a 400 that lists the tools it has. It used to be ignored.
- **Fixed: requests with only a system message** (or a developer message) now get an answer. The model used to continue the
  system text instead. A greeting from the assistant right after the system message is also read as its own turn now.
- **Fixed: Responses API, after an answer that was only thinking.** The next request kept no trace of that answer, so the
  conversation was read again from there. It is now a turn of its own, as in the other APIs.
- **Pictures on 1214.** 1214 has its own vision tower (every tensor differs from 1017's), so it gets its own vision
  file (checked against DeepSeek's own 1214 weights). Setup downloads it automatically with the model. It passes the
  picture check (5/5 on our picture test). 1017 keeps its vision file.
- **Smaller PCs.** Under 110 GB of RAM the launcher uses route bias 0.10 for a 1-bit file (UD-IQ1_M / IQ1_S) of both
  checkpoints and for 1214's UD-IQ2_XXS, without the skip of light experts. With 64 GB UD-IQ2_XXS gets 0.15, while it thinks and
  in the answer: about 8% faster than with 0.10 (+-6 over 12 pairs of replies), agreement 91.9 / 94.2% against 92.2 / 94.4% (general /
  code + maths; within the noise). On a card under 20 GB it stays at 0.10: a 12 GB RTX 3060 gained only 1%, and a 16 GB card was not measured. A `DS41_ROUTE_BIAS` of your own or the bias of an API request still wins.
- **1017 keeps working, and switching is automatic.** The launcher follows the model you run: a 1017 model file
  uses 1017's drafter and settings, a 1214 file 1214's. An existing 1017 install stays on 1017 after the update -
  no model files are downloaded until you pick a 1214 model in Choose Model (the update does replace the engine, ~0.7 GB). `DS41_CHECKPOINT=1017` / `1214` forces one.
- **A little faster prompt reading** (same answers as before, checked: agreement identical to the digit with both on or off).
  Fused prompt kernels (Basalt's idea) cut the expert phase of a prompt by 2-5%, and after a long prompt the drafter
  is paged back in while the prompt is still being read, so after a 32K prompt the first token comes ~0.7 s sooner
  (2.5 -> 1.8 s from the end of the reading). Both on by default; `STRATA_MMQ_FUSE=0` / `STRATA_DSPARK_BG=0` turn them off.
  Tried and not shipped: a cost-balanced CPU share of the prompt experts (30-40% slower here) and starting the drive
  reads earlier (no measurable gain).
- **Very long prompts are read in wider batches on 192 GB PCs** with a 24 GB card (1214 UD-IQ2_XXS): up to 25,344 tokens instead
  of 16,384, as Maya does. The batch width changes the words a little, as it always has with the free VRAM: over 49K tokens of
  unseen text the model's loss moved by +0.11% (95%: -0.20 to +0.41%). `DS41_PROMPT_BATCH=16384` = the old width.
- **Less waiting for experts when the whole model is in RAM** (192 GB PCs) with a 24 GB card. Experts go to the card in 256 MiB
  pieces instead of 1 GiB ones, with the same answers as before: 4-7% less time to the first word on prompts of a few hundred tokens. Prompts
  of 11,008 to 16,384 new tokens are now also read in one wide pass. That changes the rounding a little: over 24 texts the loss
  moved by +0.003 (95%: -0.003 to +0.010). `MIMO_CHUNK_STAGE_MIB=1024` and `STRATA_WIDE_PROMPT_MIN=16384` = as before.
- **Prompts read faster with 64 and 96 GB of RAM** and a 24 GB card (1214's UD-IQ2_XXS and UD-IQ1_M). The drive now reads up to 1.5 GiB of the next
  layer's experts ahead instead of 768 MiB, and does so for short stretches of a prompt too. The same answers and as much RAM as before:
  first word with 2-bit after 4,000 / 8,000 tokens: 64 GB 15.8 -> 14.4 / 17.5 -> 15.3 s, 96 GB 11.6 -> 10.4 / 12.5 -> 10.9 s (UD-IQ1_M at 96 GB: 1-3%). `STRATA_PREFILL_READAHEAD_NARROW=0`, `STRATA_BM_PREFILL_READAHEAD_MIB=768` and
  `MIMO_CHUNK_STAGE_MIB=1024` = as before.
- **Fixed: a wrong start of an answer when you go back to an earlier chat.** Asking the same prompt again (regenerate) after
  using another chat could start the answer with stray words left over from that other chat, or go wrong altogether.
  It depended on the prompt's length (an even number of tokens) and needed a short follow-up in the first chat. 0.95.1 has it too.
- **Web search: Keenable, and a Setup card.** Setup tab > Web search: Off (default), Keenable (no key needed), Brave,
  Tavily or your own SearXNG. Keenable keeps the queries it receives (its privacy terms). (Issues #3, #4.) Claude Code
  and Codex use it, and so can the chat page: the globe beside the message box turns it on for that chat only (off in
  every new chat) and a line there names the service the searches go to.
- **Version and update check.** Setup tab > Settings shows the version of this copy. "Check for updates" asks GitHub for
  the latest release, only when you press it, and links to its page.
- **192 GB PCs: the limit for experts in RAM is 147 GiB instead of 150** (UD-IQ2_XXS). All of its experts still fit
  (146.4 GiB), and the RAM used stays the same: the engine never took more than it loads. `DS41_ARENA_GIB=150` = the old limit.
- **Faster writing with the same text as before (Windows): +11%** on six fixed test texts with 1214 UD-IQ2_XXS, 192 GB and an RTX 3090
  (7-9% on thinking, answers and prose, 13-17% on copying and follow-ups; two pairs of runs). All 20 temperature-0 texts compared
  were identical with and without. It is seven switches measured together:
  `STRATA_HOST_SIMD`, `STRATA_ROUTE_PACK`, `STRATA_ROUTE_ZC`, `STRATA_DOWN72`, `STRATA_IQ_DOWN_MT`, `STRATA_IQ_FAST` and
  `STRATA_DSPARK_RING`; `=0` turns one off. The Linux script leaves them off (not measured there).
- **Less work on long prompts (Windows):** the attention of a long prompt is worked out in 32 parts instead of 8
  (`STRATA_ATTN_HEADS=32`). Answers can differ by rounding; the loss on a 16,384-token text was not higher. `STRATA_ATTN_HEADS=8`
  turns it off.
- **Less work on short and mid-size prompts (Windows):** the last 19 layers now read only a prompt's last 128 to 191 tokens, not up
  to 639. That can change an answer; after 56 real questions the loss on the full model's own words was not higher
  (-0.002, 95% range -0.007 to +0.002). `STRATA_ENC_CUT_STEP=0` turns it off.
- **Another 2% of writing speed (Windows):** 40.1 to 40.9 tok/s (two runs each way, 130 GiB of experts in RAM). After rejected drafts the
  engine often ran the last accepted token through the model again, in about one pass of six; now never. The same arithmetic, but a given seed's text can
  move. `STRATA_STATE_RING=0` turns it off.
- **Less RAM used while writing:** 4.6 GB less with every expert in RAM (192 GB PCs), 2.6 GB less with some on the drive. The
  drafter file's pages and unused prompt buffers are given back once the engine runs. `STRATA_DSPARK_TRIM=0` and
  `STRATA_CHUNK_BOUNCE_MIB=0` turn it off.
- **On by default (64, 96 and 128 GB PCs with one card):** `STRATA_D3_SPEC_YIELD=1`; `STRATA_D3_SPEC_YIELD=0` turns it off ([what it does](../DETAILS.md)).
- **On by default (64, 96 and 128 GB PCs with one card):** `STRATA_FG_PART_DMA=1`; `STRATA_FG_PART_DMA=0` turns it off ([what it does](../DETAILS.md)).
- **On by default (192 GB PCs with one card):** `STRATA_ENGRAM_READAHEAD=1`; `STRATA_ENGRAM_READAHEAD=0` turns it off ([what it does](../DETAILS.md)).
- **On by default (128 and 192 GB PCs with one card of 20 GB or more):** `STRATA_CHUNK_CPU_SHARE=1`; `STRATA_CHUNK_CPU_SHARE=0` turns it off ([what it does](../DETAILS.md)).
- **Speed experiments, all off:** `STRATA_PRESTAGE_NEXT` (made short prompts slower), and, not measured yet,
  `STRATA_SERVE_DSPARK_KEEP`,
  and `STRATA_PROMPT_SEED_VRAM=2`
  ([what each one does](../DETAILS.md#deepseek-v41-switches-on-by-default-095)). Without them the engine works as before.
- **Short prompts take less room on the card** (on by default: 128 and 192 GB PCs with one card of 20 GB or more): `STRATA_KEEP_COUNT=0` turns it off.
- **Long prompts, two more opt-in switches** (not measured yet): `STRATA_CACHE_PARK=1` leaves part of the expert cache on the card
  while a prompt of more than 12,000 tokens is read; `STRATA_ARENA_PROMPT_FIRST=21` puts the experts a prompt needs in the fast part of the RAM.
- **A full graphics card no longer ends the engine in the middle of a prompt** (not tested on a real card yet): the prompt goes on
  in smaller pieces, and if even those do not fit, only that request fails, with a message that says why.
  The same when the PC runs out of RAM for the buffer that reads experts from the drive.
  When RAM is short in the middle of an answer, the engine goes on more slowly, and is fast again once there is room.
- **Fixed: sharing the experts between cards with the engine's own `--gpus` option could end the engine on a prompt** when
  `STRATA_CHUNK_CPU` was on (0.95 and 0.95.1; found in the code, not tested on two cards). The multi-GPU switch in the
  Setup card works another way and never had this fault.
- **Engram rows of a prompt read earlier and faster** (opt-in switch; measured, no clear gain over `STRATA_ENGRAM_READAHEAD=1`, so it stays off): `STRATA_ENGRAM_EARLY=1`.
- **1214's 3-bit file, Unsloth UD-IQ3_XXS, can be downloaded and run** (Choose Model, 395 GB, from 60 GB of RAM). The best
  accuracy measured here: 94.8% general and 96.7% code + maths (UD-IQ2_XXS 93.1 and 94.8%). It writes slower (35.6 tok/s with
  192 GB of RAM) and long prompts take longer (8,000 tokens: about 12 s to the first word). UD-IQ2_XXS stays the recommended file.
- **Other files with Engram tables in Q6_K or Q8_0** (opt-in switch, none of them run yet): `STRATA_ENGRAM_Q6Q8=1` lets
  1214's UD-IQ3_S, UD-Q3_K_XL and UD-Q4_K_XL start. Choose Model hides them without it.
- **1214's 3-bit file (UD-IQ3_XXS) has its own settings.** It leans more towards loaded experts than the 2-bit files do, which costs
  some of its accuracy, and it reads long prompts in wider batches. Agreement: general / code + maths.
  192 GB of RAM: route bias 0.15, experts on the drive avoided in answers too, skip 0.1, prompt batch 16384: 35.6 tok/s, 94.8 / 96.7% agreement, 8,000-token prompt: first word after 11.7 s.
  128 GB of RAM: route bias 0.2, experts on the drive avoided in answers too, skip 0.1, prompt batch 16384: 27.3 tok/s, 94.3 / 96.8% agreement, 8,000-token prompt: first word after 18.3 s.
  96 GB of RAM: route bias 0.2, experts on the drive avoided in answers too, nothing skipped, prompt batch 16384: 23.7 tok/s, 94.4 / 96.5% agreement, 8,000-token prompt: first word after 21.2 s.
  64 GB of RAM: route bias 0.15, experts on the drive avoided in answers too, nothing skipped, prompt batch 16384: 17.6 tok/s, 8,000-token prompt: first word after 26 s, agreement not measured at 0.15: 94.3 / 97.1% at 0.10 and 94.2 / 96.4% at 0.20.
  `DS41_BIAS_3BIT=0`, `DS41_SKIP_3BIT=0` and `DS41_BIG_PROMPT_BATCH=0` bring the usual 1214 settings back.
- **Low RAM mode (opt-in switch):** `DS41_LOW_RAM=1` keeps three quarters of the experts in RAM (UD-IQ2_XXS:
  110 instead of 147 GiB; the engine uses ~140 GiB, against ~176 measured with 150) without steering around the drive's experts:
  agreement with DeepSeek measured the same; writing ~10% slower, prompts slower (more reads from the drive).
  `DS41_LOW_RAM=N` sets the size in GiB. Handy when you want RAM for other programs while the model runs.
- **Skipping light experts that are not in VRAM** (`STRATA_EXPERTS_SKIP_W`, Maya's idea): on by default for 1214 at
  0.10 (part of its setting above); off for 1017. `STRATA_EXPERTS_SKIP_W=0` turns it off; larger values are faster
  and lossier (0.20: +18% writing speed for about -1.3 / -0.3 points of agreement, general / code + maths).
- **Drafted words skip more light experts** (opt-in switch, not measured yet; changes answers slightly):
  `STRATA_EXPERTS_SKIP_ROWS=0.08` lets the rows of drafted words go without a missing expert when its weight times the
  word's chance to be kept is under 0.08. The next word itself is treated as before.
- **Light experts on the drive are left out** (opt-in switch for PCs with 64 to 128 GB, not measured yet; changes answers):
  `STRATA_EXPERTS_SKIP_DRIVE=0.13` skips a drive read whose expert has less than 13% of a word's routing weight.
- **Light experts may finish one layer late** (opt-in switch, not measured yet; changes answers slightly): `STRATA_LATE=0.15`
  lets the processor finish missing experts of little weight while the card already runs the next layer's attention.
- **Keeping more drafted words** (opt-in switch, not measured yet; changes answers): `STRATA_ACCEPT_LENIENT=0.5` keeps a drafted
  word the exact test refuses when the model gives it at least half the chance of its best word. Off at temperature 0.
- **The processor's own time in the live split** (opt-in switch, not measured yet): `STRATA_SPLIT_CLOCK=1`, with
  `STRATA_SPLIT_LIVE` and `STRATA_CPU_SHARE_FIRST`.
- **The mixing of the four streams in one step** (on by default: all PCs with one card; `STRATA_HC_ONE=0` turns it off): `STRATA_HC_ONE=1`.
- **Room for more experts while the conversation is short** (opt-in switch, not measured yet): with `STRATA_KV_START=131072`
  the memory for a long context stays with the experts until a request needs it.
- **A bias of its own for the next word and for drafted words** (opt-in switch, not measured yet; changes answers slightly):
  `STRATA_ROUTE_BIAS_ROWS=0.05/0.25` favours the experts on the card less for the next word and more for drafted words that
  will probably be thrown away.
- **A stricter rule for what the skips count as missing** (opt-in switch, not measured yet; changes answers slightly): with
  `STRATA_SKIP_SOUND=1` or `2` a word's experts no longer depend on copies guessed for the drafted words after it.
- **Another choice of which experts stay on the card** (on by default: all PCs with one card of 20 GB or more; `STRATA_LRU_FREQ=0` turns it off): `STRATA_LRU_FREQ=0.9` keeps the
  experts used most in the last passes instead of the ones used last.
- **Known upstream quant issue:** Unsloth's IQ2-class GGUFs (1214 and 1017) carry a small zero-sign bias from llama.cpp's
  quantizer (llama.cpp #35179). In these files we measured it at under 0.5% of weight size, only in the first 256 inputs
  of each expert row; our quality tests are unaffected. (Our own drafter had a larger dose of it; removing it changed
  neither its acceptance nor speed, so the shipped drafter stays.)
- **Fixed: garbled short replies of 1214 with thinking off.** A bare "hi" often got an answer that broke off or had stray words in
  it. Other engines had this too; the cause is a few experts that 1214 uses only for the very first position of a text. The
  engine now leaves them out while it writes. "hi" at the default sampling: 31 of 60 replies broken before, 0 of 60 after;
  later 0 of 1,200 (UD-IQ2_XXS and UD-IQ1_M, thinking off and on). One case is left: a reply whose start the app
  wrote itself. The cause was found by others first; thanks to the SGLang, Unsloth and oMLX projects.
  `STRATA_SINK_GUARD=0` turns it off.
- **The PC stays awake while it is answering.** The screen may still turn off, and an idle server lets the PC sleep.
  Sleep with the model loaded is not tested.
- **Source builds refuse CUDA 13.2** (its compiler breaks the IQ1_S / IQ2_S kernels). Release zips are built with 13.0.
- The prompt format follows DeepSeek's 1214 encoder (94/94 conformance cases against both templates). Special tokens
  typed inside tool schemas, JSON keys or message text stay plain text (no forged turns), and long agent sessions
  render their prompt in linear time.
- **Optional stop at a second `</think>`** (`STRATA_THINK_END_STOP=1`, off by default): ends a reply if the model starts
  a second thinking block inside its answer.
- **Model menus:** Choose Model and the Setup tab list both checkpoints' files, with each one's own measured numbers;
  1214's Unsloth files are pinned to the measured upload. Only files that can start are listed: 1214's UD-IQ3_S,
  UD-Q3_K_XL and UD-Q4_K_XL store their Engram tables in formats the engine does not read yet, and 1017's UD-IQ3_S now
  says that it needs the ds4 Q2 GGUF. A file's header is checked before its download starts. `-exact` model names now decode exactly on 1214 as well.
  UD-Q2_K_XL is marked "not tried on 1214", and the Setup card's Multi-GPU switch says which one-card speed-ups it turns
  off on your PC.
- **New agent sessions start faster.** Coding agents open every session, and every sub-agent, with the same long block of
  instructions and tools. The engine now saves a restore point near the end of that block, and a new session with the same
  block starts there instead of reading it again. Time to the first token of a new session, on the 192 GB PC:

  | Instructions + tools | Experts in RAM | Read in full | From the saved block |
  |---|---|---|---|
  | ~15K tokens | 130 GiB | 14.3 s (median) | 3.8 s (median) |
  | ~15K tokens | 90 GiB | 16-20 s | 6-8 s |
  | ~5K tokens | 90 GiB | 9.9 s | 5.7 s |
  | ~1.5K tokens | 90 GiB | 7.5 s | 5.8 s |

  (Measured with these RAM sizes set by hand; the launcher uses 147 GiB on that PC.) The limits: the block must be the
  same up to near its end, so a date or folder that changes early in it means a full read; blocks under 1024 tokens and
  requests with pictures are read in full; the last 4 blocks are kept, in at most 2 GiB of RAM, until the engine stops.
  On by default; `STRATA_SHARED_PREFIX=0` turns it off ([details](../DETAILS.md#deepseek-v41-switches-on-by-default-095)).
- **A setting for many separate questions about the same text** (Setup tab: **Many questions about the same text**, Automatic / On /
  Off; or `DS41_REPEAT_TEXT=auto`, `on` or `off` in `ds41-paths.bat`). For programs that use the API and coding tools: the first word
  of a short question about a text the server knows comes sooner. Normal chats don't get faster.

  | Text of about 9,000 tokens, then | 64 GB, off | 64 GB, on | 96 GB, off | 96 GB, on |
  |---|---|---|---|---|
  | a very short question | 7.98 s | 3.93 s | 5.10 s | 2.42 s |
  | one note to check | 8.65 s | 4.88 s | 5.32 s | 3.22 s |
  | ten notes to check | 8.23 s | 6.85 s | 5.38 s | 4.45 s |

  (UD-IQ2_XXS, the 192 GB PC with the limits of a smaller one.) **Automatic**, the default, is on with 96, 128 and 192 GB of RAM with one card, else off. With 64 GB of RAM
  it stays off unless you turn it on: it then keeps slightly fewer experts in RAM, so writing is up to about 3% slower. Off gives
  back exactly what there was before. How to use it: [API](API.md).
- **A cancelled prompt gives its graphics memory back.** Stopping a prompt while it was read used to drop the experts
  held on the graphics card, because the stopped read still held the memory they needed (6 of 6 stops in a test). Now they
  are kept (8 of 8, prompts of up to about 8K tokens). A longer prompt needs that memory itself and clears them. After such
  a prompt is stopped, the engine now loads them and the drafter again as soon as it has been idle for a quarter of a
  second; before, the next message waited for that (1.7-2.4 s longer for its first token).
  In a chat with thinking, stopping a follow-up while it was read also made the next message read the whole chat again; the
  chat is now kept. And a prompt repeated right after a stopped read is no longer written slowly.
- **Encoded pictures no longer pile up in the temp folder, and the log no longer quotes requests.** Closing the window now removes
  the server's folder of encoded pictures, and the next starts remove old ones. A refused request or an unread document is
  logged without its text, file name or tool names; the program that asked still gets the full message.
- **Regenerate in the chat page:** a button under the last answer writes it once more; Undo brings the old one back. An
  answer that stopped at its length limit now says so.
- **`DS41_PRIORITY` can be set:** the start script no longer overwrites it (`normal` gives other programs an equal share of
  the CPU; the default stays `abovenormal`).
- **Going back in a chat no longer reads the prompt again.** Regenerating one of the last few prompts of the chat you are
  in starts from the state the engine still holds for it (the latest one and up to 4 earlier ones).
- **A repeated prompt is written with drafts again.** Asking the same prompt again after using another chat wrote the whole
  reply without the drafter, one token at a time.
- **Short prompts that fit are read in one pass.** Some of a few hundred tokens were read in two (567 tokens as 512 + 55),
  because the graphics memory for them was counted before it had been freed.
- **Text completion: `POST /v1/completions`.** The model continues a prompt as it is, or with `suffix` writes the text
  between two pieces of code. Made for code completion in editors and for text-completion apps; not tried with a real one
  yet.
  [What it takes](../DETAILS.md#text-completions-v1completions).
- **JSON replies follow their schema while they are written.** With a JSON response format, or a tool marked `strict`, the
  model can no longer write broken JSON, leave out a required field or use a value that is not allowed. Before, only the
  finished reply was checked. It costs no measurable speed: the same 40
  requests were written at 47.8 tok/s with it and 46.7 without (thinking off), 43.8 and 44.2 (thinking on). `STRATA_JSON_GRAMMAR=0` turns it off.
  When a schema is not enforced to the reply's end, the reply says so (`strata_format`).
- **Ollama's API** (`/api/chat`, `/api/generate`, `/api/show`, `/api/tags`, `/api/ps`, `/api/version`). Made for apps that
  only know Ollama, such as VS Code Copilot's Ollama provider; not tried with a real one yet. The address is
  `http://127.0.0.1:8080`, without `/v1`. [What it takes](../DETAILS.md#ollamas-api-apichat-apigenerate).
- **Helper and embeddings models on the processor start while the model writes.** They ran at a low priority, and beside a
  busy engine they did not come up at all.
- **An engine that keeps stopping is no longer started again without end.** After three stops in a row without a finished
  request (a start that fails counts too), the server leaves it off and says why: in its window, in the API's error and on
  the chat page, which has a **Try again** button (`POST /load` does the same). A crash after finished requests still
  recovers by itself. After an "out of memory" the next start also locks about a tenth less RAM for the graphics card
  (cards of 20 GB or more, and not with a `STRATA_ARENA_PIN_GIB` of your own).
- **Settings of your own that the launcher used to overwrite.** `STRATA_ARENA_PIN_GIB` (GiB of RAM locked for the graphics
  card), `STRATA_TIER_BATCH_PCIE`, `STRATA_SERVE_LOOKUP` and `STRATA_SERVE_DSPARK_EVICT` keep a value set before starting or
  in `ds41-paths.bat`. If one of them is left over there from an older version, it did nothing before and works now: remove
  it if you do not want it. The start prints your `STRATA_ARENA_PIN_GIB`; on a card under 14 GB a large one can run out of
  graphics memory.
- **Safer engine updates.** The new engine is downloaded, checked and unpacked next to the old one, which goes only once
  the new one is in its place. A failed download or a full drive leaves the old one as it was.
- **A warning when too little RAM is free.** The start says how much is free, how much it needs and what to close or set.
  It changes nothing by itself. Another line warns when 1214 runs with `DS41_ROUTE_BIAS` above 0.20.
- **Remove the model you no longer use.** **R** in `Choose Model.bat` lists the other checkpoint's files with their sizes
  and deletes them, for good, after you type `yes`. It refuses until the model in use has started once.
- **Several users or agents take turns.** While others wait, a long answer pauses between two tokens and goes on later, so
  nobody waits for someone else's whole answer. `"turn_seconds"` sets the shortest turn (2 seconds of writing; the server
  makes turns longer when a pause costs much), `0` turns it off. With four users who all start at once, the last one saw a first word
  after 19 s instead of 114, and all four together were written about 4% slower. A request with pictures is not paused.
  Pictures that the chat has sent before no longer wait for a turn of their own first.
  Used alone, nothing changes. An optional `"queue_limit"` answers **429** when that many requests wait.
  [How it works](../DETAILS.md#several-users-at-once).
- **A paused answer goes on where it was.** The engine holds its state, so nothing is read again
  and the random draws continue; answers with their own `seed` take turns too. `STRATA_TURN_HOLD=0` turns it off.
- **Chat and API fixes:**
  - A conversation that ends with an assistant message ("continue this reply", a prefill) gets the reply as the answer; it
    came back as thinking. JSON begun in that message is checked together with the reply.
  - An answer that was stopped or failed before it had any text is left out of the next prompt. Where the prompt shows
    earlier thinking (with tools), a turn with only thinking stays.
  - Half an emoji in a message (some apps cut text there) no longer fails the request and every later turn.
  - Token counts (`/v1/messages/count_tokens`, `/v1/responses/input_tokens`) count pictures at their real size.
  - `/props` says that the model supports tools, and a tool name with two `::` gets a 400 with the reason instead of a
    dropped connection. An Anthropic `tool_use` block without a name gets a 400 that names the field.
  - Tool calls the model did not close properly are recovered in more cases: a call whose own closing tag is missing, and
    two calls in a row without closing tags. A leftover closing tag no longer shows up in the answer (it stays in code and
    in backticks), and a call the thinking only wrote about no longer swallows the real one.
  - When the thinking reaches its limit (32,768 tokens in Delta), it ends in DeepSeek's own format, and at a point where the
    next message can reuse what the engine holds. It can run up to 16 tokens over for that.
  - A stop string that the last allowed token completes is reported as `stop`, not as `length`.
  - Web fetch reads pages that are not in UTF-8 in their own character set, and pages without a closing `</head>`, or with a
    title that is not closed, no longer come back empty.
  - The small helper programs the server starts (`nvidia-smi`, PowerShell, git) can no longer hang waiting for its input.
  - Requests that wait are answered in the order they came. With three or more waiting, a later one could go first, again
    and again. One that is cancelled while it waits gives its place up at once.
  - The setting `"parallel"` from upstream's documentation no longer stops the model from starting. This engine does not
    have it: it is ignored, and the server window says so.
  - With several API keys, `/status`, `/slots?verbose=1` and `/metrics` show the text of a running answer only to the key
    that asked for it. Before, every key could read it. Without a key (this PC only) nothing changes.
  - Optional: `"structured_output_retry": true` gives the model one more attempt when its JSON fails the check, with the
    error in front of it. The token counts include both attempts. Off by default.
- **Two fixes for going back and side requests:** after a short request that interrupted a longer chat, or a step back of a
  few tokens in one, the engine could read a few saved rows that belonged to other text. Found by reading the code; how often it
  changed an answer is not known.
- **Safer with files, pages and clients you do not control:**
  - HTML and CSV files and fetched web pages are read in a separate process with time and memory limits, as PDF and Office
    files are, and the reading ends when the client leaves. A long run of unfinished tags no longer slows it down.
  - An engine update stops, with the old engine in place, when the release's checksums cannot be read; only a release that
    has none goes unchecked. When a model's published checksums cannot be read, Choose Model says that, and no longer that a
    file differs and should be deleted.
  - JSON that is nested too deeply and numbers that are out of range (NaN and infinity too) get a 400 with the reason in
    every API; the connection was dropped without an answer.
  - Requests can set the route bias themselves, in every API: `"route_bias"` from 0 (exact, slower) to 1 (Ollama: in `options`),
    for that request only.  Without it nothing changes (docs/delta/APPS.md).
  - `"strata_prefix"` works with this model: a program that asks many things about one long text in the user's message says where
    the text ends, and the next requests start near there.  `STRATA_COMMON_START=1` finds the place by itself (on by default: 192 GB PCs with one card; `=0` turns it off).
  - `STRATA_DSPARK_KEEP_WINDOW=1`: a short message that goes on from a kept start gives the drafter its earlier states back (off; not measured yet).
  - `STRATA_GU2=1` (or `2`): the first half of each graphics card expert is worked out two rows at a time (after Basalt; on by default, `2`:
    all PCs with one card; `=0` turns it off; docs/DETAILS.md).
  - One request can no longer change engine settings for everyone after it: six `strata_tune` settings that the engine keeps
    need `"live_engine_knobs": true` in the config or `STRATA_LIVE_KNOBS=1` (for tests on a server of your own).
  - With several API keys, the Setup tab gives you your own key instead of the first one, and the request monitor shows
    the text of a request only to the key that sent it.
  - A second kind of key, `"inference_key"`, can only ask the model: no settings, no load or unload, no monitor, no files
    (docs/delta/SETUP.md).  An `api_key` still has full control.
  - Repetition, frequency and presence penalties can be turned on with `"sampling_penalties": true` (off by default: as before
    they are accepted and do nothing, which the server window says once; docs/DETAILS.md).  A repetition penalty of 1.1 made writing 11-15% slower; a presence penalty of 0.5
    and a frequency penalty of 0.3 up to about 8%.
    `STRATA_DSPARK_PEN=1` lets the drafter follow them too, for fewer rejected drafts (off; not measured yet).  `"reasoning_loop_recovery": "recover"` cannot work with
    this model and says it stays off.
  - Off by default: `"reasoning_loop_recovery": "answer"` ends a thinking that repeats one passage word for word and lets the
    model answer, instead of looping on until the thinking budget (32,768 tokens).  Rare with 1214: 1 of 1,176 saved replies.
  - Off by default: `"answer_loop_stop": true` (request or config) ends an answer that writes the same list over and over, or one
    line whose line number in a file counts on, and the reply says so (`strata_answer_loop`; docs/DETAILS.md).  Not tried live yet.
  - A request whose thinking budget does not fit into its `max_tokens` is told: `strata_thinking_budget` with the asked and the
    real budget.  `max_tokens` of at least 4/3 of the budget keeps it whole.
  - MCP, embedding and voice servers have a total time limit too: one that stops reading or answers a byte now and then no longer
    holds a request for ever.
  - A web page, a search or a picture from the internet has a time limit for the whole download (45 s; pictures 180 s) and ends
    when the request is cancelled.  A program that connects and never finishes its request is let go: 30 s for the headers,
    60 s without any data for the rest.  Slow uploads that keep coming at about 4 KB/s or more over their length, and long
    answers, are not cut.
  - A damaged or oddly made file in the `custom` folder is refused in the Setup tab and in Choose Model with the reason;
    before, some of them stopped both.
  - Web fetches and picture addresses: the IPv6 spellings of a private IPv4 address count as private, and the domains a
    request allows or blocks are checked again after every redirect.
- **New, off by default: the model on two drives.** `STRATA_SECOND_DRIVE=<folder>` in `ds41-paths.bat` reads the experts from copies
  of the model files on a second fast drive as well (PCs with less than 192 GB). The same answers. Measured with 64 GB of RAM
  (UD-IQ1_M, two starts each way): first word 8.6 -> 6.4 s after 1,000 new tokens, 12.8 -> 10.4 s after 8,000. A gain in writing speed is not shown.
- **New, off by default: a steering file that shortens the thinking.** `STRATA_FOCUS=<file>` in `ds41-paths.bat` adds a small
  vector to the model's attention output in some layers. It changes the answers and has not been measured in this engine
  yet; no such file comes with it. Files in the format of Xolotl's Focus load; one made for another checkpoint is refused.
  `STRATA_FOCUS2=<file>` subtracts a second one (the state of checking again after the answer is known); a request can set both
  strengths. Also off by default and not measured yet. `"strata_tune": {"focus": x, "focus2": y}` sets them for one request, 0
  to 2; other values are refused with a 400, and without a steering file they do nothing (the log says so once).

**Known issue:** if the engine reports "out of memory" while ComfyUI or another program that uses a graphics card is
running, close that program and press **Try again** on the chat page. If that button is not there, send the message again.

## What's new in 0.95.1

Faster prompts, mostly for 128 GB PCs and ISTA GSQ files; the models and writing speed are unchanged. Full numbers on
the [0.95.1 release page](https://github.com/musicurgy/delta-inference-engine/releases/tag/0.95.1).

- **ISTA GSQ files (IQ1_M experts) read prompts 2.6x faster:** their experts now use a fast prompt kernel (same
  accuracy in our test).
- **1K-8K prompts are read in one sweep instead of two** on PCs with less VRAM headroom: 4K-8K prompts 18-23% faster
  at 128 GB.
- **The expert cache is filled while the engine starts**, so the first reply starts about 1 s sooner
  (`STRATA_SERVE_SEED_EAGER=0` turns it off).
- **The CPU helps with prompt experts from 110 GB of RAM** (was 170 GB): short and mid prompts 18-19% faster at 128 GB.
- **A faster attention-indexer kernel for long prompts:** bit-exact with the old one; 60K-147K prompts 8-23% faster
  (`STRATA_INDEXER_V2=0` turns it off).

## What's new in 0.95, in full
 measured on the 0.95 release build against 0.94 as published, both through their own
`Start DeepSeek.bat`, one after the other on the same PC: RTX 3090, 192 GB of RAM, UD-IQ2_XXS. The per-change 64-128 GB
figures in the bullets come from single A/B tests during the 0.95 work; the speeds by RAM size (the first bullet, and
"Speed by RAM size" in [SPEED.md](SPEED.md)) were measured on the release build.

- **Up to 72% faster on 64 GB PCs.** UD-IQ2_XXS writing whole chats (greedy) on the release build: **36.2 tok/s at 64 GB**
  against 21 for 0.93 (+72%), **41.6 at 96 GB** against 29 (+43%), **43.7 at 128 GB** against 34 (+29%), and about 45 at
  192 GB (44.6).  The baselines are 0.93's own measurements (0.94 was only measured at 192 GB).  The full table is under
  "Speed by RAM size".
  The 128, 96 and 64 GB numbers of 0.95 were too high for real PCs of that size: the test locked more memory for the graphics
  card than such a PC can.  With a real 128 GB PC's limit, 1017 with UD-IQ2_XXS wrote about 37-40 tok/s instead of 43.7.
- **Smaller PCs agree more with DeepSeek.**  Under 110 GB of RAM the first start offers UD-IQ1_M, and the launcher now
  runs the 1-bit files there at route bias 0.10 instead of 0.28.  On a 64 / 96 GB PC UD-IQ1_M agrees with DeepSeek more
  than UD-IQ2_XXS at 0.28 (89.9 / 90.0% vs 87.8 / 89.5% on general text) at the same speed (35.0 / 40.5 vs 35.3 / 40.9
  tok/s at the default sampling); UD-IQ1_S at 0.10 is the faster choice (39.9 / 44.9 tok/s, 88.8 / 89.6%).  From 110 GB
  up UD-IQ2_XXS stays the pick, at 0.28.  The chat page's Setup card shows it as a Fast / Quality / Most exact switch
  (route bias 0.28 / 0.10 / 0) on every PC: Quality is the default for a 1-bit file under 110 GB, Fast elsewhere, and
  each choice shows its measured agreement and speed for that model at this PC's RAM.  `DS41_ROUTE_BIAS` still
  overrides it.
- **Faster writing.** Plain chat at the default sampling (temperature 1, top-p 0.95; six chats with thinking on, two
  seeds): 42.0 tok/s while writing, against 39.5 for 0.94 (+6.3%); counting whole chats 43.4 against 40.7 (+6.7%).
  This test gives each chat a longer instruction than the test behind the 0.94 figure in the history table in [SPEED.md](SPEED.md), so
  compare 0.95 with 0.94 within this line, not across the two.
- **The same test at greedy** (temperature 0, as in the speed tables): **about 45 tok/s - 44.6 measured on the final
  build** counting whole chats, against 40.9 for 0.94 (+9%).
- **Learned draft gate (new, on by default):** a small model on the drafter's own confidence, uncertainty and top-2
  margin decides how many drafted tokens each pass checks, with the accept coins drawn first, so the
  choice of how many to check does not favour any token.  It acts only on sampled replies (temperature above 0, the default): +2.0% on chat,
  +2.3% on agent turns; greedy replies are unchanged.  Four 99-question bake-offs with it
  averaged 56 (55, 53, 56, 61) against 58 without it (56, 60) - inside the run-to-run spread of about 2 points.
  `set STRATA_DSPARK_LGATE=0` turns it off.
- **64-128 GB PCs read prompts faster again:** at 64 GB a long prompt goes through in fewer, wider batches - 32K-40K
  token prompts +12-13% (measured at a real 64 GB) - and on every PC that reads experts from the SSD the Engram rows
  are read ahead in blocks (+1-2.5% on prompts at 96 / 128 GB, the same output).
- **Opt-in fast mode, 47 tok/s:** `set STRATA_EXPERTS_DROP_MISS=5` skips a low-ranked expert when it is not on the
  graphics card. The greedy test above gives 47.4 tok/s counting whole chats (+9% over 0.95's default, +16% over
  0.94). It changes the answers: in two 99-question bake-offs it averaged 54 against 58 for the default, so it trades
  some quality for speed and stays off unless you set it.
- **Agent loops write faster and start sooner.** On a coding agent's short turns (greedy, 28 turns): 49.5 tok/s against
  46.1 (+7.5%), first token after 4.5 s instead of 4.9 s (-8%). On turns that write ~500 tokens: 39.2 against 36.5
  tok/s (+7.5%), first token after 4.6 s instead of 5.4 s (-15%).
- **Much faster on 64-128 GB PCs:** experts read from the SSD are no longer memory-mapped. In our A/Bs writing got
  +29% / +10% / +7% faster and 32K-token prompts +26% / +11% / +17% at 64 / 96 / 128 GB (not re-measured on the final
  build).
- **Long prompts read faster:** wide prompt batches, a faster expert top-k and a prefill read-ahead where experts sit
  on the SSD: a 32K prompt +19% at 192 GB, +23% at 128 GB, +43% at 96 GB (not re-measured on the final build).
- **Edits and revisits resume:** each cached conversation keeps its last 1024 window rows, so an edited last message or
  a new question about the same long document starts in about 3 s instead of re-reading 8-32K tokens.
- **The first answer comes sooner:** the drafter loads while the model starts.
- **Fewer garbled tokens:** a sampled token that turns into an "attention sink" (after which the model writes noise) is
  replaced by the next candidate.
- **Agents and APIs:** 16 conversations kept in RAM (agents with sub-agents resume in under a second), loop guard over
  the last 12 tool calls, Claude Code compacts on a context overflow, thinking a client dropped is put back, DeepSeek's
  own API paths, and fixes for streaming, batch slots, stop tokens and the Windows console.
- **Quality:** 99-question bake-off (maths, knowledge, reasoning, coding), as shipped (learned draft gate on), four runs with different seeds: 55, 53, 56 and 61 out of 99, average 56; without the gate 56 and 60 (average 58), 0.94 58.  Runs with the same settings differ by up to 8 points.
- **Same input, same answer?** At temperature 0 a reply can differ slightly from one run to the next: the draft gate
  sizes each pass from live timings, and a different pass width rounds the sums differently.  The answers are as good,
  just not byte-identical between runs; `set STRATA_DSPARK_GATE=0` restores repeatable greedy
  output at a small speed cost.

All of these are on by default; [docs/DETAILS.md](../DETAILS.md) lists each switch and how to turn it off. Opt-in (off unless you
`set` them before starting):
- `STRATA_EXPERTS_DROP_MISS=5`, an **experimental fast mode**: it skips a low-ranked expert when it is not on the
  graphics card. +6.8% writing in our A/B at 192 GB, but it changes the answers: two 99-question runs averaged 54
  against 58 without it. Use it only if you want speed over answer quality.
- `STRATA_X3B=1`: launches the next layer's work ahead. Not recommended: in our last test a pass still had to be
  rescued by its watchdog, and it was not faster.
- `STRATA_IDLE_PREFETCH=1`: copies experts ahead only while the bus is idle. Not recommended: it was 6-13% slower in
  our tests.

What was new in 0.94 (pictures on by default, documents, voice, pause, chat history, use from your phone, Claude Code's
helper calls, bounded prompt replay, a safer server) and in 0.93 (a model picker and Setup tab, Unsloth's UD-IQ2_XXS as
the default from 128 GB, 64 and 96 GB of RAM supported, the second-GPU helper, release zips built by GitHub), and the
full list for every version, are on the [Releases page](https://github.com/musicurgy/delta-inference-engine/releases).
