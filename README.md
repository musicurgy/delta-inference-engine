# Delta Inference Engine

**DeepSeek-V4.1-Flash on one NVIDIA GPU, natively on Windows.**

Delta runs **DeepSeek-V4.1-Flash-1214** (552 billion parameters; the earlier 1017 too) on one consumer PC: one NVIDIA RTX card plus 64 GB of RAM or more,
natively on Windows (not WSL).  Double-click `Start DeepSeek.bat`: it installs what it needs, recommends the model file
that suits your RAM, and opens a chat page plus OpenAI- and Anthropic-compatible APIs at `http://127.0.0.1:8080`, with
up to 1M tokens of context.  Free, MIT license.

This is a Windows port of [Xolotl](https://github.com/Indras-Mirror/Xolotl), which is built on
[Strata](https://github.com/Niko1221/Strata).  Upstream targets Linux; its README is [README.xolotl.md](README.xolotl.md).

| RAM | Model file it picks | Writing speed |
|---|---|---|
| 192 GB | Unsloth UD-IQ2_XXS | 49.8 tok/s |
| 128 GB | Unsloth UD-IQ2_XXS | 44.3 tok/s |
| 96 GB | Unsloth UD-IQ2_XXS | 36.1 tok/s |
| 64 GB | Unsloth UD-IQ2_XXS | 29.0 tok/s |

DeepSeek-V4.1-Flash-1214 on one RTX 3090, version 1.0, default settings, chats with thinking on.  The 128, 96 and 64 GB
rows were measured on the 192 GB PC with the rest of its RAM held back and the memory limits of a PC of that size.
These speeds use shortcuts that change the answers a little: see [Quality](#quality).  UD-IQ2_XXS is Unsloth's 2-bit file; with
96 or 64 GB the 1-bit UD-IQ1_M is the faster choice ([both compared](docs/delta/MODELS.md#2-bit-or-1-bit-with-96-or-64-gb-of-ram)).  The 3-bit
UD-IQ3_XXS (from 60 GB of RAM) is slower and [the closest to the full model](docs/delta/MODELS.md) of the files we measured.

## Quick start

**Get Delta only from [github.com/musicurgy/delta-inference-engine](https://github.com/musicurgy/delta-inference-engine).**
It is free and never asks for payment, a login or an account; it downloads models only from the Hugging Face
repositories named in its own scripts, and its engine only from this repository's Releases page.

1. Get this folder: **Code > Download ZIP**, or
   `git clone -c core.longpaths=true https://github.com/musicurgy/delta-inference-engine C:\AI\Delta`, somewhere with a
   short path.  You do not need the `build-ds41-*.zip` files on the Releases page: the first start downloads the right
   engine by itself.  Check "What you need" below first.
2. Double-click **`Start DeepSeek.bat`**.  If Windows shows "Windows protected your PC" (the files are not
   code-signed): More info, then Run anyway.  The first time it sets up what is missing, step by step, and asks
   before anything big: Python (it offers to install 3.11), the prebuilt engine for your CPU, a folder for the model
   (it lists your drives and their speed), and the model (233-395 GB from Hugging Face, SHA-256 checked).  You can
   leave the download alone: the PC stays awake and a stalled download restarts by itself.
3. The chat page opens at once and shows the model loading (about a minute on later starts).  Apps use
   `http://127.0.0.1:8080/v1` (OpenAI) or `/v1/messages` (Anthropic) with any API key.

**Updating:** a git clone: `UPDATE.bat` (or `git pull`).  A ZIP copy: unpack the new ZIP over this folder.  With a ZIP,
keep your `ds41-paths.bat` (it holds your model folder): copy it aside before unpacking and back after, or re-enter
your model folder when the first start asks where the model files go.  If you edited
`tools/v41/serve/ds41-windows.json` (`host`, `api_key`, `api_monitor`, ...), the ZIP replaces it: copy it aside too, and
after unpacking enter your own changes in the new file.  Do not copy the old file back over the new one: settings the new
version needs would be lost.  What you set in the chat page's Setup tab stays.
Then `Start DeepSeek.bat` gets a new engine or packages if the version needs them; your model files stay.

**Coming from 0.95 / 0.95.1?**  After the update `Start DeepSeek.bat` says the engine is older and downloads the new
one (~0.7 GB, answer **Y**).  Your 1017 model keeps working, with its 0.95 settings, and no model files are downloaded
unless you pick a 1214 file: `Choose Model.bat` (or the chat page's Setup tab) lists the 1214 files next to 1017's.
The 1214 model files are separate downloads (233-301 GB for the recommended ones); keep the 1017 files until 1214 runs
([freeing their space afterwards](docs/delta/MODELS.md#after-switching-to-1214)).

**Something wrong?** Double-click `Start DeepSeek (debug).bat`: it checks the PC and the install, and packs a log zip
(no prompts or answers, your user name replaced) to attach to an issue.

More: [installing, updating and setting up by hand](docs/delta/SETUP.md).

## What you need

- Windows 10 or 11, 64-bit.
- An NVIDIA RTX card with 12 GB of VRAM or more (RTX 20 or newer), driver 580 or newer.  The program contains kernels for RTX 20,
  30, 40 and 50 cards; unless said otherwise all speeds here are from an RTX 3090 (24 GB), and no newer card has been measured.  A 32 GB card gets
  the settings of a 24 GB one and keeps more of the model on the card; how much faster that is has not been measured.  With less
  than 24 GB it is slower.  A real 12 GB RTX 3060 in a PCIe x4 slot, with the settings of a PC with 128 GB of RAM, wrote 13.8 tok/s
  and read 8,000 tokens in 33 s; with those of a 64 GB PC about 12 tok/s and 39 s.  In an x16 slot it should read long prompts
  clearly faster and write only a little faster (calculated, not measured).  An RTX 3090 limited to what fits on a 16 GB card
  wrote 29 tok/s and read 8,000 tokens in 10 s (settings of a 128 GB PC), or about 24 tok/s and 16 s (64 GB PC); no real 16 GB card was tested.
  Under 12 GB is untested, and it will probably not start.  GTX 10 and older cannot run it.
- **64 GB of RAM or more, 128 GB or more recommended.**  Below 56 GB it will probably not start.
- **A fast NVMe SSD with room to spare** - the model is read from it while it runs.  About 325 GB free for UD-IQ2_XXS, the
  recommended file, about 275 GB for UD-IQ1_M, the faster one for 96 and 64 GB of RAM, about 420 GB for the 3-bit UD-IQ3_XXS.  Not a SATA SSD, hard disk or USB drive.
- An x86-64 CPU (AVX2 is the fast path; older CPUs get an engine built for them).
- Python 3.10 to 3.14 - `Start DeepSeek.bat` offers to install it.

Smaller cards, older CPUs and why the SSD matters: [docs/delta/SPEED.md](docs/delta/SPEED.md).

## What's new in 1.0

- **DeepSeek-V4.1-Flash-1214 is the new default** (DeepSeek's checkpoint of 14 December 2026), with its own drafter,
  expert ranking and picture file.  1017 keeps working, with its 0.95 settings; the launcher follows the model file you
  run.
- **Faster writing with 1214 on 64, 96 and 128 GB PCs with a 24 GB card:** the RAM locked for the graphics card now follows
  the experts a conversation uses.  1017 gains from it at 128 GB.
- **Faster writing on Windows with the same text as before**, from less work on the processor between two steps of the card.
- **Faster prompts:** the time to the first word is in the table under [Speed](#speed).
- **New agent sessions start faster:** a new session or sub-agent with the same instructions and tools as an earlier one
  starts near the end of them instead of reading them again.  With about 15K tokens of instructions the first token came
  after 3.8 s instead of 14.3 (192 GB PC, 130 GiB of experts in RAM).  The block must be the same up to near its end: a
  date or folder that changes early in it means a full read.  Not for requests with pictures; up to 4 blocks are kept.
- **JSON replies follow their schema while they are written**, when the app asks for a JSON format or marks a tool as
  `strict`.
- **Several users or agents take turns:** a long answer pauses while others wait and then goes on.
- **Fixed garbled short replies** of 1214 with thinking off ("hi" often got a reply with stray words in it).
- **Fixed a crash:** stopping a long prompt while it was being read could end the engine on the next message.
- **Going back in a chat:** the chat page has a **Regenerate** button, and regenerating one of the last few prompts no
  longer reads that prompt again.
- **Tool calls** the model did not write quite right are recovered in more cases.
- **Web search** can be set up in the Setup tab: Keenable (no key), Brave, Tavily or your own SearXNG.  Off by default.
  Claude Code and Codex use it, and the globe beside the message box turns it on for one chat on the chat page and
  names the service your searches go to.
- **Two more APIs:** text completion with `suffix` (`/v1/completions`, made for code completion in editors) and Ollama's
  API, made for apps that only know Ollama.  Neither has been tried with a real app yet.
- **Low RAM mode** (`DS41_LOW_RAM=1`): on a 192 GB PC it leaves about 35 GB more for other programs; writing is about 10%
  slower (measured with 1017).
- **Safer starts and updates:** a first start that cannot go on says why.  The old engine stays until the new one is
  downloaded, checked and in place.  An engine that stops three times in a row without finishing a request is not started
  again by itself; the chat page says why and has a **Try again** button.
- **Two fast SSDs (off by default):** with 64 to 128 GB of RAM the model can be read from copies on both.  With 64 GB the first
  word came sooner: 6.4 instead of 8.6 s after 1,000 new tokens, 10.4 instead of 12.8 s after 8,000.  Setup: `STRATA_SECOND_DRIVE`
  in [docs/DETAILS.md](docs/DETAILS.md).
- **R** in `Choose Model.bat` removes the files of the model you no longer use.

**Known issue:** if the engine reports "out of memory" while ComfyUI or another program that uses a graphics card is
running, close that program and press **Try again** on the chat page.

**Not tested:** putting the PC to sleep while the model is loaded.

Every change, with its numbers and switches: [docs/delta/CHANGES.md](docs/delta/CHANGES.md).  Earlier versions: the
[Releases page](https://github.com/musicurgy/delta-inference-engine/releases).

## Speed

**Writing**, six chats of up to 1,500 tokens with thinking on, default sampling (temperature 1, top-p 0.95), RTX 3090:

| RAM | Model file | 1214 | 1017 |
|---|---|---|---|
| 192 GB | UD-IQ2_XXS | 49.8 tok/s | about 43 |
| 128 GB | UD-IQ2_XXS | 44.3 tok/s | about 42 |
| 96 GB | UD-IQ2_XXS | 36.1 tok/s | - |
| 64 GB | UD-IQ2_XXS | 29.0 tok/s | - |

The 1017 writing speeds are from earlier builds (192 GB: 0.95).

**Time to the first word** on the 192 GB PC, with text the PC had never seen:

| New text of about | 0.95.1 with 1017 | 1.0 with 1214 | 1.0 with 1017 |
|---|---|---|---|
| 1,000 tokens | 5.0 s | 3.0 s | 3.0 s |
| 4,000 tokens | 7.6 s | 5.3 s | 5.3 s |
| 12,000 tokens | 18.6 s | 10.1 s | 9.8 s |
| 19,000 tokens | 21.6 s | 14.8 s | 15.0 s |
| 30,000 tokens | 27.2 s | 21.2 s | 19.8 s |
| 55,000 tokens | 46.4 s | 35.3 s | 35.8 s |

A follow-up in the same chat only reads what is new.

A second NVIDIA card can hold extra experts for a few percent more (the Setup tab's Multi-GPU switch).  The switch also turns
off the other speed-ups of 1.0, which were measured with one card only; which of the two is faster has not been measured.

The 0.95 numbers with 1017, smaller cards, a second GPU: [docs/delta/SPEED.md](docs/delta/SPEED.md).

## Quality

We ask every version the same 99 questions (maths, knowledge, reasoning, coding):

| | Score of 99 |
|---|---|
| 1214, UD-IQ2_XXS, as shipped | 59 (one run) |
| 1214, UD-IQ1_M with a 96 GB PC's settings | 55 (one run) |
| 1214, the full model on DeepSeek's API | 63 (one run) |
| 1017, UD-IQ2_XXS, as shipped in 0.95 | 55, 53, 56 and 61 (average 56) |
| 1017, the full model hosted by Parasail | 55 (one run) |

Two runs with the same settings have differed by up to 8 points, so this small test does not show that one of the two
models is better.  It catches big mistakes in the engine, not small ones.

The other test: how often does the top choice match the full model's own words?  On general text and with exact routing
Unsloth's 1214 files match 1214 as well as the 1017 files match 1017 (UD-IQ2_XXS 93.4%, UD-IQ1_M 91.1%).  The table
below is **1017** against DeepSeek's own API (this is agreement, not task accuracy).  Two hosts of the full model agree
with each other on 98.3% and 98.9%.

| Model | RAM | As shipped | Exact routing |
|---|---|---|---|
| UD-IQ2_XXS (bias 0.28) | 192 / 128 GB | 91.1% / 90.5% | 93.1% |
| UD-IQ2_XXS (bias 0.28) | 96 / 64 GB | 89.5% / 87.8% | 93.1% |
| UD-IQ1_M (bias 0.10) | 96 / 64 GB | 90.0% / 89.9% | 91.2% |

**The default is not exact.**  For speed the engine leans towards experts that are already loaded (the route bias), and with
1214 it also skips light experts that are not on the card: 2-3% of the expert calls in our runs, each with under a tenth of its
token's weight.  Both cost some agreement with the full model.  The bias is 0.10 for 1214, in one setting (Standard).
Its 3-bit file UD-IQ3_XXS, which has accuracy to spare, differs: the bias is 0.15 with 192 and 64 GB of RAM, 0.20 with 128 and 96 GB of RAM; nothing is skipped with 96 and 64 GB of RAM.  With
1017 the chat page's Setup tab lets you pick **Fast** (0.28) or **Quality** (0.10).  **Most exact** turns both shortcuts off,
at a lower speed.  If you chose Quality earlier, 1214 skips nothing either, and the tab says so.  With UD-IQ2_XXS or
a 1-bit file under 110 GB of RAM nothing is skipped; with 64 GB the bias of UD-IQ2_XXS is 0.15 (0.10 on a card under 20 GB).  The tab shows the measured speed for your PC, and for 1017 the agreement.
`DS41_ROUTE_BIAS` in `ds41-paths.bat` overrides the switch: do not set it to 0.28 for 1214, and remove that line if you
still have it from 0.95.

Code, maths and agentic scores, every model file and how to pick one: [docs/delta/MODELS.md](docs/delta/MODELS.md).

## Apps, agents and the chat page

The server is at `http://127.0.0.1:8080`; any API key works unless you set one, and it answers under any model name.
Give apps the real context size (1,000,000), or they may compact early.  The chat page's **Setup > Connect your tools**
shows the exact settings for each app, with Copy and Test buttons.

- **Claude Code**, in the Command Prompt you start it from:
  ```bat
  set ANTHROPIC_BASE_URL=http://127.0.0.1:8080
  set ANTHROPIC_AUTH_TOKEN=local
  set ANTHROPIC_MODEL=deepseek-v4.1-flash-1214
  set CLAUDE_CODE_MAX_CONTEXT_TOKENS=1000000
  claude
  ```
- **OpenCode, Codex CLI, Cline, Aider, Continue, Open WebUI** and other OpenAI-compatible apps: base URL
  `http://127.0.0.1:8080/v1`, model `deepseek-v4.1-flash-1214` (any name works).
- **Apps that only offer Ollama:** `http://127.0.0.1:8080` as the Ollama address, without `/v1` (new in 1.0, not tried
  with a real app yet).
- Tool calls, JSON output, pictures (OpenAI `image_url`, Anthropic `image`), documents (PDF, Word, Excel, PowerPoint)
  and optional voice (`/v1/audio/...`) work through the APIs.
- **Several users or agents at once** take turns: the engine writes one answer at a time, and a long answer pauses while
  others wait ([how, and the settings](docs/DETAILS.md#several-users-at-once)).

**In the chat page:** pictures (paste, drop, screenshot, camera), documents, optional voice (`Enable Voice.bat`:
dictation, read-aloud, hands-free talk), Quick / Think / Code / Write modes, chat history (off by default), **Pause**
to free the GPU for a game (and an optional auto-pause), and use from your phone with a QR code.

Configs for each app, the conversation cache, pictures, documents and voice in detail: [docs/delta/APPS.md](docs/delta/APPS.md).

## Privacy

- The server listens on this PC only (`127.0.0.1:8080`).  The Setup tab's "Use from your phone" switch opens it to
  your network with an API key; without a key the server refuses to listen beyond this PC.
- Nothing from your prompts or answers is written to disk unless you turn it on (chat history is kept in your
  browser, never on the server).  Downloads send no telemetry.
- More (opening it to your network by hand, the opt-in logs): [privacy in detail](docs/delta/SETUP.md#privacy-in-detail).

## Windows settings for speed

Optional.  `Start DeepSeek.bat` checks these at every start and names any that is off; they need
administrator rights, the BIOS or a restart, so it does not change them itself.

1. **Power plan: High performance.** Win+R, `powercfg.cpl`, select High performance (under "Show additional plans" if
   it is hidden).  It stops CPU core parking and the PCIe link's power saving.
2. **Hardware-accelerated GPU scheduling: on.** Settings > System > Display > Graphics settings, turn it on, restart.
3. **"Lock pages in memory" for your account**: 2 MB pages for the ~140 GB of experts in RAM.  Win+R, `secpol.msc`,
   Local Policies > User Rights Assignment > "Lock pages in memory" > Add User or Group, type your user name, Check
   Names, OK; then sign out and in again.  (Windows Home has no `secpol.msc`; the engine then uses normal pages.)
4. **The RAM at its rated speed.** Boards often run four large sticks below their rating: set XMP / EXPO, or the speed
   by hand, in the BIOS (here four 48 GB DDR5 sticks went from 4000 to 5600 MT/s).  Check stability afterwards.
5. Optional: NVIDIA Control Panel > Manage 3D settings > Power management mode > Prefer maximum performance.
6. **A Microsoft Defender exclusion for the model folder and the engine.**  Windows Security > Virus & threat protection >
   Manage settings > Exclusions: add the `models\` folder (or wherever the model files are) and `ds41_generate.exe`.  Every
   read of an expert from the SSD otherwise passes through the scanner.  Measured here: reading expert-sized pieces from the
   model drive went from 5.35 to 6.43 GB/s (+20%).  That is reading from the drive, not writing speed.

While it writes, a busy browser or game on the same PC can slow the CPU side down a lot; the engine already runs above
normal priority.

## Settings

`Start DeepSeek.bat` sets everything, with a short note on each line; paths live in `ds41-paths.bat`, the model in
`model-choice.txt` (`Choose Model.bat` changes it), the route bias in the chat page's Setup tab.  The memory for
experts is sized from your installed RAM at every start.  More: [settings in detail](docs/delta/SETUP.md#settings)
(RAM, port, the first minutes after a reboot) and [every switch](docs/DETAILS.md).

## Setup by hand

What `Start DeepSeek.bat` does for you, step by step: [docs/delta/SETUP.md](docs/delta/SETUP.md#setup-by-hand).  In short:

1. **Python environment**, in this folder: `py -3.11 -m venv .venv`, then
   `.venv\Scripts\pip install -r requirements.txt tokenizers==0.23.3 "huggingface_hub[cli]==2.2.0"`.
2. **Build** with `build-ds41.bat` (10-25 minutes; Visual Studio Build Tools, the CUDA Toolkit 13.0 and Git), or use
   the prebuilt engine from the Releases page.
3. **Model files:** `setup-ds41-models.bat` (the tokenizer, the drafter and the picture file), then `Choose Model.bat`
   for the model itself.

Also there: [checking a release zip](docs/delta/SETUP.md#prebuilt-engine-built-by-ci) and
[uninstalling](docs/delta/SETUP.md#uninstall).

## Credits

- [Xolotl](https://github.com/Indras-Mirror/Xolotl) and [Strata](https://github.com/Niko1221/Strata) and their
  contributors: the engine.
- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp): the tensor library.
- DeepSeek: the model, and the MTP heads the drafter is built from.
- Unsloth ([1214](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF), [1017](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)): the UD quants; nazeshinjite: the ds4 Q2
  GGUF; ISTA-DASLab: the GSQ-RCO quants.
- [Project Maya](https://github.com/mw00/project-maya) and [antirez/ds4](https://github.com/antirez/ds4): ported fixes
  and test cases, and the start of the EXL3 kernels; Basalt (jesdga95/basalt): the ideas behind several decode switches.
- Concept Country (weight-space programming, [Apache 2.0](https://github.com/conceptcountry/weight-space-programming)): the
  method behind the optional steering file (`STRATA_FOCUS`); [Xolotl](https://github.com/Indras-Mirror/Xolotl)'s Focus: its file format.
- Voice and documents: see [docs/delta/APPS.md](docs/delta/APPS.md#credits).

MIT license: [LICENSE](LICENSE).
