@echo off
rem no usage reports to Hugging Face (downloads only)
set HF_HUB_DISABLE_TELEMETRY=1
rem Download and prepare the model files into DS41_MODELS (ds41-paths.bat).  "Start DeepSeek.bat" runs this for you when
rem files are missing.  The downloads run through tools\v41\serve\hf_get.py: the PC stays awake, a stalled download is
rem started again, a failed one is tried again after a pause, and one line shows the progress.  Safe to re-run:
rem finished steps are skipped, the Hugging Face downloads resume, and every large file is checked against the SHA-256
rem its repository publishes before it is used.  Downloads ~375 GB; needs ~385 GB free while it runs and ~371 GB when
rem done.  Needs .venv (README.md, Setup step 1) and the build (step 2).
rem   (nothing)                    says what is missing, asks, and sets it up
rem   all                          the same without asking (Start DeepSeek.bat has asked)
rem   tokenizer                    DeepSeek's small files only
rem   pictures [on|cpu|gpu:N|main] pictures only          voice [cpu|gpu]   voice only       (both ask)
rem   drafter-imx                  everything, with 0.94's drafter made again
setlocal
cd /d "%~dp0"
rem (called by its place from here, not by its full path: "call" reads a line twice, and a % or ^ in the folder's name is lost)
call .\ds41-paths.bat
set "M=%DS41_MODELS:/=\%"
rem (one form for the folder: a "\" at its end would swallow the closing quote in the Python calls below)
for %%I in ("%M%\.") do set "M=%%~fI"
if "%M:~-1%"=="\" set "M=%M%."
set "HF=%~dp0.venv\Scripts\hf.exe"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%HF%" (
  echo No .venv\Scripts\hf.exe - set up the Python environment first ^(README.md, Setup step 1^).
  if "%~1"=="" pause
  exit /b 1
)
if not exist "%M%" mkdir "%M%"
if not exist "%M%" (
  echo The model folder "%M%" cannot be made ^(above^).  If its drive is not connected, connect it and start again; to use
  echo another folder, change DS41_MODELS in ds41-paths.bat.
  if "%~1"=="" pause
  exit /b 1
)
echo Model folder: "%M%"
rem "setup-ds41-models.bat pictures [on|cpu|gpu:N|main]": only step 5 - never the drafter or a model.  Without a choice the
rem one already made stays (off becomes on); it is saved once the downloads are agreed to
set "PICTURES="
if /i "%~1"=="pictures" set "PICTURES=1"
if defined PICTURES if defined DS41_VISION (
  echo DS41_VISION is set in Windows' environment: it decides where pictures are read, not this script.
)
set "VNEW="
if defined PICTURES if not defined DS41_VISION (
  for /f "usebackq delims=" %%c in (`""%%PY%%" tools\v41\serve\ds41_local.py --vision-keep %~2"`) do set "VNEW=%%c"
  if not defined VNEW exit /b 1
)
if defined VNEW set "DS41_VISION=%VNEW%"
rem "setup-ds41-models.bat drafter-imx": an install that has 0.93's drafter downloads the drafter's shards again (7.9 GB)
rem to make 0.94's slightly better one (step 4); without it that is done only when the full-size drafter is still here
if /i "%~1"=="drafter-imx" set "DS41_DRAFTER_IMX=1"
rem "setup-ds41-models.bat voice [cpu|gpu]": only step 6, dictation and read-aloud, by the same rules as pictures
set "VOICE="
if /i "%~1"=="voice" set "VOICE=1"
if defined VOICE if defined DS41_VOICE (
  echo DS41_VOICE is set in Windows' environment: it decides where voice runs, not this script.
)
set "VOCNEW="
if defined VOICE if not defined DS41_VOICE (
  for /f "usebackq delims=" %%c in (`""%%PY%%" tools\v41\serve\ds41_local.py --voice-keep %~2"`) do set "VOCNEW=%%c"
  if not defined VOCNEW exit /b 1
)
if defined VOCNEW set "DS41_VOICE=%VOCNEW%"
rem the drafter: not used under 12 GB of VRAM (Start DeepSeek.bat runs without it there), so not set up there either
rem (step 4) nor counted by the space check.  first-start.bat sets DS41_NO_DRAFTER the same way; Enable Voice.bat,
rem Enable Pictures.bat and a run by hand come here without it.  A DS41_NO_DRAFTER=1 already set is kept.
set "VRAM_MIB="
for /f "tokens=1" %%m in ('nvidia-smi --query-gpu^=memory.total --format^=csv^,noheader^,nounits -i %DS41_GPU% 2^>nul') do if not defined VRAM_MIB set "VRAM_MIB=%%m"
rem numeric copies that always exist (an empty %X% in an if-comparison aborts the script); a VRAM answer that is not
rem a number ("[N/A]", "No devices were found") counts as unknown, not as 0 MiB
echo %VRAM_MIB%| findstr /r "^[0-9][0-9]*$" >nul || set "VRAM_MIB="
set /a VRAMN=VRAM_MIB+0 2>nul
if defined VRAM_MIB if %VRAMN% LSS 11800 set "DS41_NO_DRAFTER=1"
rem stop before a download fills the drive (the downloader only warns): what is still to do vs the free space
rem ("setup-ds41-models.bat tokenizer": only steps 2 and 3, a few MB - not counted)
if defined PICTURES "%PY%" tools\v41\setup_space.py --pictures "%M%" || exit /b 1
if defined VOICE "%PY%" tools\v41\setup_space.py --voice "%M%" || exit /b 1
if "%~1"=="" goto ask
if not defined PICTURES if not defined VOICE if /i not "%~1"=="tokenizer" "%PY%" tools\v41\setup_space.py "%M%" || exit /b 1
goto agreed
rem started by hand, a double-click for example: what is missing and its size, a question, and the window stays
:ask
"%PY%" tools\v41\setup_space.py "%M%"
if errorlevel 1 (
  pause
  exit /b 1
)
echo This sets up everything that is still missing: the tokenizer (a few MB) and what is listed above with its size;
echo PyTorch for pictures, if it is missing, is 124 MB more (2.0 GB when they are read on a card).
choice /c YN /m "Download and prepare it now"
set "RC=%errorlevel%"
if not "%RC%"=="1" (
  echo Nothing was downloaded.
  pause
  exit /b 1
)
call .\setup-ds41-models.bat all
set "RC=%errorlevel%"
if not "%RC%"=="0" echo The setup stopped (the reason is above).  Run this again to go on from there.
pause
exit /b %RC%
:agreed
rem the checkpoint's repositories and file names: data\ds41\checkpoints.json, its "default" row unless DS41_CHECKPOINT
rem names another (tools\v41\ckpt.py bat).  The defaults below are 1017's, kept if the table cannot be read.  An empty
rem value: the checkpoint has no such file (yet).
set "CK_ID=1214"
set "CK_LABEL=DeepSeek V4.1 Flash 1214"
set "CK_DS=deepseek-ai/DeepSeek-V4.1-Flash-1214"
set "CK_SMALL_DIR=deepseek-1214"
set "CK_MTP_HINT=model-00044-of-00048.safetensors model-00045-of-00048.safetensors model-00046-of-00048.safetensors"
set "CK_Q2="
set "CK_Q2_REPO="
set "CK_DRAFT_SRC=V41-1214-MTP.gguf"
set "CK_DRAFT_UNI=V41-1214-MTP-iq2xxs.gguf"
set "CK_DRAFT_IMX=V41-1214-MTP-iq2xxs-imx.gguf"
set "CK_VISION=DeepSeek-V4.1-Flash-1214-Vision.gguf"
set "CK_VISION_REPO=nazeshinjite/DeepSeek-V4.1-Flash-1214-ds4-GGUF"
set "CK_VISION_REV=6b1a570acfdd71991806c86901cfa8cc8b516bf6"
set "CK_TOKENIZER=tokenizer"
set "CK_IMATRIX="
rem (%%PY%% in the for lines: the inner cmd puts the path in - a ")" in the folder's name, "...-main (1)", would end the
rem "in ( ... )" here and stop the script)
for /f "usebackq tokens=1,* delims==" %%a in (`""%%PY%%" tools\v41\ckpt.py bat"`) do set "%%a=%%b"
rem a DS41_CHECKPOINT the table does not have: stop here, never fall back to 1017's files
if defined DS41_CHECKPOINT if /i not "%DS41_CHECKPOINT%"=="%CK_ID%" echo DS41_CHECKPOINT=%DS41_CHECKPOINT% is not a row of data\ds41\checkpoints.json - nothing was done.
if defined DS41_CHECKPOINT if /i not "%DS41_CHECKPOINT%"=="%CK_ID%" exit /b 1
set "DS=%CK_DS%"
set "Q2=%CK_Q2%"
if defined PICTURES goto main
if defined VOICE goto voice

rem 1. Is the main model needed?  It is downloaded LAST (step 7), so a problem in the small steps shows before hours of
rem    download.  An install from before 2026-10-27 has ds4-q2-slim.gguf + DeepSeek's Engram shards in engram\ instead
rem    of the GGUF: it keeps working as it is.  A model Choose Model.bat picked and that is there (an Unsloth GGUF
rem    carries its own Engram) stands for the default.
set "SKIPMAIN="
rem a checkpoint without a ds4 Q2 GGUF: nothing to download here - a model is picked with Choose Model.bat
if not defined Q2 set "SKIPMAIN=1"
if exist "%M%\ds4-q2-slim.gguf" if exist "%M%\engram\model-00048-of-00048.safetensors" set "SKIPMAIN=1"
set "PICK="
if exist "%~dp0model-choice.txt" set /p PICK=<"%~dp0model-choice.txt"
rem (Python looks: the file is UTF-8, and a split model needs all its files, not only the first)
if defined PICK if not defined SKIPMAIN "%PY%" tools\v41\setup_space.py --picked "%M%" >nul 2>&1 && set "SKIPMAIN=1"
rem (said only when no model is picked: Enable Pictures.bat and the first start come here with one)
if not defined Q2 "%PY%" tools\v41\setup_space.py --picked "%M%" >nul 2>&1 || if not defined Q2 echo %CK_LABEL% has no ds4 Q2 GGUF: pick its model with Choose Model.bat.
rem a download the 0.9 setup left in download\ (it slimmed it there) is moved into place, not fetched again
if not defined SKIPMAIN if not exist "%M%\%Q2%" if exist "%M%\download\%Q2%" (
  move /y "%M%\download\%Q2%" "%M%\%Q2%" >nul || exit /b 1
  if exist "%M%\download\%Q2%.ok" move /y "%M%\download\%Q2%.ok" "%M%\%Q2%.ok" >nul
)
if exist "%M%\%Q2%.ok" set "SKIPMAIN=1"
rem 2. DeepSeek's small files: the tokenizer, the config and the shard index (the drafter step reads them too)
set "D=%M%\%CK_SMALL_DIR%"
rem (an install from before 2026-10-27 has 1017's small files in engram\)
if /i "%CK_SMALL_DIR%"=="deepseek" if exist "%M%\engram\tokenizer.json" set "D=%M%\engram"
set "GET="
for %%f in (model.safetensors.index.json config.json tokenizer.json tokenizer_config.json) do if not exist "%D%\%%f" set "GET=1"
if defined GET (
  "%PY%" tools\v41\serve\hf_get.py %DS% model.safetensors.index.json config.json tokenizer.json tokenizer_config.json --local-dir "%D%" || exit /b 1
)

rem 3. The tokenizer tables the server reads
if not exist "%M%\%CK_TOKENIZER%\vocab.json" (
  "%PY%" tools\v41\serve\export_tokenizer.py "%D%" "%M%\%CK_TOKENIZER%" || exit /b 1
  "%PY%" tools\v41\ckpt.py stamp "%M%\%CK_TOKENIZER%" --role tokenizer --id %CK_ID% --from %DS% >nul
)
if /i "%~1"=="tokenizer" exit /b 0

rem 4. The DSpark drafter (speculative decoding: the biggest single speed-up; the main model checks every drafted token,
rem    so the output is the main model's own).  DeepSeek's MTP heads come from three small official shards (7.9 GB,
rem    checked), are repacked into a sidecar GGUF, and its experts shrunk to IQ2_XXS (4.2 GB, ~5 min), which leaves more
rem    VRAM for the main model.  The three shards are deleted afterwards.  Skipped where it is not used (under 12 GB of
rem    VRAM DS41_NO_DRAFTER is set above).
rem    0.94: the experts are shrunk with the drafter's own importance matrix (drafter-imatrix.bin, beside the engine's
rem    v41_sidecar_requant.exe, or tools\v41\serve\ in a source checkout) into a NEW file, V41-1017-MTP-iq2xxs-imx.gguf
rem    (+0.6% drafts accepted, +1.2% on prose thinking, same size).  An install from 0.93 has only the old uniform file,
rem    V41-1017-MTP-iq2xxs.gguf, and usually no full-size drafter (0.93 deleted it after its requant): it keeps the old
rem    one - 7.9 GB of download is a poor trade for ~0.3% speed - unless the full-size drafter is still here (then the new
rem    one is made from it, no download) or "setup-ds41-models.bat drafter-imx" / DS41_DRAFTER_IMX=1 asks for it.  The
rem    launcher uses whichever is there, the new one first.
if defined DS41_NO_DRAFTER goto main
if not defined CK_DRAFT_IMX goto main
if exist "%M%\%CK_DRAFT_IMX%" goto drafter_done
rem the engine build this CPU runs (cpu_level.py: this PC's own build, else the portable or an older-CPU one)
set "REQ="
for /f "usebackq delims=" %%b in (`""%%PY%%" tools\v41\serve\cpu_level.py --pick-build"`) do set "REQ=%%b\v41_sidecar_requant.exe"
if not defined REQ set "REQ=build-ds41\v41_sidecar_requant.exe"
rem the checkpoint's own importance matrix (its row's derived.drafter_imatrix; 1017: drafter-imatrix.bin), beside the
rem engine build or at its place in a source checkout.  A checkpoint without one (CK_IMATRIX empty: a new checkpoint
rem until its own is made) gets the uniform requant - never another checkpoint's matrix (ckpt.py imatrix-ok: its stamp
rem or name)
set "IMX="
if defined CK_IMATRIX for %%i in ("%CK_IMATRIX%") do for %%r in ("%REQ%") do if exist "%%~dpr%%~nxi" set "IMX=%%~dpr%%~nxi"
if defined CK_IMATRIX if not defined IMX if exist "%CK_IMATRIX%" set "IMX=%CK_IMATRIX%"
if defined IMX "%PY%" tools\v41\ckpt.py imatrix-ok "%IMX%" --id %CK_ID% || set "IMX="
rem an engine build from before 0.94 does not know --imatrix (it answers "unknown arg"; a 0.94 one prints its usage):
rem keep the uniform drafter then, instead of downloading the shards again on every run
if defined IMX if exist "%REQ%" "%REQ%" --imatrix probe 2>&1 | findstr /c:"unknown arg" >nul && set "IMX="
rem no importance matrix (an engine from before 0.94, no source copy) and the uniform drafter is there: keep it as it is
if not defined IMX if exist "%M%\%CK_DRAFT_UNI%" goto main
if exist "%M%\%CK_DRAFT_SRC%" goto requant
rem 0.93's drafter is there, the full-size one is not: no download unless asked (drafter-imx / DS41_DRAFTER_IMX=1)
if exist "%M%\%CK_DRAFT_UNI%" if not "%DS41_DRAFTER_IMX%"=="1" echo Drafter: 0.93's.  A slightly better one is optional: setup-ds41-models.bat drafter-imx ^(downloads 7.9 GB once^).
if exist "%M%\%CK_DRAFT_UNI%" if not "%DS41_DRAFTER_IMX%"=="1" goto main
if exist "%M%\%CK_DRAFT_UNI%" echo Making the 0.94 drafter: the drafter's 7.9 GB of official shards are downloaded again ^(the old drafter keeps working until it is done^).
rem the shards that hold the MTP blocks, from the checkpoint's shard index (step 2 fetched it) - not a fixed list;
rem the table's hint (1017: 44-46) only if the index cannot be read
set "MTP=%CK_MTP_HINT%"
for /f "usebackq delims=" %%s in (`""%%PY%%" tools\v41\ckpt.py mtp-shards "%%D%%\model.safetensors.index.json""`) do set "MTP=%%s"
"%PY%" tools\v41\serve\hf_get.py %DS% %MTP% --local-dir "%D%" || exit /b 1
"%PY%" tools\v41\hf_verify.py --repo %DS% --dir "%D%" %MTP% || exit /b 1
set "V41_SRC=%D%"
set "V41_SRC_NAME=%CK_LABEL%"
set "V41_SRC_URL=https://huggingface.co/%DS%"
"%PY%" tools\v41\v41_sidecar.py --out "%M%\%CK_DRAFT_SRC%.part" --no-vision || exit /b 1
move /y "%M%\%CK_DRAFT_SRC%.part" "%M%\%CK_DRAFT_SRC%" >nul || exit /b 1
for %%s in (%MTP%) do del /q "%D%\%%s" "%D%\%%s.ok" 2>nul

:requant
if not exist "%REQ%" (
  echo No v41_sidecar_requant.exe - build first ^(build-ds41.bat^), then run this again.
  exit /b 1
)
echo Shrinking the drafter's experts to IQ2_XXS: ~5 minutes on a fast CPU, ~20 on a 4-core one.  It prints little
echo until each block of experts is done - it is not stuck.
if not defined IMX goto requant_uniform
"%REQ%" --in "%M%\%CK_DRAFT_SRC%" --out "%M%\%CK_DRAFT_IMX%.part" --type IQ2_XXS --imatrix "%IMX%" && goto requant_imx_ok
rem an engine build from before 0.94 does not know --imatrix (the matrix came with a source checkout): the uniform drafter
echo This engine build cannot use the drafter's importance matrix - making the uniform drafter instead.
del /q "%M%\%CK_DRAFT_IMX%.part" 2>nul
if exist "%M%\%CK_DRAFT_UNI%" goto requant_cleanup
:requant_uniform
"%REQ%" --in "%M%\%CK_DRAFT_SRC%" --out "%M%\%CK_DRAFT_UNI%.part" --type IQ2_XXS --uniform-imatrix || exit /b 1
move /y "%M%\%CK_DRAFT_UNI%.part" "%M%\%CK_DRAFT_UNI%" >nul || exit /b 1
rem the checkpoint the drafter was made from, beside it (ds41_local.py compares it with the model's)
"%PY%" tools\v41\ckpt.py stamp "%M%\%CK_DRAFT_UNI%" --role drafter --id %CK_ID% --from %DS% >nul
goto requant_cleanup
:requant_imx_ok
move /y "%M%\%CK_DRAFT_IMX%.part" "%M%\%CK_DRAFT_IMX%" >nul || exit /b 1
"%PY%" tools\v41\ckpt.py stamp "%M%\%CK_DRAFT_IMX%" --role drafter --id %CK_ID% --from %DS% >nul
:requant_cleanup
rem the full-size drafter (7.9 GB) is only the requant's input
del /q "%M%\%CK_DRAFT_SRC%" "%M%\%CK_DRAFT_SRC%.ckpt.json" 2>nul

:drafter_done
rem the 0.93 drafter is not deleted here: it is the user's file.  Say once that it can go.
if exist "%M%\%CK_DRAFT_IMX%" if exist "%M%\%CK_DRAFT_UNI%" echo The older drafter %CK_DRAFT_UNI% ^(4.2 GB^) in the model folder is no longer used: you can delete it.

:main
rem 5. Pictures (on unless vision-choice.txt or DS41_VISION says off; "setup-ds41-models.bat pictures ..." sets it):
rem    DeepSeek's vision tower as one GGUF from the default model's repository (0.97 GB, checked: DeepSeek's BF16
rem    weights) and PyTorch in .venv to run it: the CPU build (124 MB) when pictures are read on the CPU, the CUDA build
rem    (a 2.0 GB download, ~2.9 GB in .venv) only when they are read on a card - the second card with multi-GPU on, or
rem    gpu:N / main (ds41_local.py --vision-setup says which: "<plan> <the PyTorch there is>").
rem    DeepSeek's image code (vision.py, image_processor.py) ships in tools\v41\vision\deepseek.
set "VPLAN=cpu"
set "VTORCH=none"
for /f "usebackq tokens=1,2" %%a in (`""%%PY%%" tools\v41\serve\ds41_local.py --vision-setup"`) do (
  set "VPLAN=%%a"
  set "VTORCH=%%b"
)
if defined PICTURES if /i "%VPLAN%"=="off" (
  echo Pictures are off: DS41_VISION=%DS41_VISION% turns them off.  Remove it from Windows' environment, then run this again.
  exit /b 1
)
if /i "%VPLAN%"=="off" goto voice
set "VG=%CK_VISION%"
rem a checkpoint whose vision file is not published (yet): text only - never another checkpoint's vision tower
if not defined CK_VISION_REPO echo %CK_LABEL%: no vision file to download yet - pictures stay off until there is one.
if not defined CK_VISION_REPO if defined PICTURES exit /b 1
if not defined CK_VISION_REPO goto voice
rem PyTorch: any build does on the CPU; a card needs the CUDA one (a CPU build there is replaced).  What is there is checked
rem when it does not count as installed, and by Enable Pictures.bat, the repair (ds41_local.py --torch-state):
rem   ok; missing; record = its installation was interrupted: pip calls it installed and cannot remove it, so it is
rem   written over; broken = some of its files are gone or damaged; needs = a package it uses is missing;
rem   fails = its files are whole and it still does not load (little free memory ...): said, and left alone
set "TORCH=ok"
if /i "%VTORCH%"=="cpu" if /i "%VPLAN%"=="cuda" set "TORCH=broken"
if /i "%VTORCH%"=="none" set "TORCH=missing"
set "TCHECK="
if /i "%TORCH%"=="missing" set "TCHECK=1"
if defined PICTURES if /i "%TORCH%"=="ok" set "TCHECK=1"
if defined TCHECK for /f "usebackq" %%a in (`""%%PY%%" tools\v41\serve\ds41_local.py --torch-state"`) do set "TORCH=%%a"
if not defined PICTURES goto vision_get
if /i "%TORCH%"=="fails" exit /b 1
if exist "%M%\%VG%.ok" if /i "%TORCH%"=="ok" goto vision_agreed
echo Pictures need, once:
if not exist "%M%\%VG%.ok" echo   the vision encoder ^(0.97 GB, from Hugging Face^)
if /i not "%TORCH%"=="ok" if /i "%VPLAN%"=="cuda" echo   PyTorch's CUDA build ^(a 2.0 GB download, ~2.9 GB in .venv^): pictures are read on a card
if /i not "%TORCH%"=="ok" if /i not "%VPLAN%"=="cuda" echo   PyTorch ^(124 MB^)
choice /c YN /m "Download them now"
if not errorlevel 1 goto vision_no
if errorlevel 2 goto vision_no
:vision_agreed
if defined VNEW (>"%~dp0vision-choice.txt" echo(%VNEW%)
goto vision_get
:vision_no
echo Nothing was downloaded or changed.
exit /b 1
:vision_get
if exist "%M%\%VG%.ok" goto vision_torch
rem the vision file's measured commit (CK_VISION_REV; empty = the repository's main)
set "VREV="
if defined CK_VISION_REV set "VREV=--revision %CK_VISION_REV%"
"%PY%" tools\v41\serve\hf_get.py %CK_VISION_REPO% %VG% %VREV% --local-dir "%M%" || exit /b 1
"%PY%" tools\v41\hf_verify.py --repo %CK_VISION_REPO% %VREV% --dir "%M%" %VG% || exit /b 1
"%PY%" tools\v41\ckpt.py stamp "%M%\%VG%" --role vision --id %CK_ID% --from %CK_VISION_REPO% >nul
:vision_torch
if /i "%TORCH%"=="ok" goto vision_done
if /i "%TORCH%"=="fails" goto torch_failed
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
if /i "%VPLAN%"=="cuda" set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
if /i "%VPLAN%"=="cuda" echo Pictures on the second card need PyTorch's CUDA build: a 2.0 GB download, ~2.9 GB in .venv.
echo Installing PyTorch for pictures from %TORCH_INDEX% ...
rem one that is there is replaced only once the new one is downloaded (--force-reinstall; --no-deps: jinja2 is pinned in
rem requirements.txt).  It was uninstalled first: a download that failed then left pictures without any PyTorch.
rem --ignore-installed only where pip has no record of the files, so that it cannot remove them
if /i "%TORCH%"=="record" "%PY%" -m pip install -q --disable-pip-version-check --ignore-installed --no-deps torch==2.14.1 --index-url %TORCH_INDEX% || goto torch_failed
if /i "%TORCH%"=="broken" "%PY%" -m pip install -q --disable-pip-version-check --force-reinstall --no-deps torch==2.14.1 --index-url %TORCH_INDEX% || goto torch_failed
"%PY%" -m pip install -q --disable-pip-version-check torch==2.14.1 --index-url %TORCH_INDEX% || goto torch_failed
rem Enable Pictures.bat says "set up" only when it loads
if defined PICTURES for /f "usebackq" %%a in (`""%%PY%%" tools\v41\serve\ds41_local.py --torch-state"`) do set "TORCH=%%a"
if defined PICTURES if /i not "%TORCH%"=="ok" exit /b 1
:vision_done
if defined PICTURES exit /b 0
goto voice
:torch_failed
echo PyTorch could not be installed ^(above^): check the internet connection and the free space on this drive.
echo Enable Pictures.bat tries again; Disable Pictures.bat turns pictures off.  Text works without it.
exit /b 1

:voice
rem 6. Voice (off unless voice-choice.txt or DS41_VOICE says cpu or gpu; "Enable Voice.bat" sets it): dictation and
rem    read-aloud.  sherpa-onnx in .venv runs the speech models: its CPU build (28 MB), or for "gpu" its CUDA build with
rem    NVIDIA's CUDA 12 libraries (~1.8 GB).  The models go into the model folder's speech\ (1.1 GB, checked):
rem    NVIDIA Parakeet TDT 0.6B v3 int8 (speech to text, 25 languages, 671 MB, CC-BY-4.0), Kokoro-82M v1.0 (text to
rem    speech, 401 MB, Apache-2.0) and Silero VAD (1.8 MB, MIT), from sherpa-onnx's author's Hugging Face repositories.
set "VOC=off"
if exist "%~dp0voice-choice.txt" set /p VOC=<"%~dp0voice-choice.txt"
if defined DS41_VOICE set "VOC=%DS41_VOICE%"
set "VOCDEV="
if /i "%VOC%"=="cpu" set "VOCDEV=cpu"
if /i "%VOC:~0,3%"=="gpu" set "VOCDEV=gpu"
if not defined VOCDEV if defined VOICE (
  echo Voice is off: DS41_VOICE=%DS41_VOICE%.  Remove it from Windows' environment, then run this again.
  exit /b 1
)
if not defined VOCDEV goto mainmodel
set "SP=%M%\speech"
rem (the same check as first-start.bat's, by a real import; the words are PyTorch's above, ds41_local.py --voice-state)
set "VRUN=missing"
for /f "usebackq" %%a in (`""%%PY%%" tools\v41\serve\ds41_local.py --voice-state %VOCDEV%"`) do set "VRUN=%%a"
if /i "%VRUN%"=="ok" set "VRUN="
if defined VOICE if /i "%VRUN%"=="fails" exit /b 1
if not defined VOICE goto voice_get
set "VMOD="
if not exist "%SP%\parakeet-tdt-0.6b-v3-int8\encoder.int8.onnx.ok" set "VMOD=1"
if not exist "%SP%\kokoro-multi-lang-v1_0\model.onnx.ok" set "VMOD=1"
if not exist "%SP%\silero_vad.onnx.ok" set "VMOD=1"
if not defined VRUN if not defined VMOD goto voice_agreed
echo Voice needs, once:
if defined VMOD echo   the speech models ^(1.1 GB in all, from Hugging Face; those already there are kept^)
if defined VRUN if "%VOCDEV%"=="cpu" echo   sherpa-onnx, which runs them ^(28 MB^)
if defined VRUN if "%VOCDEV%"=="gpu" echo   sherpa-onnx's CUDA build and NVIDIA's CUDA 12 libraries ^(~1.8 GB, ~2.3 GB in .venv^)
choice /c YN /m "Download them now"
if not errorlevel 1 goto voice_no
if errorlevel 2 goto voice_no
:voice_agreed
if defined VOCNEW (>"%~dp0voice-choice.txt" echo(%VOCNEW%)
goto voice_get
:voice_no
echo Nothing was downloaded or changed.
exit /b 1
:voice_get
if not exist "%SP%" mkdir "%SP%" || exit /b 1
if not defined VRUN goto voice_models
if /i "%VRUN%"=="fails" goto voice_models
echo Installing the speech runtime ^(sherpa-onnx, %VOCDEV%^) ...
set "VREQ=requirements-voice.txt"
if "%VOCDEV%"=="gpu" set "VREQ=requirements-voice-gpu.txt"
rem (the CUDA build carries its own runtime: the CPU build's sherpa-onnx-core is taken out first)
if "%VOCDEV%"=="gpu" "%PY%" -m pip uninstall -y -q sherpa-onnx-core >nul 2>&1
if /i "%VRUN%"=="record" "%PY%" -m pip install -q --disable-pip-version-check --ignore-installed --no-deps -r %VREQ% || exit /b 1
if /i "%VRUN%"=="broken" "%PY%" -m pip install -q --disable-pip-version-check --force-reinstall --no-deps -r %VREQ% || exit /b 1
"%PY%" -m pip install -q --disable-pip-version-check -r %VREQ% || exit /b 1
rem Enable Voice.bat says "set up" only when it loads
if defined VOICE for /f "usebackq" %%a in (`""%%PY%%" tools\v41\serve\ds41_local.py --voice-state %VOCDEV%"`) do set "VRUN=%%a"
if defined VOICE if /i not "%VRUN%"=="ok" exit /b 1
:voice_models
set "ASR=csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
set "TTS=csukuangfj/kokoro-multi-lang-v1_0"
if exist "%SP%\parakeet-tdt-0.6b-v3-int8\encoder.int8.onnx.ok" goto voice_tts
"%PY%" tools\v41\serve\hf_get.py %ASR% encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt --revision ed5d745623472f97cfc2e6c2916ee248798fc5a8 --local-dir "%SP%\parakeet-tdt-0.6b-v3-int8" || exit /b 1
"%PY%" tools\v41\hf_verify.py --repo %ASR% --revision ed5d745623472f97cfc2e6c2916ee248798fc5a8 --dir "%SP%\parakeet-tdt-0.6b-v3-int8" joiner.int8.onnx decoder.int8.onnx encoder.int8.onnx || exit /b 1
:voice_tts
if exist "%SP%\kokoro-multi-lang-v1_0\model.onnx.ok" goto voice_vad
"%PY%" tools\v41\serve\hf_get.py %TTS% --revision f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b --local-dir "%SP%\kokoro-multi-lang-v1_0" || exit /b 1
"%PY%" tools\v41\hf_verify.py --repo %TTS% --revision f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b --dir "%SP%\kokoro-multi-lang-v1_0" voices.bin lexicon-us-en.txt lexicon-zh.txt model.onnx || exit /b 1
:voice_vad
if exist "%SP%\silero_vad.onnx.ok" goto voice_done
"%PY%" tools\v41\serve\hf_get.py csukuangfj/vad silero_vad.onnx --revision fba88cd2e921609e7675c3aaf51e0b9b295da4bc --local-dir "%SP%" || exit /b 1
"%PY%" tools\v41\hf_verify.py --repo csukuangfj/vad --revision fba88cd2e921609e7675c3aaf51e0b9b295da4bc --dir "%SP%" silero_vad.onnx || exit /b 1
:voice_done
if defined VOICE exit /b 0

:mainmodel
rem 7. The main model: the ds4 Q2 GGUF of DeepSeek's official 1017 weights (366 GB, checked).  It also carries the
rem    Engram tables - DeepSeek's own bytes - and the engine reads them straight from it.
if defined SKIPMAIN goto done
set "BIGDL=1"
"%PY%" tools\v41\serve\hf_get.py %CK_Q2_REPO% %Q2% --local-dir "%M%" || exit /b 1
rem the SHA-256 check reads all 366 GB (minutes): the PC stays awake for it too
"%PY%" tools\v41\serve\hf_get.py --awake "%PY%" tools\v41\hf_verify.py --repo %CK_Q2_REPO% --dir "%M%" %Q2% || exit /b 1
"%PY%" tools\v41\ckpt.py stamp "%M%\%Q2%" --role model --id %CK_ID% --from %CK_Q2_REPO% >nul

:done
echo Setup finished.
rem the big download is done: a Windows notification, for whoever left it running
if defined BIGDL "%PY%" tools\v41\serve\hf_get.py --notify "DeepSeek is set up" "The model is downloaded and checked. DeepSeek starts now; the chat page opens by itself."
exit /b 0
