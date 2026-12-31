@echo off
rem Pictures are on by default (0.94).  This sets them up now - DeepSeek's vision encoder (0.97 GB, SHA-256 checked) and
rem PyTorch (the CPU build, 124 MB; the CUDA build, a 2.0 GB download, only when pictures go to a second card) - and
rem turns them on again after Disable Pictures.bat.  It says what is missing and asks first; nothing else is downloaded, and
rem a choice you made before (cpu, gpu:1, main) stays.  Where pictures are read: on the CPU, or on the second card when
rem multi-GPU is on in the chat page's Setup card.  To choose yourself: Enable Pictures.bat cpu, gpu:1 (a card by its
rem nvidia-smi number) or main (the model's own card: fastest, but ~1.5 GB of its VRAM).  Restart DeepSeek after it.
setlocal
cd /d "%~dp0"
rem (called by its place from here, not by its full path: "call" reads a line twice, and a % or ^ in the folder's name is lost)
call .\setup-ds41-models.bat pictures %1
if errorlevel 1 (echo Pictures are not set up yet ^(the reason is above^).  Run this again to go on from there.) else (echo Pictures are set up.  Start DeepSeek again to use them.)
pause
