@echo off
rem Choose the model DeepSeek runs - the same as "Choose Model.bat".  The settings are in ds41-paths.bat and
rem tools\v41\serve\ds41-windows.json (README.md, "Settings").
cd /d "%~dp0"
rem (called by its place from here, not by its full path: "call" reads a line twice, and a % or ^ in the folder's name is lost)
call ".\Choose Model.bat" %*
