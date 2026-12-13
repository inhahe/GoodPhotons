@echo off
REM Build + run the minijson parse benchmark. See jsonbench.cpp for why it exists.
REM Intermediates go to scraps/ (gitignored); the exe sits next to this script.
setlocal
REM This script's directory, read before any cd: cmd can resolve %~dp0 against the current directory again.
set "HERE=%~dp0"
call "%HERE%vsenv.bat" jsonbench
if errorlevel 1 exit /b 1
cd /d "%HERE%.."
if not exist scraps mkdir scraps
cl /nologo /std:c++17 /O2 /EHsc tools\jsonbench.cpp /Fe:tools\jsonbench.exe /Fo:scraps\
if errorlevel 1 exit /b 1
tools\jsonbench.exe %*
