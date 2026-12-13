@echo off
REM Build tools/ftslbench.cpp -- splits a .ftsl load into lex vs graph-walk.
REM The exe is tools\ftslbench.exe (gitignored); everything else goes to scraps\ftslbench\ so the tree stays
REM clean, its debug info among them (scraps\ftslbench\ftslbench.pdb, the linker's, which the exe names), so a
REM sampling profiler can name its frames.
setlocal
REM This script's directory, read before any cd: cmd can resolve %~dp0 against the current directory again.
set "HERE=%~dp0"
REM A failed build must not leave the last one to be run in its place.
if exist "%HERE%ftslbench.exe" del /q "%HERE%ftslbench.exe"
call "%HERE%vsenv.bat" ftslbench
if errorlevel 1 exit /b 1
cd /d "%HERE%.."
if not exist scraps\ftslbench mkdir scraps\ftslbench
cl /nologo /std:c++17 /O2 /EHsc /I src\gpda ^
   tools\ftslbench.cpp src\gpda\ftsl_scene.gen.cpp src\gpda\tokenized.cpp ^
   /Fe:tools\ftslbench.exe /Fo:scraps\ftslbench\ /Zi /Fd:scraps\ftslbench\vc.pdb ^
   /link /DEBUG /PDB:scraps\ftslbench\ftslbench.pdb /OPT:REF /OPT:ICF
exit /b %errorlevel%
