@echo off
REM Build tools/ftslbench.cpp -- splits a .ftsl load into lex vs graph-walk.
REM The exe is tools\ftslbench.exe (gitignored); everything else goes to scraps\ftslbench\ so the tree stays
REM clean, its debug info among them (scraps\ftslbench\ftslbench.pdb, the linker's, which the exe names), so a
REM sampling profiler can name its frames.
setlocal
REM A failed build must not leave the last one to be run in its place.
if exist "%~dp0ftslbench.exe" del /q "%~dp0ftslbench.exe"
REM The compiler's environment, found as build.bat finds it (vswhere), unless the shell has it already.
where cl >nul 2>&1
if not errorlevel 1 goto :haveenv
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSINSTALL="
if exist "%VSWHERE%" (
    "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\ftslbench_vswhere.txt" 2>nul
    set /p VSINSTALL=<"%TEMP%\ftslbench_vswhere.txt"
    del /q "%TEMP%\ftslbench_vswhere.txt" >nul 2>&1
)
if not defined VSINSTALL goto :novs
if not exist "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" goto :novs
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
:haveenv
cd /d "%~dp0.."
if not exist scraps\ftslbench mkdir scraps\ftslbench
cl /nologo /std:c++17 /O2 /EHsc /I src\gpda ^
   tools\ftslbench.cpp src\gpda\ftsl_scene.gen.cpp src\gpda\tokenized.cpp ^
   /Fe:tools\ftslbench.exe /Fo:scraps\ftslbench\ /Zi /Fd:scraps\ftslbench\vc.pdb ^
   /link /DEBUG /PDB:scraps\ftslbench\ftslbench.pdb /OPT:REF /OPT:ICF
exit /b %errorlevel%
:novs
echo ftslbench: no Visual Studio with the C++ x64 tools found (vswhere.exe found none, and cl is not on PATH). 1>&2
exit /b 1
