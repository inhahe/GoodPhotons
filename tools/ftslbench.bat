@echo off
REM Build tools/ftslbench.cpp -- splits a .ftsl load into lex vs graph-walk.
REM Intermediates go to scraps\ so the tree stays clean; the exe is gitignored. Built with debug
REM info (scraps\ftslbench\ftslbench.pdb), so a sampling profiler can name its frames.
setlocal
REM The compiler's environment, found as build.bat finds it (vswhere), unless the shell has it already.
where cl >nul 2>&1
if not errorlevel 1 goto :haveenv
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\ftslbench_vswhere.txt" 2>nul
set "VSINSTALL="
set /p VSINSTALL=<"%TEMP%\ftslbench_vswhere.txt"
del /q "%TEMP%\ftslbench_vswhere.txt" >nul 2>&1
call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
:haveenv
cd /d "%~dp0.."
if not exist scraps\ftslbench mkdir scraps\ftslbench
cl /nologo /std:c++17 /O2 /EHsc /I src\gpda ^
   tools\ftslbench.cpp src\gpda\ftsl_scene.gen.cpp src\gpda\tokenized.cpp ^
   /Fe:tools\ftslbench.exe /Fo:scraps\ftslbench\ /Zi /Fd:scraps\ftslbench\ftslbench.pdb ^
   /link /DEBUG /OPT:REF /OPT:ICF
exit /b %errorlevel%
